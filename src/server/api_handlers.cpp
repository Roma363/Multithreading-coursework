#include "server/api_handlers.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string_view>
#include <utility>

namespace server {

namespace {

std::string strip_query_string(std::string_view target) {
    const std::size_t qpos = target.find('?');
    if (qpos == std::string_view::npos) {
        return std::string(target);
    }
    return std::string(target.substr(0, qpos));
}

std::string guess_mime_type(const std::filesystem::path& path) {
    const std::string ext = path.extension().string();
    if (ext == ".html" || ext == ".htm") {
        return "text/html; charset=utf-8";
    }
    if (ext == ".css") {
        return "text/css; charset=utf-8";
    }
    if (ext == ".js") {
        return "application/javascript; charset=utf-8";
    }
    if (ext == ".json") {
        return "application/json; charset=utf-8";
    }
    if (ext == ".svg") {
        return "image/svg+xml";
    }
    if (ext == ".png") {
        return "image/png";
    }
    if (ext == ".ico") {
        return "image/x-icon";
    }
    return "application/octet-stream";
}

void add_cors_headers(http::response<http::string_body>& res) {
    res.set(http::field::access_control_allow_origin, "*");
    res.set(http::field::access_control_allow_methods, "GET, POST, OPTIONS");
    res.set(http::field::access_control_allow_headers, "Content-Type");
}

} // namespace

ApiHandlers::ApiHandlers(std::filesystem::path data_dir, std::filesystem::path web_dir,
                         std::shared_ptr<const search::index::InvertedIndex> initial_index,
                         std::shared_ptr<llm::OllamaQueue> ollama_queue)
    : data_dir_(std::move(data_dir)), web_dir_(std::move(web_dir)),
      ollama_queue_(std::move(ollama_queue)), index_(std::move(initial_index)) {
    if (!index_) {
        index_ = std::make_shared<search::index::InvertedIndex>();
    }
}

void ApiHandlers::set_index(std::shared_ptr<const search::index::InvertedIndex> new_index) {
    if (!new_index) {
        return;
    }
    std::lock_guard<std::mutex> lock(index_ptr_mutex_);
    index_ = std::move(new_index);
}

std::shared_ptr<const search::index::InvertedIndex> ApiHandlers::get_index() const {
    std::lock_guard<std::mutex> lock(index_ptr_mutex_);
    return index_;
}

std::shared_ptr<llm::OllamaQueue> ApiHandlers::ollama_queue() const noexcept {
    return ollama_queue_;
}

http::response<http::string_body>
ApiHandlers::handle_request(const http::request<http::string_body>& req) {
    if (req.method() == http::verb::options) {
        http::response<http::string_body> res{http::status::no_content, req.version()};
        res.keep_alive(req.keep_alive());
        add_cors_headers(res);
        res.prepare_payload();
        return res;
    }

    const std::string path = strip_query_string(req.target());

    if (path == "/api/health") {
        if (req.method() != http::verb::get) {
            return make_error_response(http::status::method_not_allowed, "Method not allowed",
                                       req.version(), req.keep_alive());
        }
        return handle_health(req);
    }

    if (path == "/api/stats") {
        if (req.method() != http::verb::get) {
            return make_error_response(http::status::method_not_allowed, "Method not allowed",
                                       req.version(), req.keep_alive());
        }
        return handle_stats(req);
    }

    if (path == "/api/index") {
        if (req.method() != http::verb::post) {
            return make_error_response(http::status::method_not_allowed, "Method not allowed",
                                       req.version(), req.keep_alive());
        }
        return handle_index(req);
    }

    if (path == "/api/search") {
        if (req.method() != http::verb::post) {
            return make_error_response(http::status::method_not_allowed, "Method not allowed",
                                       req.version(), req.keep_alive());
        }
        return handle_search(req);
    }

    if (req.method() == http::verb::get && !path.starts_with("/api/")) {
        return handle_static(req, path);
    }

    return make_error_response(http::status::not_found, "Endpoint not found", req.version(),
                               req.keep_alive());
}

http::response<http::string_body>
ApiHandlers::handle_health(const http::request<http::string_body>& req) {
    const bool ollama_ok = ollama_queue_ ? ollama_queue_->check_health() : false;
    const nlohmann::json body = {
        {"status", "ok"},
        {"ollama", ollama_ok},
    };
    return make_json_response(http::status::ok, body.dump(), req.version(), req.keep_alive());
}

http::response<http::string_body>
ApiHandlers::handle_stats(const http::request<http::string_body>& req) {
    const auto snapshot = get_index();
    const nlohmann::json body = {
        {"documents", snapshot->document_count()},
        {"index_build_time_ms", snapshot->build_time_ms()},
        {"threads_used", snapshot->threads_used()},
    };
    return make_json_response(http::status::ok, body.dump(), req.version(), req.keep_alive());
}

http::response<http::string_body>
ApiHandlers::handle_index(const http::request<http::string_body>& req) {
    nlohmann::json parsed;
    try {
        parsed = nlohmann::json::parse(req.body());
    } catch (const std::exception&) {
        return make_error_response(http::status::bad_request, "Invalid JSON payload", req.version(),
                                   req.keep_alive());
    }

    if (!parsed.is_object() || !parsed.contains("threads") ||
        !parsed["threads"].is_number_integer()) {
        return make_error_response(http::status::bad_request,
                                   "Field 'threads' must be an integer in [1, 128]", req.version(),
                                   req.keep_alive());
    }

    const int threads = parsed["threads"].get<int>();
    if (threads < 1 || threads > 128) {
        return make_error_response(http::status::bad_request,
                                   "Field 'threads' must be in range [1, 128]", req.version(),
                                   req.keep_alive());
    }

    try {
        std::lock_guard<std::mutex> rebuild_lock(rebuild_mutex_);
        auto new_index = std::make_shared<search::index::InvertedIndex>();
        new_index->build(data_dir_, static_cast<std::size_t>(threads));
        const std::size_t docs = new_index->document_count();
        const double time_ms = new_index->build_time_ms();
        set_index(std::move(new_index));

        const nlohmann::json body = {
            {"status", "ok"},
            {"documents_indexed", docs},
            {"time_ms", time_ms},
        };
        return make_json_response(http::status::ok, body.dump(), req.version(), req.keep_alive());
    } catch (const std::exception& ex) {
        return make_error_response(http::status::internal_server_error, ex.what(), req.version(),
                                   req.keep_alive());
    }
}

http::response<http::string_body>
ApiHandlers::handle_search(const http::request<http::string_body>& req) {
    nlohmann::json parsed;
    try {
        parsed = nlohmann::json::parse(req.body());
    } catch (const std::exception&) {
        return make_error_response(http::status::bad_request, "Invalid JSON payload", req.version(),
                                   req.keep_alive());
    }

    if (!parsed.is_object() || !parsed.contains("query") || !parsed["query"].is_string()) {
        return make_error_response(http::status::bad_request, "Field 'query' must be a string",
                                   req.version(), req.keep_alive());
    }

    std::string mode = "keyword";
    if (parsed.contains("mode")) {
        if (!parsed["mode"].is_string()) {
            return make_error_response(http::status::bad_request, "Field 'mode' must be a string",
                                       req.version(), req.keep_alive());
        }
        mode = parsed["mode"].get<std::string>();
    }

    if (mode != "keyword") {
        return make_error_response(http::status::bad_request,
                                   "Unsupported search mode; expected 'keyword'", req.version(),
                                   req.keep_alive());
    }

    std::size_t limit = 10;
    if (parsed.contains("limit")) {
        if (!parsed["limit"].is_number_integer()) {
            return make_error_response(http::status::bad_request,
                                       "Field 'limit' must be an integer", req.version(),
                                       req.keep_alive());
        }
        const int raw_limit = parsed["limit"].get<int>();
        if (raw_limit < 1 || raw_limit > 100) {
            return make_error_response(http::status::bad_request,
                                       "Field 'limit' must be in range [1, 100]", req.version(),
                                       req.keep_alive());
        }
        limit = static_cast<std::size_t>(raw_limit);
    }

    const std::string query = parsed["query"].get<std::string>();
    const auto snapshot = get_index();

    const auto t0 = std::chrono::steady_clock::now();
    const auto results = snapshot->search(query, limit);
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    nlohmann::json results_json = nlohmann::json::array();
    for (const auto& item : results) {
        results_json.push_back({
            {"doc_id", item.doc_id},
            {"score", item.score},
            {"snippet", item.snippet},
        });
    }

    const nlohmann::json body = {
        {"results", std::move(results_json)},
        {"time_ms", elapsed_ms},
    };
    return make_json_response(http::status::ok, body.dump(), req.version(), req.keep_alive());
}

http::response<http::string_body>
ApiHandlers::handle_static(const http::request<http::string_body>& req, const std::string& path) {
    if (path.find("..") != std::string::npos || path.find('\\') != std::string::npos) {
        return make_error_response(http::status::bad_request, "Invalid path", req.version(),
                                   req.keep_alive());
    }

    std::error_code ec;
    const auto canonical_web = std::filesystem::weakly_canonical(web_dir_, ec);
    if (ec || !std::filesystem::exists(canonical_web, ec)) {
        return make_error_response(http::status::not_found, "Resource not found", req.version(),
                                   req.keep_alive());
    }

    std::string rel = (path == "/" || path.empty()) ? "index.html" : path;
    while (!rel.empty() && rel.front() == '/') {
        rel.erase(rel.begin());
    }

    const auto candidate = std::filesystem::weakly_canonical(canonical_web / rel, ec);
    if (ec || !std::filesystem::is_regular_file(candidate, ec)) {
        return make_error_response(http::status::not_found, "Resource not found", req.version(),
                                   req.keep_alive());
    }

    // Ensure candidate stays within canonical_web (path traversal guard).
    const auto canonical_web_str = canonical_web.string();
    const auto candidate_str = candidate.string();
    if (!candidate_str.starts_with(canonical_web_str) ||
        (candidate_str.size() > canonical_web_str.size() &&
         candidate_str[canonical_web_str.size()] != std::filesystem::path::preferred_separator)) {
        return make_error_response(http::status::forbidden, "Access denied", req.version(),
                                   req.keep_alive());
    }

    std::ifstream in(candidate, std::ios::binary);
    if (!in) {
        return make_error_response(http::status::not_found, "Resource not found", req.version(),
                                   req.keep_alive());
    }

    std::ostringstream buffer;
    buffer << in.rdbuf();

    http::response<http::string_body> res{http::status::ok, req.version()};
    res.set(http::field::content_type, guess_mime_type(candidate));
    res.keep_alive(req.keep_alive());
    add_cors_headers(res);
    res.body() = buffer.str();
    res.prepare_payload();
    return res;
}

http::response<http::string_body> ApiHandlers::make_json_response(http::status status,
                                                                  const std::string& body,
                                                                  unsigned version,
                                                                  bool keep_alive) {
    http::response<http::string_body> res{status, version};
    res.set(http::field::content_type, "application/json");
    res.keep_alive(keep_alive);
    add_cors_headers(res);
    res.body() = body;
    res.prepare_payload();
    return res;
}

http::response<http::string_body> ApiHandlers::make_error_response(http::status status,
                                                                   const std::string& message,
                                                                   unsigned version,
                                                                   bool keep_alive) {
    const nlohmann::json body = {{"error", message}};
    return make_json_response(status, body.dump(), version, keep_alive);
}

} // namespace server
