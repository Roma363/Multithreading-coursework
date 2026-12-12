#include <boost/asio/connect.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/websocket.hpp>
#include <cstdlib>
#include <curl/curl.h>
#include <iomanip>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace beast = boost::beast;
namespace http = beast::http;
namespace websocket = beast::websocket;
namespace net = boost::asio;
using tcp = net::ip::tcp;

struct CliOptions {
    std::string url = "http://localhost:8080";
    std::string mode = "keyword";
    int limit = 10;
    bool json_output = false;
    bool show_help = false;
    std::string query;
};

struct ParsedUrl {
    std::string scheme = "http";
    std::string host = "localhost";
    std::string port = "8080";
    std::string base_path;
};

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [OPTIONS] \"<query>\"\n\n"
              << "Options:\n"
              << "  --url <URL>          Search server base URL (default: http://localhost:8080)\n"
              << "  --mode <keyword|ws>  Search mode: 'keyword' (REST) or 'ws' (WebSocket + LLM)\n"
              << "  --limit <1..100>     Maximum number of results (default: 10)\n"
              << "  --json               Print raw JSON output\n"
              << "  -h, --help           Show this help message\n";
}

ParsedUrl parse_url(const std::string& raw_url) {
    ParsedUrl out;
    std::string rest = raw_url;

    const std::size_t scheme_pos = rest.find("://");
    if (scheme_pos != std::string::npos) {
        out.scheme = rest.substr(0, scheme_pos);
        rest = rest.substr(scheme_pos + 3);
    }

    const std::size_t slash_pos = rest.find('/');
    std::string authority = (slash_pos == std::string::npos) ? rest : rest.substr(0, slash_pos);
    out.base_path = (slash_pos == std::string::npos) ? "" : rest.substr(slash_pos);
    while (!out.base_path.empty() && out.base_path.back() == '/') {
        out.base_path.pop_back();
    }

    const std::size_t colon_pos = authority.rfind(':');
    if (colon_pos != std::string::npos) {
        out.host = authority.substr(0, colon_pos);
        out.port = authority.substr(colon_pos + 1);
    } else {
        out.host = authority;
        out.port = (out.scheme == "https" || out.scheme == "wss") ? "443" : "80";
    }

    if (out.host.empty()) {
        throw std::invalid_argument("Invalid URL: missing host");
    }
    return out;
}

CliOptions parse_args(int argc, char* argv[]) {
    CliOptions opts;
    if (const char* env_url = std::getenv("SEARCH_URL"); env_url && *env_url) {
        opts.url = env_url;
    }

    std::vector<std::string> query_parts;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            opts.show_help = true;
            return opts;
        }
        if (arg == "--json") {
            opts.json_output = true;
            continue;
        }
        if (arg == "--url") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for --url");
            }
            opts.url = argv[++i];
            continue;
        }
        if (arg == "--mode") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for --mode");
            }
            opts.mode = argv[++i];
            if (opts.mode != "keyword" && opts.mode != "ws") {
                throw std::invalid_argument("Invalid --mode: expected 'keyword' or 'ws'");
            }
            continue;
        }
        if (arg == "--limit") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for --limit");
            }
            opts.limit = std::stoi(argv[++i]);
            if (opts.limit < 1 || opts.limit > 100) {
                throw std::invalid_argument("--limit must be in range [1, 100]");
            }
            continue;
        }
        if (!arg.empty() && arg[0] == '-') {
            throw std::invalid_argument("Unknown option: " + arg);
        }
        query_parts.push_back(arg);
    }

    for (std::size_t i = 0; i < query_parts.size(); ++i) {
        if (i > 0) {
            opts.query += ' ';
        }
        opts.query += query_parts[i];
    }

    return opts;
}

std::size_t curl_write_cb(void* contents, std::size_t size, std::size_t nmemb, void* userp) {
    const std::size_t total = size * nmemb;
    auto* out = static_cast<std::string*>(userp);
    out->append(static_cast<const char*>(contents), total);
    return total;
}

std::string clean_snippet(std::string s) {
    for (char& ch : s) {
        if (ch == '\n' || ch == '\r' || ch == '\t') {
            ch = ' ';
        }
    }
    return s;
}

void print_results(const nlohmann::json& results, double time_ms) {
    if (!results.is_array() || results.empty()) {
        std::cout << "No matching documents found (" << std::fixed << std::setprecision(2)
                  << time_ms << " ms).\n";
        return;
    }

    std::cout << "Found " << results.size() << " result(s) in " << std::fixed
              << std::setprecision(2) << time_ms << " ms:\n\n";

    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& item = results[i];
        const std::string doc_id = item.value("doc_id", "");
        const double score = item.value("score", 0.0);
        const std::string snippet = clean_snippet(item.value("snippet", ""));

        std::cout << "  #" << std::setw(2) << std::left << (i + 1) << " [" << std::fixed
                  << std::setprecision(4) << score << "] " << doc_id << "\n";
        if (!snippet.empty()) {
            std::cout << "      " << snippet << "\n";
        }
    }
}

int run_keyword_mode(const CliOptions& opts) {
    CURL* curl = curl_easy_init();
    if (!curl) {
        std::cerr << "Error: failed to initialize libcurl\n";
        return 1;
    }

    std::string base = opts.url;
    while (!base.empty() && base.back() == '/') {
        base.pop_back();
    }
    const std::string endpoint = base + "/api/search";

    const nlohmann::json req_json = {
        {"query", opts.query},
        {"mode", "keyword"},
        {"limit", opts.limit},
    };
    const std::string payload = req_json.dump();

    std::string response_body;
    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");

    curl_easy_setopt(curl, CURLOPT_URL, endpoint.c_str());
    curl_easy_setopt(curl, CURLOPT_POST, 1L);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(payload.size()));
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response_body);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT_MS, 5000L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, 30000L);

    const CURLcode res = curl_easy_perform(curl);
    long status_code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status_code);

    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);

    if (res != CURLE_OK) {
        std::cerr << "Request failed: " << curl_easy_strerror(res) << "\n";
        return 1;
    }

    if (opts.json_output) {
        std::cout << response_body << "\n";
        return status_code == 200 ? 0 : 1;
    }

    nlohmann::json parsed;
    try {
        parsed = nlohmann::json::parse(response_body);
    } catch (const std::exception& ex) {
        std::cerr << "Invalid JSON response (HTTP " << status_code << "): " << ex.what() << "\n";
        return 1;
    }

    if (status_code != 200) {
        std::cerr << "Server error (HTTP " << status_code
                  << "): " << parsed.value("error", "Unknown") << "\n";
        return 1;
    }

    std::cout << "Query: \"" << opts.query << "\" (mode: keyword)\n";
    print_results(parsed["results"], parsed.value("time_ms", 0.0));
    return 0;
}

int run_ws_mode(const CliOptions& opts) {
    const ParsedUrl parsed_url = parse_url(opts.url);
    const std::string ws_path = parsed_url.base_path + "/ws/search";

    net::io_context ioc;
    tcp::resolver resolver(ioc);
    websocket::stream<tcp::socket> ws(ioc);

    const auto endpoints = resolver.resolve(parsed_url.host, parsed_url.port);
    const auto ep = net::connect(ws.next_layer(), endpoints);

    const std::string host_header = parsed_url.host + ":" + std::to_string(ep.port());
    ws.set_option(websocket::stream_base::decorator(
        [](websocket::request_type& req) { req.set(http::field::user_agent, "search-cli/1.0"); }));
    ws.handshake(host_header, ws_path);

    const nlohmann::json req_json = {
        {"query", opts.query},
        {"limit", opts.limit},
    };
    ws.text(true);
    ws.write(net::buffer(req_json.dump()));

    if (!opts.json_output) {
        std::cout << "Query: \"" << opts.query << "\" (mode: ws)\n" << std::flush;
    }

    while (true) {
        beast::flat_buffer buffer;
        beast::error_code ec;
        ws.read(buffer, ec);
        if (ec == websocket::error::closed) {
            break;
        }
        if (ec) {
            std::cerr << "WebSocket read error: " << ec.message() << "\n";
            return 1;
        }

        const std::string msg = beast::buffers_to_string(buffer.data());
        if (opts.json_output) {
            std::cout << msg << "\n" << std::flush;
        }

        nlohmann::json frame = nlohmann::json::parse(msg);
        const std::string stage = frame.value("stage", "");

        if (stage == "error") {
            if (!opts.json_output) {
                std::cerr << "Server error: " << frame.value("error", "Unknown error") << "\n";
            }
            ws.close(websocket::close_code::normal, ec);
            return 1;
        }

        if (stage == "query_expansion" && !opts.json_output) {
            const auto& data = frame["data"];
            std::cout << "[1/3] Query Expansion\n"
                      << "      Original: " << data.value("original", "") << "\n"
                      << "      Expanded terms: ";
            const auto& terms = data["expanded_terms"];
            for (std::size_t i = 0; i < terms.size(); ++i) {
                if (i > 0) {
                    std::cout << ", ";
                }
                std::cout << terms[i].get<std::string>();
            }
            std::cout << "\n" << std::flush;
        } else if (stage == "keyword_search" && !opts.json_output) {
            const auto& data = frame["data"];
            std::cout << "[2/3] Keyword Search\n";
            print_results(data["results"], data.value("time_ms", 0.0));
            std::cout << std::flush;
        } else if (stage == "done") {
            if (!opts.json_output) {
                std::cout << "[3/3] Done\n" << std::flush;
            }
            break;
        }
    }

    beast::error_code close_ec;
    ws.close(websocket::close_code::normal, close_ec);
    return 0;
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        const CliOptions opts = parse_args(argc, argv);
        if (opts.show_help) {
            print_usage(argv[0]);
            return 0;
        }
        if (opts.query.empty()) {
            print_usage(argv[0]);
            return 1;
        }

        if (opts.mode == "ws") {
            return run_ws_mode(opts);
        }
        return run_keyword_mode(opts);
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
