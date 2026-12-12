#include "server/ws_session.hpp"

#include "index/inverted_index.hpp"
#include "index/tokenizer.hpp"
#include "llm/llm_provider.hpp"

#include <boost/asio/buffer.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/websocket.hpp>
#include <chrono>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace server {

namespace beast = boost::beast;
namespace websocket = beast::websocket;
using tcp = boost::asio::ip::tcp;

namespace {

bool send_json(websocket::stream<tcp::socket>& ws, const nlohmann::json& payload) {
    beast::error_code ec;
    const std::string text = payload.dump();
    ws.text(true);
    ws.write(boost::asio::buffer(text), ec);
    return !ec;
}

} // namespace

void run_ws_session(tcp::socket socket, const http::request<http::string_body>& upgrade_req,
                    std::shared_ptr<ApiHandlers> handlers, const std::atomic<bool>& running) {
    websocket::stream<tcp::socket> ws(std::move(socket));

    ws.set_option(websocket::stream_base::decorator([](websocket::response_type& res) {
        res.set(http::field::server, "MultithreadingSearchEngine/1.0");
    }));

    beast::error_code ec;
    ws.accept(upgrade_req, ec);
    if (ec) {
        return;
    }

    while (running.load(std::memory_order_acquire)) {
        beast::flat_buffer buffer;
        ws.read(buffer, ec);
        if (ec) {
            break;
        }

        const std::string raw_msg = beast::buffers_to_string(buffer.data());
        nlohmann::json parsed;
        try {
            parsed = nlohmann::json::parse(raw_msg);
        } catch (const std::exception&) {
            if (!send_json(ws, {{"stage", "error"}, {"error", "Invalid JSON payload"}})) {
                break;
            }
            continue;
        }

        if (!parsed.is_object() || !parsed.contains("query") || !parsed["query"].is_string()) {
            if (!send_json(ws, {{"stage", "error"}, {"error", "Field 'query' must be a string"}})) {
                break;
            }
            continue;
        }

        std::size_t limit = 10;
        if (parsed.contains("limit") && parsed["limit"].is_number_integer()) {
            const int raw_limit = parsed["limit"].get<int>();
            if (raw_limit >= 1 && raw_limit <= 100) {
                limit = static_cast<std::size_t>(raw_limit);
            }
        }

        const std::string query = parsed["query"].get<std::string>();

        // Stage 1: query_expansion via synchronized OllamaQueue
        llm::ExpansionResult expansion;
        expansion.original = query;
        expansion.expanded_terms = search::index::Tokenizer::tokenize_query(query);
        expansion.used_llm = false;

        if (auto queue = handlers->ollama_queue()) {
            try {
                auto future = queue->enqueue(query);
                expansion = future.get();
            } catch (const std::exception&) {
                // Keep safe fallback to original query tokens.
            }
        }

        const nlohmann::json stage1 = {
            {"stage", "query_expansion"},
            {"data",
             {
                 {"original", expansion.original},
                 {"expanded_terms", expansion.expanded_terms},
             }},
        };
        if (!send_json(ws, stage1)) {
            break;
        }

        // Stage 2: keyword_search with weighted original (1.0) + expanded (0.45) terms
        std::vector<search::index::WeightedTerm> weighted_terms;
        std::unordered_set<std::string> seen;

        const auto original_tokens = search::index::Tokenizer::tokenize_query(query);
        for (const auto& token : original_tokens) {
            if (seen.insert(token).second) {
                weighted_terms.push_back({token, 1.0});
            }
        }
        for (const auto& term : expansion.expanded_terms) {
            const auto cleaned = search::index::Tokenizer::tokenize_query(term);
            for (const auto& token : cleaned) {
                if (seen.insert(token).second) {
                    weighted_terms.push_back({token, 0.45});
                }
            }
        }

        const auto snapshot = handlers->get_index();
        const auto t0 = std::chrono::steady_clock::now();
        const auto results = snapshot->search_weighted(weighted_terms, limit);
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

        const nlohmann::json stage2 = {
            {"stage", "keyword_search"},
            {"data",
             {
                 {"results", std::move(results_json)},
                 {"time_ms", elapsed_ms},
             }},
        };
        if (!send_json(ws, stage2)) {
            break;
        }

        // Stage 3: done
        const nlohmann::json stage3 = {
            {"stage", "done"},
        };
        if (!send_json(ws, stage3)) {
            break;
        }
    }

    ws.close(websocket::close_code::normal, ec);
}

} // namespace server
