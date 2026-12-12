#pragma once

#include "index/inverted_index.hpp"
#include "llm/ollama_queue.hpp"

#include <boost/beast/http.hpp>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>

namespace server {

namespace http = boost::beast::http;

class ApiHandlers {
public:
    ApiHandlers(std::filesystem::path data_dir, std::filesystem::path web_dir,
                std::shared_ptr<const search::index::InvertedIndex> initial_index,
                std::shared_ptr<llm::OllamaQueue> ollama_queue);

    void set_index(std::shared_ptr<const search::index::InvertedIndex> new_index);
    [[nodiscard]] std::shared_ptr<const search::index::InvertedIndex> get_index() const;
    [[nodiscard]] std::shared_ptr<llm::OllamaQueue> ollama_queue() const noexcept;

    [[nodiscard]] http::response<http::string_body>
    handle_request(const http::request<http::string_body>& req);

private:
    http::response<http::string_body> handle_health(const http::request<http::string_body>& req);
    http::response<http::string_body> handle_stats(const http::request<http::string_body>& req);
    http::response<http::string_body> handle_index(const http::request<http::string_body>& req);
    http::response<http::string_body> handle_search(const http::request<http::string_body>& req);
    http::response<http::string_body> handle_static(const http::request<http::string_body>& req,
                                                    const std::string& path);

    static http::response<http::string_body> make_json_response(http::status status,
                                                                const std::string& body,
                                                                unsigned version, bool keep_alive);
    static http::response<http::string_body> make_error_response(http::status status,
                                                                 const std::string& message,
                                                                 unsigned version, bool keep_alive);

    std::filesystem::path data_dir_;
    std::filesystem::path web_dir_;
    std::shared_ptr<llm::OllamaQueue> ollama_queue_;

    mutable std::mutex index_ptr_mutex_;
    std::shared_ptr<const search::index::InvertedIndex> index_;
    std::mutex rebuild_mutex_;
};

} // namespace server
