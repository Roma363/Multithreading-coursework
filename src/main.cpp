#include "core/config.hpp"
#include "index/inverted_index.hpp"
#include "llm/ollama_client.hpp"
#include "llm/ollama_queue.hpp"
#include "server/api_handlers.hpp"
#include "server/http_server.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <thread>

namespace {

std::atomic<bool> g_shutdown_requested{false};

void handle_signal(int /*signum*/) {
    g_shutdown_requested.store(true, std::memory_order_release);
}

} // namespace

int main(int argc, char* argv[]) {
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    std::signal(SIGPIPE, SIG_IGN);

    try {
        const auto cfg = core::ServerConfig::from_args_and_env(argc, argv);

        std::cout << "[search_server] Starting with configuration:\n"
                  << "  port: " << cfg.port << "\n"
                  << "  data_dir: " << cfg.data_dir << "\n"
                  << "  web_dir: " << cfg.web_dir << "\n"
                  << "  index_threads: " << cfg.index_threads << "\n"
                  << "  server_threads: " << cfg.server_threads << "\n"
                  << "  ollama_url: " << cfg.ollama_url << "\n"
                  << "  ollama_model: " << cfg.ollama_model << "\n"
                  << "  ollama_timeout_ms: " << cfg.ollama_timeout_ms << std::endl;

        auto ollama_client = std::make_shared<llm::OllamaClient>(cfg.ollama_url, cfg.ollama_model,
                                                                 cfg.ollama_timeout_ms);
        auto ollama_queue = std::make_shared<llm::OllamaQueue>(ollama_client);

        auto initial_index = std::make_shared<search::index::InvertedIndex>();
        if (std::filesystem::exists(cfg.data_dir)) {
            std::cout << "[search_server] Building initial index from " << cfg.data_dir << " using "
                      << cfg.index_threads << " threads..." << std::endl;
            initial_index->build(cfg.data_dir, cfg.index_threads);
            std::cout << "[search_server] Indexed " << initial_index->document_count()
                      << " documents (" << initial_index->unique_terms() << " unique terms) in "
                      << initial_index->build_time_ms() << " ms" << std::endl;
        } else {
            std::cerr << "[search_server] Warning: data_dir does not exist: " << cfg.data_dir
                      << "; starting with empty index." << std::endl;
        }

        auto handlers = std::make_shared<server::ApiHandlers>(cfg.data_dir, cfg.web_dir,
                                                              initial_index, ollama_queue);

        const std::size_t ws_threads = std::max<std::size_t>(4, cfg.server_threads / 2);
        server::HttpServer http_server(cfg.port, cfg.server_threads, ws_threads, handlers);
        http_server.start();

        std::cout << "[search_server] Listening on http://0.0.0.0:" << http_server.port()
                  << " (REST + WS /ws/search)" << std::endl;

        while (!g_shutdown_requested.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }

        std::cout << "[search_server] Shutdown signal received, stopping..." << std::endl;
        http_server.stop();
        ollama_queue->shutdown();
        std::cout << "[search_server] Stopped cleanly." << std::endl;
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[search_server] Fatal error: " << ex.what() << std::endl;
        return 1;
    }
}
