#include "core/config.hpp"

#include <exception>
#include <iostream>

int main(int argc, char* argv[]) {
    try {
        const auto cfg = core::ServerConfig::from_args_and_env(argc, argv);
        std::cout << "search_server initialized\n"
                  << "  port: " << cfg.port << "\n"
                  << "  data_dir: " << cfg.data_dir << "\n"
                  << "  web_dir: " << cfg.web_dir << "\n"
                  << "  index_threads: " << cfg.index_threads << "\n"
                  << "  server_threads: " << cfg.server_threads << "\n"
                  << "  ollama_url: " << cfg.ollama_url << "\n"
                  << "  ollama_model: " << cfg.ollama_model << "\n"
                  << "  ollama_timeout_ms: " << cfg.ollama_timeout_ms << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Configuration error: " << ex.what() << "\n";
        return 1;
    }
}
