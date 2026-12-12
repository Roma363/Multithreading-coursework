#pragma once

#include <cstdint>
#include <string>

namespace core {

struct ServerConfig {
    uint16_t port = 8080;
    std::string data_dir = "./data/sample";
    std::string web_dir = "./web";
    std::size_t index_threads = 4;
    std::size_t server_threads = 16;
    std::string ollama_url = "http://localhost:11434";
    std::string ollama_model = "qwen2.5:0.5b";
    int ollama_timeout_ms = 15000;

    static ServerConfig from_env();
    static ServerConfig from_args_and_env(int argc, char* argv[]);
};

} // namespace core
