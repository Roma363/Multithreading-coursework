#include "core/config.hpp"

#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace core {

namespace {

std::string get_env_str(const char* name, const std::string& default_val) {
    if (const char* val = std::getenv(name); val != nullptr && val[0] != '\0') {
        return std::string(val);
    }
    return default_val;
}

template <typename IntT>
IntT parse_positive_int(const std::string& raw, const char* field_name, IntT min_val,
                        IntT max_val) {
    std::size_t pos = 0;
    long long parsed = 0;
    try {
        parsed = std::stoll(raw, &pos);
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string("Invalid integer for ") + field_name + ": " + raw);
    }
    if (pos != raw.size() || parsed < static_cast<long long>(min_val) ||
        parsed > static_cast<long long>(max_val)) {
        throw std::invalid_argument(std::string("Out-of-range value for ") + field_name + ": " +
                                    raw);
    }
    return static_cast<IntT>(parsed);
}

template <typename IntT>
IntT get_env_int(const char* name, IntT default_val, IntT min_val, IntT max_val) {
    if (const char* val = std::getenv(name); val != nullptr && val[0] != '\0') {
        return parse_positive_int<IntT>(std::string(val), name, min_val, max_val);
    }
    return default_val;
}

} // namespace

ServerConfig ServerConfig::from_env() {
    ServerConfig cfg;
    cfg.port = get_env_int<uint16_t>("PORT", cfg.port, 1, std::numeric_limits<uint16_t>::max());
    cfg.data_dir = get_env_str("DATA_DIR", cfg.data_dir);
    cfg.web_dir = get_env_str("WEB_DIR", cfg.web_dir);
    cfg.index_threads = get_env_int<std::size_t>("INDEX_THREADS", cfg.index_threads, 1, 128);
    cfg.server_threads = get_env_int<std::size_t>("SERVER_THREADS", cfg.server_threads, 1, 256);
    cfg.ollama_url = get_env_str("OLLAMA_URL", cfg.ollama_url);
    cfg.ollama_model = get_env_str("OLLAMA_MODEL", cfg.ollama_model);
    cfg.ollama_timeout_ms =
        get_env_int<int>("OLLAMA_TIMEOUT_MS", cfg.ollama_timeout_ms, 100, 300000);
    return cfg;
}

ServerConfig ServerConfig::from_args_and_env(int argc, char* argv[]) {
    ServerConfig cfg = from_env();

    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        auto require_value = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string("Missing value for ") + flag);
            }
            return std::string(argv[++i]);
        };

        if (arg == "--port") {
            cfg.port = parse_positive_int<uint16_t>(require_value("--port"), "--port", 1,
                                                    std::numeric_limits<uint16_t>::max());
        } else if (arg == "--data-dir") {
            cfg.data_dir = require_value("--data-dir");
        } else if (arg == "--web-dir") {
            cfg.web_dir = require_value("--web-dir");
        } else if (arg == "--index-threads") {
            cfg.index_threads = parse_positive_int<std::size_t>(require_value("--index-threads"),
                                                                "--index-threads", 1, 128);
        } else if (arg == "--server-threads") {
            cfg.server_threads = parse_positive_int<std::size_t>(require_value("--server-threads"),
                                                                 "--server-threads", 1, 256);
        } else if (arg == "--ollama-url") {
            cfg.ollama_url = require_value("--ollama-url");
        } else if (arg == "--ollama-model") {
            cfg.ollama_model = require_value("--ollama-model");
        } else if (arg == "--ollama-timeout-ms") {
            cfg.ollama_timeout_ms = parse_positive_int<int>(require_value("--ollama-timeout-ms"),
                                                            "--ollama-timeout-ms", 100, 300000);
        }
    }

    return cfg;
}

} // namespace core
