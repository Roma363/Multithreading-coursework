#include "llm/ollama_client.hpp"

#include "index/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <curl/curl.h>
#include <nlohmann/json.hpp>
#include <unordered_set>
#include <utility>

namespace llm {

namespace {

class CurlGlobalInit {
public:
    CurlGlobalInit() {
        curl_global_init(CURL_GLOBAL_DEFAULT);
    }

    ~CurlGlobalInit() {
        curl_global_cleanup();
    }

    CurlGlobalInit(const CurlGlobalInit&) = delete;
    CurlGlobalInit& operator=(const CurlGlobalInit&) = delete;
};

void ensure_curl_initialized() {
    static const CurlGlobalInit kInit;
    (void)kInit;
}

class CurlHandle {
public:
    CurlHandle() : handle_(curl_easy_init()) {}

    ~CurlHandle() {
        if (handle_ != nullptr) {
            curl_easy_cleanup(handle_);
        }
    }

    CurlHandle(const CurlHandle&) = delete;
    CurlHandle& operator=(const CurlHandle&) = delete;

    [[nodiscard]] CURL* get() const noexcept {
        return handle_;
    }

private:
    CURL* handle_ = nullptr;
};

class CurlSlist {
public:
    ~CurlSlist() {
        if (list_ != nullptr) {
            curl_slist_free_all(list_);
        }
    }

    void append(const char* header) {
        list_ = curl_slist_append(list_, header);
    }

    [[nodiscard]] curl_slist* get() const noexcept {
        return list_;
    }

private:
    curl_slist* list_ = nullptr;
};

std::size_t write_to_string(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
    const std::size_t total = size * nmemb;
    auto* out = static_cast<std::string*>(userdata);
    out->append(ptr, total);
    return total;
}

std::string strip_trailing_slash(std::string url) {
    while (!url.empty() && url.back() == '/') {
        url.pop_back();
    }
    return url;
}

std::string build_expansion_prompt(std::string_view query) {
    std::string prompt;
    prompt.reserve(query.size() + 200);
    prompt += "Generate 5 concise English search keywords or synonyms related to the query below. ";
    prompt += "Respond ONLY with a JSON array of single lowercase words, without explanations.\n";
    prompt += "Query: ";
    prompt += query;
    return prompt;
}

} // namespace

OllamaClient::OllamaClient(std::string base_url, std::string model, int timeout_ms)
    : base_url_(strip_trailing_slash(std::move(base_url))), model_(std::move(model)),
      timeout_ms_(timeout_ms > 0 ? timeout_ms : 15000) {
    ensure_curl_initialized();
}

bool OllamaClient::check_health() {
    ensure_curl_initialized();
    CurlHandle curl;
    if (curl.get() == nullptr) {
        return false;
    }

    const std::string url = base_url_ + "/api/tags";
    std::string response_body;

    curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl.get(), CURLOPT_HTTPGET, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, write_to_string);
    curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &response_body);
    curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT_MS, 1000L);
    curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT_MS, 1500L);
    curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);

    const CURLcode rc = curl_easy_perform(curl.get());
    if (rc != CURLE_OK) {
        return false;
    }

    long http_code = 0;
    curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &http_code);
    return http_code >= 200 && http_code < 300;
}

ExpansionResult OllamaClient::expand_query(std::string_view original_query) {
    ExpansionResult fallback;
    fallback.original = std::string(original_query);
    fallback.expanded_terms = search::index::Tokenizer::tokenize_query(original_query);
    fallback.used_llm = false;

    if (original_query.empty()) {
        return fallback;
    }

    ensure_curl_initialized();
    CurlHandle curl;
    if (curl.get() == nullptr) {
        return fallback;
    }

    const nlohmann::json payload = {
        {"model", model_},
        {"prompt", build_expansion_prompt(original_query)},
        {"stream", false},
        {"options", {{"temperature", 0.2}, {"num_predict", 64}}},
    };
    const std::string body = payload.dump();
    const std::string url = base_url_ + "/api/generate";

    CurlSlist headers;
    headers.append("Content-Type: application/json");

    std::string response_body;
    curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl.get(), CURLOPT_POST, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers.get());
    curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDS, body.c_str());
    curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDSIZE, static_cast<long>(body.size()));
    curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, write_to_string);
    curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &response_body);
    curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT_MS,
                     static_cast<long>(std::min(timeout_ms_, 3000)));
    curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT_MS, static_cast<long>(timeout_ms_));
    curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);

    const CURLcode rc = curl_easy_perform(curl.get());
    if (rc != CURLE_OK) {
        return fallback;
    }

    long http_code = 0;
    curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &http_code);
    if (http_code < 200 || http_code >= 300) {
        return fallback;
    }

    try {
        const auto parsed = nlohmann::json::parse(response_body);
        if (!parsed.contains("response") || !parsed["response"].is_string()) {
            return fallback;
        }

        const std::string raw_text = parsed["response"].get<std::string>();
        auto expanded = parse_expanded_terms(raw_text, original_query);
        if (expanded.empty()) {
            return fallback;
        }

        ExpansionResult result;
        result.original = std::string(original_query);
        result.expanded_terms = std::move(expanded);
        result.used_llm = true;
        return result;
    } catch (...) {
        return fallback;
    }
}

std::vector<std::string> OllamaClient::parse_expanded_terms(std::string_view raw_response,
                                                            std::string_view original_query,
                                                            std::size_t max_terms) {
    std::vector<std::string> candidates;

    // 1. Try parsing a JSON array embedded in the response (e.g. ["mutex", "lock", ...]).
    const std::size_t open_bracket = raw_response.find('[');
    const std::size_t close_bracket = raw_response.rfind(']');
    if (open_bracket != std::string_view::npos && close_bracket != std::string_view::npos &&
        close_bracket > open_bracket) {
        try {
            const auto arr = nlohmann::json::parse(
                raw_response.substr(open_bracket, close_bracket - open_bracket + 1));
            if (arr.is_array()) {
                for (const auto& item : arr) {
                    if (item.is_string()) {
                        candidates.push_back(item.get<std::string>());
                    }
                }
            }
        } catch (...) {
            candidates.clear();
        }
    }

    // 2. Fallback: split comma/newline/semicolon-separated text.
    if (candidates.empty()) {
        std::string current;
        for (const char ch : raw_response) {
            if (ch == ',' || ch == '\n' || ch == '\r' || ch == ';') {
                if (!current.empty()) {
                    candidates.push_back(std::move(current));
                    current.clear();
                }
            } else {
                current.push_back(ch);
            }
        }
        if (!current.empty()) {
            candidates.push_back(std::move(current));
        }
    }

    const auto original_tokens = search::index::Tokenizer::tokenize_query(original_query);
    std::unordered_set<std::string> seen(original_tokens.begin(), original_tokens.end());

    std::vector<std::string> result;
    result.reserve(max_terms);

    for (const auto& candidate : candidates) {
        const auto tokens = search::index::Tokenizer::tokenize_query(candidate);
        for (const auto& token : tokens) {
            if (seen.insert(token).second) {
                result.push_back(token);
                if (result.size() >= max_terms) {
                    return result;
                }
            }
        }
    }

    return result;
}

} // namespace llm
