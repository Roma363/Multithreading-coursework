#pragma once

#include "llm/llm_provider.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace llm {

class OllamaClient final : public ILlmProvider {
public:
    OllamaClient(std::string base_url, std::string model, int timeout_ms = 15000);

    [[nodiscard]] bool check_health() override;
    [[nodiscard]] ExpansionResult expand_query(std::string_view original_query) override;

    [[nodiscard]] static std::vector<std::string>
    parse_expanded_terms(std::string_view raw_response, std::string_view original_query,
                         std::size_t max_terms = 6);

private:
    std::string base_url_;
    std::string model_;
    int timeout_ms_;
};

} // namespace llm
