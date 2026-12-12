#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace llm {

struct ExpansionResult {
    std::string original;
    std::vector<std::string> expanded_terms;
    bool used_llm = false;
};

class ILlmProvider {
public:
    virtual ~ILlmProvider() = default;

    [[nodiscard]] virtual bool check_health() = 0;
    [[nodiscard]] virtual ExpansionResult expand_query(std::string_view original_query) = 0;
};

} // namespace llm
