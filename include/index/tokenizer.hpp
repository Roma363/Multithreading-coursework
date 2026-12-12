#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace search::index {

struct Token {
    std::string text;
    uint32_t byte_offset = 0;
};

class Tokenizer {
public:
    static std::vector<Token> tokenize(std::string_view text);
    static std::vector<std::string> tokenize_query(std::string_view query);
    static bool is_stop_word(std::string_view word) noexcept;
};

} // namespace search::index
