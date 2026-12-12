#include "index/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>

namespace search::index {

namespace {

constexpr bool is_ascii_alnum(unsigned char ch) noexcept {
    return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9');
}

constexpr char to_ascii_lower(unsigned char ch) noexcept {
    if (ch >= 'A' && ch <= 'Z') {
        return static_cast<char>(ch - 'A' + 'a');
    }
    return static_cast<char>(ch);
}

// Sorted array for O(log N) binary search without heap allocations or hash overhead.
constexpr std::array<std::string_view, 56> kStopWords = {
    "a",    "about", "all",  "an",   "and",  "are",   "as",   "at",   "be",    "been",
    "but",  "by",    "can",  "do",   "for",  "from",  "had",  "has",  "have",  "he",
    "her",  "his",   "if",   "in",   "into", "is",    "it",   "its",  "may",   "more",
    "no",   "not",   "of",   "on",   "one",  "or",    "our",  "out",  "she",   "so",
    "some", "such",  "than", "that", "the",  "their", "them", "then", "there", "these",
    "they", "this",  "to",   "was",  "we",   "with",
};

} // namespace

bool Tokenizer::is_stop_word(std::string_view word) noexcept {
    return std::binary_search(kStopWords.begin(), kStopWords.end(), word);
}

std::vector<Token> Tokenizer::tokenize(std::string_view text) {
    std::vector<Token> tokens;
    tokens.reserve(text.size() / 6);

    const std::size_t n = text.size();
    std::size_t i = 0;
    std::string buffer;
    buffer.reserve(32);

    while (i < n) {
        while (i < n && !is_ascii_alnum(static_cast<unsigned char>(text[i]))) {
            ++i;
        }
        if (i >= n) {
            break;
        }

        const std::size_t start = i;
        buffer.clear();
        while (i < n && is_ascii_alnum(static_cast<unsigned char>(text[i]))) {
            buffer.push_back(to_ascii_lower(static_cast<unsigned char>(text[i])));
            ++i;
        }

        if (buffer.size() >= 2 && !is_stop_word(buffer)) {
            tokens.push_back(Token{buffer, static_cast<uint32_t>(start)});
        }
    }

    return tokens;
}

std::vector<std::string> Tokenizer::tokenize_query(std::string_view query) {
    auto raw_tokens = tokenize(query);
    std::vector<std::string> terms;
    terms.reserve(raw_tokens.size());
    for (auto& tok : raw_tokens) {
        terms.push_back(std::move(tok.text));
    }
    return terms;
}

} // namespace search::index
