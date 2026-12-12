#pragma once

#include "index/concurrent_hash_map.hpp"
#include "index/document_store.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace search::index {

struct Posting {
    uint32_t doc_id = 0;
    uint32_t tf = 0;
    uint32_t first_byte_offset = 0;
};

static_assert(sizeof(Posting) == 12, "Posting must stay compact (12 bytes)");

struct SearchResult {
    std::string doc_id;
    double score = 0.0;
    std::string snippet;
};

struct WeightedTerm {
    std::string term;
    double weight = 1.0;
};

class InvertedIndex {
public:
    InvertedIndex() = default;

    InvertedIndex(const InvertedIndex&) = delete;
    InvertedIndex& operator=(const InvertedIndex&) = delete;
    InvertedIndex(InvertedIndex&&) = delete;
    InvertedIndex& operator=(InvertedIndex&&) = delete;

    void build(const std::filesystem::path& data_dir, std::size_t num_threads);

    [[nodiscard]] std::vector<SearchResult> search(std::string_view query,
                                                   std::size_t limit = 10) const;

    [[nodiscard]] std::vector<SearchResult>
    search_weighted(const std::vector<WeightedTerm>& weighted_terms, std::size_t limit = 10) const;

    [[nodiscard]] std::size_t document_count() const;
    [[nodiscard]] double build_time_ms() const noexcept;
    [[nodiscard]] std::size_t threads_used() const noexcept;
    [[nodiscard]] std::size_t unique_terms() const;

private:
    static std::string extract_snippet(const std::filesystem::path& file_path,
                                       uint32_t byte_offset);

    ConcurrentHashMap<std::string, std::vector<Posting>, 64> postings_;
    DocumentStore doc_store_;
    double build_time_ms_ = 0.0;
    std::size_t threads_used_ = 0;
};

} // namespace search::index
