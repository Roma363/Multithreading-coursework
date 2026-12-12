#include "index/inverted_index.hpp"

#include "core/thread_pool.hpp"
#include "index/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace search::index {

namespace {

struct LocalTermStats {
    uint32_t tf = 0;
    uint32_t first_offset = 0;
};

constexpr double kBm25K1 = 1.2;
constexpr double kBm25B = 0.75;
constexpr double kScoreNormalizationK = 1.5;

std::string read_file_contents(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::in | std::ios::binary);
    if (!in.is_open()) {
        return {};
    }
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size <= 0) {
        return {};
    }
    std::string content(static_cast<std::size_t>(size), '\0');
    in.seekg(0, std::ios::beg);
    in.read(content.data(), size);
    return content;
}

} // namespace

void InvertedIndex::build(const std::filesystem::path& data_dir, std::size_t num_threads) {
    if (num_threads == 0) {
        throw std::invalid_argument("InvertedIndex::build requires at least 1 thread");
    }
    if (!std::filesystem::exists(data_dir) || !std::filesystem::is_directory(data_dir)) {
        throw std::invalid_argument("Data directory does not exist: " + data_dir.string());
    }

    const auto start_time = std::chrono::steady_clock::now();

    postings_.clear();
    doc_store_.clear();
    threads_used_ = num_threads;

    struct FileEntry {
        std::string rel_id;
        std::filesystem::path full_path;
    };

    std::vector<FileEntry> files;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(data_dir)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        if (entry.path().extension() != ".txt") {
            continue;
        }
        std::string rel = std::filesystem::relative(entry.path(), data_dir).generic_string();
        files.push_back(FileEntry{std::move(rel), entry.path()});
    }

    std::sort(files.begin(), files.end(),
              [](const FileEntry& a, const FileEntry& b) { return a.rel_id < b.rel_id; });

    core::ThreadPool pool(num_threads);
    for (const auto& file : files) {
        pool.submit([this, rel_id = file.rel_id, full_path = file.full_path]() {
            const std::string content = read_file_contents(full_path);
            const auto tokens = Tokenizer::tokenize(content);

            std::unordered_map<std::string, LocalTermStats> local_terms;
            local_terms.reserve(tokens.size() / 2 + 1);

            for (const auto& token : tokens) {
                auto [it, inserted] =
                    local_terms.emplace(token.text, LocalTermStats{1U, token.byte_offset});
                if (!inserted) {
                    ++it->second.tf;
                }
            }

            const uint32_t internal_id =
                doc_store_.add_document(rel_id, full_path, static_cast<uint32_t>(tokens.size()));

            for (const auto& [term, stats] : local_terms) {
                postings_.upsert(term, [internal_id, stats](std::vector<Posting>& list) {
                    list.push_back(Posting{internal_id, stats.tf, stats.first_offset});
                });
            }
        });
    }

    pool.wait_all();

    const auto end_time = std::chrono::steady_clock::now();
    build_time_ms_ = std::chrono::duration<double, std::milli>(end_time - start_time).count();
}

std::vector<SearchResult> InvertedIndex::search(std::string_view query, std::size_t limit) const {
    const auto terms = Tokenizer::tokenize_query(query);
    if (terms.empty() || limit == 0) {
        return {};
    }

    std::vector<WeightedTerm> weighted;
    weighted.reserve(terms.size());
    for (const auto& term : terms) {
        weighted.push_back(WeightedTerm{term, 1.0});
    }
    return search_weighted(weighted, limit);
}

std::vector<SearchResult>
InvertedIndex::search_weighted(const std::vector<WeightedTerm>& weighted_terms,
                               std::size_t limit) const {
    const std::size_t total_docs = doc_store_.size();
    if (total_docs == 0 || weighted_terms.empty() || limit == 0) {
        return {};
    }

    // Normalize and deduplicate terms while keeping the highest weight for each term.
    std::unordered_map<std::string, double> unique_weights;
    unique_weights.reserve(weighted_terms.size());
    for (const auto& wt : weighted_terms) {
        if (wt.weight <= 0.0) {
            continue;
        }
        const auto normalized = Tokenizer::tokenize_query(wt.term);
        for (const auto& token : normalized) {
            auto [it, inserted] = unique_weights.emplace(token, wt.weight);
            if (!inserted && wt.weight > it->second) {
                it->second = wt.weight;
            }
        }
    }

    if (unique_weights.empty()) {
        return {};
    }

    const double avgdl = std::max(doc_store_.average_doc_length(), 1.0);
    const double n_docs = static_cast<double>(total_docs);

    struct CandidateScore {
        double raw_score = 0.0;
        double best_term_contrib = -1.0;
        uint32_t best_offset = 0;
    };

    std::unordered_map<uint32_t, CandidateScore> doc_scores;

    for (const auto& [term, weight] : unique_weights) {
        postings_.read(term, [&](const std::vector<Posting>& list) {
            if (list.empty()) {
                return;
            }
            const double df = static_cast<double>(list.size());
            const double idf = std::log(1.0 + (n_docs - df + 0.5) / (df + 0.5));

            for (const auto& posting : list) {
                const auto doc_opt = doc_store_.get(posting.doc_id);
                if (!doc_opt.has_value()) {
                    continue;
                }
                const double tf = static_cast<double>(posting.tf);
                const double dl = static_cast<double>(doc_opt->token_count);
                const double denom = tf + kBm25K1 * (1.0 - kBm25B + kBm25B * (dl / avgdl));
                const double contrib = weight * idf * (tf * (kBm25K1 + 1.0)) / denom;

                auto& candidate = doc_scores[posting.doc_id];
                candidate.raw_score += contrib;
                if (contrib > candidate.best_term_contrib ||
                    (contrib == candidate.best_term_contrib &&
                     posting.first_byte_offset < candidate.best_offset)) {
                    candidate.best_term_contrib = contrib;
                    candidate.best_offset = posting.first_byte_offset;
                }
            }
        });
    }

    if (doc_scores.empty()) {
        return {};
    }

    struct RankedCandidate {
        DocumentInfo doc;
        double score = 0.0;
        uint32_t offset = 0;
    };

    std::vector<RankedCandidate> ranked;
    ranked.reserve(doc_scores.size());

    for (const auto& [internal_id, cand] : doc_scores) {
        const auto doc_opt = doc_store_.get(internal_id);
        if (!doc_opt.has_value()) {
            continue;
        }
        const double normalized_score = cand.raw_score / (cand.raw_score + kScoreNormalizationK);
        ranked.push_back(RankedCandidate{*doc_opt, normalized_score, cand.best_offset});
    }

    const std::size_t result_count = std::min(limit, ranked.size());
    std::partial_sort(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(result_count),
                      ranked.end(), [](const RankedCandidate& a, const RankedCandidate& b) {
                          if (std::abs(a.score - b.score) > 1e-12) {
                              return a.score > b.score;
                          }
                          return a.doc.doc_id < b.doc.doc_id;
                      });

    std::vector<SearchResult> results;
    results.reserve(result_count);
    for (std::size_t i = 0; i < result_count; ++i) {
        const auto& item = ranked[i];
        results.push_back(SearchResult{item.doc.doc_id, item.score,
                                       extract_snippet(item.doc.full_path, item.offset)});
    }
    return results;
}

std::size_t InvertedIndex::document_count() const {
    return doc_store_.size();
}

double InvertedIndex::build_time_ms() const noexcept {
    return build_time_ms_;
}

std::size_t InvertedIndex::threads_used() const noexcept {
    return threads_used_;
}

std::size_t InvertedIndex::unique_terms() const {
    return postings_.size();
}

std::string InvertedIndex::extract_snippet(const std::filesystem::path& file_path,
                                           uint32_t byte_offset) {
    std::ifstream in(file_path, std::ios::in | std::ios::binary);
    if (!in.is_open()) {
        return {};
    }

    in.seekg(0, std::ios::end);
    const std::streamoff file_size = in.tellg();
    if (file_size <= 0) {
        return {};
    }

    constexpr std::streamoff kContextBefore = 60;
    constexpr std::streamoff kWindowSize = 220;

    const std::streamoff offset = std::min(static_cast<std::streamoff>(byte_offset), file_size - 1);
    const std::streamoff start = std::max<std::streamoff>(0, offset - kContextBefore);
    const std::streamoff length = std::min<std::streamoff>(kWindowSize, file_size - start);

    std::string raw(static_cast<std::size_t>(length), '\0');
    in.seekg(start, std::ios::beg);
    in.read(raw.data(), length);
    const std::streamsize bytes_read = in.gcount();
    raw.resize(static_cast<std::size_t>(std::max<std::streamsize>(0, bytes_read)));

    // Normalize whitespace for clean single-line snippets.
    std::string cleaned;
    cleaned.reserve(raw.size() + 8);
    bool prev_space = true;
    for (unsigned char ch : raw) {
        if (ch == '\r' || ch == '\n' || ch == '\t' || ch == ' ') {
            if (!prev_space) {
                cleaned.push_back(' ');
                prev_space = true;
            }
        } else if (ch >= 32 && ch < 127) {
            cleaned.push_back(static_cast<char>(ch));
            prev_space = false;
        }
    }
    if (!cleaned.empty() && cleaned.back() == ' ') {
        cleaned.pop_back();
    }

    if (start > 0 && !cleaned.empty()) {
        const auto first_space = cleaned.find(' ');
        if (first_space != std::string::npos && first_space < 24) {
            cleaned.erase(0, first_space + 1);
        }
        cleaned = "..." + cleaned;
    }

    if (start + length < file_size && !cleaned.empty()) {
        const auto last_space = cleaned.rfind(' ');
        if (last_space != std::string::npos && cleaned.size() - last_space < 24) {
            cleaned.erase(last_space);
        }
        cleaned += "...";
    }

    return cleaned;
}

} // namespace search::index
