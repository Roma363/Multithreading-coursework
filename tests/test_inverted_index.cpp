#include "index/inverted_index.hpp"
#include "index/tokenizer.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

class TempDatasetDir {
public:
    TempDatasetDir() {
        const auto unique_suffix =
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        path_ = std::filesystem::temp_directory_path() / ("search_engine_test_" + unique_suffix);
        std::filesystem::create_directories(path_);
    }

    ~TempDatasetDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }

    void add_file(const std::string& name, const std::string& content) const {
        std::ofstream out(path_ / name, std::ios::out | std::ios::binary);
        out << content;
    }

    [[nodiscard]] const std::filesystem::path& path() const noexcept {
        return path_;
    }

private:
    std::filesystem::path path_;
};

TEST(TokenizerTest, LowercasesSplitsTracksOffsetsAndFiltersStopWords) {
    const std::string text = "The ThreadPool uses std::mutex and C++20 atomics!";
    const auto tokens = search::index::Tokenizer::tokenize(text);

    ASSERT_EQ(tokens.size(), 6U);
    EXPECT_EQ(tokens[0].text, "threadpool");
    EXPECT_EQ(tokens[0].byte_offset, 4U);
    EXPECT_EQ(tokens[1].text, "uses");
    EXPECT_EQ(tokens[2].text, "std");
    EXPECT_EQ(tokens[3].text, "mutex");
    EXPECT_EQ(tokens[4].text, "20");
    EXPECT_EQ(tokens[5].text, "atomics");
}

TEST(InvertedIndexTest, SingleAndMultiThreadedBuildsProduceIdenticalResults) {
    const std::filesystem::path sample_dir = std::filesystem::path(SOURCE_DIR) / "data" / "sample";
    ASSERT_TRUE(std::filesystem::exists(sample_dir));

    search::index::InvertedIndex idx_single;
    idx_single.build(sample_dir, 1);

    search::index::InvertedIndex idx_multi;
    idx_multi.build(sample_dir, 8);

    EXPECT_GE(idx_single.document_count(), 50U);
    EXPECT_EQ(idx_single.document_count(), idx_multi.document_count());
    EXPECT_EQ(idx_single.unique_terms(), idx_multi.unique_terms());
    EXPECT_EQ(idx_single.threads_used(), 1U);
    EXPECT_EQ(idx_multi.threads_used(), 8U);
    EXPECT_GE(idx_multi.build_time_ms(), 0.0);

    const std::vector<std::string> queries = {
        "thread pool mutex condition variable",
        "bm25 inverted index posting list",
        "websocket streaming ollama query expansion",
        "false sharing cache line alignas",
    };

    for (const auto& q : queries) {
        const auto res1 = idx_single.search(q, 10);
        const auto res8 = idx_multi.search(q, 10);

        ASSERT_FALSE(res1.empty()) << "Expected results for query: " << q;
        ASSERT_EQ(res1.size(), res8.size());

        for (std::size_t i = 0; i < res1.size(); ++i) {
            EXPECT_EQ(res1[i].doc_id, res8[i].doc_id);
            EXPECT_NEAR(res1[i].score, res8[i].score, 1e-9);
            EXPECT_GT(res1[i].score, 0.0);
            EXPECT_LE(res1[i].score, 1.0);
            EXPECT_FALSE(res1[i].snippet.empty());
        }
    }
}

TEST(InvertedIndexTest, Bm25RanksRelevantDocumentsHigherAndExtractsSnippet) {
    TempDatasetDir dir;
    dir.add_file("doc_high_tf.txt",
                 "ThreadSanitizer detects data races. ThreadSanitizer instruments memory accesses "
                 "to prove thread safety without data races.");
    dir.add_file("doc_low_tf.txt",
                 "Compilers optimize code and run static analysis. ThreadSanitizer is mentioned "
                 "briefly here alongside many unrelated compiler optimization paragraphs about "
                 "register allocation, instruction scheduling, and loop unrolling.");
    dir.add_file("doc_unrelated.txt",
                 "Distributed consensus algorithms like Raft elect leaders using quorum votes.");

    search::index::InvertedIndex idx;
    idx.build(dir.path(), 2);

    EXPECT_EQ(idx.document_count(), 3U);

    const auto results = idx.search("threadsanitizer data races", 5);
    ASSERT_EQ(results.size(), 2U);
    EXPECT_EQ(results[0].doc_id, "doc_high_tf.txt");
    EXPECT_EQ(results[1].doc_id, "doc_low_tf.txt");
    EXPECT_GT(results[0].score, results[1].score);
    EXPECT_NE(results[0].snippet.find("ThreadSanitizer"), std::string::npos);
}

TEST(InvertedIndexTest, WeightedSearchPrioritizesOriginalTermsOverExpandedTerms) {
    TempDatasetDir dir;
    dir.add_file("exact_match.txt",
                 "Mutex synchronization prevents data races in concurrent C++ applications.");
    dir.add_file("synonym_match.txt",
                 "Locking primitives coordinate parallel execution across threads.");

    search::index::InvertedIndex idx;
    idx.build(dir.path(), 2);

    const std::vector<search::index::WeightedTerm> weighted = {
        {"mutex", 1.0},
        {"locking", 0.45},
    };
    const auto results = idx.search_weighted(weighted, 5);
    ASSERT_EQ(results.size(), 2U);
    EXPECT_EQ(results[0].doc_id, "exact_match.txt");
    EXPECT_EQ(results[1].doc_id, "synonym_match.txt");
    EXPECT_GT(results[0].score, results[1].score);
}

TEST(InvertedIndexTest, HandlesEdgeCasesGracefully) {
    TempDatasetDir dir;
    dir.add_file("sample.txt", "Parallel search engines use inverted indexes.");

    search::index::InvertedIndex idx;
    EXPECT_THROW(idx.build(dir.path(), 0), std::invalid_argument);
    EXPECT_THROW(idx.build(dir.path() / "nonexistent_dir", 2), std::invalid_argument);

    idx.build(dir.path(), 2);
    EXPECT_TRUE(idx.search("", 10).empty());
    EXPECT_TRUE(idx.search("the and of to", 10).empty());
    EXPECT_TRUE(idx.search("nonexistenttermxyz", 10).empty());
    EXPECT_TRUE(idx.search("parallel", 0).empty());
}

TEST(InvertedIndexTest, ConcurrentSearchesAreThreadSafeUnderTsan) {
    const std::filesystem::path sample_dir = std::filesystem::path(SOURCE_DIR) / "data" / "sample";
    search::index::InvertedIndex idx;
    idx.build(sample_dir, 4);

    constexpr int kReaderThreads = 8;
    std::vector<std::thread> readers;
    readers.reserve(kReaderThreads);

    const std::vector<std::string> queries = {
        "thread pool",
        "bm25 ranking",
        "docker compose",
        "linux epoll",
    };

    for (int t = 0; t < kReaderThreads; ++t) {
        readers.emplace_back([&, t]() {
            for (int i = 0; i < 50; ++i) {
                const auto& q = queries[static_cast<std::size_t>((t + i) % queries.size())];
                const auto results = idx.search(q, 5);
                EXPECT_FALSE(results.empty());
            }
        });
    }

    for (auto& reader : readers) {
        reader.join();
    }
}

} // namespace
