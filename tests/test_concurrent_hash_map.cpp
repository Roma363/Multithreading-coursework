#include "index/concurrent_hash_map.hpp"

#include <atomic>
#include <cstddef>
#include <gtest/gtest.h>
#include <string>
#include <thread>
#include <vector>

namespace {

struct ConstantHash {
    std::size_t operator()(const std::string&) const noexcept {
        return 42U;
    }
};

TEST(ConcurrentHashMapTest, BasicInsertFindUpdateEraseAndClear) {
    search::index::ConcurrentHashMap<std::string, int> map;
    EXPECT_TRUE(map.empty());
    EXPECT_EQ(map.size(), 0U);
    EXPECT_EQ(map.shard_count(), 64U);

    map.insert_or_assign("alpha", 10);
    map.insert_or_assign("beta", 20);
    EXPECT_EQ(map.size(), 2U);

    EXPECT_EQ(map.find_copy("alpha"), 10);
    EXPECT_EQ(map.find_copy("beta"), 20);
    EXPECT_EQ(map.find_copy("gamma"), std::nullopt);

    map.upsert("alpha", [](int& val) { val += 5; });
    EXPECT_EQ(map.find_copy("alpha"), 15);

    int observed = 0;
    EXPECT_TRUE(map.read("alpha", [&observed](const int& val) { observed = val; }));
    EXPECT_EQ(observed, 15);
    EXPECT_FALSE(map.read("missing", [&observed](const int& val) { observed = val; }));

    EXPECT_TRUE(map.erase("alpha"));
    EXPECT_FALSE(map.erase("alpha"));
    EXPECT_EQ(map.size(), 1U);
    EXPECT_EQ(map.find_copy("alpha"), std::nullopt);

    map.clear();
    EXPECT_TRUE(map.empty());
    EXPECT_EQ(map.size(), 0U);
}

TEST(ConcurrentHashMapTest, HandlesHeavyCollisionsAndLocalRehashing) {
    search::index::ConcurrentHashMap<std::string, int, 4, ConstantHash> map(8);

    constexpr int kCount = 500;
    for (int i = 0; i < kCount; ++i) {
        map.insert_or_assign("key_" + std::to_string(i), i * 3);
    }

    EXPECT_EQ(map.size(), static_cast<std::size_t>(kCount));
    for (int i = 0; i < kCount; ++i) {
        const auto val = map.find_copy("key_" + std::to_string(i));
        ASSERT_TRUE(val.has_value());
        EXPECT_EQ(*val, i * 3);
    }

    for (int i = 0; i < kCount; i += 2) {
        EXPECT_TRUE(map.erase("key_" + std::to_string(i)));
    }
    EXPECT_EQ(map.size(), static_cast<std::size_t>(kCount / 2));

    for (int i = 1; i < kCount; i += 2) {
        EXPECT_EQ(map.find_copy("key_" + std::to_string(i)), i * 3);
    }
}

TEST(ConcurrentHashMapTest, MultithreadedWritersAndReadersWithActiveRehashing) {
    // Small initial bucket count forces many concurrent local rehashes across all shards.
    search::index::ConcurrentHashMap<std::string, std::vector<int>, 64> map(8);

    constexpr int kWriters = 8;
    constexpr int kReaders = 8;
    constexpr int kKeysPerWriter = 1500;

    std::atomic<bool> writers_done{false};
    std::atomic<std::size_t> successful_reads{0};

    std::vector<std::thread> writers;
    std::vector<std::thread> readers;
    writers.reserve(kWriters);
    readers.reserve(kReaders);

    for (int w = 0; w < kWriters; ++w) {
        writers.emplace_back([&, w]() {
            for (int i = 0; i < kKeysPerWriter; ++i) {
                const std::string unique_key = "w" + std::to_string(w) + "_k" + std::to_string(i);
                map.upsert(unique_key, [w](std::vector<int>& vec) { vec.push_back(w); });

                // Also hammer a shared keyspace across all writers to stress shard contention.
                const std::string shared_key = "shared_" + std::to_string(i % 128);
                map.upsert(shared_key, [w](std::vector<int>& vec) { vec.push_back(w); });
            }
        });
    }

    for (int r = 0; r < kReaders; ++r) {
        readers.emplace_back([&, r]() {
            int iter = 0;
            while (!writers_done.load(std::memory_order_acquire) || iter < 200) {
                const std::string shared_key = "shared_" + std::to_string((iter + r) % 128);
                map.read(shared_key, [&](const std::vector<int>& vec) {
                    if (!vec.empty()) {
                        successful_reads.fetch_add(1, std::memory_order_relaxed);
                    }
                });
                const std::string probe = "w" + std::to_string(r % kWriters) + "_k" +
                                          std::to_string(iter % kKeysPerWriter);
                const auto copy = map.find_copy(probe);
                if (copy.has_value()) {
                    successful_reads.fetch_add(1, std::memory_order_relaxed);
                }
                ++iter;
            }
        });
    }

    for (auto& writer : writers) {
        writer.join();
    }
    writers_done.store(true, std::memory_order_release);

    for (auto& reader : readers) {
        reader.join();
    }

    const std::size_t expected_unique_keys =
        static_cast<std::size_t>(kWriters) * static_cast<std::size_t>(kKeysPerWriter) + 128U;
    EXPECT_EQ(map.size(), expected_unique_keys);
    EXPECT_GT(successful_reads.load(std::memory_order_relaxed), 0U);

    // Verify exact total insertions across shared keys.
    std::size_t total_shared_entries = 0;
    for (int i = 0; i < 128; ++i) {
        const auto vec = map.find_copy("shared_" + std::to_string(i));
        ASSERT_TRUE(vec.has_value());
        total_shared_entries += vec->size();
    }
    EXPECT_EQ(total_shared_entries,
              static_cast<std::size_t>(kWriters) * static_cast<std::size_t>(kKeysPerWriter));
}

} // namespace
