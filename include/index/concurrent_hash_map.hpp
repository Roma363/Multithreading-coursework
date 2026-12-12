#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <utility>
#include <vector>

namespace search::index {

template <typename K, typename V, std::size_t NumShards = 64, typename Hash = std::hash<K>>
class ConcurrentHashMap {
    static_assert(NumShards > 0 && (NumShards & (NumShards - 1)) == 0,
                  "NumShards must be a positive power of two");

public:
    explicit ConcurrentHashMap(std::size_t initial_buckets_per_shard = 64) {
        const std::size_t bucket_count =
            next_power_of_two(initial_buckets_per_shard < 8 ? 8 : initial_buckets_per_shard);
        for (auto& shard : shards_) {
            shard.buckets.assign(bucket_count, nullptr);
        }
    }

    ~ConcurrentHashMap() {
        clear();
    }

    ConcurrentHashMap(const ConcurrentHashMap&) = delete;
    ConcurrentHashMap& operator=(const ConcurrentHashMap&) = delete;
    ConcurrentHashMap(ConcurrentHashMap&&) = delete;
    ConcurrentHashMap& operator=(ConcurrentHashMap&&) = delete;

    template <typename UpdateFn> void upsert(const K& key, UpdateFn&& fn) {
        const std::size_t h = hasher_(key);
        Shard& shard = shards_[shard_index(h)];
        std::unique_lock<std::shared_mutex> lock(shard.mutex);

        const std::size_t bucket_idx = h & (shard.buckets.size() - 1);
        for (Node* curr = shard.buckets[bucket_idx]; curr != nullptr; curr = curr->next) {
            if (curr->hash == h && curr->key == key) {
                fn(curr->value);
                return;
            }
        }

        auto* node = new Node{key, V{}, h, shard.buckets[bucket_idx]};
        try {
            fn(node->value);
        } catch (...) {
            delete node;
            throw;
        }
        shard.buckets[bucket_idx] = node;
        ++shard.size;

        if (static_cast<double>(shard.size) >
            static_cast<double>(shard.buckets.size()) * kMaxLoadFactor) {
            rehash_locked(shard);
        }
    }

    void insert_or_assign(const K& key, V value) {
        upsert(key, [&value](V& slot) { slot = std::move(value); });
    }

    [[nodiscard]] std::optional<V> find_copy(const K& key) const {
        const std::size_t h = hasher_(key);
        const Shard& shard = shards_[shard_index(h)];
        std::shared_lock<std::shared_mutex> lock(shard.mutex);

        const std::size_t bucket_idx = h & (shard.buckets.size() - 1);
        for (const Node* curr = shard.buckets[bucket_idx]; curr != nullptr; curr = curr->next) {
            if (curr->hash == h && curr->key == key) {
                return curr->value;
            }
        }
        return std::nullopt;
    }

    template <typename ReadFn> bool read(const K& key, ReadFn&& fn) const {
        const std::size_t h = hasher_(key);
        const Shard& shard = shards_[shard_index(h)];
        std::shared_lock<std::shared_mutex> lock(shard.mutex);

        const std::size_t bucket_idx = h & (shard.buckets.size() - 1);
        for (const Node* curr = shard.buckets[bucket_idx]; curr != nullptr; curr = curr->next) {
            if (curr->hash == h && curr->key == key) {
                fn(static_cast<const V&>(curr->value));
                return true;
            }
        }
        return false;
    }

    bool erase(const K& key) {
        const std::size_t h = hasher_(key);
        Shard& shard = shards_[shard_index(h)];
        std::unique_lock<std::shared_mutex> lock(shard.mutex);

        const std::size_t bucket_idx = h & (shard.buckets.size() - 1);
        Node* prev = nullptr;
        Node* curr = shard.buckets[bucket_idx];
        while (curr != nullptr) {
            if (curr->hash == h && curr->key == key) {
                if (prev == nullptr) {
                    shard.buckets[bucket_idx] = curr->next;
                } else {
                    prev->next = curr->next;
                }
                delete curr;
                --shard.size;
                return true;
            }
            prev = curr;
            curr = curr->next;
        }
        return false;
    }

    [[nodiscard]] std::size_t size() const {
        std::size_t total = 0;
        for (const auto& shard : shards_) {
            std::shared_lock<std::shared_mutex> lock(shard.mutex);
            total += shard.size;
        }
        return total;
    }

    [[nodiscard]] bool empty() const {
        return size() == 0;
    }

    void clear() {
        for (auto& shard : shards_) {
            std::unique_lock<std::shared_mutex> lock(shard.mutex);
            for (Node*& head : shard.buckets) {
                Node* curr = head;
                while (curr != nullptr) {
                    Node* next = curr->next;
                    delete curr;
                    curr = next;
                }
                head = nullptr;
            }
            shard.size = 0;
        }
    }

    static constexpr std::size_t shard_count() noexcept {
        return NumShards;
    }

private:
    struct Node {
        K key;
        V value;
        std::size_t hash;
        Node* next;
    };

    struct alignas(64) Shard {
        mutable std::shared_mutex mutex;
        std::vector<Node*> buckets;
        std::size_t size = 0;
    };

    static constexpr double kMaxLoadFactor = 0.75;

    static constexpr std::size_t shard_index(std::size_t h) noexcept {
        return h & (NumShards - 1);
    }

    static std::size_t next_power_of_two(std::size_t n) noexcept {
        std::size_t p = 1;
        while (p < n) {
            p <<= 1U;
        }
        return p;
    }

    static void rehash_locked(Shard& shard) {
        const std::size_t new_bucket_count = shard.buckets.size() * 2;
        std::vector<Node*> new_buckets(new_bucket_count, nullptr);
        const std::size_t mask = new_bucket_count - 1;

        for (Node* head : shard.buckets) {
            Node* curr = head;
            while (curr != nullptr) {
                Node* next = curr->next;
                const std::size_t new_idx = curr->hash & mask;
                curr->next = new_buckets[new_idx];
                new_buckets[new_idx] = curr;
                curr = next;
            }
        }

        shard.buckets.swap(new_buckets);
    }

    Hash hasher_{};
    std::array<Shard, NumShards> shards_;
};

} // namespace search::index
