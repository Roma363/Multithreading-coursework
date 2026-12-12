#include "llm/llm_provider.hpp"
#include "llm/ollama_client.hpp"
#include "llm/ollama_queue.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <gtest/gtest.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

class MockLlmProvider : public llm::ILlmProvider {
public:
    explicit MockLlmProvider(std::chrono::milliseconds delay = std::chrono::milliseconds(0))
        : delay_(delay) {}

    bool check_health() override {
        return healthy_.load(std::memory_order_acquire);
    }

    llm::ExpansionResult expand_query(std::string_view original_query) override {
        const int current = in_flight_.fetch_add(1, std::memory_order_acq_rel) + 1;
        int prev_max = max_in_flight_.load(std::memory_order_acquire);
        while (current > prev_max &&
               !max_in_flight_.compare_exchange_weak(prev_max, current, std::memory_order_acq_rel,
                                                     std::memory_order_acquire)) {
        }

        if (gate_enabled_.load(std::memory_order_acquire)) {
            {
                std::lock_guard<std::mutex> lock(gate_mutex_);
                worker_entered_ = true;
            }
            gate_cv_.notify_all();

            std::unique_lock<std::mutex> lock(gate_mutex_);
            gate_cv_.wait(lock, [this]() { return gate_open_; });
        }

        if (delay_.count() > 0) {
            std::this_thread::sleep_for(delay_);
        }

        {
            std::lock_guard<std::mutex> lock(order_mutex_);
            processed_order_.emplace_back(original_query);
        }

        const bool should_throw = throw_on_expand_.load(std::memory_order_acquire);
        in_flight_.fetch_sub(1, std::memory_order_acq_rel);

        if (should_throw) {
            throw std::runtime_error("Simulated LLM failure");
        }

        llm::ExpansionResult result;
        result.original = std::string(original_query);
        result.expanded_terms = {"synonym", std::string(original_query)};
        result.used_llm = true;
        return result;
    }

    void set_healthy(bool healthy) {
        healthy_.store(healthy, std::memory_order_release);
    }

    void set_throw(bool should_throw) {
        throw_on_expand_.store(should_throw, std::memory_order_release);
    }

    void enable_gate() {
        std::lock_guard<std::mutex> lock(gate_mutex_);
        gate_open_ = false;
        worker_entered_ = false;
        gate_enabled_.store(true, std::memory_order_release);
    }

    void wait_until_worker_entered() {
        std::unique_lock<std::mutex> lock(gate_mutex_);
        gate_cv_.wait(lock, [this]() { return worker_entered_; });
    }

    void open_gate() {
        {
            std::lock_guard<std::mutex> lock(gate_mutex_);
            gate_open_ = true;
            gate_enabled_.store(false, std::memory_order_release);
        }
        gate_cv_.notify_all();
    }

    [[nodiscard]] int max_in_flight() const {
        return max_in_flight_.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::vector<std::string> processed_order() const {
        std::lock_guard<std::mutex> lock(order_mutex_);
        return processed_order_;
    }

private:
    std::chrono::milliseconds delay_;
    std::atomic<bool> healthy_{true};
    std::atomic<bool> throw_on_expand_{false};
    std::atomic<int> in_flight_{0};
    std::atomic<int> max_in_flight_{0};

    std::atomic<bool> gate_enabled_{false};
    std::mutex gate_mutex_;
    std::condition_variable gate_cv_;
    bool gate_open_ = true;
    bool worker_entered_ = false;

    mutable std::mutex order_mutex_;
    std::vector<std::string> processed_order_;
};

TEST(OllamaQueueTest, SerializesConcurrentRequestsMaxInFlightIsOne) {
    auto provider = std::make_shared<MockLlmProvider>(std::chrono::milliseconds(2));
    llm::OllamaQueue queue(provider, 64);

    constexpr int kNumClients = 32;
    std::atomic<bool> start_flag{false};
    std::vector<std::thread> clients;
    std::vector<llm::ExpansionResult> results(kNumClients);
    clients.reserve(kNumClients);

    for (int i = 0; i < kNumClients; ++i) {
        clients.emplace_back([&, i]() {
            while (!start_flag.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            const std::string query = "query_" + std::to_string(i);
            auto fut = queue.enqueue(query);
            results[static_cast<std::size_t>(i)] = fut.get();
        });
    }

    start_flag.store(true, std::memory_order_release);
    for (auto& t : clients) {
        t.join();
    }

    EXPECT_EQ(provider->max_in_flight(), 1);
    EXPECT_EQ(provider->processed_order().size(), static_cast<std::size_t>(kNumClients));
    for (int i = 0; i < kNumClients; ++i) {
        EXPECT_EQ(results[static_cast<std::size_t>(i)].original, "query_" + std::to_string(i));
        EXPECT_TRUE(results[static_cast<std::size_t>(i)].used_llm);
    }
}

TEST(OllamaQueueTest, PreservesFifoOrder) {
    auto provider = std::make_shared<MockLlmProvider>();
    provider->enable_gate();
    llm::OllamaQueue queue(provider, 32);

    std::vector<std::future<llm::ExpansionResult>> futures;
    futures.push_back(queue.enqueue("q0"));
    provider->wait_until_worker_entered();

    for (int i = 1; i <= 8; ++i) {
        futures.push_back(queue.enqueue("q" + std::to_string(i)));
    }
    EXPECT_EQ(queue.pending_count(), 8U);

    provider->open_gate();

    for (std::size_t i = 0; i < futures.size(); ++i) {
        const auto res = futures[i].get();
        EXPECT_EQ(res.original, "q" + std::to_string(i));
    }

    const auto order = provider->processed_order();
    ASSERT_EQ(order.size(), 9U);
    for (std::size_t i = 0; i < order.size(); ++i) {
        EXPECT_EQ(order[i], "q" + std::to_string(i));
    }
}

TEST(OllamaQueueTest, ProviderExceptionFallsBackToOriginalTokens) {
    auto provider = std::make_shared<MockLlmProvider>();
    provider->set_throw(true);
    llm::OllamaQueue queue(provider, 16);

    auto fut = queue.enqueue("Multithreading & Lock-Free Queues!");
    const auto res = fut.get();

    EXPECT_EQ(res.original, "Multithreading & Lock-Free Queues!");
    EXPECT_FALSE(res.used_llm);
    ASSERT_FALSE(res.expanded_terms.empty());
    EXPECT_EQ(res.expanded_terms[0], "multithreading");
}

TEST(OllamaQueueTest, EnforcesMaxQueueSizeAndGracefulShutdown) {
    auto provider = std::make_shared<MockLlmProvider>();
    provider->enable_gate();
    llm::OllamaQueue queue(provider, 2);

    auto first = queue.enqueue("in_flight");
    provider->wait_until_worker_entered();

    auto queued_1 = queue.enqueue("queued_1");
    auto queued_2 = queue.enqueue("queued_2");
    EXPECT_THROW((void)queue.enqueue("overflow"), std::runtime_error);

    provider->open_gate();
    // Shutdown immediately: queued items should either complete or throw cleanly, never deadlock.
    queue.shutdown();

    EXPECT_NO_THROW((void)first.get());
    for (auto* fut : {&queued_1, &queued_2}) {
        try {
            (void)fut->get();
        } catch (const std::runtime_error&) {
            // Expected if dropped during shutdown.
        }
    }

    EXPECT_THROW((void)queue.enqueue("after_shutdown"), std::runtime_error);
}

TEST(OllamaQueueTest, CheckHealthDelegatesToProvider) {
    auto provider = std::make_shared<MockLlmProvider>();
    llm::OllamaQueue queue(provider);

    provider->set_healthy(true);
    EXPECT_TRUE(queue.check_health());

    provider->set_healthy(false);
    EXPECT_FALSE(queue.check_health());
}

TEST(OllamaClientParserTest, ParsesJsonArrayAndCommaSeparatedResponses) {
    const auto from_json = llm::OllamaClient::parse_expanded_terms(
        R"(Sure! Here are synonyms: ["Concurrency", "mutex", "threads", "lock", "threads"])",
        "lock", 4);
    ASSERT_EQ(from_json.size(), 3U);
    EXPECT_EQ(from_json[0], "concurrency");
    EXPECT_EQ(from_json[1], "mutex");
    EXPECT_EQ(from_json[2], "threads");

    const auto from_csv = llm::OllamaClient::parse_expanded_terms(
        "parallelism, synchronization, deadlock, race, condition, atomic, futex", "parallelism", 4);
    ASSERT_EQ(from_csv.size(), 4U);
    EXPECT_EQ(from_csv[0], "synchronization");
    EXPECT_EQ(from_csv[1], "deadlock");
    EXPECT_EQ(from_csv[2], "race");
    EXPECT_EQ(from_csv[3], "condition");
}

} // namespace
