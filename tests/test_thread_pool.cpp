#include "core/thread_pool.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <gtest/gtest.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

TEST(ThreadPoolTest, RejectsZeroThreads) {
    EXPECT_THROW(core::ThreadPool(0), std::invalid_argument);
}

TEST(ThreadPoolTest, ExecutesTenThousandTasksWithFutures) {
    core::ThreadPool pool(4);
    EXPECT_EQ(pool.thread_count(), 4U);

    constexpr int kNumTasks = 10000;
    std::vector<std::future<int>> futures;
    futures.reserve(kNumTasks);

    for (int i = 0; i < kNumTasks; ++i) {
        futures.push_back(pool.submit([i]() { return i * 2 + 1; }));
    }

    int64_t total = 0;
    for (int i = 0; i < kNumTasks; ++i) {
        const int value = futures[static_cast<std::size_t>(i)].get();
        EXPECT_EQ(value, i * 2 + 1);
        total += value;
    }

    const int64_t expected = static_cast<int64_t>(kNumTasks) * static_cast<int64_t>(kNumTasks);
    EXPECT_EQ(total, expected);
}

TEST(ThreadPoolTest, PropagatesExceptionsThroughFuture) {
    core::ThreadPool pool(2);

    auto fut = pool.submit([]() -> int { throw std::runtime_error("worker failure"); });

    EXPECT_THROW(
        {
            try {
                (void)fut.get();
            } catch (const std::runtime_error& ex) {
                EXPECT_STREQ(ex.what(), "worker failure");
                throw;
            }
        },
        std::runtime_error);
}

TEST(ThreadPoolTest, WaitAllCompletesQueuedTasksAndDestructorDrains) {
    std::atomic<int> completed{0};
    {
        core::ThreadPool pool(4);
        for (int i = 0; i < 200; ++i) {
            pool.submit([&completed]() {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
                completed.fetch_add(1, std::memory_order_relaxed);
            });
        }
        pool.wait_all();
        EXPECT_EQ(completed.load(std::memory_order_relaxed), 200);
        EXPECT_EQ(pool.pending_tasks(), 0U);

        // Enqueue more tasks and let the destructor drain them cleanly.
        for (int i = 0; i < 100; ++i) {
            pool.submit([&completed]() { completed.fetch_add(1, std::memory_order_relaxed); });
        }
    }
    EXPECT_EQ(completed.load(std::memory_order_relaxed), 300);
}

TEST(ThreadPoolTest, ExecutesTasksTrulyInParallel) {
    constexpr std::size_t kThreads = 4;
    core::ThreadPool pool(kThreads);

    std::mutex barrier_mutex;
    std::condition_variable barrier_cv;
    std::size_t arrived = 0;
    std::atomic<bool> all_reached_concurrently{false};

    std::vector<std::future<void>> futures;
    futures.reserve(kThreads);

    for (std::size_t i = 0; i < kThreads; ++i) {
        futures.push_back(pool.submit([&]() {
            std::unique_lock<std::mutex> lock(barrier_mutex);
            ++arrived;
            if (arrived == kThreads) {
                all_reached_concurrently.store(true, std::memory_order_release);
                barrier_cv.notify_all();
            } else {
                barrier_cv.wait_for(lock, std::chrono::seconds(5),
                                    [&]() { return arrived == kThreads; });
            }
        }));
    }

    for (auto& fut : futures) {
        fut.get();
    }

    EXPECT_TRUE(all_reached_concurrently.load(std::memory_order_acquire));
}

TEST(ThreadPoolTest, ConcurrentSubmissionsFromMultipleProducers) {
    core::ThreadPool pool(6);

    constexpr int kProducers = 8;
    constexpr int kTasksPerProducer = 500;
    std::atomic<int64_t> sum{0};

    std::vector<std::thread> producers;
    producers.reserve(kProducers);

    for (int p = 0; p < kProducers; ++p) {
        producers.emplace_back([&, p]() {
            std::vector<std::future<int>> local_futures;
            local_futures.reserve(kTasksPerProducer);
            for (int t = 0; t < kTasksPerProducer; ++t) {
                local_futures.push_back(pool.submit([p, t]() { return p + t; }));
            }
            for (auto& fut : local_futures) {
                sum.fetch_add(fut.get(), std::memory_order_relaxed);
            }
        });
    }

    for (auto& producer : producers) {
        producer.join();
    }

    pool.wait_all();

    int64_t expected = 0;
    for (int p = 0; p < kProducers; ++p) {
        for (int t = 0; t < kTasksPerProducer; ++t) {
            expected += (p + t);
        }
    }
    EXPECT_EQ(sum.load(std::memory_order_relaxed), expected);
}

TEST(ThreadPoolTest, SubmitAfterShutdownThrows) {
    core::ThreadPool pool(2);
    pool.shutdown();
    EXPECT_THROW((void)pool.submit([]() { return 42; }), std::runtime_error);
}

} // namespace
