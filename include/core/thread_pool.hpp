#pragma once

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace core {

class ThreadPool {
public:
    explicit ThreadPool(std::size_t num_threads);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    ThreadPool(ThreadPool&&) = delete;
    ThreadPool& operator=(ThreadPool&&) = delete;

    template <typename F, typename... Args>
    auto submit(F&& func, Args&&... args) -> std::future<std::invoke_result_t<F, Args...>> {
        using ReturnType = std::invoke_result_t<F, Args...>;

        auto bound_task =
            [f = std::forward<F>(func),
             captured_args = std::make_tuple(std::forward<Args>(args)...)]() mutable -> ReturnType {
            return std::apply(std::move(f), std::move(captured_args));
        };

        auto task = std::make_shared<std::packaged_task<ReturnType()>>(std::move(bound_task));
        std::future<ReturnType> result = task->get_future();

        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (stopping_) {
                throw std::runtime_error("Cannot submit task to a stopped ThreadPool");
            }
            tasks_.emplace([task = std::move(task)]() { (*task)(); });
        }

        cv_.notify_one();
        return result;
    }

    void wait_all();
    void shutdown();

    [[nodiscard]] std::size_t thread_count() const noexcept;
    [[nodiscard]] std::size_t pending_tasks() const;

private:
    void worker_loop();

    std::vector<std::thread> workers_;
    std::queue<std::function<void()>> tasks_;
    mutable std::mutex queue_mutex_;
    std::condition_variable cv_;
    std::condition_variable idle_cv_;
    std::size_t active_tasks_ = 0;
    bool stopping_ = false;
    bool joined_ = false;
};

} // namespace core
