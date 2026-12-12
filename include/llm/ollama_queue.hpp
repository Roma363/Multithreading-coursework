#pragma once

#include "llm/llm_provider.hpp"

#include <condition_variable>
#include <cstddef>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>

namespace llm {

class OllamaQueue {
public:
    explicit OllamaQueue(std::shared_ptr<ILlmProvider> provider, std::size_t max_queue_size = 256);
    ~OllamaQueue();

    OllamaQueue(const OllamaQueue&) = delete;
    OllamaQueue& operator=(const OllamaQueue&) = delete;
    OllamaQueue(OllamaQueue&&) = delete;
    OllamaQueue& operator=(OllamaQueue&&) = delete;

    [[nodiscard]] std::future<ExpansionResult> enqueue(std::string query);
    [[nodiscard]] bool check_health() const;

    [[nodiscard]] std::size_t pending_count() const;
    [[nodiscard]] std::size_t max_queue_size() const noexcept;

    void shutdown();

private:
    struct PendingRequest {
        std::string query;
        std::promise<ExpansionResult> promise;
    };

    void worker_loop();

    std::shared_ptr<ILlmProvider> provider_;
    std::size_t max_queue_size_;

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::queue<PendingRequest> queue_;
    bool stopping_ = false;
    bool joined_ = false;
    std::thread worker_;
};

} // namespace llm
