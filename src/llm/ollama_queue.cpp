#include "llm/ollama_queue.hpp"

#include "index/tokenizer.hpp"

#include <exception>
#include <stdexcept>
#include <utility>

namespace llm {

OllamaQueue::OllamaQueue(std::shared_ptr<ILlmProvider> provider, std::size_t max_queue_size)
    : provider_(std::move(provider)), max_queue_size_(max_queue_size) {
    if (!provider_) {
        throw std::invalid_argument("OllamaQueue requires a non-null ILlmProvider");
    }
    if (max_queue_size_ == 0) {
        throw std::invalid_argument("OllamaQueue max_queue_size must be greater than 0");
    }

    worker_ = std::thread(&OllamaQueue::worker_loop, this);
}

OllamaQueue::~OllamaQueue() {
    shutdown();
}

std::future<ExpansionResult> OllamaQueue::enqueue(std::string query) {
    std::promise<ExpansionResult> promise;
    std::future<ExpansionResult> future = promise.get_future();

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) {
            throw std::runtime_error("Cannot enqueue to a stopped OllamaQueue");
        }
        if (queue_.size() >= max_queue_size_) {
            throw std::runtime_error("OllamaQueue is full");
        }
        queue_.push(PendingRequest{std::move(query), std::move(promise)});
    }

    cv_.notify_one();
    return future;
}

bool OllamaQueue::check_health() const {
    return provider_->check_health();
}

std::size_t OllamaQueue::pending_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return queue_.size();
}

std::size_t OllamaQueue::max_queue_size() const noexcept {
    return max_queue_size_;
}

void OllamaQueue::shutdown() {
    std::queue<PendingRequest> remaining;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (joined_) {
            return;
        }
        stopping_ = true;
        std::swap(remaining, queue_);
    }

    cv_.notify_all();

    while (!remaining.empty()) {
        auto req = std::move(remaining.front());
        remaining.pop();
        req.promise.set_exception(
            std::make_exception_ptr(std::runtime_error("OllamaQueue shut down before processing")));
    }

    if (worker_.joinable()) {
        worker_.join();
    }

    std::lock_guard<std::mutex> lock(mutex_);
    joined_ = true;
}

void OllamaQueue::worker_loop() {
    while (true) {
        PendingRequest req;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this]() { return stopping_ || !queue_.empty(); });

            if (stopping_ && queue_.empty()) {
                return;
            }

            req = std::move(queue_.front());
            queue_.pop();
        }

        try {
            ExpansionResult result = provider_->expand_query(req.query);
            req.promise.set_value(std::move(result));
        } catch (...) {
            ExpansionResult fallback;
            fallback.original = req.query;
            fallback.expanded_terms = search::index::Tokenizer::tokenize_query(req.query);
            fallback.used_llm = false;
            req.promise.set_value(std::move(fallback));
        }
    }
}

} // namespace llm
