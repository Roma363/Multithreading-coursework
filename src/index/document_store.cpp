#include "index/document_store.hpp"

#include <mutex>
#include <utility>

namespace search::index {

uint32_t DocumentStore::add_document(std::string doc_id, std::filesystem::path full_path,
                                     uint32_t token_count) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    const uint32_t id = static_cast<uint32_t>(docs_.size());
    docs_.push_back(DocumentInfo{id, std::move(doc_id), std::move(full_path), token_count});
    total_tokens_ += token_count;
    return id;
}

std::optional<DocumentInfo> DocumentStore::get(uint32_t id) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    if (id >= docs_.size()) {
        return std::nullopt;
    }
    return docs_[id];
}

std::size_t DocumentStore::size() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return docs_.size();
}

uint64_t DocumentStore::total_tokens() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return total_tokens_;
}

double DocumentStore::average_doc_length() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    if (docs_.empty()) {
        return 0.0;
    }
    return static_cast<double>(total_tokens_) / static_cast<double>(docs_.size());
}

void DocumentStore::clear() {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    docs_.clear();
    total_tokens_ = 0;
}

} // namespace search::index
