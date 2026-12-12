#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <shared_mutex>
#include <string>
#include <vector>

namespace search::index {

struct DocumentInfo {
    uint32_t id = 0;
    std::string doc_id;
    std::filesystem::path full_path;
    uint32_t token_count = 0;
};

class DocumentStore {
public:
    uint32_t add_document(std::string doc_id, std::filesystem::path full_path,
                          uint32_t token_count);

    [[nodiscard]] std::optional<DocumentInfo> get(uint32_t id) const;
    [[nodiscard]] std::size_t size() const;
    [[nodiscard]] uint64_t total_tokens() const;
    [[nodiscard]] double average_doc_length() const;
    void clear();

private:
    mutable std::shared_mutex mutex_;
    std::vector<DocumentInfo> docs_;
    uint64_t total_tokens_ = 0;
};

} // namespace search::index
