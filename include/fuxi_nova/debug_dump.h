#pragma once

#include "fuxi_nova/layout.h"

#include <cstddef>
#include <filesystem>
#include <string>

namespace fuxi_nova {

struct DumpRequest {
    std::string stage;
    std::string tensor_name;
    TensorView view;
    std::size_t bytes = 0;
    int rank_id = 0;
    bool optimized = true;
};

class DebugDumper {
public:
    explicit DebugDumper(std::filesystem::path root);

    const std::filesystem::path& root() const noexcept { return root_; }
    std::filesystem::path dump(const DumpRequest& request) const;
    std::filesystem::path make_path(const DumpRequest& request) const;

private:
    static std::string shape_string(const TensorView& view);
    static std::string sanitize(std::string value);
    static std::size_t infer_bytes(const TensorView& view);
    void write_meta(const std::filesystem::path& bin_path, const DumpRequest& request, std::size_t bytes) const;

    std::filesystem::path root_;
};

}  // namespace fuxi_nova

