#include "fuxi_nova/debug_dump.h"

#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace fuxi_nova {

DebugDumper::DebugDumper(std::filesystem::path root) : root_(std::move(root)) {}

std::filesystem::path DebugDumper::dump(const DumpRequest& request) const {
    if (request.view.data == nullptr) {
        throw std::invalid_argument("cannot dump null tensor view");
    }

    const auto bytes = request.bytes == 0 ? infer_bytes(request.view) : request.bytes;
    const auto bin_path = make_path(request);
    std::filesystem::create_directories(bin_path.parent_path());

    std::ofstream out(bin_path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("failed to open dump file " + bin_path.string());
    }
    out.write(static_cast<const char*>(request.view.data), static_cast<std::streamsize>(bytes));
    if (!out) {
        throw std::runtime_error("failed to write dump file " + bin_path.string());
    }

    write_meta(bin_path, request, bytes);
    return bin_path;
}

std::filesystem::path DebugDumper::make_path(const DumpRequest& request) const {
    std::ostringstream rank;
    rank << "rank" << std::setw(3) << std::setfill('0') << request.rank_id;

    const std::string mode = request.optimized ? "opt" : "ref";
    const std::string filename =
        sanitize(request.stage) + "_" +
        sanitize(request.tensor_name) + "_" +
        std::string(to_string(request.view.dtype)) + "_" +
        std::string(to_string(request.view.layout)) + "_" +
        shape_string(request.view) + "_" +
        mode + ".bin";

    return root_ / rank.str() / filename;
}

std::string DebugDumper::shape_string(const TensorView& view) {
    if (view.rank <= 0) {
        return "scalar";
    }
    std::ostringstream out;
    for (int i = 0; i < view.rank; ++i) {
        if (i != 0) {
            out << "x";
        }
        out << view.shape[static_cast<std::size_t>(i)];
    }
    return out.str();
}

std::string DebugDumper::sanitize(std::string value) {
    for (auto& ch : value) {
        const bool ok =
            (ch >= 'a' && ch <= 'z') ||
            (ch >= 'A' && ch <= 'Z') ||
            (ch >= '0' && ch <= '9') ||
            ch == '-' || ch == '_';
        if (!ok) {
            ch = '_';
        }
    }
    return value;
}

std::size_t DebugDumper::infer_bytes(const TensorView& view) {
    std::size_t elements = 1;
    for (int i = 0; i < view.rank; ++i) {
        const auto dim = view.shape[static_cast<std::size_t>(i)];
        if (dim <= 0) {
            throw std::invalid_argument("invalid tensor shape for dump");
        }
        elements *= static_cast<std::size_t>(dim);
    }
    return elements * dtype_size(view.dtype);
}

void DebugDumper::write_meta(const std::filesystem::path& bin_path,
                             const DumpRequest& request,
                             std::size_t bytes) const {
    const auto meta_path = bin_path.string() + ".meta.txt";
    std::ofstream meta(meta_path);
    if (!meta) {
        throw std::runtime_error("failed to open dump metadata file " + meta_path);
    }

    meta << "stage=" << request.stage << "\n";
    meta << "tensor=" << request.tensor_name << "\n";
    meta << "dtype=" << to_string(request.view.dtype) << "\n";
    meta << "layout=" << to_string(request.view.layout) << "\n";
    meta << "tier=" << to_string(request.view.tier) << "\n";
    meta << "shape=" << shape_string(request.view) << "\n";
    meta << "rank_id=" << request.rank_id << "\n";
    meta << "mode=" << (request.optimized ? "optimized" : "reference") << "\n";
    meta << "bytes=" << bytes << "\n";
}

}  // namespace fuxi_nova

