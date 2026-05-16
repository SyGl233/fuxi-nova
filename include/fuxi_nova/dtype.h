#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace fuxi_nova {

enum class DType {
    F32,
    BF16,
};

constexpr std::size_t dtype_size(DType dtype) {
    switch (dtype) {
        case DType::F32:
            return sizeof(float);
        case DType::BF16:
            return sizeof(std::uint16_t);
    }
    return 0;
}

constexpr std::string_view to_string(DType dtype) {
    switch (dtype) {
        case DType::F32:
            return "f32";
        case DType::BF16:
            return "bf16";
    }
    return "unknown";
}

}  // namespace fuxi_nova

