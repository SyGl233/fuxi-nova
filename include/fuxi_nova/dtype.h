#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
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

inline std::uint16_t f32_to_bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t lsb = (bits >> 16) & 1U;
    const std::uint32_t rounding_bias = 0x7FFFU + lsb;
    return static_cast<std::uint16_t>((bits + rounding_bias) >> 16);
}

inline float bf16_to_f32(std::uint16_t value) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

}  // namespace fuxi_nova
