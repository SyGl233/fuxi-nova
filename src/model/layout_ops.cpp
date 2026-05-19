#include "fuxi_nova/layout_ops.h"

#include "fuxi_nova/static_config.h"

#include <chrono>
#include <cstring>
#include <stdexcept>

namespace fuxi_nova {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

void validate_layout_buffers(
    const void* src,
    const void* dst,
    std::size_t element_size,
    const char* name) {
    if (src == nullptr || dst == nullptr || element_size == 0) {
        throw std::invalid_argument(name);
    }
}

std::size_t token_major_row_from_hw(int h, int w) {
    return (static_cast<std::size_t>(h) * StaticConfig::kGridW +
            static_cast<std::size_t>(w));
}

std::size_t window_major_row_from_hw_unchecked(int h, int w) {
    const int window_h = h / StaticConfig::kWindowH;
    const int window_w = w / StaticConfig::kWindowW;
    const int local_h = h % StaticConfig::kWindowH;
    const int local_w = w % StaticConfig::kWindowW;
    const int window = window_h * StaticConfig::kWindowGridW + window_w;
    const int token = local_h * StaticConfig::kWindowW + local_w;
    return static_cast<std::size_t>(window) * StaticConfig::kWindowTokens +
           static_cast<std::size_t>(token);
}

}  // namespace

std::size_t hidden_window_major_row_from_hw(int h, int w) {
    if (h < 0 || h >= StaticConfig::kGridH ||
        w < 0 || w >= StaticConfig::kGridW) {
        throw std::out_of_range("hidden_window_major_row_from_hw index out of range");
    }
    return window_major_row_from_hw_unchecked(h, w);
}

double hidden_token_major_to_window_major_bytes(
    const void* token_major,
    void* window_major,
    std::size_t element_size,
    ThreadTeam& team) {
    validate_layout_buffers(
        token_major,
        window_major,
        element_size,
        "hidden_token_major_to_window_major_bytes received invalid buffer");

    const auto begin = Clock::now();
    const auto* src_base = static_cast<const unsigned char*>(token_major);
    auto* dst_base = static_cast<unsigned char*>(window_major);
    const std::size_t row_bytes =
        static_cast<std::size_t>(StaticConfig::kHidden) * element_size;

    team.run(StaticConfig::kWindows, [&](int window_begin, int window_end) {
        for (int window = window_begin; window < window_end; ++window) {
            const int window_h = window / StaticConfig::kWindowGridW;
            const int window_w = window % StaticConfig::kWindowGridW;
            for (int local_h = 0; local_h < StaticConfig::kWindowH; ++local_h) {
                const int h = window_h * StaticConfig::kWindowH + local_h;
                for (int local_w = 0; local_w < StaticConfig::kWindowW; ++local_w) {
                    const int w = window_w * StaticConfig::kWindowW + local_w;
                    const int token = local_h * StaticConfig::kWindowW + local_w;
                    const std::size_t src_row = token_major_row_from_hw(h, w);
                    const std::size_t dst_row =
                        static_cast<std::size_t>(window) * StaticConfig::kWindowTokens +
                        static_cast<std::size_t>(token);
                    std::memcpy(
                        dst_base + dst_row * row_bytes,
                        src_base + src_row * row_bytes,
                        row_bytes);
                }
            }
        }
    });

    return elapsed_ms(begin, Clock::now());
}

double hidden_window_major_to_token_major_bytes(
    const void* window_major,
    void* token_major,
    std::size_t element_size,
    ThreadTeam& team) {
    validate_layout_buffers(
        window_major,
        token_major,
        element_size,
        "hidden_window_major_to_token_major_bytes received invalid buffer");

    const auto begin = Clock::now();
    const auto* src_base = static_cast<const unsigned char*>(window_major);
    auto* dst_base = static_cast<unsigned char*>(token_major);
    const std::size_t row_bytes =
        static_cast<std::size_t>(StaticConfig::kHidden) * element_size;

    team.run(StaticConfig::kWindows, [&](int window_begin, int window_end) {
        for (int window = window_begin; window < window_end; ++window) {
            const int window_h = window / StaticConfig::kWindowGridW;
            const int window_w = window % StaticConfig::kWindowGridW;
            for (int local_h = 0; local_h < StaticConfig::kWindowH; ++local_h) {
                const int h = window_h * StaticConfig::kWindowH + local_h;
                for (int local_w = 0; local_w < StaticConfig::kWindowW; ++local_w) {
                    const int w = window_w * StaticConfig::kWindowW + local_w;
                    const int token = local_h * StaticConfig::kWindowW + local_w;
                    const std::size_t src_row =
                        static_cast<std::size_t>(window) * StaticConfig::kWindowTokens +
                        static_cast<std::size_t>(token);
                    const std::size_t dst_row = token_major_row_from_hw(h, w);
                    std::memcpy(
                        dst_base + dst_row * row_bytes,
                        src_base + src_row * row_bytes,
                        row_bytes);
                }
            }
        }
    });

    return elapsed_ms(begin, Clock::now());
}

double hidden_window_major_to_shifted_window_major_bf16(
    const std::uint16_t* canonical_window_major,
    std::uint16_t* shifted_window_major,
    ThreadTeam& team) {
    validate_layout_buffers(
        canonical_window_major,
        shifted_window_major,
        sizeof(std::uint16_t),
        "hidden_window_major_to_shifted_window_major_bf16 received invalid buffer");

    const auto begin = Clock::now();
    constexpr int shift_h = StaticConfig::kWindowH / 2;
    constexpr int shift_w = StaticConfig::kWindowW / 2;
    constexpr std::size_t row_values = StaticConfig::kHidden;

    team.run(StaticConfig::kWindows, [&](int window_begin, int window_end) {
        for (int window = window_begin; window < window_end; ++window) {
            const int window_h = window / StaticConfig::kWindowGridW;
            const int window_w = window % StaticConfig::kWindowGridW;
            for (int local_h = 0; local_h < StaticConfig::kWindowH; ++local_h) {
                const int shifted_h = window_h * StaticConfig::kWindowH + local_h;
                const int src_h = (shifted_h + shift_h) % StaticConfig::kGridH;
                for (int local_w = 0; local_w < StaticConfig::kWindowW; ++local_w) {
                    const int shifted_w = window_w * StaticConfig::kWindowW + local_w;
                    const int src_w = (shifted_w + shift_w) % StaticConfig::kGridW;
                    const int token = local_h * StaticConfig::kWindowW + local_w;
                    const std::size_t src_row =
                        window_major_row_from_hw_unchecked(src_h, src_w);
                    const std::size_t dst_row =
                        static_cast<std::size_t>(window) * StaticConfig::kWindowTokens +
                        static_cast<std::size_t>(token);
                    std::memcpy(
                        shifted_window_major + dst_row * row_values,
                        canonical_window_major + src_row * row_values,
                        row_values * sizeof(std::uint16_t));
                }
            }
        }
    });

    return elapsed_ms(begin, Clock::now());
}

double hidden_shifted_window_major_to_window_major_bf16(
    const std::uint16_t* shifted_window_major,
    std::uint16_t* canonical_window_major,
    ThreadTeam& team) {
    validate_layout_buffers(
        shifted_window_major,
        canonical_window_major,
        sizeof(std::uint16_t),
        "hidden_shifted_window_major_to_window_major_bf16 received invalid buffer");

    const auto begin = Clock::now();
    constexpr int shift_h = StaticConfig::kWindowH / 2;
    constexpr int shift_w = StaticConfig::kWindowW / 2;
    constexpr std::size_t row_values = StaticConfig::kHidden;

    team.run(StaticConfig::kWindows, [&](int window_begin, int window_end) {
        for (int window = window_begin; window < window_end; ++window) {
            const int window_h = window / StaticConfig::kWindowGridW;
            const int window_w = window % StaticConfig::kWindowGridW;
            for (int local_h = 0; local_h < StaticConfig::kWindowH; ++local_h) {
                const int shifted_h = window_h * StaticConfig::kWindowH + local_h;
                const int dst_h = (shifted_h + shift_h) % StaticConfig::kGridH;
                for (int local_w = 0; local_w < StaticConfig::kWindowW; ++local_w) {
                    const int shifted_w = window_w * StaticConfig::kWindowW + local_w;
                    const int dst_w = (shifted_w + shift_w) % StaticConfig::kGridW;
                    const int token = local_h * StaticConfig::kWindowW + local_w;
                    const std::size_t src_row =
                        static_cast<std::size_t>(window) * StaticConfig::kWindowTokens +
                        static_cast<std::size_t>(token);
                    const std::size_t dst_row =
                        window_major_row_from_hw_unchecked(dst_h, dst_w);
                    std::memcpy(
                        canonical_window_major + dst_row * row_values,
                        shifted_window_major + src_row * row_values,
                        row_values * sizeof(std::uint16_t));
                }
            }
        }
    });

    return elapsed_ms(begin, Clock::now());
}

}  // namespace fuxi_nova
