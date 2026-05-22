#include "fuxi_nova/attention_ops.h"

#include "fuxi_nova/dtype.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace fuxi_nova {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

void validate_window_range(int window_begin, int window_end, int windows) {
    if (windows <= 0 || windows > StaticConfig::kWindows ||
        window_begin < 0 || window_end < window_begin || window_end > windows) {
        throw std::out_of_range("attention window range is invalid");
    }
}

void validate_rope_pack_args(const RopePackArgs& args, bool require_scratch) {
    if (args.fused_qkv == nullptr || args.packed.q == nullptr ||
        args.packed.k == nullptr || args.packed.v == nullptr ||
        args.cos_values == nullptr || args.sin_values == nullptr) {
        throw std::invalid_argument("RopePackArgs contains null buffer");
    }
    if (require_scratch &&
        (args.scratch.q == nullptr || args.scratch.k == nullptr ||
         args.scratch.v == nullptr)) {
        throw std::invalid_argument("RopePackArgs contains null scratch buffer");
    }
    if (args.packed.windows <= 0 || args.packed.windows > StaticConfig::kWindows) {
        throw std::invalid_argument("RopePackArgs windows is invalid");
    }
}

void validate_output_layout_args(const OutputPackedToWoInputArgs& args) {
    if (args.output_packed == nullptr || args.wo_input == nullptr ||
        args.windows <= 0 || args.windows > StaticConfig::kWindows) {
        throw std::invalid_argument("OutputPackedToWoInputArgs contains invalid buffer or shape");
    }
}

}  // namespace

std::size_t attention_packed_elements(int windows) {
    if (windows < 0 || windows > StaticConfig::kWindows) {
        throw std::out_of_range("attention_packed_elements windows is invalid");
    }
    return static_cast<std::size_t>(windows) *
           StaticConfig::kHeads *
           StaticConfig::kWindowTokensPadded *
           StaticConfig::kHeadDim;
}

std::size_t attention_fused_index(int window, int token, int qkv_offset, int head, int dim) {
    const std::size_t row =
        static_cast<std::size_t>(window) * StaticConfig::kWindowTokens +
        static_cast<std::size_t>(token);
    return row * kAttentionQkvDim +
           static_cast<std::size_t>(qkv_offset) +
           static_cast<std::size_t>(head) * StaticConfig::kHeadDim +
           static_cast<std::size_t>(dim);
}

std::size_t attention_packed_index(int window, int head, int token, int dim) {
    return (((static_cast<std::size_t>(window) * StaticConfig::kHeads +
              static_cast<std::size_t>(head)) *
                 StaticConfig::kWindowTokensPadded +
             static_cast<std::size_t>(token)) *
                StaticConfig::kHeadDim +
            static_cast<std::size_t>(dim));
}

std::size_t attention_flash_qk_packed_index(int window, int head, int token, int dim) {
    const int tile = token / StaticConfig::kAttnTile;
    const int local_token = token % StaticConfig::kAttnTile;
    const int dim_pair = dim / 2;
    const int dim_lane = dim % 2;
    const std::size_t slice_base =
        (static_cast<std::size_t>(window) * StaticConfig::kHeads +
         static_cast<std::size_t>(head)) *
        StaticConfig::kWindowTokensPadded *
        StaticConfig::kHeadDim;
    const std::size_t tile_base =
        static_cast<std::size_t>(tile) *
        StaticConfig::kAttnTile *
        StaticConfig::kHeadDim;
    return slice_base + tile_base +
           static_cast<std::size_t>(dim_pair) * 2 * StaticConfig::kAttnTile +
           static_cast<std::size_t>(2 * local_token + dim_lane);
}

std::size_t attention_flash_v_packed_index(int window, int head, int token, int dim) {
    const int tile = token / StaticConfig::kAttnTile;
    const int local_token = token % StaticConfig::kAttnTile;
    const int token_pair = local_token / 2;
    const int token_lane = local_token % 2;
    const std::size_t slice_base =
        (static_cast<std::size_t>(window) * StaticConfig::kHeads +
         static_cast<std::size_t>(head)) *
        StaticConfig::kWindowTokensPadded *
        StaticConfig::kHeadDim;
    const std::size_t tile_base =
        static_cast<std::size_t>(tile) *
        StaticConfig::kAttnTile *
        StaticConfig::kHeadDim;
    return slice_base + tile_base +
           static_cast<std::size_t>(token_pair) * 2 * StaticConfig::kHeadDim +
           static_cast<std::size_t>(2 * dim + token_lane);
}

std::size_t attention_rope_scratch_index(int head, int token_in_tile, int dim) {
    return ((static_cast<std::size_t>(head) * kAttentionRopePackTileTokens +
             static_cast<std::size_t>(token_in_tile)) *
                StaticConfig::kHeadDim +
            static_cast<std::size_t>(dim));
}

void direct_rope_pack_from_fused_scalar_range(
    const RopePackArgs& args,
    int window_begin,
    int window_end) {
    validate_rope_pack_args(args, true);
    validate_window_range(window_begin, window_end, args.packed.windows);

    std::uint16_t* q_scratch = args.scratch.q;
    std::uint16_t* k_scratch = args.scratch.k;
    std::uint16_t* v_scratch = args.scratch.v;

    for (int window = window_begin; window < window_end; ++window) {
        for (int token0 = 0; token0 < StaticConfig::kWindowTokens;
             token0 += kAttentionRopePackTileTokens) {
            const int tile_tokens =
                std::min(kAttentionRopePackTileTokens, StaticConfig::kWindowTokens - token0);

            for (int local_token = 0; local_token < tile_tokens; ++local_token) {
                const int token = token0 + local_token;
                const int pos = window * StaticConfig::kWindowTokens + token;
                const float* cos_row =
                    args.cos_values + static_cast<std::size_t>(pos) * kAttentionHalfDim;
                const float* sin_row =
                    args.sin_values + static_cast<std::size_t>(pos) * kAttentionHalfDim;

                for (int head = 0; head < StaticConfig::kHeads; ++head) {
                    const std::uint16_t* q_src =
                        args.fused_qkv + attention_fused_index(window, token, 0, head, 0);
                    const std::uint16_t* k_src =
                        args.fused_qkv + attention_fused_index(
                            window,
                            token,
                            StaticConfig::kHidden,
                            head,
                            0);
                    const std::uint16_t* v_src =
                        args.fused_qkv + attention_fused_index(
                            window,
                            token,
                            2 * StaticConfig::kHidden,
                            head,
                            0);
                    std::uint16_t* q_dst =
                        q_scratch + attention_rope_scratch_index(head, local_token, 0);
                    std::uint16_t* k_dst =
                        k_scratch + attention_rope_scratch_index(head, local_token, 0);
                    std::uint16_t* v_dst =
                        v_scratch + attention_rope_scratch_index(head, local_token, 0);

                    for (int d = 0; d < kAttentionHalfDim; ++d) {
                        const int real_dim = 2 * d;
                        const int imag_dim = real_dim + 1;
                        const float c = cos_row[d];
                        const float s = sin_row[d];

                        const float qr = bf16_to_f32(q_src[real_dim]);
                        const float qi = bf16_to_f32(q_src[imag_dim]);
                        const float kr = bf16_to_f32(k_src[real_dim]);
                        const float ki = bf16_to_f32(k_src[imag_dim]);

                        q_dst[real_dim] = f32_to_bf16(qr * c - qi * s);
                        q_dst[imag_dim] = f32_to_bf16(qr * s + qi * c);
                        k_dst[real_dim] = f32_to_bf16(kr * c - ki * s);
                        k_dst[imag_dim] = f32_to_bf16(kr * s + ki * c);
                    }

                    std::memcpy(
                        v_dst,
                        v_src,
                        static_cast<std::size_t>(StaticConfig::kHeadDim) *
                            sizeof(std::uint16_t));
                }
            }

            for (int head = 0; head < StaticConfig::kHeads; ++head) {
                const std::size_t values =
                    static_cast<std::size_t>(tile_tokens) * StaticConfig::kHeadDim;
                const std::size_t bytes = values * sizeof(std::uint16_t);
                std::memcpy(
                    args.packed.q + attention_packed_index(window, head, token0, 0),
                    q_scratch + attention_rope_scratch_index(head, 0, 0),
                    bytes);
                std::memcpy(
                    args.packed.k + attention_packed_index(window, head, token0, 0),
                    k_scratch + attention_rope_scratch_index(head, 0, 0),
                    bytes);
                std::memcpy(
                    args.packed.v + attention_packed_index(window, head, token0, 0),
                    v_scratch + attention_rope_scratch_index(head, 0, 0),
                    bytes);
            }
        }

        for (int head = 0; head < StaticConfig::kHeads; ++head) {
            const std::size_t pad_values =
                static_cast<std::size_t>(
                    StaticConfig::kWindowTokensPadded - StaticConfig::kWindowTokens) *
                StaticConfig::kHeadDim;
            std::memset(
                args.packed.q +
                    attention_packed_index(window, head, StaticConfig::kWindowTokens, 0),
                0,
                pad_values * sizeof(std::uint16_t));
            std::memset(
                args.packed.k +
                    attention_packed_index(window, head, StaticConfig::kWindowTokens, 0),
                0,
                pad_values * sizeof(std::uint16_t));
            std::memset(
                args.packed.v +
                    attention_packed_index(window, head, StaticConfig::kWindowTokens, 0),
                0,
                pad_values * sizeof(std::uint16_t));
        }
    }
}

double direct_rope_pack_from_fused_scalar(
    const RopePackArgs& args,
    ThreadTeam& team,
    RopePackScratchView* scratch_by_thread) {
    if (scratch_by_thread == nullptr) {
        throw std::invalid_argument("RoPE scratch table is null");
    }
    for (int tid = 0; tid < team.size(); ++tid) {
        if (scratch_by_thread[tid].q == nullptr ||
            scratch_by_thread[tid].k == nullptr ||
            scratch_by_thread[tid].v == nullptr) {
            throw std::invalid_argument("RoPE scratch contains null thread buffer");
        }
    }
    RopePackArgs validate_args = args;
    validate_args.scratch = scratch_by_thread[0];
    validate_rope_pack_args(validate_args, true);

    const auto begin = Clock::now();
    team.run_indexed(args.packed.windows, [&](int tid, int window_begin, int window_end) {
        RopePackArgs local_args = args;
        local_args.scratch = scratch_by_thread[tid];
        direct_rope_pack_from_fused_scalar_range(local_args, window_begin, window_end);
    });
    return elapsed_ms(begin, Clock::now());
}

void direct_rope_pack_from_fused_scalar_flash_range(
    const RopePackArgs& args,
    int window_begin,
    int window_end,
    RopePackScratchView scratch) {
    validate_rope_pack_args(args, false);
    validate_window_range(window_begin, window_end, args.packed.windows);
    if (scratch.q == nullptr || scratch.k == nullptr || scratch.v == nullptr) {
        throw std::invalid_argument("Flash RoPE pack scratch contains null buffer");
    }

    const std::uint16_t zero = f32_to_bf16(0.0f);
    std::uint16_t* q_scratch = scratch.q;
    std::uint16_t* k_scratch = scratch.k;
    std::uint16_t* v_scratch = scratch.v;

    for (int window = window_begin; window < window_end; ++window) {
        for (int token0 = 0; token0 < StaticConfig::kWindowTokens;
             token0 += kAttentionRopePackTileTokens) {
            const int tile_tokens =
                std::min(kAttentionRopePackTileTokens, StaticConfig::kWindowTokens - token0);

            // Keep expensive fused_qkv reads token-major.  This matches the
            // canonical RoPE path and avoids the pathological 4608-element stride
            // that appeared in the first B2 direct-packed implementation.
            for (int local_token = 0; local_token < tile_tokens; ++local_token) {
                const int token = token0 + local_token;
                const int pos = window * StaticConfig::kWindowTokens + token;
                const float* cos_row =
                    args.cos_values + static_cast<std::size_t>(pos) * kAttentionHalfDim;
                const float* sin_row =
                    args.sin_values + static_cast<std::size_t>(pos) * kAttentionHalfDim;

                for (int head = 0; head < StaticConfig::kHeads; ++head) {
                    const std::uint16_t* q_src =
                        args.fused_qkv + attention_fused_index(window, token, 0, head, 0);
                    const std::uint16_t* k_src =
                        args.fused_qkv + attention_fused_index(
                            window,
                            token,
                            StaticConfig::kHidden,
                            head,
                            0);
                    const std::uint16_t* v_src =
                        args.fused_qkv + attention_fused_index(
                            window,
                            token,
                            2 * StaticConfig::kHidden,
                            head,
                            0);
                    std::uint16_t* q_dst =
                        q_scratch + attention_rope_scratch_index(head, local_token, 0);
                    std::uint16_t* k_dst =
                        k_scratch + attention_rope_scratch_index(head, local_token, 0);
                    std::uint16_t* v_dst =
                        v_scratch + attention_rope_scratch_index(head, local_token, 0);

                    for (int d = 0; d < kAttentionHalfDim; ++d) {
                        const int real_dim = 2 * d;
                        const int imag_dim = real_dim + 1;
                        const float c = cos_row[d];
                        const float s = sin_row[d];

                        const float qr = bf16_to_f32(q_src[real_dim]);
                        const float qi = bf16_to_f32(q_src[imag_dim]);
                        const float kr = bf16_to_f32(k_src[real_dim]);
                        const float ki = bf16_to_f32(k_src[imag_dim]);

                        q_dst[real_dim] = f32_to_bf16(qr * c - qi * s);
                        q_dst[imag_dim] = f32_to_bf16(qr * s + qi * c);
                        k_dst[real_dim] = f32_to_bf16(kr * c - ki * s);
                        k_dst[imag_dim] = f32_to_bf16(kr * s + ki * c);
                    }

                    std::memcpy(
                        v_dst,
                        v_src,
                        static_cast<std::size_t>(StaticConfig::kHeadDim) *
                            sizeof(std::uint16_t));
                }
            }

            for (int head = 0; head < StaticConfig::kHeads; ++head) {
                // Q/K are consumed as [128,64] A / [64,128] B tiles, so both
                // packed forms are dim-pair major.
                for (int d = 0; d < kAttentionHalfDim; ++d) {
                    const int real_dim = 2 * d;
                    for (int local_token = 0; local_token < tile_tokens; ++local_token) {
                        const int token = token0 + local_token;
                        const std::size_t dst_offset =
                            attention_flash_qk_packed_index(window, head, token, real_dim);
                        const std::uint16_t* q_src =
                            q_scratch + attention_rope_scratch_index(head, local_token, real_dim);
                        const std::uint16_t* k_src =
                            k_scratch + attention_rope_scratch_index(head, local_token, real_dim);
                        args.packed.q[dst_offset + 0] = q_src[0];
                        args.packed.q[dst_offset + 1] = q_src[1];
                        args.packed.k[dst_offset + 0] = k_src[0];
                        args.packed.k[dst_offset + 1] = k_src[1];
                    }
                }

                // V is consumed as a B matrix over token, so write token pairs
                // together.  Writing one token at a time would store every other
                // bf16 element and create poor store-combine behavior.
                const int token_pairs = (tile_tokens + 1) / 2;
                for (int pair = 0; pair < token_pairs; ++pair) {
                    const int local_token0 = 2 * pair;
                    const int local_token1 = local_token0 + 1;
                    const int token = token0 + local_token0;
                    const std::uint16_t* v0 =
                        v_scratch + attention_rope_scratch_index(head, local_token0, 0);
                    const std::uint16_t* v1 =
                        local_token1 < tile_tokens
                            ? v_scratch +
                                  attention_rope_scratch_index(head, local_token1, 0)
                            : nullptr;
                    for (int dim = 0; dim < StaticConfig::kHeadDim; ++dim) {
                        const std::size_t dst_offset =
                            attention_flash_v_packed_index(window, head, token, dim);
                        args.packed.v[dst_offset + 0] = v0[dim];
                        args.packed.v[dst_offset + 1] = v1 != nullptr ? v1[dim] : zero;
                    }
                }
            }
        }

        for (int head = 0; head < StaticConfig::kHeads; ++head) {
            for (int token = StaticConfig::kWindowTokens;
                 token < StaticConfig::kWindowTokensPadded;
                 ++token) {
                for (int d = 0; d < kAttentionHalfDim; ++d) {
                    const int real_dim = 2 * d;
                    const std::size_t dst_offset =
                        attention_flash_qk_packed_index(window, head, token, real_dim);
                    args.packed.q[dst_offset + 0] = zero;
                    args.packed.q[dst_offset + 1] = zero;
                    args.packed.k[dst_offset + 0] = zero;
                    args.packed.k[dst_offset + 1] = zero;
                }
                for (int dim = 0; dim < StaticConfig::kHeadDim; ++dim) {
                    args.packed.v[attention_flash_v_packed_index(window, head, token, dim)] =
                        zero;
                }
            }
        }
    }
}

double direct_rope_pack_from_fused_scalar_flash(
    const RopePackArgs& args,
    ThreadTeam& team,
    RopePackScratchView* scratch_by_thread) {
    if (scratch_by_thread == nullptr) {
        throw std::invalid_argument("Flash RoPE scratch table is null");
    }
    for (int tid = 0; tid < team.size(); ++tid) {
        if (scratch_by_thread[tid].q == nullptr ||
            scratch_by_thread[tid].k == nullptr ||
            scratch_by_thread[tid].v == nullptr) {
            throw std::invalid_argument("Flash RoPE scratch contains null thread buffer");
        }
    }
    validate_rope_pack_args(args, false);

    const auto begin = Clock::now();
    team.run_indexed(args.packed.windows, [&](int tid, int window_begin, int window_end) {
        direct_rope_pack_from_fused_scalar_flash_range(
            args,
            window_begin,
            window_end,
            scratch_by_thread[tid]);
    });
    return elapsed_ms(begin, Clock::now());
}

void build_shifted_last_row_mask(float* mask, std::size_t mask_values) {
    const std::size_t expected =
        static_cast<std::size_t>(StaticConfig::kWindowTokensPadded) *
        StaticConfig::kWindowTokensPadded;
    if (mask == nullptr || mask_values < expected) {
        throw std::invalid_argument("shifted last-row mask buffer is invalid");
    }

    std::fill(mask, mask + expected, 0.0f);
    constexpr int shift_h = StaticConfig::kWindowH / 2;
    constexpr int split_row = StaticConfig::kWindowH - shift_h;

    for (int row = 0; row < StaticConfig::kWindowTokens; ++row) {
        const int row_region = (row / StaticConfig::kWindowW) < split_row ? 0 : 1;
        for (int col = 0; col < StaticConfig::kWindowTokens; ++col) {
            const int col_region = (col / StaticConfig::kWindowW) < split_row ? 0 : 1;
            if (row_region != col_region) {
                mask[static_cast<std::size_t>(row) * StaticConfig::kWindowTokensPadded + col] =
                    -100.0f;
            }
        }
    }
}

int count_nonzero_values(const float* values, std::size_t count) {
    if (values == nullptr) {
        throw std::invalid_argument("count_nonzero_values received null buffer");
    }
    int out = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (values[i] != 0.0f) {
            ++out;
        }
    }
    return out;
}

bool is_last_latitude_window(int window) {
    return (window / StaticConfig::kWindowGridW) == (StaticConfig::kWindowGridH - 1);
}

int count_masked_windows(int windows) {
    if (windows < 0 || windows > StaticConfig::kWindows) {
        throw std::out_of_range("count_masked_windows windows is invalid");
    }
    int count = 0;
    for (int window = 0; window < windows; ++window) {
        if (is_last_latitude_window(window)) {
            ++count;
        }
    }
    return count;
}

double output_packed_to_wo_input_bf16(
    const OutputPackedToWoInputArgs& args,
    ThreadTeam& team) {
    validate_output_layout_args(args);

    const auto begin = Clock::now();
    team.run(args.windows, [&](int window_begin, int window_end) {
        for (int window = window_begin; window < window_end; ++window) {
            for (int token = 0; token < StaticConfig::kWindowTokens; ++token) {
                std::uint16_t* dst =
                    args.wo_input +
                    (static_cast<std::size_t>(window) * StaticConfig::kWindowTokens +
                     static_cast<std::size_t>(token)) *
                        StaticConfig::kHidden;
                for (int head = 0; head < StaticConfig::kHeads; ++head) {
                    const std::uint16_t* src =
                        args.output_packed + attention_packed_index(window, head, token, 0);
                    std::memcpy(
                        dst + static_cast<std::size_t>(head) * StaticConfig::kHeadDim,
                        src,
                        static_cast<std::size_t>(StaticConfig::kHeadDim) *
                            sizeof(std::uint16_t));
                }
            }
        }
    });
    return elapsed_ms(begin, Clock::now());
}

}  // namespace fuxi_nova
