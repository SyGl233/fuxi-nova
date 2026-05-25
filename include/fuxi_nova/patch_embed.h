#pragma once

#include "fuxi_nova/dida_io.h"

#include <cstdint>

namespace fuxi_nova {

struct PatchIm2ColShape {
    int k_padded = 0;
};

int patch_im2col_raw_k();
int patch_im2col_raw_k_for_channels(int channels);
void validate_patch_im2col_shape(PatchIm2ColShape shape);
void validate_patch_im2col_shape_for_channels(int channels, PatchIm2ColShape shape);

// 通用 NCHW f32 -> BF16 patch im2col producer，用于 const embed、
// debug 版 Fuxi85 patch embed 等路径。input.channels 由调用方提供，
// 不携带 DIDA/forcing/reset 语义。
void build_patch_im2col_from_nchw_bf16_range(
    ConstF32NchwView input,
    PatchIm2ColShape shape,
    int token_begin,
    int token_end,
    std::uint16_t* im2col);

void build_patch_im2col_from_nchw_bf16(
    ConstF32NchwView input,
    PatchIm2ColShape shape,
    std::uint16_t* im2col);

// 生产版 DIDA-direct patch producer 的 range 入口。
// 调用方负责并行调度 token range；这样 bench 可以继续复用原来的
// persistent ThreadTeam，生产 runtime 后续也可以接自己的 ThreadTeam。
void build_patch_im2col_from_dida_direct_bf16_range(
    ConstF32NchwView dida_input,
    const ForcingState& forcing,
    const ModelBufferViews& buffers,
    PatchIm2ColShape shape,
    int token_begin,
    int token_end,
    std::uint16_t* im2col);

// Phase9A: DIDA-direct patch producer 直接写 SME A-pack layout。
//
// a_packed 描述一个连续 token block，逻辑 shape 为 [rows, shape.k_padded]，
// 物理 layout 与 SME A 侧一致：
//   a_packed[(k/2) * 2 * rows + 2 * row + lane] = A[row, k + lane]
// 其中 k 为偶数，lane=0/1。rows 必须为正，且 token_begin + rows 不能越界。
void build_patch_im2col_a_packed_from_dida_direct_bf16_block(
    ConstF32NchwView dida_input,
    const ForcingState& forcing,
    const ModelBufferViews& buffers,
    PatchIm2ColShape shape,
    int token_begin,
    int rows,
    std::uint16_t* a_packed);

// 单线程便利入口，主要用于小规模 smoke/ref。性能路径应优先调用 range
// 版本并由外层 runtime 负责并行。
void build_patch_im2col_from_dida_direct_bf16(
    ConstF32NchwView dida_input,
    const ForcingState& forcing,
    const ModelBufferViews& buffers,
    PatchIm2ColShape shape,
    std::uint16_t* im2col);

// Patch embed GEMM 后处理的 range 入口。这里不创建线程，只处理
// [row_begin, row_end)；外层 bench/runtime 负责并行调度。
void add_bias_bf16_range(
    const std::uint16_t* input,
    const std::uint16_t* bias,
    int rows,
    int cols,
    int row_begin,
    int row_end,
    std::uint16_t* output);

// 与当前 Stage10-C dump 对拍口径保持一致：方差分母使用 cols - 1。
// 不要随意改成 cols，否则会重新引入 LayerNorm 系统性比例偏差。
void layernorm_bf16_range(
    const std::uint16_t* input,
    const float* weight,
    int rows,
    int cols,
    int row_begin,
    int row_end,
    std::uint16_t* output);

}  // namespace fuxi_nova
