#pragma once

#include "fuxi_nova/thread_team.h"

#include <cstdint>

namespace fuxi_nova {

struct DeconvHeadScatterArgs {
    const std::uint16_t* gemm = nullptr;
    const std::uint16_t* bias = nullptr;
    int out_channels = 0;
    int channel_offset = 0;
    float* output_fuxi85 = nullptr;
};

// 普通 deconv head scatter：GEMM 输出形状为
// [tokens, out_channels * kDeconvKernel * kDeconvKernel]，输出写到
// Fuxi85 OutputNCHW 的 [channel_offset, channel_offset + out_channels)。
void scatter_deconv_head_range(
    const DeconvHeadScatterArgs& args,
    int channel_begin,
    int channel_end);

void scatter_deconv_head(
    const DeconvHeadScatterArgs& args,
    ThreadTeam& team);

struct DeconvDidaScatterArgs {
    const std::uint16_t* gemm = nullptr;
    const std::uint16_t* bias = nullptr;

    const int* selected_local_channels = nullptr;
    const int* dida_channels = nullptr;
    int selected_count = 0;
    int fuxi_channel_offset = 0;

    const float* mean85 = nullptr;
    const float* std85 = nullptr;
    float* output_dida70 = nullptr;
};

// Stage10-C DIDA-direct scatter：只计算 DIDA70 需要的 selected channels，
// scatter 后立即执行对应 Fuxi85 通道的 unnormalize，并对 DIDA q 通道做
// 0.001 输出缩放。这样避免物化完整 Fuxi85 output。
void scatter_deconv_subset_to_dida_range(
    const DeconvDidaScatterArgs& args,
    int selected_begin,
    int selected_end);

void scatter_deconv_subset_to_dida(
    const DeconvDidaScatterArgs& args,
    ThreadTeam& team);

}  // namespace fuxi_nova
