#pragma once

#include "fuxi_nova/static_config.h"

#include <array>
#include <cstddef>
#include <string_view>

namespace fuxi_nova {

// 这里的 Fuxi85 顺序必须与 PyTorch/FuxiCpp 的 Fuxi_channel 保持一致。
// Stage10-C 目前虽然不物化 Fuxi85 大张量，但 patch/deconv 权重仍按该
// 逻辑顺序解释，因此这些 id 是权重通道语义的一部分。
struct ChannelMapping {
    static constexpr int kForcingChannels = 2;

    static constexpr int kFuxiMsl = 65;
    static constexpr int kFuxiT2m = 66;
    static constexpr int kFuxiD2m = 67;
    static constexpr int kFuxiSst = 68;
    static constexpr int kFuxiWs10m = 69;
    static constexpr int kFuxiWs100m = 70;
    static constexpr int kFuxiU10m = 71;
    static constexpr int kFuxiV10m = 72;
    static constexpr int kFuxiTcw = 83;
    static constexpr int kFuxiTp = 84;

    static constexpr int kDidaU10m = 0;
    static constexpr int kDidaV10m = 1;
    static constexpr int kDidaT2m = 2;
    static constexpr int kDidaMsl = 3;
    static constexpr int kDidaD2m = 4;

    // Fuxi85 channel index -> DIDA70 channel index.
    // -1 表示该 Fuxi 通道来自 forcing、派生值或 zero/reset 逻辑。
    static constexpr std::array<int, StaticConfig::kInputChannels> kFuxiToDida = {
        5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
        57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69,
        31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
        44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56,
        18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
        3, 2, 4, -1, -1, -1, 0, 1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1,
    };

    // DIDA70 channel index -> Fuxi85 channel index，用于 degenerate_output。
    static constexpr std::array<int, StaticConfig::kDidaChannels> kDidaToFuxi = {
        71, 72, 66, 65, 67,
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
        52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64,
        26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38,
        39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51,
        13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    };

    // reset_input 后固定为 0 的 Fuxi85 额外通道。
    static constexpr std::array<int, 12> kZeroFuxiChannels = {
        70, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    };
};

constexpr bool is_fuxi_q_channel(int fuxi_channel) {
    return fuxi_channel >= 52 && fuxi_channel <= 64;
}

constexpr bool is_dida_q_channel(int dida_channel) {
    return dida_channel >= 18 && dida_channel <= 30;
}

constexpr bool is_fuxi_zero_channel(int fuxi_channel) {
    for (const int c : ChannelMapping::kZeroFuxiChannels) {
        if (c == fuxi_channel) {
            return true;
        }
    }
    return false;
}

constexpr int fuxi_to_dida_channel(int fuxi_channel) {
    return (fuxi_channel >= 0 && fuxi_channel < StaticConfig::kInputChannels)
        ? ChannelMapping::kFuxiToDida[static_cast<std::size_t>(fuxi_channel)]
        : -1;
}

constexpr int dida_to_fuxi_channel(int dida_channel) {
    return (dida_channel >= 0 && dida_channel < StaticConfig::kDidaChannels)
        ? ChannelMapping::kDidaToFuxi[static_cast<std::size_t>(dida_channel)]
        : -1;
}

std::string_view fuxi_channel_name(int fuxi_channel);
std::string_view dida_channel_name(int dida_channel);

}  // namespace fuxi_nova
