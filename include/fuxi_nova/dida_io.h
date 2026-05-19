#pragma once

#include "fuxi_nova/model.h"

#include <cstddef>
#include <cstdint>

namespace fuxi_nova {

struct ModelBufferViews {
    const float* mean85 = nullptr;
    const float* std85 = nullptr;
    const std::uint8_t* channel_mask85 = nullptr;
};

void validate_model_buffers(const ModelBufferViews& buffers);

// 生产版 Stage10-C 输入侧的最小语义单元：给定 Fuxi85 逻辑通道和像素，
// 直接从 DIDA70/forcing/派生规则得到 normalize + reset 后的 f32 值。
// 这对应 bench 中的 stage10c_normalized_reset_input_value()，但不依赖
// bench 的 ThreadTeam 或 std::vector。
float dida_direct_normalized_reset_value(
    int fuxi_channel,
    std::size_t pixel,
    ConstF32NchwView dida_input,
    const ForcingState& forcing,
    const ModelBufferViews& buffers);

// 把 DIDA70 + forcing 物化成 reset 后的 Fuxi85。生产热路径长期应避免
// 这个大张量；它主要用于 Phase1-B 对拍、调试和验证 DIDA-direct 语义。
void materialize_reset_fuxi85_for_debug(
    ConstF32NchwView dida_input,
    const ForcingState& forcing,
    const ModelBufferViews& buffers,
    F32NchwView fuxi85_output);

}  // namespace fuxi_nova
