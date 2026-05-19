#pragma once

#include "fuxi_nova/static_config.h"
#include "fuxi_nova/thread_team.h"

#include <cstddef>
#include <cstdint>

namespace fuxi_nova {

struct RmsNormScaleArgs {
    const std::uint16_t* input = nullptr;       // [rows, cols]
    const std::uint16_t* norm_weight = nullptr; // [cols]
    const float* scale = nullptr;               // [cols]
    std::uint16_t* output = nullptr;            // [rows, cols]
    int rows = StaticConfig::kTokens;
    int cols = StaticConfig::kHidden;
};

struct ResidualGateArgs {
    const std::uint16_t* residual = nullptr; // [rows, cols]
    const std::uint16_t* branch = nullptr;   // [rows, cols]
    const float* gate = nullptr;             // [cols]
    std::uint16_t* output = nullptr;         // [rows, cols]
    int rows = StaticConfig::kTokens;
    int cols = StaticConfig::kHidden;
};

// SwinBlock 的 AdaLN 分支使用 RMSNorm 形式：
// output = bf16((input / rms(input)) * norm_weight * (1 + scale))
double run_rmsnorm_scale_bf16(const RmsNormScaleArgs& args, ThreadTeam& team);

// SwinBlock 残差门控：
// output = bf16(residual + gate * branch)
double run_residual_gate_bf16(const ResidualGateArgs& args, ThreadTeam& team);

// FFN 的 SwiGLU 逐元素门控，原位覆盖 w1_gate：
// w1_gate = bf16(silu(w1_gate) * w3)
double run_silu_gate_inplace_bf16(
    std::uint16_t* w1_gate,
    const std::uint16_t* w3,
    std::size_t count,
    ThreadTeam& team);

}  // namespace fuxi_nova
