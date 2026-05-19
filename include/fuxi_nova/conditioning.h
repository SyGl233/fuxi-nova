#pragma once

#include "fuxi_nova/model.h"
#include "fuxi_nova/thread_team.h"

#include <cstdint>

namespace fuxi_nova {

struct TimestepEmbedLayerWeights {
    const float* w0 = nullptr;  // [hidden, embed_freq]
    const float* b0 = nullptr;  // [hidden]
    const float* w2 = nullptr;  // [hidden, hidden]
    const float* b2 = nullptr;  // [hidden]
    bool periodic = false;
};

struct TimestepEmbedWeights {
    TimestepEmbedLayerWeights step;
    TimestepEmbedLayerWeights hour;
    TimestepEmbedLayerWeights doy;
};

struct TimestepEmbedWorkspace {
    float* hidden0 = nullptr;    // [hidden]
    float* activated = nullptr;  // [hidden]
    float* layer_out = nullptr;  // [hidden]
};

double generate_timestep_embed(
    Timestamp timestamp,
    const TimestepEmbedWeights& weights,
    TimestepEmbedWorkspace workspace,
    float* embed,
    ThreadTeam& team);

void compute_silu_embed(
    const float* embed,
    int count,
    float* silu_embed,
    ThreadTeam& team);

void compute_adaln_modulation_bf16(
    const float* silu_embed,
    const std::uint16_t* weight,
    const std::uint16_t* bias,
    int rows,
    float* modulation,
    ThreadTeam& team);

struct BlockAdalnModulationArgs {
    const float* embed = nullptr;                       // [hidden]
    const std::uint16_t* const* weights = nullptr;      // blocks x [4*hidden, hidden]
    const std::uint16_t* const* biases = nullptr;       // blocks x [4*hidden]
    float* const* modulations = nullptr;                // blocks x [4*hidden]
    int blocks = StaticConfig::kBlocks;
    float* silu_workspace = nullptr;                    // [hidden]
};

double generate_block_adaln_modulations_bf16(
    const BlockAdalnModulationArgs& args,
    ThreadTeam& team);

struct FinalAdalnTimings {
    double silu_ms = 0.0;
    double modulation_ms = 0.0;
    double layernorm_affine_residual_ms = 0.0;
    double total_ms = 0.0;
};

struct FinalAdalnResidualArgs {
    const float* embed = nullptr;                       // [hidden]
    const std::uint16_t* block29_token_major = nullptr; // [tokens, hidden]
    const std::uint16_t* h0_token_major = nullptr;      // [tokens, hidden]
    const std::uint16_t* weight = nullptr;              // [2*hidden, hidden]
    const std::uint16_t* bias = nullptr;                // [2*hidden]
    std::uint16_t* final_h = nullptr;                   // [tokens, hidden]
    float* final_modulation = nullptr;                  // [2*hidden]
    float* silu_workspace = nullptr;                    // [hidden]
};

FinalAdalnTimings run_final_adaln_residual_bf16(
    const FinalAdalnResidualArgs& args,
    ThreadTeam& team);

}  // namespace fuxi_nova
