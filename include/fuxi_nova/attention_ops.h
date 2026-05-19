#pragma once

#include "fuxi_nova/static_config.h"
#include "fuxi_nova/thread_team.h"

#include <cstddef>
#include <cstdint>

namespace fuxi_nova {

constexpr int kAttentionQkvDim = 3 * StaticConfig::kHidden;
constexpr int kAttentionHalfDim = StaticConfig::kHeadDim / 2;
constexpr int kAttentionRopePackTileTokens = 32;

std::size_t attention_packed_elements(int windows);
std::size_t attention_fused_index(int window, int token, int qkv_offset, int head, int dim);
std::size_t attention_packed_index(int window, int head, int token, int dim);
std::size_t attention_rope_scratch_index(int head, int token_in_tile, int dim);

struct PackedQkvView {
    std::uint16_t* q = nullptr; // [windows, heads, padded_tokens, head_dim]
    std::uint16_t* k = nullptr; // [windows, heads, padded_tokens, head_dim]
    std::uint16_t* v = nullptr; // [windows, heads, padded_tokens, head_dim]
    int windows = StaticConfig::kWindows;
};

struct RopePackScratchView {
    std::uint16_t* q = nullptr; // [heads, tile_tokens, head_dim]
    std::uint16_t* k = nullptr; // [heads, tile_tokens, head_dim]
    std::uint16_t* v = nullptr; // [heads, tile_tokens, head_dim]
};

struct RopePackArgs {
    const std::uint16_t* fused_qkv = nullptr; // [windows*valid_tokens, 3*hidden]
    PackedQkvView packed{};
    const float* cos_values = nullptr;        // [windows*valid_tokens, head_dim/2]
    const float* sin_values = nullptr;        // [windows*valid_tokens, head_dim/2]
    RopePackScratchView scratch{};
};

void direct_rope_pack_from_fused_scalar_range(
    const RopePackArgs& args,
    int window_begin,
    int window_end);

double direct_rope_pack_from_fused_scalar(
    const RopePackArgs& args,
    ThreadTeam& team,
    RopePackScratchView* scratch_by_thread);

void build_shifted_last_row_mask(float* mask, std::size_t mask_values);
int count_nonzero_values(const float* values, std::size_t count);
bool is_last_latitude_window(int window);
int count_masked_windows(int windows);

struct OutputPackedToWoInputArgs {
    const std::uint16_t* output_packed = nullptr; // [windows, heads, padded_tokens, head_dim]
    std::uint16_t* wo_input = nullptr;            // [windows*valid_tokens, hidden]
    int windows = StaticConfig::kWindows;
};

double output_packed_to_wo_input_bf16(
    const OutputPackedToWoInputArgs& args,
    ThreadTeam& team);

}  // namespace fuxi_nova
