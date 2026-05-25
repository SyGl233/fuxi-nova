#pragma once

#include "fuxi_nova/attention_ops.h"
#include "fuxi_nova/conditioning.h"
#include "fuxi_nova/dida_io.h"
#include "fuxi_nova/deconv.h"
#include "fuxi_nova/patch_embed.h"
#include "fuxi_nova/static_config.h"
#include "fuxi_nova/thread_team.h"

#include <cstdint>
#include <limits>

namespace fuxi_nova::model::sme {

// 生产层 SME GEMM 边界。
//
// 这个头文件只暴露普通 C++ 指针接口，不包含 SME intrinsic，也不要求
// 调用方使用 -march=sme 编译。真正的 SME 指令只存在于
// fuxi_nova_sme_kernels 中，生产 model_sme 层通过链接关系调用它。
void gemm_4za_scratch_packed_b_range(
    int m_begin,
    int m_end,
    int m_block,
    int n,
    int k,
    const std::uint16_t* a_rowmajor,
    int lda,
    const std::uint16_t* b_packed,
    std::uint16_t* c,
    int ldc,
    std::uint16_t* scratch);

void gemm_4za_kblocked_accum_packed_b_range(
    int m_begin,
    int m_end,
    int m_block,
    int n,
    int k,
    int k_tile,
    const std::uint16_t* a_rowmajor,
    int lda,
    const std::uint16_t* b_packed,
    std::uint16_t* c,
    int ldc,
    std::uint16_t* scratch,
    float* c_accum);

void gemm_4za_prepacked_a_kblocked_accum_packed_b(
    int m_block,
    int n,
    int k,
    int k_tile,
    const std::uint16_t* a_packed,
    const std::uint16_t* b_packed,
    std::uint16_t* c,
    int ldc,
    float* c_accum);

void gemm_4za_prepacked_a_kblocked_accum_packed_b_group(
    int m_block,
    int n,
    int k,
    int k_tile,
    int block_count,
    const std::uint16_t* a_packed_group,
    const std::uint16_t* b_packed,
    std::uint16_t* c,
    int ldc,
    float* c_accum);

struct PatchEmbedSmeArgs {
    ConstF32NchwView dida_input{};
    const ForcingState* forcing = nullptr;
    ModelBufferViews buffers{};
    PatchIm2ColShape im2col_shape{};

    const std::uint16_t* weight_packed = nullptr;
    const std::uint16_t* bias = nullptr;
    const float* norm_weight = nullptr;

    std::uint16_t* im2col = nullptr;
    std::uint16_t* gemm = nullptr;
    std::uint16_t* middle = nullptr;
    std::uint16_t* output = nullptr;

    int m_block = 64;
    int hidden = StaticConfig::kHidden;
    bool use_kblocked_gemm = false;
    int k_tile = 1536;
    bool use_im2col_pack_fusion = false;
    int im2col_pack_group_blocks = 1;
};

struct ConvEmbedSmeArgs {
    ConstF32NchwView input{};
    PatchIm2ColShape im2col_shape{};

    const std::uint16_t* weight_packed = nullptr;
    const std::uint16_t* bias = nullptr;
    const float* norm_weight = nullptr;

    std::uint16_t* im2col = nullptr;
    std::uint16_t* gemm = nullptr;
    std::uint16_t* middle = nullptr;
    std::uint16_t* output = nullptr;

    int m_block = 64;
    int hidden = StaticConfig::kHidden;
};

struct PatchEmbedSmeTimings {
    double im2col_ms = 0.0;
    double gemm_ms = 0.0;
    double bias_ms = 0.0;
    double layernorm_ms = 0.0;

    double total_ms() const;
};

using ConvEmbedSmeTimings = PatchEmbedSmeTimings;

struct DeconvSmeTimings {
    double gemm_ms = 0.0;
    double scatter_ms = 0.0;

    double total_ms() const;
};

struct FfnSmeTimings {
    double w1_ms = 0.0;
    double w3_ms = 0.0;
    double gate_ms = 0.0;
    double w2_ms = 0.0;
    double total_ms = 0.0;
};

enum class FfnGateImpl {
    ScalarSelected = 0,  // 当前编译期 SiLU 选择：reference exp 或 fast poly5。
    FastRational = 1,   // FuxiCpp rational SiLU: x>=4 -> x, x<=-4 -> 0, else x*(0.5+x/(4+|x|))。
    SveFastRational = 2,
    SveFexpa = 3,
};

struct FfnTileScratchView {
    std::uint16_t* w1_gate = nullptr; // [tile_rows, ffn_hidden]
    std::uint16_t* w3_out = nullptr;  // [tile_rows, ffn_hidden]
};

struct FfnFusedScratchView {
    float* w1_colmajor = nullptr;           // [m_block, fused_k_tile] in column-major form
    std::uint16_t* gate_a_packed = nullptr; // packed [m_block, fused_k_tile] for W2 A side
    float* c_accum = nullptr;               // [m_block, hidden] FP32 partial accumulation
};

struct FfnSmeArgs {
    const std::uint16_t* input = nullptr;     // [rows, hidden]
    const std::uint16_t* w1_packed = nullptr; // packed [hidden, ffn_hidden]
    const std::uint16_t* w3_packed = nullptr; // packed [hidden, ffn_hidden]
    const std::uint16_t* w2_packed = nullptr; // packed [ffn_hidden, hidden]

    std::uint16_t* w1_gate = nullptr;         // full path: [rows, ffn_hidden]
    std::uint16_t* w3_out = nullptr;          // full path: [rows, ffn_hidden]
    std::uint16_t* output = nullptr;          // [rows, hidden]

    int rows = StaticConfig::kTokens;
    int m_block = 64;
    int hidden = StaticConfig::kHidden;
    int ffn_hidden = StaticConfig::kFfnHidden;

    bool tiled = false;
    int tile_rows = 0; // 0 means m_block; must be m_block-aligned when tiled
    int w2_tile_rows = 0; // 0 means tile_rows; Phase6B W2-only row blocking diagnostic
    FfnTileScratchView* tile_scratch_by_thread = nullptr; // [ThreadTeam::size()]
    bool gate_pack_fusion = false; // tiled path: write SiLU(w1)*w3 directly into W2 A-pack scratch
    FfnGateImpl gate_impl = FfnGateImpl::ScalarSelected;
    bool fused = false; // Phase6C-C: fused W1/W3/gate/W2 worker
    int fused_k_tile = 1024;
    FfnFusedScratchView* fused_scratch_by_thread = nullptr; // [ThreadTeam::size()]
    const std::uint16_t* residual = nullptr; // optional fused residual source [rows, hidden]
    const float* residual_gate = nullptr;    // optional fused residual gate [hidden]
    bool residual_fusion = false;            // fused path: output = residual + gate * FFN(input)
};

struct SoftmaxDiagStats {
    std::uint64_t sampled = 0;
    std::uint64_t lt_neg20 = 0;
    std::uint64_t lt_neg40 = 0;
    std::uint64_t lt_neg80 = 0;
    std::uint64_t lt_neg100 = 0;
    std::uint64_t lt_neg700 = 0;
    std::uint64_t masked_skipped = 0;
    double min_arg = std::numeric_limits<double>::infinity();
    double max_arg = -std::numeric_limits<double>::infinity();
};

struct AttentionCoreSmeTimings {
    double input_pack_thread_avg_ms = 0.0;
    double q_pack_thread_avg_ms = 0.0;
    double kv_pack_thread_avg_ms = 0.0;
    double qk_thread_avg_ms = 0.0;
    double p_zero_thread_avg_ms = 0.0;
    double online_softmax_thread_avg_ms = 0.0;
    double softmax_thread_avg_ms = 0.0;
    double softmax_thread_min_ms = 0.0;
    double softmax_thread_max_ms = 0.0;
    double p_pack_thread_avg_ms = 0.0;
    double pv_gemm_thread_avg_ms = 0.0;
    double pv_accumulate_thread_avg_ms = 0.0;
    double finalize_thread_avg_ms = 0.0;
    double pv_thread_avg_ms = 0.0;
    double worker_thread_avg_total_ms = 0.0;
    double wall_ms = 0.0;
    int masked_slices = 0;
    int flash_q_tiles = 0;
    int flash_kv_tiles = 0;
    int flash_active_pv_tiles = 0;
    int flash_skipped_pv_tiles = 0;
    SoftmaxDiagStats softmax_diag{};
};

struct AttentionCoreScratchView {
    std::uint16_t* q_packed = nullptr;    // [padded_tokens, head_dim]
    std::uint16_t* kt_rowmajor = nullptr; // [head_dim, padded_tokens]
    std::uint16_t* kt_packed = nullptr;   // packed [head_dim, padded_tokens]
    std::uint16_t* v_packed = nullptr;    // packed [padded_tokens, head_dim]
    std::uint16_t* s = nullptr;           // [padded_tokens, padded_tokens]
    std::uint16_t* p = nullptr;           // [padded_tokens, padded_tokens]
    std::uint16_t* p_packed = nullptr;    // packed [padded_tokens, padded_tokens]
    float* softmax_scratch = nullptr;     // [valid_tokens]

    // Phase2D FlashAttention v0 scratch. 这些 buffer 只在 use_flash_attention
    // 时使用；默认 materialized core 仍只需要上面的 S/P/P_packed scratch。
    std::uint16_t* o_partial = nullptr;   // [flash_q_tile, head_dim]
    float* flash_row_max = nullptr;       // [flash_q_tile]
    float* flash_row_sum = nullptr;       // [flash_q_tile]
    float* flash_o_acc = nullptr;         // [flash_q_tile, head_dim]
};

enum class AttentionSoftmaxImpl {
    ProdDouble = 0,  // 原生产路径：double std::exp，最高保守性
    SvePolyExp5 = 1, // Phase5B：SVE 5阶 polynomial exp，FlashAttention online softmax 专用
    SvePolyExp7 = 2, // 保守备选：更准但略慢
    SveFexpaExp2 = 3, // Phase5C：Arm FEXPA + 2阶残差，速度更高且精度接近 poly7
};

struct AttentionCoreSmeArgs {
    const std::uint16_t* q = nullptr; // canonical row-major, or Flash tile-packed when qkv_flash_packed
    const std::uint16_t* k = nullptr; // canonical row-major, or Flash tile-packed when qkv_flash_packed
    const std::uint16_t* v = nullptr; // canonical row-major, or Flash tile-packed when qkv_flash_packed
    std::uint16_t* output = nullptr;  // [windows, heads, padded_tokens, head_dim]

    const float* shifted_last_row_mask = nullptr; // [padded_tokens, padded_tokens]
    bool odd_last_row_mask = false;
    int windows = StaticConfig::kWindows;
    bool use_flash_attention = false;
    bool qkv_flash_packed = false;
    bool use_flash_kv_cache = false;
    bool detail_timing = false;
    AttentionSoftmaxImpl softmax_impl = AttentionSoftmaxImpl::ProdDouble;
    int flash_kv_tile = StaticConfig::kAttnTile;
};

struct AttentionWoSmeTimings {
    double input_layout_ms = 0.0;
    double projection_ms = 0.0;
    double total_ms = 0.0;
};

struct AttentionPipelineSmeTimings {
    double projection_pack_only_ms = 0.0;
    double projection_ms = 0.0;
    double rope_pack_ms = 0.0;
    AttentionCoreSmeTimings attention{};
    AttentionWoSmeTimings wo{};
    double total_ms = 0.0;
};

struct AttentionPipelineScratchView {
    RopePackScratchView rope{};
    AttentionCoreScratchView core{};
};

struct AttentionPipelineSmeArgs {
    const std::uint16_t* hidden = nullptr;          // [windows * valid_tokens, hidden]
    const std::uint16_t* qkv_weight_packed = nullptr; // packed [hidden, 3 * hidden]
    std::uint16_t* fused_qkv = nullptr;             // [windows * valid_tokens, 3 * hidden]
    PackedQkvView packed_qkv{};                     // canonical or Flash tile-packed Q/K/V workspace
    std::uint16_t* output_packed = nullptr;         // [windows, heads, padded_tokens, head_dim]

    const std::uint16_t* wo_weight_packed = nullptr; // packed [hidden, hidden]
    std::uint16_t* wo_input = nullptr;              // [windows * valid_tokens, hidden]
    std::uint16_t* wo_output = nullptr;             // [windows * valid_tokens, hidden]
    bool enable_wo = true;

    const float* cos_values = nullptr;              // [windows * valid_tokens, head_dim / 2]
    const float* sin_values = nullptr;              // [windows * valid_tokens, head_dim / 2]
    const float* shifted_last_row_mask = nullptr;   // [padded_tokens, padded_tokens]
    bool odd_last_row_mask = false;

    int rows = StaticConfig::kTokens;
    int windows = StaticConfig::kWindows;
    int m_block = 64;
    bool measure_projection_pack_only = true;
    bool use_flash_attention = false;
    bool use_flash_qkv_prepack = false;
    bool use_flash_kv_cache = false;
    bool attention_core_detail_timing = false;
    AttentionSoftmaxImpl attention_softmax_impl = AttentionSoftmaxImpl::ProdDouble;
    int flash_kv_tile = StaticConfig::kAttnTile;
};

struct SwinBlockSmeTimings {
    double norm1_ms = 0.0;
    double shift_to_attention_ms = 0.0;
    AttentionPipelineSmeTimings attention{};
    double unshift_from_attention_ms = 0.0;
    double residual1_ms = 0.0;
    double norm2_ms = 0.0;
    FfnSmeTimings ffn{};
    double residual2_ms = 0.0;
    double total_ms = 0.0;
};

struct SwinBlockWorkspaceView {
    std::uint16_t* norm1_out = nullptr;             // [tokens, hidden]
    std::uint16_t* shifted_attention_input = nullptr; // [tokens, hidden]
    std::uint16_t* fused_qkv = nullptr;             // [tokens, 3 * hidden]
    PackedQkvView packed_qkv{};
    std::uint16_t* attention_packed_output = nullptr; // [windows, heads, padded_tokens, head_dim]
    std::uint16_t* wo_input = nullptr;              // [tokens, hidden]
    std::uint16_t* attention_windows_output = nullptr; // [tokens, hidden]
    std::uint16_t* attention_canonical_output = nullptr; // [tokens, hidden]
    std::uint16_t* after_attention = nullptr;       // [tokens, hidden]
    std::uint16_t* norm2_out = nullptr;             // [tokens, hidden]
    std::uint16_t* w1_gate = nullptr;               // full path [tokens, ffn_hidden], tiled path backing storage
    std::uint16_t* w3_out = nullptr;                // full path [tokens, ffn_hidden], tiled path backing storage
    std::uint16_t* ffn_output = nullptr;            // [tokens, hidden]
};

struct SwinBlockSmeArgs {
    const std::uint16_t* input = nullptr;           // canonical WindowMajor [tokens, hidden]
    std::uint16_t* output = nullptr;                // canonical WindowMajor [tokens, hidden]

    const float* scale1 = nullptr;                  // [hidden]
    const float* gate1 = nullptr;                   // [hidden]
    const float* scale2 = nullptr;                  // [hidden]
    const float* gate2 = nullptr;                   // [hidden]

    const std::uint16_t* norm1_weight = nullptr;    // [hidden]
    const std::uint16_t* norm2_weight = nullptr;    // [hidden]
    const std::uint16_t* qkv_weight_packed = nullptr;
    const std::uint16_t* wo_weight_packed = nullptr;
    const std::uint16_t* w1_packed = nullptr;
    const std::uint16_t* w3_packed = nullptr;
    const std::uint16_t* w2_packed = nullptr;

    const float* cos_values = nullptr;
    const float* sin_values = nullptr;
    const float* shifted_last_row_mask = nullptr;

    SwinBlockWorkspaceView workspace{};

    bool shifted = false;
    int rows = StaticConfig::kTokens;
    int windows = StaticConfig::kWindows;
    int m_block = 64;
    bool measure_projection_pack_only = true;
    bool ffn_tiled = false;
    int ffn_tile_rows = 0;
    int ffn_w2_tile_rows = 0;
    FfnTileScratchView* ffn_tile_scratch_by_thread = nullptr;
    bool use_flash_attention = false;
    bool use_flash_qkv_prepack = false;
    bool use_flash_kv_cache = false;
    bool attention_core_detail_timing = false;
    bool ffn_gate_pack_fusion = false;
    AttentionSoftmaxImpl attention_softmax_impl = AttentionSoftmaxImpl::ProdDouble;
    FfnGateImpl ffn_gate_impl = FfnGateImpl::ScalarSelected;
    bool ffn_fused = false;
    int ffn_fused_k_tile = 1024;
    FfnFusedScratchView* ffn_fused_scratch_by_thread = nullptr;
    int flash_kv_tile = StaticConfig::kAttnTile;
    bool small_op_sve = false;
    bool ffn_residual2_fusion = false;
};

struct SwinBlockParameterView {
    const float* modulation = nullptr;              // [4, hidden]: scale1, gate1, scale2, gate2
    const std::uint16_t* norm1_weight = nullptr;    // [hidden]
    const std::uint16_t* norm2_weight = nullptr;    // [hidden]
    const std::uint16_t* qkv_weight_packed = nullptr;
    const std::uint16_t* wo_weight_packed = nullptr;
    const std::uint16_t* w1_packed = nullptr;
    const std::uint16_t* w3_packed = nullptr;
    const std::uint16_t* w2_packed = nullptr;
};

struct FfnWeightStageView {
    std::uint16_t* w1_packed = nullptr; // packed [hidden, ffn_hidden]
    std::uint16_t* w3_packed = nullptr; // packed [hidden, ffn_hidden]
    std::uint16_t* w2_packed = nullptr; // packed [ffn_hidden, hidden]
};

struct AttentionWeightStageView {
    std::uint16_t* qkv_weight_packed = nullptr; // packed [hidden, 3 * hidden]
    std::uint16_t* wo_weight_packed = nullptr;  // packed [hidden, hidden]
};

using SwinBlockProgressCallback = void (*)(
    int block,
    bool shifted,
    const SwinBlockSmeTimings* timing,
    const void* user);

using DecoderOneStepProgressCallback = void (*)(
    const char* stage,
    double stage_ms,
    const void* user);

struct SwinBlockChainSmeTimings {
    double total_ms = 0.0;
    double attention_weight_stage_ms = 0.0;
    double ffn_weight_stage_ms = 0.0;
    double ffn_weight_prefetch_submit_ms = 0.0;
    double ffn_weight_prefetch_wait_ms = 0.0;
    double ffn_weight_prefetch_sync_copy_ms = 0.0;
    double ffn_weight_prefetch_async_copy_ms = 0.0;
};

struct SwinBlockChainSmeArgs {
    // 30 层主干允许原地更新 hidden：每个 block 会在读完 input 后才写回 output。
    // 因此 hidden_in_out 可以作为所有 block 的 input/output 单 buffer。
    std::uint16_t* hidden_in_out = nullptr;         // canonical WindowMajor [tokens, hidden]
    const SwinBlockParameterView* blocks = nullptr; // [block_count]
    int block_count = StaticConfig::kBlocks;

    const float* cos_values = nullptr;
    const float* sin_values = nullptr;
    const float* shifted_last_row_mask = nullptr;

    SwinBlockWorkspaceView workspace{};
    SwinBlockSmeTimings* per_block_timings = nullptr; // optional [block_count]

    int rows = StaticConfig::kTokens;
    int windows = StaticConfig::kWindows;
    int m_block = 64;
    bool measure_projection_pack_only = true;

    SwinBlockProgressCallback progress_callback = nullptr;
    const void* progress_user = nullptr;

    bool ffn_tiled = false;
    int ffn_tile_rows = 0;
    int ffn_w2_tile_rows = 0;
    FfnTileScratchView* ffn_tile_scratch_by_thread = nullptr;
    bool use_flash_attention = false;
    bool use_flash_qkv_prepack = false;
    bool use_flash_kv_cache = false;
    bool attention_core_detail_timing = false;
    bool ffn_gate_pack_fusion = false;
    FfnGateImpl ffn_gate_impl = FfnGateImpl::ScalarSelected;
    bool ffn_weight_hbm_stage = false;
    FfnWeightStageView ffn_weight_stage{};
    bool ffn_weight_prefetch = false;
    bool ffn_weight_prefetch_async = false;
    FfnWeightStageView ffn_weight_stage_next{};
    bool attention_weight_hbm_stage = false;
    AttentionWeightStageView attention_weight_stage{};
    AttentionWeightStageView attention_weight_stage_next{};
    AttentionSoftmaxImpl attention_softmax_impl = AttentionSoftmaxImpl::ProdDouble;
    bool ffn_fused = false;
    int ffn_fused_k_tile = 1024;
    FfnFusedScratchView* ffn_fused_scratch_by_thread = nullptr;
    int flash_kv_tile = StaticConfig::kAttnTile;
    bool small_op_sve = false;
    bool ffn_residual2_fusion = false;
};

struct DeconvHeadSmeArgs {
    const std::uint16_t* hidden = nullptr;
    const std::uint16_t* weight_packed = nullptr;
    const std::uint16_t* bias = nullptr;
    std::uint16_t* gemm = nullptr;
    float* output_fuxi85 = nullptr;

    int out_channels = 0;
    int channel_offset = 0;
    int m_block = 64;
    int hidden_dim = StaticConfig::kHidden;
};

struct DeconvDidaSmeArgs {
    const std::uint16_t* hidden = nullptr;
    const std::uint16_t* weight_packed = nullptr;
    const std::uint16_t* bias = nullptr;
    std::uint16_t* gemm = nullptr;
    float* output_dida70 = nullptr;

    const int* selected_local_channels = nullptr;
    const int* dida_channels = nullptr;
    int selected_count = 0;
    int fuxi_channel_offset = 0;

    const float* mean85 = nullptr;
    const float* std85 = nullptr;

    int m_block = 64;
    int hidden_dim = StaticConfig::kHidden;
};

struct DecoderOneStepSmeWeights {
    ModelBufferViews model_buffers{};
    ConstF32NchwView const_input{};

    TimestepEmbedWeights timestep{};

    PatchIm2ColShape patch_im2col_shape{};
    const std::uint16_t* patch_weight_packed = nullptr;
    const std::uint16_t* patch_bias = nullptr;
    const float* patch_norm_weight = nullptr;

    PatchIm2ColShape const_im2col_shape{};
    const std::uint16_t* const_weight_packed = nullptr;
    const std::uint16_t* const_bias = nullptr;
    const float* const_norm_weight = nullptr;

    const std::uint16_t* const* block_adaln_weights = nullptr; // [blocks]
    const std::uint16_t* const* block_adaln_biases = nullptr;  // [blocks]
    float* const* block_adaln_modulations = nullptr;           // [blocks]
    const SwinBlockParameterView* blocks = nullptr;            // [blocks]
    int block_count = StaticConfig::kBlocks;

    const float* cos_values = nullptr;
    const float* sin_values = nullptr;
    const float* shifted_last_row_mask = nullptr;

    const std::uint16_t* final_adaln_weight = nullptr;
    const std::uint16_t* final_adaln_bias = nullptr;

    const std::uint16_t* upper_deconv_weight_packed = nullptr;
    const std::uint16_t* upper_deconv_bias = nullptr;
    const int* upper_selected_local_channels = nullptr;
    const int* upper_dida_channels = nullptr;
    int upper_selected_count = 0;
    int upper_fuxi_channel_offset = 0;

    const std::uint16_t* lower_deconv_weight_packed = nullptr;
    const std::uint16_t* lower_deconv_bias = nullptr;
    const int* lower_selected_local_channels = nullptr;
    const int* lower_dida_channels = nullptr;
    int lower_selected_count = 0;
    int lower_fuxi_channel_offset = StaticConfig::kUpperChannels;
};

struct DecoderOneStepSmeWorkspace {
    TimestepEmbedWorkspace timestep{};
    float* embed = nullptr;                   // [hidden]
    float* block_adaln_silu = nullptr;        // [hidden]

    std::uint16_t* patch_im2col = nullptr;
    std::uint16_t* const_im2col = nullptr;
    std::uint16_t* patch_gemm = nullptr;
    std::uint16_t* const_gemm = nullptr;
    std::uint16_t* patch_middle = nullptr;
    std::uint16_t* const_middle = nullptr;
    std::uint16_t* h0 = nullptr;              // TokenMajor [tokens, hidden]
    std::uint16_t* const_embed = nullptr;     // TokenMajor [tokens, hidden]
    std::uint16_t* h_start = nullptr;         // TokenMajor [tokens, hidden]
    std::uint16_t* block_hidden = nullptr;    // WindowMajor [tokens, hidden]

    SwinBlockWorkspaceView block{};
    SwinBlockSmeTimings* block_timings = nullptr; // optional [blocks]
    FfnWeightStageView ffn_weight_stage{};
    FfnWeightStageView ffn_weight_stage_next{};
    AttentionWeightStageView attention_weight_stage{};
    AttentionWeightStageView attention_weight_stage_next{};

    std::uint16_t* final_block_token_major = nullptr;
    std::uint16_t* final_h = nullptr;
    float* final_modulation = nullptr;        // [2 * hidden]
    float* final_silu = nullptr;              // [hidden]

    std::uint16_t* upper_deconv_gemm = nullptr;
    std::uint16_t* lower_deconv_gemm = nullptr;

    std::uint16_t* const* gemm_scratch_by_thread = nullptr;
    float* const* patch_gemm_accum_by_thread = nullptr;
    AttentionPipelineScratchView* attention_scratch_by_thread = nullptr;
    FfnTileScratchView* ffn_tile_scratch_by_thread = nullptr;
    FfnFusedScratchView* ffn_fused_scratch_by_thread = nullptr;
};

struct DecoderOneStepSmeTimings {
    double timestep_embed_ms = 0.0;
    double block_adaln_modulation_ms = 0.0;
    PatchEmbedSmeTimings patch{};
    ConvEmbedSmeTimings const_embed{};
    double h0_plus_const_ms = 0.0;
    double token_to_window_ms = 0.0;
    SwinBlockChainSmeTimings block_chain{};
    double window_to_token_ms = 0.0;
    FinalAdalnTimings final_adaln{};
    DeconvSmeTimings upper_deconv{};
    DeconvSmeTimings lower_deconv{};
    double total_ms = 0.0;
};

struct DecoderOneStepSmeRuntime {
    const DecoderOneStepSmeWeights* weights = nullptr;
    DecoderOneStepSmeWorkspace workspace{};
    ThreadTeam* team = nullptr;
    int m_block = 64;
    bool measure_projection_pack_only = true;
    bool use_tiled_ffn = false;
    int ffn_tile_rows = 0;
    int ffn_w2_tile_rows = 0;
    bool use_flash_attention = false;
    bool use_flash_qkv_prepack = false;
    bool use_flash_kv_cache = false;
    int flash_kv_tile = StaticConfig::kAttnTile;
    bool use_attention_core_detail_timing = false;
    AttentionSoftmaxImpl attention_softmax_impl = AttentionSoftmaxImpl::ProdDouble;
    bool use_ffn_gate_pack_fusion = false;
    FfnGateImpl ffn_gate_impl = FfnGateImpl::ScalarSelected;
    bool use_fused_ffn = false;
    int ffn_fused_k_tile = 1024;
    bool use_ffn_weight_hbm_stage = false;
    bool use_ffn_weight_prefetch = false;
    bool use_ffn_weight_prefetch_async = false;
    bool use_attention_weight_hbm_stage = false;
    bool use_patch_gemm_kblocked = false;
    int patch_gemm_k_tile = 1536;
    bool use_patch_im2col_pack_fusion = false;
    int patch_im2col_pack_group_blocks = 1;
    bool use_small_op_sve = false;
    bool use_ffn_residual2_fusion = false;
    bool can_update_forcing = false;

    SwinBlockProgressCallback progress_callback = nullptr;
    DecoderOneStepProgressCallback decoder_progress_callback = nullptr;
    const void* progress_user = nullptr;

    DecoderOneStepSmeTimings last_timings{};
};

// DIDA-direct patch embed 的生产 range 入口：
//   DIDA70/forcing -> normalized patch im2col -> SME GEMM -> bias -> LayerNorm
//
// 调用方传入 [row_begin, row_end) 并负责线程调度。row range 必须与
// m_block 对齐，因为底层 4ZA GEMM kernel 按完整 m_block 工作。
void run_patch_embed_from_dida_direct_range(
    const PatchEmbedSmeArgs& args,
    int row_begin,
    int row_end,
    std::uint16_t* scratch);

// 完整 DIDA-direct patch embed 生产入口。调用方提供 persistent ThreadTeam
// 和每个线程一块 A-packing scratch，函数内部保留 im2col/GEMM/bias/LN
// 分段计时，便于继续与 Stage10-C bench 对齐。
PatchEmbedSmeTimings run_patch_embed_from_dida_direct(
    const PatchEmbedSmeArgs& args,
    ThreadTeam& team,
    std::uint16_t* const* scratch_by_thread,
    float* const* accum_by_thread = nullptr);

// 通用 NCHW patch/const embed 生产入口：
//   NCHW f32 -> patch im2col -> SME GEMM -> bias -> LayerNorm
ConvEmbedSmeTimings run_conv_embed_from_nchw(
    const ConvEmbedSmeArgs& args,
    ThreadTeam& team,
    std::uint16_t* const* scratch_by_thread);

// 完整 deconv head：
//   hidden -> SME GEMM -> scatter/col2im -> Fuxi85 OutputNCHW
DeconvSmeTimings run_deconv_head_to_fuxi(
    const DeconvHeadSmeArgs& args,
    ThreadTeam& team,
    std::uint16_t* const* scratch_by_thread);

// Stage10-C DIDA-direct deconv：
//   hidden -> SME GEMM(selected channels) -> scatter/unnormalize -> DIDA70
DeconvSmeTimings run_deconv_subset_to_dida(
    const DeconvDidaSmeArgs& args,
    ThreadTeam& team,
    std::uint16_t* const* scratch_by_thread);

// SwinBlock FFN:
//   input -> W1/W3 SME GEMM -> in-place SiLU gate -> W2 SME GEMM -> output
FfnSmeTimings run_ffn_token_flow(
    const FfnSmeArgs& args,
    ThreadTeam& team,
    std::uint16_t* const* scratch_by_thread);

// Swin attention core:
//   packed Q/K/V -> QK SME GEMM -> valid-token softmax -> PV SME GEMM -> packed O
AttentionCoreSmeTimings run_attention_core(
    const AttentionCoreSmeArgs& args,
    ThreadTeam& team,
    AttentionCoreScratchView* scratch_by_thread);

// 完整 WindowMajor attention pipeline：
//   hidden -> QKV SME GEMM -> RoPE+pack -> attention core -> O layout -> WO SME GEMM
//
// 当前生产默认使用 scalar RoPE+pack；SVE RoPE 仍保留在 bench 中作为专项实验路径。
AttentionPipelineSmeTimings run_attention_pipeline_window_major(
    const AttentionPipelineSmeArgs& args,
    ThreadTeam& team,
    std::uint16_t* const* gemm_scratch_by_thread,
    AttentionPipelineScratchView* scratch_by_thread);

// 单个 SwinBlock 的生产入口：
//   canonical WindowMajor hidden
//     -> AdaLN RMSNorm
//     -> optional shifted WindowMajor attention
//     -> gate residual
//     -> AdaLN RMSNorm
//     -> SME FFN
//     -> gate residual
//     -> canonical WindowMajor hidden
SwinBlockSmeTimings run_swin_block_window_major(
    const SwinBlockSmeArgs& args,
    ThreadTeam& team,
    std::uint16_t* const* gemm_scratch_by_thread,
    AttentionPipelineScratchView* attention_scratch_by_thread);

// 30 层 Swin 主干生产入口。与早期 bench 的 ping-pong hidden 不同，这里采用
// 单个 canonical WindowMajor hidden buffer 原地更新，减少一份 hidden 常驻内存。
SwinBlockChainSmeTimings run_swin_block_chain_window_major(
    const SwinBlockChainSmeArgs& args,
    ThreadTeam& team,
    std::uint16_t* const* gemm_scratch_by_thread,
    AttentionPipelineScratchView* attention_scratch_by_thread);

// 当前 Phase 1 生产 one-step 入口：
//   DIDA70 + forcing + const + timestep
//     -> patch/const embed
//     -> 30 层 SwinBlock
//     -> final AdaLN
//     -> DIDA-direct deconv
//
// 这个接口不负责权重加载和内存分配；调用方必须先把所有权重 pack 好，并
// 通过 DecoderOneStepSmeRuntime 传入稳定的非持有指针视图。
DecoderOneStepSmeTimings run_decoder_one_step_dida_direct(
    DecoderOneStepSmeRuntime& runtime,
    ConstF32NchwView dida_input,
    ForcingState& forcing,
    Timestamp timestamp,
    F32NchwView dida_output,
    const RunOptions& options);

void bind_decoder_one_step_sme_runtime(
    FuxiNovaModel& model,
    DecoderOneStepSmeRuntime& runtime);

}  // namespace fuxi_nova::model::sme
