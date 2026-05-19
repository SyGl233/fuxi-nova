#include "fuxi_nova/model_sme.h"

#include "fuxi_nova/block_ops.h"
#include "fuxi_nova/dtype.h"
#include "fuxi_nova/kernels/sme_kernel.h"
#include "fuxi_nova/layout_ops.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace fuxi_nova::model::sme {
namespace {

using Clock = std::chrono::steady_clock;

constexpr float kAttentionScale = 1.0f / 8.0f;
constexpr int kSoftmaxDiagRowStride = 16;
constexpr int kSoftmaxDiagColStride = 16;

struct AttentionWorkerTimings {
    double input_pack_ms = 0.0;
    double qk_ms = 0.0;
    double softmax_ms = 0.0;
    double p_pack_ms = 0.0;
    double pv_ms = 0.0;
    int slices = 0;
    int masked_slices = 0;
    SoftmaxDiagStats softmax_diag{};
};

double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

void pack_a_2way(const std::uint16_t* a, std::uint16_t* out, int m, int k) {
    const int k2 = k / 2;
    for (int pair = 0; pair < k2; ++pair) {
        for (int row = 0; row < m; ++row) {
            out[static_cast<std::size_t>(pair) * 2 * m + 2 * row + 0] =
                a[static_cast<std::size_t>(row) * k + 2 * pair + 0];
            out[static_cast<std::size_t>(pair) * 2 * m + 2 * row + 1] =
                a[static_cast<std::size_t>(row) * k + 2 * pair + 1];
        }
    }
}

void pack_b_2way(const std::uint16_t* b, std::uint16_t* out, int k, int n) {
    const int k2 = k / 2;
    for (int pair = 0; pair < k2; ++pair) {
        for (int col = 0; col < n; ++col) {
            out[static_cast<std::size_t>(pair) * 2 * n + 2 * col + 0] =
                b[static_cast<std::size_t>(2 * pair + 0) * n + col];
            out[static_cast<std::size_t>(pair) * 2 * n + 2 * col + 1] =
                b[static_cast<std::size_t>(2 * pair + 1) * n + col];
        }
    }
}

void merge_softmax_diag(SoftmaxDiagStats& dst, const SoftmaxDiagStats& src) {
    dst.sampled += src.sampled;
    dst.lt_neg20 += src.lt_neg20;
    dst.lt_neg40 += src.lt_neg40;
    dst.lt_neg80 += src.lt_neg80;
    dst.lt_neg100 += src.lt_neg100;
    dst.lt_neg700 += src.lt_neg700;
    dst.masked_skipped += src.masked_skipped;
    dst.min_arg = std::min(dst.min_arg, src.min_arg);
    dst.max_arg = std::max(dst.max_arg, src.max_arg);
}

void record_softmax_arg_sample(SoftmaxDiagStats* diag, int row, int col, double arg) {
    if (diag == nullptr) {
        return;
    }
    if ((row % kSoftmaxDiagRowStride) != 0 ||
        (col % kSoftmaxDiagColStride) != 0) {
        return;
    }
    ++diag->sampled;
    diag->min_arg = std::min(diag->min_arg, arg);
    diag->max_arg = std::max(diag->max_arg, arg);
    diag->lt_neg20 += arg < -20.0 ? 1 : 0;
    diag->lt_neg40 += arg < -40.0 ? 1 : 0;
    diag->lt_neg80 += arg < -80.0 ? 1 : 0;
    diag->lt_neg100 += arg < -100.0 ? 1 : 0;
    diag->lt_neg700 += arg < -700.0 ? 1 : 0;
}

void validate_sme_gemm_range(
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
    std::uint16_t* scratch) {
    if (m_block <= 0 || n <= 0 || k <= 0 || lda <= 0 || ldc <= 0) {
        throw std::invalid_argument("SME GEMM shape is invalid");
    }
    if (m_begin < 0 || m_end < m_begin) {
        throw std::out_of_range("SME GEMM row range is invalid");
    }
    if ((m_begin % m_block) != 0 || (m_end % m_block) != 0) {
        throw std::invalid_argument("SME GEMM row range must be aligned to m_block");
    }
    if ((k % 2) != 0) {
        throw std::invalid_argument("SME GEMM K must be even for bf16 2-way packing");
    }
    if (a_rowmajor == nullptr || b_packed == nullptr || c == nullptr || scratch == nullptr) {
        throw std::invalid_argument("SME GEMM received null pointer");
    }
}

void validate_patch_embed_args(const PatchEmbedSmeArgs& args, int row_begin, int row_end) {
    if (args.forcing == nullptr) {
        throw std::invalid_argument("PatchEmbedSmeArgs forcing is null");
    }
    if (args.weight_packed == nullptr || args.bias == nullptr || args.norm_weight == nullptr ||
        args.im2col == nullptr || args.gemm == nullptr || args.middle == nullptr ||
        args.output == nullptr) {
        throw std::invalid_argument("PatchEmbedSmeArgs contains null buffer");
    }
    if (args.hidden != StaticConfig::kHidden) {
        throw std::invalid_argument("PatchEmbedSmeArgs hidden must match StaticConfig::kHidden");
    }
    if (args.m_block <= 0) {
        throw std::invalid_argument("PatchEmbedSmeArgs m_block is invalid");
    }
    if (row_begin < 0 || row_end < row_begin || row_end > StaticConfig::kTokens) {
        throw std::out_of_range("patch embed row range is invalid");
    }
    if ((row_begin % args.m_block) != 0 || (row_end % args.m_block) != 0) {
        throw std::invalid_argument("patch embed row range must be aligned to m_block");
    }
}

void validate_conv_embed_args(const ConvEmbedSmeArgs& args) {
    if (args.input.data == nullptr) {
        throw std::invalid_argument("ConvEmbedSmeArgs input is null");
    }
    if (args.input.channels <= 0 ||
        args.input.height != StaticConfig::kImageH ||
        args.input.width != StaticConfig::kImageW) {
        throw std::invalid_argument("ConvEmbedSmeArgs input shape is invalid");
    }
    if (args.weight_packed == nullptr || args.bias == nullptr || args.norm_weight == nullptr ||
        args.im2col == nullptr || args.gemm == nullptr || args.middle == nullptr ||
        args.output == nullptr) {
        throw std::invalid_argument("ConvEmbedSmeArgs contains null buffer");
    }
    if (args.hidden != StaticConfig::kHidden) {
        throw std::invalid_argument("ConvEmbedSmeArgs hidden must match StaticConfig::kHidden");
    }
    if (args.m_block <= 0 || (StaticConfig::kTokens % args.m_block) != 0) {
        throw std::invalid_argument("ConvEmbedSmeArgs m_block must divide token count");
    }
    validate_patch_im2col_shape_for_channels(args.input.channels, args.im2col_shape);
}

void validate_scratch_table(ThreadTeam& team, std::uint16_t* const* scratch_by_thread) {
    if (scratch_by_thread == nullptr) {
        throw std::invalid_argument("SME scratch pointer table is null");
    }
    for (int tid = 0; tid < team.size(); ++tid) {
        if (scratch_by_thread[tid] == nullptr) {
            throw std::invalid_argument("SME scratch contains null thread buffer");
        }
    }
}

void validate_deconv_common(int m_block, int hidden_dim) {
    if (hidden_dim != StaticConfig::kHidden) {
        throw std::invalid_argument("deconv hidden_dim must match StaticConfig::kHidden");
    }
    if (m_block <= 0 || (StaticConfig::kTokens % m_block) != 0) {
        throw std::invalid_argument("deconv m_block must divide token count");
    }
}

void validate_deconv_head_args(const DeconvHeadSmeArgs& args) {
    validate_deconv_common(args.m_block, args.hidden_dim);
    if (args.hidden == nullptr || args.weight_packed == nullptr || args.bias == nullptr ||
        args.gemm == nullptr || args.output_fuxi85 == nullptr) {
        throw std::invalid_argument("DeconvHeadSmeArgs contains null buffer");
    }
    if (args.out_channels <= 0 ||
        args.channel_offset < 0 ||
        args.channel_offset + args.out_channels > StaticConfig::kOutputChannels) {
        throw std::invalid_argument("DeconvHeadSmeArgs channel range is invalid");
    }
}

void validate_deconv_dida_args(const DeconvDidaSmeArgs& args) {
    validate_deconv_common(args.m_block, args.hidden_dim);
    if (args.hidden == nullptr || args.weight_packed == nullptr || args.bias == nullptr ||
        args.gemm == nullptr || args.output_dida70 == nullptr ||
        args.selected_local_channels == nullptr || args.dida_channels == nullptr ||
        args.mean85 == nullptr || args.std85 == nullptr) {
        throw std::invalid_argument("DeconvDidaSmeArgs contains null buffer");
    }
    if (args.selected_count <= 0 ||
        args.fuxi_channel_offset < 0 ||
        args.fuxi_channel_offset >= StaticConfig::kOutputChannels) {
        throw std::invalid_argument("DeconvDidaSmeArgs channel range is invalid");
    }
}

void validate_ffn_args(const FfnSmeArgs& args) {
    if (args.input == nullptr || args.w1_packed == nullptr ||
        args.w3_packed == nullptr || args.w2_packed == nullptr ||
        args.w1_gate == nullptr || args.w3_out == nullptr ||
        args.output == nullptr) {
        throw std::invalid_argument("FfnSmeArgs contains null buffer");
    }
    if (args.rows <= 0 || args.m_block <= 0 || (args.rows % args.m_block) != 0) {
        throw std::invalid_argument("FfnSmeArgs rows must be positive and divisible by m_block");
    }
    if (args.hidden != StaticConfig::kHidden ||
        args.ffn_hidden != StaticConfig::kFfnHidden) {
        throw std::invalid_argument("FfnSmeArgs shape must match StaticConfig");
    }
}

void validate_attention_core_args(const AttentionCoreSmeArgs& args) {
    if (args.q == nullptr || args.k == nullptr || args.v == nullptr ||
        args.output == nullptr) {
        throw std::invalid_argument("AttentionCoreSmeArgs contains null Q/K/V/O buffer");
    }
    if (args.windows <= 0 || args.windows > StaticConfig::kWindows) {
        throw std::invalid_argument("AttentionCoreSmeArgs windows is invalid");
    }
    if (args.odd_last_row_mask && args.shifted_last_row_mask == nullptr) {
        throw std::invalid_argument("AttentionCoreSmeArgs shifted mask is null");
    }
}

void validate_attention_pipeline_args(const AttentionPipelineSmeArgs& args) {
    if (args.hidden == nullptr || args.qkv_weight_packed == nullptr ||
        args.fused_qkv == nullptr || args.output_packed == nullptr ||
        args.cos_values == nullptr || args.sin_values == nullptr) {
        throw std::invalid_argument("AttentionPipelineSmeArgs contains null core buffer");
    }
    if (args.packed_qkv.q == nullptr || args.packed_qkv.k == nullptr ||
        args.packed_qkv.v == nullptr) {
        throw std::invalid_argument("AttentionPipelineSmeArgs contains null packed QKV buffer");
    }
    if (args.enable_wo &&
        (args.wo_weight_packed == nullptr || args.wo_input == nullptr ||
         args.wo_output == nullptr)) {
        throw std::invalid_argument("AttentionPipelineSmeArgs contains null WO buffer");
    }
    if (args.windows <= 0 || args.windows > StaticConfig::kWindows ||
        args.packed_qkv.windows != args.windows) {
        throw std::invalid_argument("AttentionPipelineSmeArgs windows is invalid");
    }
    if (args.rows != args.windows * StaticConfig::kWindowTokens ||
        args.rows <= 0 || args.m_block <= 0 || (args.rows % args.m_block) != 0) {
        throw std::invalid_argument("AttentionPipelineSmeArgs rows/m_block is invalid");
    }
    if (args.odd_last_row_mask && args.shifted_last_row_mask == nullptr) {
        throw std::invalid_argument("AttentionPipelineSmeArgs shifted mask is null");
    }
}

void validate_attention_scratch_table(
    ThreadTeam& team,
    AttentionCoreScratchView* scratch_by_thread) {
    if (scratch_by_thread == nullptr) {
        throw std::invalid_argument("attention scratch pointer table is null");
    }
    for (int tid = 0; tid < team.size(); ++tid) {
        const AttentionCoreScratchView& scratch = scratch_by_thread[tid];
        if (scratch.q_packed == nullptr || scratch.kt_rowmajor == nullptr ||
            scratch.kt_packed == nullptr || scratch.v_packed == nullptr ||
            scratch.s == nullptr || scratch.p == nullptr ||
            scratch.p_packed == nullptr || scratch.softmax_scratch == nullptr) {
            throw std::invalid_argument("attention scratch contains null thread buffer");
        }
    }
}

void validate_attention_pipeline_scratch_table(
    ThreadTeam& team,
    AttentionPipelineScratchView* scratch_by_thread) {
    if (scratch_by_thread == nullptr) {
        throw std::invalid_argument("attention pipeline scratch table is null");
    }
    for (int tid = 0; tid < team.size(); ++tid) {
        const AttentionPipelineScratchView& scratch = scratch_by_thread[tid];
        if (scratch.rope.q == nullptr || scratch.rope.k == nullptr ||
            scratch.rope.v == nullptr) {
            throw std::invalid_argument("attention pipeline RoPE scratch contains null buffer");
        }
        if (scratch.core.q_packed == nullptr || scratch.core.kt_rowmajor == nullptr ||
            scratch.core.kt_packed == nullptr || scratch.core.v_packed == nullptr ||
            scratch.core.s == nullptr || scratch.core.p == nullptr ||
            scratch.core.p_packed == nullptr || scratch.core.softmax_scratch == nullptr) {
            throw std::invalid_argument("attention pipeline core scratch contains null buffer");
        }
    }
}

void validate_swin_block_args(const SwinBlockSmeArgs& args) {
    if (args.input == nullptr || args.output == nullptr ||
        args.scale1 == nullptr || args.gate1 == nullptr ||
        args.scale2 == nullptr || args.gate2 == nullptr ||
        args.norm1_weight == nullptr || args.norm2_weight == nullptr ||
        args.qkv_weight_packed == nullptr || args.wo_weight_packed == nullptr ||
        args.w1_packed == nullptr || args.w3_packed == nullptr ||
        args.w2_packed == nullptr || args.cos_values == nullptr ||
        args.sin_values == nullptr) {
        throw std::invalid_argument("SwinBlockSmeArgs contains null model buffer");
    }
    if (args.shifted && args.shifted_last_row_mask == nullptr) {
        throw std::invalid_argument("SwinBlockSmeArgs shifted mask is null");
    }
    if (args.rows != StaticConfig::kTokens ||
        args.windows != StaticConfig::kWindows ||
        args.m_block <= 0 || (args.rows % args.m_block) != 0) {
        throw std::invalid_argument("SwinBlockSmeArgs shape is invalid");
    }

    const SwinBlockWorkspaceView& workspace = args.workspace;
    if (workspace.norm1_out == nullptr ||
        workspace.shifted_attention_input == nullptr ||
        workspace.fused_qkv == nullptr ||
        workspace.packed_qkv.q == nullptr ||
        workspace.packed_qkv.k == nullptr ||
        workspace.packed_qkv.v == nullptr ||
        workspace.attention_packed_output == nullptr ||
        workspace.wo_input == nullptr ||
        workspace.attention_windows_output == nullptr ||
        workspace.attention_canonical_output == nullptr ||
        workspace.after_attention == nullptr ||
        workspace.norm2_out == nullptr ||
        workspace.w1_gate == nullptr ||
        workspace.w3_out == nullptr ||
        workspace.ffn_output == nullptr) {
        throw std::invalid_argument("SwinBlockWorkspaceView contains null buffer");
    }
    if (workspace.packed_qkv.windows != args.windows) {
        throw std::invalid_argument("SwinBlockWorkspaceView packed QKV windows is invalid");
    }
}

void validate_swin_block_chain_args(const SwinBlockChainSmeArgs& args) {
    if (args.hidden_in_out == nullptr || args.blocks == nullptr ||
        args.cos_values == nullptr || args.sin_values == nullptr ||
        args.shifted_last_row_mask == nullptr) {
        throw std::invalid_argument("SwinBlockChainSmeArgs contains null model buffer");
    }
    if (args.block_count <= 0 || args.block_count > StaticConfig::kBlocks ||
        args.rows != StaticConfig::kTokens ||
        args.windows != StaticConfig::kWindows ||
        args.m_block <= 0 || (args.rows % args.m_block) != 0) {
        throw std::invalid_argument("SwinBlockChainSmeArgs shape is invalid");
    }
    for (int block = 0; block < args.block_count; ++block) {
        const SwinBlockParameterView& view = args.blocks[block];
        if (view.modulation == nullptr ||
            view.norm1_weight == nullptr || view.norm2_weight == nullptr ||
            view.qkv_weight_packed == nullptr || view.wo_weight_packed == nullptr ||
            view.w1_packed == nullptr || view.w3_packed == nullptr ||
            view.w2_packed == nullptr) {
            throw std::invalid_argument("SwinBlockParameterView contains null buffer");
        }
    }
}

void softmax_valid_bf16_nomask(
    const std::uint16_t* logits,
    std::uint16_t* probs,
    float* scratch,
    SoftmaxDiagStats* diag) {
    for (int row = 0; row < StaticConfig::kWindowTokens; ++row) {
        const std::uint16_t* src =
            logits + static_cast<std::size_t>(row) * StaticConfig::kWindowTokensPadded;
        std::uint16_t* dst =
            probs + static_cast<std::size_t>(row) * StaticConfig::kWindowTokensPadded;

        double row_max = -std::numeric_limits<double>::infinity();
        for (int col = 0; col < StaticConfig::kWindowTokens; ++col) {
            row_max = std::max(
                row_max,
                static_cast<double>(bf16_to_f32(src[col])) * kAttentionScale);
        }

        double row_sum = 0.0;
        const bool diag_row =
            diag != nullptr && (row % kSoftmaxDiagRowStride) == 0;
        for (int col = 0; col < StaticConfig::kWindowTokens; ++col) {
            const double arg =
                static_cast<double>(bf16_to_f32(src[col])) * kAttentionScale - row_max;
            const double value = std::exp(arg);
            if (diag_row) {
                record_softmax_arg_sample(diag, row, col, arg);
            }
            scratch[col] = static_cast<float>(value);
            row_sum += value;
        }

        const double inv_sum = 1.0 / row_sum;
        for (int col = 0; col < StaticConfig::kWindowTokens; ++col) {
            dst[col] =
                f32_to_bf16(static_cast<float>(static_cast<double>(scratch[col]) * inv_sum));
        }
    }
}

void softmax_valid_bf16_shifted_last_row_mask(
    const std::uint16_t* logits,
    std::uint16_t* probs,
    float* scratch,
    SoftmaxDiagStats* diag) {
    constexpr int split_row = StaticConfig::kWindowH - StaticConfig::kWindowH / 2;
    constexpr int split_token = split_row * StaticConfig::kWindowW;
    const std::uint16_t zero = f32_to_bf16(0.0f);

    for (int row = 0; row < StaticConfig::kWindowTokens; ++row) {
        const std::uint16_t* src =
            logits + static_cast<std::size_t>(row) * StaticConfig::kWindowTokensPadded;
        std::uint16_t* dst =
            probs + static_cast<std::size_t>(row) * StaticConfig::kWindowTokensPadded;
        const bool upper_region = (row / StaticConfig::kWindowW) < split_row;
        const int col_begin = upper_region ? 0 : split_token;
        const int col_end = upper_region ? split_token : StaticConfig::kWindowTokens;
        if (diag != nullptr) {
            diag->masked_skipped += static_cast<std::uint64_t>(
                StaticConfig::kWindowTokens - (col_end - col_begin));
        }

        if (col_begin > 0) {
            std::fill(dst, dst + col_begin, zero);
        }
        if (col_end < StaticConfig::kWindowTokens) {
            std::fill(dst + col_end, dst + StaticConfig::kWindowTokens, zero);
        }

        double row_max = -std::numeric_limits<double>::infinity();
        for (int col = col_begin; col < col_end; ++col) {
            row_max = std::max(
                row_max,
                static_cast<double>(bf16_to_f32(src[col])) * kAttentionScale);
        }

        double row_sum = 0.0;
        const bool diag_row =
            diag != nullptr && (row % kSoftmaxDiagRowStride) == 0;
        for (int col = col_begin; col < col_end; ++col) {
            const double arg =
                static_cast<double>(bf16_to_f32(src[col])) * kAttentionScale - row_max;
            const double value = std::exp(arg);
            if (diag_row) {
                record_softmax_arg_sample(diag, row, col, arg);
            }
            scratch[col] = static_cast<float>(value);
            row_sum += value;
        }

        const double inv_sum = 1.0 / row_sum;
        for (int col = col_begin; col < col_end; ++col) {
            dst[col] =
                f32_to_bf16(static_cast<float>(static_cast<double>(scratch[col]) * inv_sum));
        }
    }
}

void softmax_valid_bf16(
    const std::uint16_t* logits,
    const float* mask,
    std::uint16_t* probs,
    float* scratch,
    SoftmaxDiagStats* diag) {
    if (mask == nullptr) {
        softmax_valid_bf16_nomask(logits, probs, scratch, diag);
        return;
    }
    softmax_valid_bf16_shifted_last_row_mask(logits, probs, scratch, diag);
}

void prepare_attention_slice_inputs(
    const AttentionCoreSmeArgs& args,
    int window,
    int head,
    AttentionCoreScratchView& scratch) {
    const std::uint16_t* q =
        args.q + attention_packed_index(window, head, 0, 0);
    const std::uint16_t* k =
        args.k + attention_packed_index(window, head, 0, 0);
    const std::uint16_t* v =
        args.v + attention_packed_index(window, head, 0, 0);

    pack_a_2way(
        q,
        scratch.q_packed,
        StaticConfig::kWindowTokensPadded,
        StaticConfig::kHeadDim);

    for (int dim = 0; dim < StaticConfig::kHeadDim; ++dim) {
        for (int token = 0; token < StaticConfig::kWindowTokensPadded; ++token) {
            scratch.kt_rowmajor[
                static_cast<std::size_t>(dim) * StaticConfig::kWindowTokensPadded +
                static_cast<std::size_t>(token)] =
                k[static_cast<std::size_t>(token) * StaticConfig::kHeadDim +
                  static_cast<std::size_t>(dim)];
        }
    }
    pack_b_2way(
        scratch.kt_rowmajor,
        scratch.kt_packed,
        StaticConfig::kHeadDim,
        StaticConfig::kWindowTokensPadded);
    pack_b_2way(
        v,
        scratch.v_packed,
        StaticConfig::kWindowTokensPadded,
        StaticConfig::kHeadDim);
}

void run_attention_slice(
    const AttentionCoreSmeArgs& args,
    const float* mask,
    int window,
    int head,
    AttentionCoreScratchView& scratch,
    AttentionWorkerTimings& timings) {
    ++timings.slices;
    if (mask != nullptr) {
        ++timings.masked_slices;
    }

    const auto pack_begin = Clock::now();
    prepare_attention_slice_inputs(args, window, head, scratch);
    const auto pack_end = Clock::now();

    kernels::sme::gemm_4za_packed(
        StaticConfig::kWindowTokensPadded,
        StaticConfig::kWindowTokensPadded,
        StaticConfig::kHeadDim,
        scratch.q_packed,
        scratch.kt_packed,
        scratch.s,
        StaticConfig::kWindowTokensPadded);
    const auto qk_end = Clock::now();

    softmax_valid_bf16(
        scratch.s,
        mask,
        scratch.p,
        scratch.softmax_scratch,
        &timings.softmax_diag);
    const auto softmax_end = Clock::now();

    pack_a_2way(
        scratch.p,
        scratch.p_packed,
        StaticConfig::kWindowTokensPadded,
        StaticConfig::kWindowTokensPadded);
    const auto p_pack_end = Clock::now();

    std::uint16_t* o =
        args.output + attention_packed_index(window, head, 0, 0);
    kernels::sme::gemm_4za_packed(
        StaticConfig::kWindowTokensPadded,
        StaticConfig::kHeadDim,
        StaticConfig::kWindowTokensPadded,
        scratch.p_packed,
        scratch.v_packed,
        o,
        StaticConfig::kHeadDim);
    const auto pv_end = Clock::now();

    timings.input_pack_ms += elapsed_ms(pack_begin, pack_end);
    timings.qk_ms += elapsed_ms(pack_end, qk_end);
    timings.softmax_ms += elapsed_ms(qk_end, softmax_end);
    timings.p_pack_ms += elapsed_ms(softmax_end, p_pack_end);
    timings.pv_ms += elapsed_ms(p_pack_end, pv_end);
}

}  // namespace

double PatchEmbedSmeTimings::total_ms() const {
    return im2col_ms + gemm_ms + bias_ms + layernorm_ms;
}

double DeconvSmeTimings::total_ms() const {
    return gemm_ms + scatter_ms;
}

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
    std::uint16_t* scratch) {
    validate_sme_gemm_range(
        m_begin,
        m_end,
        m_block,
        n,
        k,
        a_rowmajor,
        lda,
        b_packed,
        c,
        ldc,
        scratch);

    kernels::sme::gemm_4za_scratch_packed_b_range(
        m_begin,
        m_end,
        m_block,
        n,
        k,
        a_rowmajor,
        lda,
        b_packed,
        c,
        ldc,
        scratch);
}

void run_patch_embed_from_dida_direct_range(
    const PatchEmbedSmeArgs& args,
    int row_begin,
    int row_end,
    std::uint16_t* scratch) {
    validate_patch_embed_args(args, row_begin, row_end);
    if (scratch == nullptr) {
        throw std::invalid_argument("patch embed SME scratch is null");
    }

    build_patch_im2col_from_dida_direct_bf16_range(
        args.dida_input,
        *args.forcing,
        args.buffers,
        args.im2col_shape,
        row_begin,
        row_end,
        args.im2col);

    gemm_4za_scratch_packed_b_range(
        row_begin,
        row_end,
        args.m_block,
        args.hidden,
        args.im2col_shape.k_padded,
        args.im2col,
        args.im2col_shape.k_padded,
        args.weight_packed,
        args.gemm,
        args.hidden,
        scratch);

    add_bias_bf16_range(
        args.gemm,
        args.bias,
        StaticConfig::kTokens,
        args.hidden,
        row_begin,
        row_end,
        args.middle);

    layernorm_bf16_range(
        args.middle,
        args.norm_weight,
        StaticConfig::kTokens,
        args.hidden,
        row_begin,
        row_end,
        args.output);
}

PatchEmbedSmeTimings run_patch_embed_from_dida_direct(
    const PatchEmbedSmeArgs& args,
    ThreadTeam& team,
    std::uint16_t* const* scratch_by_thread) {
    validate_patch_embed_args(args, 0, StaticConfig::kTokens);
    validate_scratch_table(team, scratch_by_thread);

    PatchEmbedSmeTimings timings;

    const auto im2col_begin = Clock::now();
    team.run(StaticConfig::kTokens, [&](int row_begin, int row_end) {
        build_patch_im2col_from_dida_direct_bf16_range(
            args.dida_input,
            *args.forcing,
            args.buffers,
            args.im2col_shape,
            row_begin,
            row_end,
            args.im2col);
    });
    timings.im2col_ms = elapsed_ms(im2col_begin, Clock::now());

    const int m_blocks = StaticConfig::kTokens / args.m_block;
    const auto gemm_begin = Clock::now();
    team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
        gemm_4za_scratch_packed_b_range(
            block_begin * args.m_block,
            block_end * args.m_block,
            args.m_block,
            args.hidden,
            args.im2col_shape.k_padded,
            args.im2col,
            args.im2col_shape.k_padded,
            args.weight_packed,
            args.gemm,
            args.hidden,
            scratch_by_thread[tid]);
    });
    timings.gemm_ms = elapsed_ms(gemm_begin, Clock::now());

    const auto bias_begin = Clock::now();
    team.run(StaticConfig::kTokens, [&](int row_begin, int row_end) {
        add_bias_bf16_range(
            args.gemm,
            args.bias,
            StaticConfig::kTokens,
            args.hidden,
            row_begin,
            row_end,
            args.middle);
    });
    timings.bias_ms = elapsed_ms(bias_begin, Clock::now());

    const auto layernorm_begin = Clock::now();
    team.run(StaticConfig::kTokens, [&](int row_begin, int row_end) {
        layernorm_bf16_range(
            args.middle,
            args.norm_weight,
            StaticConfig::kTokens,
            args.hidden,
            row_begin,
            row_end,
            args.output);
    });
    timings.layernorm_ms = elapsed_ms(layernorm_begin, Clock::now());

    return timings;
}

ConvEmbedSmeTimings run_conv_embed_from_nchw(
    const ConvEmbedSmeArgs& args,
    ThreadTeam& team,
    std::uint16_t* const* scratch_by_thread) {
    validate_conv_embed_args(args);
    validate_scratch_table(team, scratch_by_thread);

    ConvEmbedSmeTimings timings;

    const auto im2col_begin = Clock::now();
    team.run(StaticConfig::kTokens, [&](int row_begin, int row_end) {
        build_patch_im2col_from_nchw_bf16_range(
            args.input,
            args.im2col_shape,
            row_begin,
            row_end,
            args.im2col);
    });
    timings.im2col_ms = elapsed_ms(im2col_begin, Clock::now());

    const int m_blocks = StaticConfig::kTokens / args.m_block;
    const auto gemm_begin = Clock::now();
    team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
        gemm_4za_scratch_packed_b_range(
            block_begin * args.m_block,
            block_end * args.m_block,
            args.m_block,
            args.hidden,
            args.im2col_shape.k_padded,
            args.im2col,
            args.im2col_shape.k_padded,
            args.weight_packed,
            args.gemm,
            args.hidden,
            scratch_by_thread[tid]);
    });
    timings.gemm_ms = elapsed_ms(gemm_begin, Clock::now());

    const auto bias_begin = Clock::now();
    team.run(StaticConfig::kTokens, [&](int row_begin, int row_end) {
        add_bias_bf16_range(
            args.gemm,
            args.bias,
            StaticConfig::kTokens,
            args.hidden,
            row_begin,
            row_end,
            args.middle);
    });
    timings.bias_ms = elapsed_ms(bias_begin, Clock::now());

    const auto layernorm_begin = Clock::now();
    team.run(StaticConfig::kTokens, [&](int row_begin, int row_end) {
        layernorm_bf16_range(
            args.middle,
            args.norm_weight,
            StaticConfig::kTokens,
            args.hidden,
            row_begin,
            row_end,
            args.output);
    });
    timings.layernorm_ms = elapsed_ms(layernorm_begin, Clock::now());

    return timings;
}

DeconvSmeTimings run_deconv_head_to_fuxi(
    const DeconvHeadSmeArgs& args,
    ThreadTeam& team,
    std::uint16_t* const* scratch_by_thread) {
    validate_deconv_head_args(args);
    validate_scratch_table(team, scratch_by_thread);

    DeconvSmeTimings timings;
    const int cols = args.out_channels *
                     StaticConfig::kDeconvKernel *
                     StaticConfig::kDeconvKernel;
    const int m_blocks = StaticConfig::kTokens / args.m_block;

    const auto gemm_begin = Clock::now();
    team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
        gemm_4za_scratch_packed_b_range(
            block_begin * args.m_block,
            block_end * args.m_block,
            args.m_block,
            cols,
            args.hidden_dim,
            args.hidden,
            args.hidden_dim,
            args.weight_packed,
            args.gemm,
            cols,
            scratch_by_thread[tid]);
    });
    timings.gemm_ms = elapsed_ms(gemm_begin, Clock::now());

    DeconvHeadScatterArgs scatter_args;
    scatter_args.gemm = args.gemm;
    scatter_args.bias = args.bias;
    scatter_args.out_channels = args.out_channels;
    scatter_args.channel_offset = args.channel_offset;
    scatter_args.output_fuxi85 = args.output_fuxi85;

    const auto scatter_begin = Clock::now();
    scatter_deconv_head(scatter_args, team);
    timings.scatter_ms = elapsed_ms(scatter_begin, Clock::now());

    return timings;
}

DeconvSmeTimings run_deconv_subset_to_dida(
    const DeconvDidaSmeArgs& args,
    ThreadTeam& team,
    std::uint16_t* const* scratch_by_thread) {
    validate_deconv_dida_args(args);
    validate_scratch_table(team, scratch_by_thread);

    DeconvSmeTimings timings;
    const int cols = args.selected_count *
                     StaticConfig::kDeconvKernel *
                     StaticConfig::kDeconvKernel;
    const int m_blocks = StaticConfig::kTokens / args.m_block;

    const auto gemm_begin = Clock::now();
    team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
        gemm_4za_scratch_packed_b_range(
            block_begin * args.m_block,
            block_end * args.m_block,
            args.m_block,
            cols,
            args.hidden_dim,
            args.hidden,
            args.hidden_dim,
            args.weight_packed,
            args.gemm,
            cols,
            scratch_by_thread[tid]);
    });
    timings.gemm_ms = elapsed_ms(gemm_begin, Clock::now());

    DeconvDidaScatterArgs scatter_args;
    scatter_args.gemm = args.gemm;
    scatter_args.bias = args.bias;
    scatter_args.selected_local_channels = args.selected_local_channels;
    scatter_args.dida_channels = args.dida_channels;
    scatter_args.selected_count = args.selected_count;
    scatter_args.fuxi_channel_offset = args.fuxi_channel_offset;
    scatter_args.mean85 = args.mean85;
    scatter_args.std85 = args.std85;
    scatter_args.output_dida70 = args.output_dida70;

    const auto scatter_begin = Clock::now();
    scatter_deconv_subset_to_dida(scatter_args, team);
    timings.scatter_ms = elapsed_ms(scatter_begin, Clock::now());

    return timings;
}

FfnSmeTimings run_ffn_token_flow(
    const FfnSmeArgs& args,
    ThreadTeam& team,
    std::uint16_t* const* scratch_by_thread) {
    validate_ffn_args(args);
    validate_scratch_table(team, scratch_by_thread);

    FfnSmeTimings timings;
    const int m_blocks = args.rows / args.m_block;
    const auto total_begin = Clock::now();

    const auto w1_begin = Clock::now();
    team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
        gemm_4za_scratch_packed_b_range(
            block_begin * args.m_block,
            block_end * args.m_block,
            args.m_block,
            args.ffn_hidden,
            args.hidden,
            args.input,
            args.hidden,
            args.w1_packed,
            args.w1_gate,
            args.ffn_hidden,
            scratch_by_thread[tid]);
    });
    timings.w1_ms = elapsed_ms(w1_begin, Clock::now());

    const auto w3_begin = Clock::now();
    team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
        gemm_4za_scratch_packed_b_range(
            block_begin * args.m_block,
            block_end * args.m_block,
            args.m_block,
            args.ffn_hidden,
            args.hidden,
            args.input,
            args.hidden,
            args.w3_packed,
            args.w3_out,
            args.ffn_hidden,
            scratch_by_thread[tid]);
    });
    timings.w3_ms = elapsed_ms(w3_begin, Clock::now());

    timings.gate_ms = run_silu_gate_inplace_bf16(
        args.w1_gate,
        args.w3_out,
        static_cast<std::size_t>(args.rows) * args.ffn_hidden,
        team);

    const auto w2_begin = Clock::now();
    team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
        gemm_4za_scratch_packed_b_range(
            block_begin * args.m_block,
            block_end * args.m_block,
            args.m_block,
            args.hidden,
            args.ffn_hidden,
            args.w1_gate,
            args.ffn_hidden,
            args.w2_packed,
            args.output,
            args.hidden,
            scratch_by_thread[tid]);
    });
    timings.w2_ms = elapsed_ms(w2_begin, Clock::now());

    timings.total_ms = elapsed_ms(total_begin, Clock::now());
    return timings;
}

AttentionCoreSmeTimings run_attention_core(
    const AttentionCoreSmeArgs& args,
    ThreadTeam& team,
    AttentionCoreScratchView* scratch_by_thread) {
    validate_attention_core_args(args);
    validate_attention_scratch_table(team, scratch_by_thread);

    const int slices = args.windows * StaticConfig::kHeads;
    std::vector<AttentionWorkerTimings> worker_timings(static_cast<std::size_t>(team.size()));

    const auto wall_begin = Clock::now();
    const int workers = team.size();
    team.run_indexed(workers, [&](int tid, int, int) {
        AttentionCoreScratchView& scratch = scratch_by_thread[tid];
        AttentionWorkerTimings& local_timing = worker_timings[static_cast<std::size_t>(tid)];
        for (int task = tid; task < slices; task += workers) {
            const int window = task / StaticConfig::kHeads;
            const int head = task % StaticConfig::kHeads;
            const float* mask =
                (args.odd_last_row_mask && is_last_latitude_window(window))
                    ? args.shifted_last_row_mask
                    : nullptr;
            run_attention_slice(args, mask, window, head, scratch, local_timing);
        }
    });
    const auto wall_end = Clock::now();

    AttentionWorkerTimings sum;
    double softmax_min = std::numeric_limits<double>::infinity();
    double softmax_max = 0.0;
    for (const AttentionWorkerTimings& timing : worker_timings) {
        sum.input_pack_ms += timing.input_pack_ms;
        sum.qk_ms += timing.qk_ms;
        sum.softmax_ms += timing.softmax_ms;
        sum.p_pack_ms += timing.p_pack_ms;
        sum.pv_ms += timing.pv_ms;
        sum.slices += timing.slices;
        sum.masked_slices += timing.masked_slices;
        merge_softmax_diag(sum.softmax_diag, timing.softmax_diag);
        softmax_min = std::min(softmax_min, timing.softmax_ms);
        softmax_max = std::max(softmax_max, timing.softmax_ms);
    }

    AttentionCoreSmeTimings out;
    const double inv_threads = 1.0 / static_cast<double>(team.size());
    out.input_pack_thread_avg_ms = sum.input_pack_ms * inv_threads;
    out.qk_thread_avg_ms = sum.qk_ms * inv_threads;
    out.softmax_thread_avg_ms = sum.softmax_ms * inv_threads;
    out.softmax_thread_min_ms =
        softmax_min == std::numeric_limits<double>::infinity() ? 0.0 : softmax_min;
    out.softmax_thread_max_ms = softmax_max;
    out.p_pack_thread_avg_ms = sum.p_pack_ms * inv_threads;
    out.pv_thread_avg_ms = sum.pv_ms * inv_threads;
    out.worker_thread_avg_total_ms =
        (sum.input_pack_ms + sum.qk_ms + sum.softmax_ms + sum.p_pack_ms + sum.pv_ms) *
        inv_threads;
    out.wall_ms = elapsed_ms(wall_begin, wall_end);
    out.masked_slices = sum.masked_slices;
    out.softmax_diag = sum.softmax_diag;
    return out;
}

AttentionPipelineSmeTimings run_attention_pipeline_window_major(
    const AttentionPipelineSmeArgs& args,
    ThreadTeam& team,
    std::uint16_t* const* gemm_scratch_by_thread,
    AttentionPipelineScratchView* scratch_by_thread) {
    validate_attention_pipeline_args(args);
    validate_scratch_table(team, gemm_scratch_by_thread);
    validate_attention_pipeline_scratch_table(team, scratch_by_thread);

    AttentionPipelineSmeTimings timings;
    const int m_blocks = args.rows / args.m_block;

    // 这是诊断计时，不属于生产热路径；保留它是为了继续和 bench 历史日志对齐。
    if (args.measure_projection_pack_only) {
        std::vector<float> pack_sinks(static_cast<std::size_t>(team.size()), 0.0f);
        const auto pack_begin = Clock::now();
        team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
            kernels::sme::pack_a_2way_scratch_range(
                block_begin * args.m_block,
                block_end * args.m_block,
                args.m_block,
                StaticConfig::kHidden,
                args.hidden,
                StaticConfig::kHidden,
                gemm_scratch_by_thread[tid],
                &pack_sinks[static_cast<std::size_t>(tid)]);
        });
        timings.projection_pack_only_ms = elapsed_ms(pack_begin, Clock::now());
    }

    const auto total_begin = Clock::now();

    const auto projection_begin = Clock::now();
    team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
        gemm_4za_scratch_packed_b_range(
            block_begin * args.m_block,
            block_end * args.m_block,
            args.m_block,
            kAttentionQkvDim,
            StaticConfig::kHidden,
            args.hidden,
            StaticConfig::kHidden,
            args.qkv_weight_packed,
            args.fused_qkv,
            kAttentionQkvDim,
            gemm_scratch_by_thread[tid]);
    });
    timings.projection_ms = elapsed_ms(projection_begin, Clock::now());

    std::vector<RopePackScratchView> rope_scratch(static_cast<std::size_t>(team.size()));
    for (int tid = 0; tid < team.size(); ++tid) {
        rope_scratch[static_cast<std::size_t>(tid)] = scratch_by_thread[tid].rope;
    }
    timings.rope_pack_ms = direct_rope_pack_from_fused_scalar(
        RopePackArgs{
            args.fused_qkv,
            args.packed_qkv,
            args.cos_values,
            args.sin_values,
            {},
        },
        team,
        rope_scratch.data());

    std::vector<AttentionCoreScratchView> core_scratch(static_cast<std::size_t>(team.size()));
    for (int tid = 0; tid < team.size(); ++tid) {
        core_scratch[static_cast<std::size_t>(tid)] = scratch_by_thread[tid].core;
    }
    timings.attention = run_attention_core(
        AttentionCoreSmeArgs{
            args.packed_qkv.q,
            args.packed_qkv.k,
            args.packed_qkv.v,
            args.output_packed,
            args.shifted_last_row_mask,
            args.odd_last_row_mask,
            args.windows,
        },
        team,
        core_scratch.data());

    if (args.enable_wo) {
        const auto wo_begin = Clock::now();
        timings.wo.input_layout_ms = output_packed_to_wo_input_bf16(
            OutputPackedToWoInputArgs{
                args.output_packed,
                args.wo_input,
                args.windows,
            },
            team);

        const auto wo_projection_begin = Clock::now();
        team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
            gemm_4za_scratch_packed_b_range(
                block_begin * args.m_block,
                block_end * args.m_block,
                args.m_block,
                StaticConfig::kHidden,
                StaticConfig::kHidden,
                args.wo_input,
                StaticConfig::kHidden,
                args.wo_weight_packed,
                args.wo_output,
                StaticConfig::kHidden,
                gemm_scratch_by_thread[tid]);
        });
        timings.wo.projection_ms = elapsed_ms(wo_projection_begin, Clock::now());
        timings.wo.total_ms = elapsed_ms(wo_begin, Clock::now());
    }

    timings.total_ms = elapsed_ms(total_begin, Clock::now());
    return timings;
}

SwinBlockSmeTimings run_swin_block_window_major(
    const SwinBlockSmeArgs& args,
    ThreadTeam& team,
    std::uint16_t* const* gemm_scratch_by_thread,
    AttentionPipelineScratchView* attention_scratch_by_thread) {
    validate_swin_block_args(args);
    validate_scratch_table(team, gemm_scratch_by_thread);
    validate_attention_pipeline_scratch_table(team, attention_scratch_by_thread);

    SwinBlockSmeTimings timings;
    const auto total_begin = Clock::now();
    const SwinBlockWorkspaceView& workspace = args.workspace;

    timings.norm1_ms = run_rmsnorm_scale_bf16(
        RmsNormScaleArgs{
            args.input,
            args.norm1_weight,
            args.scale1,
            workspace.norm1_out,
            args.rows,
            StaticConfig::kHidden,
        },
        team);

    const std::uint16_t* attention_input = workspace.norm1_out;
    if (args.shifted) {
        timings.shift_to_attention_ms = hidden_window_major_to_shifted_window_major_bf16(
            workspace.norm1_out,
            workspace.shifted_attention_input,
            team);
        attention_input = workspace.shifted_attention_input;
    }

    timings.attention = run_attention_pipeline_window_major(
        AttentionPipelineSmeArgs{
            attention_input,
            args.qkv_weight_packed,
            workspace.fused_qkv,
            workspace.packed_qkv,
            workspace.attention_packed_output,
            args.wo_weight_packed,
            workspace.wo_input,
            workspace.attention_windows_output,
            true,
            args.cos_values,
            args.sin_values,
            args.shifted_last_row_mask,
            args.shifted,
            args.rows,
            args.windows,
            args.m_block,
            args.measure_projection_pack_only,
        },
        team,
        gemm_scratch_by_thread,
        attention_scratch_by_thread);

    const std::uint16_t* attention_branch = workspace.attention_windows_output;
    if (args.shifted) {
        timings.unshift_from_attention_ms = hidden_shifted_window_major_to_window_major_bf16(
            workspace.attention_windows_output,
            workspace.attention_canonical_output,
            team);
        attention_branch = workspace.attention_canonical_output;
    }

    timings.residual1_ms = run_residual_gate_bf16(
        ResidualGateArgs{
            args.input,
            attention_branch,
            args.gate1,
            workspace.after_attention,
            args.rows,
            StaticConfig::kHidden,
        },
        team);

    timings.norm2_ms = run_rmsnorm_scale_bf16(
        RmsNormScaleArgs{
            workspace.after_attention,
            args.norm2_weight,
            args.scale2,
            workspace.norm2_out,
            args.rows,
            StaticConfig::kHidden,
        },
        team);

    timings.ffn = run_ffn_token_flow(
        FfnSmeArgs{
            workspace.norm2_out,
            args.w1_packed,
            args.w3_packed,
            args.w2_packed,
            workspace.w1_gate,
            workspace.w3_out,
            workspace.ffn_output,
            args.rows,
            args.m_block,
            StaticConfig::kHidden,
            StaticConfig::kFfnHidden,
        },
        team,
        gemm_scratch_by_thread);

    timings.residual2_ms = run_residual_gate_bf16(
        ResidualGateArgs{
            workspace.after_attention,
            workspace.ffn_output,
            args.gate2,
            args.output,
            args.rows,
            StaticConfig::kHidden,
        },
        team);

    timings.total_ms = elapsed_ms(total_begin, Clock::now());
    return timings;
}

SwinBlockChainSmeTimings run_swin_block_chain_window_major(
    const SwinBlockChainSmeArgs& args,
    ThreadTeam& team,
    std::uint16_t* const* gemm_scratch_by_thread,
    AttentionPipelineScratchView* attention_scratch_by_thread) {
    validate_swin_block_chain_args(args);
    validate_swin_block_args(
        SwinBlockSmeArgs{
            args.hidden_in_out,
            args.hidden_in_out,
            args.blocks[0].modulation,
            args.blocks[0].modulation + StaticConfig::kHidden,
            args.blocks[0].modulation + 2 * StaticConfig::kHidden,
            args.blocks[0].modulation + 3 * StaticConfig::kHidden,
            args.blocks[0].norm1_weight,
            args.blocks[0].norm2_weight,
            args.blocks[0].qkv_weight_packed,
            args.blocks[0].wo_weight_packed,
            args.blocks[0].w1_packed,
            args.blocks[0].w3_packed,
            args.blocks[0].w2_packed,
            args.cos_values,
            args.sin_values,
            args.shifted_last_row_mask,
            args.workspace,
            false,
            args.rows,
            args.windows,
            args.m_block,
            args.measure_projection_pack_only,
        });
    validate_scratch_table(team, gemm_scratch_by_thread);
    validate_attention_pipeline_scratch_table(team, attention_scratch_by_thread);

    SwinBlockChainSmeTimings timings;
    const auto total_begin = Clock::now();
    for (int block = 0; block < args.block_count; ++block) {
        const bool shifted = (block % 2) == 1;
        if (args.progress_callback != nullptr) {
            args.progress_callback(block, shifted, nullptr, args.progress_user);
        }

        const SwinBlockParameterView& view = args.blocks[block];
        const float* modulation = view.modulation;
        const SwinBlockSmeTimings block_timing = run_swin_block_window_major(
            SwinBlockSmeArgs{
                args.hidden_in_out,
                args.hidden_in_out,
                modulation,
                modulation + StaticConfig::kHidden,
                modulation + 2 * StaticConfig::kHidden,
                modulation + 3 * StaticConfig::kHidden,
                view.norm1_weight,
                view.norm2_weight,
                view.qkv_weight_packed,
                view.wo_weight_packed,
                view.w1_packed,
                view.w3_packed,
                view.w2_packed,
                args.cos_values,
                args.sin_values,
                args.shifted_last_row_mask,
                args.workspace,
                shifted,
                args.rows,
                args.windows,
                args.m_block,
                args.measure_projection_pack_only,
            },
            team,
            gemm_scratch_by_thread,
            attention_scratch_by_thread);

        if (args.per_block_timings != nullptr) {
            args.per_block_timings[block] = block_timing;
        }
        if (args.progress_callback != nullptr) {
            args.progress_callback(block, shifted, &block_timing, args.progress_user);
        }
    }
    timings.total_ms = elapsed_ms(total_begin, Clock::now());
    return timings;
}

}  // namespace fuxi_nova::model::sme
