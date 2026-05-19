#include "fuxi_nova/model_sme.h"

#include "fuxi_nova/kernels/sme_kernel.h"

#include <chrono>
#include <stdexcept>

namespace fuxi_nova::model::sme {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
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

}  // namespace

double PatchEmbedSmeTimings::total_ms() const {
    return im2col_ms + gemm_ms + bias_ms + layernorm_ms;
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

}  // namespace fuxi_nova::model::sme
