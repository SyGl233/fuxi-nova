#pragma once

#include "fuxi_nova/dida_io.h"
#include "fuxi_nova/patch_embed.h"
#include "fuxi_nova/static_config.h"
#include "fuxi_nova/thread_team.h"

#include <cstdint>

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
    std::uint16_t* const* scratch_by_thread);

// 通用 NCHW patch/const embed 生产入口：
//   NCHW f32 -> patch im2col -> SME GEMM -> bias -> LayerNorm
ConvEmbedSmeTimings run_conv_embed_from_nchw(
    const ConvEmbedSmeArgs& args,
    ThreadTeam& team,
    std::uint16_t* const* scratch_by_thread);

}  // namespace fuxi_nova::model::sme
