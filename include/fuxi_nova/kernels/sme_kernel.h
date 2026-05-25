#pragma once

#include <cstdint>

namespace fuxi_nova::kernels::sme {

struct RuntimeInfo {
    bool available = false;
    int svcntw = 0;
    int bf16_lanes = 0;
};

RuntimeInfo query_runtime();

const char* fused_ffn_gate_impl_name();
const char* fused_ffn_za_strategy_name();

void gemm_4za_packed(
    int m,
    int n,
    int k,
    const std::uint16_t* a_packed,
    const std::uint16_t* b_packed,
    std::uint16_t* c,
    int ldc);

void gemm_4za_scratch_packed_b(
    int m,
    int n,
    int k,
    int m_block,
    int threads,
    const std::uint16_t* a_rowmajor,
    int lda,
    const std::uint16_t* b_packed,
    std::uint16_t* c,
    int ldc);

void gemm_4za_scratch_packed_b_workspace(
    int m,
    int n,
    int k,
    int m_block,
    int threads,
    const std::uint16_t* a_rowmajor,
    int lda,
    const std::uint16_t* b_packed,
    std::uint16_t* c,
    int ldc,
    std::uint16_t** scratch_by_thread);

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

void gemm_4za_scratch_packed_b_strided_range(
    int m_begin,
    int m_end,
    int m_block,
    int n,
    int k,
    const std::uint16_t* a_rowmajor,
    int lda,
    const std::uint16_t* b_packed,
    int b_packed_n_stride,
    std::uint16_t* c,
    int ldc,
    std::uint16_t* scratch);

void gemm_4za_scratch_packed_b_accum_f32_range(
    int m_begin,
    int m_end,
    int m_block,
    int n,
    int k,
    const std::uint16_t* a_rowmajor,
    int lda,
    const std::uint16_t* b_packed,
    int b_packed_n_stride,
    float* c_accum,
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

void ffn_fused4za_gate_a_pack_range(
    int m_begin,
    int m_end,
    int m_block,
    int hidden,
    int ffn_hidden,
    int ffn_k_tile,
    const std::uint16_t* input,
    int lda,
    const std::uint16_t* w1_packed,
    const std::uint16_t* w3_packed,
    const std::uint16_t* w2_packed,
    std::uint16_t* output,
    int ldc,
    std::uint16_t* a_scratch,
    float* w1_colmajor,
    std::uint16_t* gate_a_packed,
    float* c_accum,
    const std::uint16_t* residual = nullptr,
    const float* residual_gate = nullptr);

void pack_a_2way_scratch_workspace(
    int m,
    int k,
    int m_block,
    int threads,
    const std::uint16_t* a_rowmajor,
    int lda,
    std::uint16_t** scratch_by_thread,
    float* thread_sinks);

void pack_a_2way_scratch_range(
    int m_begin,
    int m_end,
    int m_block,
    int k,
    const std::uint16_t* a_rowmajor,
    int lda,
    std::uint16_t* scratch,
    float* thread_sink);

}  // namespace fuxi_nova::kernels::sme
