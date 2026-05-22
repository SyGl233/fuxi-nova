#pragma once

#include <cstdint>

namespace fuxi_nova::kernels::sme {

struct RuntimeInfo {
    bool available = false;
    int svcntw = 0;
    int bf16_lanes = 0;
};

RuntimeInfo query_runtime();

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
