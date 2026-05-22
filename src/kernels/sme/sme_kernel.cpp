#include "fuxi_nova/kernels/sme_kernel.h"

#include <arm_bf16.h>
#include <arm_sme.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <vector>

#ifndef FUXI_NOVA_SME_USE_OPENMP
#define FUXI_NOVA_SME_USE_OPENMP 0
#endif

#if FUXI_NOVA_SME_USE_OPENMP
#include <omp.h>
#endif

namespace fuxi_nova::kernels::sme {
namespace {

static_assert(sizeof(__bf16) == sizeof(std::uint16_t));

__arm_streaming
int sme_vl_fp32() {
    return svcntw();
}

// 4-ZA learning kernel derived from the workspace sme_test.cpp prototype.
// Inputs are pre-packed:
//   A: for each K pair, contiguous two bf16 values per logical M row.
//   B: for each K pair, contiguous two bf16 values per logical N column.
// Output C is row-major bf16.
__arm_streaming __arm_new("za")
void sme_gemm_kernel_4za(
    int m,
    int n,
    int k,
    const __bf16* a,
    int packed_m_stride,
    const __bf16* b,
    int packed_n_stride,
    __bf16* c,
    int ldc) {
    const int vl = svcntw();
    const svbool_t pg = svptrue_b16();
    const svbool_t ph = svwhilelt_b16(0, vl);

    for (int i = 0; i < m; i += 4 * vl) {
        for (int j = 0; j < n; j += vl) {
            svzero_za();

            for (int kk = 0; kk < k; kk += 2) {
                const svbfloat16_t a0 = svld1_bf16(pg, a + static_cast<std::size_t>(kk) * packed_m_stride + 2 * (i + 0 * vl));
                const svbfloat16_t a1 = svld1_bf16(pg, a + static_cast<std::size_t>(kk) * packed_m_stride + 2 * (i + 1 * vl));
                const svbfloat16_t a2 = svld1_bf16(pg, a + static_cast<std::size_t>(kk) * packed_m_stride + 2 * (i + 2 * vl));
                const svbfloat16_t a3 = svld1_bf16(pg, a + static_cast<std::size_t>(kk) * packed_m_stride + 2 * (i + 3 * vl));
                const svbfloat16_t bv = svld1_bf16(pg, b + static_cast<std::size_t>(kk) * packed_n_stride + 2 * j);

                svmopa_za32_bf16_m(0, pg, pg, a0, bv);
                svmopa_za32_bf16_m(1, pg, pg, a1, bv);
                svmopa_za32_bf16_m(2, pg, pg, a2, bv);
                svmopa_za32_bf16_m(3, pg, pg, a3, bv);
            }

            for (int r = 0; r < vl; ++r) {
                const svfloat32_t row0 = svread_hor_za32_f32_m(svundef_f32(), pg, 0, r);
                const svfloat32_t row1 = svread_hor_za32_f32_m(svundef_f32(), pg, 1, r);
                const svfloat32_t row2 = svread_hor_za32_f32_m(svundef_f32(), pg, 2, r);
                const svfloat32_t row3 = svread_hor_za32_f32_m(svundef_f32(), pg, 3, r);

                const svbfloat16_t bf0 = svcvt_bf16_f32_x(pg, row0);
                const svbfloat16_t bf1 = svcvt_bf16_f32_x(pg, row1);
                const svbfloat16_t bf2 = svcvt_bf16_f32_x(pg, row2);
                const svbfloat16_t bf3 = svcvt_bf16_f32_x(pg, row3);

                svst1_bf16(ph, c + static_cast<std::size_t>(i + 0 * vl + r) * ldc + j, svuzp1_bf16(bf0, bf0));
                svst1_bf16(ph, c + static_cast<std::size_t>(i + 1 * vl + r) * ldc + j, svuzp1_bf16(bf1, bf1));
                svst1_bf16(ph, c + static_cast<std::size_t>(i + 2 * vl + r) * ldc + j, svuzp1_bf16(bf2, bf2));
                svst1_bf16(ph, c + static_cast<std::size_t>(i + 3 * vl + r) * ldc + j, svuzp1_bf16(bf3, bf3));
            }
        }
    }
}

void pack_a_block_2way_row_contiguous(
    const __bf16* a_block,
    int rows,
    int k,
    int lda,
    __bf16* scratch) {
    const int k2 = k / 2;
    for (int row = 0; row < rows; ++row) {
        const __bf16* src = a_block + static_cast<std::size_t>(row) * lda;
        for (int pair = 0; pair < k2; ++pair) {
            scratch[static_cast<std::size_t>(pair) * 2 * rows + 2 * row + 0] = src[2 * pair + 0];
            scratch[static_cast<std::size_t>(pair) * 2 * rows + 2 * row + 1] = src[2 * pair + 1];
        }
    }
}

__arm_streaming __arm_new("za")
void sme_gemm_scratch_worker_4za(
    int m_begin,
    int m_end,
    int m_block,
    int n,
    int k,
    const __bf16* a,
    int lda,
    const __bf16* b_packed,
    __bf16* c,
    int ldc,
    __bf16* a_scratch) {
    const int vl = svcntw();
    const svbool_t pg = svptrue_b16();
    const svbool_t ph = svwhilelt_b16(0, vl);
    const int k2 = k / 2;

    for (int m0 = m_begin; m0 < m_end; m0 += m_block) {
        // Keep A scratch packing inside the streaming function. Calling a
        // normal non-streaming helper here can dominate runtime through repeated
        // streaming-mode transitions on some toolchains.
        for (int row = 0; row < m_block; ++row) {
            const __bf16* src = a + static_cast<std::size_t>(m0 + row) * lda;
            for (int pair = 0; pair < k2; ++pair) {
                a_scratch[static_cast<std::size_t>(pair) * 2 * m_block + 2 * row + 0] = src[2 * pair + 0];
                a_scratch[static_cast<std::size_t>(pair) * 2 * m_block + 2 * row + 1] = src[2 * pair + 1];
            }
        }

        for (int i = 0; i < m_block; i += 4 * vl) {
            for (int j = 0; j < n; j += vl) {
                svzero_za();

                for (int kk = 0; kk < k; kk += 2) {
                    const svbfloat16_t a0 = svld1_bf16(pg, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (i + 0 * vl));
                    const svbfloat16_t a1 = svld1_bf16(pg, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (i + 1 * vl));
                    const svbfloat16_t a2 = svld1_bf16(pg, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (i + 2 * vl));
                    const svbfloat16_t a3 = svld1_bf16(pg, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (i + 3 * vl));
                    const svbfloat16_t bv = svld1_bf16(pg, b_packed + static_cast<std::size_t>(kk) * n + 2 * j);

                    svmopa_za32_bf16_m(0, pg, pg, a0, bv);
                    svmopa_za32_bf16_m(1, pg, pg, a1, bv);
                    svmopa_za32_bf16_m(2, pg, pg, a2, bv);
                    svmopa_za32_bf16_m(3, pg, pg, a3, bv);
                }

                for (int r = 0; r < vl; ++r) {
                    const svfloat32_t row0 = svread_hor_za32_f32_m(svundef_f32(), pg, 0, r);
                    const svfloat32_t row1 = svread_hor_za32_f32_m(svundef_f32(), pg, 1, r);
                    const svfloat32_t row2 = svread_hor_za32_f32_m(svundef_f32(), pg, 2, r);
                    const svfloat32_t row3 = svread_hor_za32_f32_m(svundef_f32(), pg, 3, r);

                    const svbfloat16_t bf0 = svcvt_bf16_f32_x(pg, row0);
                    const svbfloat16_t bf1 = svcvt_bf16_f32_x(pg, row1);
                    const svbfloat16_t bf2 = svcvt_bf16_f32_x(pg, row2);
                    const svbfloat16_t bf3 = svcvt_bf16_f32_x(pg, row3);

                    svst1_bf16(ph, c + static_cast<std::size_t>(m0 + i + 0 * vl + r) * ldc + j, svuzp1_bf16(bf0, bf0));
                    svst1_bf16(ph, c + static_cast<std::size_t>(m0 + i + 1 * vl + r) * ldc + j, svuzp1_bf16(bf1, bf1));
                    svst1_bf16(ph, c + static_cast<std::size_t>(m0 + i + 2 * vl + r) * ldc + j, svuzp1_bf16(bf2, bf2));
                    svst1_bf16(ph, c + static_cast<std::size_t>(m0 + i + 3 * vl + r) * ldc + j, svuzp1_bf16(bf3, bf3));
                }
            }
        }
    }
}

__arm_streaming __arm_new("za")
void sme_gemm_kblocked_accum_worker_4za(
    int m_begin,
    int m_end,
    int m_block,
    int n,
    int k,
    int k_tile,
    const __bf16* a,
    int lda,
    const __bf16* b_packed,
    __bf16* c,
    int ldc,
    __bf16* a_scratch,
    float* c_accum) {
    const int vl = svcntw();
    const svbool_t pg_b16 = svptrue_b16();
    const svbool_t ph_b16 = svwhilelt_b16(0, vl);
    const svbool_t pg_f32 = svptrue_b32();

    for (int m0 = m_begin; m0 < m_end; m0 += m_block) {
        const std::size_t c_accum_elems = static_cast<std::size_t>(m_block) * n;
        for (std::size_t idx = 0; idx < c_accum_elems; ++idx) {
            c_accum[idx] = 0.0f;
        }

        for (int k0 = 0; k0 < k; k0 += k_tile) {
            int kc = k - k0;
            if (kc > k_tile) {
                kc = k_tile;
            }
            const int kc_pairs = kc / 2;

            for (int row = 0; row < m_block; ++row) {
                const __bf16* src = a + static_cast<std::size_t>(m0 + row) * lda + k0;
                for (int pair = 0; pair < kc_pairs; ++pair) {
                    a_scratch[static_cast<std::size_t>(pair) * 2 * m_block + 2 * row + 0] = src[2 * pair + 0];
                    a_scratch[static_cast<std::size_t>(pair) * 2 * m_block + 2 * row + 1] = src[2 * pair + 1];
                }
            }

            for (int i = 0; i < m_block; i += 4 * vl) {
                for (int j = 0; j < n; j += vl) {
                    svzero_za();

                    for (int kk = 0; kk < kc; kk += 2) {
                        const svbfloat16_t a0 = svld1_bf16(pg_b16, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (i + 0 * vl));
                        const svbfloat16_t a1 = svld1_bf16(pg_b16, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (i + 1 * vl));
                        const svbfloat16_t a2 = svld1_bf16(pg_b16, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (i + 2 * vl));
                        const svbfloat16_t a3 = svld1_bf16(pg_b16, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (i + 3 * vl));
                        const svbfloat16_t bv = svld1_bf16(pg_b16, b_packed + static_cast<std::size_t>(k0 + kk) * n + 2 * j);

                        svmopa_za32_bf16_m(0, pg_b16, pg_b16, a0, bv);
                        svmopa_za32_bf16_m(1, pg_b16, pg_b16, a1, bv);
                        svmopa_za32_bf16_m(2, pg_b16, pg_b16, a2, bv);
                        svmopa_za32_bf16_m(3, pg_b16, pg_b16, a3, bv);
                    }

                    for (int r = 0; r < vl; ++r) {
                        const svfloat32_t row0 = svread_hor_za32_f32_m(svundef_f32(), pg_b16, 0, r);
                        const svfloat32_t row1 = svread_hor_za32_f32_m(svundef_f32(), pg_b16, 1, r);
                        const svfloat32_t row2 = svread_hor_za32_f32_m(svundef_f32(), pg_b16, 2, r);
                        const svfloat32_t row3 = svread_hor_za32_f32_m(svundef_f32(), pg_b16, 3, r);

                        float* acc0 = c_accum + static_cast<std::size_t>(i + 0 * vl + r) * n + j;
                        float* acc1 = c_accum + static_cast<std::size_t>(i + 1 * vl + r) * n + j;
                        float* acc2 = c_accum + static_cast<std::size_t>(i + 2 * vl + r) * n + j;
                        float* acc3 = c_accum + static_cast<std::size_t>(i + 3 * vl + r) * n + j;

                        svst1_f32(pg_f32, acc0, svadd_f32_m(pg_f32, svld1_f32(pg_f32, acc0), row0));
                        svst1_f32(pg_f32, acc1, svadd_f32_m(pg_f32, svld1_f32(pg_f32, acc1), row1));
                        svst1_f32(pg_f32, acc2, svadd_f32_m(pg_f32, svld1_f32(pg_f32, acc2), row2));
                        svst1_f32(pg_f32, acc3, svadd_f32_m(pg_f32, svld1_f32(pg_f32, acc3), row3));
                    }
                }
            }
        }

        for (int row = 0; row < m_block; ++row) {
            for (int j = 0; j < n; j += vl) {
                const svfloat32_t value =
                    svld1_f32(pg_f32, c_accum + static_cast<std::size_t>(row) * n + j);
                const svbfloat16_t bf = svcvt_bf16_f32_x(pg_b16, value);
                svst1_bf16(
                    ph_b16,
                    c + static_cast<std::size_t>(m0 + row) * ldc + j,
                    svuzp1_bf16(bf, bf));
            }
        }
    }
}

}  // namespace

RuntimeInfo query_runtime() {
    RuntimeInfo info;
    info.available = __arm_has_sme();
    if (info.available) {
        info.svcntw = sme_vl_fp32();
        info.bf16_lanes = 2 * info.svcntw;
    }
    return info;
}

void gemm_4za_packed(
    int m,
    int n,
    int k,
    const std::uint16_t* a_packed,
    const std::uint16_t* b_packed,
    std::uint16_t* c,
    int ldc) {
    const auto* a_bf16 = reinterpret_cast<const __bf16*>(a_packed);
    const auto* b_bf16 = reinterpret_cast<const __bf16*>(b_packed);
    auto* c_bf16 = reinterpret_cast<__bf16*>(c);

    sme_gemm_kernel_4za(
        m,
        n,
        k,
        a_bf16,
        m,
        b_bf16,
        n,
        c_bf16,
        ldc);
}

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
    int ldc) {
    threads = std::max(1, std::min(threads, m / m_block));
    const int n_blocks = m / m_block;
    const auto* a_bf16 = reinterpret_cast<const __bf16*>(a_rowmajor);
    const auto* b_bf16 = reinterpret_cast<const __bf16*>(b_packed);
    auto* c_bf16 = reinterpret_cast<__bf16*>(c);

#if FUXI_NOVA_SME_USE_OPENMP
    const int omp_threads = threads;
#endif
    std::vector<void*> scratch_raw(static_cast<std::size_t>(threads), nullptr);
    std::vector<__bf16*> scratches(static_cast<std::size_t>(threads), nullptr);
    const std::size_t scratch_bytes = static_cast<std::size_t>(m_block) * k * sizeof(__bf16);
    for (int tid = 0; tid < threads; ++tid) {
        if (posix_memalign(&scratch_raw[tid], 64, scratch_bytes) != 0) {
            std::abort();
        }
        scratches[tid] = static_cast<__bf16*>(scratch_raw[tid]);
    }

#if FUXI_NOVA_SME_USE_OPENMP
#pragma omp parallel num_threads(omp_threads)
    {
        const int tid = omp_get_thread_num();
        const int block_begin = (n_blocks * tid) / omp_threads;
        const int block_end = (n_blocks * (tid + 1)) / omp_threads;
        const int m_begin = block_begin * m_block;
        const int m_end = block_end * m_block;
        if (m_begin < m_end) {
            sme_gemm_scratch_worker_4za(
                m_begin,
                m_end,
                m_block,
                n,
                k,
                a_bf16,
                lda,
                b_bf16,
                c_bf16,
                ldc,
                scratches[static_cast<std::size_t>(tid)]);
        }
    }
#else
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (int tid = 0; tid < threads; ++tid) {
        const int block_begin = (n_blocks * tid) / threads;
        const int block_end = (n_blocks * (tid + 1)) / threads;
        workers.emplace_back([=, &scratches]() {
            const int m_begin = block_begin * m_block;
            const int m_end = block_end * m_block;
            if (m_begin < m_end) {
                sme_gemm_scratch_worker_4za(
                    m_begin,
                    m_end,
                    m_block,
                    n,
                    k,
                    a_bf16,
                    lda,
                    b_bf16,
                    c_bf16,
                    ldc,
                    scratches[static_cast<std::size_t>(tid)]);
            }
        });
    }
    for (std::thread& worker : workers) {
        worker.join();
    }
#endif

    for (void* ptr : scratch_raw) {
        std::free(ptr);
    }
}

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
    std::uint16_t** scratch_by_thread) {
    threads = std::max(1, std::min(threads, m / m_block));
    const int n_blocks = m / m_block;
    const auto* a_bf16 = reinterpret_cast<const __bf16*>(a_rowmajor);
    const auto* b_bf16 = reinterpret_cast<const __bf16*>(b_packed);
    auto* c_bf16 = reinterpret_cast<__bf16*>(c);

#if FUXI_NOVA_SME_USE_OPENMP
    const int omp_threads = threads;
#pragma omp parallel num_threads(omp_threads)
    {
        const int tid = omp_get_thread_num();
        const int block_begin = (n_blocks * tid) / omp_threads;
        const int block_end = (n_blocks * (tid + 1)) / omp_threads;
        const int m_begin = block_begin * m_block;
        const int m_end = block_end * m_block;
        if (m_begin < m_end) {
            sme_gemm_scratch_worker_4za(
                m_begin,
                m_end,
                m_block,
                n,
                k,
                a_bf16,
                lda,
                b_bf16,
                c_bf16,
                ldc,
                reinterpret_cast<__bf16*>(scratch_by_thread[tid]));
        }
    }
#else
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (int tid = 0; tid < threads; ++tid) {
        const int block_begin = (n_blocks * tid) / threads;
        const int block_end = (n_blocks * (tid + 1)) / threads;
        workers.emplace_back([=]() {
            const int m_begin = block_begin * m_block;
            const int m_end = block_end * m_block;
            if (m_begin < m_end) {
                sme_gemm_scratch_worker_4za(
                    m_begin,
                    m_end,
                    m_block,
                    n,
                    k,
                    a_bf16,
                    lda,
                    b_bf16,
                    c_bf16,
                    ldc,
                    reinterpret_cast<__bf16*>(scratch_by_thread[tid]));
            }
        });
    }
    for (std::thread& worker : workers) {
        worker.join();
    }
#endif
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
    const auto* a_bf16 = reinterpret_cast<const __bf16*>(a_rowmajor);
    const auto* b_bf16 = reinterpret_cast<const __bf16*>(b_packed);
    auto* c_bf16 = reinterpret_cast<__bf16*>(c);
    auto* scratch_bf16 = reinterpret_cast<__bf16*>(scratch);

    sme_gemm_scratch_worker_4za(
        m_begin,
        m_end,
        m_block,
        n,
        k,
        a_bf16,
        lda,
        b_bf16,
        c_bf16,
        ldc,
        scratch_bf16);
}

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
    float* c_accum) {
    const auto* a_bf16 = reinterpret_cast<const __bf16*>(a_rowmajor);
    const auto* b_bf16 = reinterpret_cast<const __bf16*>(b_packed);
    auto* c_bf16 = reinterpret_cast<__bf16*>(c);
    auto* scratch_bf16 = reinterpret_cast<__bf16*>(scratch);

    sme_gemm_kblocked_accum_worker_4za(
        m_begin,
        m_end,
        m_block,
        n,
        k,
        k_tile,
        a_bf16,
        lda,
        b_bf16,
        c_bf16,
        ldc,
        scratch_bf16,
        c_accum);
}

void pack_a_2way_scratch_workspace(
    int m,
    int k,
    int m_block,
    int threads,
    const std::uint16_t* a_rowmajor,
    int lda,
    std::uint16_t** scratch_by_thread,
    float* thread_sinks) {
    threads = std::max(1, std::min(threads, m / m_block));
    const int n_blocks = m / m_block;
    const auto* a_bf16 = reinterpret_cast<const __bf16*>(a_rowmajor);

#if FUXI_NOVA_SME_USE_OPENMP
    const int omp_threads = threads;
#pragma omp parallel num_threads(omp_threads)
    {
        const int tid = omp_get_thread_num();
        const int block_begin = (n_blocks * tid) / omp_threads;
        const int block_end = (n_blocks * (tid + 1)) / omp_threads;
        __bf16* scratch = reinterpret_cast<__bf16*>(scratch_by_thread[tid]);
        float local_sink = 0.0f;
        for (int block = block_begin; block < block_end; ++block) {
            const int m0 = block * m_block;
            pack_a_block_2way_row_contiguous(
                a_bf16 + static_cast<std::size_t>(m0) * lda,
                m_block,
                k,
                lda,
                scratch);
            local_sink += vcvtah_f32_bf16(scratch[0]);
        }
        thread_sinks[tid] += local_sink;
    }
#else
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (int tid = 0; tid < threads; ++tid) {
        const int block_begin = (n_blocks * tid) / threads;
        const int block_end = (n_blocks * (tid + 1)) / threads;
        workers.emplace_back([=]() {
            __bf16* scratch = reinterpret_cast<__bf16*>(scratch_by_thread[tid]);
            float local_sink = 0.0f;
            for (int block = block_begin; block < block_end; ++block) {
                const int m0 = block * m_block;
                pack_a_block_2way_row_contiguous(
                    a_bf16 + static_cast<std::size_t>(m0) * lda,
                    m_block,
                    k,
                    lda,
                    scratch);
                local_sink += vcvtah_f32_bf16(scratch[0]);
            }
            thread_sinks[tid] += local_sink;
        });
    }
    for (std::thread& worker : workers) {
        worker.join();
    }
#endif
}

void pack_a_2way_scratch_range(
    int m_begin,
    int m_end,
    int m_block,
    int k,
    const std::uint16_t* a_rowmajor,
    int lda,
    std::uint16_t* scratch,
    float* thread_sink) {
    const auto* a_bf16 = reinterpret_cast<const __bf16*>(a_rowmajor);
    auto* scratch_bf16 = reinterpret_cast<__bf16*>(scratch);
    float local_sink = 0.0f;

    for (int m0 = m_begin; m0 < m_end; m0 += m_block) {
        pack_a_block_2way_row_contiguous(
            a_bf16 + static_cast<std::size_t>(m0) * lda,
            m_block,
            k,
            lda,
            scratch_bf16);
        local_sink += vcvtah_f32_bf16(scratch_bf16[0]);
    }
    *thread_sink += local_sink;
}

}  // namespace fuxi_nova::kernels::sme
