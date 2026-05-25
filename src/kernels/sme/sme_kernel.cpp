#include "fuxi_nova/kernels/sme_kernel.h"

#include <arm_bf16.h>
#include <arm_sme.h>
#include <arm_sve.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <vector>

#ifndef FUXI_NOVA_SME_USE_OPENMP
#define FUXI_NOVA_SME_USE_OPENMP 0
#endif

#ifndef FUXI_NOVA_FUSED_FFN_GATE_POLY5
#define FUXI_NOVA_FUSED_FFN_GATE_POLY5 0
#endif

#ifndef FUXI_NOVA_FUSED_FFN_ZA_2ZA_PAIR
#define FUXI_NOVA_FUSED_FFN_ZA_2ZA_PAIR 0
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

__arm_streaming
inline
svuint32_t round_f32_to_bf16_bits(svbool_t pg, svfloat32_t value) {
    const svuint32_t bits = svreinterpret_u32_f32(value);
    const svuint32_t lsb = svand_n_u32_x(pg, svlsr_n_u32_x(pg, bits, 16), 1U);
    const svuint32_t bias = svadd_n_u32_x(pg, lsb, 0x7FFFU);
    return svlsr_n_u32_x(pg, svadd_u32_x(pg, bits, bias), 16);
}

__arm_streaming
inline
svfloat32_t bf16_round_to_f32(svbool_t pg, svfloat32_t value) {
    return svreinterpret_f32_u32(svlsl_n_u32_x(pg, round_f32_to_bf16_bits(pg, value), 16));
}

__arm_streaming
inline
svfloat32_t load_bf16_as_f32(svbool_t pg, const __bf16* src) {
    const auto* raw = reinterpret_cast<const std::uint16_t*>(src);
    const svuint32_t bf16 = svld1uh_u32(pg, raw);
    return svreinterpret_f32_u32(svlsl_n_u32_x(pg, bf16, 16));
}

__arm_streaming
inline
void store_f32_as_bf16(svbool_t pg, __bf16* dst, svfloat32_t value) {
    auto* raw = reinterpret_cast<std::uint16_t*>(dst);
    svst1h_u32(pg, raw, round_f32_to_bf16_bits(pg, value));
}

__arm_streaming
inline
void store_fused_ffn_final(
    svbool_t pg,
    svfloat32_t ffn_value,
    __bf16* output,
    const __bf16* residual,
    const float* residual_gate) {
    if (residual != nullptr && residual_gate != nullptr) {
        // Match the unfused path: W2 output is rounded to bf16 before gate2 residual.
        const svfloat32_t branch = bf16_round_to_f32(pg, ffn_value);
        const svfloat32_t residual_value = load_bf16_as_f32(pg, residual);
        const svfloat32_t gate = svld1_f32(pg, residual_gate);
        ffn_value = svmla_f32_x(pg, residual_value, gate, branch);
    }
    store_f32_as_bf16(pg, output, ffn_value);
}

__arm_streaming
inline
svfloat32_t horner_fma_n(svbool_t pg, float coeff, svfloat32_t r, svfloat32_t tail) {
    return svmla_f32_x(pg, svdup_n_f32(coeff), r, tail);
}

__arm_streaming
inline
svfloat32_t exp_poly5_vec(svbool_t pg, svfloat32_t x) {
    constexpr float kMinExpArg = -87.33654475f;
    constexpr float kInvLn2 = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    const svfloat32_t x_work = svmax_n_f32_x(pg, x, kMinExpArg);
    const svfloat32_t scaled = svmul_f32_x(pg, x_work, svdup_n_f32(kInvLn2));
    const svbool_t non_negative = svcmpge_n_f32(pg, scaled, 0.0f);
    const svfloat32_t bias = svsel_f32(non_negative, svdup_n_f32(0.5f), svdup_n_f32(-0.5f));
    const svint32_t n_raw = svcvt_s32_f32_x(pg, svadd_f32_x(pg, scaled, bias));
    const svint32_t n = svmax_n_s32_x(pg, n_raw, -126);
    const svfloat32_t nf = svcvt_f32_s32_x(pg, n);
    const svfloat32_t r = svsub_f32_x(pg, x_work, svmul_f32_x(pg, nf, svdup_n_f32(kLn2)));

    // Horner form for 1 + r + r^2/2! + ... + r^5/5!.  svmla maps to a
    // fused multiply-add on target compilers while remaining streaming-safe.
    svfloat32_t p = horner_fma_n(pg, 0.0416666679f, r, svdup_n_f32(0.0083333338f));
    p = horner_fma_n(pg, 0.1666666716f, r, p);
    p = horner_fma_n(pg, 0.5f, r, p);
    p = horner_fma_n(pg, 1.0f, r, p);
    p = horner_fma_n(pg, 1.0f, r, p);

    const svuint32_t exp_bits = svlsl_n_u32_x(
        pg,
        svreinterpret_u32_s32(svadd_n_s32_x(pg, n, 127)),
        23);
    const svfloat32_t pow2 = svreinterpret_f32_u32(exp_bits);
    const svfloat32_t out = svmul_f32_x(pg, p, pow2);
    const svbool_t active = svcmpgt_n_f32(pg, x, kMinExpArg);
    return svsel_f32(active, out, svdup_n_f32(0.0f));
}

__arm_streaming
inline
svfloat32_t silu_poly5_vec(svbool_t pg, svfloat32_t x) {
    const svbool_t non_negative = svcmpge_n_f32(pg, x, 0.0f);
    const svfloat32_t exp_neg_arg = svsel_f32(non_negative, svneg_f32_x(pg, x), svdup_n_f32(0.0f));
    const svfloat32_t exp_neg_x = exp_poly5_vec(pg, exp_neg_arg);
    const svfloat32_t sig_pos = svdiv_f32_x(
        pg,
        svdup_n_f32(1.0f),
        svadd_f32_x(pg, svdup_n_f32(1.0f), exp_neg_x));
    const svfloat32_t silu_pos = svmul_f32_x(pg, x, sig_pos);

    const svfloat32_t exp_pos_arg = svsel_f32(non_negative, svdup_n_f32(0.0f), x);
    const svfloat32_t exp_x = exp_poly5_vec(pg, exp_pos_arg);
    const svfloat32_t sig_neg = svdiv_f32_x(
        pg,
        exp_x,
        svadd_f32_x(pg, svdup_n_f32(1.0f), exp_x));
    const svfloat32_t silu_neg = svmul_f32_x(pg, x, sig_neg);
    return svsel_f32(non_negative, silu_pos, silu_neg);
}

__arm_streaming
inline
svfloat32_t silu_fast_rational_vec(svbool_t pg, svfloat32_t x) {
    // svexpa_f32 is not callable in SME streaming mode on the target ACLE.
    // Keep this fused worker fully streaming by using the same clipped rational
    // SiLU approximation as the production sve_fast_rational ablation.
    const svfloat32_t ax = svabs_f32_x(pg, x);
    const svfloat32_t sig = svadd_f32_x(
        pg,
        svdup_n_f32(0.5f),
        svdiv_f32_x(pg, x, svadd_f32_x(pg, svdup_n_f32(4.0f), ax)));
    const svfloat32_t mid = svmul_f32_x(pg, x, sig);
    const svbool_t ge4 = svcmpge_n_f32(pg, x, 4.0f);
    const svbool_t le_neg4 = svcmple_n_f32(pg, x, -4.0f);
    const svfloat32_t low_or_mid = svsel_f32(le_neg4, svdup_n_f32(0.0f), mid);
    return svsel_f32(ge4, x, low_or_mid);
}

__arm_streaming
inline
svfloat32_t silu_fused_ffn_vec(svbool_t pg, svfloat32_t x) {
#if FUXI_NOVA_FUSED_FFN_GATE_POLY5
    return silu_poly5_vec(pg, x);
#else
    return silu_fast_rational_vec(pg, x);
#endif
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
void sme_gemm_scratch_strided_worker_4za(
    int m_begin,
    int m_end,
    int m_block,
    int n,
    int k,
    const __bf16* a,
    int lda,
    const __bf16* b_packed,
    int b_packed_n_stride,
    __bf16* c,
    int ldc,
    __bf16* a_scratch) {
    const int vl = svcntw();
    const svbool_t pg = svptrue_b16();
    const svbool_t ph = svwhilelt_b16(0, vl);
    const int k2 = k / 2;

    for (int m0 = m_begin; m0 < m_end; m0 += m_block) {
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
                    const svbfloat16_t bv = svld1_bf16(pg, b_packed + static_cast<std::size_t>(kk) * b_packed_n_stride + 2 * j);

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
void sme_gemm_scratch_accum_f32_worker_4za(
    int m_begin,
    int m_end,
    int m_block,
    int n,
    int k,
    const __bf16* a,
    int lda,
    const __bf16* b_packed,
    int b_packed_n_stride,
    float* c_accum,
    int ldc,
    __bf16* a_scratch) {
    const int vl = svcntw();
    const svbool_t pg_b16 = svptrue_b16();
    const svbool_t pg_f32 = svptrue_b32();
    const int k2 = k / 2;

    for (int m0 = m_begin; m0 < m_end; m0 += m_block) {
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
                    const svbfloat16_t a0 = svld1_bf16(pg_b16, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (i + 0 * vl));
                    const svbfloat16_t a1 = svld1_bf16(pg_b16, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (i + 1 * vl));
                    const svbfloat16_t a2 = svld1_bf16(pg_b16, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (i + 2 * vl));
                    const svbfloat16_t a3 = svld1_bf16(pg_b16, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (i + 3 * vl));
                    const svbfloat16_t bv = svld1_bf16(pg_b16, b_packed + static_cast<std::size_t>(kk) * b_packed_n_stride + 2 * j);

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

                    float* acc0 = c_accum + static_cast<std::size_t>(m0 + i + 0 * vl + r) * ldc + j;
                    float* acc1 = c_accum + static_cast<std::size_t>(m0 + i + 1 * vl + r) * ldc + j;
                    float* acc2 = c_accum + static_cast<std::size_t>(m0 + i + 2 * vl + r) * ldc + j;
                    float* acc3 = c_accum + static_cast<std::size_t>(m0 + i + 3 * vl + r) * ldc + j;

                    svst1_f32(pg_f32, acc0, svadd_f32_m(pg_f32, svld1_f32(pg_f32, acc0), row0));
                    svst1_f32(pg_f32, acc1, svadd_f32_m(pg_f32, svld1_f32(pg_f32, acc1), row1));
                    svst1_f32(pg_f32, acc2, svadd_f32_m(pg_f32, svld1_f32(pg_f32, acc2), row2));
                    svst1_f32(pg_f32, acc3, svadd_f32_m(pg_f32, svld1_f32(pg_f32, acc3), row3));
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

__arm_streaming __arm_new("za")
void sme_gemm_prepacked_a_kblocked_accum_worker_4za(
    int m_block,
    int n,
    int k,
    int k_tile,
    int block_count,
    const __bf16* a_packed,
    const __bf16* b_packed,
    __bf16* c,
    int ldc,
    float* c_accum) {
    const int vl = svcntw();
    const svbool_t pg_b16 = svptrue_b16();
    const svbool_t ph_b16 = svwhilelt_b16(0, vl);
    const svbool_t pg_f32 = svptrue_b32();

    const std::size_t a_block_elems = static_cast<std::size_t>(m_block) * k;
    const std::size_t c_accum_elems = static_cast<std::size_t>(m_block) * n;

    for (int block = 0; block < block_count; ++block) {
        const __bf16* a_block = a_packed + static_cast<std::size_t>(block) * a_block_elems;
        __bf16* c_block = c + static_cast<std::size_t>(block) * m_block * ldc;

        for (std::size_t idx = 0; idx < c_accum_elems; ++idx) {
            c_accum[idx] = 0.0f;
        }

        for (int k0 = 0; k0 < k; k0 += k_tile) {
            int kc = k - k0;
            if (kc > k_tile) {
                kc = k_tile;
            }

            for (int i = 0; i < m_block; i += 4 * vl) {
                for (int j = 0; j < n; j += vl) {
                    svzero_za();

                    for (int kk = 0; kk < kc; kk += 2) {
                        const std::size_t a_offset =
                            static_cast<std::size_t>(k0 + kk) * m_block;
                        const svbfloat16_t a0 =
                            svld1_bf16(pg_b16, a_block + a_offset + 2 * (i + 0 * vl));
                        const svbfloat16_t a1 =
                            svld1_bf16(pg_b16, a_block + a_offset + 2 * (i + 1 * vl));
                        const svbfloat16_t a2 =
                            svld1_bf16(pg_b16, a_block + a_offset + 2 * (i + 2 * vl));
                        const svbfloat16_t a3 =
                            svld1_bf16(pg_b16, a_block + a_offset + 2 * (i + 3 * vl));
                        const svbfloat16_t bv =
                            svld1_bf16(pg_b16, b_packed + static_cast<std::size_t>(k0 + kk) * n + 2 * j);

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
                    c_block + static_cast<std::size_t>(row) * ldc + j,
                    svuzp1_bf16(bf, bf));
            }
        }
    }
}

__arm_streaming
inline
void store_gate_pair_groups_01(
    svbool_t pg_f32,
    svbool_t pg_b16,
    svfloat32_t w1_g0_c0,
    svfloat32_t w1_g0_c1,
    svfloat32_t w1_g1_c0,
    svfloat32_t w1_g1_c1,
    svfloat32_t w3_g0_c0,
    svfloat32_t w3_g0_c1,
    svfloat32_t w3_g1_c0,
    svfloat32_t w3_g1_c1,
    __bf16* dst) {
    const svfloat32_t gate_g0_c0 = svmul_f32_x(pg_f32, silu_fused_ffn_vec(pg_f32, w1_g0_c0), w3_g0_c0);
    const svfloat32_t gate_g0_c1 = svmul_f32_x(pg_f32, silu_fused_ffn_vec(pg_f32, w1_g0_c1), w3_g0_c1);
    const svfloat32_t gate_g1_c0 = svmul_f32_x(pg_f32, silu_fused_ffn_vec(pg_f32, w1_g1_c0), w3_g1_c0);
    const svfloat32_t gate_g1_c1 = svmul_f32_x(pg_f32, silu_fused_ffn_vec(pg_f32, w1_g1_c1), w3_g1_c1);

    svbfloat16_t col0_g0 = svcvt_bf16_f32_z(pg_f32, gate_g0_c0);
    svbfloat16_t col0_g1 = svcvt_bf16_f32_z(pg_f32, gate_g1_c0);
    svbfloat16_t col1_g0 = svcvt_bf16_f32_z(pg_f32, gate_g0_c1);
    svbfloat16_t col1_g1 = svcvt_bf16_f32_z(pg_f32, gate_g1_c1);

    col0_g0 = svuzp1_bf16(col0_g0, col0_g1);
    col1_g0 = svuzp1_bf16(col1_g0, col1_g1);

    const svbfloat16_t packed_lo = svzip1_bf16(col0_g0, col1_g0);
    const svbfloat16_t packed_hi = svzip2_bf16(col0_g0, col1_g0);
    const int vl = svcntw();
    svst1_bf16(pg_b16, dst, packed_lo);
    svst1_bf16(pg_b16, dst + 2 * vl, packed_hi);
}

__arm_streaming __arm_new("za")
void sme_ffn_fused4za_gate_a_pack_worker(
    int m_begin,
    int m_end,
    int m_block,
    int hidden,
    int ffn_hidden,
    int ffn_k_tile,
    const __bf16* input,
    int lda,
    const __bf16* w1_packed,
    const __bf16* w3_packed,
    const __bf16* w2_packed,
    __bf16* output,
    int ldc,
    __bf16* a_scratch,
    float* w1_colmajor,
    __bf16* gate_a_packed,
    float* c_accum,
    const __bf16* residual,
    const float* residual_gate) {
    const int vl = svcntw();
    const svbool_t pg_b16 = svptrue_b16();
    const svbool_t pg_f32 = svptrue_b32();
    const svbool_t ph_b16 = svwhilelt_b16(0, vl);
    const svfloat32_t zero_f32 = svdup_n_f32(0.0f);
    const int hidden_pairs = hidden / 2;
    const int ffn_k_blocks = ffn_hidden / ffn_k_tile;

    for (int m0 = m_begin; m0 < m_end; m0 += m_block) {
        const std::size_t c_accum_elems = static_cast<std::size_t>(m_block) * hidden;
        for (std::size_t idx = 0; idx < c_accum_elems; ++idx) {
            c_accum[idx] = 0.0f;
        }

        for (int row = 0; row < m_block; ++row) {
            const __bf16* src = input + static_cast<std::size_t>(m0 + row) * lda;
            for (int pair = 0; pair < hidden_pairs; ++pair) {
                a_scratch[static_cast<std::size_t>(pair) * 2 * m_block + 2 * row + 0] = src[2 * pair + 0];
                a_scratch[static_cast<std::size_t>(pair) * 2 * m_block + 2 * row + 1] = src[2 * pair + 1];
            }
        }

        for (int kb = 0; kb < ffn_k_blocks; ++kb) {
            const int k0 = kb * ffn_k_tile;

            for (int i = 0; i < m_block; i += 4 * vl) {
                for (int j = 0; j < ffn_k_tile; j += vl) {
                    svzero_za();
                    for (int kk = 0; kk < hidden; kk += 2) {
                        const svbfloat16_t a0 = svld1_bf16(pg_b16, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (i + 0 * vl));
                        const svbfloat16_t a1 = svld1_bf16(pg_b16, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (i + 1 * vl));
                        const svbfloat16_t a2 = svld1_bf16(pg_b16, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (i + 2 * vl));
                        const svbfloat16_t a3 = svld1_bf16(pg_b16, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (i + 3 * vl));
                        const svbfloat16_t bv = svld1_bf16(pg_b16, w1_packed + static_cast<std::size_t>(kk) * ffn_hidden + 2 * (k0 + j));

                        svmopa_za32_bf16_m(0, pg_b16, pg_b16, a0, bv);
                        svmopa_za32_bf16_m(1, pg_b16, pg_b16, a1, bv);
                        svmopa_za32_bf16_m(2, pg_b16, pg_b16, a2, bv);
                        svmopa_za32_bf16_m(3, pg_b16, pg_b16, a3, bv);
                    }

                    for (int t = 0; t < vl; ++t) {
                        svst1_f32(
                            pg_f32,
                            w1_colmajor + static_cast<std::size_t>(j + t) * m_block + i + 0 * vl,
                            svread_ver_za32_f32_m(zero_f32, pg_f32, 0, t));
                        svst1_f32(
                            pg_f32,
                            w1_colmajor + static_cast<std::size_t>(j + t) * m_block + i + 1 * vl,
                            svread_ver_za32_f32_m(zero_f32, pg_f32, 1, t));
                        svst1_f32(
                            pg_f32,
                            w1_colmajor + static_cast<std::size_t>(j + t) * m_block + i + 2 * vl,
                            svread_ver_za32_f32_m(zero_f32, pg_f32, 2, t));
                        svst1_f32(
                            pg_f32,
                            w1_colmajor + static_cast<std::size_t>(j + t) * m_block + i + 3 * vl,
                            svread_ver_za32_f32_m(zero_f32, pg_f32, 3, t));
                    }
                }
            }

            for (int i = 0; i < m_block; i += 4 * vl) {
                for (int j = 0; j < ffn_k_tile; j += vl) {
                    svzero_za();
                    for (int kk = 0; kk < hidden; kk += 2) {
                        const svbfloat16_t a0 = svld1_bf16(pg_b16, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (i + 0 * vl));
                        const svbfloat16_t a1 = svld1_bf16(pg_b16, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (i + 1 * vl));
                        const svbfloat16_t a2 = svld1_bf16(pg_b16, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (i + 2 * vl));
                        const svbfloat16_t a3 = svld1_bf16(pg_b16, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (i + 3 * vl));
                        const svbfloat16_t bv = svld1_bf16(pg_b16, w3_packed + static_cast<std::size_t>(kk) * ffn_hidden + 2 * (k0 + j));

                        svmopa_za32_bf16_m(0, pg_b16, pg_b16, a0, bv);
                        svmopa_za32_bf16_m(1, pg_b16, pg_b16, a1, bv);
                        svmopa_za32_bf16_m(2, pg_b16, pg_b16, a2, bv);
                        svmopa_za32_bf16_m(3, pg_b16, pg_b16, a3, bv);
                    }

                    for (int t = 0; t < vl; t += 2) {
                        const svfloat32_t w1_g0_c0 = svld1_f32(pg_f32, w1_colmajor + static_cast<std::size_t>(j + t + 0) * m_block + i + 0 * vl);
                        const svfloat32_t w1_g0_c1 = svld1_f32(pg_f32, w1_colmajor + static_cast<std::size_t>(j + t + 1) * m_block + i + 0 * vl);
                        const svfloat32_t w1_g1_c0 = svld1_f32(pg_f32, w1_colmajor + static_cast<std::size_t>(j + t + 0) * m_block + i + 1 * vl);
                        const svfloat32_t w1_g1_c1 = svld1_f32(pg_f32, w1_colmajor + static_cast<std::size_t>(j + t + 1) * m_block + i + 1 * vl);
                        const svfloat32_t w1_g2_c0 = svld1_f32(pg_f32, w1_colmajor + static_cast<std::size_t>(j + t + 0) * m_block + i + 2 * vl);
                        const svfloat32_t w1_g2_c1 = svld1_f32(pg_f32, w1_colmajor + static_cast<std::size_t>(j + t + 1) * m_block + i + 2 * vl);
                        const svfloat32_t w1_g3_c0 = svld1_f32(pg_f32, w1_colmajor + static_cast<std::size_t>(j + t + 0) * m_block + i + 3 * vl);
                        const svfloat32_t w1_g3_c1 = svld1_f32(pg_f32, w1_colmajor + static_cast<std::size_t>(j + t + 1) * m_block + i + 3 * vl);

                        const svfloat32_t w3_g0_c0 = svread_ver_za32_f32_m(zero_f32, pg_f32, 0, t + 0);
                        const svfloat32_t w3_g0_c1 = svread_ver_za32_f32_m(zero_f32, pg_f32, 0, t + 1);
                        const svfloat32_t w3_g1_c0 = svread_ver_za32_f32_m(zero_f32, pg_f32, 1, t + 0);
                        const svfloat32_t w3_g1_c1 = svread_ver_za32_f32_m(zero_f32, pg_f32, 1, t + 1);
                        const svfloat32_t w3_g2_c0 = svread_ver_za32_f32_m(zero_f32, pg_f32, 2, t + 0);
                        const svfloat32_t w3_g2_c1 = svread_ver_za32_f32_m(zero_f32, pg_f32, 2, t + 1);
                        const svfloat32_t w3_g3_c0 = svread_ver_za32_f32_m(zero_f32, pg_f32, 3, t + 0);
                        const svfloat32_t w3_g3_c1 = svread_ver_za32_f32_m(zero_f32, pg_f32, 3, t + 1);

                        __bf16* pair_base =
                            gate_a_packed + static_cast<std::size_t>(j + t) * m_block + 2 * i;
                        store_gate_pair_groups_01(
                            pg_f32,
                            pg_b16,
                            w1_g0_c0,
                            w1_g0_c1,
                            w1_g1_c0,
                            w1_g1_c1,
                            w3_g0_c0,
                            w3_g0_c1,
                            w3_g1_c0,
                            w3_g1_c1,
                            pair_base);
                        store_gate_pair_groups_01(
                            pg_f32,
                            pg_b16,
                            w1_g2_c0,
                            w1_g2_c1,
                            w1_g3_c0,
                            w1_g3_c1,
                            w3_g2_c0,
                            w3_g2_c1,
                            w3_g3_c0,
                            w3_g3_c1,
                            pair_base + 4 * vl);
                    }
                }
            }

            for (int i = 0; i < m_block; i += 4 * vl) {
                for (int j = 0; j < hidden; j += vl) {
                    svzero_za();
                    for (int kk = 0; kk < ffn_k_tile; kk += 2) {
                        const svbfloat16_t a0 = svld1_bf16(pg_b16, gate_a_packed + static_cast<std::size_t>(kk) * m_block + 2 * (i + 0 * vl));
                        const svbfloat16_t a1 = svld1_bf16(pg_b16, gate_a_packed + static_cast<std::size_t>(kk) * m_block + 2 * (i + 1 * vl));
                        const svbfloat16_t a2 = svld1_bf16(pg_b16, gate_a_packed + static_cast<std::size_t>(kk) * m_block + 2 * (i + 2 * vl));
                        const svbfloat16_t a3 = svld1_bf16(pg_b16, gate_a_packed + static_cast<std::size_t>(kk) * m_block + 2 * (i + 3 * vl));
                        const svbfloat16_t bv = svld1_bf16(pg_b16, w2_packed + static_cast<std::size_t>(k0 + kk) * hidden + 2 * j);

                        svmopa_za32_bf16_m(0, pg_b16, pg_b16, a0, bv);
                        svmopa_za32_bf16_m(1, pg_b16, pg_b16, a1, bv);
                        svmopa_za32_bf16_m(2, pg_b16, pg_b16, a2, bv);
                        svmopa_za32_bf16_m(3, pg_b16, pg_b16, a3, bv);
                    }

                    for (int r = 0; r < vl; ++r) {
                        const svfloat32_t row0 = svread_hor_za32_f32_m(zero_f32, pg_f32, 0, r);
                        const svfloat32_t row1 = svread_hor_za32_f32_m(zero_f32, pg_f32, 1, r);
                        const svfloat32_t row2 = svread_hor_za32_f32_m(zero_f32, pg_f32, 2, r);
                        const svfloat32_t row3 = svread_hor_za32_f32_m(zero_f32, pg_f32, 3, r);

                        float* acc0 = c_accum + static_cast<std::size_t>(i + 0 * vl + r) * hidden + j;
                        float* acc1 = c_accum + static_cast<std::size_t>(i + 1 * vl + r) * hidden + j;
                        float* acc2 = c_accum + static_cast<std::size_t>(i + 2 * vl + r) * hidden + j;
                        float* acc3 = c_accum + static_cast<std::size_t>(i + 3 * vl + r) * hidden + j;

                        svst1_f32(pg_f32, acc0, svadd_f32_m(pg_f32, svld1_f32(pg_f32, acc0), row0));
                        svst1_f32(pg_f32, acc1, svadd_f32_m(pg_f32, svld1_f32(pg_f32, acc1), row1));
                        svst1_f32(pg_f32, acc2, svadd_f32_m(pg_f32, svld1_f32(pg_f32, acc2), row2));
                        svst1_f32(pg_f32, acc3, svadd_f32_m(pg_f32, svld1_f32(pg_f32, acc3), row3));
                    }
                }
            }
        }

        for (int row = 0; row < m_block; ++row) {
            for (int j = 0; j < hidden; j += vl) {
                const svfloat32_t value =
                    svld1_f32(pg_f32, c_accum + static_cast<std::size_t>(row) * hidden + j);
                if (residual == nullptr || residual_gate == nullptr) {
                    const svbfloat16_t bf = svcvt_bf16_f32_x(pg_b16, value);
                    svst1_bf16(
                        ph_b16,
                        output + static_cast<std::size_t>(m0 + row) * ldc + j,
                        svuzp1_bf16(bf, bf));
                } else {
                    store_fused_ffn_final(
                        pg_f32,
                        value,
                        output + static_cast<std::size_t>(m0 + row) * ldc + j,
                        residual + static_cast<std::size_t>(m0 + row) * ldc + j,
                        residual_gate + j);
                }
            }
        }
    }
}

__arm_streaming __arm_new("za")
void sme_ffn_fused2za_pair_gate_a_pack_worker(
    int m_begin,
    int m_end,
    int m_block,
    int hidden,
    int ffn_hidden,
    int ffn_k_tile,
    const __bf16* input,
    int lda,
    const __bf16* w1_packed,
    const __bf16* w3_packed,
    const __bf16* w2_packed,
    __bf16* output,
    int ldc,
    __bf16* a_scratch,
    float* w1_colmajor,
    __bf16* gate_a_packed,
    float* c_accum,
    const __bf16* residual,
    const float* residual_gate) {
    (void)w1_colmajor;
    const int vl = svcntw();
    const svbool_t pg_b16 = svptrue_b16();
    const svbool_t pg_f32 = svptrue_b32();
    const svbool_t ph_b16 = svwhilelt_b16(0, vl);
    const svfloat32_t zero_f32 = svdup_n_f32(0.0f);
    const int hidden_pairs = hidden / 2;
    const int ffn_k_blocks = ffn_hidden / ffn_k_tile;

    for (int m0 = m_begin; m0 < m_end; m0 += m_block) {
        const std::size_t c_accum_elems = static_cast<std::size_t>(m_block) * hidden;
        for (std::size_t idx = 0; idx < c_accum_elems; ++idx) {
            c_accum[idx] = 0.0f;
        }

        for (int row = 0; row < m_block; ++row) {
            const __bf16* src = input + static_cast<std::size_t>(m0 + row) * lda;
            for (int pair = 0; pair < hidden_pairs; ++pair) {
                a_scratch[static_cast<std::size_t>(pair) * 2 * m_block + 2 * row + 0] = src[2 * pair + 0];
                a_scratch[static_cast<std::size_t>(pair) * 2 * m_block + 2 * row + 1] = src[2 * pair + 1];
            }
        }

        for (int kb = 0; kb < ffn_k_blocks; ++kb) {
            const int k0 = kb * ffn_k_tile;

            for (int i = 0; i < m_block; i += 4 * vl) {
                for (int group_base = 0; group_base < 4; group_base += 2) {
                    const int row_base = i + group_base * vl;
                    for (int j = 0; j < ffn_k_tile; j += vl) {
                        svzero_za();
                        for (int kk = 0; kk < hidden; kk += 2) {
                            const svbfloat16_t a0 =
                                svld1_bf16(pg_b16, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (row_base + 0 * vl));
                            const svbfloat16_t a1 =
                                svld1_bf16(pg_b16, a_scratch + static_cast<std::size_t>(kk) * m_block + 2 * (row_base + 1 * vl));
                            const svbfloat16_t w1v =
                                svld1_bf16(pg_b16, w1_packed + static_cast<std::size_t>(kk) * ffn_hidden + 2 * (k0 + j));
                            const svbfloat16_t w3v =
                                svld1_bf16(pg_b16, w3_packed + static_cast<std::size_t>(kk) * ffn_hidden + 2 * (k0 + j));

                            svmopa_za32_bf16_m(0, pg_b16, pg_b16, a0, w1v);
                            svmopa_za32_bf16_m(1, pg_b16, pg_b16, a1, w1v);
                            svmopa_za32_bf16_m(2, pg_b16, pg_b16, a0, w3v);
                            svmopa_za32_bf16_m(3, pg_b16, pg_b16, a1, w3v);
                        }

                        for (int t = 0; t < vl; t += 2) {
                            const svfloat32_t w1_g0_c0 = svread_ver_za32_f32_m(zero_f32, pg_f32, 0, t + 0);
                            const svfloat32_t w1_g0_c1 = svread_ver_za32_f32_m(zero_f32, pg_f32, 0, t + 1);
                            const svfloat32_t w1_g1_c0 = svread_ver_za32_f32_m(zero_f32, pg_f32, 1, t + 0);
                            const svfloat32_t w1_g1_c1 = svread_ver_za32_f32_m(zero_f32, pg_f32, 1, t + 1);
                            const svfloat32_t w3_g0_c0 = svread_ver_za32_f32_m(zero_f32, pg_f32, 2, t + 0);
                            const svfloat32_t w3_g0_c1 = svread_ver_za32_f32_m(zero_f32, pg_f32, 2, t + 1);
                            const svfloat32_t w3_g1_c0 = svread_ver_za32_f32_m(zero_f32, pg_f32, 3, t + 0);
                            const svfloat32_t w3_g1_c1 = svread_ver_za32_f32_m(zero_f32, pg_f32, 3, t + 1);

                            __bf16* pair_base =
                                gate_a_packed + static_cast<std::size_t>(j + t) * m_block + 2 * row_base;
                            store_gate_pair_groups_01(
                                pg_f32,
                                pg_b16,
                                w1_g0_c0,
                                w1_g0_c1,
                                w1_g1_c0,
                                w1_g1_c1,
                                w3_g0_c0,
                                w3_g0_c1,
                                w3_g1_c0,
                                w3_g1_c1,
                                pair_base);
                        }
                    }
                }
            }

            for (int i = 0; i < m_block; i += 4 * vl) {
                for (int j = 0; j < hidden; j += vl) {
                    svzero_za();
                    for (int kk = 0; kk < ffn_k_tile; kk += 2) {
                        const svbfloat16_t a0 = svld1_bf16(pg_b16, gate_a_packed + static_cast<std::size_t>(kk) * m_block + 2 * (i + 0 * vl));
                        const svbfloat16_t a1 = svld1_bf16(pg_b16, gate_a_packed + static_cast<std::size_t>(kk) * m_block + 2 * (i + 1 * vl));
                        const svbfloat16_t a2 = svld1_bf16(pg_b16, gate_a_packed + static_cast<std::size_t>(kk) * m_block + 2 * (i + 2 * vl));
                        const svbfloat16_t a3 = svld1_bf16(pg_b16, gate_a_packed + static_cast<std::size_t>(kk) * m_block + 2 * (i + 3 * vl));
                        const svbfloat16_t bv = svld1_bf16(pg_b16, w2_packed + static_cast<std::size_t>(k0 + kk) * hidden + 2 * j);

                        svmopa_za32_bf16_m(0, pg_b16, pg_b16, a0, bv);
                        svmopa_za32_bf16_m(1, pg_b16, pg_b16, a1, bv);
                        svmopa_za32_bf16_m(2, pg_b16, pg_b16, a2, bv);
                        svmopa_za32_bf16_m(3, pg_b16, pg_b16, a3, bv);
                    }

                    for (int r = 0; r < vl; ++r) {
                        const svfloat32_t row0 = svread_hor_za32_f32_m(zero_f32, pg_f32, 0, r);
                        const svfloat32_t row1 = svread_hor_za32_f32_m(zero_f32, pg_f32, 1, r);
                        const svfloat32_t row2 = svread_hor_za32_f32_m(zero_f32, pg_f32, 2, r);
                        const svfloat32_t row3 = svread_hor_za32_f32_m(zero_f32, pg_f32, 3, r);

                        float* acc0 = c_accum + static_cast<std::size_t>(i + 0 * vl + r) * hidden + j;
                        float* acc1 = c_accum + static_cast<std::size_t>(i + 1 * vl + r) * hidden + j;
                        float* acc2 = c_accum + static_cast<std::size_t>(i + 2 * vl + r) * hidden + j;
                        float* acc3 = c_accum + static_cast<std::size_t>(i + 3 * vl + r) * hidden + j;

                        svst1_f32(pg_f32, acc0, svadd_f32_m(pg_f32, svld1_f32(pg_f32, acc0), row0));
                        svst1_f32(pg_f32, acc1, svadd_f32_m(pg_f32, svld1_f32(pg_f32, acc1), row1));
                        svst1_f32(pg_f32, acc2, svadd_f32_m(pg_f32, svld1_f32(pg_f32, acc2), row2));
                        svst1_f32(pg_f32, acc3, svadd_f32_m(pg_f32, svld1_f32(pg_f32, acc3), row3));
                    }
                }
            }
        }

        for (int row = 0; row < m_block; ++row) {
            for (int j = 0; j < hidden; j += vl) {
                const svfloat32_t value =
                    svld1_f32(pg_f32, c_accum + static_cast<std::size_t>(row) * hidden + j);
                if (residual == nullptr || residual_gate == nullptr) {
                    const svbfloat16_t bf = svcvt_bf16_f32_x(pg_b16, value);
                    svst1_bf16(
                        ph_b16,
                        output + static_cast<std::size_t>(m0 + row) * ldc + j,
                        svuzp1_bf16(bf, bf));
                } else {
                    store_fused_ffn_final(
                        pg_f32,
                        value,
                        output + static_cast<std::size_t>(m0 + row) * ldc + j,
                        residual + static_cast<std::size_t>(m0 + row) * ldc + j,
                        residual_gate + j);
                }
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

const char* fused_ffn_gate_impl_name() {
#if FUXI_NOVA_FUSED_FFN_GATE_POLY5
    return "poly5";
#else
    return "fast_rational";
#endif
}

const char* fused_ffn_za_strategy_name() {
#if FUXI_NOVA_FUSED_FFN_ZA_2ZA_PAIR
    return "2za_pair";
#else
    return "4za_alt";
#endif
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
    std::uint16_t* scratch) {
    const auto* a_bf16 = reinterpret_cast<const __bf16*>(a_rowmajor);
    const auto* b_bf16 = reinterpret_cast<const __bf16*>(b_packed);
    auto* c_bf16 = reinterpret_cast<__bf16*>(c);
    auto* scratch_bf16 = reinterpret_cast<__bf16*>(scratch);

    sme_gemm_scratch_strided_worker_4za(
        m_begin,
        m_end,
        m_block,
        n,
        k,
        a_bf16,
        lda,
        b_bf16,
        b_packed_n_stride,
        c_bf16,
        ldc,
        scratch_bf16);
}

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
    std::uint16_t* scratch) {
    const auto* a_bf16 = reinterpret_cast<const __bf16*>(a_rowmajor);
    const auto* b_bf16 = reinterpret_cast<const __bf16*>(b_packed);
    auto* scratch_bf16 = reinterpret_cast<__bf16*>(scratch);

    sme_gemm_scratch_accum_f32_worker_4za(
        m_begin,
        m_end,
        m_block,
        n,
        k,
        a_bf16,
        lda,
        b_bf16,
        b_packed_n_stride,
        c_accum,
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

void gemm_4za_prepacked_a_kblocked_accum_packed_b(
    int m_block,
    int n,
    int k,
    int k_tile,
    const std::uint16_t* a_packed,
    const std::uint16_t* b_packed,
    std::uint16_t* c,
    int ldc,
    float* c_accum) {
    const auto* a_bf16 = reinterpret_cast<const __bf16*>(a_packed);
    const auto* b_bf16 = reinterpret_cast<const __bf16*>(b_packed);
    auto* c_bf16 = reinterpret_cast<__bf16*>(c);

    sme_gemm_prepacked_a_kblocked_accum_worker_4za(
        m_block,
        n,
        k,
        k_tile,
        1,
        a_bf16,
        b_bf16,
        c_bf16,
        ldc,
        c_accum);
}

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
    float* c_accum) {
    const auto* a_bf16 = reinterpret_cast<const __bf16*>(a_packed_group);
    const auto* b_bf16 = reinterpret_cast<const __bf16*>(b_packed);
    auto* c_bf16 = reinterpret_cast<__bf16*>(c);

    sme_gemm_prepacked_a_kblocked_accum_worker_4za(
        m_block,
        n,
        k,
        k_tile,
        block_count,
        a_bf16,
        b_bf16,
        c_bf16,
        ldc,
        c_accum);
}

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
    const std::uint16_t* residual,
    const float* residual_gate) {
    const auto* input_bf16 = reinterpret_cast<const __bf16*>(input);
    const auto* w1_bf16 = reinterpret_cast<const __bf16*>(w1_packed);
    const auto* w3_bf16 = reinterpret_cast<const __bf16*>(w3_packed);
    const auto* w2_bf16 = reinterpret_cast<const __bf16*>(w2_packed);
    const auto* residual_bf16 = reinterpret_cast<const __bf16*>(residual);
    auto* output_bf16 = reinterpret_cast<__bf16*>(output);
    auto* a_scratch_bf16 = reinterpret_cast<__bf16*>(a_scratch);
    auto* gate_a_packed_bf16 = reinterpret_cast<__bf16*>(gate_a_packed);

#if FUXI_NOVA_FUSED_FFN_ZA_2ZA_PAIR
    sme_ffn_fused2za_pair_gate_a_pack_worker(
#else
    sme_ffn_fused4za_gate_a_pack_worker(
#endif
        m_begin,
        m_end,
        m_block,
        hidden,
        ffn_hidden,
        ffn_k_tile,
        input_bf16,
        lda,
        w1_bf16,
        w3_bf16,
        w2_bf16,
        output_bf16,
        ldc,
        a_scratch_bf16,
        w1_colmajor,
        gate_a_packed_bf16,
        c_accum,
        residual_bf16,
        residual_gate);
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
