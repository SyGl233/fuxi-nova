#include "fuxi_nova/model_sme.h"

#include "fuxi_nova/activation.h"
#include "fuxi_nova/block_ops.h"
#include "fuxi_nova/dtype.h"
#include "fuxi_nova/kernels/sme_kernel.h"
#include "fuxi_nova/layout_ops.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#ifndef FUXI_NOVA_ENABLE_FLASH_ATTENTION
#define FUXI_NOVA_ENABLE_FLASH_ATTENTION 0
#endif

#ifndef FUXI_NOVA_ENABLE_SVE
#define FUXI_NOVA_ENABLE_SVE 0
#endif

#if FUXI_NOVA_ENABLE_SVE
#include <arm_sve.h>
#endif

namespace fuxi_nova::model::sme {
namespace {

using Clock = std::chrono::steady_clock;

constexpr float kAttentionScale = 1.0f / 8.0f;
constexpr int kSoftmaxDiagRowStride = 16;
constexpr int kSoftmaxDiagColStride = 16;
constexpr int kFlashTileQ = StaticConfig::kAttnTile;
// 预打包 Q/K/V layout 仍固定按 128-token tile 组织；Phase7A 只让运行时
// canonical Q/K/V 路径的 Flash KV tile 可调。
constexpr int kFlashTileK = StaticConfig::kAttnTile;
constexpr std::size_t kFfnPackedWeightElements =
    static_cast<std::size_t>(StaticConfig::kHidden) * StaticConfig::kFfnHidden;
constexpr std::size_t kAttentionQkvPackedWeightElements =
    static_cast<std::size_t>(StaticConfig::kHidden) * 3 * StaticConfig::kHidden;
constexpr std::size_t kAttentionWoPackedWeightElements =
    static_cast<std::size_t>(StaticConfig::kHidden) * StaticConfig::kHidden;

constexpr bool is_supported_flash_kv_tile(int tile) {
    return tile == 64 || tile == 128 || tile == 256 || tile == 320 || tile == 640;
}

double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

bool ffn_weight_stage_view_valid(const FfnWeightStageView& view) {
    return view.w1_packed != nullptr && view.w3_packed != nullptr && view.w2_packed != nullptr;
}

bool attention_weight_stage_view_valid(const AttentionWeightStageView& view) {
    return view.qkv_weight_packed != nullptr && view.wo_weight_packed != nullptr;
}

void copy_ffn_packed_weights_to_stage(
    const SwinBlockParameterView& src,
    const FfnWeightStageView& dst) {
    const std::size_t bytes = kFfnPackedWeightElements * sizeof(std::uint16_t);
    std::memcpy(dst.w1_packed, src.w1_packed, bytes);
    std::memcpy(dst.w3_packed, src.w3_packed, bytes);
    std::memcpy(dst.w2_packed, src.w2_packed, bytes);
}

void copy_attention_packed_weights_to_stage(
    const SwinBlockParameterView& src,
    const AttentionWeightStageView& dst) {
    std::memcpy(
        dst.qkv_weight_packed,
        src.qkv_weight_packed,
        kAttentionQkvPackedWeightElements * sizeof(std::uint16_t));
    std::memcpy(
        dst.wo_weight_packed,
        src.wo_weight_packed,
        kAttentionWoPackedWeightElements * sizeof(std::uint16_t));
}

struct FfnWeightAsyncWaitResult {
    double wait_ms = 0.0;
    double copy_ms = 0.0;
};

class FfnWeightAsyncPrefetcher {
public:
    FfnWeightAsyncPrefetcher()
        : worker_([this]() { worker_loop(); }) {}

    FfnWeightAsyncPrefetcher(const FfnWeightAsyncPrefetcher&) = delete;
    FfnWeightAsyncPrefetcher& operator=(const FfnWeightAsyncPrefetcher&) = delete;

    ~FfnWeightAsyncPrefetcher() {
        try {
            wait();
        } catch (...) {
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    double submit(const SwinBlockParameterView& src, const FfnWeightStageView& dst) {
        const auto submit_begin = Clock::now();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (pending_ && !done_) {
                throw std::logic_error("FFN async prefetch submit called before wait");
            }
            src_ = &src;
            dst_ = dst;
            pending_ = true;
            done_ = false;
            copy_ms_ = 0.0;
            error_ = nullptr;
        }
        cv_.notify_one();
        return elapsed_ms(submit_begin, Clock::now());
    }

    FfnWeightAsyncWaitResult wait() {
        const auto wait_begin = Clock::now();
        std::unique_lock<std::mutex> lock(mutex_);
        if (!pending_) {
            return {};
        }
        cv_.wait(lock, [this]() { return done_; });
        const double copy_ms = copy_ms_;
        std::exception_ptr error = error_;
        pending_ = false;
        done_ = false;
        lock.unlock();

        if (error != nullptr) {
            std::rethrow_exception(error);
        }
        return FfnWeightAsyncWaitResult{
            elapsed_ms(wait_begin, Clock::now()),
            copy_ms,
        };
    }

private:
    void worker_loop() {
        while (true) {
            const SwinBlockParameterView* src = nullptr;
            FfnWeightStageView dst{};
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this]() { return stop_ || (pending_ && !done_); });
                if (stop_ && (!pending_ || done_)) {
                    return;
                }
                src = src_;
                dst = dst_;
            }

            const auto copy_begin = Clock::now();
            std::exception_ptr error = nullptr;
            try {
                copy_ffn_packed_weights_to_stage(*src, dst);
            } catch (...) {
                error = std::current_exception();
            }
            const double copy_ms = elapsed_ms(copy_begin, Clock::now());

            {
                std::lock_guard<std::mutex> lock(mutex_);
                copy_ms_ = copy_ms;
                error_ = error;
                done_ = true;
            }
            cv_.notify_all();
        }
    }

    std::mutex mutex_;
    std::condition_variable cv_;
    std::thread worker_;
    bool stop_ = false;
    bool pending_ = false;
    bool done_ = false;
    const SwinBlockParameterView* src_ = nullptr;
    FfnWeightStageView dst_{};
    double copy_ms_ = 0.0;
    std::exception_ptr error_;
};

struct AttentionWorkerTimings {
    double input_pack_ms = 0.0;
    double q_pack_ms = 0.0;
    double kv_pack_ms = 0.0;
    double qk_ms = 0.0;
    double p_zero_ms = 0.0;
    double online_softmax_ms = 0.0;
    double softmax_ms = 0.0;
    double p_pack_ms = 0.0;
    double pv_gemm_ms = 0.0;
    double pv_accumulate_ms = 0.0;
    double finalize_ms = 0.0;
    double pv_ms = 0.0;
    int slices = 0;
    int masked_slices = 0;
    int flash_q_tiles = 0;
    int flash_kv_tiles = 0;
    int flash_active_pv_tiles = 0;
    int flash_skipped_pv_tiles = 0;
    SoftmaxDiagStats softmax_diag{};
};

struct FfnWorkerTimings {
    double w1_ms = 0.0;
    double w3_ms = 0.0;
    double gate_ms = 0.0;
    double w2_ms = 0.0;
};

bool ffn_gate_impl_requires_sve(FfnGateImpl impl) {
    return impl == FfnGateImpl::SveFastRational || impl == FfnGateImpl::SveFexpa;
}

float silu_fast_rational(float x) {
    if (x >= 4.0f) {
        return x;
    }
    if (x <= -4.0f) {
        return 0.0f;
    }
    const float ax = std::fabs(x);
    return x * (0.5f + x / (4.0f + ax));
}

float silu_for_gate_scalar(float x, FfnGateImpl impl) {
    switch (impl) {
        case FfnGateImpl::ScalarSelected:
            return silu_selected(x);
        case FfnGateImpl::FastRational:
        case FfnGateImpl::SveFastRational:
            return silu_fast_rational(x);
        case FfnGateImpl::SveFexpa:
            // gate-pack fusion does not currently use the SVE vector path.  Use
            // the accurate scalar formula if this helper is reached there.
            return silu_reference(x);
    }
    return silu_selected(x);
}

#if FUXI_NOVA_ENABLE_SVE
svfloat32_t attention_sve_fexpa_exp2_vec(svbool_t pg, svfloat32_t x);

svfloat32_t bf16_load_f32_sve(svbool_t pg, const std::uint16_t* src) {
    const svuint32_t bf16 = svld1uh_u32(pg, src);
    return svreinterpret_f32_u32(svlsl_n_u32_x(pg, bf16, 16));
}

void bf16_store_f32_sve(svbool_t pg, std::uint16_t* dst, svfloat32_t value) {
    const svuint32_t bits = svreinterpret_u32_f32(value);
    const svuint32_t lsb = svand_n_u32_x(pg, svlsr_n_u32_x(pg, bits, 16), 1U);
    const svuint32_t bias = svadd_n_u32_x(pg, lsb, 0x7FFFU);
    const svuint32_t bf16 = svlsr_n_u32_x(pg, svadd_u32_x(pg, bits, bias), 16);
    svst1h_u32(pg, dst, bf16);
}

svfloat32_t silu_fast_rational_sve(svbool_t pg, svfloat32_t x) {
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

svfloat32_t silu_fexpa_sve(svbool_t pg, svfloat32_t x) {
    const svbool_t non_negative = svcmpge_n_f32(pg, x, 0.0f);
    const svfloat32_t exp_neg_arg = svsel_f32(non_negative, svneg_f32_x(pg, x), svdup_n_f32(0.0f));
    const svfloat32_t exp_neg_x = attention_sve_fexpa_exp2_vec(pg, exp_neg_arg);
    const svfloat32_t sig_pos = svdiv_f32_x(
        pg,
        svdup_n_f32(1.0f),
        svadd_f32_x(pg, svdup_n_f32(1.0f), exp_neg_x));
    const svfloat32_t silu_pos = svmul_f32_x(pg, x, sig_pos);

    const svfloat32_t exp_pos_arg = svsel_f32(non_negative, svdup_n_f32(0.0f), x);
    const svfloat32_t exp_x = attention_sve_fexpa_exp2_vec(pg, exp_pos_arg);
    const svfloat32_t sig_neg = svdiv_f32_x(
        pg,
        exp_x,
        svadd_f32_x(pg, svdup_n_f32(1.0f), exp_x));
    const svfloat32_t silu_neg = svmul_f32_x(pg, x, sig_neg);
    return svsel_f32(non_negative, silu_pos, silu_neg);
}

void silu_gate_tile_inplace_bf16_sve(
    std::uint16_t* w1_gate,
    const std::uint16_t* w3,
    std::size_t count,
    FfnGateImpl impl) {
    const int vl = static_cast<int>(svcntw());
    for (std::size_t i = 0; i < count; i += static_cast<std::size_t>(vl)) {
        const std::size_t end = std::min(count, i + static_cast<std::size_t>(vl));
        const svbool_t pg = svwhilelt_b32(static_cast<std::uint64_t>(i), static_cast<std::uint64_t>(end));
        const svfloat32_t lhs = bf16_load_f32_sve(pg, w1_gate + i);
        const svfloat32_t rhs = bf16_load_f32_sve(pg, w3 + i);
        const svfloat32_t silu =
            impl == FfnGateImpl::SveFexpa ? silu_fexpa_sve(pg, lhs) : silu_fast_rational_sve(pg, lhs);
        bf16_store_f32_sve(pg, w1_gate + i, svmul_f32_x(pg, silu, rhs));
    }
}
#endif

void silu_gate_tile_inplace_bf16(
    std::uint16_t* w1_gate,
    const std::uint16_t* w3,
    std::size_t count,
    FfnGateImpl impl) {
#if FUXI_NOVA_ENABLE_SVE
    if (ffn_gate_impl_requires_sve(impl)) {
        silu_gate_tile_inplace_bf16_sve(w1_gate, w3, count, impl);
        return;
    }
#else
    if (ffn_gate_impl_requires_sve(impl)) {
        throw std::logic_error("SVE FFN gate implementation requires FUXI_NOVA_ENABLE_SVE=ON");
    }
#endif
    for (std::size_t i = 0; i < count; ++i) {
        const float lhs = bf16_to_f32(w1_gate[i]);
        const float rhs = bf16_to_f32(w3[i]);
        w1_gate[i] = f32_to_bf16(silu_for_gate_scalar(lhs, impl) * rhs);
    }
}

#if FUXI_NOVA_ENABLE_SVE
double run_residual_gate_bf16_sve(const ResidualGateArgs& args, ThreadTeam& team) {
    if (args.residual == nullptr || args.branch == nullptr ||
        args.gate == nullptr || args.output == nullptr ||
        args.rows <= 0 || args.cols <= 0) {
        throw std::invalid_argument("ResidualGateArgs contains invalid buffer or shape");
    }

    const auto begin = Clock::now();
    const int vl = static_cast<int>(svcntw());
    team.run(args.rows, [&](int row_begin, int row_end) {
        for (int row = row_begin; row < row_end; ++row) {
            const std::uint16_t* residual_row =
                args.residual + static_cast<std::size_t>(row) * args.cols;
            const std::uint16_t* branch_row =
                args.branch + static_cast<std::size_t>(row) * args.cols;
            std::uint16_t* dst =
                args.output + static_cast<std::size_t>(row) * args.cols;
            for (int col = 0; col < args.cols; col += vl) {
                const int end = std::min(args.cols, col + vl);
                const svbool_t pg = svwhilelt_b32(
                    static_cast<std::uint64_t>(col),
                    static_cast<std::uint64_t>(end));
                const svfloat32_t residual = bf16_load_f32_sve(pg, residual_row + col);
                const svfloat32_t branch = bf16_load_f32_sve(pg, branch_row + col);
                const svfloat32_t gate = svld1_f32(pg, args.gate + col);
                bf16_store_f32_sve(pg, dst + col, svmla_f32_x(pg, residual, gate, branch));
            }
        }
    });
    return elapsed_ms(begin, Clock::now());
}
#endif

double run_residual_gate_bf16_selected(
    const ResidualGateArgs& args,
    ThreadTeam& team,
    bool use_sve) {
    if (use_sve) {
#if FUXI_NOVA_ENABLE_SVE
        return run_residual_gate_bf16_sve(args, team);
#else
        throw std::logic_error("small-op SVE requires FUXI_NOVA_ENABLE_SVE=ON");
#endif
    }
    return run_residual_gate_bf16(args, team);
}

void silu_gate_pack_a_2way_bf16(
    const std::uint16_t* w1_gate,
    const std::uint16_t* w3,
    std::uint16_t* packed,
    int rows,
    int k,
    FfnGateImpl impl) {
    const int k2 = k / 2;
    for (int pair = 0; pair < k2; ++pair) {
        for (int row = 0; row < rows; ++row) {
            const std::size_t src0 = static_cast<std::size_t>(row) * k + 2 * pair + 0;
            const std::size_t src1 = static_cast<std::size_t>(row) * k + 2 * pair + 1;
            const std::size_t dst = static_cast<std::size_t>(pair) * 2 * rows + 2 * row;
            packed[dst + 0] =
                f32_to_bf16(silu_for_gate_scalar(bf16_to_f32(w1_gate[src0]), impl) * bf16_to_f32(w3[src0]));
            packed[dst + 1] =
                f32_to_bf16(silu_for_gate_scalar(bf16_to_f32(w1_gate[src1]), impl) * bf16_to_f32(w3[src1]));
        }
    }
}

double run_silu_gate_inplace_bf16_impl(
    std::uint16_t* w1_gate,
    const std::uint16_t* w3,
    std::size_t count,
    FfnGateImpl impl,
    ThreadTeam& team) {
    if (w1_gate == nullptr || w3 == nullptr || count == 0) {
        throw std::invalid_argument("run_silu_gate_inplace_bf16_impl received invalid buffer");
    }

    const auto begin = Clock::now();
    const int chunks = std::max(1, team.size() * 16);
    team.run(chunks, [&](int chunk_begin, int chunk_end) {
        for (int chunk = chunk_begin; chunk < chunk_end; ++chunk) {
            const std::size_t start =
                (count * static_cast<std::size_t>(chunk)) /
                static_cast<std::size_t>(chunks);
            const std::size_t finish =
                (count * static_cast<std::size_t>(chunk + 1)) /
                static_cast<std::size_t>(chunks);
            silu_gate_tile_inplace_bf16(w1_gate + start, w3 + start, finish - start, impl);
        }
    });

    return elapsed_ms(begin, Clock::now());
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

float attention_fast_pow2_int(int n) {
    if (n < -126) {
        return 0.0f;
    }
    if (n > 127) {
        return std::numeric_limits<float>::infinity();
    }
    const std::uint32_t bits = static_cast<std::uint32_t>(n + 127) << 23;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

int attention_round_to_nearest_int(float x) {
    return x >= 0.0f ? static_cast<int>(x + 0.5f) : static_cast<int>(x - 0.5f);
}

float attention_poly_exp5_scalar(float x) {
    if (x <= -87.33654475f) {
        return 0.0f;
    }
    if (x >= 88.72283936f) {
        return std::numeric_limits<float>::infinity();
    }

    constexpr float kInvLn2 = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    const int n = attention_round_to_nearest_int(x * kInvLn2);
    const float r = x - static_cast<float>(n) * kLn2;
    const float p =
        1.0f +
        r * (1.0f +
             r * (0.5f +
                  r * (0.1666666716f +
                       r * (0.0416666679f +
                            r * 0.0083333338f))));
    return p * attention_fast_pow2_int(n);
}

float attention_poly_exp7_scalar(float x) {
    if (x <= -87.33654475f) {
        return 0.0f;
    }
    if (x >= 88.72283936f) {
        return std::numeric_limits<float>::infinity();
    }

    constexpr float kInvLn2 = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    const int n = attention_round_to_nearest_int(x * kInvLn2);
    const float r = x - static_cast<float>(n) * kLn2;
    const float p =
        1.0f +
        r * (1.0f +
             r * (0.5f +
                  r * (0.1666666716f +
                       r * (0.0416666679f +
                            r * (0.0083333338f +
                                 r * (0.0013888889f +
                                      r * 0.0001984127f))))));
    return p * attention_fast_pow2_int(n);
}

#if FUXI_NOVA_ENABLE_SVE
svfloat32_t attention_sve_horner_step(
    svbool_t pg,
    float coeff,
    svfloat32_t r,
    svfloat32_t tail) {
    return svadd_f32_x(pg, svdup_n_f32(coeff), svmul_f32_x(pg, r, tail));
}

template <int Order>
svfloat32_t attention_sve_poly_exp_vec(svbool_t pg, svfloat32_t x) {
    constexpr float kMinExpArg = -87.33654475f;
    constexpr float kInvLn2 = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    const svfloat32_t scaled = svmul_f32_x(pg, x, svdup_n_f32(kInvLn2));
    const svbool_t non_negative = svcmpge_n_f32(pg, scaled, 0.0f);
    const svfloat32_t bias = svsel_f32(
        non_negative,
        svdup_n_f32(0.5f),
        svdup_n_f32(-0.5f));
    const svint32_t n = svcvt_s32_f32_x(pg, svadd_f32_x(pg, scaled, bias));
    const svfloat32_t nf = svcvt_f32_s32_x(pg, n);
    const svfloat32_t r = svsub_f32_x(pg, x, svmul_f32_x(pg, nf, svdup_n_f32(kLn2)));

    svfloat32_t p;
    if constexpr (Order == 5) {
        p = attention_sve_horner_step(pg, 0.0416666679f, r, svdup_n_f32(0.0083333338f));
        p = attention_sve_horner_step(pg, 0.1666666716f, r, p);
        p = attention_sve_horner_step(pg, 0.5f, r, p);
        p = attention_sve_horner_step(pg, 1.0f, r, p);
        p = attention_sve_horner_step(pg, 1.0f, r, p);
    } else {
        p = attention_sve_horner_step(pg, 0.0013888889f, r, svdup_n_f32(0.0001984127f));
        p = attention_sve_horner_step(pg, 0.0083333338f, r, p);
        p = attention_sve_horner_step(pg, 0.0416666679f, r, p);
        p = attention_sve_horner_step(pg, 0.1666666716f, r, p);
        p = attention_sve_horner_step(pg, 0.5f, r, p);
        p = attention_sve_horner_step(pg, 1.0f, r, p);
        p = attention_sve_horner_step(pg, 1.0f, r, p);
    }

    const svuint32_t exp_bits = svlsl_n_u32_x(
        pg,
        svreinterpret_u32_s32(svadd_s32_x(pg, n, svdup_n_s32(127))),
        23);
    const svfloat32_t pow2 = svreinterpret_f32_u32(exp_bits);
    const svfloat32_t out = svmul_f32_x(pg, p, pow2);
    const svbool_t active = svcmpgt_n_f32(pg, x, kMinExpArg);
    return svsel_f32(active, out, svdup_n_f32(0.0f));
}

template <int Order>
float attention_sve_poly_exp_values_inplace(
    float* values,
    int begin,
    int end,
    float new_max) {
    float sum = 0.0f;
    const int vl = static_cast<int>(svcntw());
    for (int col = begin; col < end; col += vl) {
        const svbool_t pg = svwhilelt_b32(col, end);
        const svfloat32_t score = svld1_f32(pg, values + col);
        const svfloat32_t centered = svsub_f32_x(pg, score, svdup_n_f32(new_max));
        const svfloat32_t exp_value = attention_sve_poly_exp_vec<Order>(pg, centered);
        svst1_f32(pg, values + col, exp_value);
        sum += svaddv_f32(pg, exp_value);
    }
    return sum;
}

svfloat32_t attention_sve_fexpa_exp2_vec(svbool_t pg, svfloat32_t x) {
    constexpr float kMinExpArg = -87.33654475f;
    constexpr float kInvLn2 = 1.4426950216293335f;
    constexpr float kLn2Hi = 0.693145751953125f;
    constexpr float kLn2Lo = 1.428606765330187e-06f;
    constexpr float kShiftFexpa = 196735.0f;
    constexpr float kC0 = 1.000003695487976f;
    constexpr float kC1 = 0.5000003576278687f;

    // FEXPA uses the low six fraction bits of z to construct the 2^(j/64)
    // scale in hardware.  The large shift quantizes k to 1/64, leaving a
    // tiny residual for the quadratic correction.
    const svfloat32_t z_raw = svadd_f32_x(
        pg,
        svmul_f32_x(pg, x, svdup_n_f32(kInvLn2)),
        svdup_n_f32(kShiftFexpa));
    const svfloat32_t z = svsel_f32(pg, z_raw, svdup_n_f32(kShiftFexpa));
    const svfloat32_t k = svsub_f32_x(pg, z, svdup_n_f32(kShiftFexpa));
    svfloat32_t r = svsub_f32_x(pg, x, svmul_f32_x(pg, k, svdup_n_f32(kLn2Hi)));
    r = svsub_f32_x(pg, r, svmul_f32_x(pg, k, svdup_n_f32(kLn2Lo)));

    const svfloat32_t scale = svexpa_f32(svreinterpret_u32_f32(z));
    const svfloat32_t poly = svmul_f32_x(
        pg,
        r,
        svadd_f32_x(pg, svdup_n_f32(kC0), svmul_f32_x(pg, r, svdup_n_f32(kC1))));
    const svfloat32_t out = svmul_f32_x(
        pg,
        scale,
        svadd_f32_x(pg, svdup_n_f32(1.0f), poly));
    const svbool_t active = svcmpgt_n_f32(pg, x, kMinExpArg);
    return svsel_f32(active, out, svdup_n_f32(0.0f));
}

float attention_sve_fexpa_exp2_values_inplace(
    float* values,
    int begin,
    int end,
    float new_max) {
    float sum = 0.0f;
    const int vl = static_cast<int>(svcntw());
    for (int col = begin; col < end; col += vl) {
        const svbool_t pg = svwhilelt_b32(col, end);
        const svfloat32_t score = svld1_f32(pg, values + col);
        const svfloat32_t centered = svsub_f32_x(pg, score, svdup_n_f32(new_max));
        const svfloat32_t exp_value = attention_sve_fexpa_exp2_vec(pg, centered);
        svst1_f32(pg, values + col, exp_value);
        sum += svaddv_f32(pg, exp_value);
    }
    return sum;
}
#endif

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

void validate_sme_gemm_kblocked_range(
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
    if (k_tile <= 0 || k_tile > k || (k_tile % 2) != 0) {
        throw std::invalid_argument("SME K-blocked GEMM k_tile must be positive, even, and <= K");
    }
    if (c_accum == nullptr) {
        throw std::invalid_argument("SME K-blocked GEMM c_accum is null");
    }
}

void validate_patch_embed_args(const PatchEmbedSmeArgs& args, int row_begin, int row_end) {
    if (args.forcing == nullptr) {
        throw std::invalid_argument("PatchEmbedSmeArgs forcing is null");
    }
    if (args.weight_packed == nullptr || args.bias == nullptr || args.norm_weight == nullptr ||
        (!args.use_im2col_pack_fusion && args.im2col == nullptr) ||
        args.gemm == nullptr || args.middle == nullptr ||
        args.output == nullptr) {
        throw std::invalid_argument("PatchEmbedSmeArgs contains null buffer");
    }
    if (args.hidden != StaticConfig::kHidden) {
        throw std::invalid_argument("PatchEmbedSmeArgs hidden must match StaticConfig::kHidden");
    }
    if (args.m_block <= 0) {
        throw std::invalid_argument("PatchEmbedSmeArgs m_block is invalid");
    }
    if (args.use_kblocked_gemm &&
        (args.k_tile <= 0 ||
         args.k_tile > args.im2col_shape.k_padded ||
         (args.k_tile % 2) != 0)) {
        throw std::invalid_argument("PatchEmbedSmeArgs k_tile is invalid for K-blocked GEMM");
    }
    if (args.use_im2col_pack_fusion && !args.use_kblocked_gemm) {
        throw std::invalid_argument("PatchEmbedSmeArgs im2col/A-pack fusion requires K-blocked GEMM");
    }
    if (args.use_im2col_pack_fusion && (args.im2col_shape.k_padded % 2) != 0) {
        throw std::invalid_argument("PatchEmbedSmeArgs im2col/A-pack fusion requires even K");
    }
    if (args.use_im2col_pack_fusion && args.im2col_pack_group_blocks <= 0) {
        throw std::invalid_argument("PatchEmbedSmeArgs im2col/A-pack group blocks must be positive");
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

void validate_scratch_table(ThreadTeam& team, float* const* scratch_by_thread) {
    if (scratch_by_thread == nullptr) {
        throw std::invalid_argument("SME float scratch pointer table is null");
    }
    for (int tid = 0; tid < team.size(); ++tid) {
        if (scratch_by_thread[tid] == nullptr) {
            throw std::invalid_argument("SME float scratch contains null thread buffer");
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
        args.output == nullptr) {
        throw std::invalid_argument("FfnSmeArgs contains null buffer");
    }
    if (!args.fused && !args.tiled && (args.w1_gate == nullptr || args.w3_out == nullptr)) {
        throw std::invalid_argument("FfnSmeArgs full path contains null intermediate buffer");
    }
    if (args.rows <= 0 || args.m_block <= 0 || (args.rows % args.m_block) != 0) {
        throw std::invalid_argument("FfnSmeArgs rows must be positive and divisible by m_block");
    }
    if (args.hidden != StaticConfig::kHidden ||
        args.ffn_hidden != StaticConfig::kFfnHidden) {
        throw std::invalid_argument("FfnSmeArgs shape must match StaticConfig");
    }
    if (args.fused) {
        if (args.fused_k_tile <= 0 ||
            (args.ffn_hidden % args.fused_k_tile) != 0 ||
            (args.fused_k_tile % 2) != 0) {
            throw std::invalid_argument(
                "FfnSmeArgs fused_k_tile must be positive, even, and divide ffn_hidden");
        }
        if (args.fused_scratch_by_thread == nullptr) {
            throw std::invalid_argument("FfnSmeArgs fused path missing thread scratch table");
        }
    }
    if (args.residual_fusion &&
        (!args.fused || args.residual == nullptr || args.residual_gate == nullptr)) {
        throw std::invalid_argument(
            "FfnSmeArgs residual_fusion requires fused FFN plus residual and gate buffers");
    }
    if (args.tiled && !args.fused) {
        const int tile_rows = args.tile_rows > 0 ? args.tile_rows : args.m_block;
        if (tile_rows < args.m_block ||
            tile_rows > args.rows ||
            (tile_rows % args.m_block) != 0) {
            throw std::invalid_argument("FfnSmeArgs tile_rows must be an m_block-aligned row count");
        }
        const int w2_tile_rows = args.w2_tile_rows > 0 ? args.w2_tile_rows : tile_rows;
        if (w2_tile_rows < args.m_block ||
            w2_tile_rows > tile_rows ||
            (w2_tile_rows % args.m_block) != 0) {
            throw std::invalid_argument(
                "FfnSmeArgs w2_tile_rows must be m_block-aligned and <= tile_rows");
        }
        if (args.tile_scratch_by_thread == nullptr) {
            throw std::invalid_argument("FfnSmeArgs tiled path missing thread scratch table");
        }
        if (args.gate_pack_fusion && ffn_gate_impl_requires_sve(args.gate_impl)) {
            throw std::invalid_argument("SVE ffn_gate_impl currently requires ffn_gate_pack=0");
        }
    }
#if !FUXI_NOVA_ENABLE_SVE
    if (ffn_gate_impl_requires_sve(args.gate_impl)) {
        throw std::invalid_argument("SVE ffn_gate_impl requires FUXI_NOVA_ENABLE_SVE=ON");
    }
#endif
}

void validate_ffn_tile_scratch_table(ThreadTeam& team, const FfnSmeArgs& args) {
    if (!args.tiled || args.fused) {
        return;
    }
    if (args.tile_scratch_by_thread == nullptr) {
        throw std::invalid_argument("FFN tile scratch pointer table is null");
    }
    for (int tid = 0; tid < team.size(); ++tid) {
        const FfnTileScratchView& scratch = args.tile_scratch_by_thread[tid];
        if (scratch.w1_gate == nullptr || scratch.w3_out == nullptr) {
            throw std::invalid_argument("FFN tile scratch contains null thread buffer");
        }
    }
}

void validate_ffn_fused_scratch_table(ThreadTeam& team, const FfnSmeArgs& args) {
    if (!args.fused) {
        return;
    }
    if (args.fused_scratch_by_thread == nullptr) {
        throw std::invalid_argument("FFN fused scratch pointer table is null");
    }
    for (int tid = 0; tid < team.size(); ++tid) {
        const FfnFusedScratchView& scratch = args.fused_scratch_by_thread[tid];
        if (scratch.w1_colmajor == nullptr ||
            scratch.gate_a_packed == nullptr ||
            scratch.c_accum == nullptr) {
            throw std::invalid_argument("FFN fused scratch contains null thread buffer");
        }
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
    if (args.softmax_impl != AttentionSoftmaxImpl::ProdDouble && !args.use_flash_attention) {
        throw std::invalid_argument(
            "AttentionCoreSmeArgs non-default softmax implementation requires FlashAttention");
    }
    if (args.use_flash_attention) {
        if (!is_supported_flash_kv_tile(args.flash_kv_tile)) {
            throw std::invalid_argument(
                "AttentionCoreSmeArgs flash_kv_tile must be one of 64,128,256,320,640");
        }
        if (args.qkv_flash_packed && args.flash_kv_tile != kFlashTileK) {
            throw std::invalid_argument(
                "AttentionCoreSmeArgs qkv_flash_packed currently requires flash_kv_tile=128");
        }
    }
#if !FUXI_NOVA_ENABLE_SVE
    if (args.softmax_impl == AttentionSoftmaxImpl::SvePolyExp5 ||
        args.softmax_impl == AttentionSoftmaxImpl::SvePolyExp7 ||
        args.softmax_impl == AttentionSoftmaxImpl::SveFexpaExp2) {
        throw std::invalid_argument(
            "AttentionCoreSmeArgs SVE softmax implementation requires FUXI_NOVA_ENABLE_SVE=ON");
    }
#endif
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

void validate_flash_attention_scratch_table(
    ThreadTeam& team,
    AttentionCoreScratchView* scratch_by_thread) {
    validate_attention_scratch_table(team, scratch_by_thread);
    for (int tid = 0; tid < team.size(); ++tid) {
        const AttentionCoreScratchView& scratch = scratch_by_thread[tid];
        if (scratch.o_partial == nullptr ||
            scratch.flash_row_max == nullptr ||
            scratch.flash_row_sum == nullptr ||
            scratch.flash_o_acc == nullptr) {
            throw std::invalid_argument("flash attention scratch contains null thread buffer");
        }
    }
}

void validate_attention_pipeline_scratch_table(
    ThreadTeam& team,
    AttentionPipelineScratchView* scratch_by_thread,
    bool require_flash_scratch) {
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
        if (require_flash_scratch &&
            (scratch.core.o_partial == nullptr ||
            scratch.core.flash_row_max == nullptr ||
            scratch.core.flash_row_sum == nullptr ||
            scratch.core.flash_o_acc == nullptr)) {
            throw std::invalid_argument(
                "attention pipeline FlashAttention scratch contains null buffer");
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
        workspace.ffn_output == nullptr) {
        throw std::invalid_argument("SwinBlockWorkspaceView contains null buffer");
    }
    if (!args.ffn_fused &&
        (workspace.w1_gate == nullptr || workspace.w3_out == nullptr)) {
        throw std::invalid_argument("SwinBlockWorkspaceView contains null FFN intermediate buffer");
    }
    if (args.ffn_residual2_fusion && !args.ffn_fused) {
        throw std::invalid_argument("SwinBlockSmeArgs residual2 fusion requires fused FFN");
    }
#if !FUXI_NOVA_ENABLE_SVE
    if (args.small_op_sve) {
        throw std::invalid_argument("SwinBlockSmeArgs small-op SVE requires FUXI_NOVA_ENABLE_SVE=ON");
    }
#endif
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
    if (args.ffn_weight_prefetch && !args.ffn_weight_hbm_stage) {
        throw std::invalid_argument("SwinBlockChainSmeArgs FFN weight prefetch requires staging");
    }
    if (args.ffn_weight_prefetch_async && !args.ffn_weight_prefetch) {
        throw std::invalid_argument("SwinBlockChainSmeArgs async FFN weight prefetch requires prefetch");
    }
    if (args.ffn_weight_hbm_stage && !ffn_weight_stage_view_valid(args.ffn_weight_stage)) {
        throw std::invalid_argument("SwinBlockChainSmeArgs FFN weight staging missing HBM buffers");
    }
    if (args.ffn_weight_prefetch && !ffn_weight_stage_view_valid(args.ffn_weight_stage_next)) {
        throw std::invalid_argument("SwinBlockChainSmeArgs FFN weight prefetch missing second HBM buffer");
    }
    if (args.attention_weight_hbm_stage &&
        !attention_weight_stage_view_valid(args.attention_weight_stage)) {
        throw std::invalid_argument("SwinBlockChainSmeArgs attention weight staging missing HBM buffers");
    }
    if (args.attention_weight_hbm_stage && args.ffn_weight_prefetch &&
        !attention_weight_stage_view_valid(args.attention_weight_stage_next)) {
        throw std::invalid_argument(
            "SwinBlockChainSmeArgs attention weight staging with FFN prefetch missing second HBM buffer");
    }
    if (args.ffn_fused) {
        if (args.ffn_fused_scratch_by_thread == nullptr) {
            throw std::invalid_argument("SwinBlockChainSmeArgs fused FFN missing scratch table");
        }
        if (args.ffn_fused_k_tile <= 0 ||
            (StaticConfig::kFfnHidden % args.ffn_fused_k_tile) != 0 ||
            (args.ffn_fused_k_tile % 2) != 0) {
            throw std::invalid_argument(
                "SwinBlockChainSmeArgs fused FFN k_tile must be positive, even, and divide ffn_hidden");
        }
    }
}

void validate_decoder_one_step_runtime(const DecoderOneStepSmeRuntime& runtime) {
    if (runtime.weights == nullptr || runtime.team == nullptr) {
        throw std::invalid_argument("DecoderOneStepSmeRuntime contains null weights or team");
    }
    if (runtime.m_block <= 0 || (StaticConfig::kTokens % runtime.m_block) != 0) {
        throw std::invalid_argument("DecoderOneStepSmeRuntime m_block must divide token count");
    }
    if (runtime.workspace.gemm_scratch_by_thread == nullptr ||
        runtime.workspace.attention_scratch_by_thread == nullptr) {
        throw std::invalid_argument("DecoderOneStepSmeRuntime contains null thread scratch table");
    }
    if (runtime.use_patch_gemm_kblocked) {
        if (runtime.workspace.patch_gemm_accum_by_thread == nullptr) {
            throw std::invalid_argument("DecoderOneStepSmeRuntime Patch K-blocked GEMM missing accumulation scratch");
        }
        const int patch_k = StaticConfig::kInputChannels * StaticConfig::kPatch * StaticConfig::kPatch;
        const int patch_k_padded = (patch_k + 1) & ~1;
        if (runtime.patch_gemm_k_tile <= 0 ||
            runtime.patch_gemm_k_tile > patch_k_padded ||
            (runtime.patch_gemm_k_tile % 2) != 0) {
            throw std::invalid_argument("DecoderOneStepSmeRuntime Patch GEMM k_tile is invalid");
        }
    }
    if (runtime.use_patch_im2col_pack_fusion && !runtime.use_patch_gemm_kblocked) {
        throw std::invalid_argument("DecoderOneStepSmeRuntime patch im2col/A-pack fusion requires Patch K-blocking");
    }
    if (runtime.use_tiled_ffn && runtime.workspace.ffn_tile_scratch_by_thread == nullptr) {
        throw std::invalid_argument("DecoderOneStepSmeRuntime tiled FFN missing scratch table");
    }
    if (runtime.use_fused_ffn) {
        if (runtime.workspace.ffn_fused_scratch_by_thread == nullptr) {
            throw std::invalid_argument("DecoderOneStepSmeRuntime fused FFN missing scratch table");
        }
        if (runtime.ffn_fused_k_tile <= 0 ||
            (StaticConfig::kFfnHidden % runtime.ffn_fused_k_tile) != 0 ||
            (runtime.ffn_fused_k_tile % 2) != 0) {
            throw std::invalid_argument(
                "DecoderOneStepSmeRuntime fused FFN k_tile must be positive, even, and divide ffn_hidden");
        }
    }
    if (runtime.use_ffn_residual2_fusion && !runtime.use_fused_ffn) {
        throw std::invalid_argument(
            "DecoderOneStepSmeRuntime residual2 fusion requires fused FFN");
    }
    if (runtime.use_ffn_gate_pack_fusion && ffn_gate_impl_requires_sve(runtime.ffn_gate_impl)) {
        throw std::invalid_argument("SVE ffn_gate_impl currently requires ffn_gate_pack=0");
    }
#if !FUXI_NOVA_ENABLE_SVE
    if (ffn_gate_impl_requires_sve(runtime.ffn_gate_impl)) {
        throw std::invalid_argument("SVE ffn_gate_impl requires FUXI_NOVA_ENABLE_SVE=ON");
    }
    if (runtime.use_small_op_sve) {
        throw std::invalid_argument("small-op SVE requires FUXI_NOVA_ENABLE_SVE=ON");
    }
#endif
    if (runtime.use_ffn_weight_prefetch && !runtime.use_ffn_weight_hbm_stage) {
        throw std::invalid_argument("DecoderOneStepSmeRuntime FFN weight prefetch requires staging");
    }
    if (runtime.use_ffn_weight_prefetch_async && !runtime.use_ffn_weight_prefetch) {
        throw std::invalid_argument("DecoderOneStepSmeRuntime async FFN weight prefetch requires prefetch");
    }
    if (runtime.use_ffn_weight_hbm_stage &&
        !ffn_weight_stage_view_valid(runtime.workspace.ffn_weight_stage)) {
        throw std::invalid_argument("DecoderOneStepSmeRuntime FFN weight staging missing HBM buffers");
    }
    if (runtime.use_ffn_weight_prefetch &&
        !ffn_weight_stage_view_valid(runtime.workspace.ffn_weight_stage_next)) {
        throw std::invalid_argument("DecoderOneStepSmeRuntime FFN weight prefetch missing second HBM buffer");
    }
    if (runtime.use_attention_weight_hbm_stage &&
        !attention_weight_stage_view_valid(runtime.workspace.attention_weight_stage)) {
        throw std::invalid_argument(
            "DecoderOneStepSmeRuntime attention weight staging missing HBM buffers");
    }
    if (runtime.use_attention_weight_hbm_stage && runtime.use_ffn_weight_prefetch &&
        !attention_weight_stage_view_valid(runtime.workspace.attention_weight_stage_next)) {
        throw std::invalid_argument(
            "DecoderOneStepSmeRuntime attention weight staging with FFN prefetch missing second HBM buffer");
    }
    if (runtime.use_tiled_ffn) {
        const int tile_rows = runtime.ffn_tile_rows > 0 ? runtime.ffn_tile_rows : runtime.m_block;
        if (tile_rows < runtime.m_block ||
            tile_rows > StaticConfig::kTokens ||
            (tile_rows % runtime.m_block) != 0) {
            throw std::invalid_argument("DecoderOneStepSmeRuntime tiled FFN tile_rows is invalid");
        }
        const int w2_tile_rows =
            runtime.ffn_w2_tile_rows > 0 ? runtime.ffn_w2_tile_rows : tile_rows;
        if (w2_tile_rows < runtime.m_block ||
            w2_tile_rows > tile_rows ||
            (w2_tile_rows % runtime.m_block) != 0) {
            throw std::invalid_argument("DecoderOneStepSmeRuntime tiled FFN w2_tile_rows is invalid");
        }
    }

    const DecoderOneStepSmeWeights& weights = *runtime.weights;
    validate_model_buffers(weights.model_buffers);
    if (!weights.const_input.matches(StaticConfig::kConstChannels)) {
        throw std::invalid_argument("DecoderOneStepSmeWeights const input shape is invalid");
    }
    if (weights.patch_weight_packed == nullptr || weights.patch_bias == nullptr ||
        weights.patch_norm_weight == nullptr || weights.const_weight_packed == nullptr ||
        weights.const_bias == nullptr || weights.const_norm_weight == nullptr ||
        weights.block_adaln_weights == nullptr || weights.block_adaln_biases == nullptr ||
        weights.block_adaln_modulations == nullptr || weights.blocks == nullptr ||
        weights.cos_values == nullptr || weights.sin_values == nullptr ||
        weights.shifted_last_row_mask == nullptr || weights.final_adaln_weight == nullptr ||
        weights.final_adaln_bias == nullptr ||
        weights.upper_deconv_weight_packed == nullptr ||
        weights.upper_deconv_bias == nullptr ||
        weights.upper_selected_local_channels == nullptr ||
        weights.upper_dida_channels == nullptr ||
        weights.lower_deconv_weight_packed == nullptr ||
        weights.lower_deconv_bias == nullptr ||
        weights.lower_selected_local_channels == nullptr ||
        weights.lower_dida_channels == nullptr) {
        throw std::invalid_argument("DecoderOneStepSmeWeights contains null model buffer");
    }
    if (weights.block_count <= 0 || weights.block_count > StaticConfig::kBlocks ||
        weights.upper_selected_count <= 0 || weights.lower_selected_count <= 0) {
        throw std::invalid_argument("DecoderOneStepSmeWeights shape is invalid");
    }
    validate_patch_im2col_shape_for_channels(StaticConfig::kInputChannels, weights.patch_im2col_shape);
    validate_patch_im2col_shape_for_channels(StaticConfig::kConstChannels, weights.const_im2col_shape);

    const DecoderOneStepSmeWorkspace& workspace = runtime.workspace;
    if (workspace.timestep.hidden0 == nullptr || workspace.timestep.activated == nullptr ||
        workspace.timestep.layer_out == nullptr || workspace.embed == nullptr ||
        workspace.block_adaln_silu == nullptr ||
        (!runtime.use_patch_im2col_pack_fusion && workspace.patch_im2col == nullptr) ||
        workspace.const_im2col == nullptr || workspace.patch_gemm == nullptr ||
        workspace.const_gemm == nullptr || workspace.patch_middle == nullptr ||
        workspace.const_middle == nullptr || workspace.h0 == nullptr ||
        workspace.const_embed == nullptr || workspace.h_start == nullptr ||
        workspace.block_hidden == nullptr || workspace.final_block_token_major == nullptr ||
        workspace.final_h == nullptr || workspace.final_modulation == nullptr ||
        workspace.final_silu == nullptr || workspace.upper_deconv_gemm == nullptr ||
        workspace.lower_deconv_gemm == nullptr) {
        throw std::invalid_argument("DecoderOneStepSmeWorkspace contains null model buffer");
    }
}

double add_hidden_bf16(
    const std::uint16_t* a,
    const std::uint16_t* b,
    std::uint16_t* out,
    ThreadTeam& team) {
    if (a == nullptr || b == nullptr || out == nullptr) {
        throw std::invalid_argument("add_hidden_bf16 received null buffer");
    }
    const auto begin = Clock::now();
    const std::size_t count =
        static_cast<std::size_t>(StaticConfig::kTokens) * StaticConfig::kHidden;
    const int chunks = std::max(1, team.size() * 16);
    team.run(chunks, [&](int chunk_begin, int chunk_end) {
        for (int chunk = chunk_begin; chunk < chunk_end; ++chunk) {
            const std::size_t start =
                (count * static_cast<std::size_t>(chunk)) / static_cast<std::size_t>(chunks);
            const std::size_t finish =
                (count * static_cast<std::size_t>(chunk + 1)) / static_cast<std::size_t>(chunks);
            for (std::size_t i = start; i < finish; ++i) {
                out[i] = f32_to_bf16(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
            }
        }
    });
    return elapsed_ms(begin, Clock::now());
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

#if FUXI_NOVA_ENABLE_FLASH_ATTENTION
void shifted_attention_col_range(int row, bool masked, int& col_begin, int& col_end) {
    if (row < 0 || row >= StaticConfig::kWindowTokens) {
        col_begin = 0;
        col_end = 0;
        return;
    }
    if (!masked) {
        col_begin = 0;
        col_end = StaticConfig::kWindowTokens;
        return;
    }

    constexpr int split_row = StaticConfig::kWindowH - StaticConfig::kWindowH / 2;
    constexpr int split_token = split_row * StaticConfig::kWindowW;
    const bool upper_region = (row / StaticConfig::kWindowW) < split_row;
    col_begin = upper_region ? 0 : split_token;
    col_end = upper_region ? split_token : StaticConfig::kWindowTokens;
}

void pack_flash_q_tile(
    const std::uint16_t* q,
    int qb,
    AttentionCoreScratchView& scratch) {
    pack_a_2way(
        q + static_cast<std::size_t>(qb) * StaticConfig::kHeadDim,
        scratch.q_packed,
        kFlashTileQ,
        StaticConfig::kHeadDim);
}

void pack_flash_k_tile_to(
    const std::uint16_t* k,
    int kb,
    int flash_kv_tile,
    AttentionCoreScratchView& scratch,
    std::uint16_t* packed_out) {
    for (int dim = 0; dim < StaticConfig::kHeadDim; ++dim) {
        for (int token = 0; token < flash_kv_tile; ++token) {
            scratch.kt_rowmajor[
                static_cast<std::size_t>(dim) * flash_kv_tile +
                static_cast<std::size_t>(token)] =
                k[static_cast<std::size_t>(kb + token) * StaticConfig::kHeadDim +
                  static_cast<std::size_t>(dim)];
        }
    }
    pack_b_2way(
        scratch.kt_rowmajor,
        packed_out,
        StaticConfig::kHeadDim,
        flash_kv_tile);
}

void pack_flash_v_tile_to(
    const std::uint16_t* v,
    int kb,
    int flash_kv_tile,
    std::uint16_t* packed_out) {
    pack_b_2way(
        v + static_cast<std::size_t>(kb) * StaticConfig::kHeadDim,
        packed_out,
        flash_kv_tile,
        StaticConfig::kHeadDim);
}

void prepare_flash_kv_tile_cache(
    const std::uint16_t* k,
    const std::uint16_t* v,
    int flash_kv_tile,
    AttentionCoreScratchView& scratch) {
    // B3 keeps RoPE output canonical, but caches the packed K/V tiles once per
    // (window, head). Q tiles then reuse these buffers across all qb blocks.
    for (int kb = 0; kb < StaticConfig::kWindowTokensPadded; kb += flash_kv_tile) {
        const int tile_cols =
            std::min(flash_kv_tile, StaticConfig::kWindowTokensPadded - kb);
        std::uint16_t* k_tile_packed =
            scratch.kt_packed + static_cast<std::size_t>(kb) * StaticConfig::kHeadDim;
        std::uint16_t* v_tile_packed =
            scratch.v_packed + static_cast<std::size_t>(kb) * StaticConfig::kHeadDim;
        pack_flash_k_tile_to(k, kb, tile_cols, scratch, k_tile_packed);
        pack_flash_v_tile_to(v, kb, tile_cols, v_tile_packed);
    }
}

bool flash_tile_has_valid_columns(int qb, int kb, int flash_kv_tile, bool masked) {
    const int row_end = std::min(qb + kFlashTileQ, StaticConfig::kWindowTokens);
    for (int row = qb; row < row_end; ++row) {
        int col_begin = 0;
        int col_end = 0;
        shifted_attention_col_range(row, masked, col_begin, col_end);
        if (std::max(col_begin, kb) < std::min(col_end, kb + flash_kv_tile)) {
            return true;
        }
    }
    return false;
}

std::size_t flash_p_tile_a_packed_offset(int row, int col) {
    // pack_a_2way(P_tile[Br,Bc]) uses out[pair_col, row, lane2].
    return static_cast<std::size_t>(col / 2) * 2 * kFlashTileQ +
           static_cast<std::size_t>(2 * row) +
           static_cast<std::size_t>(col % 2);
}

bool run_flash_softmax_row_prod_double(
    int row,
    int r,
    int kb,
    int tile_col_begin,
    int tile_col_end,
    const std::uint16_t* score_row,
    AttentionCoreScratchView& scratch,
    AttentionWorkerTimings& timings) {
    double tile_max = -std::numeric_limits<double>::infinity();
    for (int col = tile_col_begin; col < tile_col_end; ++col) {
        const int c = col - kb;
        tile_max = std::max(
            tile_max,
            static_cast<double>(bf16_to_f32(score_row[c])) *
                static_cast<double>(kAttentionScale));
    }

    const double old_max = static_cast<double>(scratch.flash_row_max[r]);
    const double old_sum = static_cast<double>(scratch.flash_row_sum[r]);
    const double new_max = std::max(old_max, tile_max);
    const double alpha =
        old_sum == 0.0 ? 0.0 : std::exp(old_max - new_max);

    float* acc_row =
        scratch.flash_o_acc + static_cast<std::size_t>(r) * StaticConfig::kHeadDim;
    if (alpha != 1.0) {
        for (int dim = 0; dim < StaticConfig::kHeadDim; ++dim) {
            acc_row[dim] = static_cast<float>(
                static_cast<double>(acc_row[dim]) * alpha);
        }
    }

    double new_sum = old_sum * alpha;
    const bool diag_row = (row % kSoftmaxDiagRowStride) == 0;
    for (int col = tile_col_begin; col < tile_col_end; ++col) {
        const int c = col - kb;
        const double arg =
            static_cast<double>(bf16_to_f32(score_row[c])) *
                static_cast<double>(kAttentionScale) -
            new_max;
        const double value = std::exp(arg);
        if (diag_row && (col % kSoftmaxDiagColStride) == 0) {
            record_softmax_arg_sample(&timings.softmax_diag, row, col, arg);
        }
        scratch.p_packed[flash_p_tile_a_packed_offset(r, c)] =
            f32_to_bf16(static_cast<float>(value));
        new_sum += value;
    }

    scratch.flash_row_max[r] = static_cast<float>(new_max);
    scratch.flash_row_sum[r] = static_cast<float>(new_sum);
    return true;
}

#if FUXI_NOVA_ENABLE_SVE
template <int Order>
bool run_flash_softmax_row_sve_poly(
    int row,
    int r,
    int kb,
    int tile_col_begin,
    int tile_col_end,
    const std::uint16_t* score_row,
    AttentionCoreScratchView& scratch,
    AttentionWorkerTimings& timings) {
    const int local_begin = tile_col_begin - kb;
    const int local_end = tile_col_end - kb;
    float tile_max = -std::numeric_limits<float>::infinity();
    for (int c = local_begin; c < local_end; ++c) {
        const float score = bf16_to_f32(score_row[c]) * kAttentionScale;
        scratch.softmax_scratch[c] = score;
        tile_max = std::max(tile_max, score);
    }

    const float old_max = scratch.flash_row_max[r];
    const float old_sum = scratch.flash_row_sum[r];
    const float new_max = std::max(old_max, tile_max);
    const float alpha =
        old_sum == 0.0f ? 0.0f :
        (Order == 5 ? attention_poly_exp5_scalar(old_max - new_max)
                    : attention_poly_exp7_scalar(old_max - new_max));

    float* acc_row =
        scratch.flash_o_acc + static_cast<std::size_t>(r) * StaticConfig::kHeadDim;
    if (alpha != 1.0f) {
        for (int dim = 0; dim < StaticConfig::kHeadDim; ++dim) {
            acc_row[dim] *= alpha;
        }
    }

    const bool diag_row = (row % kSoftmaxDiagRowStride) == 0;
    if (diag_row) {
        for (int col = tile_col_begin; col < tile_col_end; ++col) {
            if ((col % kSoftmaxDiagColStride) == 0) {
                const int c = col - kb;
                record_softmax_arg_sample(
                    &timings.softmax_diag,
                    row,
                    col,
                    static_cast<double>(scratch.softmax_scratch[c] - new_max));
            }
        }
    }

    const float tile_sum = attention_sve_poly_exp_values_inplace<Order>(
        scratch.softmax_scratch,
        local_begin,
        local_end,
        new_max);
    const float new_sum = old_sum * alpha + tile_sum;

    for (int c = local_begin; c < local_end; ++c) {
        scratch.p_packed[flash_p_tile_a_packed_offset(r, c)] =
            f32_to_bf16(scratch.softmax_scratch[c]);
    }

    scratch.flash_row_max[r] = new_max;
    scratch.flash_row_sum[r] = new_sum;
    return true;
}

bool run_flash_softmax_row_sve_fexpa_exp2(
    int row,
    int r,
    int kb,
    int tile_col_begin,
    int tile_col_end,
    const std::uint16_t* score_row,
    AttentionCoreScratchView& scratch,
    AttentionWorkerTimings& timings) {
    const int local_begin = tile_col_begin - kb;
    const int local_end = tile_col_end - kb;
    float tile_max = -std::numeric_limits<float>::infinity();
    for (int c = local_begin; c < local_end; ++c) {
        const float score = bf16_to_f32(score_row[c]) * kAttentionScale;
        scratch.softmax_scratch[c] = score;
        tile_max = std::max(tile_max, score);
    }

    const float old_max = scratch.flash_row_max[r];
    const float old_sum = scratch.flash_row_sum[r];
    const float new_max = std::max(old_max, tile_max);
    const float alpha =
        old_sum == 0.0f ? 0.0f : attention_poly_exp5_scalar(old_max - new_max);

    float* acc_row =
        scratch.flash_o_acc + static_cast<std::size_t>(r) * StaticConfig::kHeadDim;
    if (alpha != 1.0f) {
        for (int dim = 0; dim < StaticConfig::kHeadDim; ++dim) {
            acc_row[dim] *= alpha;
        }
    }

    const bool diag_row = (row % kSoftmaxDiagRowStride) == 0;
    if (diag_row) {
        for (int col = tile_col_begin; col < tile_col_end; ++col) {
            if ((col % kSoftmaxDiagColStride) == 0) {
                const int c = col - kb;
                record_softmax_arg_sample(
                    &timings.softmax_diag,
                    row,
                    col,
                    static_cast<double>(scratch.softmax_scratch[c] - new_max));
            }
        }
    }

    const float tile_sum = attention_sve_fexpa_exp2_values_inplace(
        scratch.softmax_scratch,
        local_begin,
        local_end,
        new_max);
    const float new_sum = old_sum * alpha + tile_sum;

    for (int c = local_begin; c < local_end; ++c) {
        scratch.p_packed[flash_p_tile_a_packed_offset(r, c)] =
            f32_to_bf16(scratch.softmax_scratch[c]);
    }

    scratch.flash_row_max[r] = new_max;
    scratch.flash_row_sum[r] = new_sum;
    return true;
}
#endif

bool run_flash_softmax_row_single_tile_prod_double(
    int row,
    int r,
    int col_begin,
    int col_end,
    const std::uint16_t* score_row,
    AttentionCoreScratchView& scratch,
    AttentionWorkerTimings& timings) {
    double row_max = -std::numeric_limits<double>::infinity();
    for (int col = col_begin; col < col_end; ++col) {
        row_max = std::max(
            row_max,
            static_cast<double>(bf16_to_f32(score_row[col])) *
                static_cast<double>(kAttentionScale));
    }

    double row_sum = 0.0;
    const bool diag_row = (row % kSoftmaxDiagRowStride) == 0;
    for (int col = col_begin; col < col_end; ++col) {
        const double arg =
            static_cast<double>(bf16_to_f32(score_row[col])) *
                static_cast<double>(kAttentionScale) -
            row_max;
        const double value = std::exp(arg);
        if (diag_row && (col % kSoftmaxDiagColStride) == 0) {
            record_softmax_arg_sample(&timings.softmax_diag, row, col, arg);
        }
        scratch.p_packed[flash_p_tile_a_packed_offset(r, col)] =
            f32_to_bf16(static_cast<float>(value));
        row_sum += value;
    }

    scratch.flash_row_max[r] = static_cast<float>(row_max);
    scratch.flash_row_sum[r] = static_cast<float>(row_sum);
    return true;
}

#if FUXI_NOVA_ENABLE_SVE
template <int Order>
bool run_flash_softmax_row_single_tile_sve_poly(
    int row,
    int r,
    int col_begin,
    int col_end,
    const std::uint16_t* score_row,
    AttentionCoreScratchView& scratch,
    AttentionWorkerTimings& timings) {
    float row_max = -std::numeric_limits<float>::infinity();
    for (int col = col_begin; col < col_end; ++col) {
        const float score = bf16_to_f32(score_row[col]) * kAttentionScale;
        scratch.softmax_scratch[col] = score;
        row_max = std::max(row_max, score);
    }

    const bool diag_row = (row % kSoftmaxDiagRowStride) == 0;
    if (diag_row) {
        for (int col = col_begin; col < col_end; ++col) {
            if ((col % kSoftmaxDiagColStride) == 0) {
                record_softmax_arg_sample(
                    &timings.softmax_diag,
                    row,
                    col,
                    static_cast<double>(scratch.softmax_scratch[col] - row_max));
            }
        }
    }

    const float row_sum = attention_sve_poly_exp_values_inplace<Order>(
        scratch.softmax_scratch,
        col_begin,
        col_end,
        row_max);

    for (int col = col_begin; col < col_end; ++col) {
        scratch.p_packed[flash_p_tile_a_packed_offset(r, col)] =
            f32_to_bf16(scratch.softmax_scratch[col]);
    }

    scratch.flash_row_max[r] = row_max;
    scratch.flash_row_sum[r] = row_sum;
    return true;
}

bool run_flash_softmax_row_single_tile_sve_fexpa_exp2(
    int row,
    int r,
    int col_begin,
    int col_end,
    const std::uint16_t* score_row,
    AttentionCoreScratchView& scratch,
    AttentionWorkerTimings& timings) {
    float row_max = -std::numeric_limits<float>::infinity();
    for (int col = col_begin; col < col_end; ++col) {
        const float score = bf16_to_f32(score_row[col]) * kAttentionScale;
        scratch.softmax_scratch[col] = score;
        row_max = std::max(row_max, score);
    }

    const bool diag_row = (row % kSoftmaxDiagRowStride) == 0;
    if (diag_row) {
        for (int col = col_begin; col < col_end; ++col) {
            if ((col % kSoftmaxDiagColStride) == 0) {
                record_softmax_arg_sample(
                    &timings.softmax_diag,
                    row,
                    col,
                    static_cast<double>(scratch.softmax_scratch[col] - row_max));
            }
        }
    }

    const float row_sum = attention_sve_fexpa_exp2_values_inplace(
        scratch.softmax_scratch,
        col_begin,
        col_end,
        row_max);

    for (int col = col_begin; col < col_end; ++col) {
        scratch.p_packed[flash_p_tile_a_packed_offset(r, col)] =
            f32_to_bf16(scratch.softmax_scratch[col]);
    }

    scratch.flash_row_max[r] = row_max;
    scratch.flash_row_sum[r] = row_sum;
    return true;
}
#endif

bool run_flash_softmax_row_single_tile(
    AttentionSoftmaxImpl impl,
    int row,
    int r,
    int col_begin,
    int col_end,
    const std::uint16_t* score_row,
    AttentionCoreScratchView& scratch,
    AttentionWorkerTimings& timings) {
    switch (impl) {
        case AttentionSoftmaxImpl::ProdDouble:
            return run_flash_softmax_row_single_tile_prod_double(
                row,
                r,
                col_begin,
                col_end,
                score_row,
                scratch,
                timings);
        case AttentionSoftmaxImpl::SvePolyExp5:
#if FUXI_NOVA_ENABLE_SVE
            return run_flash_softmax_row_single_tile_sve_poly<5>(
                row,
                r,
                col_begin,
                col_end,
                score_row,
                scratch,
                timings);
#else
            throw std::logic_error("sve_poly_exp5 requires FUXI_NOVA_ENABLE_SVE=ON");
#endif
        case AttentionSoftmaxImpl::SvePolyExp7:
#if FUXI_NOVA_ENABLE_SVE
            return run_flash_softmax_row_single_tile_sve_poly<7>(
                row,
                r,
                col_begin,
                col_end,
                score_row,
                scratch,
                timings);
#else
            throw std::logic_error("sve_poly_exp7 requires FUXI_NOVA_ENABLE_SVE=ON");
#endif
        case AttentionSoftmaxImpl::SveFexpaExp2:
#if FUXI_NOVA_ENABLE_SVE
            return run_flash_softmax_row_single_tile_sve_fexpa_exp2(
                row,
                r,
                col_begin,
                col_end,
                score_row,
                scratch,
                timings);
#else
            throw std::logic_error("sve_fexpa_exp2 requires FUXI_NOVA_ENABLE_SVE=ON");
#endif
    }
    return false;
}

bool run_flash_softmax_rows_single_tile_nomask(
    AttentionSoftmaxImpl impl,
    int qb,
    AttentionCoreScratchView& scratch,
    AttentionWorkerTimings& timings) {
    bool any_probability = false;
    for (int r = 0; r < kFlashTileQ; ++r) {
        const int row = qb + r;
        if (row >= StaticConfig::kWindowTokens) {
            continue;
        }
        const std::uint16_t* score_row =
            scratch.s + static_cast<std::size_t>(r) * StaticConfig::kWindowTokensPadded;
        any_probability |= run_flash_softmax_row_single_tile(
            impl,
            row,
            r,
            0,
            StaticConfig::kWindowTokens,
            score_row,
            scratch,
            timings);
    }
    return any_probability;
}

bool run_flash_softmax_rows_single_tile_shifted_last_row(
    AttentionSoftmaxImpl impl,
    int qb,
    AttentionCoreScratchView& scratch,
    AttentionWorkerTimings& timings) {
    bool any_probability = false;
    for (int r = 0; r < kFlashTileQ; ++r) {
        const int row = qb + r;
        if (row >= StaticConfig::kWindowTokens) {
            continue;
        }

        int col_begin = 0;
        int col_end = 0;
        shifted_attention_col_range(row, true, col_begin, col_end);
        const std::uint16_t* score_row =
            scratch.s + static_cast<std::size_t>(r) * StaticConfig::kWindowTokensPadded;
        any_probability |= run_flash_softmax_row_single_tile(
            impl,
            row,
            r,
            col_begin,
            col_end,
            score_row,
            scratch,
            timings);
    }
    return any_probability;
}

void run_attention_slice_flash_single_kv_tile(
    const AttentionCoreSmeArgs& args,
    bool masked,
    const std::uint16_t* q,
    const std::uint16_t* k,
    const std::uint16_t* v,
    std::uint16_t* o,
    bool use_flash_kv_cache,
    AttentionCoreScratchView& scratch,
    AttentionWorkerTimings& timings) {
    constexpr int tile_cols = StaticConfig::kWindowTokensPadded;
    const bool detail_timing = args.detail_timing;
    const std::uint16_t zero = f32_to_bf16(0.0f);

    if (use_flash_kv_cache) {
        const auto kv_cache_begin = Clock::now();
        pack_flash_k_tile_to(k, 0, tile_cols, scratch, scratch.kt_packed);
        pack_flash_v_tile_to(v, 0, tile_cols, scratch.v_packed);
        const auto kv_cache_end = Clock::now();
        const double kv_cache_ms = elapsed_ms(kv_cache_begin, kv_cache_end);
        timings.input_pack_ms += kv_cache_ms;
        if (detail_timing) {
            timings.kv_pack_ms += kv_cache_ms;
        }
    }

    for (int qb = 0; qb < StaticConfig::kWindowTokensPadded; qb += kFlashTileQ) {
        ++timings.flash_q_tiles;
        ++timings.flash_kv_tiles;

        const auto q_pack_begin = Clock::now();
        pack_flash_q_tile(q, qb, scratch);
        const auto q_pack_end = Clock::now();
        const double q_pack_ms = elapsed_ms(q_pack_begin, q_pack_end);
        timings.input_pack_ms += q_pack_ms;
        if (detail_timing) {
            timings.q_pack_ms += q_pack_ms;
        }

        const std::uint16_t* k_tile_packed = scratch.kt_packed;
        const std::uint16_t* v_tile_packed = scratch.v_packed;
        if (!use_flash_kv_cache) {
            const auto kv_pack_begin = Clock::now();
            pack_flash_k_tile_to(k, 0, tile_cols, scratch, scratch.kt_packed);
            pack_flash_v_tile_to(v, 0, tile_cols, scratch.v_packed);
            const auto kv_pack_end = Clock::now();
            const double kv_pack_ms = elapsed_ms(kv_pack_begin, kv_pack_end);
            timings.input_pack_ms += kv_pack_ms;
            if (detail_timing) {
                timings.kv_pack_ms += kv_pack_ms;
            }
        }

        std::fill(
            scratch.flash_row_max,
            scratch.flash_row_max + kFlashTileQ,
            -std::numeric_limits<float>::infinity());
        std::fill(
            scratch.flash_row_sum,
            scratch.flash_row_sum + kFlashTileQ,
            0.0f);

        const auto qk_begin = Clock::now();
        kernels::sme::gemm_4za_packed(
            kFlashTileQ,
            tile_cols,
            StaticConfig::kHeadDim,
            scratch.q_packed,
            k_tile_packed,
            scratch.s,
            tile_cols);
        const auto qk_end = Clock::now();
        timings.qk_ms += elapsed_ms(qk_begin, qk_end);

        const auto softmax_begin = Clock::now();
        std::fill(
            scratch.p_packed,
            scratch.p_packed + static_cast<std::size_t>(kFlashTileQ) * tile_cols,
            zero);
        Clock::time_point p_zero_end = softmax_begin;
        if (detail_timing) {
            p_zero_end = Clock::now();
            timings.p_zero_ms += elapsed_ms(softmax_begin, p_zero_end);
        }

        const bool any_probability =
            masked ? run_flash_softmax_rows_single_tile_shifted_last_row(
                         args.softmax_impl,
                         qb,
                         scratch,
                         timings)
                   : run_flash_softmax_rows_single_tile_nomask(
                         args.softmax_impl,
                         qb,
                         scratch,
                         timings);
        const auto softmax_end = Clock::now();
        if (detail_timing) {
            timings.online_softmax_ms += elapsed_ms(p_zero_end, softmax_end);
        }
        timings.softmax_ms += elapsed_ms(softmax_begin, softmax_end);

        if (!any_probability) {
            ++timings.flash_skipped_pv_tiles;
            continue;
        }
        ++timings.flash_active_pv_tiles;

        const auto pv_begin = Clock::now();
        kernels::sme::gemm_4za_packed(
            kFlashTileQ,
            StaticConfig::kHeadDim,
            tile_cols,
            scratch.p_packed,
            v_tile_packed,
            scratch.o_partial,
            StaticConfig::kHeadDim);
        const auto pv_gemm_end = Clock::now();
        if (detail_timing) {
            timings.pv_gemm_ms += elapsed_ms(pv_begin, pv_gemm_end);
        }

        const auto accumulate_begin = pv_gemm_end;
        for (int r = 0; r < kFlashTileQ; ++r) {
            const int row = qb + r;
            if (row >= StaticConfig::kWindowTokens) {
                continue;
            }
            float* acc_row =
                scratch.flash_o_acc + static_cast<std::size_t>(r) * StaticConfig::kHeadDim;
            const std::uint16_t* partial_row =
                scratch.o_partial + static_cast<std::size_t>(r) * StaticConfig::kHeadDim;
            for (int dim = 0; dim < StaticConfig::kHeadDim; ++dim) {
                acc_row[dim] = bf16_to_f32(partial_row[dim]);
            }
        }
        const auto accumulate_end = Clock::now();
        if (detail_timing) {
            timings.pv_accumulate_ms += elapsed_ms(accumulate_begin, accumulate_end);
        }

        const auto finalize_begin = accumulate_end;
        for (int r = 0; r < kFlashTileQ; ++r) {
            const int row = qb + r;
            std::uint16_t* out_row =
                o + static_cast<std::size_t>(row) * StaticConfig::kHeadDim;
            if (row >= StaticConfig::kWindowTokens ||
                scratch.flash_row_sum[r] <= 0.0f ||
                !std::isfinite(scratch.flash_row_sum[r])) {
                std::fill(out_row, out_row + StaticConfig::kHeadDim, zero);
                continue;
            }

            const double inv_sum = 1.0 / static_cast<double>(scratch.flash_row_sum[r]);
            const float* acc_row =
                scratch.flash_o_acc + static_cast<std::size_t>(r) * StaticConfig::kHeadDim;
            for (int dim = 0; dim < StaticConfig::kHeadDim; ++dim) {
                out_row[dim] = f32_to_bf16(
                    static_cast<float>(static_cast<double>(acc_row[dim]) * inv_sum));
            }
        }
        const auto finalize_end = Clock::now();
        if (detail_timing) {
            timings.finalize_ms += elapsed_ms(finalize_begin, finalize_end);
        }
        timings.pv_ms += elapsed_ms(pv_begin, finalize_end);
    }
}

void run_attention_slice_flash(
    const AttentionCoreSmeArgs& args,
    bool masked,
    int window,
    int head,
    AttentionCoreScratchView& scratch,
    AttentionWorkerTimings& timings) {
    ++timings.slices;
    if (masked) {
        ++timings.masked_slices;
    }

    const std::uint16_t* q =
        args.q + attention_packed_index(window, head, 0, 0);
    const std::uint16_t* k =
        args.k + attention_packed_index(window, head, 0, 0);
    const std::uint16_t* v =
        args.v + attention_packed_index(window, head, 0, 0);
    std::uint16_t* o =
        args.output + attention_packed_index(window, head, 0, 0);
    const std::uint16_t zero = f32_to_bf16(0.0f);
    const bool detail_timing = args.detail_timing;
    if (args.softmax_impl != AttentionSoftmaxImpl::ProdDouble) {
#if !FUXI_NOVA_ENABLE_SVE
        throw std::logic_error(
            "SVE attention softmax requested but FUXI_NOVA_ENABLE_SVE=OFF");
#endif
    }

    if (masked) {
        for (int row = 0; row < StaticConfig::kWindowTokens; ++row) {
            int col_begin = 0;
            int col_end = 0;
            shifted_attention_col_range(row, true, col_begin, col_end);
            timings.softmax_diag.masked_skipped +=
                static_cast<std::uint64_t>(StaticConfig::kWindowTokens - (col_end - col_begin));
        }
    }

    const bool use_flash_kv_cache =
        !args.qkv_flash_packed && args.use_flash_kv_cache;
    const int flash_kv_tile = args.flash_kv_tile;

    if (!args.qkv_flash_packed &&
        flash_kv_tile == StaticConfig::kWindowTokensPadded) {
        run_attention_slice_flash_single_kv_tile(
            args,
            masked,
            q,
            k,
            v,
            o,
            use_flash_kv_cache,
            scratch,
            timings);
        return;
    }

    if (use_flash_kv_cache) {
        const auto kv_cache_begin = Clock::now();
        prepare_flash_kv_tile_cache(k, v, flash_kv_tile, scratch);
        const auto kv_cache_end = Clock::now();
        const double kv_cache_ms = elapsed_ms(kv_cache_begin, kv_cache_end);
        timings.input_pack_ms += kv_cache_ms;
        if (detail_timing) {
            timings.kv_pack_ms += kv_cache_ms;
        }
    }

    for (int qb = 0; qb < StaticConfig::kWindowTokensPadded; qb += kFlashTileQ) {
        ++timings.flash_q_tiles;
        const std::uint16_t* q_tile_packed = scratch.q_packed;
        if (args.qkv_flash_packed) {
            q_tile_packed =
                args.q + attention_flash_qk_packed_index(window, head, qb, 0);
        } else {
            const auto q_pack_begin = Clock::now();
            pack_flash_q_tile(q, qb, scratch);
            const auto q_pack_end = Clock::now();
            const double q_pack_ms = elapsed_ms(q_pack_begin, q_pack_end);
            timings.input_pack_ms += q_pack_ms;
            if (detail_timing) {
                timings.q_pack_ms += q_pack_ms;
            }
        }

        std::fill(
            scratch.flash_row_max,
            scratch.flash_row_max + kFlashTileQ,
            -std::numeric_limits<float>::infinity());
        std::fill(
            scratch.flash_row_sum,
            scratch.flash_row_sum + kFlashTileQ,
            0.0f);
        std::fill(
            scratch.flash_o_acc,
            scratch.flash_o_acc +
                static_cast<std::size_t>(kFlashTileQ) * StaticConfig::kHeadDim,
            0.0f);

        for (int kb = 0; kb < StaticConfig::kWindowTokensPadded; kb += flash_kv_tile) {
            const int tile_cols =
                std::min(flash_kv_tile, StaticConfig::kWindowTokensPadded - kb);
            ++timings.flash_kv_tiles;
            if (!flash_tile_has_valid_columns(qb, kb, tile_cols, masked)) {
                ++timings.flash_skipped_pv_tiles;
                continue;
            }

            const std::uint16_t* k_tile_packed = scratch.kt_packed;
            const std::uint16_t* v_tile_packed = scratch.v_packed;
            if (args.qkv_flash_packed) {
                k_tile_packed =
                    args.k + attention_flash_qk_packed_index(window, head, kb, 0);
                v_tile_packed =
                    args.v + attention_flash_v_packed_index(window, head, kb, 0);
            } else if (use_flash_kv_cache) {
                k_tile_packed =
                    scratch.kt_packed +
                    static_cast<std::size_t>(kb) * StaticConfig::kHeadDim;
                v_tile_packed =
                    scratch.v_packed +
                    static_cast<std::size_t>(kb) * StaticConfig::kHeadDim;
            } else {
                const auto kv_pack_begin = Clock::now();
                pack_flash_k_tile_to(k, kb, tile_cols, scratch, scratch.kt_packed);
                pack_flash_v_tile_to(v, kb, tile_cols, scratch.v_packed);
                const auto kv_pack_end = Clock::now();
                const double kv_pack_ms = elapsed_ms(kv_pack_begin, kv_pack_end);
                timings.input_pack_ms += kv_pack_ms;
                if (detail_timing) {
                    timings.kv_pack_ms += kv_pack_ms;
                }
            }

            const auto qk_begin = Clock::now();
            kernels::sme::gemm_4za_packed(
                kFlashTileQ,
                tile_cols,
                StaticConfig::kHeadDim,
                q_tile_packed,
                k_tile_packed,
                scratch.s,
                tile_cols);
            const auto qk_end = Clock::now();
            timings.qk_ms += elapsed_ms(qk_begin, qk_end);

            const auto softmax_begin = Clock::now();
            std::fill(
                scratch.p_packed,
                scratch.p_packed + static_cast<std::size_t>(kFlashTileQ) * tile_cols,
                zero);
            Clock::time_point p_zero_end = softmax_begin;
            if (detail_timing) {
                p_zero_end = Clock::now();
                timings.p_zero_ms += elapsed_ms(softmax_begin, p_zero_end);
            }
            bool any_probability = false;
            for (int r = 0; r < kFlashTileQ; ++r) {
                const int row = qb + r;
                if (row >= StaticConfig::kWindowTokens) {
                    continue;
                }

                int col_begin = 0;
                int col_end = 0;
                shifted_attention_col_range(row, masked, col_begin, col_end);
                const int tile_col_begin = std::max(col_begin, kb);
                const int tile_col_end = std::min(col_end, kb + tile_cols);
                if (tile_col_begin >= tile_col_end) {
                    continue;
                }

                const std::uint16_t* score_row =
                    scratch.s + static_cast<std::size_t>(r) * tile_cols;
                switch (args.softmax_impl) {
                    case AttentionSoftmaxImpl::ProdDouble:
                        any_probability |= run_flash_softmax_row_prod_double(
                            row,
                            r,
                            kb,
                            tile_col_begin,
                            tile_col_end,
                            score_row,
                            scratch,
                            timings);
                        break;
                    case AttentionSoftmaxImpl::SvePolyExp5:
#if FUXI_NOVA_ENABLE_SVE
                        any_probability |= run_flash_softmax_row_sve_poly<5>(
                            row,
                            r,
                            kb,
                            tile_col_begin,
                            tile_col_end,
                            score_row,
                            scratch,
                            timings);
                        break;
#else
                        throw std::logic_error("sve_poly_exp5 requires FUXI_NOVA_ENABLE_SVE=ON");
#endif
                    case AttentionSoftmaxImpl::SvePolyExp7:
#if FUXI_NOVA_ENABLE_SVE
                        any_probability |= run_flash_softmax_row_sve_poly<7>(
                            row,
                            r,
                            kb,
                            tile_col_begin,
                            tile_col_end,
                            score_row,
                            scratch,
                            timings);
                        break;
#else
                        throw std::logic_error("sve_poly_exp7 requires FUXI_NOVA_ENABLE_SVE=ON");
#endif
                    case AttentionSoftmaxImpl::SveFexpaExp2:
#if FUXI_NOVA_ENABLE_SVE
                        any_probability |= run_flash_softmax_row_sve_fexpa_exp2(
                            row,
                            r,
                            kb,
                            tile_col_begin,
                            tile_col_end,
                            score_row,
                            scratch,
                            timings);
                        break;
#else
                        throw std::logic_error("sve_fexpa_exp2 requires FUXI_NOVA_ENABLE_SVE=ON");
#endif
                }
            }
            const auto softmax_end = Clock::now();
            if (detail_timing) {
                timings.online_softmax_ms += elapsed_ms(p_zero_end, softmax_end);
            }
            timings.softmax_ms += elapsed_ms(softmax_begin, softmax_end);

            if (!any_probability) {
                ++timings.flash_skipped_pv_tiles;
                continue;
            }
            ++timings.flash_active_pv_tiles;

            const auto pv_begin = Clock::now();
            kernels::sme::gemm_4za_packed(
                kFlashTileQ,
                StaticConfig::kHeadDim,
                tile_cols,
                scratch.p_packed,
                v_tile_packed,
                scratch.o_partial,
                StaticConfig::kHeadDim);
            Clock::time_point pv_gemm_end = pv_begin;
            if (detail_timing) {
                pv_gemm_end = Clock::now();
                timings.pv_gemm_ms += elapsed_ms(pv_begin, pv_gemm_end);
            }

            for (int r = 0; r < kFlashTileQ; ++r) {
                const int row = qb + r;
                if (row >= StaticConfig::kWindowTokens) {
                    continue;
                }
                float* acc_row =
                    scratch.flash_o_acc + static_cast<std::size_t>(r) * StaticConfig::kHeadDim;
                const std::uint16_t* partial_row =
                    scratch.o_partial + static_cast<std::size_t>(r) * StaticConfig::kHeadDim;
                for (int dim = 0; dim < StaticConfig::kHeadDim; ++dim) {
                    acc_row[dim] += bf16_to_f32(partial_row[dim]);
                }
            }
            const auto pv_end = Clock::now();
            if (detail_timing) {
                timings.pv_accumulate_ms += elapsed_ms(pv_gemm_end, pv_end);
            }
            timings.pv_ms += elapsed_ms(pv_begin, pv_end);
        }

        const auto finalize_begin = Clock::now();
        for (int r = 0; r < kFlashTileQ; ++r) {
            const int row = qb + r;
            std::uint16_t* out_row =
                o + static_cast<std::size_t>(row) * StaticConfig::kHeadDim;
            if (row >= StaticConfig::kWindowTokens ||
                scratch.flash_row_sum[r] <= 0.0f ||
                !std::isfinite(scratch.flash_row_sum[r])) {
                std::fill(out_row, out_row + StaticConfig::kHeadDim, zero);
                continue;
            }

            const double inv_sum = 1.0 / static_cast<double>(scratch.flash_row_sum[r]);
            const float* acc_row =
                scratch.flash_o_acc + static_cast<std::size_t>(r) * StaticConfig::kHeadDim;
            for (int dim = 0; dim < StaticConfig::kHeadDim; ++dim) {
                out_row[dim] = f32_to_bf16(
                    static_cast<float>(static_cast<double>(acc_row[dim]) * inv_sum));
            }
        }
        const auto finalize_end = Clock::now();
        const double finalize_ms = elapsed_ms(finalize_begin, finalize_end);
        if (detail_timing) {
            timings.finalize_ms += finalize_ms;
        }
        timings.pv_ms += finalize_ms;
    }
}

AttentionCoreSmeTimings run_attention_core_flash(
    const AttentionCoreSmeArgs& args,
    ThreadTeam& team,
    AttentionCoreScratchView* scratch_by_thread) {
    validate_attention_core_args(args);
    validate_flash_attention_scratch_table(team, scratch_by_thread);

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
            const bool masked = args.odd_last_row_mask && is_last_latitude_window(window);
            run_attention_slice_flash(args, masked, window, head, scratch, local_timing);
        }
    });
    const auto wall_end = Clock::now();

    AttentionWorkerTimings sum;
    double softmax_min = std::numeric_limits<double>::infinity();
    double softmax_max = 0.0;
    for (const AttentionWorkerTimings& timing : worker_timings) {
        sum.input_pack_ms += timing.input_pack_ms;
        sum.q_pack_ms += timing.q_pack_ms;
        sum.kv_pack_ms += timing.kv_pack_ms;
        sum.qk_ms += timing.qk_ms;
        sum.p_zero_ms += timing.p_zero_ms;
        sum.online_softmax_ms += timing.online_softmax_ms;
        sum.softmax_ms += timing.softmax_ms;
        sum.p_pack_ms += timing.p_pack_ms;
        sum.pv_gemm_ms += timing.pv_gemm_ms;
        sum.pv_accumulate_ms += timing.pv_accumulate_ms;
        sum.finalize_ms += timing.finalize_ms;
        sum.pv_ms += timing.pv_ms;
        sum.slices += timing.slices;
        sum.masked_slices += timing.masked_slices;
        sum.flash_q_tiles += timing.flash_q_tiles;
        sum.flash_kv_tiles += timing.flash_kv_tiles;
        sum.flash_active_pv_tiles += timing.flash_active_pv_tiles;
        sum.flash_skipped_pv_tiles += timing.flash_skipped_pv_tiles;
        merge_softmax_diag(sum.softmax_diag, timing.softmax_diag);
        softmax_min = std::min(softmax_min, timing.softmax_ms);
        softmax_max = std::max(softmax_max, timing.softmax_ms);
    }

    AttentionCoreSmeTimings out;
    const double inv_threads = 1.0 / static_cast<double>(team.size());
    out.input_pack_thread_avg_ms = sum.input_pack_ms * inv_threads;
    out.q_pack_thread_avg_ms = sum.q_pack_ms * inv_threads;
    out.kv_pack_thread_avg_ms = sum.kv_pack_ms * inv_threads;
    out.qk_thread_avg_ms = sum.qk_ms * inv_threads;
    out.p_zero_thread_avg_ms = sum.p_zero_ms * inv_threads;
    out.online_softmax_thread_avg_ms = sum.online_softmax_ms * inv_threads;
    out.softmax_thread_avg_ms = sum.softmax_ms * inv_threads;
    out.softmax_thread_min_ms =
        softmax_min == std::numeric_limits<double>::infinity() ? 0.0 : softmax_min;
    out.softmax_thread_max_ms = softmax_max;
    out.p_pack_thread_avg_ms = sum.p_pack_ms * inv_threads;
    out.pv_gemm_thread_avg_ms = sum.pv_gemm_ms * inv_threads;
    out.pv_accumulate_thread_avg_ms = sum.pv_accumulate_ms * inv_threads;
    out.finalize_thread_avg_ms = sum.finalize_ms * inv_threads;
    out.pv_thread_avg_ms = sum.pv_ms * inv_threads;
    out.worker_thread_avg_total_ms =
        (sum.input_pack_ms + sum.qk_ms + sum.softmax_ms + sum.p_pack_ms + sum.pv_ms) *
        inv_threads;
    out.wall_ms = elapsed_ms(wall_begin, wall_end);
    out.masked_slices = sum.masked_slices;
    out.flash_q_tiles = sum.flash_q_tiles;
    out.flash_kv_tiles = sum.flash_kv_tiles;
    out.flash_active_pv_tiles = sum.flash_active_pv_tiles;
    out.flash_skipped_pv_tiles = sum.flash_skipped_pv_tiles;
    out.softmax_diag = sum.softmax_diag;
    return out;
}
#endif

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
    validate_sme_gemm_kblocked_range(
        m_begin,
        m_end,
        m_block,
        n,
        k,
        k_tile,
        a_rowmajor,
        lda,
        b_packed,
        c,
        ldc,
        scratch,
        c_accum);

    kernels::sme::gemm_4za_kblocked_accum_packed_b_range(
        m_begin,
        m_end,
        m_block,
        n,
        k,
        k_tile,
        a_rowmajor,
        lda,
        b_packed,
        c,
        ldc,
        scratch,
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
    if (m_block <= 0 || n <= 0 || k <= 0 || ldc < n) {
        throw std::invalid_argument("SME prepacked-A K-blocked GEMM shape is invalid");
    }
    if ((k % 2) != 0) {
        throw std::invalid_argument("SME prepacked-A K-blocked GEMM shape is not supported");
    }
    if (k_tile <= 0 || k_tile > k || (k_tile % 2) != 0) {
        throw std::invalid_argument("SME prepacked-A K-blocked GEMM k_tile is invalid");
    }
    if (a_packed == nullptr || b_packed == nullptr || c == nullptr || c_accum == nullptr) {
        throw std::invalid_argument("SME prepacked-A K-blocked GEMM contains null buffer");
    }
    kernels::sme::gemm_4za_prepacked_a_kblocked_accum_packed_b(
        m_block,
        n,
        k,
        k_tile,
        a_packed,
        b_packed,
        c,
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
    if (m_block <= 0 || n <= 0 || k <= 0 || ldc < n || block_count <= 0) {
        throw std::invalid_argument("SME prepacked-A group K-blocked GEMM shape is invalid");
    }
    if ((k % 2) != 0) {
        throw std::invalid_argument("SME prepacked-A group K-blocked GEMM shape is not supported");
    }
    if (k_tile <= 0 || k_tile > k || (k_tile % 2) != 0) {
        throw std::invalid_argument("SME prepacked-A group K-blocked GEMM k_tile is invalid");
    }
    if (a_packed_group == nullptr || b_packed == nullptr || c == nullptr || c_accum == nullptr) {
        throw std::invalid_argument("SME prepacked-A group K-blocked GEMM contains null buffer");
    }
    kernels::sme::gemm_4za_prepacked_a_kblocked_accum_packed_b_group(
        m_block,
        n,
        k,
        k_tile,
        block_count,
        a_packed_group,
        b_packed,
        c,
        ldc,
        c_accum);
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
    if (args.use_im2col_pack_fusion) {
        throw std::invalid_argument("range patch embed API does not support im2col/A-pack fusion");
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
    std::uint16_t* const* scratch_by_thread,
    float* const* accum_by_thread) {
    validate_patch_embed_args(args, 0, StaticConfig::kTokens);
    validate_scratch_table(team, scratch_by_thread);
    if (args.use_kblocked_gemm) {
        validate_scratch_table(team, accum_by_thread);
    }

    PatchEmbedSmeTimings timings;

    const int m_blocks = StaticConfig::kTokens / args.m_block;
    if (args.use_im2col_pack_fusion) {
        std::vector<double> pack_ms(static_cast<std::size_t>(team.size()), 0.0);
        std::vector<double> gemm_ms(static_cast<std::size_t>(team.size()), 0.0);
        const int group_blocks = std::max(1, args.im2col_pack_group_blocks);
        const std::size_t a_pack_block_elems =
            static_cast<std::size_t>(args.m_block) * args.im2col_shape.k_padded;

        team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
            double local_pack_ms = 0.0;
            double local_gemm_ms = 0.0;
            for (int group_begin = block_begin;
                 group_begin < block_end;
                 group_begin += group_blocks) {
                const int actual_group_blocks =
                    std::min(group_blocks, block_end - group_begin);

                const auto pack_begin = Clock::now();
                for (int local_block = 0; local_block < actual_group_blocks; ++local_block) {
                    const int block = group_begin + local_block;
                    const int row_begin = block * args.m_block;
                    build_patch_im2col_a_packed_from_dida_direct_bf16_block(
                        args.dida_input,
                        *args.forcing,
                        args.buffers,
                        args.im2col_shape,
                        row_begin,
                        args.m_block,
                        scratch_by_thread[tid] +
                            static_cast<std::size_t>(local_block) * a_pack_block_elems);
                }
                local_pack_ms += elapsed_ms(pack_begin, Clock::now());

                const int group_row_begin = group_begin * args.m_block;
                const auto gemm_tile_begin = Clock::now();
                gemm_4za_prepacked_a_kblocked_accum_packed_b_group(
                    args.m_block,
                    args.hidden,
                    args.im2col_shape.k_padded,
                    args.k_tile,
                    actual_group_blocks,
                    scratch_by_thread[tid],
                    args.weight_packed,
                    args.gemm + static_cast<std::size_t>(group_row_begin) * args.hidden,
                    args.hidden,
                    accum_by_thread[tid]);
                local_gemm_ms += elapsed_ms(gemm_tile_begin, Clock::now());
            }
            pack_ms[static_cast<std::size_t>(tid)] = local_pack_ms;
            gemm_ms[static_cast<std::size_t>(tid)] = local_gemm_ms;
        });

        timings.im2col_ms = *std::max_element(pack_ms.begin(), pack_ms.end());
        timings.gemm_ms = *std::max_element(gemm_ms.begin(), gemm_ms.end());
    } else {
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

        const auto gemm_begin = Clock::now();
        team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
            if (args.use_kblocked_gemm) {
                gemm_4za_kblocked_accum_packed_b_range(
                    block_begin * args.m_block,
                    block_end * args.m_block,
                    args.m_block,
                    args.hidden,
                    args.im2col_shape.k_padded,
                    args.k_tile,
                    args.im2col,
                    args.im2col_shape.k_padded,
                    args.weight_packed,
                    args.gemm,
                    args.hidden,
                    scratch_by_thread[tid],
                    accum_by_thread[tid]);
            } else {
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
            }
        });
        timings.gemm_ms = elapsed_ms(gemm_begin, Clock::now());
    }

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
    validate_ffn_tile_scratch_table(team, args);
    validate_ffn_fused_scratch_table(team, args);

    FfnSmeTimings timings;
    const int m_blocks = args.rows / args.m_block;
    const auto total_begin = Clock::now();

    if (args.fused) {
        team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
            const FfnFusedScratchView scratch = args.fused_scratch_by_thread[tid];
            kernels::sme::ffn_fused4za_gate_a_pack_range(
                block_begin * args.m_block,
                block_end * args.m_block,
                args.m_block,
                args.hidden,
                args.ffn_hidden,
                args.fused_k_tile,
                args.input,
                args.hidden,
                args.w1_packed,
                args.w3_packed,
                args.w2_packed,
                args.output,
                args.hidden,
                scratch_by_thread[tid],
                scratch.w1_colmajor,
                scratch.gate_a_packed,
                scratch.c_accum,
                args.residual_fusion ? args.residual : nullptr,
                args.residual_fusion ? args.residual_gate : nullptr);
        });
        timings.total_ms = elapsed_ms(total_begin, Clock::now());
        return timings;
    }

    if (args.tiled) {
        const int tile_rows = args.tile_rows > 0 ? args.tile_rows : args.m_block;
        const int w2_tile_rows =
            args.w2_tile_rows > 0 ? args.w2_tile_rows : tile_rows;
        const int tile_blocks = tile_rows / args.m_block;
        std::vector<FfnWorkerTimings> worker_timings(static_cast<std::size_t>(team.size()));

        team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
            FfnWorkerTimings local;
            FfnTileScratchView scratch = args.tile_scratch_by_thread[tid];
            for (int block = block_begin; block < block_end; block += tile_blocks) {
                const int current_blocks = std::min(tile_blocks, block_end - block);
                const int current_rows = current_blocks * args.m_block;
                const int row_begin = block * args.m_block;
                const std::uint16_t* input_tile =
                    args.input + static_cast<std::size_t>(row_begin) * args.hidden;
                std::uint16_t* output_tile =
                    args.output + static_cast<std::size_t>(row_begin) * args.hidden;

                const auto w1_begin = Clock::now();
                gemm_4za_scratch_packed_b_range(
                    0,
                    current_rows,
                    args.m_block,
                    args.ffn_hidden,
                    args.hidden,
                    input_tile,
                    args.hidden,
                    args.w1_packed,
                    scratch.w1_gate,
                    args.ffn_hidden,
                    scratch_by_thread[tid]);
                local.w1_ms += elapsed_ms(w1_begin, Clock::now());

                const auto w3_begin = Clock::now();
                gemm_4za_scratch_packed_b_range(
                    0,
                    current_rows,
                    args.m_block,
                    args.ffn_hidden,
                    args.hidden,
                    input_tile,
                    args.hidden,
                    args.w3_packed,
                    scratch.w3_out,
                    args.ffn_hidden,
                    scratch_by_thread[tid]);
                local.w3_ms += elapsed_ms(w3_begin, Clock::now());

                if (args.gate_pack_fusion) {
                    for (int row0 = 0; row0 < current_rows; row0 += args.m_block) {
                        const auto gate_begin = Clock::now();
                        silu_gate_pack_a_2way_bf16(
                            scratch.w1_gate + static_cast<std::size_t>(row0) * args.ffn_hidden,
                            scratch.w3_out + static_cast<std::size_t>(row0) * args.ffn_hidden,
                            scratch_by_thread[tid],
                            args.m_block,
                            args.ffn_hidden,
                            args.gate_impl);
                        local.gate_ms += elapsed_ms(gate_begin, Clock::now());

                        const auto w2_begin = Clock::now();
                        kernels::sme::gemm_4za_packed(
                            args.m_block,
                            args.hidden,
                            args.ffn_hidden,
                            scratch_by_thread[tid],
                            args.w2_packed,
                            output_tile + static_cast<std::size_t>(row0) * args.hidden,
                            args.hidden);
                        local.w2_ms += elapsed_ms(w2_begin, Clock::now());
                    }
                } else {
                    const auto gate_begin = Clock::now();
                    silu_gate_tile_inplace_bf16(
                        scratch.w1_gate,
                        scratch.w3_out,
                        static_cast<std::size_t>(current_rows) * args.ffn_hidden,
                        args.gate_impl);
                    local.gate_ms += elapsed_ms(gate_begin, Clock::now());

                    for (int row0 = 0; row0 < current_rows; row0 += w2_tile_rows) {
                        const int rows_this_w2 = std::min(w2_tile_rows, current_rows - row0);
                        const auto w2_begin = Clock::now();
                        gemm_4za_scratch_packed_b_range(
                            0,
                            rows_this_w2,
                            args.m_block,
                            args.hidden,
                            args.ffn_hidden,
                            scratch.w1_gate + static_cast<std::size_t>(row0) * args.ffn_hidden,
                            args.ffn_hidden,
                            args.w2_packed,
                            output_tile + static_cast<std::size_t>(row0) * args.hidden,
                            args.hidden,
                            scratch_by_thread[tid]);
                        local.w2_ms += elapsed_ms(w2_begin, Clock::now());
                    }
                }
            }
            worker_timings[static_cast<std::size_t>(tid)] = local;
        });

        for (const FfnWorkerTimings& local : worker_timings) {
            timings.w1_ms = std::max(timings.w1_ms, local.w1_ms);
            timings.w3_ms = std::max(timings.w3_ms, local.w3_ms);
            timings.gate_ms = std::max(timings.gate_ms, local.gate_ms);
            timings.w2_ms = std::max(timings.w2_ms, local.w2_ms);
        }
        timings.total_ms = elapsed_ms(total_begin, Clock::now());
        return timings;
    }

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

    timings.gate_ms = run_silu_gate_inplace_bf16_impl(
        args.w1_gate,
        args.w3_out,
        static_cast<std::size_t>(args.rows) * args.ffn_hidden,
        args.gate_impl,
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
    if (args.use_flash_attention) {
#if FUXI_NOVA_ENABLE_FLASH_ATTENTION
        return run_attention_core_flash(args, team, scratch_by_thread);
#else
        throw std::logic_error(
            "FlashAttention core requested but FUXI_NOVA_ENABLE_FLASH_ATTENTION=OFF");
#endif
    }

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
    validate_attention_pipeline_scratch_table(team, scratch_by_thread, args.use_flash_attention);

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

    const bool use_flash_qkv_prepack =
        args.use_flash_attention && args.use_flash_qkv_prepack;

    if (use_flash_qkv_prepack) {
        timings.rope_pack_ms = direct_rope_pack_from_fused_scalar_flash(
            RopePackArgs{
                args.fused_qkv,
                args.packed_qkv,
                args.cos_values,
                args.sin_values,
                {},
            },
            team,
            rope_scratch.data());
    } else {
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
    }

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
            args.use_flash_attention,
            use_flash_qkv_prepack,
            args.use_flash_kv_cache,
            args.attention_core_detail_timing,
            args.attention_softmax_impl,
            args.flash_kv_tile,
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
    validate_attention_pipeline_scratch_table(
        team,
        attention_scratch_by_thread,
        args.use_flash_attention);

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
            args.use_flash_attention,
            args.use_flash_qkv_prepack,
            args.use_flash_kv_cache,
            args.attention_core_detail_timing,
            args.attention_softmax_impl,
            args.flash_kv_tile,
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

    timings.residual1_ms = run_residual_gate_bf16_selected(
        ResidualGateArgs{
            args.input,
            attention_branch,
            args.gate1,
            workspace.after_attention,
            args.rows,
            StaticConfig::kHidden,
        },
        team,
        args.small_op_sve);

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

    const bool fuse_residual2 = args.ffn_residual2_fusion && args.ffn_fused;
    timings.ffn = run_ffn_token_flow(
        FfnSmeArgs{
            workspace.norm2_out,
            args.w1_packed,
            args.w3_packed,
            args.w2_packed,
            workspace.w1_gate,
            workspace.w3_out,
            fuse_residual2 ? args.output : workspace.ffn_output,
            args.rows,
            args.m_block,
            StaticConfig::kHidden,
            StaticConfig::kFfnHidden,
            args.ffn_tiled,
            args.ffn_tile_rows,
            args.ffn_w2_tile_rows,
            args.ffn_tile_scratch_by_thread,
            args.ffn_gate_pack_fusion,
            args.ffn_gate_impl,
            args.ffn_fused,
            args.ffn_fused_k_tile,
            args.ffn_fused_scratch_by_thread,
            fuse_residual2 ? workspace.after_attention : nullptr,
            fuse_residual2 ? args.gate2 : nullptr,
            fuse_residual2,
        },
        team,
        gemm_scratch_by_thread);

    if (fuse_residual2) {
        timings.residual2_ms = 0.0;
    } else {
        timings.residual2_ms = run_residual_gate_bf16_selected(
            ResidualGateArgs{
                workspace.after_attention,
                workspace.ffn_output,
                args.gate2,
                args.output,
                args.rows,
                StaticConfig::kHidden,
            },
            team,
            args.small_op_sve);
    }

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
            args.ffn_tiled,
            args.ffn_tile_rows,
            args.ffn_w2_tile_rows,
            args.ffn_tile_scratch_by_thread,
            args.use_flash_attention,
            args.use_flash_qkv_prepack,
            args.use_flash_kv_cache,
            args.attention_core_detail_timing,
            args.ffn_gate_pack_fusion,
            args.attention_softmax_impl,
            args.ffn_gate_impl,
            args.ffn_fused,
            args.ffn_fused_k_tile,
            args.ffn_fused_scratch_by_thread,
            args.flash_kv_tile,
            args.small_op_sve,
            args.ffn_residual2_fusion,
        });
    validate_scratch_table(team, gemm_scratch_by_thread);
    validate_attention_pipeline_scratch_table(
        team,
        attention_scratch_by_thread,
        args.use_flash_attention);

    SwinBlockChainSmeTimings timings;
    const auto total_begin = Clock::now();
    std::unique_ptr<FfnWeightAsyncPrefetcher> async_prefetcher;
    if (args.ffn_weight_prefetch_async) {
        async_prefetcher = std::make_unique<FfnWeightAsyncPrefetcher>();
    }
    auto stage_view_for_block = [&](int block) -> const FfnWeightStageView& {
        return (args.ffn_weight_prefetch && (block % 2) != 0)
                   ? args.ffn_weight_stage_next
                   : args.ffn_weight_stage;
    };
    auto attention_stage_view_for_block = [&](int block) -> const AttentionWeightStageView& {
        return (args.ffn_weight_prefetch && (block % 2) != 0)
                   ? args.attention_weight_stage_next
                   : args.attention_weight_stage;
    };
    auto submit_prefetch = [&](int block) {
        const auto submit_begin = Clock::now();
        double submit_ms = 0.0;
        if (async_prefetcher != nullptr) {
            submit_ms = async_prefetcher->submit(args.blocks[block], stage_view_for_block(block));
        } else {
            copy_ffn_packed_weights_to_stage(args.blocks[block], stage_view_for_block(block));
            submit_ms = elapsed_ms(submit_begin, Clock::now());
            timings.ffn_weight_prefetch_sync_copy_ms += submit_ms;
        }
        timings.ffn_weight_prefetch_submit_ms += submit_ms;
        timings.ffn_weight_stage_ms += submit_ms;
    };
    auto wait_prefetch = [&]() {
        if (async_prefetcher != nullptr) {
            const FfnWeightAsyncWaitResult result = async_prefetcher->wait();
            timings.ffn_weight_prefetch_wait_ms += result.wait_ms;
            timings.ffn_weight_prefetch_async_copy_ms += result.copy_ms;
            timings.ffn_weight_stage_ms += result.wait_ms;
        } else {
            const auto wait_begin = Clock::now();
            timings.ffn_weight_prefetch_wait_ms += elapsed_ms(wait_begin, Clock::now());
        }
    };

    if (args.ffn_weight_prefetch) {
        submit_prefetch(0);
    }

    for (int block = 0; block < args.block_count; ++block) {
        const bool shifted = (block % 2) == 1;
        if (args.ffn_weight_prefetch) {
            wait_prefetch();
        }
        if (args.progress_callback != nullptr) {
            args.progress_callback(block, shifted, nullptr, args.progress_user);
        }
        if (args.ffn_weight_prefetch && block + 1 < args.block_count) {
            submit_prefetch(block + 1);
        }

        const SwinBlockParameterView& view = args.blocks[block];
        const std::uint16_t* qkv_weight_packed = view.qkv_weight_packed;
        const std::uint16_t* wo_weight_packed = view.wo_weight_packed;
        if (args.attention_weight_hbm_stage) {
            const auto stage_begin = Clock::now();
            const AttentionWeightStageView& staged = attention_stage_view_for_block(block);
            copy_attention_packed_weights_to_stage(view, staged);
            timings.attention_weight_stage_ms += elapsed_ms(stage_begin, Clock::now());
            qkv_weight_packed = staged.qkv_weight_packed;
            wo_weight_packed = staged.wo_weight_packed;
        }

        const std::uint16_t* w1_packed = view.w1_packed;
        const std::uint16_t* w3_packed = view.w3_packed;
        const std::uint16_t* w2_packed = view.w2_packed;
        if (args.ffn_weight_prefetch) {
            const FfnWeightStageView& staged = stage_view_for_block(block);
            w1_packed = staged.w1_packed;
            w3_packed = staged.w3_packed;
            w2_packed = staged.w2_packed;
        } else if (args.ffn_weight_hbm_stage) {
            const auto stage_begin = Clock::now();
            copy_ffn_packed_weights_to_stage(view, args.ffn_weight_stage);
            timings.ffn_weight_stage_ms += elapsed_ms(stage_begin, Clock::now());
            w1_packed = args.ffn_weight_stage.w1_packed;
            w3_packed = args.ffn_weight_stage.w3_packed;
            w2_packed = args.ffn_weight_stage.w2_packed;
        }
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
                qkv_weight_packed,
                wo_weight_packed,
                w1_packed,
                w3_packed,
                w2_packed,
                args.cos_values,
                args.sin_values,
                args.shifted_last_row_mask,
                args.workspace,
                shifted,
                args.rows,
                args.windows,
                args.m_block,
                args.measure_projection_pack_only,
                args.ffn_tiled,
                args.ffn_tile_rows,
                args.ffn_w2_tile_rows,
                args.ffn_tile_scratch_by_thread,
                args.use_flash_attention,
                args.use_flash_qkv_prepack,
                args.use_flash_kv_cache,
                args.attention_core_detail_timing,
                args.ffn_gate_pack_fusion,
                args.attention_softmax_impl,
                args.ffn_gate_impl,
                args.ffn_fused,
                args.ffn_fused_k_tile,
                args.ffn_fused_scratch_by_thread,
                args.flash_kv_tile,
                args.small_op_sve,
                args.ffn_residual2_fusion,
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

DecoderOneStepSmeTimings run_decoder_one_step_dida_direct(
    DecoderOneStepSmeRuntime& runtime,
    ConstF32NchwView dida_input,
    ForcingState& forcing,
    Timestamp timestamp,
    F32NchwView dida_output,
    const RunOptions& options) {
    validate_dida_input(dida_input);
    validate_forcing_state(forcing);
    validate_dida_output(dida_output);
    validate_decoder_one_step_runtime(runtime);
    if (options.postprocess != "scalar") {
        throw std::invalid_argument("DecoderOneStepSmeRuntime currently supports scalar postprocess only");
    }
    if (options.m_block != runtime.m_block) {
        throw std::invalid_argument("RunOptions::m_block must match DecoderOneStepSmeRuntime::m_block");
    }

    const DecoderOneStepSmeWeights& weights = *runtime.weights;
    DecoderOneStepSmeWorkspace& workspace = runtime.workspace;
    ThreadTeam& team = *runtime.team;

    DecoderOneStepSmeTimings timings;
    const auto total_begin = Clock::now();

    auto report_progress = [&](const char* stage, double stage_ms) {
        if (runtime.decoder_progress_callback != nullptr) {
            runtime.decoder_progress_callback(stage, stage_ms, runtime.progress_user);
        }
    };

    report_progress("timestep_begin", -1.0);
    timings.timestep_embed_ms = generate_timestep_embed(
        timestamp,
        weights.timestep,
        workspace.timestep,
        workspace.embed,
        team);
    report_progress("timestep_done", timings.timestep_embed_ms);

    report_progress("block_adaln_begin", -1.0);
    timings.block_adaln_modulation_ms = generate_block_adaln_modulations_bf16(
        BlockAdalnModulationArgs{
            workspace.embed,
            weights.block_adaln_weights,
            weights.block_adaln_biases,
            weights.block_adaln_modulations,
            weights.block_count,
            workspace.block_adaln_silu,
        },
        team);
    report_progress("block_adaln_done", timings.block_adaln_modulation_ms);

    report_progress("patch_embed_begin", -1.0);
    timings.patch = run_patch_embed_from_dida_direct(
        PatchEmbedSmeArgs{
            dida_input,
            &forcing,
            weights.model_buffers,
            weights.patch_im2col_shape,
            weights.patch_weight_packed,
            weights.patch_bias,
            weights.patch_norm_weight,
            workspace.patch_im2col,
            workspace.patch_gemm,
            workspace.patch_middle,
            workspace.h0,
            runtime.m_block,
            StaticConfig::kHidden,
            runtime.use_patch_gemm_kblocked,
            runtime.patch_gemm_k_tile,
            runtime.use_patch_im2col_pack_fusion,
            runtime.patch_im2col_pack_group_blocks,
        },
        team,
        workspace.gemm_scratch_by_thread,
        workspace.patch_gemm_accum_by_thread);
    report_progress("patch_embed_done", timings.patch.total_ms());

    report_progress("const_embed_begin", -1.0);
    timings.const_embed = run_conv_embed_from_nchw(
        ConvEmbedSmeArgs{
            weights.const_input,
            weights.const_im2col_shape,
            weights.const_weight_packed,
            weights.const_bias,
            weights.const_norm_weight,
            workspace.const_im2col,
            workspace.const_gemm,
            workspace.const_middle,
            workspace.const_embed,
            runtime.m_block,
            StaticConfig::kHidden,
        },
        team,
        workspace.gemm_scratch_by_thread);
    report_progress("const_embed_done", timings.const_embed.total_ms());

    report_progress("h0_plus_const_begin", -1.0);
    timings.h0_plus_const_ms = add_hidden_bf16(
        workspace.h0,
        workspace.const_embed,
        workspace.h_start,
        team);
    report_progress("h0_plus_const_done", timings.h0_plus_const_ms);

    report_progress("token_to_window_begin", -1.0);
    timings.token_to_window_ms = hidden_token_major_to_window_major_bf16(
        workspace.h_start,
        workspace.block_hidden,
        team);
    report_progress("token_to_window_done", timings.token_to_window_ms);

    report_progress("block_chain_begin", -1.0);
    timings.block_chain = run_swin_block_chain_window_major(
        SwinBlockChainSmeArgs{
            workspace.block_hidden,
            weights.blocks,
            weights.block_count,
            weights.cos_values,
            weights.sin_values,
            weights.shifted_last_row_mask,
            workspace.block,
            workspace.block_timings,
            StaticConfig::kTokens,
            StaticConfig::kWindows,
            runtime.m_block,
            runtime.measure_projection_pack_only,
            runtime.progress_callback,
            runtime.progress_user,
            runtime.use_tiled_ffn,
            runtime.ffn_tile_rows,
            runtime.ffn_w2_tile_rows,
            workspace.ffn_tile_scratch_by_thread,
            runtime.use_flash_attention,
            runtime.use_flash_qkv_prepack,
            runtime.use_flash_kv_cache,
            runtime.use_attention_core_detail_timing,
            runtime.use_ffn_gate_pack_fusion,
            runtime.ffn_gate_impl,
            runtime.use_ffn_weight_hbm_stage,
            workspace.ffn_weight_stage,
            runtime.use_ffn_weight_prefetch,
            runtime.use_ffn_weight_prefetch_async,
            workspace.ffn_weight_stage_next,
            runtime.use_attention_weight_hbm_stage,
            workspace.attention_weight_stage,
            workspace.attention_weight_stage_next,
            runtime.attention_softmax_impl,
            runtime.use_fused_ffn,
            runtime.ffn_fused_k_tile,
            workspace.ffn_fused_scratch_by_thread,
            runtime.flash_kv_tile,
            runtime.use_small_op_sve,
            runtime.use_ffn_residual2_fusion,
        },
        team,
        workspace.gemm_scratch_by_thread,
        workspace.attention_scratch_by_thread);
    report_progress("block_chain_done", timings.block_chain.total_ms);

    report_progress("window_to_token_begin", -1.0);
    timings.window_to_token_ms = hidden_window_major_to_token_major_bf16(
        workspace.block_hidden,
        workspace.final_block_token_major,
        team);
    report_progress("window_to_token_done", timings.window_to_token_ms);

    report_progress("final_adaln_begin", -1.0);
    timings.final_adaln = run_final_adaln_residual_bf16(
        FinalAdalnResidualArgs{
            workspace.embed,
            workspace.final_block_token_major,
            workspace.h0,
            weights.final_adaln_weight,
            weights.final_adaln_bias,
            workspace.final_h,
            workspace.final_modulation,
            workspace.final_silu,
        },
        team);
    report_progress("final_adaln_done", timings.final_adaln.total_ms);

    report_progress("upper_deconv_begin", -1.0);
    timings.upper_deconv = run_deconv_subset_to_dida(
        DeconvDidaSmeArgs{
            workspace.final_h,
            weights.upper_deconv_weight_packed,
            weights.upper_deconv_bias,
            workspace.upper_deconv_gemm,
            dida_output.data,
            weights.upper_selected_local_channels,
            weights.upper_dida_channels,
            weights.upper_selected_count,
            weights.upper_fuxi_channel_offset,
            weights.model_buffers.mean85,
            weights.model_buffers.std85,
            runtime.m_block,
            StaticConfig::kHidden,
        },
        team,
        workspace.gemm_scratch_by_thread);
    report_progress("upper_deconv_done", timings.upper_deconv.total_ms());

    report_progress("lower_deconv_begin", -1.0);
    timings.lower_deconv = run_deconv_subset_to_dida(
        DeconvDidaSmeArgs{
            workspace.final_h,
            weights.lower_deconv_weight_packed,
            weights.lower_deconv_bias,
            workspace.lower_deconv_gemm,
            dida_output.data,
            weights.lower_selected_local_channels,
            weights.lower_dida_channels,
            weights.lower_selected_count,
            weights.lower_fuxi_channel_offset,
            weights.model_buffers.mean85,
            weights.model_buffers.std85,
            runtime.m_block,
            StaticConfig::kHidden,
        },
        team,
        workspace.gemm_scratch_by_thread);
    report_progress("lower_deconv_done", timings.lower_deconv.total_ms());

    timings.total_ms = elapsed_ms(total_begin, Clock::now());
    report_progress("decoder_done", timings.total_ms);
    runtime.last_timings = timings;
    return timings;
}

RunSummary decoder_one_step_sme_executor(
    void* runtime_ptr,
    const RunOptions& options,
    ConstF32NchwView dida_input,
    ForcingState& forcing,
    Timestamp timestamp,
    F32NchwView dida_output) {
    if (runtime_ptr == nullptr) {
        throw std::invalid_argument("decoder one-step SME executor received null runtime");
    }
    DecoderOneStepSmeRuntime& runtime =
        *static_cast<DecoderOneStepSmeRuntime*>(runtime_ptr);
    if (options.update_forcing_after_run && !runtime.can_update_forcing) {
        throw std::logic_error(
            "DIDA-direct one-step runtime cannot update forcing from DIDA70 output yet. "
            "Disable RunOptions::update_forcing_after_run for single-step bench, or use a "
            "future Fuxi85-output runtime for multi-step rollout.");
    }

    const DecoderOneStepSmeTimings timings = run_decoder_one_step_dida_direct(
        runtime,
        dida_input,
        forcing,
        timestamp,
        dida_output,
        options);

    RunSummary summary;
    summary.executed_model = true;
    summary.forcing_updated = false;
    summary.wall_ms = timings.total_ms;
    return summary;
}

void bind_decoder_one_step_sme_runtime(
    FuxiNovaModel& model,
    DecoderOneStepSmeRuntime& runtime) {
    model.bind_runtime(&runtime, decoder_one_step_sme_executor);
}

}  // namespace fuxi_nova::model::sme
