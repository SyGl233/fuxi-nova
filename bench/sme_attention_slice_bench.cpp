#include "fuxi_nova/static_config.h"

#if FUXI_NOVA_ENABLE_SME
#include "fuxi_nova/kernels/sme_kernel.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

#if defined(__GNUC__) || defined(__clang__)
#define FUXI_NOVA_NOINLINE __attribute__((noinline))
#else
#define FUXI_NOVA_NOINLINE
#endif

constexpr int kValidTokens = fuxi_nova::StaticConfig::kWindowTokens;
constexpr int kPaddedTokens = fuxi_nova::StaticConfig::kWindowTokensPadded;
constexpr int kHeadDim = fuxi_nova::StaticConfig::kHeadDim;
constexpr float kAttentionScale = 1.0f / 8.0f;
volatile double g_benchmark_sink = 0.0;

struct CheckStats {
    float max_abs = 0.0f;
    float max_rel_pct = 0.0f;
    float rmse = 0.0f;
    int bad_1pct = 0;
    int bad_5pct = 0;
    int nonfinite = 0;
};

struct ReferenceOutputs {
    std::vector<std::uint16_t> s;
    std::vector<std::uint16_t> p;
    std::vector<std::uint16_t> o;
};

struct VariantConfig {
    const char* name = "nomask_even";
    const float* mask = nullptr;
};

struct AttentionBuffers {
    std::vector<std::uint16_t> q;
    std::vector<std::uint16_t> kt;
    std::vector<std::uint16_t> v;
    std::vector<std::uint16_t> q_packed;
    std::vector<std::uint16_t> kt_packed;
    std::vector<std::uint16_t> v_packed;
    std::vector<std::uint16_t> s;
    std::vector<std::uint16_t> p;
    std::vector<std::uint16_t> p_packed;
    std::vector<std::uint16_t> o;
    std::vector<float> softmax_scratch;
};

struct Timings {
    double qk_ms = 0.0;
    double softmax_ms = 0.0;
    double p_pack_ms = 0.0;
    double pv_ms = 0.0;
    double total_ms = 0.0;
};

std::uint16_t f32_to_bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t lsb = (bits >> 16) & 1U;
    const std::uint32_t rounding_bias = 0x7FFFU + lsb;
    return static_cast<std::uint16_t>((bits + rounding_bias) >> 16);
}

float bf16_to_f32(std::uint16_t value) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

FUXI_NOVA_NOINLINE double sparse_checksum_bf16(const std::uint16_t* data, std::size_t count) {
    double sum = 0.0;
    const std::size_t step = std::max<std::size_t>(1, count / 1024);
    for (std::size_t i = 0; i < count; i += step) {
        sum += bf16_to_f32(data[i]);
    }
    return sum;
}

FUXI_NOVA_NOINLINE void consume_for_benchmark(const std::vector<std::uint16_t>& data) {
    g_benchmark_sink += sparse_checksum_bf16(data.data(), data.size());
}

void fill_random_bf16(std::vector<std::uint16_t>& data, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (auto& value : data) {
        value = f32_to_bf16(dist(rng));
    }
}

void initialize_inputs(AttentionBuffers& b) {
    b.q.resize(static_cast<std::size_t>(kPaddedTokens) * kHeadDim);
    b.kt.resize(static_cast<std::size_t>(kHeadDim) * kPaddedTokens);
    b.v.resize(static_cast<std::size_t>(kPaddedTokens) * kHeadDim);

    fill_random_bf16(b.q, 101);
    fill_random_bf16(b.kt, 211);
    fill_random_bf16(b.v, 307);

    const std::uint16_t zero = f32_to_bf16(0.0f);
    for (int row = kValidTokens; row < kPaddedTokens; ++row) {
        std::fill(b.q.begin() + static_cast<std::size_t>(row) * kHeadDim,
                  b.q.begin() + static_cast<std::size_t>(row + 1) * kHeadDim,
                  zero);
        std::fill(b.v.begin() + static_cast<std::size_t>(row) * kHeadDim,
                  b.v.begin() + static_cast<std::size_t>(row + 1) * kHeadDim,
                  zero);
    }
    for (int d = 0; d < kHeadDim; ++d) {
        std::fill(b.kt.begin() + static_cast<std::size_t>(d) * kPaddedTokens + kValidTokens,
                  b.kt.begin() + static_cast<std::size_t>(d + 1) * kPaddedTokens,
                  zero);
    }
}

void build_shifted_last_row_mask(std::vector<float>& mask) {
    mask.assign(static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens, 0.0f);
    const int shift_h = fuxi_nova::StaticConfig::kWindowH / 2;
    const int split_row = fuxi_nova::StaticConfig::kWindowH - shift_h;

    // This mask represents the odd-layer shifted windows on the last latitude
    // window row. Longitude wraps naturally, so there is no width-direction mask.
    for (int row = 0; row < kValidTokens; ++row) {
        const int row_region = (row / fuxi_nova::StaticConfig::kWindowW) < split_row ? 0 : 1;
        for (int col = 0; col < kValidTokens; ++col) {
            const int col_region = (col / fuxi_nova::StaticConfig::kWindowW) < split_row ? 0 : 1;
            if (row_region != col_region) {
                mask[static_cast<std::size_t>(row) * kPaddedTokens + col] = -100.0f;
            }
        }
    }
}

int count_nonzero_mask(const std::vector<float>& mask) {
    int count = 0;
    for (float value : mask) {
        if (value != 0.0f) {
            ++count;
        }
    }
    return count;
}

void allocate_outputs(AttentionBuffers& b) {
    b.q_packed.resize(static_cast<std::size_t>(kPaddedTokens) * kHeadDim);
    b.kt_packed.resize(static_cast<std::size_t>(kHeadDim) * kPaddedTokens);
    b.v_packed.resize(static_cast<std::size_t>(kPaddedTokens) * kHeadDim);
    b.s.resize(static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens);
    b.p.resize(static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens);
    b.p_packed.resize(static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens);
    b.o.resize(static_cast<std::size_t>(kPaddedTokens) * kHeadDim);
    b.softmax_scratch.resize(kValidTokens);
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

void pack_inputs(AttentionBuffers& b) {
    pack_a_2way(b.q.data(), b.q_packed.data(), kPaddedTokens, kHeadDim);
    pack_b_2way(b.kt.data(), b.kt_packed.data(), kHeadDim, kPaddedTokens);
    pack_b_2way(b.v.data(), b.v_packed.data(), kPaddedTokens, kHeadDim);
}

double bench_input_pack(AttentionBuffers& b, int repeat) {
    const auto begin = Clock::now();
    for (int i = 0; i < repeat; ++i) {
        pack_inputs(b);
    }
    const auto end = Clock::now();
    return elapsed_ms(begin, end) / static_cast<double>(repeat);
}

void matmul_ref_bf16(const std::uint16_t* a, const std::uint16_t* b, std::uint16_t* c, int m, int n, int k) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int p = 0; p < k; ++p) {
                sum += bf16_to_f32(a[static_cast<std::size_t>(i) * k + p]) *
                       bf16_to_f32(b[static_cast<std::size_t>(p) * n + j]);
            }
            c[static_cast<std::size_t>(i) * n + j] = f32_to_bf16(sum);
        }
    }
}

void softmax_valid_bf16(const std::uint16_t* logits, const float* mask, std::uint16_t* probs, float* scratch) {
    for (int row = 0; row < kValidTokens; ++row) {
        const std::uint16_t* src = logits + static_cast<std::size_t>(row) * kPaddedTokens;
        const float* mask_row = mask == nullptr ? nullptr : mask + static_cast<std::size_t>(row) * kPaddedTokens;
        std::uint16_t* dst = probs + static_cast<std::size_t>(row) * kPaddedTokens;

        double row_max = -std::numeric_limits<double>::infinity();
        for (int col = 0; col < kValidTokens; ++col) {
            const double mask_value = mask_row == nullptr ? 0.0 : static_cast<double>(mask_row[col]);
            row_max = std::max(row_max, static_cast<double>(bf16_to_f32(src[col])) * kAttentionScale + mask_value);
        }

        double row_sum = 0.0;
        for (int col = 0; col < kValidTokens; ++col) {
            const double mask_value = mask_row == nullptr ? 0.0 : static_cast<double>(mask_row[col]);
            const double value = std::exp(static_cast<double>(bf16_to_f32(src[col])) * kAttentionScale + mask_value - row_max);
            scratch[col] = static_cast<float>(value);
            row_sum += value;
        }

        const double inv_sum = 1.0 / row_sum;
        for (int col = 0; col < kValidTokens; ++col) {
            dst[col] = f32_to_bf16(static_cast<float>(static_cast<double>(scratch[col]) * inv_sum));
        }
    }
}

ReferenceOutputs run_reference(const AttentionBuffers& input, const float* mask) {
    ReferenceOutputs ref;
    ref.s.resize(static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens);
    ref.p.resize(static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens);
    ref.o.resize(static_cast<std::size_t>(kPaddedTokens) * kHeadDim);
    std::vector<float> scratch(kValidTokens);

    matmul_ref_bf16(input.q.data(), input.kt.data(), ref.s.data(), kPaddedTokens, kPaddedTokens, kHeadDim);
    softmax_valid_bf16(ref.s.data(), mask, ref.p.data(), scratch.data());
    matmul_ref_bf16(ref.p.data(), input.v.data(), ref.o.data(), kPaddedTokens, kHeadDim, kPaddedTokens);
    return ref;
}

Timings run_reference_timed(const AttentionBuffers& input, const float* mask, int repeat) {
    Timings t;
    std::vector<std::uint16_t> s(static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens);
    std::vector<std::uint16_t> p(static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens);
    std::vector<std::uint16_t> o(static_cast<std::size_t>(kPaddedTokens) * kHeadDim);
    std::vector<float> scratch(kValidTokens);

    for (int i = 0; i < repeat; ++i) {
        const auto total_begin = Clock::now();
        const auto qk_begin = Clock::now();
        matmul_ref_bf16(input.q.data(), input.kt.data(), s.data(), kPaddedTokens, kPaddedTokens, kHeadDim);
        const auto qk_end = Clock::now();
        softmax_valid_bf16(s.data(), mask, p.data(), scratch.data());
        const auto softmax_end = Clock::now();
        matmul_ref_bf16(p.data(), input.v.data(), o.data(), kPaddedTokens, kHeadDim, kPaddedTokens);
        const auto pv_end = Clock::now();
        consume_for_benchmark(o);

        t.qk_ms += elapsed_ms(qk_begin, qk_end);
        t.softmax_ms += elapsed_ms(qk_end, softmax_end);
        t.pv_ms += elapsed_ms(softmax_end, pv_end);
        t.total_ms += elapsed_ms(total_begin, pv_end);
    }

    const double inv = 1.0 / static_cast<double>(repeat);
    t.qk_ms *= inv;
    t.softmax_ms *= inv;
    t.pv_ms *= inv;
    t.total_ms *= inv;
    return t;
}

CheckStats compare_bf16(const std::uint16_t* got, const std::uint16_t* ref, std::size_t count) {
    CheckStats stats;
    double squared_sum = 0.0;
    std::size_t finite_count = 0;

    for (std::size_t i = 0; i < count; ++i) {
        const float got_value = bf16_to_f32(got[i]);
        const float ref_value = bf16_to_f32(ref[i]);
        if (!std::isfinite(got_value) || !std::isfinite(ref_value)) {
            ++stats.nonfinite;
            continue;
        }

        const float abs_err = std::fabs(got_value - ref_value);
        const float rel_pct = std::fabs(ref_value) > 1.0e-6f ? abs_err / std::fabs(ref_value) * 100.0f : abs_err * 100.0f;
        stats.max_abs = std::max(stats.max_abs, abs_err);
        stats.max_rel_pct = std::max(stats.max_rel_pct, rel_pct);
        squared_sum += static_cast<double>(abs_err) * abs_err;
        ++finite_count;
        if (rel_pct > 1.0f) {
            ++stats.bad_1pct;
        }
        if (rel_pct > 5.0f) {
            ++stats.bad_5pct;
        }
    }

    if (finite_count > 0) {
        stats.rmse = static_cast<float>(std::sqrt(squared_sum / static_cast<double>(finite_count)));
    }
    return stats;
}

double checksum_bf16(const std::vector<std::uint16_t>& data) {
    return sparse_checksum_bf16(data.data(), data.size());
}

void print_timing_line(const char* name, double ms) {
    std::cout << "  " << std::left << std::setw(18) << name
              << std::right << std::fixed << std::setprecision(6) << ms << " ms\n";
}

void print_check_line(const char* name, const CheckStats& stats) {
    std::cout << "  " << std::left << std::setw(8) << name
              << " max_abs=" << std::right << std::fixed << std::setprecision(6) << stats.max_abs
              << " max_rel=" << stats.max_rel_pct << "%"
              << " rmse=" << stats.rmse
              << " bad>1%=" << stats.bad_1pct
              << " bad>5%=" << stats.bad_5pct
              << " nonfinite=" << stats.nonfinite
              << "\n";
}

void print_derived_metrics(const Timings& t) {
    const double qk_effective_flops = 2.0 * kValidTokens * kValidTokens * kHeadDim;
    const double qk_physical_flops = 2.0 * kPaddedTokens * kPaddedTokens * kHeadDim;
    const double pv_effective_flops = 2.0 * kValidTokens * kHeadDim * kValidTokens;
    const double pv_physical_flops = 2.0 * kPaddedTokens * kHeadDim * kPaddedTokens;
    const double p_pack_bytes = 2.0 * kPaddedTokens * kPaddedTokens * sizeof(std::uint16_t);
    const double valid_softmax_elements = static_cast<double>(kValidTokens) * kValidTokens;

    std::cout << "Derived:\n";
    std::cout << "  qk_eff_GF/s=" << qk_effective_flops / (t.qk_ms * 1.0e6)
              << " qk_phys_GF/s=" << qk_physical_flops / (t.qk_ms * 1.0e6) << "\n";
    std::cout << "  pv_eff_GF/s=" << pv_effective_flops / (t.pv_ms * 1.0e6)
              << " pv_phys_GF/s=" << pv_physical_flops / (t.pv_ms * 1.0e6) << "\n";
    std::cout << "  softmax_valid_Melem/s=" << valid_softmax_elements / (t.softmax_ms * 1.0e3) << "\n";
    if (t.p_pack_ms > 0.0) {
        std::cout << "  p_pack_approx_GB/s=" << p_pack_bytes / (t.p_pack_ms * 1.0e6) << "\n";
    }
}

#if FUXI_NOVA_ENABLE_SME
bool check_sme_shape(int m, int n, int k, int vl, std::string& reason) {
    if ((k % 2) != 0) {
        reason = "K is not even";
        return false;
    }
    if ((m % (4 * vl)) != 0) {
        reason = "M is not a multiple of 4*svcntw";
        return false;
    }
    if ((n % vl) != 0) {
        reason = "N is not a multiple of svcntw";
        return false;
    }
    return true;
}

Timings run_sme_pipeline(AttentionBuffers& b, const float* mask, int repeat) {
    Timings t;
    for (int i = 0; i < repeat; ++i) {
        const auto total_begin = Clock::now();

        const auto qk_begin = Clock::now();
        fuxi_nova::kernels::sme::gemm_4za_packed(
            kPaddedTokens, kPaddedTokens, kHeadDim,
            b.q_packed.data(), b.kt_packed.data(), b.s.data(), kPaddedTokens);
        const auto qk_end = Clock::now();

        softmax_valid_bf16(b.s.data(), mask, b.p.data(), b.softmax_scratch.data());
        const auto softmax_end = Clock::now();

        pack_a_2way(b.p.data(), b.p_packed.data(), kPaddedTokens, kPaddedTokens);
        const auto p_pack_end = Clock::now();

        fuxi_nova::kernels::sme::gemm_4za_packed(
            kPaddedTokens, kHeadDim, kPaddedTokens,
            b.p_packed.data(), b.v_packed.data(), b.o.data(), kHeadDim);
        const auto pv_end = Clock::now();

        t.qk_ms += elapsed_ms(qk_begin, qk_end);
        t.softmax_ms += elapsed_ms(qk_end, softmax_end);
        t.p_pack_ms += elapsed_ms(softmax_end, p_pack_end);
        t.pv_ms += elapsed_ms(p_pack_end, pv_end);
        t.total_ms += elapsed_ms(total_begin, pv_end);
    }

    const double inv = 1.0 / static_cast<double>(repeat);
    t.qk_ms *= inv;
    t.softmax_ms *= inv;
    t.p_pack_ms *= inv;
    t.pv_ms *= inv;
    t.total_ms *= inv;
    return t;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    int repeat = 100;
    if (argc > 1) {
        repeat = std::max(1, std::atoi(argv[1]));
    }

    int warmup = 5;
    if (argc > 2) {
        warmup = std::max(0, std::atoi(argv[2]));
    }

    int reference_repeat = 1;
    if (argc > 3) {
        reference_repeat = std::max(1, std::atoi(argv[3]));
    }

    std::string mode = "both";
    if (argc > 4) {
        mode = argv[4];
    }
    if (mode != "nomask" && mode != "mask" && mode != "both") {
        std::cout << "Invalid mode='" << mode << "'. Expected nomask, mask, or both.\n";
        return 1;
    }

    AttentionBuffers buffers;
    initialize_inputs(buffers);
    allocate_outputs(buffers);

    std::vector<float> shifted_last_row_mask;
    build_shifted_last_row_mask(shifted_last_row_mask);
    const int nonzero_mask = count_nonzero_mask(shifted_last_row_mask);

    std::vector<VariantConfig> variants;
    if (mode == "nomask" || mode == "both") {
        variants.push_back({"nomask_even", nullptr});
    }
    if (mode == "mask" || mode == "both") {
        variants.push_back({"shifted_last_row_mask_odd", shifted_last_row_mask.data()});
    }

    std::cout << "FuxiNova Stage3.2 SME attention slice bench\n";
    std::cout << "shape: valid_tokens=" << kValidTokens
              << " padded_tokens=" << kPaddedTokens
              << " head_dim=" << kHeadDim
              << " scale=" << kAttentionScale << "\n";
    std::cout << "pipeline: QK -> scale+optional mask+valid-token softmax -> P pack -> PV\n";
    std::cout << "repeat=" << repeat << " warmup=" << warmup
              << " reference_repeat=" << reference_repeat
              << " mode=" << mode << "\n";
    std::cout << "mask: shifted_last_row_mask nonzero=" << nonzero_mask
              << " / " << static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens
              << " value=-100.0 applies_to_window_rows=last_only longitude_wrap=yes\n";

    std::cout << "\nPortable reference timing:\n";
    for (const VariantConfig& variant : variants) {
        const Timings ref_timing = run_reference_timed(buffers, variant.mask, reference_repeat);
        std::cout << "Variant " << variant.name << ":\n";
        print_timing_line("qk_ref", ref_timing.qk_ms);
        print_timing_line("softmax_ref", ref_timing.softmax_ms);
        print_timing_line("pv_ref", ref_timing.pv_ms);
        print_timing_line("total_ref", ref_timing.total_ms);
    }

#if FUXI_NOVA_ENABLE_SME
    const auto sme_info = fuxi_nova::kernels::sme::query_runtime();
    std::cout << "\nSME build=ON runtime_available=" << (sme_info.available ? "yes" : "no")
              << " svcntw=" << sme_info.svcntw
              << " bf16_lanes=" << sme_info.bf16_lanes << "\n";

    if (!sme_info.available) {
        std::cout << "SME runtime unavailable; stop after reference path.\n";
        return 0;
    }

    std::string reason;
    if (!check_sme_shape(kPaddedTokens, kPaddedTokens, kHeadDim, sme_info.svcntw, reason)) {
        std::cout << "QK SME shape unsupported: " << reason << "\n";
        return 1;
    }
    if (!check_sme_shape(kPaddedTokens, kHeadDim, kPaddedTokens, sme_info.svcntw, reason)) {
        std::cout << "PV SME shape unsupported: " << reason << "\n";
        return 1;
    }

    const double input_pack_ms = bench_input_pack(buffers, repeat);
    pack_inputs(buffers);

    std::cout << "\nSME timing, prepacked Q/KT/V:\n";
    print_timing_line("input_pack_only", input_pack_ms);

    for (const VariantConfig& variant : variants) {
        std::cout << "\nVariant " << variant.name << ":\n";
        for (int i = 0; i < warmup; ++i) {
            run_sme_pipeline(buffers, variant.mask, 1);
        }

        const Timings sme_timing = run_sme_pipeline(buffers, variant.mask, repeat);
        print_timing_line("qk_sme", sme_timing.qk_ms);
        print_timing_line("softmax_valid", sme_timing.softmax_ms);
        print_timing_line("p_pack", sme_timing.p_pack_ms);
        print_timing_line("pv_sme", sme_timing.pv_ms);
        print_timing_line("hot_total", sme_timing.total_ms);
        print_timing_line("cold_total_est", sme_timing.total_ms + input_pack_ms);
        print_derived_metrics(sme_timing);

        std::cout << "  Building reference outputs for correctness...\n";
        const ReferenceOutputs ref = run_reference(buffers, variant.mask);
        std::cout << "  Correctness vs portable bf16 reference:\n";
        print_check_line("S", compare_bf16(buffers.s.data(), ref.s.data(), buffers.s.size()));
        print_check_line("P", compare_bf16(buffers.p.data(), ref.p.data(), buffers.p.size()));
        print_check_line("O", compare_bf16(buffers.o.data(), ref.o.data(), buffers.o.size()));
        std::cout << "  checksum_O=" << std::fixed << std::setprecision(6) << checksum_bf16(buffers.o) << "\n";
    }
#else
    std::cout << "\nSME build=OFF. Reconfigure with -DFUXI_NOVA_ENABLE_SME=ON on the target machine.\n";
#endif

    return 0;
}
