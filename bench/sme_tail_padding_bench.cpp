#include "fuxi_nova/static_config.h"

#if FUXI_NOVA_ENABLE_SME
#include "fuxi_nova/kernels/sme_kernel.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct CaseConfig {
    std::string name;
    int m = 0;
    int n = 0;
    int k = 0;
    int valid_m = 0;
    int valid_n = 0;
    int valid_k = 0;
    int repeat = 1;
};

struct CaseResult {
    CaseConfig config;
    double ms = 0.0;
    double effective_gflops = 0.0;
    double physical_gflops = 0.0;
    double checksum = 0.0;
};

struct CheckStats {
    float max_abs = 0.0f;
    float max_rel_pct = 0.0f;
    float rmse = 0.0f;
    int bad_1pct = 0;
    int bad_5pct = 0;
    int nonfinite = 0;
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

void fill(std::vector<float>& data, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (auto& x : data) {
        x = dist(rng);
    }
}

void zero_padded_rows(std::vector<float>& a, int m, int k, int valid_m) {
    for (int row = valid_m; row < m; ++row) {
        std::fill(a.begin() + static_cast<std::size_t>(row) * k,
                  a.begin() + static_cast<std::size_t>(row + 1) * k,
                  0.0f);
    }
}

void zero_padded_b(std::vector<float>& b, int n, int k, int valid_n, int valid_k) {
    for (int p = 0; p < k; ++p) {
        for (int j = 0; j < n; ++j) {
            if (p >= valid_k || j >= valid_n) {
                b[static_cast<std::size_t>(p) * n + j] = 0.0f;
            }
        }
    }
}

void convert_to_bf16(const std::vector<float>& src, std::vector<std::uint16_t>& dst) {
    dst.resize(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst[i] = f32_to_bf16(src[i]);
    }
}

void zero_padded_rows(std::vector<std::uint16_t>& a, int m, int k, int valid_m) {
    const std::uint16_t zero = f32_to_bf16(0.0f);
    for (int row = valid_m; row < m; ++row) {
        std::fill(a.begin() + static_cast<std::size_t>(row) * k,
                  a.begin() + static_cast<std::size_t>(row + 1) * k,
                  zero);
    }
}

void zero_padded_b(std::vector<std::uint16_t>& b, int n, int k, int valid_n, int valid_k) {
    const std::uint16_t zero = f32_to_bf16(0.0f);
    for (int p = 0; p < k; ++p) {
        for (int j = 0; j < n; ++j) {
            if (p >= valid_k || j >= valid_n) {
                b[static_cast<std::size_t>(p) * n + j] = zero;
            }
        }
    }
}

void matmul_ref(const float* a, const float* b, float* c, int m, int n, int k) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int p = 0; p < k; ++p) {
                sum += a[static_cast<std::size_t>(i) * k + p] *
                       b[static_cast<std::size_t>(p) * n + j];
            }
            c[static_cast<std::size_t>(i) * n + j] = sum;
        }
    }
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

CaseResult run_case(const CaseConfig& config) {
    std::vector<float> a(static_cast<std::size_t>(config.m) * config.k);
    std::vector<float> b(static_cast<std::size_t>(config.k) * config.n);
    std::vector<float> c(static_cast<std::size_t>(config.m) * config.n);

    fill(a, 11);
    fill(b, 29);
    zero_padded_rows(a, config.m, config.k, config.valid_m);
    zero_padded_b(b, config.n, config.k, config.valid_n, config.valid_k);

    matmul_ref(a.data(), b.data(), c.data(), config.m, config.n, config.k);

    const auto start = Clock::now();
    for (int r = 0; r < config.repeat; ++r) {
        matmul_ref(a.data(), b.data(), c.data(), config.m, config.n, config.k);
    }
    const auto end = Clock::now();

    double checksum = 0.0;
    for (std::size_t i = 0; i < c.size(); i += std::max<std::size_t>(1, c.size() / 1024)) {
        checksum += c[i];
    }

    const double ms = std::chrono::duration<double, std::milli>(end - start).count() / config.repeat;
    const double physical_flops = 2.0 * config.m * config.n * config.k;
    const double effective_flops = 2.0 * config.valid_m * config.valid_n * config.valid_k;

    return CaseResult{
        config,
        ms,
        effective_flops / (ms * 1.0e6),
        physical_flops / (ms * 1.0e6),
        checksum,
    };
}

bool check_sme_shape(const CaseConfig& config, int vl, std::string& reason) {
    if ((config.k % 2) != 0) {
        reason = "K is not even";
        return false;
    }
    if ((config.m % (4 * vl)) != 0) {
        reason = "M is not a multiple of 4*svcntw";
        return false;
    }
    if ((config.n % vl) != 0) {
        reason = "N is not a multiple of svcntw";
        return false;
    }
    return true;
}

void print_result(const CaseResult& result) {
    const auto& c = result.config;
    const double row_overhead = static_cast<double>(c.m - c.valid_m) / c.valid_m * 100.0;
    const double flop_overhead =
        ((static_cast<double>(c.m) * c.n * c.k) /
         (static_cast<double>(c.valid_m) * c.valid_n * c.valid_k) -
         1.0) *
        100.0;

    std::cout << std::left << std::setw(26) << c.name
              << " M=" << std::setw(4) << c.m
              << " N=" << std::setw(4) << c.n
              << " K=" << std::setw(4) << c.k
              << " valid=" << c.valid_m << "x" << c.valid_n << "x" << c.valid_k
              << " ms=" << std::fixed << std::setprecision(3) << std::setw(10) << result.ms
              << " eff_GF/s=" << std::setw(9) << result.effective_gflops
              << " phys_GF/s=" << std::setw(9) << result.physical_gflops
              << " row_overhead=" << std::setw(6) << row_overhead << "%"
              << " flop_overhead=" << std::setw(6) << flop_overhead << "%"
              << " checksum=" << result.checksum
              << "\n";
}

#if FUXI_NOVA_ENABLE_SME
void run_sme_case(const CaseConfig& config, int vl, int warmup) {
    std::string skip_reason;
    if (!check_sme_shape(config, vl, skip_reason)) {
        std::cout << "  SME skip: " << skip_reason << "\n";
        return;
    }

    std::vector<float> a_float(static_cast<std::size_t>(config.m) * config.k);
    std::vector<float> b_float(static_cast<std::size_t>(config.k) * config.n);
    fill(a_float, 11);
    fill(b_float, 29);
    zero_padded_rows(a_float, config.m, config.k, config.valid_m);
    zero_padded_b(b_float, config.n, config.k, config.valid_n, config.valid_k);

    std::vector<std::uint16_t> a;
    std::vector<std::uint16_t> b;
    convert_to_bf16(a_float, a);
    convert_to_bf16(b_float, b);
    zero_padded_rows(a, config.m, config.k, config.valid_m);
    zero_padded_b(b, config.n, config.k, config.valid_n, config.valid_k);

    std::vector<std::uint16_t> a_packed(static_cast<std::size_t>(config.m) * config.k);
    std::vector<std::uint16_t> b_packed(static_cast<std::size_t>(config.k) * config.n);
    std::vector<std::uint16_t> c_sme(static_cast<std::size_t>(config.m) * config.n);
    std::vector<std::uint16_t> c_ref(static_cast<std::size_t>(config.m) * config.n);

    pack_a_2way(a.data(), a_packed.data(), config.m, config.k);
    pack_b_2way(b.data(), b_packed.data(), config.k, config.n);
    matmul_ref_bf16(a.data(), b.data(), c_ref.data(), config.m, config.n, config.k);

    for (int i = 0; i < warmup; ++i) {
        fuxi_nova::kernels::sme::gemm_4za_packed(
            config.m, config.n, config.k, a_packed.data(), b_packed.data(), c_sme.data(), config.n);
    }

    const auto start = Clock::now();
    for (int r = 0; r < config.repeat; ++r) {
        fuxi_nova::kernels::sme::gemm_4za_packed(
            config.m, config.n, config.k, a_packed.data(), b_packed.data(), c_sme.data(), config.n);
    }
    const auto end = Clock::now();

    const double ms = std::chrono::duration<double, std::milli>(end - start).count() / config.repeat;
    const double physical_flops = 2.0 * config.m * config.n * config.k;
    const double effective_flops = 2.0 * config.valid_m * config.valid_n * config.valid_k;
    const CheckStats stats = compare_bf16(c_sme.data(), c_ref.data(), c_sme.size());

    double checksum = 0.0;
    for (std::size_t i = 0; i < c_sme.size(); i += std::max<std::size_t>(1, c_sme.size() / 1024)) {
        checksum += bf16_to_f32(c_sme[i]);
    }

    std::cout << "  SME kernel-only"
              << " ms=" << std::fixed << std::setprecision(3) << ms
              << " eff_GF/s=" << effective_flops / (ms * 1.0e6)
              << " phys_GF/s=" << physical_flops / (ms * 1.0e6)
              << " max_abs=" << stats.max_abs
              << " max_rel=" << stats.max_rel_pct << "%"
              << " rmse=" << stats.rmse
              << " bad>1%=" << stats.bad_1pct
              << " bad>5%=" << stats.bad_5pct
              << " nonfinite=" << stats.nonfinite
              << " checksum=" << checksum
              << "\n";
}
#endif

}  // namespace

int main(int argc, char** argv) {
    using fuxi_nova::StaticConfig;

    int repeat = 3;
    if (argc > 1) {
        repeat = std::max(1, std::atoi(argv[1]));
    }

    int warmup = 3;
    if (argc > 2) {
        warmup = std::max(0, std::atoi(argv[2]));
    }

    int reference_repeat = repeat;
#if FUXI_NOVA_ENABLE_SME
    reference_repeat = 1;
#endif
    if (argc > 3) {
        reference_repeat = std::max(1, std::atoi(argv[3]));
    }

    const int m_valid = StaticConfig::kWindowTokens;
    const int m_pad = StaticConfig::kWindowTokensPadded;
    const int head_dim = StaticConfig::kHeadDim;

    std::vector<CaseConfig> cases = {
        {"attention_qk_compact_625", m_valid, m_valid, head_dim, m_valid, m_valid, head_dim, repeat},
        {"attention_qk_padded_640", m_pad, m_pad, head_dim, m_valid, m_valid, head_dim, repeat},
        {"attention_pv_compact_625", m_valid, head_dim, m_valid, m_valid, head_dim, m_valid, repeat},
        {"attention_pv_padded_640", m_pad, head_dim, m_pad, m_valid, head_dim, m_valid, repeat},
        {"canonical_rows_compact_625", 625, 256, 256, 625, 256, 256, repeat},
        {"canonical_rows_padded_640", 640, 256, 256, 625, 256, 256, repeat},
    };

    std::cout << "FuxiNova Stage3.1 tail/padding bench\n";
    std::cout << "sme_repeat=" << repeat << ", reference_repeat=" << reference_repeat << "\n";
    std::cout << "logical window tokens=" << m_valid
              << ", padded window tokens=" << m_pad
              << ", head_dim=" << head_dim << "\n";
#if FUXI_NOVA_ENABLE_SME
    const auto sme_info = fuxi_nova::kernels::sme::query_runtime();
    std::cout << "SME build=ON, runtime_available=" << (sme_info.available ? "yes" : "no")
              << ", svcntw=" << sme_info.svcntw
              << ", bf16_lanes=" << sme_info.bf16_lanes
              << ", warmup=" << warmup << "\n";
    if (!sme_info.available) {
        std::cout << "SME runtime is unavailable on this machine; only portable reference will run.\n";
    }
#else
    std::cout << "SME build=OFF. Reconfigure with -DFUXI_NOVA_ENABLE_SME=ON on the target machine to run SME kernels.\n";
#endif
    std::cout << "\n";

    for (const auto& c : cases) {
        CaseConfig ref_case = c;
        ref_case.repeat = reference_repeat;
        print_result(run_case(ref_case));
#if FUXI_NOVA_ENABLE_SME
        if (sme_info.available) {
            run_sme_case(c, sme_info.svcntw, warmup);
        }
#endif
    }

    return 0;
}
