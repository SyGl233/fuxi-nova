#include "fuxi_nova/static_config.h"

#ifndef FUXI_NOVA_ENABLE_SME
#define FUXI_NOVA_ENABLE_SME 0
#endif

#if FUXI_NOVA_ENABLE_SME
#include "fuxi_nova/kernels/sme_kernel.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr int kInputChannels = fuxi_nova::StaticConfig::kInputChannels;
constexpr int kOutputChannels = fuxi_nova::StaticConfig::kOutputChannels;
constexpr int kConstChannels = fuxi_nova::StaticConfig::kConstChannels;
constexpr int kImageH = fuxi_nova::StaticConfig::kImageH;
constexpr int kImageW = fuxi_nova::StaticConfig::kImageW;
constexpr int kPatch = fuxi_nova::StaticConfig::kPatch;
constexpr int kGridH = fuxi_nova::StaticConfig::kGridH;
constexpr int kGridW = fuxi_nova::StaticConfig::kGridW;
constexpr int kTokens = fuxi_nova::StaticConfig::kTokens;
constexpr int kHidden = fuxi_nova::StaticConfig::kHidden;
constexpr int kUpperChannels = 65;
constexpr int kLowerChannels = 20;
constexpr int kDeconvKernel = 12;
constexpr int kDeconvPad = 1;
constexpr int kDeconvStride = 9;
constexpr float kLayerNormEps = 1.0e-6f;

volatile double g_sink = 0.0;

double ms_since(const Clock::time_point& begin) {
    return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}

std::uint16_t f32_to_bf16(float x) {
    std::uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const std::uint32_t lsb = (u >> 16) & 1U;
    u += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}

float bf16_to_f32(std::uint16_t x) {
    const std::uint32_t u = static_cast<std::uint32_t>(x) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

template <typename Fn>
void parallel_for_ranges(int total, int threads, Fn fn) {
    threads = std::max(1, std::min(threads, total <= 0 ? 1 : total));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (int tid = 0; tid < threads; ++tid) {
        const int begin = static_cast<int>((static_cast<long long>(total) * tid) / threads);
        const int end = static_cast<int>((static_cast<long long>(total) * (tid + 1)) / threads);
        workers.emplace_back([=, &fn]() {
            if (begin < end) {
                fn(tid, begin, end);
            }
        });
    }
    for (auto& worker : workers) {
        worker.join();
    }
}

fs::path find_dump_rank_dir(const fs::path& root) {
    if (fs::exists(root / "manifest.json")) {
        return root;
    }
    if (fs::exists(root / "rank000" / "manifest.json")) {
        return root / "rank000";
    }

    std::vector<fs::path> matches;
    if (fs::exists(root)) {
        for (const auto& entry : fs::directory_iterator(root)) {
            if (entry.is_directory() && fs::exists(entry.path() / "manifest.json")) {
                matches.push_back(entry.path());
            }
        }
    }
    if (matches.size() == 1) {
        return matches[0];
    }
    throw std::runtime_error("dump root must contain manifest.json or exactly one rank*/manifest.json: " + root.string());
}

template <typename T>
std::vector<T> read_exact(const fs::path& path, std::size_t count) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open file: " + path.string());
    }
    std::vector<T> data(count);
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(count * sizeof(T)));
    if (in.gcount() != static_cast<std::streamsize>(count * sizeof(T))) {
        throw std::runtime_error("short read: " + path.string());
    }
    return data;
}

template <typename T>
void require_file_size(const fs::path& path, std::size_t count) {
    if (!fs::exists(path)) {
        throw std::runtime_error("missing required file: " + path.string());
    }
    const std::uintmax_t expected = static_cast<std::uintmax_t>(count * sizeof(T));
    const std::uintmax_t actual = fs::file_size(path);
    if (actual != expected) {
        throw std::runtime_error(
            "bad file size: " + path.string() + " actual=" + std::to_string(actual) +
            " expected=" + std::to_string(expected));
    }
}

struct CheckSummary {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double rmse = 0.0;
    double ref_mean = 0.0;
    double ref_std = 0.0;
    std::uint64_t bad_abs_1e2 = 0;
    std::uint64_t bad_abs_5e2 = 0;
    std::uint64_t bad_abs_1e1 = 0;
    std::uint64_t nonfinite = 0;
    std::uint64_t compared = 0;
};

template <typename GetValue>
CheckSummary compare_to_f32(GetValue get_value, const float* ref, std::size_t count) {
    CheckSummary out;
    long double ref_sum = 0.0L;
    long double ref_sq = 0.0L;
    long double abs_sum = 0.0L;
    long double sq_sum = 0.0L;

    for (std::size_t i = 0; i < count; ++i) {
        const float got = get_value(i);
        const float rv = ref[i];
        if (!std::isfinite(got) || !std::isfinite(rv)) {
            ++out.nonfinite;
            continue;
        }
        const double diff = static_cast<double>(got) - static_cast<double>(rv);
        const double abs_err = std::fabs(diff);
        out.max_abs = std::max(out.max_abs, abs_err);
        abs_sum += abs_err;
        sq_sum += diff * diff;
        ref_sum += rv;
        ref_sq += static_cast<long double>(rv) * static_cast<long double>(rv);
        if (abs_err > 1.0e-2) {
            ++out.bad_abs_1e2;
        }
        if (abs_err > 5.0e-2) {
            ++out.bad_abs_5e2;
        }
        if (abs_err > 1.0e-1) {
            ++out.bad_abs_1e1;
        }
        ++out.compared;
    }

    if (out.compared > 0) {
        const long double n = static_cast<long double>(out.compared);
        out.mean_abs = static_cast<double>(abs_sum / n);
        out.rmse = std::sqrt(static_cast<double>(sq_sum / n));
        out.ref_mean = static_cast<double>(ref_sum / n);
        const long double var = std::max<long double>(0.0L, ref_sq / n - (ref_sum / n) * (ref_sum / n));
        out.ref_std = std::sqrt(static_cast<double>(var));
    }
    return out;
}

void print_check(const std::string& name, const CheckSummary& s) {
    const double rel = s.ref_std > 0.0 ? (100.0 * s.rmse / s.ref_std) : 0.0;
    std::cout << "  " << name
              << " max_abs=" << std::fixed << std::setprecision(6) << s.max_abs
              << " mean_abs=" << s.mean_abs
              << " rmse=" << s.rmse
              << " ref_mean=" << s.ref_mean
              << " ref_std=" << s.ref_std
              << " rmse/ref_std=" << rel << "%"
              << " bad_abs>1e-2=" << s.bad_abs_1e2
              << " bad_abs>5e-2=" << s.bad_abs_5e2
              << " bad_abs>1e-1=" << s.bad_abs_1e1
              << " nonfinite=" << s.nonfinite
              << " compared=" << s.compared
              << "\n";
}

double checksum_bf16(const std::vector<std::uint16_t>& data) {
    double sum = 0.0;
    const std::size_t stride = std::max<std::size_t>(1, data.size() / 1000000);
    for (std::size_t i = 0; i < data.size(); i += stride) {
        sum += bf16_to_f32(data[i]);
    }
    return sum;
}

double checksum_f32(const std::vector<float>& data) {
    double sum = 0.0;
    const std::size_t stride = std::max<std::size_t>(1, data.size() / 1000000);
    for (std::size_t i = 0; i < data.size(); i += stride) {
        sum += data[i];
    }
    return sum;
}

struct ProjectionScratch {
    std::vector<void*> raw;
    std::vector<std::uint16_t*> ptrs;

    ProjectionScratch(int threads, int m_block, int k) {
        raw.resize(static_cast<std::size_t>(threads), nullptr);
        ptrs.resize(static_cast<std::size_t>(threads), nullptr);
        const std::size_t bytes = static_cast<std::size_t>(m_block) * static_cast<std::size_t>(k) * sizeof(std::uint16_t);
        for (int tid = 0; tid < threads; ++tid) {
            if (posix_memalign(&raw[static_cast<std::size_t>(tid)], 64, bytes) != 0) {
                throw std::bad_alloc();
            }
            ptrs[static_cast<std::size_t>(tid)] = static_cast<std::uint16_t*>(raw[static_cast<std::size_t>(tid)]);
        }
    }

    ProjectionScratch(const ProjectionScratch&) = delete;
    ProjectionScratch& operator=(const ProjectionScratch&) = delete;

    ~ProjectionScratch() {
        for (void* p : raw) {
            std::free(p);
        }
    }
};

bool check_sme_shape(int m, int m_block, int n, int k, int svcntw, std::string& reason) {
    if (svcntw <= 0) {
        reason = "invalid SME vector length";
        return false;
    }
    if ((m % m_block) != 0) {
        reason = "M is not a multiple of m_block";
        return false;
    }
    if ((m_block % (4 * svcntw)) != 0) {
        reason = "m_block is not a multiple of 4*svcntw";
        return false;
    }
    if ((n % svcntw) != 0) {
        reason = "N is not a multiple of svcntw";
        return false;
    }
    if ((k % 2) != 0) {
        reason = "K is not even";
        return false;
    }
    return true;
}

void run_sme_gemm(
    int m,
    int n,
    int k,
    int m_block,
    int threads,
    const std::uint16_t* a,
    int lda,
    const std::uint16_t* b_packed,
    std::uint16_t* c,
    int ldc,
    ProjectionScratch& scratch) {
#if FUXI_NOVA_ENABLE_SME
    const int m_blocks = m / m_block;
    parallel_for_ranges(m_blocks, threads, [&](int tid, int begin, int end) {
        fuxi_nova::kernels::sme::gemm_4za_scratch_packed_b_range(
            begin * m_block,
            end * m_block,
            m_block,
            n,
            k,
            a,
            lda,
            b_packed,
            c,
            ldc,
            scratch.ptrs[static_cast<std::size_t>(tid)]);
    });
#else
    (void)m;
    (void)n;
    (void)k;
    (void)m_block;
    (void)threads;
    (void)a;
    (void)lda;
    (void)b_packed;
    (void)c;
    (void)ldc;
    (void)scratch;
    throw std::runtime_error("SME is disabled");
#endif
}

std::vector<std::uint16_t> pack_conv_weight_for_sme(
    const std::vector<std::uint16_t>& weight,
    int in_ch,
    int out_ch,
    int kh,
    int kw,
    int k_padded) {
    std::vector<std::uint16_t> packed(static_cast<std::size_t>(k_padded) * out_ch, f32_to_bf16(0.0f));
    const int k_raw = in_ch * kh * kw;
    for (int kk = 0; kk < k_padded; kk += 2) {
        for (int oc = 0; oc < out_ch; ++oc) {
            for (int lane = 0; lane < 2; ++lane) {
                const int k = kk + lane;
                std::uint16_t value = f32_to_bf16(0.0f);
                if (k < k_raw) {
                    const int ic = k / (kh * kw);
                    const int rem = k % (kh * kw);
                    const int r = rem / kw;
                    const int c = rem % kw;
                    value = weight[(((static_cast<std::size_t>(oc) * in_ch + ic) * kh + r) * kw + c)];
                }
                packed[static_cast<std::size_t>(kk) * out_ch + 2 * oc + lane] = value;
            }
        }
    }
    return packed;
}

std::vector<std::uint16_t> pack_deconv_weight_for_sme(
    const std::vector<std::uint16_t>& weight,
    int in_ch,
    int out_ch,
    int kh,
    int kw) {
    const int n = out_ch * kh * kw;
    std::vector<std::uint16_t> packed(static_cast<std::size_t>(in_ch) * n, f32_to_bf16(0.0f));
    for (int kk = 0; kk < in_ch; kk += 2) {
        for (int col = 0; col < n; ++col) {
            const int oc = col / (kh * kw);
            const int rem = col % (kh * kw);
            const int r = rem / kw;
            const int c = rem % kw;
            for (int lane = 0; lane < 2; ++lane) {
                const int ic = kk + lane;
                const std::uint16_t value = weight[(((static_cast<std::size_t>(ic) * out_ch + oc) * kh + r) * kw + c)];
                packed[static_cast<std::size_t>(kk) * n + 2 * col + lane] = value;
            }
        }
    }
    return packed;
}

std::vector<std::uint16_t> pack_fused_deconv_weight_for_sme(
    const std::vector<std::uint16_t>& upper_weight,
    const std::vector<std::uint16_t>& lower_weight,
    int in_ch,
    int upper_ch,
    int lower_ch,
    int kh,
    int kw) {
    const int total_ch = upper_ch + lower_ch;
    const int n = total_ch * kh * kw;
    std::vector<std::uint16_t> packed(static_cast<std::size_t>(in_ch) * n, f32_to_bf16(0.0f));
    for (int kk = 0; kk < in_ch; kk += 2) {
        for (int col = 0; col < n; ++col) {
            const int oc = col / (kh * kw);
            const int rem = col % (kh * kw);
            const int r = rem / kw;
            const int c = rem % kw;
            for (int lane = 0; lane < 2; ++lane) {
                const int ic = kk + lane;
                std::uint16_t value = f32_to_bf16(0.0f);
                if (oc < upper_ch) {
                    value = upper_weight[(((static_cast<std::size_t>(ic) * upper_ch + oc) * kh + r) * kw + c)];
                } else {
                    const int lower_oc = oc - upper_ch;
                    value = lower_weight[(((static_cast<std::size_t>(ic) * lower_ch + lower_oc) * kh + r) * kw + c)];
                }
                packed[static_cast<std::size_t>(kk) * n + 2 * col + lane] = value;
            }
        }
    }
    return packed;
}

std::vector<std::uint16_t> fuse_deconv_bias(
    const std::vector<std::uint16_t>& upper_bias,
    const std::vector<std::uint16_t>& lower_bias) {
    std::vector<std::uint16_t> out;
    out.reserve(upper_bias.size() + lower_bias.size());
    out.insert(out.end(), upper_bias.begin(), upper_bias.end());
    out.insert(out.end(), lower_bias.begin(), lower_bias.end());
    return out;
}

void build_patch_im2col_bf16(
    const float* src,
    int channels,
    int k_padded,
    std::vector<std::uint16_t>& im2col,
    int threads) {
    const int k_raw = channels * kPatch * kPatch;
    parallel_for_ranges(kTokens, threads, [&](int, int begin, int end) {
        for (int token = begin; token < end; ++token) {
            const int oh = token / kGridW;
            const int ow = token % kGridW;
            std::uint16_t* row = im2col.data() + static_cast<std::size_t>(token) * k_padded;
            for (int ic = 0; ic < channels; ++ic) {
                for (int kh = 0; kh < kPatch; ++kh) {
                    const int ih = oh * kPatch + kh;
                    for (int kw = 0; kw < kPatch; ++kw) {
                        const int iw = ow * kPatch + kw;
                        const int k = (ic * kPatch + kh) * kPatch + kw;
                        row[k] = f32_to_bf16(src[(static_cast<std::size_t>(ic) * kImageH + ih) * kImageW + iw]);
                    }
                }
            }
            for (int k = k_raw; k < k_padded; ++k) {
                row[k] = f32_to_bf16(0.0f);
            }
        }
    });
}

void add_bias_bf16(
    const std::vector<std::uint16_t>& gemm,
    const std::vector<std::uint16_t>& bias,
    std::vector<std::uint16_t>& middle,
    int rows,
    int cols,
    int threads) {
    parallel_for_ranges(rows, threads, [&](int, int begin, int end) {
        for (int r = begin; r < end; ++r) {
            const std::uint16_t* src = gemm.data() + static_cast<std::size_t>(r) * cols;
            std::uint16_t* dst = middle.data() + static_cast<std::size_t>(r) * cols;
            for (int c = 0; c < cols; ++c) {
                dst[c] = f32_to_bf16(bf16_to_f32(src[c]) + bf16_to_f32(bias[static_cast<std::size_t>(c)]));
            }
        }
    });
}

void layernorm_bf16(
    const std::vector<std::uint16_t>& input,
    const std::vector<float>& weight,
    std::vector<std::uint16_t>& output,
    int rows,
    int cols,
    int threads) {
    parallel_for_ranges(rows, threads, [&](int, int begin, int end) {
        for (int r = begin; r < end; ++r) {
            const std::uint16_t* in = input.data() + static_cast<std::size_t>(r) * cols;
            std::uint16_t* out = output.data() + static_cast<std::size_t>(r) * cols;
            double sum = 0.0;
            for (int c = 0; c < cols; ++c) {
                sum += bf16_to_f32(in[c]);
            }
            const double mean = sum / static_cast<double>(cols);
            double var_sum = 0.0;
            for (int c = 0; c < cols; ++c) {
                const double diff = static_cast<double>(bf16_to_f32(in[c])) - mean;
                var_sum += diff * diff;
            }
            const double var = var_sum / static_cast<double>(cols - 1);
            const float inv_std = 1.0f / std::sqrt(static_cast<float>(var) + kLayerNormEps);
            for (int c = 0; c < cols; ++c) {
                const float norm = static_cast<float>(static_cast<double>(bf16_to_f32(in[c])) - mean) * inv_std;
                out[c] = f32_to_bf16(norm * weight[static_cast<std::size_t>(c)]);
            }
        }
    });
}

void add_bf16(
    const std::vector<std::uint16_t>& a,
    const std::vector<std::uint16_t>& b,
    std::vector<std::uint16_t>& out,
    int threads) {
    const std::size_t count = a.size();
    parallel_for_ranges(static_cast<int>((count + 65535) / 65536), threads, [&](int, int begin, int end) {
        const std::size_t b0 = static_cast<std::size_t>(begin) * 65536;
        const std::size_t b1 = std::min<std::size_t>(count, static_cast<std::size_t>(end) * 65536);
        for (std::size_t i = b0; i < b1; ++i) {
            out[i] = f32_to_bf16(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
        }
    });
}

struct ConvTimings {
    double im2col = 0.0;
    double gemm = 0.0;
    double bias = 0.0;
    double layernorm = 0.0;

    double total() const {
        return im2col + gemm + bias + layernorm;
    }
};

ConvTimings run_conv_embed(
    const std::string& label,
    const float* src,
    int channels,
    int k_padded,
    const std::vector<std::uint16_t>& weight_packed,
    const std::vector<std::uint16_t>& bias,
    const std::vector<float>& norm_weight,
    std::vector<std::uint16_t>& im2col,
    std::vector<std::uint16_t>& gemm,
    std::vector<std::uint16_t>& middle,
    std::vector<std::uint16_t>& out,
    int threads,
    int m_block,
    ProjectionScratch& scratch) {
    ConvTimings t;
    auto begin = Clock::now();
    build_patch_im2col_bf16(src, channels, k_padded, im2col, threads);
    t.im2col = ms_since(begin);

    begin = Clock::now();
    run_sme_gemm(kTokens, kHidden, k_padded, m_block, threads, im2col.data(), k_padded, weight_packed.data(), gemm.data(), kHidden, scratch);
    t.gemm = ms_since(begin);

    begin = Clock::now();
    add_bias_bf16(gemm, bias, middle, kTokens, kHidden, threads);
    t.bias = ms_since(begin);

    begin = Clock::now();
    layernorm_bf16(middle, norm_weight, out, kTokens, kHidden, threads);
    t.layernorm = ms_since(begin);

    std::cout << "  " << label << "_im2col              " << std::fixed << std::setprecision(6) << t.im2col << " ms\n";
    std::cout << "  " << label << "_gemm                " << t.gemm << " ms\n";
    std::cout << "  " << label << "_bias_bf16          " << t.bias << " ms\n";
    std::cout << "  " << label << "_layernorm          " << t.layernorm << " ms\n";
    std::cout << "  " << label << "_total              " << t.total() << " ms\n";
    return t;
}

void scatter_deconv_head(
    const std::vector<std::uint16_t>& gemm,
    const std::vector<std::uint16_t>& bias,
    int out_ch,
    int channel_offset,
    std::vector<float>& output,
    int threads) {
    const int cols = out_ch * kDeconvKernel * kDeconvKernel;
    parallel_for_ranges(out_ch, threads, [&](int, int begin, int end) {
        for (int oc = begin; oc < end; ++oc) {
            float* plane = output.data() + static_cast<std::size_t>(channel_offset + oc) * kImageH * kImageW;
            std::fill(plane, plane + static_cast<std::size_t>(kImageH) * kImageW, bf16_to_f32(bias[static_cast<std::size_t>(oc)]));

            for (int ih = 0; ih < kGridH; ++ih) {
                for (int iw = 0; iw < kGridW; ++iw) {
                    const int token = ih * kGridW + iw;
                    const std::uint16_t* row = gemm.data() + static_cast<std::size_t>(token) * cols;
                    for (int kh = 0; kh < kDeconvKernel; ++kh) {
                        const int oh = ih * kDeconvStride - kDeconvPad + kh;
                        if (oh < 0 || oh >= kImageH) {
                            continue;
                        }
                        for (int kw = 0; kw < kDeconvKernel; ++kw) {
                            const int ow = iw * kDeconvStride - kDeconvPad + kw;
                            if (ow < 0 || ow >= kImageW) {
                                continue;
                            }
                            const int col = (oc * kDeconvKernel + kh) * kDeconvKernel + kw;
                            plane[static_cast<std::size_t>(oh) * kImageW + ow] += bf16_to_f32(row[col]);
                        }
                    }
                }
            }
        }
    });
}

struct DeconvHeadTimings {
    double gemm = 0.0;
    double scatter = 0.0;
};

DeconvHeadTimings run_deconv_head(
    const std::string& label,
    const std::vector<std::uint16_t>& hidden,
    const std::vector<std::uint16_t>& weight_packed,
    const std::vector<std::uint16_t>& bias,
    int out_ch,
    int channel_offset,
    std::vector<std::uint16_t>& gemm,
    std::vector<float>& output,
    int threads,
    int m_block,
    ProjectionScratch& scratch) {
    DeconvHeadTimings t;
    const int cols = out_ch * kDeconvKernel * kDeconvKernel;
    auto begin = Clock::now();
    run_sme_gemm(kTokens, cols, kHidden, m_block, threads, hidden.data(), kHidden, weight_packed.data(), gemm.data(), cols, scratch);
    t.gemm = ms_since(begin);

    begin = Clock::now();
    scatter_deconv_head(gemm, bias, out_ch, channel_offset, output, threads);
    t.scatter = ms_since(begin);

    std::cout << "  " << label << "_gemm                " << std::fixed << std::setprecision(6) << t.gemm << " ms\n";
    std::cout << "  " << label << "_scatter_col2im      " << t.scatter << " ms\n";
    std::cout << "  " << label << "_total               " << (t.gemm + t.scatter) << " ms\n";
    return t;
}

void usage(const char* argv0) {
    std::cout
        << "Usage:\n"
        << "  " << argv0 << " stage9a [dump_root] [weight_root] [repeat] [warmup] [threads] [m_block]\n"
        << "  " << argv0 << " stage9b [dump_root] [weight_root] [repeat] [warmup] [threads] [m_block]\n"
        << "  " << argv0 << " stage9c [dump_root] [weight_root] [repeat] [warmup] [threads] [m_block]\n\n"
        << "Defaults:\n"
        << "  stage9a dump_root=dump/stage9_a/py_ref/latest weight_root=. repeat=1 warmup=0 threads=36 m_block=64\n"
        << "  stage9b dump_root=dump/stage9_b/py_ref/latest weight_root=. repeat=1 warmup=0 threads=36 m_block=64\n"
        << "  stage9c dump_root=dump/stage9_b/py_ref/latest weight_root=. repeat=1 warmup=0 threads=36 m_block=64\n";
}

int run_stage9a(const fs::path& dump_root, const fs::path& weight_root, int repeat, int warmup, int threads, int m_block) {
#if !FUXI_NOVA_ENABLE_SME
    std::cout << "FuxiNova Stage9-A requires FUXI_NOVA_ENABLE_SME=ON; local SME=OFF smoke exits before loading assets.\n";
    (void)dump_root;
    (void)weight_root;
    (void)repeat;
    (void)warmup;
    (void)threads;
    (void)m_block;
    return 0;
#else
    const fs::path rank_dir = find_dump_rank_dir(dump_root);
    std::cout << "FuxiNova Stage9-A GEMM-based patch/const embed bench\n";
    std::cout << "pipeline: normalized reset input -> im2col -> SME GEMM Conv2d -> bias bf16 -> LayerNorm -> h0; const_embed; h_start=h0+const_embed\n";
    std::cout << "dump_root=\"" << dump_root.string() << "\" rank_dir=\"" << rank_dir.string() << "\" weight_root=\"" << weight_root.string() << "\"\n";
    std::cout << "repeat=" << repeat << " warmup=" << warmup << " threads=" << threads << " m_block=" << m_block << "\n";

    const auto sme_info = fuxi_nova::kernels::sme::query_runtime();
    std::cout << "SME runtime_available=" << (sme_info.available ? "yes" : "no")
              << " svcntw=" << sme_info.svcntw
              << " bf16_lanes=" << sme_info.bf16_lanes << "\n";
    if (!sme_info.available) {
        throw std::runtime_error("SME runtime is not available");
    }

    const int patch_k_raw = kInputChannels * kPatch * kPatch;
    const int patch_k = (patch_k_raw + 1) & ~1;
    const int const_k = kConstChannels * kPatch * kPatch;
    std::string reason;
    if (!check_sme_shape(kTokens, m_block, kHidden, patch_k, sme_info.svcntw, reason)) {
        throw std::runtime_error("patch conv SME shape unsupported: " + reason);
    }
    if (!check_sme_shape(kTokens, m_block, kHidden, const_k, sme_info.svcntw, reason)) {
        throw std::runtime_error("const conv SME shape unsupported: " + reason);
    }

    const std::size_t input_count = static_cast<std::size_t>(kInputChannels) * kImageH * kImageW;
    const std::size_t const_count = static_cast<std::size_t>(kConstChannels) * kImageH * kImageW;
    const std::size_t hidden_count = static_cast<std::size_t>(kTokens) * kHidden;

    const auto load_begin = Clock::now();
    auto input = read_exact<float>(rank_dir / "001_decoder_input_reset_f32_InputNTCHW_1x1x85x1801x3600.bin", input_count);
    auto const_input = read_exact<float>(rank_dir / "002_const_f32_ConstNCHW_1x6x1801x3600.bin", const_count);
    auto h0_ref = read_exact<float>(rank_dir / "030_h0_f32_HiddenTokenMajor_80000x1536.bin", hidden_count);
    auto h_start_ref = read_exact<float>(rank_dir / "040_h_start_f32_HiddenTokenMajor_80000x1536.bin", hidden_count);
    std::cout << "  stage9a_load_dump_assets       " << ms_since(load_begin) << " ms\n";

    auto patch_w = read_exact<std::uint16_t>(weight_root / "weights" / "decoder_patch_embed_input_proj_weight.bin", static_cast<std::size_t>(kHidden) * kInputChannels * kPatch * kPatch);
    auto patch_b = read_exact<std::uint16_t>(weight_root / "weights" / "decoder_patch_embed_input_proj_bias.bin", kHidden);
    auto patch_norm = read_exact<float>(weight_root / "weights_f32" / "decoder_patch_embed_norm_weight.bin", kHidden);
    auto const_w = read_exact<std::uint16_t>(weight_root / "weights" / "decoder_const_embed_proj_weight.bin", static_cast<std::size_t>(kHidden) * kConstChannels * kPatch * kPatch);
    auto const_b = read_exact<std::uint16_t>(weight_root / "weights" / "decoder_const_embed_proj_bias.bin", kHidden);
    auto const_norm = read_exact<float>(weight_root / "weights_f32" / "decoder_const_embed_norm_weight.bin", kHidden);

    auto pack_begin = Clock::now();
    const auto patch_weight_packed = pack_conv_weight_for_sme(patch_w, kInputChannels, kHidden, kPatch, kPatch, patch_k);
    const auto const_weight_packed = pack_conv_weight_for_sme(const_w, kConstChannels, kHidden, kPatch, kPatch, const_k);
    std::cout << "  static_stage9a_pack_weights    " << ms_since(pack_begin) << " ms\n";

    std::vector<std::uint16_t> patch_im2col(static_cast<std::size_t>(kTokens) * patch_k);
    std::vector<std::uint16_t> const_im2col(static_cast<std::size_t>(kTokens) * const_k);
    std::vector<std::uint16_t> patch_gemm(hidden_count);
    std::vector<std::uint16_t> const_gemm(hidden_count);
    std::vector<std::uint16_t> patch_middle(hidden_count);
    std::vector<std::uint16_t> const_middle(hidden_count);
    std::vector<std::uint16_t> h0(hidden_count);
    std::vector<std::uint16_t> const_embed(hidden_count);
    std::vector<std::uint16_t> h_start(hidden_count);
    ProjectionScratch patch_scratch(threads, m_block, patch_k);
    ProjectionScratch const_scratch(threads, m_block, const_k);

    ConvTimings patch_total;
    ConvTimings const_total;
    double add_total = 0.0;
    for (int iter = 0; iter < warmup + repeat; ++iter) {
        const bool measured = iter >= warmup;
        std::cout << (measured ? "Measured" : "Warmup") << " iteration " << iter << "\n";
        const ConvTimings patch_t = run_conv_embed("stage9a_patch", input.data(), kInputChannels, patch_k, patch_weight_packed, patch_b, patch_norm, patch_im2col, patch_gemm, patch_middle, h0, threads, m_block, patch_scratch);
        const ConvTimings const_t = run_conv_embed("stage9a_const", const_input.data(), kConstChannels, const_k, const_weight_packed, const_b, const_norm, const_im2col, const_gemm, const_middle, const_embed, threads, m_block, const_scratch);
        const auto add_begin = Clock::now();
        add_bf16(h0, const_embed, h_start, threads);
        const double add_ms = ms_since(add_begin);
        std::cout << "  stage9a_h0_plus_const          " << add_ms << " ms\n";
        if (measured) {
            patch_total.im2col += patch_t.im2col;
            patch_total.gemm += patch_t.gemm;
            patch_total.bias += patch_t.bias;
            patch_total.layernorm += patch_t.layernorm;
            const_total.im2col += const_t.im2col;
            const_total.gemm += const_t.gemm;
            const_total.bias += const_t.bias;
            const_total.layernorm += const_t.layernorm;
            add_total += add_ms;
        }
    }
    const double denom = static_cast<double>(std::max(1, repeat));
    std::cout << "\nStage9-A aggregate average:\n";
    std::cout << "  stage9a_patch_total_avg       " << patch_total.total() / denom << " ms\n";
    std::cout << "  stage9a_const_total_avg       " << const_total.total() / denom << " ms\n";
    std::cout << "  stage9a_add_total_avg         " << add_total / denom << " ms\n";
    std::cout << "  stage9a_total_avg             " << (patch_total.total() + const_total.total() + add_total) / denom << " ms\n";
    std::cout << "  checksum_stage9a_h0           " << checksum_bf16(h0) << "\n";
    std::cout << "  checksum_stage9a_h_start      " << checksum_bf16(h_start) << "\n";

    print_check("stage9a_h0_vs_py", compare_to_f32([&](std::size_t i) { return bf16_to_f32(h0[i]); }, h0_ref.data(), hidden_count));
    print_check("stage9a_h_start_vs_py", compare_to_f32([&](std::size_t i) { return bf16_to_f32(h_start[i]); }, h_start_ref.data(), hidden_count));
    g_sink += checksum_bf16(h_start);
    return 0;
#endif
}

int run_stage9b(const fs::path& dump_root, const fs::path& weight_root, int repeat, int warmup, int threads, int m_block) {
#if !FUXI_NOVA_ENABLE_SME
    std::cout << "FuxiNova Stage9-B requires FUXI_NOVA_ENABLE_SME=ON; local SME=OFF smoke exits before loading assets.\n";
    (void)dump_root;
    (void)weight_root;
    (void)repeat;
    (void)warmup;
    (void)threads;
    (void)m_block;
    return 0;
#else
    const fs::path rank_dir = find_dump_rank_dir(dump_root);
    std::cout << "FuxiNova Stage9-B GEMM-based SmoothDeconv head bench\n";
    std::cout << "pipeline: final_h TokenMajor -> SME GEMM upper/lower deconv columns -> fixed-padding col2im scatter -> pred_output comparison\n";
    std::cout << "dump_root=\"" << dump_root.string() << "\" rank_dir=\"" << rank_dir.string() << "\" weight_root=\"" << weight_root.string() << "\"\n";
    std::cout << "repeat=" << repeat << " warmup=" << warmup << " threads=" << threads << " m_block=" << m_block << "\n";

    const auto sme_info = fuxi_nova::kernels::sme::query_runtime();
    std::cout << "SME runtime_available=" << (sme_info.available ? "yes" : "no")
              << " svcntw=" << sme_info.svcntw
              << " bf16_lanes=" << sme_info.bf16_lanes << "\n";
    if (!sme_info.available) {
        throw std::runtime_error("SME runtime is not available");
    }
    std::string reason;
    if (!check_sme_shape(kTokens, m_block, kUpperChannels * kDeconvKernel * kDeconvKernel, kHidden, sme_info.svcntw, reason)) {
        throw std::runtime_error("upper deconv SME shape unsupported: " + reason);
    }
    if (!check_sme_shape(kTokens, m_block, kLowerChannels * kDeconvKernel * kDeconvKernel, kHidden, sme_info.svcntw, reason)) {
        throw std::runtime_error("lower deconv SME shape unsupported: " + reason);
    }

    const std::size_t hidden_count = static_cast<std::size_t>(kTokens) * kHidden;
    const std::size_t output_count = static_cast<std::size_t>(kOutputChannels) * kImageH * kImageW;
    const auto load_begin = Clock::now();
    auto final_h_ref_input = read_exact<float>(rank_dir / "500_final_h_f32_HiddenTokenMajor_80000x1536.bin", hidden_count);
    auto output_ref = read_exact<float>(rank_dir / "600_pred_output_f32_OutputNCHW_1x85x1801x3600.bin", output_count);
    std::cout << "  stage9b_load_dump_assets       " << ms_since(load_begin) << " ms\n";

    auto upper_w = read_exact<std::uint16_t>(weight_root / "weights" / "decoder_pred_layer_upper_head_deconv_weight.bin", static_cast<std::size_t>(kHidden) * kUpperChannels * kDeconvKernel * kDeconvKernel);
    auto upper_b = read_exact<std::uint16_t>(weight_root / "weights" / "decoder_pred_layer_upper_head_deconv_bias.bin", kUpperChannels);
    auto lower_w = read_exact<std::uint16_t>(weight_root / "weights" / "decoder_pred_layer_lower_head_deconv_weight.bin", static_cast<std::size_t>(kHidden) * kLowerChannels * kDeconvKernel * kDeconvKernel);
    auto lower_b = read_exact<std::uint16_t>(weight_root / "weights" / "decoder_pred_layer_lower_head_deconv_bias.bin", kLowerChannels);

    std::vector<std::uint16_t> hidden(hidden_count);
    parallel_for_ranges(static_cast<int>((hidden_count + 65535) / 65536), threads, [&](int, int begin, int end) {
        const std::size_t b0 = static_cast<std::size_t>(begin) * 65536;
        const std::size_t b1 = std::min<std::size_t>(hidden_count, static_cast<std::size_t>(end) * 65536);
        for (std::size_t i = b0; i < b1; ++i) {
            hidden[i] = f32_to_bf16(final_h_ref_input[i]);
        }
    });
    final_h_ref_input.clear();
    final_h_ref_input.shrink_to_fit();

    const auto pack_begin = Clock::now();
    const auto upper_weight_packed = pack_deconv_weight_for_sme(upper_w, kHidden, kUpperChannels, kDeconvKernel, kDeconvKernel);
    const auto lower_weight_packed = pack_deconv_weight_for_sme(lower_w, kHidden, kLowerChannels, kDeconvKernel, kDeconvKernel);
    std::cout << "  static_stage9b_pack_weights    " << ms_since(pack_begin) << " ms\n";

    std::vector<std::uint16_t> upper_gemm(static_cast<std::size_t>(kTokens) * kUpperChannels * kDeconvKernel * kDeconvKernel);
    std::vector<std::uint16_t> lower_gemm(static_cast<std::size_t>(kTokens) * kLowerChannels * kDeconvKernel * kDeconvKernel);
    std::vector<float> output(output_count, 0.0f);
    ProjectionScratch scratch(threads, m_block, kHidden);

    double upper_gemm_total = 0.0;
    double upper_scatter_total = 0.0;
    double lower_gemm_total = 0.0;
    double lower_scatter_total = 0.0;
    for (int iter = 0; iter < warmup + repeat; ++iter) {
        const bool measured = iter >= warmup;
        std::cout << (measured ? "Measured" : "Warmup") << " iteration " << iter << "\n";
        const DeconvHeadTimings upper_t = run_deconv_head("stage9b_upper", hidden, upper_weight_packed, upper_b, kUpperChannels, 0, upper_gemm, output, threads, m_block, scratch);
        const DeconvHeadTimings lower_t = run_deconv_head("stage9b_lower", hidden, lower_weight_packed, lower_b, kLowerChannels, kUpperChannels, lower_gemm, output, threads, m_block, scratch);
        if (measured) {
            upper_gemm_total += upper_t.gemm;
            upper_scatter_total += upper_t.scatter;
            lower_gemm_total += lower_t.gemm;
            lower_scatter_total += lower_t.scatter;
        }
    }

    const double denom = static_cast<double>(std::max(1, repeat));
    std::cout << "\nStage9-B aggregate average:\n";
    std::cout << "  stage9b_upper_gemm_avg         " << upper_gemm_total / denom << " ms\n";
    std::cout << "  stage9b_upper_scatter_avg      " << upper_scatter_total / denom << " ms\n";
    std::cout << "  stage9b_lower_gemm_avg         " << lower_gemm_total / denom << " ms\n";
    std::cout << "  stage9b_lower_scatter_avg      " << lower_scatter_total / denom << " ms\n";
    std::cout << "  stage9b_total_avg              " << (upper_gemm_total + upper_scatter_total + lower_gemm_total + lower_scatter_total) / denom << " ms\n";
    std::cout << "  checksum_stage9b_output_f32    " << checksum_f32(output) << "\n";
    print_check("stage9b_output_workspace_f32_vs_py", compare_to_f32([&](std::size_t i) { return output[i]; }, output_ref.data(), output_count));
    print_check("stage9b_output_bf16_vs_py", compare_to_f32([&](std::size_t i) { return bf16_to_f32(f32_to_bf16(output[i])); }, output_ref.data(), output_count));
    g_sink += checksum_f32(output);
    return 0;
#endif
}

int run_stage9c(const fs::path& dump_root, const fs::path& weight_root, int repeat, int warmup, int threads, int m_block) {
#if !FUXI_NOVA_ENABLE_SME
    std::cout << "FuxiNova Stage9-C requires FUXI_NOVA_ENABLE_SME=ON; local SME=OFF smoke exits before loading assets.\n";
    (void)dump_root;
    (void)weight_root;
    (void)repeat;
    (void)warmup;
    (void)threads;
    (void)m_block;
    return 0;
#else
    const fs::path rank_dir = find_dump_rank_dir(dump_root);
    std::cout << "FuxiNova Stage9-C fused GEMM-based SmoothDeconv head bench\n";
    std::cout << "pipeline: final_h TokenMajor -> one SME GEMM for fused upper/lower deconv columns -> fixed-padding col2im scatter -> pred_output comparison\n";
    std::cout << "dump_root=\"" << dump_root.string() << "\" rank_dir=\"" << rank_dir.string() << "\" weight_root=\"" << weight_root.string() << "\"\n";
    std::cout << "repeat=" << repeat << " warmup=" << warmup << " threads=" << threads << " m_block=" << m_block << "\n";

    const auto sme_info = fuxi_nova::kernels::sme::query_runtime();
    std::cout << "SME runtime_available=" << (sme_info.available ? "yes" : "no")
              << " svcntw=" << sme_info.svcntw
              << " bf16_lanes=" << sme_info.bf16_lanes << "\n";
    if (!sme_info.available) {
        throw std::runtime_error("SME runtime is not available");
    }
    std::string reason;
    const int fused_cols = kOutputChannels * kDeconvKernel * kDeconvKernel;
    if (!check_sme_shape(kTokens, m_block, fused_cols, kHidden, sme_info.svcntw, reason)) {
        throw std::runtime_error("fused deconv SME shape unsupported: " + reason);
    }

    const std::size_t hidden_count = static_cast<std::size_t>(kTokens) * kHidden;
    const std::size_t output_count = static_cast<std::size_t>(kOutputChannels) * kImageH * kImageW;
    const auto load_begin = Clock::now();
    auto final_h_ref_input = read_exact<float>(rank_dir / "500_final_h_f32_HiddenTokenMajor_80000x1536.bin", hidden_count);
    auto output_ref = read_exact<float>(rank_dir / "600_pred_output_f32_OutputNCHW_1x85x1801x3600.bin", output_count);
    std::cout << "  stage9c_load_dump_assets       " << ms_since(load_begin) << " ms\n";

    auto upper_w = read_exact<std::uint16_t>(weight_root / "weights" / "decoder_pred_layer_upper_head_deconv_weight.bin", static_cast<std::size_t>(kHidden) * kUpperChannels * kDeconvKernel * kDeconvKernel);
    auto upper_b = read_exact<std::uint16_t>(weight_root / "weights" / "decoder_pred_layer_upper_head_deconv_bias.bin", kUpperChannels);
    auto lower_w = read_exact<std::uint16_t>(weight_root / "weights" / "decoder_pred_layer_lower_head_deconv_weight.bin", static_cast<std::size_t>(kHidden) * kLowerChannels * kDeconvKernel * kDeconvKernel);
    auto lower_b = read_exact<std::uint16_t>(weight_root / "weights" / "decoder_pred_layer_lower_head_deconv_bias.bin", kLowerChannels);

    std::vector<std::uint16_t> hidden(hidden_count);
    parallel_for_ranges(static_cast<int>((hidden_count + 65535) / 65536), threads, [&](int, int begin, int end) {
        const std::size_t b0 = static_cast<std::size_t>(begin) * 65536;
        const std::size_t b1 = std::min<std::size_t>(hidden_count, static_cast<std::size_t>(end) * 65536);
        for (std::size_t i = b0; i < b1; ++i) {
            hidden[i] = f32_to_bf16(final_h_ref_input[i]);
        }
    });
    final_h_ref_input.clear();
    final_h_ref_input.shrink_to_fit();

    const auto pack_begin = Clock::now();
    const auto fused_weight_packed = pack_fused_deconv_weight_for_sme(
        upper_w,
        lower_w,
        kHidden,
        kUpperChannels,
        kLowerChannels,
        kDeconvKernel,
        kDeconvKernel);
    const auto fused_bias = fuse_deconv_bias(upper_b, lower_b);
    std::cout << "  static_stage9c_pack_fused_weights " << ms_since(pack_begin) << " ms\n";

    std::vector<std::uint16_t> fused_gemm(static_cast<std::size_t>(kTokens) * fused_cols);
    std::vector<float> output(output_count, 0.0f);
    ProjectionScratch scratch(threads, m_block, kHidden);

    double gemm_total = 0.0;
    double scatter_total = 0.0;
    for (int iter = 0; iter < warmup + repeat; ++iter) {
        const bool measured = iter >= warmup;
        std::cout << (measured ? "Measured" : "Warmup") << " iteration " << iter << "\n";
        const DeconvHeadTimings fused_t = run_deconv_head("stage9c_fused", hidden, fused_weight_packed, fused_bias, kOutputChannels, 0, fused_gemm, output, threads, m_block, scratch);
        if (measured) {
            gemm_total += fused_t.gemm;
            scatter_total += fused_t.scatter;
        }
    }

    const double denom = static_cast<double>(std::max(1, repeat));
    std::cout << "\nStage9-C aggregate average:\n";
    std::cout << "  stage9c_fused_gemm_avg        " << gemm_total / denom << " ms\n";
    std::cout << "  stage9c_fused_scatter_avg     " << scatter_total / denom << " ms\n";
    std::cout << "  stage9c_total_avg             " << (gemm_total + scatter_total) / denom << " ms\n";
    std::cout << "  checksum_stage9c_output_f32   " << checksum_f32(output) << "\n";
    print_check("stage9c_output_workspace_f32_vs_py", compare_to_f32([&](std::size_t i) { return output[i]; }, output_ref.data(), output_count));
    print_check("stage9c_output_bf16_vs_py", compare_to_f32([&](std::size_t i) { return bf16_to_f32(f32_to_bf16(output[i])); }, output_ref.data(), output_count));
    g_sink += checksum_f32(output);
    return 0;
#endif
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help")) {
        usage(argv[0]);
        return 0;
    }
    const std::string mode = argc >= 2 ? argv[1] : "stage9a";
    fs::path dump_root;
    if (argc >= 3) {
        dump_root = argv[2];
    } else {
        dump_root = (mode == "stage9b" || mode == "stage9-b" || mode == "deconv" ||
                     mode == "stage9c" || mode == "stage9-c" || mode == "deconv-fused")
            ? fs::path("dump/stage9_b/py_ref/latest")
            : fs::path("dump/stage9_a/py_ref/latest");
    }
    const fs::path weight_root = argc >= 4 ? fs::path(argv[3]) : fs::path(".");
    const int repeat = argc >= 5 ? std::max(1, std::atoi(argv[4])) : 1;
    const int warmup = argc >= 6 ? std::max(0, std::atoi(argv[5])) : 0;
    const int threads = argc >= 7 ? std::max(1, std::atoi(argv[6])) : 36;
    const int m_block = argc >= 8 ? std::max(64, std::atoi(argv[7])) : 64;

    try {
        if (mode == "stage9a" || mode == "stage9-a" || mode == "conv") {
            return run_stage9a(dump_root, weight_root, repeat, warmup, threads, m_block);
        }
        if (mode == "stage9b" || mode == "stage9-b" || mode == "deconv") {
            return run_stage9b(dump_root, weight_root, repeat, warmup, threads, m_block);
        }
        if (mode == "stage9c" || mode == "stage9-c" || mode == "deconv-fused") {
            return run_stage9c(dump_root, weight_root, repeat, warmup, threads, m_block);
        }
        usage(argv[0]);
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
