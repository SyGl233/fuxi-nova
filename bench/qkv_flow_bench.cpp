#include "fuxi_nova/static_config.h"

#ifndef FUXI_NOVA_ENABLE_SVE
#define FUXI_NOVA_ENABLE_SVE 0
#endif

#if FUXI_NOVA_ENABLE_SVE
#include <arm_sve.h>
#endif

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

#if defined(__GNUC__) || defined(__clang__)
#define FUXI_NOVA_NOINLINE __attribute__((noinline))
#else
#define FUXI_NOVA_NOINLINE
#endif

#ifndef FUXI_NOVA_CMAKE_BUILD_TYPE
#define FUXI_NOVA_CMAKE_BUILD_TYPE "unknown"
#endif

#ifndef FUXI_NOVA_CXX_COMPILER_ID
#define FUXI_NOVA_CXX_COMPILER_ID "unknown"
#endif

#ifndef FUXI_NOVA_CXX_COMPILER_VERSION
#define FUXI_NOVA_CXX_COMPILER_VERSION "unknown"
#endif

#ifndef FUXI_NOVA_ENABLE_SME
#define FUXI_NOVA_ENABLE_SME 0
#endif

#ifndef FUXI_NOVA_ENABLE_KBLAS
#define FUXI_NOVA_ENABLE_KBLAS 0
#endif

#ifndef FUXI_NOVA_USE_OPENMP
#define FUXI_NOVA_USE_OPENMP 0
#endif

constexpr int kWindowsTotal = fuxi_nova::StaticConfig::kWindows;
constexpr int kValidTokens = fuxi_nova::StaticConfig::kWindowTokens;
constexpr int kPaddedTokens = fuxi_nova::StaticConfig::kWindowTokensPadded;
constexpr int kHeads = fuxi_nova::StaticConfig::kHeads;
constexpr int kHeadDim = fuxi_nova::StaticConfig::kHeadDim;
constexpr int kHalfDim = kHeadDim / 2;
constexpr float kRopeScale = 6.25f;
constexpr float kRopeTheta = 10000.0f;
volatile double g_benchmark_sink = 0.0;

struct PackedQkv {
    std::vector<std::uint16_t> q;
    std::vector<std::uint16_t> k;
    std::vector<std::uint16_t> v;
};

struct CompactQkv {
    std::vector<std::uint16_t> q;
    std::vector<std::uint16_t> k;
    std::vector<std::uint16_t> v;
};

std::size_t compact_elements(int windows);
std::size_t packed_elements(int windows);

class AlignedU16Buffer {
public:
    explicit AlignedU16Buffer(std::size_t count)
        : count_(count) {
        const std::size_t bytes = count_ * sizeof(std::uint16_t);
        if (posix_memalign(reinterpret_cast<void**>(&data_), 64, bytes) != 0 || data_ == nullptr) {
            std::cerr << "posix_memalign failed, count=" << count_ << " bytes=" << bytes << "\n";
            std::abort();
        }
    }

    AlignedU16Buffer(const AlignedU16Buffer&) = delete;
    AlignedU16Buffer& operator=(const AlignedU16Buffer&) = delete;

    ~AlignedU16Buffer() {
        std::free(data_);
    }

    std::uint16_t* data() {
        return data_;
    }

    const std::uint16_t* data() const {
        return data_;
    }

    std::size_t size() const {
        return count_;
    }

private:
    std::uint16_t* data_ = nullptr;
    std::size_t count_ = 0;
};

struct RawCompactQkv {
    explicit RawCompactQkv(int windows)
        : q(compact_elements(windows)),
          k(compact_elements(windows)),
          v(compact_elements(windows)) {}

    AlignedU16Buffer q;
    AlignedU16Buffer k;
    AlignedU16Buffer v;
};

struct RawPackedQkv {
    explicit RawPackedQkv(int windows)
        : q(packed_elements(windows)),
          k(packed_elements(windows)),
          v(packed_elements(windows)) {}

    AlignedU16Buffer q;
    AlignedU16Buffer k;
    AlignedU16Buffer v;
};

struct Timings {
    double rope_ms = 0.0;
    double pack_q_ms = 0.0;
    double pack_k_ms = 0.0;
    double pack_v_ms = 0.0;
    double rope_pack_qk_ms = 0.0;
    double total_ms = 0.0;
};

struct CheckStats {
    float max_abs = 0.0f;
    float max_rel_pct = 0.0f;
    int mismatched_bits = 0;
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

double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

std::size_t compact_elements(int windows) {
    return static_cast<std::size_t>(windows) * kValidTokens * kHeads * kHeadDim;
}

std::size_t packed_elements(int windows) {
    return static_cast<std::size_t>(windows) * kHeads * kPaddedTokens * kHeadDim;
}

std::size_t compact_index(int window, int token, int head, int dim) {
    return (((static_cast<std::size_t>(window) * kValidTokens + token) * kHeads + head) * kHeadDim + dim);
}

std::size_t packed_index(int window, int head, int token, int dim) {
    return (((static_cast<std::size_t>(window) * kHeads + head) * kPaddedTokens + token) * kHeadDim + dim);
}

class ThreadTeam {
public:
    explicit ThreadTeam(int threads)
        : threads_(std::max(1, threads)) {
        if (threads_ == 1) {
            return;
        }

        workers_.reserve(static_cast<std::size_t>(threads_));
        for (int tid = 0; tid < threads_; ++tid) {
            workers_.emplace_back([this, tid]() {
                worker_loop(tid);
            });
        }
    }

    ThreadTeam(const ThreadTeam&) = delete;
    ThreadTeam& operator=(const ThreadTeam&) = delete;

    ~ThreadTeam() {
        if (threads_ == 1) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
            ++generation_;
        }
        cv_start_.notify_all();
        for (std::thread& worker : workers_) {
            worker.join();
        }
    }

    void run(int windows, const std::function<void(int, int)>& fn) {
        if (threads_ == 1) {
            fn(0, windows);
            return;
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            windows_ = windows;
            task_ = fn;
            finished_ = 0;
            ++generation_;
        }
        cv_start_.notify_all();

        std::unique_lock<std::mutex> lock(mutex_);
        cv_done_.wait(lock, [this]() {
            return finished_ == threads_;
        });
    }

private:
    void worker_loop(int tid) {
        int seen_generation = 0;
        while (true) {
            std::function<void(int, int)> task;
            int begin = 0;
            int end = 0;
            int current_generation = 0;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_start_.wait(lock, [this, seen_generation]() {
                    return stop_ || generation_ != seen_generation;
                });
                if (stop_) {
                    return;
                }
                current_generation = generation_;
                task = task_;
                begin = (windows_ * tid) / threads_;
                end = (windows_ * (tid + 1)) / threads_;
            }

            task(begin, end);

            {
                std::lock_guard<std::mutex> lock(mutex_);
                ++finished_;
                if (finished_ == threads_) {
                    cv_done_.notify_one();
                }
            }
            seen_generation = current_generation;
        }
    }

    int threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::function<void(int, int)> task_;
    int windows_ = 0;
    int generation_ = 0;
    int finished_ = 0;
    bool stop_ = false;
};

std::uint16_t deterministic_bf16(std::size_t index, std::uint32_t seed) {
    std::uint32_t x = static_cast<std::uint32_t>(index);
    x ^= seed * 0x9E3779B9U;
    x = x * 1664525U + 1013904223U;
    x ^= x >> 16;
    const float unit = static_cast<float>(x & 0xFFFFU) / 65535.0f;
    return f32_to_bf16((unit - 0.5f) * 0.25f);
}

void fill_compact(std::vector<std::uint16_t>& data, std::uint32_t seed) {
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = deterministic_bf16(i, seed);
    }
}

CompactQkv make_compact_qkv(int windows) {
    CompactQkv qkv;
    qkv.q.resize(compact_elements(windows));
    qkv.k.resize(compact_elements(windows));
    qkv.v.resize(compact_elements(windows));
    fill_compact(qkv.q, 101);
    fill_compact(qkv.k, 211);
    fill_compact(qkv.v, 307);
    return qkv;
}

PackedQkv make_packed_qkv(int windows) {
    PackedQkv qkv;
    qkv.q.resize(packed_elements(windows));
    qkv.k.resize(packed_elements(windows));
    qkv.v.resize(packed_elements(windows));
    return qkv;
}

void fill_compact_raw_parallel(RawCompactQkv& qkv, int windows, ThreadTeam& team) {
    const std::size_t window_values = static_cast<std::size_t>(kValidTokens) * kHeads * kHeadDim;
    team.run(windows, [&](int begin, int end) {
        for (int window = begin; window < end; ++window) {
            const std::size_t base = static_cast<std::size_t>(window) * window_values;
            for (std::size_t i = 0; i < window_values; ++i) {
                const std::size_t idx = base + i;
                qkv.q.data()[idx] = deterministic_bf16(idx, 101);
                qkv.k.data()[idx] = deterministic_bf16(idx, 211);
                qkv.v.data()[idx] = deterministic_bf16(idx, 307);
            }
        }
    });
}

void build_freqs(int windows, std::vector<float>& cos_values, std::vector<float>& sin_values) {
    const int positions = windows * kValidTokens;
    cos_values.resize(static_cast<std::size_t>(positions) * kHalfDim);
    sin_values.resize(static_cast<std::size_t>(positions) * kHalfDim);

    float inv_freq[kHalfDim];
    for (int d = 0; d < kHalfDim; ++d) {
        inv_freq[d] = 1.0f / std::pow(kRopeTheta, (2.0f * static_cast<float>(d)) / static_cast<float>(kHeadDim));
    }

    for (int pos = 0; pos < positions; ++pos) {
        const float t = static_cast<float>(pos) / kRopeScale;
        for (int d = 0; d < kHalfDim; ++d) {
            const float phase = t * inv_freq[d];
            cos_values[static_cast<std::size_t>(pos) * kHalfDim + d] = std::cos(phase);
            sin_values[static_cast<std::size_t>(pos) * kHalfDim + d] = std::sin(phase);
        }
    }
}

FUXI_NOVA_NOINLINE void apply_rope_compact_inplace(
    std::uint16_t* q,
    std::uint16_t* k,
    const float* cos_values,
    const float* sin_values,
    int window_begin,
    int window_end) {
    for (int window = window_begin; window < window_end; ++window) {
        for (int token = 0; token < kValidTokens; ++token) {
            const int pos = window * kValidTokens + token;
            const float* cos_row = cos_values + static_cast<std::size_t>(pos) * kHalfDim;
            const float* sin_row = sin_values + static_cast<std::size_t>(pos) * kHalfDim;
            for (int head = 0; head < kHeads; ++head) {
                const std::size_t base = compact_index(window, token, head, 0);
                for (int d = 0; d < kHalfDim; ++d) {
                    const int real_dim = 2 * d;
                    const int imag_dim = real_dim + 1;
                    const float c = cos_row[d];
                    const float s = sin_row[d];

                    const float qr = bf16_to_f32(q[base + real_dim]);
                    const float qi = bf16_to_f32(q[base + imag_dim]);
                    const float kr = bf16_to_f32(k[base + real_dim]);
                    const float ki = bf16_to_f32(k[base + imag_dim]);

                    q[base + real_dim] = f32_to_bf16(qr * c - qi * s);
                    q[base + imag_dim] = f32_to_bf16(qr * s + qi * c);
                    k[base + real_dim] = f32_to_bf16(kr * c - ki * s);
                    k[base + imag_dim] = f32_to_bf16(kr * s + ki * c);
                }
            }
        }
    }
}

#if FUXI_NOVA_ENABLE_SVE
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)
#error "The SVE RoPE benchmark assumes little-endian bf16 pair packing."
#endif

// Compact RoPE stores each complex pair as two adjacent bf16 values:
// low16(real) | high16(imag). Treating the pair as u32 lets SVE rotate
// multiple complex pairs while preserving the scalar bf16 rounding rule.
svfloat32_t bf16_pair_real_to_f32(svbool_t pg, svuint32_t pair_bits) {
    const svuint32_t real_bits = svlsl_n_u32_x(pg, svand_n_u32_x(pg, pair_bits, 0x0000FFFFU), 16);
    return svreinterpret_f32_u32(real_bits);
}

svfloat32_t bf16_pair_imag_to_f32(svbool_t pg, svuint32_t pair_bits) {
    const svuint32_t imag_bits = svand_n_u32_x(pg, pair_bits, 0xFFFF0000U);
    return svreinterpret_f32_u32(imag_bits);
}

svuint32_t f32_to_bf16_pair_bits(svbool_t pg, svfloat32_t real, svfloat32_t imag) {
    const svuint32_t real_bits = svreinterpret_u32_f32(real);
    const svuint32_t imag_bits = svreinterpret_u32_f32(imag);

    const svuint32_t real_lsb = svand_n_u32_x(pg, svlsr_n_u32_x(pg, real_bits, 16), 1U);
    const svuint32_t imag_lsb = svand_n_u32_x(pg, svlsr_n_u32_x(pg, imag_bits, 16), 1U);
    const svuint32_t real_bias = svadd_n_u32_x(pg, real_lsb, 0x7FFFU);
    const svuint32_t imag_bias = svadd_n_u32_x(pg, imag_lsb, 0x7FFFU);

    const svuint32_t real_bf16 = svlsr_n_u32_x(pg, svadd_u32_x(pg, real_bits, real_bias), 16);
    const svuint32_t imag_bf16 = svlsr_n_u32_x(pg, svadd_u32_x(pg, imag_bits, imag_bias), 16);
    return svorr_u32_x(
        pg,
        svand_n_u32_x(pg, real_bf16, 0x0000FFFFU),
        svlsl_n_u32_x(pg, svand_n_u32_x(pg, imag_bf16, 0x0000FFFFU), 16));
}

svuint32_t rotate_rope_pair_vector_sve(
    svbool_t pg,
    svuint32_t pair_bits,
    svfloat32_t cos_values,
    svfloat32_t sin_values) {
    const svfloat32_t real = bf16_pair_real_to_f32(pg, pair_bits);
    const svfloat32_t imag = bf16_pair_imag_to_f32(pg, pair_bits);
    const svfloat32_t real_cos = svmul_f32_x(pg, real, cos_values);
    const svfloat32_t imag_sin = svmul_f32_x(pg, imag, sin_values);
    const svfloat32_t real_sin = svmul_f32_x(pg, real, sin_values);
    const svfloat32_t imag_cos = svmul_f32_x(pg, imag, cos_values);
    const svfloat32_t rotated_real = svsub_f32_x(pg, real_cos, imag_sin);
    const svfloat32_t rotated_imag = svadd_f32_x(pg, real_sin, imag_cos);
    return f32_to_bf16_pair_bits(pg, rotated_real, rotated_imag);
}

FUXI_NOVA_NOINLINE void apply_rope_compact_inplace_sve(
    std::uint16_t* q,
    std::uint16_t* k,
    const float* cos_values,
    const float* sin_values,
    int window_begin,
    int window_end) {
    static_assert(kHeadDim == 64, "This Stage3.4 SVE RoPE kernel is specialized for head_dim=64.");
    static_assert(kHalfDim == 32, "This Stage3.4 SVE RoPE kernel is specialized for 32 complex RoPE pairs.");

    const int vl_pairs = static_cast<int>(svcntw());
    for (int window = window_begin; window < window_end; ++window) {
        for (int token = 0; token < kValidTokens; ++token) {
            const int pos = window * kValidTokens + token;
            const float* cos_row = cos_values + static_cast<std::size_t>(pos) * kHalfDim;
            const float* sin_row = sin_values + static_cast<std::size_t>(pos) * kHalfDim;
            for (int head = 0; head < kHeads; ++head) {
                const std::size_t base = compact_index(window, token, head, 0);
                std::uint32_t* q_pairs = reinterpret_cast<std::uint32_t*>(q + base);
                std::uint32_t* k_pairs = reinterpret_cast<std::uint32_t*>(k + base);

                for (int pair = 0; pair < kHalfDim; pair += vl_pairs) {
                    const svbool_t pg = svwhilelt_b32(pair, kHalfDim);
                    const svfloat32_t cos_vec = svld1_f32(pg, cos_row + pair);
                    const svfloat32_t sin_vec = svld1_f32(pg, sin_row + pair);

                    const svuint32_t q_out = rotate_rope_pair_vector_sve(
                        pg, svld1_u32(pg, q_pairs + pair), cos_vec, sin_vec);
                    const svuint32_t k_out = rotate_rope_pair_vector_sve(
                        pg, svld1_u32(pg, k_pairs + pair), cos_vec, sin_vec);
                    svst1_u32(pg, q_pairs + pair, q_out);
                    svst1_u32(pg, k_pairs + pair, k_out);
                }
            }
        }
    }
}
#else
FUXI_NOVA_NOINLINE void apply_rope_compact_inplace_sve(
    std::uint16_t*,
    std::uint16_t*,
    const float*,
    const float*,
    int,
    int) {
    std::cerr << "apply_rope_compact_inplace_sve called, but FUXI_NOVA_ENABLE_SVE=OFF\n";
    std::abort();
}
#endif

FUXI_NOVA_NOINLINE void pack_attention_from_compact(
    const std::uint16_t* src,
    std::uint16_t* dst,
    int window_begin,
    int window_end) {
    const std::uint16_t zero = f32_to_bf16(0.0f);
    for (int window = window_begin; window < window_end; ++window) {
        for (int head = 0; head < kHeads; ++head) {
            for (int token = 0; token < kValidTokens; ++token) {
                const std::uint16_t* src_row = src + compact_index(window, token, head, 0);
                std::uint16_t* dst_row = dst + packed_index(window, head, token, 0);
                std::memcpy(dst_row, src_row, static_cast<std::size_t>(kHeadDim) * sizeof(std::uint16_t));
            }
            for (int token = kValidTokens; token < kPaddedTokens; ++token) {
                std::uint16_t* dst_row = dst + packed_index(window, head, token, 0);
                std::fill(dst_row, dst_row + kHeadDim, zero);
            }
        }
    }
}

FUXI_NOVA_NOINLINE void rope_pack_qk_from_compact(
    const std::uint16_t* q,
    const std::uint16_t* k,
    std::uint16_t* q_packed,
    std::uint16_t* k_packed,
    const float* cos_values,
    const float* sin_values,
    int window_begin,
    int window_end) {
    const std::uint16_t zero = f32_to_bf16(0.0f);
    for (int window = window_begin; window < window_end; ++window) {
        for (int head = 0; head < kHeads; ++head) {
            for (int token = 0; token < kValidTokens; ++token) {
                const int pos = window * kValidTokens + token;
                const float* cos_row = cos_values + static_cast<std::size_t>(pos) * kHalfDim;
                const float* sin_row = sin_values + static_cast<std::size_t>(pos) * kHalfDim;
                const std::size_t src_base = compact_index(window, token, head, 0);
                const std::size_t dst_base = packed_index(window, head, token, 0);

                for (int d = 0; d < kHalfDim; ++d) {
                    const int real_dim = 2 * d;
                    const int imag_dim = real_dim + 1;
                    const float c = cos_row[d];
                    const float s = sin_row[d];

                    const float qr = bf16_to_f32(q[src_base + real_dim]);
                    const float qi = bf16_to_f32(q[src_base + imag_dim]);
                    const float kr = bf16_to_f32(k[src_base + real_dim]);
                    const float ki = bf16_to_f32(k[src_base + imag_dim]);

                    q_packed[dst_base + real_dim] = f32_to_bf16(qr * c - qi * s);
                    q_packed[dst_base + imag_dim] = f32_to_bf16(qr * s + qi * c);
                    k_packed[dst_base + real_dim] = f32_to_bf16(kr * c - ki * s);
                    k_packed[dst_base + imag_dim] = f32_to_bf16(kr * s + ki * c);
                }
            }
            for (int token = kValidTokens; token < kPaddedTokens; ++token) {
                std::uint16_t* q_row = q_packed + packed_index(window, head, token, 0);
                std::uint16_t* k_row = k_packed + packed_index(window, head, token, 0);
                std::fill(q_row, q_row + kHeadDim, zero);
                std::fill(k_row, k_row + kHeadDim, zero);
            }
        }
    }
}

void apply_rope_compact_inplace_parallel(
    std::uint16_t* q,
    std::uint16_t* k,
    const float* cos_values,
    const float* sin_values,
    int windows,
    ThreadTeam& team) {
    team.run(windows, [&](int begin, int end) {
        apply_rope_compact_inplace(q, k, cos_values, sin_values, begin, end);
    });
}

void apply_rope_compact_inplace_sve_parallel(
    std::uint16_t* q,
    std::uint16_t* k,
    const float* cos_values,
    const float* sin_values,
    int windows,
    ThreadTeam& team) {
    team.run(windows, [&](int begin, int end) {
        apply_rope_compact_inplace_sve(q, k, cos_values, sin_values, begin, end);
    });
}

void pack_attention_from_compact_parallel(
    const std::uint16_t* src,
    std::uint16_t* dst,
    int windows,
    ThreadTeam& team) {
    team.run(windows, [&](int begin, int end) {
        pack_attention_from_compact(src, dst, begin, end);
    });
}

void rope_pack_qk_from_compact_parallel(
    const std::uint16_t* q,
    const std::uint16_t* k,
    std::uint16_t* q_packed,
    std::uint16_t* k_packed,
    const float* cos_values,
    const float* sin_values,
    int windows,
    ThreadTeam& team) {
    team.run(windows, [&](int begin, int end) {
        rope_pack_qk_from_compact(q, k, q_packed, k_packed, cos_values, sin_values, begin, end);
    });
}

FUXI_NOVA_NOINLINE double sparse_checksum_bf16(const std::uint16_t* data, std::size_t count) {
    double sum = 0.0;
    const std::size_t step = std::max<std::size_t>(1, count / 4096);
    for (std::size_t i = 0; i < count; i += step) {
        sum += bf16_to_f32(data[i]);
    }
    return sum;
}

void consume_packed(const PackedQkv& qkv) {
    g_benchmark_sink += sparse_checksum_bf16(qkv.q.data(), qkv.q.size());
    g_benchmark_sink += sparse_checksum_bf16(qkv.k.data(), qkv.k.size());
    g_benchmark_sink += sparse_checksum_bf16(qkv.v.data(), qkv.v.size());
}

void consume_compact(const CompactQkv& qkv) {
    g_benchmark_sink += sparse_checksum_bf16(qkv.q.data(), qkv.q.size());
    g_benchmark_sink += sparse_checksum_bf16(qkv.k.data(), qkv.k.size());
    g_benchmark_sink += sparse_checksum_bf16(qkv.v.data(), qkv.v.size());
}

void consume_raw_packed(const RawPackedQkv& qkv) {
    g_benchmark_sink += sparse_checksum_bf16(qkv.q.data(), qkv.q.size());
    g_benchmark_sink += sparse_checksum_bf16(qkv.k.data(), qkv.k.size());
    g_benchmark_sink += sparse_checksum_bf16(qkv.v.data(), qkv.v.size());
}

Timings run_explicit_pipeline(
    CompactQkv& compact,
    PackedQkv& packed,
    const float* cos_values,
    const float* sin_values,
    int windows,
    ThreadTeam& team,
    int repeat) {
    Timings timing;
    for (int i = 0; i < repeat; ++i) {
        const auto total_begin = Clock::now();
        const auto rope_begin = Clock::now();
        apply_rope_compact_inplace_parallel(
            compact.q.data(), compact.k.data(), cos_values, sin_values, windows, team);
        const auto rope_end = Clock::now();
        pack_attention_from_compact_parallel(compact.q.data(), packed.q.data(), windows, team);
        const auto pack_q_end = Clock::now();
        pack_attention_from_compact_parallel(compact.k.data(), packed.k.data(), windows, team);
        const auto pack_k_end = Clock::now();
        pack_attention_from_compact_parallel(compact.v.data(), packed.v.data(), windows, team);
        const auto pack_v_end = Clock::now();

        timing.rope_ms += elapsed_ms(rope_begin, rope_end);
        timing.pack_q_ms += elapsed_ms(rope_end, pack_q_end);
        timing.pack_k_ms += elapsed_ms(pack_q_end, pack_k_end);
        timing.pack_v_ms += elapsed_ms(pack_k_end, pack_v_end);
        timing.total_ms += elapsed_ms(total_begin, pack_v_end);
    }

    const double inv = 1.0 / static_cast<double>(repeat);
    timing.rope_ms *= inv;
    timing.pack_q_ms *= inv;
    timing.pack_k_ms *= inv;
    timing.pack_v_ms *= inv;
    timing.total_ms *= inv;
    consume_packed(packed);
    return timing;
}

Timings run_explicit_sve_pipeline(
    CompactQkv& compact,
    PackedQkv& packed,
    const float* cos_values,
    const float* sin_values,
    int windows,
    ThreadTeam& team,
    int repeat) {
    Timings timing;
    for (int i = 0; i < repeat; ++i) {
        const auto total_begin = Clock::now();
        const auto rope_begin = Clock::now();
        apply_rope_compact_inplace_sve_parallel(
            compact.q.data(), compact.k.data(), cos_values, sin_values, windows, team);
        const auto rope_end = Clock::now();
        pack_attention_from_compact_parallel(compact.q.data(), packed.q.data(), windows, team);
        const auto pack_q_end = Clock::now();
        pack_attention_from_compact_parallel(compact.k.data(), packed.k.data(), windows, team);
        const auto pack_k_end = Clock::now();
        pack_attention_from_compact_parallel(compact.v.data(), packed.v.data(), windows, team);
        const auto pack_v_end = Clock::now();

        timing.rope_ms += elapsed_ms(rope_begin, rope_end);
        timing.pack_q_ms += elapsed_ms(rope_end, pack_q_end);
        timing.pack_k_ms += elapsed_ms(pack_q_end, pack_k_end);
        timing.pack_v_ms += elapsed_ms(pack_k_end, pack_v_end);
        timing.total_ms += elapsed_ms(total_begin, pack_v_end);
    }

    const double inv = 1.0 / static_cast<double>(repeat);
    timing.rope_ms *= inv;
    timing.pack_q_ms *= inv;
    timing.pack_k_ms *= inv;
    timing.pack_v_ms *= inv;
    timing.total_ms *= inv;
    consume_packed(packed);
    return timing;
}

Timings run_fused_rope_pack_pipeline(
    const CompactQkv& compact,
    PackedQkv& packed,
    const float* cos_values,
    const float* sin_values,
    int windows,
    ThreadTeam& team,
    int repeat) {
    Timings timing;
    for (int i = 0; i < repeat; ++i) {
        const auto total_begin = Clock::now();
        const auto qk_begin = Clock::now();
        rope_pack_qk_from_compact_parallel(
            compact.q.data(), compact.k.data(),
            packed.q.data(), packed.k.data(),
            cos_values, sin_values, windows, team);
        const auto qk_end = Clock::now();
        pack_attention_from_compact_parallel(compact.v.data(), packed.v.data(), windows, team);
        const auto v_end = Clock::now();

        timing.rope_pack_qk_ms += elapsed_ms(qk_begin, qk_end);
        timing.pack_v_ms += elapsed_ms(qk_end, v_end);
        timing.total_ms += elapsed_ms(total_begin, v_end);
    }

    const double inv = 1.0 / static_cast<double>(repeat);
    timing.rope_pack_qk_ms *= inv;
    timing.pack_v_ms *= inv;
    timing.total_ms *= inv;
    consume_packed(packed);
    return timing;
}

Timings run_pack_only_pipeline(
    const CompactQkv& compact,
    PackedQkv& packed,
    int windows,
    ThreadTeam& team,
    int repeat) {
    Timings timing;
    for (int i = 0; i < repeat; ++i) {
        const auto total_begin = Clock::now();
        pack_attention_from_compact_parallel(compact.q.data(), packed.q.data(), windows, team);
        const auto pack_q_end = Clock::now();
        pack_attention_from_compact_parallel(compact.k.data(), packed.k.data(), windows, team);
        const auto pack_k_end = Clock::now();
        pack_attention_from_compact_parallel(compact.v.data(), packed.v.data(), windows, team);
        const auto pack_v_end = Clock::now();

        timing.pack_q_ms += elapsed_ms(total_begin, pack_q_end);
        timing.pack_k_ms += elapsed_ms(pack_q_end, pack_k_end);
        timing.pack_v_ms += elapsed_ms(pack_k_end, pack_v_end);
        timing.total_ms += elapsed_ms(total_begin, pack_v_end);
    }

    const double inv = 1.0 / static_cast<double>(repeat);
    timing.pack_q_ms *= inv;
    timing.pack_k_ms *= inv;
    timing.pack_v_ms *= inv;
    timing.total_ms *= inv;
    consume_packed(packed);
    return timing;
}

Timings run_pack_only_raw_pipeline(
    const RawCompactQkv& compact,
    RawPackedQkv& packed,
    int windows,
    ThreadTeam& team,
    int repeat) {
    Timings timing;
    for (int i = 0; i < repeat; ++i) {
        const auto total_begin = Clock::now();
        pack_attention_from_compact_parallel(compact.q.data(), packed.q.data(), windows, team);
        const auto pack_q_end = Clock::now();
        pack_attention_from_compact_parallel(compact.k.data(), packed.k.data(), windows, team);
        const auto pack_k_end = Clock::now();
        pack_attention_from_compact_parallel(compact.v.data(), packed.v.data(), windows, team);
        const auto pack_v_end = Clock::now();

        timing.pack_q_ms += elapsed_ms(total_begin, pack_q_end);
        timing.pack_k_ms += elapsed_ms(pack_q_end, pack_k_end);
        timing.pack_v_ms += elapsed_ms(pack_k_end, pack_v_end);
        timing.total_ms += elapsed_ms(total_begin, pack_v_end);
    }

    const double inv = 1.0 / static_cast<double>(repeat);
    timing.pack_q_ms *= inv;
    timing.pack_k_ms *= inv;
    timing.pack_v_ms *= inv;
    timing.total_ms *= inv;
    consume_raw_packed(packed);
    return timing;
}

Timings run_rope_only_pipeline(
    CompactQkv& compact,
    const float* cos_values,
    const float* sin_values,
    int windows,
    ThreadTeam& team,
    int repeat) {
    Timings timing;
    for (int i = 0; i < repeat; ++i) {
        const auto begin = Clock::now();
        apply_rope_compact_inplace_parallel(
            compact.q.data(), compact.k.data(), cos_values, sin_values, windows, team);
        const auto end = Clock::now();

        timing.rope_ms += elapsed_ms(begin, end);
        timing.total_ms += elapsed_ms(begin, end);
    }

    const double inv = 1.0 / static_cast<double>(repeat);
    timing.rope_ms *= inv;
    timing.total_ms *= inv;
    consume_compact(compact);
    return timing;
}

Timings run_rope_only_sve_pipeline(
    CompactQkv& compact,
    const float* cos_values,
    const float* sin_values,
    int windows,
    ThreadTeam& team,
    int repeat) {
    Timings timing;
    for (int i = 0; i < repeat; ++i) {
        const auto begin = Clock::now();
        apply_rope_compact_inplace_sve_parallel(
            compact.q.data(), compact.k.data(), cos_values, sin_values, windows, team);
        const auto end = Clock::now();

        timing.rope_ms += elapsed_ms(begin, end);
        timing.total_ms += elapsed_ms(begin, end);
    }

    const double inv = 1.0 / static_cast<double>(repeat);
    timing.rope_ms *= inv;
    timing.total_ms *= inv;
    consume_compact(compact);
    return timing;
}

CheckStats compare_bf16(const std::vector<std::uint16_t>& got, const std::vector<std::uint16_t>& ref) {
    CheckStats stats;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i] != ref[i]) {
            ++stats.mismatched_bits;
        }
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
    }
    return stats;
}

void print_timing_line(const char* name, double ms) {
    std::cout << "  " << std::left << std::setw(32) << name
              << std::right << std::fixed << std::setprecision(6) << ms << " ms\n";
}

void print_check_line(const char* name, const CheckStats& stats) {
    std::cout << "  " << std::left << std::setw(8) << name
              << " max_abs=" << std::right << std::fixed << std::setprecision(6) << stats.max_abs
              << " max_rel=" << stats.max_rel_pct << "%"
              << " mismatched_bits=" << stats.mismatched_bits
              << " nonfinite=" << stats.nonfinite << "\n";
}

void print_size_summary(int windows) {
    const double compact_mb_one = static_cast<double>(compact_elements(windows) * sizeof(std::uint16_t)) / (1024.0 * 1024.0);
    const double packed_mb_one = static_cast<double>(packed_elements(windows) * sizeof(std::uint16_t)) / (1024.0 * 1024.0);
    const double compact_full_one = static_cast<double>(compact_elements(kWindowsTotal) * sizeof(std::uint16_t)) / (1024.0 * 1024.0);
    const double packed_full_one = static_cast<double>(packed_elements(kWindowsTotal) * sizeof(std::uint16_t)) / (1024.0 * 1024.0);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "size: compact_one_q=" << compact_mb_one << " MiB"
              << " packed_one_q=" << packed_mb_one << " MiB"
              << " compact_qkv=" << compact_mb_one * 3.0 << " MiB"
              << " packed_qkv=" << packed_mb_one * 3.0 << " MiB\n";
    std::cout << "full-model equivalent: compact_one_q=" << compact_full_one << " MiB"
              << " packed_one_q=" << packed_full_one << " MiB"
              << " compact_qkv=" << compact_full_one * 3.0 << " MiB"
              << " packed_qkv=" << packed_full_one * 3.0 << " MiB\n";
}

void print_derived(const char* label, const Timings& timing, int windows) {
    const double scale_to_full = static_cast<double>(kWindowsTotal) / static_cast<double>(windows);
    const double packed_qkv_bytes = static_cast<double>(packed_elements(windows) * 3 * sizeof(std::uint16_t));
    const double packed_qkv_gb_per_s = packed_qkv_bytes / (timing.total_ms * 1.0e6);

    std::cout << label << " derived:\n";
    std::cout << "  scaled_full_128w_total_ms=" << timing.total_ms * scale_to_full << "\n";
    std::cout << "  packed_qkv_write_approx_GB/s=" << packed_qkv_gb_per_s << "\n";
}

void print_pack_derived(const char* label, const Timings& timing, int windows) {
    const double scale_to_full = static_cast<double>(kWindowsTotal) / static_cast<double>(windows);
    const double compact_one_bytes = static_cast<double>(compact_elements(windows) * sizeof(std::uint16_t));
    const double packed_one_bytes = static_cast<double>(packed_elements(windows) * sizeof(std::uint16_t));
    const double qkv_rw_bytes = 3.0 * (compact_one_bytes + packed_one_bytes);
    const double qkv_write_bytes = 3.0 * packed_one_bytes;

    std::cout << label << " derived:\n";
    std::cout << "  scaled_full_128w_total_ms=" << timing.total_ms * scale_to_full << "\n";
    std::cout << "  qkv_read_write_approx_GB/s=" << qkv_rw_bytes / (timing.total_ms * 1.0e6) << "\n";
    std::cout << "  packed_qkv_write_approx_GB/s=" << qkv_write_bytes / (timing.total_ms * 1.0e6) << "\n";
}

void print_rope_derived(const char* label, const Timings& timing, int windows) {
    const double scale_to_full = static_cast<double>(kWindowsTotal) / static_cast<double>(windows);
    const double compact_one_bytes = static_cast<double>(compact_elements(windows) * sizeof(std::uint16_t));
    const double qk_read_write_bytes = 4.0 * compact_one_bytes;
    const double rotated_pairs = static_cast<double>(windows) * kValidTokens * kHeads * kHalfDim * 2.0;

    std::cout << label << " derived:\n";
    std::cout << "  scaled_full_128w_total_ms=" << timing.total_ms * scale_to_full << "\n";
    std::cout << "  qk_read_write_approx_GB/s=" << qk_read_write_bytes / (timing.total_ms * 1.0e6) << "\n";
    std::cout << "  rotated_qk_complex_pairs_M/s=" << rotated_pairs / (timing.total_ms * 1.0e3) << "\n";
}

void print_build_config() {
    std::cout << "build_config:\n";
    std::cout << "  CMAKE_BUILD_TYPE=" << FUXI_NOVA_CMAKE_BUILD_TYPE << "\n";
    std::cout << "  CXX_COMPILER_ID=" << FUXI_NOVA_CXX_COMPILER_ID << "\n";
    std::cout << "  CXX_COMPILER_VERSION=" << FUXI_NOVA_CXX_COMPILER_VERSION << "\n";
    std::cout << "  FUXI_NOVA_ENABLE_SVE=" << (FUXI_NOVA_ENABLE_SVE ? "ON" : "OFF") << "\n";
    std::cout << "  FUXI_NOVA_ENABLE_SME=" << (FUXI_NOVA_ENABLE_SME ? "ON" : "OFF") << "\n";
    std::cout << "  FUXI_NOVA_ENABLE_KBLAS=" << (FUXI_NOVA_ENABLE_KBLAS ? "ON" : "OFF") << "\n";
    std::cout << "  FUXI_NOVA_USE_OPENMP=" << (FUXI_NOVA_USE_OPENMP ? "ON" : "OFF") << "\n";
    std::cout << "  std_thread_hardware_concurrency=" << std::thread::hardware_concurrency() << "\n";
#if defined(__OPTIMIZE__)
    std::cout << "  compiler_optimize_macro=ON\n";
#else
    std::cout << "  compiler_optimize_macro=OFF\n";
#endif
#if defined(__FAST_MATH__)
    std::cout << "  fast_math_macro=ON\n";
#else
    std::cout << "  fast_math_macro=OFF\n";
#endif
#if defined(__VERSION__)
    std::cout << "  compiler_version_macro=" << __VERSION__ << "\n";
#endif
}

bool validate_mode(const std::string& mode) {
    return mode == "explicit" ||
           mode == "fused" ||
           mode == "both" ||
           mode == "pack_only" ||
           mode == "pack_only_parallel_first_touch" ||
           mode == "rope_only" ||
           mode == "rope_sve" ||
           mode == "explicit_sve" ||
           mode == "diagnostics" ||
           mode == "all";
}

bool parse_check_flag(const std::string& value, bool& check) {
    if (value == "check") {
        check = true;
        return true;
    }
    if (value == "nocheck") {
        check = false;
        return true;
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    int repeat = 20;
    if (argc > 1) {
        repeat = std::max(1, std::atoi(argv[1]));
    }

    int warmup = 3;
    if (argc > 2) {
        warmup = std::max(0, std::atoi(argv[2]));
    }

    int windows = 8;
    if (argc > 3) {
        windows = std::max(1, std::atoi(argv[3]));
    }
    windows = std::min(windows, kWindowsTotal);

    std::string mode = "both";
    if (argc > 4) {
        mode = argv[4];
    }
    if (!validate_mode(mode)) {
        std::cout << "Invalid mode='" << mode
                  << "'. Expected explicit, fused, both, pack_only, pack_only_parallel_first_touch, rope_only, rope_sve, explicit_sve, diagnostics, or all.\n";
        return 1;
    }
    if ((mode == "rope_sve" || mode == "explicit_sve") && !FUXI_NOVA_ENABLE_SVE) {
        std::cout << "Invalid mode='" << mode
                  << "': rebuild with -DFUXI_NOVA_ENABLE_SVE=ON to enable SVE RoPE kernels.\n";
        return 1;
    }

    int threads = 1;
    if (argc > 5) {
        threads = std::max(1, std::atoi(argv[5]));
    }
    threads = std::min(threads, windows);

    bool run_check = true;
    if (argc > 6 && !parse_check_flag(argv[6], run_check)) {
        std::cout << "Invalid check flag='" << argv[6] << "'. Expected check or nocheck.\n";
        return 1;
    }

    std::cout << "FuxiNova Stage3.4 QKV flow bench\n";
    std::cout << "pipeline scope: post-GEMM compact Q/K/V -> RoPE -> attention packed Q/K/V\n";
    std::cout << "note: QKV projection GEMM is not timed in this Stage3.4-A benchmark.\n";
    std::cout << "shape: windows=" << windows
              << " valid_tokens=" << kValidTokens
              << " padded_tokens=" << kPaddedTokens
              << " heads=" << kHeads
              << " head_dim=" << kHeadDim
              << " rope_scale=" << kRopeScale << "\n";
    std::cout << "repeat=" << repeat << " warmup=" << warmup << " mode=" << mode
              << " threads=" << threads
              << " correctness=" << (run_check ? "check" : "nocheck") << "\n";
    print_build_config();
    print_size_summary(windows);

    const bool run_explicit = mode == "explicit" || mode == "both" || mode == "all";
    const bool run_fused = mode == "fused" || mode == "both" || mode == "all";
    const bool run_pack_only = mode == "pack_only" || mode == "diagnostics" || mode == "all";
    const bool run_pack_only_parallel_first_touch = mode == "pack_only_parallel_first_touch" || mode == "diagnostics" || mode == "all";
    const bool run_rope_only = mode == "rope_only" || mode == "diagnostics" || mode == "all";
    const bool run_rope_sve = FUXI_NOVA_ENABLE_SVE && (mode == "rope_sve" || mode == "all");
    const bool run_explicit_sve = FUXI_NOVA_ENABLE_SVE && (mode == "explicit_sve" || mode == "all");
    const bool check_explicit_fused = run_check && (run_explicit || run_fused);
    const bool check_sve_rope = run_check && (run_rope_sve || run_explicit_sve);
    const bool needs_rope_freqs = run_explicit || run_fused || run_rope_only || run_rope_sve || run_explicit_sve || check_explicit_fused || check_sve_rope;
    const bool needs_vector_compact = run_explicit || run_fused || run_pack_only || run_rope_only || run_rope_sve || run_explicit_sve || check_explicit_fused || check_sve_rope;

    ThreadTeam team(threads);
    std::vector<float> cos_values;
    std::vector<float> sin_values;
    if (needs_rope_freqs) {
        build_freqs(windows, cos_values, sin_values);
    }

    CompactQkv compact_base;
    if (needs_vector_compact) {
        compact_base = make_compact_qkv(windows);
    }

    if (check_explicit_fused) {
        std::cout << "\nCorrectness: fused RoPE+pack vs explicit RoPE then pack\n";
        CompactQkv compact_explicit = compact_base;
        PackedQkv packed_explicit = make_packed_qkv(windows);
        PackedQkv packed_fused = make_packed_qkv(windows);

        apply_rope_compact_inplace_parallel(
            compact_explicit.q.data(), compact_explicit.k.data(),
            cos_values.data(), sin_values.data(), windows, team);
        pack_attention_from_compact_parallel(compact_explicit.q.data(), packed_explicit.q.data(), windows, team);
        pack_attention_from_compact_parallel(compact_explicit.k.data(), packed_explicit.k.data(), windows, team);
        pack_attention_from_compact_parallel(compact_explicit.v.data(), packed_explicit.v.data(), windows, team);
        rope_pack_qk_from_compact_parallel(
            compact_base.q.data(), compact_base.k.data(),
            packed_fused.q.data(), packed_fused.k.data(),
            cos_values.data(), sin_values.data(), windows, team);
        pack_attention_from_compact_parallel(compact_base.v.data(), packed_fused.v.data(), windows, team);

        print_check_line("Q", compare_bf16(packed_fused.q, packed_explicit.q));
        print_check_line("K", compare_bf16(packed_fused.k, packed_explicit.k));
        print_check_line("V", compare_bf16(packed_fused.v, packed_explicit.v));
    }

    if (check_sve_rope) {
        std::cout << "\nCorrectness: SVE RoPE vs scalar RoPE on compact Q/K\n";
        CompactQkv compact_scalar = compact_base;
        CompactQkv compact_sve = compact_base;
        apply_rope_compact_inplace_parallel(
            compact_scalar.q.data(), compact_scalar.k.data(),
            cos_values.data(), sin_values.data(), windows, team);
        apply_rope_compact_inplace_sve_parallel(
            compact_sve.q.data(), compact_sve.k.data(),
            cos_values.data(), sin_values.data(), windows, team);

        print_check_line("Q", compare_bf16(compact_sve.q, compact_scalar.q));
        print_check_line("K", compare_bf16(compact_sve.k, compact_scalar.k));
        print_check_line("V", compare_bf16(compact_sve.v, compact_scalar.v));
    }

    if (run_check && !check_explicit_fused && !check_sve_rope) {
        std::cout << "\nCorrectness skipped because mode='" << mode
                  << "' does not enable a cross-variant comparison.\n";
    } else if (!run_check) {
        std::cout << "\nCorrectness skipped by request. Use final argv 'check' for small-window validation.\n";
    }

    if (run_explicit) {
        CompactQkv compact = compact_base;
        PackedQkv packed = make_packed_qkv(windows);
        for (int i = 0; i < warmup; ++i) {
            run_explicit_pipeline(compact, packed, cos_values.data(), sin_values.data(), windows, team, 1);
        }
        const Timings timing = run_explicit_pipeline(
            compact, packed, cos_values.data(), sin_values.data(), windows, team, repeat);

        std::cout << "\nVariant explicit_rope_then_pack:\n";
        print_timing_line("rope_compact_inplace", timing.rope_ms);
        print_timing_line("pack_q", timing.pack_q_ms);
        print_timing_line("pack_k", timing.pack_k_ms);
        print_timing_line("pack_v", timing.pack_v_ms);
        print_timing_line("total", timing.total_ms);
        print_derived("explicit_rope_then_pack", timing, windows);
    }

    if (run_explicit_sve) {
        CompactQkv compact = compact_base;
        PackedQkv packed = make_packed_qkv(windows);
        for (int i = 0; i < warmup; ++i) {
            run_explicit_sve_pipeline(compact, packed, cos_values.data(), sin_values.data(), windows, team, 1);
        }
        const Timings timing = run_explicit_sve_pipeline(
            compact, packed, cos_values.data(), sin_values.data(), windows, team, repeat);

        std::cout << "\nVariant explicit_rope_sve_then_pack:\n";
        print_timing_line("rope_compact_inplace_sve", timing.rope_ms);
        print_timing_line("pack_q", timing.pack_q_ms);
        print_timing_line("pack_k", timing.pack_k_ms);
        print_timing_line("pack_v", timing.pack_v_ms);
        print_timing_line("total", timing.total_ms);
        print_derived("explicit_rope_sve_then_pack", timing, windows);
    }

    if (run_fused) {
        PackedQkv packed = make_packed_qkv(windows);
        for (int i = 0; i < warmup; ++i) {
            run_fused_rope_pack_pipeline(compact_base, packed, cos_values.data(), sin_values.data(), windows, team, 1);
        }
        const Timings timing = run_fused_rope_pack_pipeline(
            compact_base, packed, cos_values.data(), sin_values.data(), windows, team, repeat);

        std::cout << "\nVariant fused_rope_pack_qk:\n";
        print_timing_line("rope_pack_qk", timing.rope_pack_qk_ms);
        print_timing_line("pack_v", timing.pack_v_ms);
        print_timing_line("total", timing.total_ms);
        print_derived("fused_rope_pack_qk", timing, windows);
    }

    if (run_pack_only) {
        PackedQkv packed = make_packed_qkv(windows);
        for (int i = 0; i < warmup; ++i) {
            run_pack_only_pipeline(compact_base, packed, windows, team, 1);
        }
        const Timings timing = run_pack_only_pipeline(compact_base, packed, windows, team, repeat);

        std::cout << "\nVariant pack_only_vector_serial_first_touch:\n";
        std::cout << "  note: compact/packed vectors are std::vector buffers; resize() touches pages on the main thread before timing.\n";
        print_timing_line("pack_q", timing.pack_q_ms);
        print_timing_line("pack_k", timing.pack_k_ms);
        print_timing_line("pack_v", timing.pack_v_ms);
        print_timing_line("total", timing.total_ms);
        print_pack_derived("pack_only_vector_serial_first_touch", timing, windows);
    }

    if (run_pack_only_parallel_first_touch) {
        const auto init_begin = Clock::now();
        RawCompactQkv compact(windows);
        RawPackedQkv packed(windows);
        fill_compact_raw_parallel(compact, windows, team);
        const auto init_end = Clock::now();

        for (int i = 0; i < warmup; ++i) {
            run_pack_only_raw_pipeline(compact, packed, windows, team, 1);
        }
        const Timings timing = run_pack_only_raw_pipeline(compact, packed, windows, team, repeat);

        std::cout << "\nVariant pack_only_parallel_first_touch:\n";
        std::cout << "  note: raw posix_memalign buffers; compact pages are first-touched by worker threads.\n";
        print_timing_line("parallel_first_touch_init", elapsed_ms(init_begin, init_end));
        print_timing_line("pack_q", timing.pack_q_ms);
        print_timing_line("pack_k", timing.pack_k_ms);
        print_timing_line("pack_v", timing.pack_v_ms);
        print_timing_line("total", timing.total_ms);
        print_pack_derived("pack_only_parallel_first_touch", timing, windows);
    }

    if (run_rope_only) {
        CompactQkv compact = compact_base;
        for (int i = 0; i < warmup; ++i) {
            run_rope_only_pipeline(compact, cos_values.data(), sin_values.data(), windows, team, 1);
        }
        const Timings timing = run_rope_only_pipeline(
            compact, cos_values.data(), sin_values.data(), windows, team, repeat);

        std::cout << "\nVariant rope_only_compact_inplace:\n";
        print_timing_line("rope_compact_inplace", timing.rope_ms);
        print_timing_line("total", timing.total_ms);
        print_rope_derived("rope_only_compact_inplace", timing, windows);
    }

    if (run_rope_sve) {
        CompactQkv compact = compact_base;
        for (int i = 0; i < warmup; ++i) {
            run_rope_only_sve_pipeline(compact, cos_values.data(), sin_values.data(), windows, team, 1);
        }
        const Timings timing = run_rope_only_sve_pipeline(
            compact, cos_values.data(), sin_values.data(), windows, team, repeat);

        std::cout << "\nVariant rope_only_compact_inplace_sve:\n";
        print_timing_line("rope_compact_inplace_sve", timing.rope_ms);
        print_timing_line("total", timing.total_ms);
        print_rope_derived("rope_only_compact_inplace_sve", timing, windows);
    }

    std::cout << "\ng_sink=" << std::fixed << std::setprecision(6) << g_benchmark_sink << "\n";
    return 0;
}
