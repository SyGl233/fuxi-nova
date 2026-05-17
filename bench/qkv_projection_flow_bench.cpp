#include "fuxi_nova/static_config.h"

#ifndef FUXI_NOVA_ENABLE_SVE
#define FUXI_NOVA_ENABLE_SVE 0
#endif

#if FUXI_NOVA_ENABLE_SVE
#include <arm_sve.h>
#endif

#if FUXI_NOVA_ENABLE_SME
#include "fuxi_nova/kernels/sme_kernel.h"
#endif

#if FUXI_NOVA_ENABLE_KBLAS
#include <arm_bf16.h>
#include <kblas.h>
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

constexpr int kWindowsTotal = fuxi_nova::StaticConfig::kWindows;
constexpr int kValidTokens = fuxi_nova::StaticConfig::kWindowTokens;
constexpr int kPaddedTokens = fuxi_nova::StaticConfig::kWindowTokensPadded;
constexpr int kHidden = fuxi_nova::StaticConfig::kHidden;
constexpr int kHeads = fuxi_nova::StaticConfig::kHeads;
constexpr int kHeadDim = fuxi_nova::StaticConfig::kHeadDim;
constexpr int kHalfDim = kHeadDim / 2;
constexpr int kQkvDim = 3 * kHidden;
constexpr int kPostprocessTileTokens = 32;
constexpr float kRopeScale = 6.25f;
constexpr float kRopeTheta = 10000.0f;
volatile double g_benchmark_sink = 0.0;

struct PackedQkv {
    std::vector<std::uint16_t> q;
    std::vector<std::uint16_t> k;
    std::vector<std::uint16_t> v;
};

struct Timings {
    double projection_pack_only_ms = 0.0;
    double projection_ms = 0.0;
    double post_ms = 0.0;
    double total_ms = 0.0;
};

enum class PostprocessKernel {
    Scalar,
    Sve,
};

struct CheckStats {
    float max_abs = 0.0f;
    float max_rel_pct = 0.0f;
    float p50_rel_pct = 0.0f;
    float p90_rel_pct = 0.0f;
    float p99_rel_pct = 0.0f;
    std::size_t bad_1pct = 0;
    std::size_t bad_5pct = 0;
    std::size_t bitwise_mismatch = 0;
    std::size_t nonfinite = 0;
    std::size_t compared = 0;
};

struct PostprocessScratch {
    std::vector<std::uint16_t> q;
    std::vector<std::uint16_t> k;
    std::vector<std::uint16_t> v;

    PostprocessScratch()
        : q(static_cast<std::size_t>(kHeads) * kPostprocessTileTokens * kHeadDim),
          k(static_cast<std::size_t>(kHeads) * kPostprocessTileTokens * kHeadDim),
          v(static_cast<std::size_t>(kHeads) * kPostprocessTileTokens * kHeadDim) {}
};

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
        run_indexed(windows, [&](int, int begin, int end) {
            fn(begin, end);
        });
    }

    void run_indexed(int work_items, const std::function<void(int, int, int)>& fn) {
        if (threads_ == 1) {
            fn(0, 0, work_items);
            return;
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            work_items_ = work_items;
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
            std::function<void(int, int, int)> task;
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
                begin = (work_items_ * tid) / threads_;
                end = (work_items_ * (tid + 1)) / threads_;
            }

            task(tid, begin, end);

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
    std::function<void(int, int, int)> task_;
    int work_items_ = 0;
    int generation_ = 0;
    int finished_ = 0;
    bool stop_ = false;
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

std::size_t rows_for_windows(int windows) {
    return static_cast<std::size_t>(windows) * kValidTokens;
}

std::size_t packed_elements(int windows) {
    return static_cast<std::size_t>(windows) * kHeads * kPaddedTokens * kHeadDim;
}

std::size_t hidden_index(int window, int token, int dim) {
    return (static_cast<std::size_t>(window) * kValidTokens + token) * kHidden + dim;
}

std::size_t fused_index(int window, int token, int qkv_offset, int head, int dim) {
    const std::size_t row = static_cast<std::size_t>(window) * kValidTokens + token;
    return row * kQkvDim + qkv_offset + head * kHeadDim + dim;
}

std::size_t packed_index(int window, int head, int token, int dim) {
    return (((static_cast<std::size_t>(window) * kHeads + head) * kPaddedTokens + token) * kHeadDim + dim);
}

std::size_t scratch_index(int head, int token_in_tile, int dim) {
    return ((static_cast<std::size_t>(head) * kPostprocessTileTokens + token_in_tile) * kHeadDim + dim);
}

std::uint16_t deterministic_bf16(std::size_t index, std::uint32_t seed) {
    std::uint32_t x = static_cast<std::uint32_t>(index);
    x ^= seed * 0x9E3779B9U;
    x = x * 1664525U + 1013904223U;
    x ^= x >> 16;
    const float unit = static_cast<float>(x & 0xFFFFU) / 65535.0f;
    return f32_to_bf16((unit - 0.5f) * 0.125f);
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

void fill_hidden(std::vector<std::uint16_t>& hidden, int windows, ThreadTeam& team) {
    team.run(windows, [&](int begin, int end) {
        for (int window = begin; window < end; ++window) {
            for (int token = 0; token < kValidTokens; ++token) {
                for (int dim = 0; dim < kHidden; ++dim) {
                    const std::size_t idx = hidden_index(window, token, dim);
                    hidden[idx] = deterministic_bf16(idx, 101);
                }
            }
        }
    });
}

void fill_weight(std::vector<std::uint16_t>& weight) {
    for (std::size_t i = 0; i < weight.size(); ++i) {
        weight[i] = deterministic_bf16(i, 211);
    }
}

void fill_fused(std::vector<std::uint16_t>& fused, int windows, ThreadTeam& team) {
    team.run(windows, [&](int begin, int end) {
        for (int window = begin; window < end; ++window) {
            for (int token = 0; token < kValidTokens; ++token) {
                const std::size_t row = static_cast<std::size_t>(window) * kValidTokens + token;
                for (int dim = 0; dim < kQkvDim; ++dim) {
                    const std::size_t idx = row * kQkvDim + dim;
                    fused[idx] = deterministic_bf16(idx, 307);
                }
            }
        }
    });
}

PackedQkv make_packed_qkv(int windows) {
    PackedQkv qkv;
    qkv.q.resize(packed_elements(windows));
    qkv.k.resize(packed_elements(windows));
    qkv.v.resize(packed_elements(windows));
    return qkv;
}

FUXI_NOVA_NOINLINE void direct_rope_pack_from_fused_tiled(
    const std::uint16_t* fused,
    std::uint16_t* q_packed,
    std::uint16_t* k_packed,
    std::uint16_t* v_packed,
    const float* cos_values,
    const float* sin_values,
    PostprocessScratch& scratch,
    int window_begin,
    int window_end) {
    std::uint16_t* q_scratch = scratch.q.data();
    std::uint16_t* k_scratch = scratch.k.data();
    std::uint16_t* v_scratch = scratch.v.data();

    for (int window = window_begin; window < window_end; ++window) {
        for (int token0 = 0; token0 < kValidTokens; token0 += kPostprocessTileTokens) {
            const int tile_tokens = std::min(kPostprocessTileTokens, kValidTokens - token0);

            // Read fused QKV row-contiguously, then stage the head-major output
            // in a small per-thread scratch buffer. The scratch fits in the
            // private L2 and converts many strided final writes into contiguous
            // packed-layout stores.
            for (int local_token = 0; local_token < tile_tokens; ++local_token) {
                const int token = token0 + local_token;
                const int pos = window * kValidTokens + token;
                const float* cos_row = cos_values + static_cast<std::size_t>(pos) * kHalfDim;
                const float* sin_row = sin_values + static_cast<std::size_t>(pos) * kHalfDim;

                for (int head = 0; head < kHeads; ++head) {
                    const std::uint16_t* q_src = fused + fused_index(window, token, 0, head, 0);
                    const std::uint16_t* k_src = fused + fused_index(window, token, kHidden, head, 0);
                    const std::uint16_t* v_src = fused + fused_index(window, token, 2 * kHidden, head, 0);
                    std::uint16_t* q_dst = q_scratch + scratch_index(head, local_token, 0);
                    std::uint16_t* k_dst = k_scratch + scratch_index(head, local_token, 0);
                    std::uint16_t* v_dst = v_scratch + scratch_index(head, local_token, 0);

                    for (int d = 0; d < kHalfDim; ++d) {
                        const int real_dim = 2 * d;
                        const int imag_dim = real_dim + 1;
                        const float c = cos_row[d];
                        const float s = sin_row[d];

                        const float qr = bf16_to_f32(q_src[real_dim]);
                        const float qi = bf16_to_f32(q_src[imag_dim]);
                        const float kr = bf16_to_f32(k_src[real_dim]);
                        const float ki = bf16_to_f32(k_src[imag_dim]);

                        q_dst[real_dim] = f32_to_bf16(qr * c - qi * s);
                        q_dst[imag_dim] = f32_to_bf16(qr * s + qi * c);
                        k_dst[real_dim] = f32_to_bf16(kr * c - ki * s);
                        k_dst[imag_dim] = f32_to_bf16(kr * s + ki * c);
                    }

                    std::memcpy(v_dst, v_src, static_cast<std::size_t>(kHeadDim) * sizeof(std::uint16_t));
                }
            }

            for (int head = 0; head < kHeads; ++head) {
                const std::size_t values = static_cast<std::size_t>(tile_tokens) * kHeadDim;
                const std::size_t bytes = values * sizeof(std::uint16_t);
                std::memcpy(q_packed + packed_index(window, head, token0, 0),
                            q_scratch + scratch_index(head, 0, 0),
                            bytes);
                std::memcpy(k_packed + packed_index(window, head, token0, 0),
                            k_scratch + scratch_index(head, 0, 0),
                            bytes);
                std::memcpy(v_packed + packed_index(window, head, token0, 0),
                            v_scratch + scratch_index(head, 0, 0),
                            bytes);
            }
        }

        for (int head = 0; head < kHeads; ++head) {
            const std::size_t pad_values = static_cast<std::size_t>(kPaddedTokens - kValidTokens) * kHeadDim;
            std::memset(q_packed + packed_index(window, head, kValidTokens, 0), 0, pad_values * sizeof(std::uint16_t));
            std::memset(k_packed + packed_index(window, head, kValidTokens, 0), 0, pad_values * sizeof(std::uint16_t));
            std::memset(v_packed + packed_index(window, head, kValidTokens, 0), 0, pad_values * sizeof(std::uint16_t));
        }
    }
}

#if FUXI_NOVA_ENABLE_SVE
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)
#error "The SVE direct RoPE+pack benchmark assumes little-endian bf16 pair packing."
#endif

// Q/K head rows are contiguous [real, imag] bf16 pairs. A 32-bit SVE lane
// therefore carries one complex pair: low16(real) | high16(imag).
svfloat32_t bf16_pair_real_to_f32_sve(svbool_t pg, svuint32_t pair_bits) {
    const svuint32_t real_bits = svlsl_n_u32_x(pg, svand_n_u32_x(pg, pair_bits, 0x0000FFFFU), 16);
    return svreinterpret_f32_u32(real_bits);
}

svfloat32_t bf16_pair_imag_to_f32_sve(svbool_t pg, svuint32_t pair_bits) {
    const svuint32_t imag_bits = svand_n_u32_x(pg, pair_bits, 0xFFFF0000U);
    return svreinterpret_f32_u32(imag_bits);
}

svuint32_t f32_to_bf16_pair_bits_sve(svbool_t pg, svfloat32_t real, svfloat32_t imag) {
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
    const svfloat32_t real = bf16_pair_real_to_f32_sve(pg, pair_bits);
    const svfloat32_t imag = bf16_pair_imag_to_f32_sve(pg, pair_bits);
    const svfloat32_t real_cos = svmul_f32_x(pg, real, cos_values);
    const svfloat32_t imag_sin = svmul_f32_x(pg, imag, sin_values);
    const svfloat32_t real_sin = svmul_f32_x(pg, real, sin_values);
    const svfloat32_t imag_cos = svmul_f32_x(pg, imag, cos_values);
    const svfloat32_t rotated_real = svsub_f32_x(pg, real_cos, imag_sin);
    const svfloat32_t rotated_imag = svadd_f32_x(pg, real_sin, imag_cos);
    return f32_to_bf16_pair_bits_sve(pg, rotated_real, rotated_imag);
}

void rotate_rope_head_to_scratch_sve(
    const std::uint16_t* src,
    std::uint16_t* dst,
    const float* cos_row,
    const float* sin_row) {
    const int vl_pairs = static_cast<int>(svcntw());
    const std::uint32_t* src_pairs = reinterpret_cast<const std::uint32_t*>(src);
    std::uint32_t* dst_pairs = reinterpret_cast<std::uint32_t*>(dst);

    for (int pair = 0; pair < kHalfDim; pair += vl_pairs) {
        const svbool_t pg = svwhilelt_b32(pair, kHalfDim);
        const svfloat32_t cos_vec = svld1_f32(pg, cos_row + pair);
        const svfloat32_t sin_vec = svld1_f32(pg, sin_row + pair);
        const svuint32_t out = rotate_rope_pair_vector_sve(
            pg, svld1_u32(pg, src_pairs + pair), cos_vec, sin_vec);
        svst1_u32(pg, dst_pairs + pair, out);
    }
}

FUXI_NOVA_NOINLINE void direct_rope_pack_from_fused_tiled_sve(
    const std::uint16_t* fused,
    std::uint16_t* q_packed,
    std::uint16_t* k_packed,
    std::uint16_t* v_packed,
    const float* cos_values,
    const float* sin_values,
    PostprocessScratch& scratch,
    int window_begin,
    int window_end) {
    static_assert(kHeadDim == 64, "This SVE direct postprocess is specialized for head_dim=64.");
    static_assert(kHalfDim == 32, "This SVE direct postprocess is specialized for 32 complex RoPE pairs.");

    std::uint16_t* q_scratch = scratch.q.data();
    std::uint16_t* k_scratch = scratch.k.data();
    std::uint16_t* v_scratch = scratch.v.data();

    for (int window = window_begin; window < window_end; ++window) {
        for (int token0 = 0; token0 < kValidTokens; token0 += kPostprocessTileTokens) {
            const int tile_tokens = std::min(kPostprocessTileTokens, kValidTokens - token0);

            for (int local_token = 0; local_token < tile_tokens; ++local_token) {
                const int token = token0 + local_token;
                const int pos = window * kValidTokens + token;
                const float* cos_row = cos_values + static_cast<std::size_t>(pos) * kHalfDim;
                const float* sin_row = sin_values + static_cast<std::size_t>(pos) * kHalfDim;

                for (int head = 0; head < kHeads; ++head) {
                    const std::uint16_t* q_src = fused + fused_index(window, token, 0, head, 0);
                    const std::uint16_t* k_src = fused + fused_index(window, token, kHidden, head, 0);
                    const std::uint16_t* v_src = fused + fused_index(window, token, 2 * kHidden, head, 0);
                    std::uint16_t* q_dst = q_scratch + scratch_index(head, local_token, 0);
                    std::uint16_t* k_dst = k_scratch + scratch_index(head, local_token, 0);
                    std::uint16_t* v_dst = v_scratch + scratch_index(head, local_token, 0);

                    rotate_rope_head_to_scratch_sve(q_src, q_dst, cos_row, sin_row);
                    rotate_rope_head_to_scratch_sve(k_src, k_dst, cos_row, sin_row);
                    std::memcpy(v_dst, v_src, static_cast<std::size_t>(kHeadDim) * sizeof(std::uint16_t));
                }
            }

            for (int head = 0; head < kHeads; ++head) {
                const std::size_t values = static_cast<std::size_t>(tile_tokens) * kHeadDim;
                const std::size_t bytes = values * sizeof(std::uint16_t);
                std::memcpy(q_packed + packed_index(window, head, token0, 0),
                            q_scratch + scratch_index(head, 0, 0),
                            bytes);
                std::memcpy(k_packed + packed_index(window, head, token0, 0),
                            k_scratch + scratch_index(head, 0, 0),
                            bytes);
                std::memcpy(v_packed + packed_index(window, head, token0, 0),
                            v_scratch + scratch_index(head, 0, 0),
                            bytes);
            }
        }

        for (int head = 0; head < kHeads; ++head) {
            const std::size_t pad_values = static_cast<std::size_t>(kPaddedTokens - kValidTokens) * kHeadDim;
            std::memset(q_packed + packed_index(window, head, kValidTokens, 0), 0, pad_values * sizeof(std::uint16_t));
            std::memset(k_packed + packed_index(window, head, kValidTokens, 0), 0, pad_values * sizeof(std::uint16_t));
            std::memset(v_packed + packed_index(window, head, kValidTokens, 0), 0, pad_values * sizeof(std::uint16_t));
        }
    }
}
#else
FUXI_NOVA_NOINLINE void direct_rope_pack_from_fused_tiled_sve(
    const std::uint16_t*,
    std::uint16_t*,
    std::uint16_t*,
    std::uint16_t*,
    const float*,
    const float*,
    PostprocessScratch&,
    int,
    int) {
    std::cerr << "direct_rope_pack_from_fused_tiled_sve called, but FUXI_NOVA_ENABLE_SVE=OFF\n";
    std::abort();
}
#endif

double run_postprocess(
    const std::vector<std::uint16_t>& fused,
    PackedQkv& packed,
    const std::vector<float>& cos_values,
    const std::vector<float>& sin_values,
    int windows,
    ThreadTeam& team,
    std::vector<PostprocessScratch>& scratch_by_thread,
    PostprocessKernel kernel) {
    const auto begin = Clock::now();
    team.run_indexed(windows, [&](int tid, int window_begin, int window_end) {
        if (kernel == PostprocessKernel::Sve) {
            direct_rope_pack_from_fused_tiled_sve(
                fused.data(),
                packed.q.data(),
                packed.k.data(),
                packed.v.data(),
                cos_values.data(),
                sin_values.data(),
                scratch_by_thread[static_cast<std::size_t>(tid)],
                window_begin,
                window_end);
        } else {
            direct_rope_pack_from_fused_tiled(
                fused.data(),
                packed.q.data(),
                packed.k.data(),
                packed.v.data(),
                cos_values.data(),
                sin_values.data(),
                scratch_by_thread[static_cast<std::size_t>(tid)],
                window_begin,
                window_end);
        }
    });
    const auto end = Clock::now();
    return elapsed_ms(begin, end);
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

FUXI_NOVA_NOINLINE double sparse_checksum_bf16(const std::uint16_t* data, std::size_t count) {
    double sum = 0.0;
    const std::size_t step = std::max<std::size_t>(1, count / 4096);
    for (std::size_t i = 0; i < count; i += step) {
        sum += bf16_to_f32(data[i]);
    }
    return sum;
}

int count_nonfinite_bf16(const std::vector<std::uint16_t>& data) {
    int count = 0;
    for (std::uint16_t value : data) {
        if (!std::isfinite(bf16_to_f32(value))) {
            ++count;
        }
    }
    return count;
}

void consume_packed(const PackedQkv& packed) {
    g_benchmark_sink += sparse_checksum_bf16(packed.q.data(), packed.q.size());
    g_benchmark_sink += sparse_checksum_bf16(packed.k.data(), packed.k.size());
    g_benchmark_sink += sparse_checksum_bf16(packed.v.data(), packed.v.size());
}

#if FUXI_NOVA_ENABLE_KBLAS
void run_kblas_projection(
    int m,
    const std::vector<std::uint16_t>& hidden,
    const std::vector<std::uint16_t>& weight,
    std::vector<std::uint16_t>& fused) {
    const __bf16 alpha = vcvth_bf16_f32(1.0f);
    const __bf16 beta = vcvth_bf16_f32(0.0f);
    cblas_bgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        m,
        kQkvDim,
        kHidden,
        alpha,
        reinterpret_cast<const __bf16*>(hidden.data()),
        kHidden,
        reinterpret_cast<const __bf16*>(weight.data()),
        kQkvDim,
        beta,
        reinterpret_cast<__bf16*>(fused.data()),
        kQkvDim);
}
#endif

struct AlignedScratch {
    std::vector<void*> raw;
    std::vector<std::uint16_t*> ptrs;
    std::vector<float> thread_sinks;

    AlignedScratch(int threads, int m_block) {
        raw.resize(static_cast<std::size_t>(threads), nullptr);
        ptrs.resize(static_cast<std::size_t>(threads), nullptr);
        thread_sinks.resize(static_cast<std::size_t>(threads), 0.0f);
        const std::size_t bytes = static_cast<std::size_t>(m_block) * kHidden * sizeof(std::uint16_t);
        for (int tid = 0; tid < threads; ++tid) {
            if (posix_memalign(&raw[tid], 64, bytes) != 0) {
                std::abort();
            }
            ptrs[tid] = static_cast<std::uint16_t*>(raw[tid]);
        }
    }

    ~AlignedScratch() {
        for (void* ptr : raw) {
            std::free(ptr);
        }
    }
};

Timings run_layout_variant(
    std::vector<std::uint16_t>& fused,
    PackedQkv& packed,
    const std::vector<float>& cos_values,
    const std::vector<float>& sin_values,
    int windows,
    ThreadTeam& team,
    std::vector<PostprocessScratch>& post_scratch,
    PostprocessKernel post_kernel,
    int repeat) {
    Timings timing;
    for (int i = 0; i < repeat; ++i) {
        const auto begin = Clock::now();
        const double post_ms = run_postprocess(fused, packed, cos_values, sin_values, windows, team, post_scratch, post_kernel);
        const auto end = Clock::now();
        timing.post_ms += post_ms;
        timing.total_ms += elapsed_ms(begin, end);
    }
    const double inv = 1.0 / static_cast<double>(repeat);
    timing.post_ms *= inv;
    timing.total_ms *= inv;
    consume_packed(packed);
    return timing;
}

#if FUXI_NOVA_ENABLE_KBLAS
Timings run_kblas_variant(
    int m,
    const std::vector<std::uint16_t>& hidden,
    const std::vector<std::uint16_t>& weight,
    std::vector<std::uint16_t>& fused,
    PackedQkv& packed,
    const std::vector<float>& cos_values,
    const std::vector<float>& sin_values,
    int windows,
    ThreadTeam& team,
    std::vector<PostprocessScratch>& post_scratch,
    PostprocessKernel post_kernel,
    int repeat) {
    Timings timing;
    for (int i = 0; i < repeat; ++i) {
        const auto total_begin = Clock::now();
        const auto projection_begin = Clock::now();
        run_kblas_projection(m, hidden, weight, fused);
        const auto projection_end = Clock::now();
        const double post_ms = run_postprocess(fused, packed, cos_values, sin_values, windows, team, post_scratch, post_kernel);
        const auto total_end = Clock::now();

        timing.projection_ms += elapsed_ms(projection_begin, projection_end);
        timing.post_ms += post_ms;
        timing.total_ms += elapsed_ms(total_begin, total_end);
    }
    const double inv = 1.0 / static_cast<double>(repeat);
    timing.projection_ms *= inv;
    timing.post_ms *= inv;
    timing.total_ms *= inv;
    consume_packed(packed);
    return timing;
}
#endif

#if FUXI_NOVA_ENABLE_SME
Timings run_sme_variant(
    int m,
    int m_block,
    int threads,
    const std::vector<std::uint16_t>& hidden,
    const std::vector<std::uint16_t>& weight_packed,
    std::vector<std::uint16_t>& fused,
    PackedQkv& packed,
    const std::vector<float>& cos_values,
    const std::vector<float>& sin_values,
    int windows,
    ThreadTeam& team,
    AlignedScratch& scratch,
    std::vector<PostprocessScratch>& post_scratch,
    PostprocessKernel post_kernel,
    int repeat) {
    Timings timing;
    const int m_blocks = m / m_block;
    for (int i = 0; i < repeat; ++i) {
        const auto pack_only_begin = Clock::now();
        team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
            fuxi_nova::kernels::sme::pack_a_2way_scratch_range(
                block_begin * m_block,
                block_end * m_block,
                m_block,
                kHidden,
                hidden.data(),
                kHidden,
                scratch.ptrs[static_cast<std::size_t>(tid)],
                &scratch.thread_sinks[static_cast<std::size_t>(tid)]);
        });
        const auto pack_only_end = Clock::now();
        const auto total_begin = Clock::now();
        const auto projection_begin = Clock::now();
        team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
            fuxi_nova::kernels::sme::gemm_4za_scratch_packed_b_range(
                block_begin * m_block,
                block_end * m_block,
                m_block,
                kQkvDim,
                kHidden,
                hidden.data(),
                kHidden,
                weight_packed.data(),
                fused.data(),
                kQkvDim,
                scratch.ptrs[static_cast<std::size_t>(tid)]);
        });
        const auto projection_end = Clock::now();
        const double post_ms = run_postprocess(fused, packed, cos_values, sin_values, windows, team, post_scratch, post_kernel);
        const auto total_end = Clock::now();

        timing.projection_pack_only_ms += elapsed_ms(pack_only_begin, pack_only_end);
        timing.projection_ms += elapsed_ms(projection_begin, projection_end);
        timing.post_ms += post_ms;
        timing.total_ms += elapsed_ms(total_begin, total_end);
    }
    const double inv = 1.0 / static_cast<double>(repeat);
    timing.projection_pack_only_ms *= inv;
    timing.projection_ms *= inv;
    timing.post_ms *= inv;
    timing.total_ms *= inv;
    for (float value : scratch.thread_sinks) {
        g_benchmark_sink += value;
    }
    consume_packed(packed);
    return timing;
}
#endif

#if FUXI_NOVA_ENABLE_SME
bool sme_shape_supported(int m, int m_block, int n, int k, int svcntw) {
    return (m % m_block) == 0 &&
           (m_block % (4 * svcntw)) == 0 &&
           (n % svcntw) == 0 &&
           (k % 2) == 0;
}
#endif

CheckStats compare_bf16(const std::vector<std::uint16_t>& got, const std::vector<std::uint16_t>& ref) {
    CheckStats stats;
    const std::size_t count = std::min(got.size(), ref.size());
    stats.compared = count;
    std::vector<float> rels;
    rels.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (got[i] != ref[i]) {
            ++stats.bitwise_mismatch;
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
        if (rel_pct > 1.0f) {
            ++stats.bad_1pct;
        }
        if (rel_pct > 5.0f) {
            ++stats.bad_5pct;
        }
        rels.push_back(rel_pct);
    }
    if (!rels.empty()) {
        auto percentile = [&](double q) {
            const std::size_t idx = std::min(
                rels.size() - 1,
                static_cast<std::size_t>(q * static_cast<double>(rels.size() - 1)));
            std::nth_element(rels.begin(), rels.begin() + idx, rels.end());
            return rels[idx];
        };
        stats.p50_rel_pct = percentile(0.50);
        stats.p90_rel_pct = percentile(0.90);
        stats.p99_rel_pct = percentile(0.99);
    }
    return stats;
}

void add_unique_index(std::vector<int>& indices, int value, int extent) {
    if (extent <= 0) {
        return;
    }
    value = std::max(0, std::min(value, extent - 1));
    if (std::find(indices.begin(), indices.end(), value) == indices.end()) {
        indices.push_back(value);
    }
}

std::vector<int> make_even_sample_indices(int extent, int max_count) {
    std::vector<int> indices;
    if (extent <= 0 || max_count <= 0) {
        return indices;
    }
    const int count = std::min(extent, max_count);
    indices.reserve(static_cast<std::size_t>(count));
    if (count == 1) {
        indices.push_back(0);
        return indices;
    }
    for (int i = 0; i < count; ++i) {
        add_unique_index(indices, static_cast<int>((static_cast<long long>(i) * (extent - 1)) / (count - 1)), extent);
    }
    return indices;
}

std::vector<int> make_projection_sample_rows(int m) {
    std::vector<int> rows = make_even_sample_indices(m, 64);
    add_unique_index(rows, 0, m);
    add_unique_index(rows, 1, m);
    add_unique_index(rows, kValidTokens - 1, m);
    add_unique_index(rows, kValidTokens, m);
    add_unique_index(rows, m / 2, m);
    add_unique_index(rows, m - 1, m);
    std::sort(rows.begin(), rows.end());
    return rows;
}

std::vector<int> make_projection_sample_cols() {
    std::vector<int> cols = make_even_sample_indices(kQkvDim, 96);
    const int anchors[] = {
        0,
        1,
        kHeadDim - 1,
        kHeadDim,
        kHidden - 1,
        kHidden,
        kHidden + kHeadDim - 1,
        2 * kHidden - 1,
        2 * kHidden,
        2 * kHidden + kHeadDim - 1,
        kQkvDim - 1,
    };
    for (int col : anchors) {
        add_unique_index(cols, col, kQkvDim);
    }
    std::sort(cols.begin(), cols.end());
    return cols;
}

std::uint16_t scalar_projection_value(
    const std::vector<std::uint16_t>& hidden,
    const std::vector<std::uint16_t>& weight,
    int row,
    int col) {
    float acc = 0.0f;
    const std::uint16_t* hidden_row = hidden.data() + static_cast<std::size_t>(row) * kHidden;
    for (int kk = 0; kk < kHidden; ++kk) {
        acc += bf16_to_f32(hidden_row[kk]) * bf16_to_f32(weight[static_cast<std::size_t>(kk) * kQkvDim + col]);
    }
    return f32_to_bf16(acc);
}

CheckStats compare_projection_sampled(
    const std::vector<std::uint16_t>& fused,
    const std::vector<std::uint16_t>& hidden,
    const std::vector<std::uint16_t>& weight,
    int m) {
    const std::vector<int> rows = make_projection_sample_rows(m);
    const std::vector<int> cols = make_projection_sample_cols();
    std::vector<std::uint16_t> got;
    std::vector<std::uint16_t> ref;
    got.reserve(rows.size() * cols.size());
    ref.reserve(rows.size() * cols.size());

    for (int row : rows) {
        for (int col : cols) {
            got.push_back(fused[static_cast<std::size_t>(row) * kQkvDim + col]);
            ref.push_back(scalar_projection_value(hidden, weight, row, col));
        }
    }
    return compare_bf16(got, ref);
}

void print_check_line(const char* name, const CheckStats& stats);

#if FUXI_NOVA_ENABLE_SME
void run_sme_projection_sampled_check(
    int m,
    int m_block,
    const std::vector<std::uint16_t>& hidden,
    const std::vector<std::uint16_t>& weight,
    const std::vector<std::uint16_t>& weight_packed,
    ThreadTeam& team,
    AlignedScratch& scratch) {
    std::vector<std::uint16_t> fused_sme(static_cast<std::size_t>(m) * kQkvDim);
    const int m_blocks = m / m_block;

    team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
        fuxi_nova::kernels::sme::gemm_4za_scratch_packed_b_range(
            block_begin * m_block,
            block_end * m_block,
            m_block,
            kQkvDim,
            kHidden,
            hidden.data(),
            kHidden,
            weight_packed.data(),
            fused_sme.data(),
            kQkvDim,
            scratch.ptrs[static_cast<std::size_t>(tid)]);
    });

    std::cout << "\nCorrectness: SME fused QKV sampled vs scalar bf16 reference\n";
    print_check_line("QKV", compare_projection_sampled(fused_sme, hidden, weight, m));
}
#endif

#if FUXI_NOVA_ENABLE_SME && FUXI_NOVA_ENABLE_KBLAS
void run_kblas_vs_sme_check(
    int m,
    int m_block,
    int threads,
    const std::vector<std::uint16_t>& hidden,
    const std::vector<std::uint16_t>& weight,
    const std::vector<std::uint16_t>& weight_packed,
    const std::vector<float>& cos_values,
    const std::vector<float>& sin_values,
    int windows,
    ThreadTeam& team,
    AlignedScratch& scratch,
    std::vector<PostprocessScratch>& post_scratch,
    PostprocessKernel post_kernel) {
    std::vector<std::uint16_t> fused_kblas(rows_for_windows(windows) * kQkvDim);
    std::vector<std::uint16_t> fused_sme(rows_for_windows(windows) * kQkvDim);
    PackedQkv packed_kblas = make_packed_qkv(windows);
    PackedQkv packed_sme = make_packed_qkv(windows);

    run_kblas_projection(m, hidden, weight, fused_kblas);
    fuxi_nova::kernels::sme::gemm_4za_scratch_packed_b_workspace(
        m,
        kQkvDim,
        kHidden,
        m_block,
        threads,
        hidden.data(),
        kHidden,
        weight_packed.data(),
        fused_sme.data(),
        kQkvDim,
        scratch.ptrs.data());

    run_postprocess(fused_kblas, packed_kblas, cos_values, sin_values, windows, team, post_scratch, post_kernel);
    run_postprocess(fused_sme, packed_sme, cos_values, sin_values, windows, team, post_scratch, post_kernel);

    std::cout << "\nCorrectness: SME fused QKV vs KBLAS fused QKV after direct RoPE+pack"
              << " (" << (post_kernel == PostprocessKernel::Sve ? "sve" : "scalar") << " post)\n";
    print_check_line("Q", compare_bf16(packed_sme.q, packed_kblas.q));
    print_check_line("K", compare_bf16(packed_sme.k, packed_kblas.k));
    print_check_line("V", compare_bf16(packed_sme.v, packed_kblas.v));
}
#endif

void print_timing_line(const char* name, double ms) {
    std::cout << "  " << std::left << std::setw(22) << name
              << std::right << std::fixed << std::setprecision(6) << ms << " ms\n";
}

void print_variant(const char* name, const Timings& timing, int m) {
    const double flops = 2.0 * static_cast<double>(m) * kHidden * kQkvDim;
    std::cout << "\nVariant " << name << ":\n";
    if (timing.projection_ms > 0.0) {
        if (timing.projection_pack_only_ms > 0.0) {
            print_timing_line("projection_pack_only", timing.projection_pack_only_ms);
            print_timing_line("projection_kernel_est", timing.projection_ms - timing.projection_pack_only_ms);
        }
        print_timing_line("projection", timing.projection_ms);
        std::cout << "  projection_TF/s      " << std::fixed << std::setprecision(6)
                  << flops / (timing.projection_ms * 1.0e9) << "\n";
    }
    print_timing_line("direct_rope_pack", timing.post_ms);
    print_timing_line("total", timing.total_ms);
    if (timing.total_ms > 0.0) {
        const double packed_bytes = static_cast<double>(3 * packed_elements(m / kValidTokens) * sizeof(std::uint16_t));
        std::cout << "  packed_qkv_write_approx_GB/s=" << packed_bytes / (timing.post_ms * 1.0e6) << "\n";
    }
}

void print_check_line(const char* name, const CheckStats& stats) {
    std::cout << "  " << std::left << std::setw(8) << name
              << " max_abs=" << std::right << std::fixed << std::setprecision(6) << stats.max_abs
              << " max_rel=" << stats.max_rel_pct << "%"
              << " p50=" << stats.p50_rel_pct << "%"
              << " p90=" << stats.p90_rel_pct << "%"
              << " p99=" << stats.p99_rel_pct << "%"
              << " bad>1%=" << stats.bad_1pct
              << " bad>5%=" << stats.bad_5pct
              << " bit_mismatch=" << stats.bitwise_mismatch
              << " nonfinite=" << stats.nonfinite
              << " compared=" << stats.compared << "\n";
}

void print_size_summary(int windows) {
    const double hidden_mb = static_cast<double>(rows_for_windows(windows) * kHidden * sizeof(std::uint16_t)) / (1024.0 * 1024.0);
    const double weight_mb = static_cast<double>(static_cast<std::size_t>(kHidden) * kQkvDim * sizeof(std::uint16_t)) / (1024.0 * 1024.0);
    const double fused_mb = static_cast<double>(rows_for_windows(windows) * kQkvDim * sizeof(std::uint16_t)) / (1024.0 * 1024.0);
    const double packed_mb = static_cast<double>(3 * packed_elements(windows) * sizeof(std::uint16_t)) / (1024.0 * 1024.0);
    const double scratch_kib = static_cast<double>(3 * kHeads * kPostprocessTileTokens * kHeadDim * sizeof(std::uint16_t)) / 1024.0;
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "size: hidden=" << hidden_mb << " MiB"
              << " weight_qkv=" << weight_mb << " MiB"
              << " fused_qkv=" << fused_mb << " MiB"
              << " packed_qkv=" << packed_mb << " MiB"
              << " post_scratch/thread=" << scratch_kib << " KiB"
              << " post_tile_tokens=" << kPostprocessTileTokens << "\n";
}

const char* postprocess_kernel_name(PostprocessKernel kernel) {
    return kernel == PostprocessKernel::Sve ? "sve" : "scalar";
}

bool validate_mode(const std::string& mode) {
    return mode == "layout" || mode == "kblas" || mode == "sme" || mode == "both";
}

bool validate_post_mode(const std::string& mode) {
    return mode == "scalar" || mode == "sve" || mode == "both";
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
    int repeat = 5;
    if (argc > 1) {
        repeat = std::max(1, std::atoi(argv[1]));
    }

    int warmup = 1;
    if (argc > 2) {
        warmup = std::max(0, std::atoi(argv[2]));
    }

    int windows = 128;
    if (argc > 3) {
        windows = std::max(1, std::atoi(argv[3]));
    }
    windows = std::min(windows, kWindowsTotal);

    std::string mode = "layout";
    if (argc > 4) {
        mode = argv[4];
    }
    if (!validate_mode(mode)) {
        std::cout << "Invalid mode='" << mode << "'. Expected layout, kblas, sme, or both.\n";
        return 1;
    }

    int threads = 1;
    if (argc > 5) {
        threads = std::max(1, std::atoi(argv[5]));
    }
    threads = std::min(threads, windows);

    bool run_check = false;
    if (argc > 6 && !parse_check_flag(argv[6], run_check)) {
        std::cout << "Invalid check flag='" << argv[6] << "'. Expected check or nocheck.\n";
        return 1;
    }

    int m_block = 64;
    if (argc > 7) {
        m_block = std::max(64, std::atoi(argv[7]));
    }

    std::string post_mode = "scalar";
    if (argc > 8) {
        post_mode = argv[8];
    }
    if (!validate_post_mode(post_mode)) {
        std::cout << "Invalid post mode='" << post_mode << "'. Expected scalar, sve, or both.\n";
        return 1;
    }
    if ((post_mode == "sve" || post_mode == "both") && !FUXI_NOVA_ENABLE_SVE) {
        std::cout << "Invalid post mode='" << post_mode
                  << "': rebuild with -DFUXI_NOVA_ENABLE_SVE=ON to enable SVE direct RoPE+pack.\n";
        return 1;
    }
    const bool run_scalar_post = post_mode == "scalar" || post_mode == "both";
    const bool run_sve_post = post_mode == "sve" || post_mode == "both";

    const int m = static_cast<int>(rows_for_windows(windows));
    std::cout << "FuxiNova Stage3.4-B QKV projection flow bench\n";
    std::cout << "pipeline scope: hidden -> fused QKV projection -> direct RoPE+attention-pack Q/K/V\n";
    std::cout << "shape: M=" << m
              << " K=" << kHidden
              << " N=" << kQkvDim
              << " windows=" << windows
              << " valid_tokens=" << kValidTokens
              << " padded_tokens=" << kPaddedTokens
              << " heads=" << kHeads
              << " head_dim=" << kHeadDim
              << " rope_scale=" << kRopeScale << "\n";
    std::cout << "repeat=" << repeat << " warmup=" << warmup
              << " mode=" << mode
              << " threads=" << threads
              << " correctness=" << (run_check ? "check" : "nocheck")
              << " m_block=" << m_block
              << " post=" << post_mode << "\n";
    std::cout << "build: SVE=" << (FUXI_NOVA_ENABLE_SVE ? "ON" : "OFF")
              << " KBLAS=" << (FUXI_NOVA_ENABLE_KBLAS ? "ON" : "OFF")
              << " SME=" << (FUXI_NOVA_ENABLE_SME ? "ON" : "OFF")
              << " SME_OPENMP_WORKER=" << (FUXI_NOVA_USE_OPENMP ? "ON" : "OFF") << "\n";
    print_size_summary(windows);

    ThreadTeam team(threads);
    std::vector<float> cos_values;
    std::vector<float> sin_values;
    build_freqs(windows, cos_values, sin_values);

    std::vector<std::uint16_t> hidden(rows_for_windows(windows) * kHidden);
    std::vector<std::uint16_t> weight(static_cast<std::size_t>(kHidden) * kQkvDim);
    std::vector<std::uint16_t> fused(rows_for_windows(windows) * kQkvDim);
    PackedQkv packed = make_packed_qkv(windows);
    std::vector<PostprocessScratch> post_scratch(static_cast<std::size_t>(threads));

    std::cout << "\nInitializing synthetic hidden/weight/fused buffers...\n";
    fill_hidden(hidden, windows, team);
    fill_weight(weight);
    fill_fused(fused, windows, team);

    if (run_check) {
        auto run_direct_self_check = [&](PostprocessKernel kernel) {
            PackedQkv ref = make_packed_qkv(windows);
            PackedQkv got = make_packed_qkv(windows);
            run_postprocess(fused, ref, cos_values, sin_values, windows, team, post_scratch, kernel);
            run_postprocess(fused, got, cos_values, sin_values, windows, team, post_scratch, kernel);
            std::cout << "\nCorrectness: direct postprocess self-check ("
                      << postprocess_kernel_name(kernel) << " post)\n";
            print_check_line("Q", compare_bf16(got.q, ref.q));
            print_check_line("K", compare_bf16(got.k, ref.k));
            print_check_line("V", compare_bf16(got.v, ref.v));
        };

        if (run_scalar_post) {
            run_direct_self_check(PostprocessKernel::Scalar);
        }
        if (run_sve_post) {
            run_direct_self_check(PostprocessKernel::Sve);
        }
        if (run_scalar_post && run_sve_post) {
            PackedQkv scalar = make_packed_qkv(windows);
            PackedQkv sve = make_packed_qkv(windows);
            run_postprocess(fused, scalar, cos_values, sin_values, windows, team, post_scratch, PostprocessKernel::Scalar);
            run_postprocess(fused, sve, cos_values, sin_values, windows, team, post_scratch, PostprocessKernel::Sve);
            std::cout << "\nCorrectness: SVE direct postprocess vs scalar direct postprocess\n";
            print_check_line("Q", compare_bf16(sve.q, scalar.q));
            print_check_line("K", compare_bf16(sve.k, scalar.k));
            print_check_line("V", compare_bf16(sve.v, scalar.v));
        }
    } else {
        std::cout << "\nCorrectness skipped by request. Use final argv 'check' for small-window validation.\n";
    }

    if (mode == "layout") {
        auto run_layout_with_post = [&](PostprocessKernel kernel) {
            for (int i = 0; i < warmup; ++i) {
                run_layout_variant(fused, packed, cos_values, sin_values, windows, team, post_scratch, kernel, 1);
            }
            const Timings timing = run_layout_variant(
                fused, packed, cos_values, sin_values, windows, team, post_scratch, kernel, repeat);
            const std::string name = std::string("layout_only_synthetic_fused_qkv_") +
                                     postprocess_kernel_name(kernel) + "_post";
            print_variant(name.c_str(), timing, m);
        };
        if (run_scalar_post) {
            run_layout_with_post(PostprocessKernel::Scalar);
        }
        if (run_sve_post) {
            run_layout_with_post(PostprocessKernel::Sve);
        }
    }

#if FUXI_NOVA_ENABLE_KBLAS
    if (mode == "kblas" || mode == "both") {
        auto run_kblas_with_post = [&](PostprocessKernel kernel) {
            for (int i = 0; i < warmup; ++i) {
                run_kblas_variant(m, hidden, weight, fused, packed, cos_values, sin_values, windows, team, post_scratch, kernel, 1);
            }
            const Timings timing = run_kblas_variant(
                m, hidden, weight, fused, packed, cos_values, sin_values, windows, team, post_scratch, kernel, repeat);
            const std::string name = std::string("kblas_fused_qkv_then_direct_pack_") +
                                     postprocess_kernel_name(kernel) + "_post";
            print_variant(name.c_str(), timing, m);
            std::cout << "  fused_qkv_nonfinite=" << count_nonfinite_bf16(fused) << "\n";
        };
        if (run_scalar_post) {
            run_kblas_with_post(PostprocessKernel::Scalar);
        }
        if (run_sve_post) {
            run_kblas_with_post(PostprocessKernel::Sve);
        }
    }
#else
    if (mode == "kblas" || mode == "both") {
        std::cout << "\nKBLAS build=OFF. Reconfigure with -DFUXI_NOVA_ENABLE_KBLAS=ON on the target machine.\n";
    }
#endif

#if FUXI_NOVA_ENABLE_SME
    if (mode == "sme" || mode == "both") {
        const auto sme_info = fuxi_nova::kernels::sme::query_runtime();
        std::cout << "\nSME runtime_available=" << (sme_info.available ? "yes" : "no")
                  << " svcntw=" << sme_info.svcntw
                  << " bf16_lanes=" << sme_info.bf16_lanes << "\n";
        if (!sme_info.available) {
            std::cout << "SME runtime unavailable; skip SME variant.\n";
        } else if ((m % m_block) != 0 || (m_block % (4 * sme_info.svcntw)) != 0 || (kQkvDim % sme_info.svcntw) != 0) {
            std::cout << "SME shape unsupported: require M%m_block==0, m_block%(4*svcntw)==0, N%svcntw==0.\n";
        } else {
            std::vector<std::uint16_t> weight_packed(weight.size());
            const auto pack_begin = Clock::now();
            pack_b_2way(weight.data(), weight_packed.data(), kHidden, kQkvDim);
            const auto pack_end = Clock::now();
            std::cout << "  static_weight_pack_b_2way=" << elapsed_ms(pack_begin, pack_end)
                      << " ms (offline/static; not counted in hot total)\n";

            AlignedScratch scratch(threads, m_block);
            if (run_check && sme_shape_supported(m, m_block, kQkvDim, kHidden, sme_info.svcntw)) {
                run_sme_projection_sampled_check(
                    m,
                    m_block,
                    hidden,
                    weight,
                    weight_packed,
                    team,
                    scratch);
            }
#if FUXI_NOVA_ENABLE_KBLAS
            if (run_check && (mode == "both" || mode == "sme") &&
                sme_shape_supported(m, m_block, kQkvDim, kHidden, sme_info.svcntw)) {
                if (run_scalar_post) {
                    run_kblas_vs_sme_check(
                        m,
                        m_block,
                        threads,
                        hidden,
                        weight,
                        weight_packed,
                        cos_values,
                        sin_values,
                        windows,
                        team,
                        scratch,
                        post_scratch,
                        PostprocessKernel::Scalar);
                }
                if (run_sve_post) {
                    run_kblas_vs_sme_check(
                        m,
                        m_block,
                        threads,
                        hidden,
                        weight,
                        weight_packed,
                        cos_values,
                        sin_values,
                        windows,
                        team,
                        scratch,
                        post_scratch,
                        PostprocessKernel::Sve);
                }
            }
#endif
            auto run_sme_with_post = [&](PostprocessKernel kernel) {
                for (int i = 0; i < warmup; ++i) {
                    run_sme_variant(
                        m, m_block, threads, hidden, weight_packed, fused, packed, cos_values, sin_values, windows, team, scratch, post_scratch, kernel, 1);
                }
                const Timings timing = run_sme_variant(
                    m, m_block, threads, hidden, weight_packed, fused, packed, cos_values, sin_values, windows, team, scratch, post_scratch, kernel, repeat);
                const std::string name = std::string("sme_scratch_fused_qkv_then_direct_pack_") +
                                         postprocess_kernel_name(kernel) + "_post";
                print_variant(name.c_str(), timing, m);
                std::cout << "  fused_qkv_nonfinite=" << count_nonfinite_bf16(fused) << "\n";
            };
            if (run_scalar_post) {
                run_sme_with_post(PostprocessKernel::Scalar);
            }
            if (run_sve_post) {
                run_sme_with_post(PostprocessKernel::Sve);
            }
        }
    }
#else
    if (mode == "sme" || mode == "both") {
        std::cout << "\nSME build=OFF. Reconfigure with -DFUXI_NOVA_ENABLE_SME=ON on the target machine.\n";
    }
#endif

    std::cout << "\ng_sink=" << std::fixed << std::setprecision(6) << g_benchmark_sink << "\n";
    return 0;
}
