#include "fuxi_nova/activation.h"
#include "fuxi_nova/static_config.h"

#ifndef FUXI_NOVA_ENABLE_SVE
#define FUXI_NOVA_ENABLE_SVE 0
#endif

#ifndef FUXI_NOVA_ENABLE_SME
#define FUXI_NOVA_ENABLE_SME 0
#endif

#if FUXI_NOVA_ENABLE_SVE
#include <arm_sve.h>
#endif

#if FUXI_NOVA_ENABLE_SME
#include "fuxi_nova/kernels/sme_kernel.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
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
constexpr int kGridH = fuxi_nova::StaticConfig::kGridH;
constexpr int kGridW = fuxi_nova::StaticConfig::kGridW;
constexpr int kWindowGridH = fuxi_nova::StaticConfig::kWindowGridH;
constexpr int kWindowGridW = fuxi_nova::StaticConfig::kWindowGridW;
constexpr int kTokens = fuxi_nova::StaticConfig::kTokens;
constexpr int kValidTokens = fuxi_nova::StaticConfig::kWindowTokens;
constexpr int kPaddedTokens = fuxi_nova::StaticConfig::kWindowTokensPadded;
constexpr int kHidden = fuxi_nova::StaticConfig::kHidden;
constexpr int kFfnHidden = fuxi_nova::StaticConfig::kFfnHidden;
constexpr int kHeads = fuxi_nova::StaticConfig::kHeads;
constexpr int kHeadDim = fuxi_nova::StaticConfig::kHeadDim;
constexpr int kHalfDim = kHeadDim / 2;
constexpr int kQkvDim = 3 * kHidden;
constexpr int kPostprocessTileTokens = 32;
constexpr float kAttentionScale = 1.0f / 8.0f;
constexpr float kRopeScale = 6.25f;
constexpr float kRopeTheta = 10000.0f;
volatile double g_benchmark_sink = 0.0;

struct PackedQkv {
    std::vector<std::uint16_t> q;
    std::vector<std::uint16_t> k;
    std::vector<std::uint16_t> v;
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

struct ProjectionScratch {
    std::vector<void*> raw;
    std::vector<std::uint16_t*> ptrs;
    std::vector<float> thread_sinks;

    ProjectionScratch(int threads, int m_block, int max_k = kHidden) {
        raw.resize(static_cast<std::size_t>(threads), nullptr);
        ptrs.resize(static_cast<std::size_t>(threads), nullptr);
        thread_sinks.resize(static_cast<std::size_t>(threads), 0.0f);
        const std::size_t bytes = static_cast<std::size_t>(m_block) * max_k * sizeof(std::uint16_t);
        for (int tid = 0; tid < threads; ++tid) {
            if (posix_memalign(&raw[static_cast<std::size_t>(tid)], 64, bytes) != 0) {
                std::abort();
            }
            ptrs[static_cast<std::size_t>(tid)] = static_cast<std::uint16_t*>(raw[static_cast<std::size_t>(tid)]);
        }
    }

    ProjectionScratch(const ProjectionScratch&) = delete;
    ProjectionScratch& operator=(const ProjectionScratch&) = delete;

    ~ProjectionScratch() {
        for (void* ptr : raw) {
            std::free(ptr);
        }
    }
};

struct AttentionScratch {
    std::vector<std::uint16_t> q_packed;
    std::vector<std::uint16_t> kt_rowmajor;
    std::vector<std::uint16_t> kt_packed;
    std::vector<std::uint16_t> v_packed;
    std::vector<std::uint16_t> s;
    std::vector<std::uint16_t> p;
    std::vector<std::uint16_t> p_packed;
    std::vector<float> softmax_scratch;

    AttentionScratch()
        : q_packed(static_cast<std::size_t>(kPaddedTokens) * kHeadDim),
          kt_rowmajor(static_cast<std::size_t>(kHeadDim) * kPaddedTokens),
          kt_packed(static_cast<std::size_t>(kHeadDim) * kPaddedTokens),
          v_packed(static_cast<std::size_t>(kPaddedTokens) * kHeadDim),
          s(static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens),
          p(static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens),
          p_packed(static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens),
          softmax_scratch(kValidTokens) {}
};

struct AttentionWorkerTimings {
    double input_pack_ms = 0.0;
    double qk_ms = 0.0;
    double softmax_ms = 0.0;
    double p_pack_ms = 0.0;
    double pv_ms = 0.0;
};

struct AttentionTimings {
    double input_pack_thread_avg_ms = 0.0;
    double qk_thread_avg_ms = 0.0;
    double softmax_thread_avg_ms = 0.0;
    double p_pack_thread_avg_ms = 0.0;
    double pv_thread_avg_ms = 0.0;
    double worker_thread_avg_total_ms = 0.0;
    double wall_ms = 0.0;
};

struct WoTimings {
    double input_layout_ms = 0.0;
    double projection_ms = 0.0;
    double total_ms = 0.0;
};

struct PipelineTimings {
    double projection_pack_only_ms = 0.0;
    double projection_ms = 0.0;
    double rope_pack_ms = 0.0;
    AttentionTimings attention;
    WoTimings wo;
    double total_ms = 0.0;
};

struct FfnTimings {
    double w1_ms = 0.0;
    double w3_ms = 0.0;
    double gate_ms = 0.0;
    double w2_ms = 0.0;
    double total_ms = 0.0;
};

struct BlockTimings {
    double norm1_ms = 0.0;
    double token_to_windows_ms = 0.0;
    PipelineTimings attention;
    double windows_to_token_ms = 0.0;
    double residual1_ms = 0.0;
    double norm2_ms = 0.0;
    FfnTimings ffn;
    double residual2_ms = 0.0;
    double total_ms = 0.0;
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

struct FloatCheckStats {
    float max_abs = 0.0f;
    float mean_abs = 0.0f;
    float rmse = 0.0f;
    float ref_mean = 0.0f;
    float ref_std = 0.0f;
    float rmse_over_ref_std_pct = 0.0f;
    float max_rel_pct = 0.0f;
    float p50_abs = 0.0f;
    float p90_abs = 0.0f;
    float p99_abs = 0.0f;
    float p50_rel_pct = 0.0f;
    float p90_rel_pct = 0.0f;
    float p99_rel_pct = 0.0f;
    std::size_t bad_abs_1e2 = 0;
    std::size_t bad_abs_5e2 = 0;
    std::size_t bad_abs_1e1 = 0;
    std::size_t bad_rel_1pct = 0;
    std::size_t bad_rel_5pct = 0;
    std::size_t nonfinite = 0;
    std::size_t compared = 0;
    std::size_t first_bad_index = std::numeric_limits<std::size_t>::max();
};

struct CheckSlice {
    int window = 0;
    int head = 0;
};

struct PackedQkvCheckStats {
    CheckStats q;
    CheckStats k;
    CheckStats v;
    CheckStats q_pad;
    CheckStats k_pad;
    CheckStats v_pad;
    int sampled_windows = 0;
    int sampled_tokens = 0;
    int sampled_heads = 0;
    bool sampled_masked_window = false;
};

enum class PostprocessKernel {
    Scalar,
    Sve,
};

enum class MaskMode {
    NoMask,
    OddLastRow,
    Both,
};

struct VariantConfig {
    const char* name = "nomask_even";
    bool odd_last_row_mask = false;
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

    int size() const {
        return threads_;
    }

    void run(int work_items, const std::function<void(int, int)>& fn) {
        run_indexed(work_items, [&](int, int begin, int end) {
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

void fill_weight(std::vector<std::uint16_t>& weight, std::uint32_t seed = 211) {
    for (std::size_t i = 0; i < weight.size(); ++i) {
        weight[i] = deterministic_bf16(i, seed);
    }
}

template <typename T>
std::vector<T> read_binary_exact(const std::filesystem::path& path, std::size_t expected_count) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("failed to open " + path.string());
    }
    const std::streamoff size = in.tellg();
    const std::size_t expected_bytes = expected_count * sizeof(T);
    if (size < 0 || static_cast<std::size_t>(size) != expected_bytes) {
        throw std::runtime_error(
            "unexpected file size for " + path.string() +
            ": got " + std::to_string(static_cast<long long>(size)) +
            " bytes, expected " + std::to_string(expected_bytes));
    }
    std::vector<T> out(expected_count);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(expected_bytes));
    if (!in) {
        throw std::runtime_error("failed to read " + path.string());
    }
    return out;
}

std::filesystem::path normalize_dump_root(std::filesystem::path root) {
    if (std::filesystem::exists(root / "manifest.json")) {
        return root;
    }
    if (std::filesystem::exists(root / "rank000" / "manifest.json")) {
        return root / "rank000";
    }
    throw std::runtime_error(
        "dump root must contain manifest.json or rank000/manifest.json: " + root.string());
}

std::string block_file_prefix(int block) {
    return std::string("block") + (block < 10 ? "0" : "") + std::to_string(block);
}

std::filesystem::path dump_input_path(const std::filesystem::path& dump_root, int block) {
    const int seq = 100 + block * 10;
    std::ostringstream name;
    name << std::setw(3) << std::setfill('0') << seq
         << "_" << block_file_prefix(block)
         << "_attn_input_f32_AttnWindows_128x625x1536.bin";
    return dump_root / name.str();
}

std::filesystem::path dump_output_path(const std::filesystem::path& dump_root, int block) {
    const int seq = 101 + block * 10;
    std::ostringstream name;
    name << std::setw(3) << std::setfill('0') << seq
         << "_" << block_file_prefix(block)
         << "_attn_output_f32_AttnWindows_128x625x1536.bin";
    return dump_root / name.str();
}

std::filesystem::path dump_block_input_path(const std::filesystem::path& dump_root, int block) {
    const int seq = 200 + block * 10;
    std::ostringstream name;
    name << std::setw(3) << std::setfill('0') << seq
         << "_" << block_file_prefix(block)
         << "_block_input_f32_BlockTokenMajor_80000x1536.bin";
    return dump_root / name.str();
}

std::filesystem::path dump_block_modulation_path(const std::filesystem::path& dump_root, int block) {
    const int seq = 201 + block * 10;
    std::ostringstream name;
    name << std::setw(3) << std::setfill('0') << seq
         << "_" << block_file_prefix(block)
         << "_block_modulation_f32_BlockModulation_4x1536.bin";
    return dump_root / name.str();
}

std::filesystem::path dump_block_output_path(const std::filesystem::path& dump_root, int block) {
    const int seq = 202 + block * 10;
    std::ostringstream name;
    name << std::setw(3) << std::setfill('0') << seq
         << "_" << block_file_prefix(block)
         << "_block_output_f32_BlockTokenMajor_80000x1536.bin";
    return dump_root / name.str();
}

std::filesystem::path dump_freq_path(const std::filesystem::path& dump_root, const char* kind) {
    const int seq = std::string(kind) == "cos" ? 10 : 11;
    std::ostringstream name;
    name << std::setw(3) << std::setfill('0') << seq
         << "_freqs_" << kind << "_f32_RopeFreqs_80000x32.bin";
    return dump_root / name.str();
}

std::filesystem::path resolve_weight_file(
    const std::filesystem::path& weight_root,
    const std::string& filename) {
    const std::filesystem::path nested = weight_root / "weights" / filename;
    if (std::filesystem::exists(nested)) {
        return nested;
    }
    const std::filesystem::path direct = weight_root / filename;
    if (std::filesystem::exists(direct)) {
        return direct;
    }
    throw std::runtime_error("missing weight file: " + nested.string() + " or " + direct.string());
}

std::string attention_weight_filename(int block, const char* name) {
    return "decoder_layers_" + std::to_string(block) + "_attn_" + name + "_weight.bin.transposed";
}

std::string ffn_weight_filename(int block, const char* name) {
    return "decoder_layers_" + std::to_string(block) + "_mlp_" + name + "_weight.bin.transposed";
}

std::string norm_weight_filename(int block, const char* name) {
    return "decoder_layers_" + std::to_string(block) + "_" + name + "_weight.bin";
}

void f32_to_bf16_vector(
    const std::vector<float>& src,
    std::vector<std::uint16_t>& dst,
    ThreadTeam& team) {
    dst.resize(src.size());
    const int chunks = team.size() * 8;
    team.run(chunks, [&](int begin, int end) {
        for (int chunk = begin; chunk < end; ++chunk) {
            const std::size_t start = (src.size() * static_cast<std::size_t>(chunk)) / static_cast<std::size_t>(chunks);
            const std::size_t finish = (src.size() * static_cast<std::size_t>(chunk + 1)) / static_cast<std::size_t>(chunks);
            for (std::size_t i = start; i < finish; ++i) {
                dst[i] = f32_to_bf16(src[i]);
            }
        }
    });
}

std::vector<std::uint16_t> load_f32_dump_as_bf16(
    const std::filesystem::path& path,
    std::size_t expected_count,
    ThreadTeam& team,
    std::vector<float>* keep_f32 = nullptr) {
    std::vector<float> f32 = read_binary_exact<float>(path, expected_count);
    std::vector<std::uint16_t> bf16;
    f32_to_bf16_vector(f32, bf16, team);
    if (keep_f32 != nullptr) {
        *keep_f32 = std::move(f32);
    }
    return bf16;
}

std::vector<std::uint16_t> load_bf16_weight(
    const std::filesystem::path& weight_root,
    const std::string& filename,
    std::size_t expected_count) {
    return read_binary_exact<std::uint16_t>(resolve_weight_file(weight_root, filename), expected_count);
}

std::vector<std::uint16_t> load_qkv_weight_transposed(
    const std::filesystem::path& weight_root,
    int block) {
    const std::size_t single_count = static_cast<std::size_t>(kHidden) * kHidden;
    const std::vector<std::uint16_t> wq =
        load_bf16_weight(weight_root, attention_weight_filename(block, "wq"), single_count);
    const std::vector<std::uint16_t> wk =
        load_bf16_weight(weight_root, attention_weight_filename(block, "wk"), single_count);
    const std::vector<std::uint16_t> wv =
        load_bf16_weight(weight_root, attention_weight_filename(block, "wv"), single_count);

    std::vector<std::uint16_t> fused(static_cast<std::size_t>(kHidden) * kQkvDim);
    for (int row = 0; row < kHidden; ++row) {
        std::uint16_t* dst = fused.data() + static_cast<std::size_t>(row) * kQkvDim;
        std::memcpy(dst, wq.data() + static_cast<std::size_t>(row) * kHidden, static_cast<std::size_t>(kHidden) * sizeof(std::uint16_t));
        std::memcpy(dst + kHidden, wk.data() + static_cast<std::size_t>(row) * kHidden, static_cast<std::size_t>(kHidden) * sizeof(std::uint16_t));
        std::memcpy(dst + 2 * kHidden, wv.data() + static_cast<std::size_t>(row) * kHidden, static_cast<std::size_t>(kHidden) * sizeof(std::uint16_t));
    }
    return fused;
}

std::vector<std::uint16_t> load_wo_weight_transposed(
    const std::filesystem::path& weight_root,
    int block) {
    return load_bf16_weight(
        weight_root,
        attention_weight_filename(block, "wo"),
        static_cast<std::size_t>(kHidden) * kHidden);
}

std::vector<std::uint16_t> load_ffn_weight_transposed(
    const std::filesystem::path& weight_root,
    int block,
    const char* name) {
    const std::size_t expected_count =
        (std::string(name) == "w2")
            ? static_cast<std::size_t>(kFfnHidden) * kHidden
            : static_cast<std::size_t>(kHidden) * kFfnHidden;
    return load_bf16_weight(weight_root, ffn_weight_filename(block, name), expected_count);
}

std::vector<std::uint16_t> load_norm_weight(
    const std::filesystem::path& weight_root,
    int block,
    const char* name) {
    return load_bf16_weight(weight_root, norm_weight_filename(block, name), kHidden);
}

std::vector<float> load_f32_weight_optional(
    const std::filesystem::path& weight_root,
    const std::string& filename,
    std::size_t expected_count) {
    const std::filesystem::path nested = weight_root / "weights_f32" / filename;
    if (std::filesystem::exists(nested)) {
        return read_binary_exact<float>(nested, expected_count);
    }
    return {};
}

std::vector<float> load_qkv_weight_transposed_f32_optional(
    const std::filesystem::path& weight_root,
    int block) {
    const std::size_t single_count = static_cast<std::size_t>(kHidden) * kHidden;
    const std::vector<float> wq =
        load_f32_weight_optional(weight_root, attention_weight_filename(block, "wq"), single_count);
    const std::vector<float> wk =
        load_f32_weight_optional(weight_root, attention_weight_filename(block, "wk"), single_count);
    const std::vector<float> wv =
        load_f32_weight_optional(weight_root, attention_weight_filename(block, "wv"), single_count);
    if (wq.empty() || wk.empty() || wv.empty()) {
        return {};
    }

    std::vector<float> fused(static_cast<std::size_t>(kHidden) * kQkvDim);
    for (int row = 0; row < kHidden; ++row) {
        float* dst = fused.data() + static_cast<std::size_t>(row) * kQkvDim;
        std::memcpy(dst, wq.data() + static_cast<std::size_t>(row) * kHidden, static_cast<std::size_t>(kHidden) * sizeof(float));
        std::memcpy(dst + kHidden, wk.data() + static_cast<std::size_t>(row) * kHidden, static_cast<std::size_t>(kHidden) * sizeof(float));
        std::memcpy(dst + 2 * kHidden, wv.data() + static_cast<std::size_t>(row) * kHidden, static_cast<std::size_t>(kHidden) * sizeof(float));
    }
    return fused;
}

PackedQkv make_packed_qkv(int windows) {
    PackedQkv qkv;
    qkv.q.resize(packed_elements(windows));
    qkv.k.resize(packed_elements(windows));
    qkv.v.resize(packed_elements(windows));
    return qkv;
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

void build_shifted_last_row_mask(std::vector<float>& mask) {
    mask.assign(static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens, 0.0f);
    const int shift_h = fuxi_nova::StaticConfig::kWindowH / 2;
    const int split_row = fuxi_nova::StaticConfig::kWindowH - shift_h;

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

bool is_last_latitude_window(int window) {
    return (window / kWindowGridW) == (kWindowGridH - 1);
}

int count_masked_windows(int windows) {
    int count = 0;
    for (int window = 0; window < windows; ++window) {
        if (is_last_latitude_window(window)) {
            ++count;
        }
    }
    return count;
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

void prepare_attention_slice_inputs(
    const PackedQkv& qkv,
    int window,
    int head,
    AttentionScratch& scratch) {
    const std::uint16_t* q = qkv.q.data() + packed_index(window, head, 0, 0);
    const std::uint16_t* k = qkv.k.data() + packed_index(window, head, 0, 0);
    const std::uint16_t* v = qkv.v.data() + packed_index(window, head, 0, 0);

    pack_a_2way(q, scratch.q_packed.data(), kPaddedTokens, kHeadDim);

    for (int dim = 0; dim < kHeadDim; ++dim) {
        for (int token = 0; token < kPaddedTokens; ++token) {
            scratch.kt_rowmajor[static_cast<std::size_t>(dim) * kPaddedTokens + token] =
                k[static_cast<std::size_t>(token) * kHeadDim + dim];
        }
    }
    pack_b_2way(scratch.kt_rowmajor.data(), scratch.kt_packed.data(), kHeadDim, kPaddedTokens);
    pack_b_2way(v, scratch.v_packed.data(), kPaddedTokens, kHeadDim);
}

#if FUXI_NOVA_ENABLE_SME
void run_attention_slice_sme(
    const PackedQkv& qkv,
    std::vector<std::uint16_t>& output,
    const float* mask,
    int window,
    int head,
    AttentionScratch& scratch,
    AttentionWorkerTimings& timings) {
    const auto pack_begin = Clock::now();
    prepare_attention_slice_inputs(qkv, window, head, scratch);
    const auto pack_end = Clock::now();

    fuxi_nova::kernels::sme::gemm_4za_packed(
        kPaddedTokens,
        kPaddedTokens,
        kHeadDim,
        scratch.q_packed.data(),
        scratch.kt_packed.data(),
        scratch.s.data(),
        kPaddedTokens);
    const auto qk_end = Clock::now();

    softmax_valid_bf16(scratch.s.data(), mask, scratch.p.data(), scratch.softmax_scratch.data());
    const auto softmax_end = Clock::now();

    pack_a_2way(scratch.p.data(), scratch.p_packed.data(), kPaddedTokens, kPaddedTokens);
    const auto p_pack_end = Clock::now();

    std::uint16_t* o = output.data() + packed_index(window, head, 0, 0);
    fuxi_nova::kernels::sme::gemm_4za_packed(
        kPaddedTokens,
        kHeadDim,
        kPaddedTokens,
        scratch.p_packed.data(),
        scratch.v_packed.data(),
        o,
        kHeadDim);
    const auto pv_end = Clock::now();

    timings.input_pack_ms += elapsed_ms(pack_begin, pack_end);
    timings.qk_ms += elapsed_ms(pack_end, qk_end);
    timings.softmax_ms += elapsed_ms(qk_end, softmax_end);
    timings.p_pack_ms += elapsed_ms(softmax_end, p_pack_end);
    timings.pv_ms += elapsed_ms(p_pack_end, pv_end);
}

AttentionTimings run_attention_core_sme(
    const PackedQkv& qkv,
    std::vector<std::uint16_t>& output,
    const float* shifted_last_row_mask,
    bool odd_last_row_mask,
    int windows,
    ThreadTeam& team,
    std::vector<AttentionScratch>& scratch_by_thread) {
    const int slices = windows * kHeads;
    std::vector<AttentionWorkerTimings> worker_timings(static_cast<std::size_t>(team.size()));

    const auto wall_begin = Clock::now();
    team.run_indexed(slices, [&](int tid, int task_begin, int task_end) {
        AttentionScratch& scratch = scratch_by_thread[static_cast<std::size_t>(tid)];
        AttentionWorkerTimings& local_timing = worker_timings[static_cast<std::size_t>(tid)];
        for (int task = task_begin; task < task_end; ++task) {
            const int window = task / kHeads;
            const int head = task % kHeads;
            const float* mask = (odd_last_row_mask && is_last_latitude_window(window)) ? shifted_last_row_mask : nullptr;
            run_attention_slice_sme(qkv, output, mask, window, head, scratch, local_timing);
        }
    });
    const auto wall_end = Clock::now();

    AttentionWorkerTimings sum;
    for (const AttentionWorkerTimings& timing : worker_timings) {
        sum.input_pack_ms += timing.input_pack_ms;
        sum.qk_ms += timing.qk_ms;
        sum.softmax_ms += timing.softmax_ms;
        sum.p_pack_ms += timing.p_pack_ms;
        sum.pv_ms += timing.pv_ms;
    }

    AttentionTimings out;
    const double inv_threads = 1.0 / static_cast<double>(team.size());
    out.input_pack_thread_avg_ms = sum.input_pack_ms * inv_threads;
    out.qk_thread_avg_ms = sum.qk_ms * inv_threads;
    out.softmax_thread_avg_ms = sum.softmax_ms * inv_threads;
    out.p_pack_thread_avg_ms = sum.p_pack_ms * inv_threads;
    out.pv_thread_avg_ms = sum.pv_ms * inv_threads;
    out.worker_thread_avg_total_ms =
        (sum.input_pack_ms + sum.qk_ms + sum.softmax_ms + sum.p_pack_ms + sum.pv_ms) * inv_threads;
    out.wall_ms = elapsed_ms(wall_begin, wall_end);
    return out;
}

double run_output_packed_to_wo_input(
    const std::vector<std::uint16_t>& output_packed,
    std::vector<std::uint16_t>& wo_input,
    int windows,
    ThreadTeam& team) {
    const auto begin = Clock::now();
    team.run(windows, [&](int window_begin, int window_end) {
        for (int window = window_begin; window < window_end; ++window) {
            for (int token = 0; token < kValidTokens; ++token) {
                std::uint16_t* dst =
                    wo_input.data() + (static_cast<std::size_t>(window) * kValidTokens + token) * kHidden;
                for (int head = 0; head < kHeads; ++head) {
                    const std::uint16_t* src = output_packed.data() + packed_index(window, head, token, 0);
                    std::memcpy(
                        dst + head * kHeadDim,
                        src,
                        static_cast<std::size_t>(kHeadDim) * sizeof(std::uint16_t));
                }
            }
        }
    });
    const auto end = Clock::now();
    return elapsed_ms(begin, end);
}

bool check_sme_shape(int m, int n, int k, int svcntw, std::string& reason) {
    if ((k % 2) != 0) {
        reason = "K is not even";
        return false;
    }
    if ((m % (4 * svcntw)) != 0) {
        reason = "M is not a multiple of 4*svcntw";
        return false;
    }
    if ((n % svcntw) != 0) {
        reason = "N is not a multiple of svcntw";
        return false;
    }
    return true;
}

bool check_sme_projection_shape(int m, int m_block, int n, int k, int svcntw, std::string& reason) {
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

PipelineTimings run_sme_full_flow(
    int m,
    int m_block,
    const std::vector<std::uint16_t>& hidden,
    const std::vector<std::uint16_t>& weight_packed,
    std::vector<std::uint16_t>& fused,
    PackedQkv& packed,
    std::vector<std::uint16_t>& output,
    bool enable_wo,
    const std::vector<std::uint16_t>& wo_weight_packed,
    std::vector<std::uint16_t>& wo_input,
    std::vector<std::uint16_t>& wo_output,
    const std::vector<float>& cos_values,
    const std::vector<float>& sin_values,
    const std::vector<float>& shifted_last_row_mask,
    bool odd_last_row_mask,
    int windows,
    ThreadTeam& team,
    ProjectionScratch& projection_scratch,
    std::vector<PostprocessScratch>& post_scratch,
    std::vector<AttentionScratch>& attention_scratch,
    PostprocessKernel post_kernel,
    int repeat) {
    PipelineTimings total;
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
                projection_scratch.ptrs[static_cast<std::size_t>(tid)],
                &projection_scratch.thread_sinks[static_cast<std::size_t>(tid)]);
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
                projection_scratch.ptrs[static_cast<std::size_t>(tid)]);
        });
        const auto projection_end = Clock::now();

        const double rope_pack_ms =
            run_postprocess(fused, packed, cos_values, sin_values, windows, team, post_scratch, post_kernel);

        const AttentionTimings attention =
            run_attention_core_sme(
                packed,
                output,
                shifted_last_row_mask.data(),
                odd_last_row_mask,
                windows,
                team,
                attention_scratch);
        if (enable_wo) {
            const auto wo_begin = Clock::now();
            const double wo_input_layout_ms =
                run_output_packed_to_wo_input(output, wo_input, windows, team);

            const auto wo_projection_begin = Clock::now();
            team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
                fuxi_nova::kernels::sme::gemm_4za_scratch_packed_b_range(
                    block_begin * m_block,
                    block_end * m_block,
                    m_block,
                    kHidden,
                    kHidden,
                    wo_input.data(),
                    kHidden,
                    wo_weight_packed.data(),
                    wo_output.data(),
                    kHidden,
                    projection_scratch.ptrs[static_cast<std::size_t>(tid)]);
            });
            const auto wo_projection_end = Clock::now();

            total.wo.input_layout_ms += wo_input_layout_ms;
            total.wo.projection_ms += elapsed_ms(wo_projection_begin, wo_projection_end);
            total.wo.total_ms += elapsed_ms(wo_begin, wo_projection_end);
        }
        const auto total_end = Clock::now();

        total.projection_pack_only_ms += elapsed_ms(pack_only_begin, pack_only_end);
        total.projection_ms += elapsed_ms(projection_begin, projection_end);
        total.rope_pack_ms += rope_pack_ms;
        total.attention.input_pack_thread_avg_ms += attention.input_pack_thread_avg_ms;
        total.attention.qk_thread_avg_ms += attention.qk_thread_avg_ms;
        total.attention.softmax_thread_avg_ms += attention.softmax_thread_avg_ms;
        total.attention.p_pack_thread_avg_ms += attention.p_pack_thread_avg_ms;
        total.attention.pv_thread_avg_ms += attention.pv_thread_avg_ms;
        total.attention.worker_thread_avg_total_ms += attention.worker_thread_avg_total_ms;
        total.attention.wall_ms += attention.wall_ms;
        total.total_ms += elapsed_ms(total_begin, total_end);
    }

    const double inv = 1.0 / static_cast<double>(repeat);
    total.projection_pack_only_ms *= inv;
    total.projection_ms *= inv;
    total.rope_pack_ms *= inv;
    total.attention.input_pack_thread_avg_ms *= inv;
    total.attention.qk_thread_avg_ms *= inv;
    total.attention.softmax_thread_avg_ms *= inv;
    total.attention.p_pack_thread_avg_ms *= inv;
    total.attention.pv_thread_avg_ms *= inv;
    total.attention.worker_thread_avg_total_ms *= inv;
    total.attention.wall_ms *= inv;
    total.wo.input_layout_ms *= inv;
    total.wo.projection_ms *= inv;
    total.wo.total_ms *= inv;
    total.total_ms *= inv;

    for (float value : projection_scratch.thread_sinks) {
        g_benchmark_sink += value;
    }
    return total;
}

double run_rmsnorm_scale(
    const std::vector<std::uint16_t>& input,
    const std::vector<std::uint16_t>& norm_weight,
    const float* scale,
    std::vector<std::uint16_t>& output,
    ThreadTeam& team) {
    const auto begin = Clock::now();
    team.run(kTokens, [&](int row_begin, int row_end) {
        for (int row = row_begin; row < row_end; ++row) {
            const std::uint16_t* src = input.data() + static_cast<std::size_t>(row) * kHidden;
            std::uint16_t* dst = output.data() + static_cast<std::size_t>(row) * kHidden;
            double sum_sq = 0.0;
            for (int col = 0; col < kHidden; ++col) {
                const float value = bf16_to_f32(src[col]);
                sum_sq += static_cast<double>(value) * static_cast<double>(value);
            }
            const float inv_rms =
                1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(kHidden)) + 1.0e-6f);
            for (int col = 0; col < kHidden; ++col) {
                const float value =
                    bf16_to_f32(src[col]) * inv_rms * bf16_to_f32(norm_weight[col]) * (1.0f + scale[col]);
                dst[col] = f32_to_bf16(value);
            }
        }
    });
    return elapsed_ms(begin, Clock::now());
}

double run_token_to_attention_windows(
    const std::vector<std::uint16_t>& token_major,
    std::vector<std::uint16_t>& windows,
    bool shifted,
    ThreadTeam& team) {
    const auto begin = Clock::now();
    const int shift_h = fuxi_nova::StaticConfig::kWindowH / 2;
    const int shift_w = fuxi_nova::StaticConfig::kWindowW / 2;
    team.run(kWindowsTotal, [&](int window_begin, int window_end) {
        for (int window = window_begin; window < window_end; ++window) {
            const int window_h = window / kWindowGridW;
            const int window_w = window % kWindowGridW;
            for (int local_h = 0; local_h < fuxi_nova::StaticConfig::kWindowH; ++local_h) {
                const int shifted_h = window_h * fuxi_nova::StaticConfig::kWindowH + local_h;
                const int src_h = shifted ? (shifted_h + shift_h) % kGridH : shifted_h;
                for (int local_w = 0; local_w < fuxi_nova::StaticConfig::kWindowW; ++local_w) {
                    const int shifted_w = window_w * fuxi_nova::StaticConfig::kWindowW + local_w;
                    const int src_w = shifted ? (shifted_w + shift_w) % kGridW : shifted_w;
                    const int token = local_h * fuxi_nova::StaticConfig::kWindowW + local_w;
                    const std::uint16_t* src =
                        token_major.data() + (static_cast<std::size_t>(src_h) * kGridW + src_w) * kHidden;
                    std::uint16_t* dst =
                        windows.data() + (static_cast<std::size_t>(window) * kValidTokens + token) * kHidden;
                    std::memcpy(dst, src, static_cast<std::size_t>(kHidden) * sizeof(std::uint16_t));
                }
            }
        }
    });
    return elapsed_ms(begin, Clock::now());
}

double run_attention_windows_to_token(
    const std::vector<std::uint16_t>& windows,
    std::vector<std::uint16_t>& token_major,
    bool shifted,
    ThreadTeam& team) {
    const auto begin = Clock::now();
    const int shift_h = fuxi_nova::StaticConfig::kWindowH / 2;
    const int shift_w = fuxi_nova::StaticConfig::kWindowW / 2;
    team.run(kWindowsTotal, [&](int window_begin, int window_end) {
        for (int window = window_begin; window < window_end; ++window) {
            const int window_h = window / kWindowGridW;
            const int window_w = window % kWindowGridW;
            for (int local_h = 0; local_h < fuxi_nova::StaticConfig::kWindowH; ++local_h) {
                const int shifted_h = window_h * fuxi_nova::StaticConfig::kWindowH + local_h;
                const int dst_h = shifted ? (shifted_h + shift_h) % kGridH : shifted_h;
                for (int local_w = 0; local_w < fuxi_nova::StaticConfig::kWindowW; ++local_w) {
                    const int shifted_w = window_w * fuxi_nova::StaticConfig::kWindowW + local_w;
                    const int dst_w = shifted ? (shifted_w + shift_w) % kGridW : shifted_w;
                    const int token = local_h * fuxi_nova::StaticConfig::kWindowW + local_w;
                    const std::uint16_t* src =
                        windows.data() + (static_cast<std::size_t>(window) * kValidTokens + token) * kHidden;
                    std::uint16_t* dst =
                        token_major.data() + (static_cast<std::size_t>(dst_h) * kGridW + dst_w) * kHidden;
                    std::memcpy(dst, src, static_cast<std::size_t>(kHidden) * sizeof(std::uint16_t));
                }
            }
        }
    });
    return elapsed_ms(begin, Clock::now());
}

double run_residual_gate(
    const std::vector<std::uint16_t>& residual,
    const std::vector<std::uint16_t>& branch,
    const float* gate,
    std::vector<std::uint16_t>& output,
    ThreadTeam& team) {
    const auto begin = Clock::now();
    team.run(kTokens, [&](int row_begin, int row_end) {
        for (int row = row_begin; row < row_end; ++row) {
            const std::uint16_t* residual_row = residual.data() + static_cast<std::size_t>(row) * kHidden;
            const std::uint16_t* branch_row = branch.data() + static_cast<std::size_t>(row) * kHidden;
            std::uint16_t* dst = output.data() + static_cast<std::size_t>(row) * kHidden;
            for (int col = 0; col < kHidden; ++col) {
                const float value = bf16_to_f32(residual_row[col]) + gate[col] * bf16_to_f32(branch_row[col]);
                dst[col] = f32_to_bf16(value);
            }
        }
    });
    return elapsed_ms(begin, Clock::now());
}

double run_silu_gate_inplace(
    std::uint16_t* w1_gate,
    const std::uint16_t* w3,
    std::size_t count,
    ThreadTeam& team) {
    const auto begin = Clock::now();
    const int chunks = std::max(1, team.size() * 16);
    team.run(chunks, [&](int chunk_begin, int chunk_end) {
        for (int chunk = chunk_begin; chunk < chunk_end; ++chunk) {
            const std::size_t start = (count * static_cast<std::size_t>(chunk)) / static_cast<std::size_t>(chunks);
            const std::size_t finish = (count * static_cast<std::size_t>(chunk + 1)) / static_cast<std::size_t>(chunks);
            for (std::size_t i = start; i < finish; ++i) {
                const float lhs = bf16_to_f32(w1_gate[i]);
                const float rhs = bf16_to_f32(w3[i]);
                w1_gate[i] = f32_to_bf16(fuxi_nova::silu_selected(lhs) * rhs);
            }
        }
    });
    return elapsed_ms(begin, Clock::now());
}

FfnTimings run_sme_ffn_token_flow(
    const std::vector<std::uint16_t>& input,
    const std::vector<std::uint16_t>& w1_packed,
    const std::vector<std::uint16_t>& w3_packed,
    const std::vector<std::uint16_t>& w2_packed,
    std::vector<std::uint16_t>& w1_gate,
    std::vector<std::uint16_t>& w3_out,
    std::vector<std::uint16_t>& output,
    int m_block,
    ThreadTeam& team,
    ProjectionScratch& scratch) {
    FfnTimings timings;
    const int m_blocks = kTokens / m_block;
    const auto total_begin = Clock::now();

    const auto w1_begin = Clock::now();
    team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
        fuxi_nova::kernels::sme::gemm_4za_scratch_packed_b_range(
            block_begin * m_block,
            block_end * m_block,
            m_block,
            kFfnHidden,
            kHidden,
            input.data(),
            kHidden,
            w1_packed.data(),
            w1_gate.data(),
            kFfnHidden,
            scratch.ptrs[static_cast<std::size_t>(tid)]);
    });
    const auto w1_end = Clock::now();

    const auto w3_begin = Clock::now();
    team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
        fuxi_nova::kernels::sme::gemm_4za_scratch_packed_b_range(
            block_begin * m_block,
            block_end * m_block,
            m_block,
            kFfnHidden,
            kHidden,
            input.data(),
            kHidden,
            w3_packed.data(),
            w3_out.data(),
            kFfnHidden,
            scratch.ptrs[static_cast<std::size_t>(tid)]);
    });
    const auto w3_end = Clock::now();

    const double gate_ms = run_silu_gate_inplace(w1_gate.data(), w3_out.data(), w1_gate.size(), team);

    const auto w2_begin = Clock::now();
    team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
        fuxi_nova::kernels::sme::gemm_4za_scratch_packed_b_range(
            block_begin * m_block,
            block_end * m_block,
            m_block,
            kHidden,
            kFfnHidden,
            w1_gate.data(),
            kFfnHidden,
            w2_packed.data(),
            output.data(),
            kHidden,
            scratch.ptrs[static_cast<std::size_t>(tid)]);
    });
    const auto w2_end = Clock::now();

    timings.w1_ms = elapsed_ms(w1_begin, w1_end);
    timings.w3_ms = elapsed_ms(w3_begin, w3_end);
    timings.gate_ms = gate_ms;
    timings.w2_ms = elapsed_ms(w2_begin, w2_end);
    timings.total_ms = elapsed_ms(total_begin, w2_end);
    return timings;
}

void accumulate_pipeline(BlockTimings& total, const PipelineTimings& value) {
    total.attention.projection_pack_only_ms += value.projection_pack_only_ms;
    total.attention.projection_ms += value.projection_ms;
    total.attention.rope_pack_ms += value.rope_pack_ms;
    total.attention.attention.input_pack_thread_avg_ms += value.attention.input_pack_thread_avg_ms;
    total.attention.attention.qk_thread_avg_ms += value.attention.qk_thread_avg_ms;
    total.attention.attention.softmax_thread_avg_ms += value.attention.softmax_thread_avg_ms;
    total.attention.attention.p_pack_thread_avg_ms += value.attention.p_pack_thread_avg_ms;
    total.attention.attention.pv_thread_avg_ms += value.attention.pv_thread_avg_ms;
    total.attention.attention.worker_thread_avg_total_ms += value.attention.worker_thread_avg_total_ms;
    total.attention.attention.wall_ms += value.attention.wall_ms;
    total.attention.wo.input_layout_ms += value.wo.input_layout_ms;
    total.attention.wo.projection_ms += value.wo.projection_ms;
    total.attention.wo.total_ms += value.wo.total_ms;
    total.attention.total_ms += value.total_ms;
}

void scale_pipeline(PipelineTimings& value, double factor) {
    value.projection_pack_only_ms *= factor;
    value.projection_ms *= factor;
    value.rope_pack_ms *= factor;
    value.attention.input_pack_thread_avg_ms *= factor;
    value.attention.qk_thread_avg_ms *= factor;
    value.attention.softmax_thread_avg_ms *= factor;
    value.attention.p_pack_thread_avg_ms *= factor;
    value.attention.pv_thread_avg_ms *= factor;
    value.attention.worker_thread_avg_total_ms *= factor;
    value.attention.wall_ms *= factor;
    value.wo.input_layout_ms *= factor;
    value.wo.projection_ms *= factor;
    value.wo.total_ms *= factor;
    value.total_ms *= factor;
}

void accumulate_ffn(FfnTimings& total, const FfnTimings& value) {
    total.w1_ms += value.w1_ms;
    total.w3_ms += value.w3_ms;
    total.gate_ms += value.gate_ms;
    total.w2_ms += value.w2_ms;
    total.total_ms += value.total_ms;
}

void scale_ffn(FfnTimings& value, double factor) {
    value.w1_ms *= factor;
    value.w3_ms *= factor;
    value.gate_ms *= factor;
    value.w2_ms *= factor;
    value.total_ms *= factor;
}

BlockTimings run_sme_block_flow(
    const std::vector<std::uint16_t>& block_input,
    const float* scale1,
    const float* gate1,
    const float* scale2,
    const float* gate2,
    const std::vector<std::uint16_t>& norm1_weight,
    const std::vector<std::uint16_t>& norm2_weight,
    const std::vector<std::uint16_t>& qkv_weight_packed,
    const std::vector<std::uint16_t>& wo_weight_packed,
    const std::vector<std::uint16_t>& w1_packed,
    const std::vector<std::uint16_t>& w3_packed,
    const std::vector<std::uint16_t>& w2_packed,
    const std::vector<float>& cos_values,
    const std::vector<float>& sin_values,
    const std::vector<float>& shifted_last_row_mask,
    bool shifted,
    int repeat,
    int m_block,
    ThreadTeam& team,
    ProjectionScratch& projection_scratch,
    std::vector<PostprocessScratch>& post_scratch,
    std::vector<AttentionScratch>& attention_scratch,
    PostprocessKernel post_kernel,
    std::vector<std::uint16_t>& norm1_out,
    std::vector<std::uint16_t>& attn_windows_input,
    std::vector<std::uint16_t>& fused,
    PackedQkv& packed,
    std::vector<std::uint16_t>& attn_packed_output,
    std::vector<std::uint16_t>& wo_input,
    std::vector<std::uint16_t>& attn_windows_output,
    std::vector<std::uint16_t>& attn_token_output,
    std::vector<std::uint16_t>& after_attn,
    std::vector<std::uint16_t>& norm2_out,
    std::vector<std::uint16_t>& w1_gate,
    std::vector<std::uint16_t>& w3_out,
    std::vector<std::uint16_t>& ffn_output,
    std::vector<std::uint16_t>& block_output) {
    BlockTimings total;
    const int m = kTokens;
    for (int i = 0; i < repeat; ++i) {
        const auto total_begin = Clock::now();
        total.norm1_ms += run_rmsnorm_scale(block_input, norm1_weight, scale1, norm1_out, team);
        total.token_to_windows_ms += run_token_to_attention_windows(norm1_out, attn_windows_input, shifted, team);

        const PipelineTimings attention = run_sme_full_flow(
            m,
            m_block,
            attn_windows_input,
            qkv_weight_packed,
            fused,
            packed,
            attn_packed_output,
            true,
            wo_weight_packed,
            wo_input,
            attn_windows_output,
            cos_values,
            sin_values,
            shifted_last_row_mask,
            shifted,
            kWindowsTotal,
            team,
            projection_scratch,
            post_scratch,
            attention_scratch,
            post_kernel,
            1);
        accumulate_pipeline(total, attention);

        total.windows_to_token_ms += run_attention_windows_to_token(attn_windows_output, attn_token_output, shifted, team);
        total.residual1_ms += run_residual_gate(block_input, attn_token_output, gate1, after_attn, team);
        total.norm2_ms += run_rmsnorm_scale(after_attn, norm2_weight, scale2, norm2_out, team);

        const FfnTimings ffn = run_sme_ffn_token_flow(
            norm2_out,
            w1_packed,
            w3_packed,
            w2_packed,
            w1_gate,
            w3_out,
            ffn_output,
            m_block,
            team,
            projection_scratch);
        accumulate_ffn(total.ffn, ffn);

        total.residual2_ms += run_residual_gate(after_attn, ffn_output, gate2, block_output, team);
        total.total_ms += elapsed_ms(total_begin, Clock::now());
    }

    const double inv = 1.0 / static_cast<double>(repeat);
    total.norm1_ms *= inv;
    total.token_to_windows_ms *= inv;
    scale_pipeline(total.attention, inv);
    total.windows_to_token_ms *= inv;
    total.residual1_ms *= inv;
    total.norm2_ms *= inv;
    scale_ffn(total.ffn, inv);
    total.residual2_ms *= inv;
    total.total_ms *= inv;
    return total;
}
#endif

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

void run_attention_reference_slice(
    const PackedQkv& qkv,
    const float* mask,
    int window,
    int head,
    std::vector<std::uint16_t>& ref_o) {
    std::vector<std::uint16_t> kt(static_cast<std::size_t>(kHeadDim) * kPaddedTokens);
    std::vector<std::uint16_t> s(static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens);
    std::vector<std::uint16_t> p(static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens);
    std::vector<float> softmax_scratch(kValidTokens);

    const std::uint16_t* q = qkv.q.data() + packed_index(window, head, 0, 0);
    const std::uint16_t* k = qkv.k.data() + packed_index(window, head, 0, 0);
    const std::uint16_t* v = qkv.v.data() + packed_index(window, head, 0, 0);

    for (int dim = 0; dim < kHeadDim; ++dim) {
        for (int token = 0; token < kPaddedTokens; ++token) {
            kt[static_cast<std::size_t>(dim) * kPaddedTokens + token] =
                k[static_cast<std::size_t>(token) * kHeadDim + dim];
        }
    }

    ref_o.assign(static_cast<std::size_t>(kPaddedTokens) * kHeadDim, f32_to_bf16(0.0f));
    matmul_ref_bf16(q, kt.data(), s.data(), kPaddedTokens, kPaddedTokens, kHeadDim);
    softmax_valid_bf16(s.data(), mask, p.data(), softmax_scratch.data());
    matmul_ref_bf16(p.data(), v, ref_o.data(), kPaddedTokens, kHeadDim, kPaddedTokens);
}

std::uint16_t scalar_rope_value_from_fused(
    const std::vector<std::uint16_t>& fused,
    const std::vector<float>& cos_values,
    const std::vector<float>& sin_values,
    int window,
    int token,
    int qkv_offset,
    int head,
    int dim) {
    const int pair = dim / 2;
    const int real_dim = 2 * pair;
    const int imag_dim = real_dim + 1;
    const int pos = window * kValidTokens + token;
    const float c = cos_values[static_cast<std::size_t>(pos) * kHalfDim + pair];
    const float s = sin_values[static_cast<std::size_t>(pos) * kHalfDim + pair];
    const float real = bf16_to_f32(fused[fused_index(window, token, qkv_offset, head, real_dim)]);
    const float imag = bf16_to_f32(fused[fused_index(window, token, qkv_offset, head, imag_dim)]);
    const float out = (dim % 2) == 0 ? real * c - imag * s : real * s + imag * c;
    return f32_to_bf16(out);
}

void run_attention_reference_slice_from_fused(
    const std::vector<std::uint16_t>& fused,
    const std::vector<float>& cos_values,
    const std::vector<float>& sin_values,
    const float* mask,
    int window,
    int head,
    std::vector<std::uint16_t>& ref_o) {
    std::vector<std::uint16_t> q(static_cast<std::size_t>(kPaddedTokens) * kHeadDim, f32_to_bf16(0.0f));
    std::vector<std::uint16_t> k(static_cast<std::size_t>(kPaddedTokens) * kHeadDim, f32_to_bf16(0.0f));
    std::vector<std::uint16_t> v(static_cast<std::size_t>(kPaddedTokens) * kHeadDim, f32_to_bf16(0.0f));
    std::vector<std::uint16_t> kt(static_cast<std::size_t>(kHeadDim) * kPaddedTokens, f32_to_bf16(0.0f));
    std::vector<std::uint16_t> s(static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens);
    std::vector<std::uint16_t> p(static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens);
    std::vector<float> softmax_scratch(kValidTokens);

    for (int token = 0; token < kValidTokens; ++token) {
        for (int dim = 0; dim < kHeadDim; ++dim) {
            q[static_cast<std::size_t>(token) * kHeadDim + dim] =
                scalar_rope_value_from_fused(fused, cos_values, sin_values, window, token, 0, head, dim);
            k[static_cast<std::size_t>(token) * kHeadDim + dim] =
                scalar_rope_value_from_fused(fused, cos_values, sin_values, window, token, kHidden, head, dim);
            v[static_cast<std::size_t>(token) * kHeadDim + dim] =
                fused[fused_index(window, token, 2 * kHidden, head, dim)];
        }
    }

    for (int dim = 0; dim < kHeadDim; ++dim) {
        for (int token = 0; token < kPaddedTokens; ++token) {
            kt[static_cast<std::size_t>(dim) * kPaddedTokens + token] =
                k[static_cast<std::size_t>(token) * kHeadDim + dim];
        }
    }

    ref_o.assign(static_cast<std::size_t>(kPaddedTokens) * kHeadDim, f32_to_bf16(0.0f));
    matmul_ref_bf16(q.data(), kt.data(), s.data(), kPaddedTokens, kPaddedTokens, kHeadDim);
    softmax_valid_bf16(s.data(), mask, p.data(), softmax_scratch.data());
    matmul_ref_bf16(p.data(), v.data(), ref_o.data(), kPaddedTokens, kHeadDim, kPaddedTokens);
}

CheckStats compare_bf16(const std::uint16_t* got, const std::uint16_t* ref, std::size_t count) {
    CheckStats stats;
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

template <typename GotFn, typename RefFn>
FloatCheckStats compare_float_like(std::size_t count, GotFn got_fn, RefFn ref_fn) {
    FloatCheckStats stats;
    stats.compared = count;
    std::vector<float> abs_errors;
    std::vector<float> rel_errors;
    abs_errors.reserve(count);
    rel_errors.reserve(count);

    double sum_abs = 0.0;
    double sum_sq = 0.0;
    double ref_sum = 0.0;
    double ref_sq_sum = 0.0;
    std::size_t ref_finite_count = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const float got = got_fn(i);
        const float ref = ref_fn(i);
        if (!std::isfinite(got) || !std::isfinite(ref)) {
            ++stats.nonfinite;
            if (stats.first_bad_index == std::numeric_limits<std::size_t>::max()) {
                stats.first_bad_index = i;
            }
            continue;
        }

        ref_sum += ref;
        ref_sq_sum += static_cast<double>(ref) * ref;
        ++ref_finite_count;
        const float abs_err = std::fabs(got - ref);
        const float rel_pct = std::fabs(ref) > 1.0e-6f ? abs_err / std::fabs(ref) * 100.0f : abs_err * 100.0f;
        stats.max_abs = std::max(stats.max_abs, abs_err);
        stats.max_rel_pct = std::max(stats.max_rel_pct, rel_pct);
        if (abs_err > 1.0e-2f) {
            ++stats.bad_abs_1e2;
            if (stats.first_bad_index == std::numeric_limits<std::size_t>::max()) {
                stats.first_bad_index = i;
            }
        }
        if (abs_err > 5.0e-2f) {
            ++stats.bad_abs_5e2;
        }
        if (abs_err > 1.0e-1f) {
            ++stats.bad_abs_1e1;
        }
        if (rel_pct > 1.0f) {
            ++stats.bad_rel_1pct;
        }
        if (rel_pct > 5.0f) {
            ++stats.bad_rel_5pct;
            if (stats.first_bad_index == std::numeric_limits<std::size_t>::max()) {
                stats.first_bad_index = i;
            }
        }
        sum_abs += abs_err;
        sum_sq += static_cast<double>(abs_err) * abs_err;
        abs_errors.push_back(abs_err);
        rel_errors.push_back(rel_pct);
    }

    const std::size_t finite_count = abs_errors.size();
    if (finite_count > 0) {
        stats.mean_abs = static_cast<float>(sum_abs / static_cast<double>(finite_count));
        stats.rmse = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(finite_count)));
        if (ref_finite_count > 0) {
            const double ref_mean = ref_sum / static_cast<double>(ref_finite_count);
            const double ref_var = std::max(
                0.0,
                ref_sq_sum / static_cast<double>(ref_finite_count) - ref_mean * ref_mean);
            stats.ref_mean = static_cast<float>(ref_mean);
            stats.ref_std = static_cast<float>(std::sqrt(ref_var));
            if (stats.ref_std > 0.0f) {
                stats.rmse_over_ref_std_pct = stats.rmse / stats.ref_std * 100.0f;
            }
        }
        auto percentile = [](std::vector<float>& values, double q) {
            const std::size_t idx = std::min(
                values.size() - 1,
                static_cast<std::size_t>(q * static_cast<double>(values.size() - 1)));
            std::nth_element(values.begin(), values.begin() + idx, values.end());
            return values[idx];
        };
        stats.p50_abs = percentile(abs_errors, 0.50);
        stats.p90_abs = percentile(abs_errors, 0.90);
        stats.p99_abs = percentile(abs_errors, 0.99);
        stats.p50_rel_pct = percentile(rel_errors, 0.50);
        stats.p90_rel_pct = percentile(rel_errors, 0.90);
        stats.p99_rel_pct = percentile(rel_errors, 0.99);
    }
    return stats;
}

FloatCheckStats compare_bf16_to_f32(const std::uint16_t* got, const float* ref, std::size_t count) {
    return compare_float_like(
        count,
        [&](std::size_t i) { return bf16_to_f32(got[i]); },
        [&](std::size_t i) { return ref[i]; });
}

FloatCheckStats compare_f32_to_bf16(const float* got, const std::uint16_t* ref, std::size_t count) {
    return compare_float_like(
        count,
        [&](std::size_t i) { return got[i]; },
        [&](std::size_t i) { return bf16_to_f32(ref[i]); });
}

FloatCheckStats compare_f32_to_f32(const float* got, const float* ref, std::size_t count) {
    return compare_float_like(
        count,
        [&](std::size_t i) { return got[i]; },
        [&](std::size_t i) { return ref[i]; });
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

FloatCheckStats compare_projection_sampled_f32_reference(
    const std::vector<std::uint16_t>& fused,
    const std::vector<float>& hidden_f32,
    const std::vector<float>& weight_f32,
    int m) {
    const std::vector<int> rows = make_projection_sample_rows(m);
    const std::vector<int> cols = make_projection_sample_cols();
    std::vector<float> got;
    std::vector<float> ref;
    got.reserve(rows.size() * cols.size());
    ref.reserve(rows.size() * cols.size());

    for (int row : rows) {
        const float* hidden_row = hidden_f32.data() + static_cast<std::size_t>(row) * kHidden;
        for (int col : cols) {
            float acc = 0.0f;
            for (int kk = 0; kk < kHidden; ++kk) {
                acc += hidden_row[kk] * weight_f32[static_cast<std::size_t>(kk) * kQkvDim + col];
            }
            got.push_back(bf16_to_f32(fused[static_cast<std::size_t>(row) * kQkvDim + col]));
            ref.push_back(acc);
        }
    }

    return compare_f32_to_f32(got.data(), ref.data(), got.size());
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
    return compare_bf16(got.data(), ref.data(), got.size());
}

std::vector<int> make_rope_sample_windows(int windows) {
    std::vector<int> indices;
    add_unique_index(indices, 0, windows);
    add_unique_index(indices, 1, windows);
    add_unique_index(indices, windows / 2, windows);
    add_unique_index(indices, windows - 1, windows);
    const int first_last_row = (kWindowGridH - 1) * kWindowGridW;
    if (first_last_row < windows) {
        add_unique_index(indices, first_last_row, windows);
        add_unique_index(indices, first_last_row + kWindowGridW / 2, windows);
        add_unique_index(indices, first_last_row + kWindowGridW - 1, windows);
    }
    std::sort(indices.begin(), indices.end());
    return indices;
}

std::vector<int> make_rope_sample_tokens() {
    std::vector<int> indices;
    add_unique_index(indices, 0, kValidTokens);
    add_unique_index(indices, 1, kValidTokens);
    add_unique_index(indices, fuxi_nova::StaticConfig::kWindowW - 1, kValidTokens);
    add_unique_index(indices, fuxi_nova::StaticConfig::kWindowW, kValidTokens);
    add_unique_index(indices, kValidTokens / 2, kValidTokens);
    add_unique_index(indices, kValidTokens - 2, kValidTokens);
    add_unique_index(indices, kValidTokens - 1, kValidTokens);
    std::sort(indices.begin(), indices.end());
    return indices;
}

std::vector<int> make_rope_sample_heads() {
    std::vector<int> indices;
    add_unique_index(indices, 0, kHeads);
    add_unique_index(indices, 1, kHeads);
    add_unique_index(indices, kHeads / 2, kHeads);
    add_unique_index(indices, kHeads - 1, kHeads);
    std::sort(indices.begin(), indices.end());
    return indices;
}

std::vector<int> make_padding_sample_tokens() {
    std::vector<int> indices;
    add_unique_index(indices, kValidTokens, kPaddedTokens);
    add_unique_index(indices, kValidTokens + 1, kPaddedTokens);
    add_unique_index(indices, kPaddedTokens - 1, kPaddedTokens);
    std::sort(indices.begin(), indices.end());
    return indices;
}

PackedQkvCheckStats compare_rope_pack_sampled(
    const std::vector<std::uint16_t>& fused,
    const PackedQkv& packed,
    const std::vector<float>& cos_values,
    const std::vector<float>& sin_values,
    int windows) {
    const std::vector<int> sample_windows = make_rope_sample_windows(windows);
    const std::vector<int> sample_tokens = make_rope_sample_tokens();
    const std::vector<int> sample_heads = make_rope_sample_heads();
    const std::vector<int> padding_tokens = make_padding_sample_tokens();

    std::vector<std::uint16_t> q_got;
    std::vector<std::uint16_t> q_ref;
    std::vector<std::uint16_t> k_got;
    std::vector<std::uint16_t> k_ref;
    std::vector<std::uint16_t> v_got;
    std::vector<std::uint16_t> v_ref;
    std::vector<std::uint16_t> q_pad_got;
    std::vector<std::uint16_t> q_pad_ref;
    std::vector<std::uint16_t> k_pad_got;
    std::vector<std::uint16_t> k_pad_ref;
    std::vector<std::uint16_t> v_pad_got;
    std::vector<std::uint16_t> v_pad_ref;

    const std::size_t valid_reserve =
        static_cast<std::size_t>(sample_windows.size()) * sample_tokens.size() * sample_heads.size() * kHeadDim;
    q_got.reserve(valid_reserve);
    q_ref.reserve(valid_reserve);
    k_got.reserve(valid_reserve);
    k_ref.reserve(valid_reserve);
    v_got.reserve(valid_reserve);
    v_ref.reserve(valid_reserve);

    const std::size_t pad_reserve =
        static_cast<std::size_t>(sample_windows.size()) * padding_tokens.size() * sample_heads.size() * kHeadDim;
    q_pad_got.reserve(pad_reserve);
    q_pad_ref.reserve(pad_reserve);
    k_pad_got.reserve(pad_reserve);
    k_pad_ref.reserve(pad_reserve);
    v_pad_got.reserve(pad_reserve);
    v_pad_ref.reserve(pad_reserve);

    const std::uint16_t zero = f32_to_bf16(0.0f);
    PackedQkvCheckStats stats;
    stats.sampled_windows = static_cast<int>(sample_windows.size());
    stats.sampled_tokens = static_cast<int>(sample_tokens.size());
    stats.sampled_heads = static_cast<int>(sample_heads.size());

    for (int window : sample_windows) {
        stats.sampled_masked_window = stats.sampled_masked_window || is_last_latitude_window(window);
        for (int head : sample_heads) {
            for (int token : sample_tokens) {
                for (int dim = 0; dim < kHeadDim; ++dim) {
                    q_got.push_back(packed.q[packed_index(window, head, token, dim)]);
                    q_ref.push_back(scalar_rope_value_from_fused(fused, cos_values, sin_values, window, token, 0, head, dim));
                    k_got.push_back(packed.k[packed_index(window, head, token, dim)]);
                    k_ref.push_back(scalar_rope_value_from_fused(fused, cos_values, sin_values, window, token, kHidden, head, dim));
                    v_got.push_back(packed.v[packed_index(window, head, token, dim)]);
                    v_ref.push_back(fused[fused_index(window, token, 2 * kHidden, head, dim)]);
                }
            }

            for (int token : padding_tokens) {
                for (int dim = 0; dim < kHeadDim; ++dim) {
                    q_pad_got.push_back(packed.q[packed_index(window, head, token, dim)]);
                    q_pad_ref.push_back(zero);
                    k_pad_got.push_back(packed.k[packed_index(window, head, token, dim)]);
                    k_pad_ref.push_back(zero);
                    v_pad_got.push_back(packed.v[packed_index(window, head, token, dim)]);
                    v_pad_ref.push_back(zero);
                }
            }
        }
    }

    stats.q = compare_bf16(q_got.data(), q_ref.data(), q_got.size());
    stats.k = compare_bf16(k_got.data(), k_ref.data(), k_got.size());
    stats.v = compare_bf16(v_got.data(), v_ref.data(), v_got.size());
    stats.q_pad = compare_bf16(q_pad_got.data(), q_pad_ref.data(), q_pad_got.size());
    stats.k_pad = compare_bf16(k_pad_got.data(), k_pad_ref.data(), k_pad_got.size());
    stats.v_pad = compare_bf16(v_pad_got.data(), v_pad_ref.data(), v_pad_got.size());
    return stats;
}

CheckStats compare_wo_input_sampled(
    const std::vector<std::uint16_t>& output_packed,
    const std::vector<std::uint16_t>& wo_input,
    int windows) {
    const std::vector<int> sample_windows = make_rope_sample_windows(windows);
    const std::vector<int> sample_tokens = make_rope_sample_tokens();
    const std::vector<int> sample_heads = make_rope_sample_heads();
    std::vector<std::uint16_t> got;
    std::vector<std::uint16_t> ref;
    const std::size_t reserve =
        static_cast<std::size_t>(sample_windows.size()) * sample_tokens.size() * sample_heads.size() * kHeadDim;
    got.reserve(reserve);
    ref.reserve(reserve);

    for (int window : sample_windows) {
        for (int token : sample_tokens) {
            const std::uint16_t* wo_row =
                wo_input.data() + (static_cast<std::size_t>(window) * kValidTokens + token) * kHidden;
            for (int head : sample_heads) {
                for (int dim = 0; dim < kHeadDim; ++dim) {
                    got.push_back(wo_row[head * kHeadDim + dim]);
                    ref.push_back(output_packed[packed_index(window, head, token, dim)]);
                }
            }
        }
    }
    return compare_bf16(got.data(), ref.data(), got.size());
}

std::vector<int> make_hidden_sample_cols() {
    std::vector<int> cols = make_even_sample_indices(kHidden, 96);
    const int anchors[] = {
        0,
        1,
        kHeadDim - 1,
        kHeadDim,
        kHidden / 2,
        kHidden - kHeadDim,
        kHidden - 2,
        kHidden - 1,
    };
    for (int col : anchors) {
        add_unique_index(cols, col, kHidden);
    }
    std::sort(cols.begin(), cols.end());
    return cols;
}

std::uint16_t scalar_wo_projection_value(
    const std::vector<std::uint16_t>& wo_input,
    const std::vector<std::uint16_t>& wo_weight,
    int row,
    int col) {
    float acc = 0.0f;
    const std::uint16_t* input_row = wo_input.data() + static_cast<std::size_t>(row) * kHidden;
    for (int kk = 0; kk < kHidden; ++kk) {
        acc += bf16_to_f32(input_row[kk]) * bf16_to_f32(wo_weight[static_cast<std::size_t>(kk) * kHidden + col]);
    }
    return f32_to_bf16(acc);
}

CheckStats compare_wo_projection_sampled(
    const std::vector<std::uint16_t>& wo_output,
    const std::vector<std::uint16_t>& wo_input,
    const std::vector<std::uint16_t>& wo_weight,
    int m) {
    const std::vector<int> rows = make_projection_sample_rows(m);
    const std::vector<int> cols = make_hidden_sample_cols();
    std::vector<std::uint16_t> got;
    std::vector<std::uint16_t> ref;
    got.reserve(rows.size() * cols.size());
    ref.reserve(rows.size() * cols.size());

    for (int row : rows) {
        for (int col : cols) {
            got.push_back(wo_output[static_cast<std::size_t>(row) * kHidden + col]);
            ref.push_back(scalar_wo_projection_value(wo_input, wo_weight, row, col));
        }
    }
    return compare_bf16(got.data(), ref.data(), got.size());
}

std::vector<CheckSlice> make_check_slices(int windows) {
    std::vector<CheckSlice> slices;
    auto add = [&](int window, int head) {
        if (windows <= 0) {
            return;
        }
        window = std::max(0, std::min(window, windows - 1));
        head = std::max(0, std::min(head, kHeads - 1));
        const auto it = std::find_if(slices.begin(), slices.end(), [&](const CheckSlice& item) {
            return item.window == window && item.head == head;
        });
        if (it == slices.end()) {
            slices.push_back({window, head});
        }
    };

    add(0, 0);
    add(0, kHeads - 1);
    add(windows / 2, kHeads / 3);
    const int first_last_row = (kWindowGridH - 1) * kWindowGridW;
    if (first_last_row < windows) {
        add(first_last_row, 0);
        add(first_last_row, kHeads - 1);
    }
    add(windows - 1, kHeads / 2);
    return slices;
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

FUXI_NOVA_NOINLINE double sparse_checksum_bf16(const std::uint16_t* data, std::size_t count) {
    double sum = 0.0;
    const std::size_t step = std::max<std::size_t>(1, count / 4096);
    for (std::size_t i = 0; i < count; i += step) {
        sum += bf16_to_f32(data[i]);
    }
    return sum;
}

void consume_output(const PackedQkv& qkv, const std::vector<std::uint16_t>& output) {
    g_benchmark_sink += sparse_checksum_bf16(qkv.q.data(), qkv.q.size());
    g_benchmark_sink += sparse_checksum_bf16(qkv.k.data(), qkv.k.size());
    g_benchmark_sink += sparse_checksum_bf16(qkv.v.data(), qkv.v.size());
    g_benchmark_sink += sparse_checksum_bf16(output.data(), output.size());
}

void print_timing_line(const char* name, double ms) {
    std::cout << "  " << std::left << std::setw(34) << name
              << std::right << std::fixed << std::setprecision(6) << ms << " ms\n";
}

void print_check_line(const char* name, const CheckStats& stats) {
    std::cout << "  " << std::left << std::setw(18) << name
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

void print_float_check_line(const char* name, const FloatCheckStats& stats) {
    std::cout << "  " << std::left << std::setw(22) << name
              << " max_abs=" << std::right << std::fixed << std::setprecision(6) << stats.max_abs
              << " mean_abs=" << stats.mean_abs
              << " rmse=" << stats.rmse
              << " ref_mean=" << stats.ref_mean
              << " ref_std=" << stats.ref_std
              << " rmse/ref_std=" << stats.rmse_over_ref_std_pct << "%"
              << " p50_abs=" << stats.p50_abs
              << " p90_abs=" << stats.p90_abs
              << " p99_abs=" << stats.p99_abs
              << " max_rel=" << stats.max_rel_pct << "%"
              << " p50_rel=" << stats.p50_rel_pct << "%"
              << " p90_rel=" << stats.p90_rel_pct << "%"
              << " p99_rel=" << stats.p99_rel_pct << "%"
              << " bad_abs>1e-2=" << stats.bad_abs_1e2
              << " bad_abs>5e-2=" << stats.bad_abs_5e2
              << " bad_abs>1e-1=" << stats.bad_abs_1e1
              << " bad_rel>1%=" << stats.bad_rel_1pct
              << " bad_rel>5%=" << stats.bad_rel_5pct
              << " nonfinite=" << stats.nonfinite
              << " compared=" << stats.compared;
    if (stats.first_bad_index != std::numeric_limits<std::size_t>::max()) {
        const std::size_t row = stats.first_bad_index / kHidden;
        const std::size_t col = stats.first_bad_index % kHidden;
        const std::size_t window = row / kValidTokens;
        const std::size_t token = row % kValidTokens;
        std::cout << " first_bad_index=" << stats.first_bad_index
                  << " first_bad_wtc=(" << window << "," << token << "," << col << ")";
    }
    std::cout << "\n";
}

void print_size_summary(int windows, int threads, bool enable_wo) {
    const double hidden_mb = static_cast<double>(rows_for_windows(windows) * kHidden * sizeof(std::uint16_t)) / (1024.0 * 1024.0);
    const double weight_mb = static_cast<double>(static_cast<std::size_t>(kHidden) * kQkvDim * sizeof(std::uint16_t)) / (1024.0 * 1024.0);
    const double fused_mb = static_cast<double>(rows_for_windows(windows) * kQkvDim * sizeof(std::uint16_t)) / (1024.0 * 1024.0);
    const double packed_qkv_mb = static_cast<double>(3 * packed_elements(windows) * sizeof(std::uint16_t)) / (1024.0 * 1024.0);
    const double output_mb = static_cast<double>(packed_elements(windows) * sizeof(std::uint16_t)) / (1024.0 * 1024.0);
    const double attention_scratch_mb =
        static_cast<double>(threads) *
        static_cast<double>(
            4ULL * kPaddedTokens * kHeadDim * sizeof(std::uint16_t) +
            3ULL * kPaddedTokens * kPaddedTokens * sizeof(std::uint16_t) +
            kValidTokens * sizeof(float)) /
        (1024.0 * 1024.0);
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "size: hidden=" << hidden_mb << " MiB"
              << " weight_qkv=" << weight_mb << " MiB"
              << " fused_qkv=" << fused_mb << " MiB"
              << " packed_qkv=" << packed_qkv_mb << " MiB"
              << " output_o=" << output_mb << " MiB"
              << " attention_scratch_total=" << attention_scratch_mb << " MiB";
    if (enable_wo) {
        const double wo_weight_mb = static_cast<double>(static_cast<std::size_t>(kHidden) * kHidden * sizeof(std::uint16_t)) / (1024.0 * 1024.0);
        const double wo_input_mb = hidden_mb;
        const double wo_output_mb = hidden_mb;
        std::cout << " weight_wo=" << wo_weight_mb << " MiB"
                  << " wo_input=" << wo_input_mb << " MiB"
                  << " wo_output=" << wo_output_mb << " MiB";
    }
    std::cout << "\n";
}

void print_variant(
    const VariantConfig& variant,
    const PipelineTimings& timing,
    int m,
    int windows,
    int threads,
    bool enable_wo) {
    const int slices = windows * kHeads;
    const double projection_flops = 2.0 * static_cast<double>(m) * kHidden * kQkvDim;
    const double qk_flops = 2.0 * static_cast<double>(slices) * kPaddedTokens * kPaddedTokens * kHeadDim;
    const double pv_flops = 2.0 * static_cast<double>(slices) * kPaddedTokens * kHeadDim * kPaddedTokens;
    const double valid_softmax_elements = static_cast<double>(slices) * kValidTokens * kValidTokens;

    std::cout << "\nVariant " << variant.name << ":\n";
    print_timing_line("projection_pack_only_diag", timing.projection_pack_only_ms);
    print_timing_line("projection_kernel_est_diag", timing.projection_ms - timing.projection_pack_only_ms);
    print_timing_line("projection", timing.projection_ms);
    std::cout << "  projection_TF/s                  " << std::fixed << std::setprecision(6)
              << projection_flops / (timing.projection_ms * 1.0e9) << "\n";
    print_timing_line("direct_rope_pack", timing.rope_pack_ms);
    print_timing_line("attention_input_pack_thread_avg", timing.attention.input_pack_thread_avg_ms);
    print_timing_line("attention_qk_thread_avg", timing.attention.qk_thread_avg_ms);
    print_timing_line("attention_softmax_thread_avg", timing.attention.softmax_thread_avg_ms);
    print_timing_line("attention_p_pack_thread_avg", timing.attention.p_pack_thread_avg_ms);
    print_timing_line("attention_pv_thread_avg", timing.attention.pv_thread_avg_ms);
    print_timing_line("attention_worker_thread_avg_total", timing.attention.worker_thread_avg_total_ms);
    print_timing_line("attention_wall", timing.attention.wall_ms);
    if (enable_wo) {
        print_timing_line("wo_input_layout", timing.wo.input_layout_ms);
        print_timing_line("wo_projection", timing.wo.projection_ms);
        print_timing_line("wo_total", timing.wo.total_ms);
        print_timing_line("pre_wo_total_wall_est", timing.total_ms - timing.wo.total_ms);
        print_timing_line("full_total_with_wo_wall", timing.total_ms);
    } else {
        print_timing_line("full_total_wall", timing.total_ms);
    }
    std::cout << "  attention_qk_TF/s_thread_avg     "
              << qk_flops / (timing.attention.qk_thread_avg_ms * 1.0e9) << "\n";
    std::cout << "  attention_pv_TF/s_thread_avg     "
              << pv_flops / (timing.attention.pv_thread_avg_ms * 1.0e9) << "\n";
    if (enable_wo) {
        const double wo_flops = 2.0 * static_cast<double>(m) * kHidden * kHidden;
        std::cout << "  wo_projection_TF/s               "
                  << wo_flops / (timing.wo.projection_ms * 1.0e9) << "\n";
    }
    std::cout << "  attention_core_TF/s_wall_incl_softmax_pack "
              << (qk_flops + pv_flops) / (timing.attention.wall_ms * 1.0e9) << "\n";
    std::cout << "  softmax_valid_Melem/s_thread_avg "
              << valid_softmax_elements / (timing.attention.softmax_thread_avg_ms * 1.0e3) << "\n";
    std::cout << "  slices=" << slices
              << " threads=" << threads
              << " masked_windows=" << (variant.odd_last_row_mask ? count_masked_windows(windows) : 0)
              << "\n";
}

void print_block_variant(const std::string& name, const BlockTimings& timing, int threads) {
    const double qkv_flops = 2.0 * static_cast<double>(kTokens) * kHidden * kQkvDim;
    const double wo_flops = 2.0 * static_cast<double>(kTokens) * kHidden * kHidden;
    const double ffn_w13_flops = 2.0 * static_cast<double>(kTokens) * kHidden * kFfnHidden;
    const double ffn_w2_flops = 2.0 * static_cast<double>(kTokens) * kFfnHidden * kHidden;

    std::cout << "\nVariant " << name << ":\n";
    print_timing_line("norm1_rms_scale", timing.norm1_ms);
    print_timing_line("token_to_windows_shift", timing.token_to_windows_ms);
    print_timing_line("attn_qkv_projection", timing.attention.projection_ms);
    std::cout << "  attn_qkv_projection_TF/s         " << std::fixed << std::setprecision(6)
              << qkv_flops / (timing.attention.projection_ms * 1.0e9) << "\n";
    print_timing_line("attn_direct_rope_pack", timing.attention.rope_pack_ms);
    print_timing_line("attn_core_wall", timing.attention.attention.wall_ms);
    print_timing_line("attn_softmax_thread_avg", timing.attention.attention.softmax_thread_avg_ms);
    print_timing_line("attn_wo_input_layout", timing.attention.wo.input_layout_ms);
    print_timing_line("attn_wo_projection", timing.attention.wo.projection_ms);
    std::cout << "  attn_wo_projection_TF/s          "
              << wo_flops / (timing.attention.wo.projection_ms * 1.0e9) << "\n";
    print_timing_line("attn_total", timing.attention.total_ms);
    print_timing_line("windows_to_token_unshift", timing.windows_to_token_ms);
    print_timing_line("residual1_gate", timing.residual1_ms);
    print_timing_line("norm2_rms_scale", timing.norm2_ms);
    print_timing_line("ffn_w1_projection", timing.ffn.w1_ms);
    std::cout << "  ffn_w1_projection_TF/s           "
              << ffn_w13_flops / (timing.ffn.w1_ms * 1.0e9) << "\n";
    print_timing_line("ffn_w3_projection", timing.ffn.w3_ms);
    std::cout << "  ffn_w3_projection_TF/s           "
              << ffn_w13_flops / (timing.ffn.w3_ms * 1.0e9) << "\n";
    print_timing_line("ffn_silu_gate", timing.ffn.gate_ms);
    print_timing_line("ffn_w2_projection", timing.ffn.w2_ms);
    std::cout << "  ffn_w2_projection_TF/s           "
              << ffn_w2_flops / (timing.ffn.w2_ms * 1.0e9) << "\n";
    print_timing_line("ffn_total", timing.ffn.total_ms);
    print_timing_line("residual2_gate", timing.residual2_ms);
    print_timing_line("block_total_wall", timing.total_ms);
    std::cout << "  threads=" << threads
              << " total_gemm_TF/s_est="
              << (qkv_flops + wo_flops + ffn_w13_flops * 2.0 + ffn_w2_flops) /
                     (timing.total_ms * 1.0e9)
              << "\n";
}

const char* postprocess_kernel_name(PostprocessKernel kernel) {
    return kernel == PostprocessKernel::Sve ? "sve" : "scalar";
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

bool parse_post_mode(const std::string& value, PostprocessKernel& kernel) {
    if (value == "scalar") {
        kernel = PostprocessKernel::Scalar;
        return true;
    }
    if (value == "sve") {
        kernel = PostprocessKernel::Sve;
        return true;
    }
    return false;
}

bool parse_mask_mode(const std::string& value, MaskMode& mode) {
    if (value == "nomask") {
        mode = MaskMode::NoMask;
        return true;
    }
    if (value == "odd" || value == "mask") {
        mode = MaskMode::OddLastRow;
        return true;
    }
    if (value == "both") {
        mode = MaskMode::Both;
        return true;
    }
    return false;
}

bool parse_wo_mode(const std::string& value, bool& enable_wo) {
    if (value == "nowo" || value == "attn") {
        enable_wo = false;
        return true;
    }
    if (value == "wo" || value == "with_wo") {
        enable_wo = true;
        return true;
    }
    return false;
}

std::vector<VariantConfig> make_variants(MaskMode mode) {
    std::vector<VariantConfig> variants;
    if (mode == MaskMode::NoMask || mode == MaskMode::Both) {
        variants.push_back({"nomask_even", false});
    }
    if (mode == MaskMode::OddLastRow || mode == MaskMode::Both) {
        variants.push_back({"shifted_last_row_mask_odd", true});
    }
    return variants;
}

int run_dump_mode(int argc, char** argv) {
    std::filesystem::path dump_root = "dump/stage3_6/py_ref/latest/rank000";
    if (argc > 2) {
        dump_root = argv[2];
    }
    std::filesystem::path weight_root = ".";
    if (argc > 3) {
        weight_root = argv[3];
    }
    int block = 0;
    if (argc > 4) {
        block = std::max(0, std::atoi(argv[4]));
    }
    int repeat = 3;
    if (argc > 5) {
        repeat = std::max(1, std::atoi(argv[5]));
    }
    int warmup = 1;
    if (argc > 6) {
        warmup = std::max(0, std::atoi(argv[6]));
    }
    int threads = 36;
    if (argc > 7) {
        threads = std::max(1, std::atoi(argv[7]));
    }
    int m_block = 64;
    if (argc > 8) {
        m_block = std::max(64, std::atoi(argv[8]));
    }

    PostprocessKernel post_kernel =
#if FUXI_NOVA_ENABLE_SVE
        PostprocessKernel::Sve;
#else
        PostprocessKernel::Scalar;
#endif
    if (argc > 9 && !parse_post_mode(argv[9], post_kernel)) {
        std::cout << "Invalid post mode='" << argv[9] << "'. Expected scalar or sve.\n";
        return 1;
    }
    if (post_kernel == PostprocessKernel::Sve && !FUXI_NOVA_ENABLE_SVE) {
        std::cout << "Invalid post mode='sve': rebuild with -DFUXI_NOVA_ENABLE_SVE=ON.\n";
        return 1;
    }

    const int windows = kWindowsTotal;
    const int m = static_cast<int>(rows_for_windows(windows));
    const int slices = windows * kHeads;
    threads = std::min(threads, std::max(1, std::max(m / m_block, slices)));
    const bool odd_last_row_mask = (block % 2) == 1;

    std::cout << "FuxiNova Stage3.6-A production dump attention+Wo bench\n";
    std::cout << "pipeline: PyTorch x_windows dump -> SME fused QKV -> RoPE+attention-pack Q/K/V -> SME QK -> softmax -> SME PV -> O packed -> concat heads -> SME Wo -> compare PyTorch attn_windows dump\n";
    std::cout << "scope: self.attn.forward only; no outer shift/window_reverse validation; no HBM\n";
    std::cout << "dump_root=" << dump_root << " weight_root=" << weight_root << " block=" << block << "\n";
    std::cout << "shape: M=" << m
              << " K=" << kHidden
              << " N=" << kQkvDim
              << " windows=" << windows
              << " window_grid=" << kWindowGridH << "x" << kWindowGridW
              << " valid_tokens=" << kValidTokens
              << " padded_tokens=" << kPaddedTokens
              << " heads=" << kHeads
              << " head_dim=" << kHeadDim
              << " attention_scale=" << kAttentionScale
              << " rope_scale=" << kRopeScale << "\n";
    std::cout << "repeat=" << repeat
              << " warmup=" << warmup
              << " threads=" << threads
              << " m_block=" << m_block
              << " post=" << postprocess_kernel_name(post_kernel)
              << " mask=" << (odd_last_row_mask ? "shifted_last_row" : "none")
              << "\n";
    std::cout << "build: SVE=" << (FUXI_NOVA_ENABLE_SVE ? "ON" : "OFF")
              << " SME=" << (FUXI_NOVA_ENABLE_SME ? "ON" : "OFF")
              << " SME_OPENMP_WORKER=" << (FUXI_NOVA_USE_OPENMP ? "ON" : "OFF") << "\n";
    print_size_summary(windows, threads, true);

#if !FUXI_NOVA_ENABLE_SME
    std::cout << "\nSME build=OFF. Reconfigure with -DFUXI_NOVA_ENABLE_SME=ON on the target machine.\n";
    return 0;
#else
    const auto sme_info = fuxi_nova::kernels::sme::query_runtime();
    std::cout << "\nSME runtime_available=" << (sme_info.available ? "yes" : "no")
              << " svcntw=" << sme_info.svcntw
              << " bf16_lanes=" << sme_info.bf16_lanes << "\n";
    if (!sme_info.available) {
        std::cout << "SME runtime unavailable; stop before allocating full buffers.\n";
        return 0;
    }

    std::string shape_reason;
    if (!check_sme_projection_shape(m, m_block, kQkvDim, kHidden, sme_info.svcntw, shape_reason)) {
        std::cout << "QKV projection SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }
    if (!check_sme_shape(kPaddedTokens, kPaddedTokens, kHeadDim, sme_info.svcntw, shape_reason)) {
        std::cout << "QK SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }
    if (!check_sme_shape(kPaddedTokens, kHeadDim, kPaddedTokens, sme_info.svcntw, shape_reason)) {
        std::cout << "PV SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }
    if (!check_sme_projection_shape(m, m_block, kHidden, kHidden, sme_info.svcntw, shape_reason)) {
        std::cout << "Wo projection SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }

    ThreadTeam team(threads);
    const std::filesystem::path normalized_dump_root = normalize_dump_root(dump_root);
    const std::filesystem::path input_path = dump_input_path(normalized_dump_root, block);
    const std::filesystem::path ref_path = dump_output_path(normalized_dump_root, block);
    std::cout << "\nLoading dump and weights...\n";
    std::cout << "  input=" << input_path << "\n";
    std::cout << "  ref_output=" << ref_path << "\n";

    const std::size_t hidden_count = rows_for_windows(windows) * kHidden;
    std::vector<float> input_f32;
    std::vector<std::uint16_t> hidden =
        load_f32_dump_as_bf16(input_path, hidden_count, team, &input_f32);
    std::vector<float> ref_output = read_binary_exact<float>(ref_path, hidden_count);
    print_float_check_line("input_quant_f32_bf16", compare_f32_to_bf16(input_f32.data(), hidden.data(), hidden_count));

    std::vector<std::uint16_t> weight = load_qkv_weight_transposed(weight_root, block);
    std::vector<std::uint16_t> wo_weight = load_wo_weight_transposed(weight_root, block);
    std::vector<float> weight_f32 = load_qkv_weight_transposed_f32_optional(weight_root, block);
    if (weight_f32.empty()) {
        std::cout << "  weights_f32 QKV not found; skip sampled projection vs f32 reference\n";
    }

    std::vector<std::uint16_t> weight_packed(weight.size());
    const auto weight_pack_begin = Clock::now();
    pack_b_2way(weight.data(), weight_packed.data(), kHidden, kQkvDim);
    const auto weight_pack_end = Clock::now();
    std::cout << "  static_qkv_weight_pack_b_2way=" << elapsed_ms(weight_pack_begin, weight_pack_end)
              << " ms (offline/static; not counted in hot total)\n";

    std::vector<std::uint16_t> wo_weight_packed(wo_weight.size());
    const auto wo_weight_pack_begin = Clock::now();
    pack_b_2way(wo_weight.data(), wo_weight_packed.data(), kHidden, kHidden);
    const auto wo_weight_pack_end = Clock::now();
    std::cout << "  static_wo_weight_pack_b_2way=" << elapsed_ms(wo_weight_pack_begin, wo_weight_pack_end)
              << " ms (offline/static; not counted in hot total)\n";

    std::vector<float> cos_values;
    std::vector<float> sin_values;
    build_freqs(windows, cos_values, sin_values);
    const std::filesystem::path freq_cos_path = dump_freq_path(normalized_dump_root, "cos");
    const std::filesystem::path freq_sin_path = dump_freq_path(normalized_dump_root, "sin");
    if (std::filesystem::exists(freq_cos_path) && std::filesystem::exists(freq_sin_path)) {
        const std::size_t freq_count = static_cast<std::size_t>(windows) * kValidTokens * kHalfDim;
        const std::vector<float> ref_cos = read_binary_exact<float>(freq_cos_path, freq_count);
        const std::vector<float> ref_sin = read_binary_exact<float>(freq_sin_path, freq_count);
        print_float_check_line("freqs_cos_cpp_py", compare_f32_to_f32(cos_values.data(), ref_cos.data(), freq_count));
        print_float_check_line("freqs_sin_cpp_py", compare_f32_to_f32(sin_values.data(), ref_sin.data(), freq_count));
    } else {
        std::cout << "  freqs dump not found; skip C++ vs PyTorch freqs comparison\n";
    }

    std::vector<float> shifted_last_row_mask;
    build_shifted_last_row_mask(shifted_last_row_mask);
    std::cout << "mask: shifted_last_row_mask nonzero=" << count_nonzero_mask(shifted_last_row_mask)
              << " / " << static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens
              << " value=-100.0 applies_to_window_rows=last_only longitude_wrap=yes\n";

    std::vector<std::uint16_t> fused(rows_for_windows(windows) * kQkvDim);
    PackedQkv packed = make_packed_qkv(windows);
    std::vector<std::uint16_t> output(packed_elements(windows));
    std::vector<std::uint16_t> wo_input(rows_for_windows(windows) * kHidden);
    std::vector<std::uint16_t> wo_output(rows_for_windows(windows) * kHidden);
    ProjectionScratch projection_scratch(threads, m_block);
    std::vector<PostprocessScratch> post_scratch(static_cast<std::size_t>(threads));
    std::vector<AttentionScratch> attention_scratch(static_cast<std::size_t>(threads));

    std::cout << "\nRunning warmup...\n";
    for (int i = 0; i < warmup; ++i) {
        run_sme_full_flow(
            m,
            m_block,
            hidden,
            weight_packed,
            fused,
            packed,
            output,
            true,
            wo_weight_packed,
            wo_input,
            wo_output,
            cos_values,
            sin_values,
            shifted_last_row_mask,
            odd_last_row_mask,
            windows,
            team,
            projection_scratch,
            post_scratch,
            attention_scratch,
            post_kernel,
            1);
    }

    const PipelineTimings timing = run_sme_full_flow(
        m,
        m_block,
        hidden,
        weight_packed,
        fused,
        packed,
        output,
        true,
        wo_weight_packed,
        wo_input,
        wo_output,
        cos_values,
        sin_values,
        shifted_last_row_mask,
        odd_last_row_mask,
        windows,
        team,
        projection_scratch,
        post_scratch,
        attention_scratch,
        post_kernel,
        repeat);

    const std::string variant_name =
        "block" + std::to_string(block) + (odd_last_row_mask ? "_shifted_last_row_mask" : "_nomask");
    const VariantConfig variant{variant_name.c_str(), odd_last_row_mask};
    print_variant(variant, timing, m, windows, threads, true);

    std::cout << "  nonfinite: fused_qkv=" << count_nonfinite_bf16(fused)
              << " packed_q=" << count_nonfinite_bf16(packed.q)
              << " packed_k=" << count_nonfinite_bf16(packed.k)
              << " packed_v=" << count_nonfinite_bf16(packed.v)
              << " output_o=" << count_nonfinite_bf16(output)
              << " wo_input=" << count_nonfinite_bf16(wo_input)
              << " wo_output=" << count_nonfinite_bf16(wo_output)
              << "\n";
    std::cout << "  checksum_Wo=" << std::fixed << std::setprecision(6)
              << sparse_checksum_bf16(wo_output.data(), wo_output.size()) << "\n";

    if (!weight_f32.empty()) {
        std::cout << "\nCorrectness: sampled QKV projection vs f32 PyTorch-equivalent reference\n";
        print_float_check_line(
            "qkv_proj_vs_f32_ref",
            compare_projection_sampled_f32_reference(fused, input_f32, weight_f32, m));
    }

    std::cout << "\nCorrectness: Nova SME Wo output vs PyTorch self.attn output dump\n";
    print_float_check_line("attn_output_vs_py", compare_bf16_to_f32(wo_output.data(), ref_output.data(), hidden_count));

    g_benchmark_sink += sparse_checksum_bf16(wo_output.data(), wo_output.size());
    std::cout << "\ng_sink=" << std::fixed << std::setprecision(6) << g_benchmark_sink << "\n";
    return 0;
#endif
}

int run_block_dump_mode(int argc, char** argv) {
    std::filesystem::path dump_root = "dump/stage5_block/py_ref/latest/rank000";
    if (argc > 2) {
        dump_root = argv[2];
    }
    std::filesystem::path weight_root = ".";
    if (argc > 3) {
        weight_root = argv[3];
    }
    int block = 0;
    if (argc > 4) {
        block = std::max(0, std::atoi(argv[4]));
    }
    int repeat = 3;
    if (argc > 5) {
        repeat = std::max(1, std::atoi(argv[5]));
    }
    int warmup = 1;
    if (argc > 6) {
        warmup = std::max(0, std::atoi(argv[6]));
    }
    int threads = 36;
    if (argc > 7) {
        threads = std::max(1, std::atoi(argv[7]));
    }
    int m_block = 64;
    if (argc > 8) {
        m_block = std::max(64, std::atoi(argv[8]));
    }

    PostprocessKernel post_kernel =
#if FUXI_NOVA_ENABLE_SVE
        PostprocessKernel::Sve;
#else
        PostprocessKernel::Scalar;
#endif
    if (argc > 9 && !parse_post_mode(argv[9], post_kernel)) {
        std::cout << "Invalid post mode='" << argv[9] << "'. Expected scalar or sve.\n";
        return 1;
    }
    if (post_kernel == PostprocessKernel::Sve && !FUXI_NOVA_ENABLE_SVE) {
        std::cout << "Invalid post mode='sve': rebuild with -DFUXI_NOVA_ENABLE_SVE=ON.\n";
        return 1;
    }

    const bool shifted = (block % 2) == 1;
    const int m = kTokens;
    const int slices = kWindowsTotal * kHeads;
    threads = std::min(threads, std::max(1, std::max(m / m_block, slices)));

    std::cout << "FuxiNova Stage5-A production dump SwinBlock bench\n";
    std::cout << "pipeline: block_input -> RMSNorm/scale1 -> shift+window -> SME Attention+Wo -> window_reverse+unshift -> gate1 residual -> RMSNorm/scale2 -> SME FFN -> gate2 residual -> compare block_output\n";
    std::cout << "scope: one SwinBlock.forward; no HBM; modulation vectors are dumped from PyTorch; QKV/Attention/FFN use Nova SME paths\n";
    std::cout << "dump_root=" << dump_root << " weight_root=" << weight_root << " block=" << block << "\n";
    std::cout << "shape: tokens=" << kTokens
              << " grid=" << kGridH << "x" << kGridW
              << " windows=" << kWindowsTotal
              << " window_grid=" << kWindowGridH << "x" << kWindowGridW
              << " valid_tokens=" << kValidTokens
              << " padded_tokens=" << kPaddedTokens
              << " hidden=" << kHidden
              << " ffn_hidden=" << kFfnHidden
              << " heads=" << kHeads
              << " head_dim=" << kHeadDim
              << "\n";
    std::cout << "repeat=" << repeat
              << " warmup=" << warmup
              << " threads=" << threads
              << " m_block=" << m_block
              << " post=" << postprocess_kernel_name(post_kernel)
              << " shift=" << (shifted ? "cyclic_12x12_with_last_row_mask" : "none")
              << " silu_impl=" << fuxi_nova::silu_selected_name()
              << "\n";
    std::cout << "build: SVE=" << (FUXI_NOVA_ENABLE_SVE ? "ON" : "OFF")
              << " SME=" << (FUXI_NOVA_ENABLE_SME ? "ON" : "OFF")
              << " SME_OPENMP_WORKER=" << (FUXI_NOVA_USE_OPENMP ? "ON" : "OFF") << "\n";
    print_size_summary(kWindowsTotal, threads, true);
    const double ffn_intermediate_mb =
        static_cast<double>(static_cast<std::size_t>(kTokens) * kFfnHidden * sizeof(std::uint16_t)) /
        (1024.0 * 1024.0);
    std::cout << "size: ffn_w1_gate=" << ffn_intermediate_mb
              << " MiB ffn_w3=" << ffn_intermediate_mb
              << " MiB ffn_output="
              << static_cast<double>(static_cast<std::size_t>(kTokens) * kHidden * sizeof(std::uint16_t)) /
                     (1024.0 * 1024.0)
              << " MiB\n";

#if !FUXI_NOVA_ENABLE_SME
    std::cout << "\nSME build=OFF. Reconfigure with -DFUXI_NOVA_ENABLE_SME=ON on the target machine.\n";
    return 0;
#else
    const auto sme_info = fuxi_nova::kernels::sme::query_runtime();
    std::cout << "\nSME runtime_available=" << (sme_info.available ? "yes" : "no")
              << " svcntw=" << sme_info.svcntw
              << " bf16_lanes=" << sme_info.bf16_lanes << "\n";
    if (!sme_info.available) {
        std::cout << "SME runtime unavailable; stop before allocating full buffers.\n";
        return 0;
    }

    std::string shape_reason;
    if (!check_sme_projection_shape(m, m_block, kQkvDim, kHidden, sme_info.svcntw, shape_reason)) {
        std::cout << "QKV projection SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }
    if (!check_sme_shape(kPaddedTokens, kPaddedTokens, kHeadDim, sme_info.svcntw, shape_reason)) {
        std::cout << "QK SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }
    if (!check_sme_shape(kPaddedTokens, kHeadDim, kPaddedTokens, sme_info.svcntw, shape_reason)) {
        std::cout << "PV SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }
    if (!check_sme_projection_shape(m, m_block, kHidden, kHidden, sme_info.svcntw, shape_reason)) {
        std::cout << "Wo/W2 projection SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }
    if (!check_sme_projection_shape(m, m_block, kFfnHidden, kHidden, sme_info.svcntw, shape_reason)) {
        std::cout << "FFN W1/W3 projection SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }

    ThreadTeam team(threads);
    const std::filesystem::path normalized_dump_root = normalize_dump_root(dump_root);
    const std::filesystem::path input_path = dump_block_input_path(normalized_dump_root, block);
    const std::filesystem::path modulation_path = dump_block_modulation_path(normalized_dump_root, block);
    const std::filesystem::path ref_path = dump_block_output_path(normalized_dump_root, block);
    std::cout << "\nLoading block dump and weights...\n";
    std::cout << "  block_input=" << input_path << "\n";
    std::cout << "  block_modulation=" << modulation_path << "\n";
    std::cout << "  ref_block_output=" << ref_path << "\n";

    const std::size_t hidden_count = static_cast<std::size_t>(kTokens) * kHidden;
    const std::size_t ffn_count = static_cast<std::size_t>(kTokens) * kFfnHidden;
    std::vector<float> input_f32;
    std::vector<std::uint16_t> block_input =
        load_f32_dump_as_bf16(input_path, hidden_count, team, &input_f32);
    std::vector<float> modulation = read_binary_exact<float>(modulation_path, static_cast<std::size_t>(4) * kHidden);
    std::vector<float> ref_output = read_binary_exact<float>(ref_path, hidden_count);
    const float* scale1 = modulation.data();
    const float* gate1 = modulation.data() + kHidden;
    const float* scale2 = modulation.data() + 2 * kHidden;
    const float* gate2 = modulation.data() + 3 * kHidden;
    print_float_check_line("block_input_quant_f32_bf16", compare_f32_to_bf16(input_f32.data(), block_input.data(), hidden_count));

    std::vector<std::uint16_t> norm1_weight = load_norm_weight(weight_root, block, "norm1");
    std::vector<std::uint16_t> norm2_weight = load_norm_weight(weight_root, block, "norm2");
    std::vector<std::uint16_t> qkv_weight = load_qkv_weight_transposed(weight_root, block);
    std::vector<std::uint16_t> wo_weight = load_wo_weight_transposed(weight_root, block);
    std::vector<std::uint16_t> w1 = load_ffn_weight_transposed(weight_root, block, "w1");
    std::vector<std::uint16_t> w3 = load_ffn_weight_transposed(weight_root, block, "w3");
    std::vector<std::uint16_t> w2 = load_ffn_weight_transposed(weight_root, block, "w2");

    std::vector<std::uint16_t> qkv_weight_packed(qkv_weight.size());
    std::vector<std::uint16_t> wo_weight_packed(wo_weight.size());
    std::vector<std::uint16_t> w1_packed(w1.size());
    std::vector<std::uint16_t> w3_packed(w3.size());
    std::vector<std::uint16_t> w2_packed(w2.size());
    const auto pack_begin = Clock::now();
    pack_b_2way(qkv_weight.data(), qkv_weight_packed.data(), kHidden, kQkvDim);
    pack_b_2way(wo_weight.data(), wo_weight_packed.data(), kHidden, kHidden);
    pack_b_2way(w1.data(), w1_packed.data(), kHidden, kFfnHidden);
    pack_b_2way(w3.data(), w3_packed.data(), kHidden, kFfnHidden);
    pack_b_2way(w2.data(), w2_packed.data(), kFfnHidden, kHidden);
    const auto pack_end = Clock::now();
    std::cout << "  static_all_weight_pack_b_2way=" << elapsed_ms(pack_begin, pack_end)
              << " ms (offline/static; not counted in hot total)\n";

    std::vector<float> cos_values;
    std::vector<float> sin_values;
    build_freqs(kWindowsTotal, cos_values, sin_values);
    std::vector<float> shifted_last_row_mask;
    build_shifted_last_row_mask(shifted_last_row_mask);
    std::cout << "mask: shifted_last_row_mask nonzero=" << count_nonzero_mask(shifted_last_row_mask)
              << " / " << static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens
              << " applies_to=" << (shifted ? "block_odd_last_latitude_window_row" : "not_used_for_even_block")
              << "\n";

    std::vector<std::uint16_t> norm1_out(hidden_count);
    std::vector<std::uint16_t> attn_windows_input(hidden_count);
    std::vector<std::uint16_t> fused(hidden_count * 3);
    PackedQkv packed = make_packed_qkv(kWindowsTotal);
    std::vector<std::uint16_t> attn_packed_output(packed_elements(kWindowsTotal));
    std::vector<std::uint16_t> wo_input(hidden_count);
    std::vector<std::uint16_t> attn_windows_output(hidden_count);
    std::vector<std::uint16_t> attn_token_output(hidden_count);
    std::vector<std::uint16_t> after_attn(hidden_count);
    std::vector<std::uint16_t> norm2_out(hidden_count);
    std::vector<std::uint16_t> w1_gate(ffn_count);
    std::vector<std::uint16_t> w3_out(ffn_count);
    std::vector<std::uint16_t> ffn_output(hidden_count);
    std::vector<std::uint16_t> block_output(hidden_count);
    ProjectionScratch projection_scratch(threads, m_block, std::max(kHidden, kFfnHidden));
    std::vector<PostprocessScratch> post_scratch(static_cast<std::size_t>(threads));
    std::vector<AttentionScratch> attention_scratch(static_cast<std::size_t>(threads));

    std::cout << "\nRunning warmup...\n";
    for (int i = 0; i < warmup; ++i) {
        (void)run_sme_block_flow(
            block_input,
            scale1,
            gate1,
            scale2,
            gate2,
            norm1_weight,
            norm2_weight,
            qkv_weight_packed,
            wo_weight_packed,
            w1_packed,
            w3_packed,
            w2_packed,
            cos_values,
            sin_values,
            shifted_last_row_mask,
            shifted,
            1,
            m_block,
            team,
            projection_scratch,
            post_scratch,
            attention_scratch,
            post_kernel,
            norm1_out,
            attn_windows_input,
            fused,
            packed,
            attn_packed_output,
            wo_input,
            attn_windows_output,
            attn_token_output,
            after_attn,
            norm2_out,
            w1_gate,
            w3_out,
            ffn_output,
            block_output);
    }

    const BlockTimings timing = run_sme_block_flow(
        block_input,
        scale1,
        gate1,
        scale2,
        gate2,
        norm1_weight,
        norm2_weight,
        qkv_weight_packed,
        wo_weight_packed,
        w1_packed,
        w3_packed,
        w2_packed,
        cos_values,
        sin_values,
        shifted_last_row_mask,
        shifted,
        repeat,
        m_block,
        team,
        projection_scratch,
        post_scratch,
        attention_scratch,
        post_kernel,
        norm1_out,
        attn_windows_input,
        fused,
        packed,
        attn_packed_output,
        wo_input,
        attn_windows_output,
        attn_token_output,
        after_attn,
        norm2_out,
        w1_gate,
        w3_out,
        ffn_output,
        block_output);

    const std::string variant_name =
        "block" + std::to_string(block) + (shifted ? "_shifted" : "_nonshifted");
    print_block_variant(variant_name, timing, threads);
    std::cout << "  nonfinite: norm1=" << count_nonfinite_bf16(norm1_out)
              << " attn_windows_input=" << count_nonfinite_bf16(attn_windows_input)
              << " fused_qkv=" << count_nonfinite_bf16(fused)
              << " attn_windows_output=" << count_nonfinite_bf16(attn_windows_output)
              << " attn_token_output=" << count_nonfinite_bf16(attn_token_output)
              << " after_attn=" << count_nonfinite_bf16(after_attn)
              << " norm2=" << count_nonfinite_bf16(norm2_out)
              << " w1_gate_after_silu=" << count_nonfinite_bf16(w1_gate)
              << " w3=" << count_nonfinite_bf16(w3_out)
              << " ffn_output=" << count_nonfinite_bf16(ffn_output)
              << " block_output=" << count_nonfinite_bf16(block_output)
              << "\n";
    std::cout << "  checksum_block_output=" << std::fixed << std::setprecision(6)
              << sparse_checksum_bf16(block_output.data(), block_output.size()) << "\n";

    std::cout << "\nCorrectness: Nova SME SwinBlock output vs PyTorch SwinBlock output dump\n";
    print_float_check_line("block_output_vs_py", compare_bf16_to_f32(block_output.data(), ref_output.data(), hidden_count));

    g_benchmark_sink += sparse_checksum_bf16(block_output.data(), block_output.size());
    std::cout << "\ng_sink=" << std::fixed << std::setprecision(6) << g_benchmark_sink << "\n";
    return 0;
#endif
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && (std::string(argv[1]) == "block_dump" || std::string(argv[1]) == "block")) {
        try {
            return run_block_dump_mode(argc, argv);
        } catch (const std::exception& ex) {
            std::cerr << "Stage5 block dump bench failed: " << ex.what() << "\n";
            return 1;
        }
    }
    if (argc > 1 && std::string(argv[1]) == "dump") {
        try {
            return run_dump_mode(argc, argv);
        } catch (const std::exception& ex) {
            std::cerr << "Stage3.6 dump bench failed: " << ex.what() << "\n";
            return 1;
        }
    }

    int repeat = 3;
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

    int threads = 36;
    if (argc > 4) {
        threads = std::max(1, std::atoi(argv[4]));
    }

    bool run_check = false;
    if (argc > 5 && !parse_check_flag(argv[5], run_check)) {
        std::cout << "Invalid check flag='" << argv[5] << "'. Expected check or nocheck.\n";
        return 1;
    }

    int m_block = 64;
    if (argc > 6) {
        m_block = std::max(64, std::atoi(argv[6]));
    }

    PostprocessKernel post_kernel = PostprocessKernel::Scalar;
    if (argc > 7 && !parse_post_mode(argv[7], post_kernel)) {
        std::cout << "Invalid post mode='" << argv[7] << "'. Expected scalar or sve.\n";
        return 1;
    }
    if (post_kernel == PostprocessKernel::Sve && !FUXI_NOVA_ENABLE_SVE) {
        std::cout << "Invalid post mode='sve': rebuild with -DFUXI_NOVA_ENABLE_SVE=ON.\n";
        return 1;
    }

    MaskMode mask_mode = MaskMode::Both;
    if (argc > 8 && !parse_mask_mode(argv[8], mask_mode)) {
        std::cout << "Invalid mask mode='" << argv[8] << "'. Expected nomask, odd/mask, or both.\n";
        return 1;
    }

    bool enable_wo = false;
    if (argc > 9 && !parse_wo_mode(argv[9], enable_wo)) {
        std::cout << "Invalid Wo mode='" << argv[9] << "'. Expected nowo/attn or wo/with_wo.\n";
        return 1;
    }

    const int m = static_cast<int>(rows_for_windows(windows));
    const int slices = windows * kHeads;
    threads = std::min(threads, std::max(1, std::max(m / m_block, slices)));

    std::cout << (enable_wo ? "FuxiNova Stage3.5-B SME attention+Wo full-flow bench\n"
                            : "FuxiNova Stage3.5-A SME attention full-flow bench\n");
    std::cout << "pipeline: Hidden -> SME fused QKV -> RoPE+attention-pack Q/K/V -> SME QK -> softmax -> SME PV -> O packed";
    if (enable_wo) {
        std::cout << " -> concat heads -> SME Wo";
    }
    std::cout << "\n";
    std::cout << "scope: " << (enable_wo ? "includes Wo projection" : "no Wo projection")
              << ", no FlashAttention, no HBM, synthetic hidden/weight\n";
    std::cout << "shape: M=" << m
              << " K=" << kHidden
              << " N=" << kQkvDim
              << " windows=" << windows
              << " window_grid=" << kWindowGridH << "x" << kWindowGridW
              << " valid_tokens=" << kValidTokens
              << " padded_tokens=" << kPaddedTokens
              << " heads=" << kHeads
              << " head_dim=" << kHeadDim
              << " attention_scale=" << kAttentionScale
              << " rope_scale=" << kRopeScale << "\n";
    std::cout << "repeat=" << repeat
              << " warmup=" << warmup
              << " threads=" << threads
              << " correctness=" << (run_check ? "check" : "nocheck")
              << " m_block=" << m_block
              << " post=" << postprocess_kernel_name(post_kernel)
              << " mask_mode=" << (mask_mode == MaskMode::NoMask ? "nomask" : (mask_mode == MaskMode::OddLastRow ? "odd" : "both"))
              << " wo=" << (enable_wo ? "on" : "off")
              << "\n";
    std::cout << "build: SVE=" << (FUXI_NOVA_ENABLE_SVE ? "ON" : "OFF")
              << " SME=" << (FUXI_NOVA_ENABLE_SME ? "ON" : "OFF")
              << " SME_OPENMP_WORKER=" << (FUXI_NOVA_USE_OPENMP ? "ON" : "OFF") << "\n";
    print_size_summary(windows, threads, enable_wo);

#if !FUXI_NOVA_ENABLE_SME
    std::cout << "\nSME build=OFF. Reconfigure with -DFUXI_NOVA_ENABLE_SME=ON on the target machine.\n";
    std::cout << "This target intentionally has no scalar full-flow mode because Stage 3.5-A/B is validating the SME production path.\n";
    return 0;
#else
    const auto sme_info = fuxi_nova::kernels::sme::query_runtime();
    std::cout << "\nSME runtime_available=" << (sme_info.available ? "yes" : "no")
              << " svcntw=" << sme_info.svcntw
              << " bf16_lanes=" << sme_info.bf16_lanes << "\n";
    if (!sme_info.available) {
        std::cout << "SME runtime unavailable; stop before allocating full buffers.\n";
        return 0;
    }

    std::string shape_reason;
    if (!check_sme_projection_shape(m, m_block, kQkvDim, kHidden, sme_info.svcntw, shape_reason)) {
        std::cout << "QKV projection SME shape unsupported: " << shape_reason << "\n";
        std::cout << "Current scratch projection path normally expects windows=64 or 128 with m_block=64.\n";
        return 1;
    }
    if (!check_sme_shape(kPaddedTokens, kPaddedTokens, kHeadDim, sme_info.svcntw, shape_reason)) {
        std::cout << "QK SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }
    if (!check_sme_shape(kPaddedTokens, kHeadDim, kPaddedTokens, sme_info.svcntw, shape_reason)) {
        std::cout << "PV SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }
    if (enable_wo && !check_sme_projection_shape(m, m_block, kHidden, kHidden, sme_info.svcntw, shape_reason)) {
        std::cout << "Wo projection SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }

    ThreadTeam team(threads);
    std::vector<float> cos_values;
    std::vector<float> sin_values;
    build_freqs(windows, cos_values, sin_values);

    std::vector<float> shifted_last_row_mask;
    build_shifted_last_row_mask(shifted_last_row_mask);
    std::cout << "mask: shifted_last_row_mask nonzero=" << count_nonzero_mask(shifted_last_row_mask)
              << " / " << static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens
              << " value=-100.0 applies_to_window_rows=last_only longitude_wrap=yes\n";

    std::cout << "\nInitializing synthetic hidden/weight and static packed QKV";
    if (enable_wo) {
        std::cout << "/Wo";
    }
    std::cout << " weight...\n";
    std::vector<std::uint16_t> hidden(rows_for_windows(windows) * kHidden);
    std::vector<std::uint16_t> weight(static_cast<std::size_t>(kHidden) * kQkvDim);
    fill_hidden(hidden, windows, team);
    fill_weight(weight);

    std::vector<std::uint16_t> weight_packed(weight.size());
    const auto weight_pack_begin = Clock::now();
    pack_b_2way(weight.data(), weight_packed.data(), kHidden, kQkvDim);
    const auto weight_pack_end = Clock::now();
    std::cout << "  static_weight_pack_b_2way=" << elapsed_ms(weight_pack_begin, weight_pack_end)
              << " ms (QKV offline/static; not counted in hot total)\n";

    std::vector<std::uint16_t> wo_weight;
    std::vector<std::uint16_t> wo_weight_packed;
    std::vector<std::uint16_t> wo_input;
    std::vector<std::uint16_t> wo_output;
    if (enable_wo) {
        wo_weight.resize(static_cast<std::size_t>(kHidden) * kHidden);
        wo_weight_packed.resize(wo_weight.size());
        wo_input.resize(rows_for_windows(windows) * kHidden);
        wo_output.resize(rows_for_windows(windows) * kHidden);
        fill_weight(wo_weight, 409);

        const auto wo_weight_pack_begin = Clock::now();
        pack_b_2way(wo_weight.data(), wo_weight_packed.data(), kHidden, kHidden);
        const auto wo_weight_pack_end = Clock::now();
        std::cout << "  static_wo_weight_pack_b_2way=" << elapsed_ms(wo_weight_pack_begin, wo_weight_pack_end)
                  << " ms (Wo offline/static; not counted in hot total)\n";
    }

    std::vector<std::uint16_t> fused(rows_for_windows(windows) * kQkvDim);
    PackedQkv packed = make_packed_qkv(windows);
    std::vector<std::uint16_t> output(packed_elements(windows));
    ProjectionScratch projection_scratch(threads, m_block);
    std::vector<PostprocessScratch> post_scratch(static_cast<std::size_t>(threads));
    std::vector<AttentionScratch> attention_scratch(static_cast<std::size_t>(threads));
    const std::vector<VariantConfig> variants = make_variants(mask_mode);

    for (const VariantConfig& variant : variants) {
        std::cout << "\nRunning warmup for " << variant.name << "...\n";
        for (int i = 0; i < warmup; ++i) {
            run_sme_full_flow(
                m,
                m_block,
                hidden,
                weight_packed,
                fused,
                packed,
                output,
                enable_wo,
                wo_weight_packed,
                wo_input,
                wo_output,
                cos_values,
                sin_values,
                shifted_last_row_mask,
                variant.odd_last_row_mask,
                windows,
                team,
                projection_scratch,
                post_scratch,
                attention_scratch,
                post_kernel,
                1);
        }

        const PipelineTimings timing = run_sme_full_flow(
            m,
            m_block,
            hidden,
            weight_packed,
            fused,
            packed,
            output,
            enable_wo,
            wo_weight_packed,
            wo_input,
            wo_output,
            cos_values,
            sin_values,
            shifted_last_row_mask,
            variant.odd_last_row_mask,
            windows,
            team,
            projection_scratch,
            post_scratch,
            attention_scratch,
            post_kernel,
            repeat);

        print_variant(variant, timing, m, windows, threads, enable_wo);
        std::cout << "  nonfinite: fused_qkv=" << count_nonfinite_bf16(fused)
                  << " packed_q=" << count_nonfinite_bf16(packed.q)
                  << " packed_k=" << count_nonfinite_bf16(packed.k)
                  << " packed_v=" << count_nonfinite_bf16(packed.v)
                  << " output_o=" << count_nonfinite_bf16(output);
        if (enable_wo) {
            std::cout << " wo_input=" << count_nonfinite_bf16(wo_input)
                      << " wo_output=" << count_nonfinite_bf16(wo_output);
        }
        std::cout << "\n";
        std::cout << "  checksum_O=" << std::fixed << std::setprecision(6)
                  << sparse_checksum_bf16(output.data(), output.size());
        if (enable_wo) {
            std::cout << " checksum_Wo=" << sparse_checksum_bf16(wo_output.data(), wo_output.size());
        }
        std::cout << "\n";

        if (run_check) {
            std::cout << "\nCorrectness: sampled SME fused QKV vs scalar bf16 reference\n";
            print_check_line("QKV", compare_projection_sampled(fused, hidden, weight, m));

            std::cout << "Correctness: sampled direct RoPE+attention-pack vs scalar fused-QKV reference\n";
            const PackedQkvCheckStats rope_check =
                compare_rope_pack_sampled(fused, packed, cos_values, sin_values, windows);
            std::cout << "  rope_pack_sample_coverage windows=" << rope_check.sampled_windows
                      << " tokens=" << rope_check.sampled_tokens
                      << " heads=" << rope_check.sampled_heads
                      << " dims=all"
                      << " includes_last_row_window=" << (rope_check.sampled_masked_window ? "yes" : "no")
                      << "\n";
            print_check_line("Q_rope_pack", rope_check.q);
            print_check_line("K_rope_pack", rope_check.k);
            print_check_line("V_pack", rope_check.v);
            print_check_line("Q_padding", rope_check.q_pad);
            print_check_line("K_padding", rope_check.k_pad);
            print_check_line("V_padding", rope_check.v_pad);

            const std::vector<CheckSlice> check_slices = make_check_slices(windows);
            int masked_check_slices = 0;
            for (const CheckSlice& slice : check_slices) {
                if (variant.odd_last_row_mask && is_last_latitude_window(slice.window)) {
                    ++masked_check_slices;
                }
            }
            std::cout << "Correctness: sampled attention O vs portable bf16 reference\n";
            std::cout << "  attention_check_coverage slices=" << check_slices.size()
                      << " masked_slices=" << masked_check_slices
                      << " masked_windows_available=" << (variant.odd_last_row_mask ? count_masked_windows(windows) : 0)
                      << "\n";
            if (variant.odd_last_row_mask && masked_check_slices == 0) {
                std::cout << "  WARNING: current windows=" << windows
                          << " does not cover the last latitude row; run windows=128 to validate shifted mask semantics.\n";
            }

            std::vector<std::uint16_t> ref_o;
            for (const CheckSlice& slice : check_slices) {
                const bool masked = variant.odd_last_row_mask && is_last_latitude_window(slice.window);
                const float* mask = masked ? shifted_last_row_mask.data() : nullptr;
                run_attention_reference_slice(packed, mask, slice.window, slice.head, ref_o);
                const std::uint16_t* got = output.data() + packed_index(slice.window, slice.head, 0, 0);
                const std::string label =
                    "O_packed[w" + std::to_string(slice.window) + ",h" + std::to_string(slice.head) + (masked ? ",mask]" : "]");
                print_check_line(label.c_str(), compare_bf16(got, ref_o.data(), ref_o.size()));
            }

            std::cout << "Correctness: sampled attention O vs scalar fused-QKV semantic reference\n";
            for (const CheckSlice& slice : check_slices) {
                const bool masked = variant.odd_last_row_mask && is_last_latitude_window(slice.window);
                const float* mask = masked ? shifted_last_row_mask.data() : nullptr;
                run_attention_reference_slice_from_fused(
                    fused,
                    cos_values,
                    sin_values,
                    mask,
                    slice.window,
                    slice.head,
                    ref_o);
                const std::uint16_t* got = output.data() + packed_index(slice.window, slice.head, 0, 0);
                const std::string label =
                    "O_fused[w" + std::to_string(slice.window) + ",h" + std::to_string(slice.head) + (masked ? ",mask]" : "]");
                print_check_line(label.c_str(), compare_bf16(got, ref_o.data(), ref_o.size()));
            }

            if (enable_wo) {
                std::cout << "Correctness: sampled Wo input layout and projection vs scalar reference\n";
                print_check_line("Wo_input", compare_wo_input_sampled(output, wo_input, windows));
                print_check_line("Wo_proj", compare_wo_projection_sampled(wo_output, wo_input, wo_weight, m));
            }
        }

        consume_output(packed, output);
        if (enable_wo) {
            g_benchmark_sink += sparse_checksum_bf16(wo_output.data(), wo_output.size());
        }
    }

    std::cout << "\ng_sink=" << std::fixed << std::setprecision(6) << g_benchmark_sink << "\n";
    return 0;
#endif
}
