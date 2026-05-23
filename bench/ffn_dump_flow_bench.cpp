#include "fuxi_nova/activation.h"
#include "fuxi_nova/runtime_allocator.h"
#include "fuxi_nova/static_config.h"

#ifndef FUXI_NOVA_ENABLE_SME
#define FUXI_NOVA_ENABLE_SME 0
#endif

#ifndef FUXI_NOVA_ENABLE_NUMA
#define FUXI_NOVA_ENABLE_NUMA 0
#endif

#ifndef FUXI_NOVA_ENABLE_FAST_SILU
#define FUXI_NOVA_ENABLE_FAST_SILU 0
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
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

constexpr int kTokens = fuxi_nova::StaticConfig::kTokens;
constexpr int kHidden = fuxi_nova::StaticConfig::kHidden;
constexpr int kFfnHidden = fuxi_nova::StaticConfig::kFfnHidden;
constexpr int kHbmNodeBase = 16;
volatile double g_sink = 0.0;

enum class FfnMemoryPolicy {
    DDR,
    HbmW1,
    HbmW3,
    HbmW1W3,
    HbmOutput,
    HbmAll,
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

struct FfnTimings {
    double w1_ms = 0.0;
    double w3_ms = 0.0;
    double gate_ms = 0.0;
    double w2_ms = 0.0;
    double total_ms = 0.0;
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

struct ProjectionScratch {
    std::vector<void*> raw;
    std::vector<std::uint16_t*> ptrs;
    std::vector<float> thread_sinks;

    ProjectionScratch(int threads, int m_block, int max_k) {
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

struct BlockedFfnThreadScratch {
    std::vector<std::uint16_t> w1_tile;
    std::vector<std::uint16_t> w3_tile;
    std::vector<float> c_accum;
};

struct BlockedFfnScratch {
    std::vector<BlockedFfnThreadScratch> by_thread;

    BlockedFfnScratch(int threads, int m_block, int k_tile) {
        by_thread.resize(static_cast<std::size_t>(threads));
        const std::size_t gate_elems = static_cast<std::size_t>(m_block) * k_tile;
        const std::size_t accum_elems = static_cast<std::size_t>(m_block) * kHidden;
        for (BlockedFfnThreadScratch& item : by_thread) {
            item.w1_tile.resize(gate_elems);
            item.w3_tile.resize(gate_elems);
            item.c_accum.resize(accum_elems);
        }
    }
};

struct FusedFfnThreadScratch {
    std::vector<float> w1_colmajor;
    std::vector<std::uint16_t> gate_a_packed;
    std::vector<float> c_accum;
};

struct FusedFfnScratch {
    std::vector<FusedFfnThreadScratch> by_thread;

    FusedFfnScratch(int threads, int m_block, int k_tile, bool allocate_w1_colmajor) {
        by_thread.resize(static_cast<std::size_t>(threads));
        const std::size_t gate_elems = static_cast<std::size_t>(m_block) * k_tile;
        const std::size_t accum_elems = static_cast<std::size_t>(m_block) * kHidden;
        for (FusedFfnThreadScratch& item : by_thread) {
            if (allocate_w1_colmajor) {
                item.w1_colmajor.resize(gate_elems);
            }
            item.gate_a_packed.resize(gate_elems);
            item.c_accum.resize(accum_elems);
        }
    }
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

std::filesystem::path dump_ffn_input_path(const std::filesystem::path& dump_root, int block) {
    const int seq = 102 + block * 10;
    std::ostringstream name;
    name << std::setw(3) << std::setfill('0') << seq
         << "_" << block_file_prefix(block)
         << "_ffn_input_f32_FfnTokenMajor_80000x1536.bin";
    return dump_root / name.str();
}

std::filesystem::path dump_ffn_output_path(const std::filesystem::path& dump_root, int block) {
    const int seq = 103 + block * 10;
    std::ostringstream name;
    name << std::setw(3) << std::setfill('0') << seq
         << "_" << block_file_prefix(block)
         << "_ffn_output_f32_FfnTokenMajor_80000x1536.bin";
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

std::filesystem::path resolve_f32_weight_file_optional(
    const std::filesystem::path& weight_root,
    const std::string& filename) {
    const std::filesystem::path nested = weight_root / "weights_f32" / filename;
    if (std::filesystem::exists(nested)) {
        return nested;
    }
    return {};
}

std::string ffn_weight_filename(int block, const char* name) {
    return "decoder_layers_" + std::to_string(block) + "_mlp_" + name + "_weight.bin.transposed";
}

void f32_to_bf16_vector(
    const std::vector<float>& src,
    std::vector<std::uint16_t>& dst,
    ThreadTeam& team) {
    dst.resize(src.size());
    const int chunks = std::max(1, team.size() * 8);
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

std::vector<float> load_f32_weight_optional(
    const std::filesystem::path& weight_root,
    const std::string& filename,
    std::size_t expected_count) {
    const std::filesystem::path path = resolve_f32_weight_file_optional(weight_root, filename);
    if (path.empty()) {
        return {};
    }
    return read_binary_exact<float>(path, expected_count);
}

void pack_b_2way(const std::uint16_t* b, std::uint16_t* out, int k, int n) {
    std::size_t offset = 0;
    for (int kk = 0; kk < k; kk += 2) {
        const std::uint16_t* row0 = b + static_cast<std::size_t>(kk) * n;
        const std::uint16_t* row1 = b + static_cast<std::size_t>(kk + 1) * n;
        for (int col = 0; col < n; ++col) {
            out[offset++] = row0[col];
            out[offset++] = row1[col];
        }
    }
}

FfnMemoryPolicy parse_memory_policy(const std::string& value) {
    if (value == "ddr") {
        return FfnMemoryPolicy::DDR;
    }
    if (value == "hbm_w1") {
        return FfnMemoryPolicy::HbmW1;
    }
    if (value == "hbm_w3") {
        return FfnMemoryPolicy::HbmW3;
    }
    if (value == "hbm_w1w3" || value == "hbm_intermediates") {
        return FfnMemoryPolicy::HbmW1W3;
    }
    if (value == "hbm_output") {
        return FfnMemoryPolicy::HbmOutput;
    }
    if (value == "hbm_all") {
        return FfnMemoryPolicy::HbmAll;
    }
    throw std::runtime_error(
        "unknown memory policy: " + value +
        " (expected ddr|hbm_w1|hbm_w3|hbm_w1w3|hbm_output|hbm_all)");
}

const char* memory_policy_name(FfnMemoryPolicy policy) {
    switch (policy) {
        case FfnMemoryPolicy::DDR:
            return "ddr";
        case FfnMemoryPolicy::HbmW1:
            return "hbm_w1";
        case FfnMemoryPolicy::HbmW3:
            return "hbm_w3";
        case FfnMemoryPolicy::HbmW1W3:
            return "hbm_w1w3";
        case FfnMemoryPolicy::HbmOutput:
            return "hbm_output";
        case FfnMemoryPolicy::HbmAll:
            return "hbm_all";
    }
    return "unknown";
}

bool uses_hbm(FfnMemoryPolicy policy) {
    return policy != FfnMemoryPolicy::DDR;
}

fuxi_nova::RuntimeMemoryTier w1_tier(FfnMemoryPolicy policy) {
    return (policy == FfnMemoryPolicy::HbmW1 ||
            policy == FfnMemoryPolicy::HbmW1W3 ||
            policy == FfnMemoryPolicy::HbmAll)
        ? fuxi_nova::RuntimeMemoryTier::HBM
        : fuxi_nova::RuntimeMemoryTier::DDR;
}

fuxi_nova::RuntimeMemoryTier w3_tier(FfnMemoryPolicy policy) {
    return (policy == FfnMemoryPolicy::HbmW3 ||
            policy == FfnMemoryPolicy::HbmW1W3 ||
            policy == FfnMemoryPolicy::HbmAll)
        ? fuxi_nova::RuntimeMemoryTier::HBM
        : fuxi_nova::RuntimeMemoryTier::DDR;
}

fuxi_nova::RuntimeMemoryTier output_tier(FfnMemoryPolicy policy) {
    return (policy == FfnMemoryPolicy::HbmOutput || policy == FfnMemoryPolicy::HbmAll)
        ? fuxi_nova::RuntimeMemoryTier::HBM
        : fuxi_nova::RuntimeMemoryTier::DDR;
}

int node_for_tier(fuxi_nova::RuntimeMemoryTier tier, int numa_domain) {
    if (tier == fuxi_nova::RuntimeMemoryTier::HBM) {
        return kHbmNodeBase + numa_domain;
    }
    return numa_domain;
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

void run_silu_gate_inplace_local(
    std::uint16_t* w1_gate,
    const std::uint16_t* w3,
    std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        const float lhs = bf16_to_f32(w1_gate[i]);
        const float rhs = bf16_to_f32(w3[i]);
        w1_gate[i] = f32_to_bf16(fuxi_nova::silu_selected(lhs) * rhs);
    }
}

void finalize_f32_accum_to_bf16_local(
    const float* c_accum,
    std::uint16_t* output,
    int rows,
    int cols,
    int ldc) {
    for (int row = 0; row < rows; ++row) {
        const float* src = c_accum + static_cast<std::size_t>(row) * cols;
        std::uint16_t* dst = output + static_cast<std::size_t>(row) * ldc;
        for (int col = 0; col < cols; ++col) {
            dst[col] = f32_to_bf16(src[col]);
        }
    }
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
        const int value = static_cast<int>(
            std::llround(static_cast<double>(i) * static_cast<double>(extent - 1) / static_cast<double>(count - 1)));
        add_unique_index(indices, value, extent);
    }
    add_unique_index(indices, 0, extent);
    add_unique_index(indices, extent - 1, extent);
    std::sort(indices.begin(), indices.end());
    return indices;
}

FloatCheckStats compare_projection_sampled_f32_reference(
    const std::uint16_t* got,
    const std::vector<float>& input_f32,
    const std::vector<float>& weight_f32,
    int m,
    int n,
    int k) {
    if (input_f32.empty() || weight_f32.empty()) {
        return {};
    }
    const std::vector<int> rows = make_even_sample_indices(m, 17);
    const std::vector<int> cols = make_even_sample_indices(n, 420);
    std::vector<float> got_values;
    std::vector<float> ref_values;
    got_values.reserve(rows.size() * cols.size());
    ref_values.reserve(rows.size() * cols.size());

    for (int row : rows) {
        const float* input_row = input_f32.data() + static_cast<std::size_t>(row) * k;
        for (int col : cols) {
            double acc = 0.0;
            for (int kk = 0; kk < k; ++kk) {
                acc += static_cast<double>(input_row[kk]) *
                       static_cast<double>(weight_f32[static_cast<std::size_t>(kk) * n + col]);
            }
            got_values.push_back(bf16_to_f32(got[static_cast<std::size_t>(row) * n + col]));
            ref_values.push_back(static_cast<float>(acc));
        }
    }

    return compare_float_like(
        got_values.size(),
        [&](std::size_t i) { return got_values[i]; },
        [&](std::size_t i) { return ref_values[i]; });
}

int count_nonfinite_bf16(const std::uint16_t* data, std::size_t count) {
    int nonfinite = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(bf16_to_f32(data[i]))) {
            ++nonfinite;
        }
    }
    return nonfinite;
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

double sparse_checksum_bf16(const std::uint16_t* data, std::size_t count) {
    double sum = 0.0;
    const std::size_t stride = std::max<std::size_t>(1, count / 4096);
    for (std::size_t i = 0; i < count; i += stride) {
        sum += bf16_to_f32(data[i]);
    }
    return sum;
}

void print_float_check_line(const char* name, const FloatCheckStats& stats, int row_width) {
    std::cout << "  " << std::left << std::setw(24) << name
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
        const std::size_t row = stats.first_bad_index / static_cast<std::size_t>(row_width);
        const std::size_t col = stats.first_bad_index % static_cast<std::size_t>(row_width);
        std::cout << " first_bad_index=" << stats.first_bad_index
                  << " first_bad_rc=(" << row << "," << col << ")";
    }
    std::cout << "\n";
}

void print_timing_line(const char* name, double ms) {
    std::cout << "  " << std::left << std::setw(28) << name
              << std::right << std::fixed << std::setprecision(6) << ms << " ms\n";
}

double gemm_tflops(int m, int n, int k, double ms) {
    if (ms <= 0.0) {
        return 0.0;
    }
    const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    return flops / (ms * 1.0e9);
}

void print_size_summary() {
    const double input_mb = static_cast<double>(static_cast<std::size_t>(kTokens) * kHidden * sizeof(std::uint16_t)) / (1024.0 * 1024.0);
    const double ffn_mid_mb = static_cast<double>(static_cast<std::size_t>(kTokens) * kFfnHidden * sizeof(std::uint16_t)) / (1024.0 * 1024.0);
    const double w1_mb = static_cast<double>(static_cast<std::size_t>(kHidden) * kFfnHidden * sizeof(std::uint16_t)) / (1024.0 * 1024.0);
    const double w2_mb = static_cast<double>(static_cast<std::size_t>(kFfnHidden) * kHidden * sizeof(std::uint16_t)) / (1024.0 * 1024.0);
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "size: input=" << input_mb << " MiB"
              << " w1=" << w1_mb << " MiB"
              << " w3=" << w1_mb << " MiB"
              << " w2=" << w2_mb << " MiB"
              << " ffn_w1=" << ffn_mid_mb << " MiB"
              << " ffn_w3=" << ffn_mid_mb << " MiB"
              << " gated=" << ffn_mid_mb << " MiB"
              << " output=" << input_mb << " MiB\n";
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

#if FUXI_NOVA_ENABLE_SME
FfnTimings run_sme_ffn(
    int repeat,
    int m_block,
    const std::vector<std::uint16_t>& input,
    const std::vector<std::uint16_t>& w1_packed,
    const std::vector<std::uint16_t>& w3_packed,
    const std::vector<std::uint16_t>& w2_packed,
    fuxi_nova::RuntimeBuffer<std::uint16_t>& w1_gate,
    fuxi_nova::RuntimeBuffer<std::uint16_t>& w3_out,
    fuxi_nova::RuntimeBuffer<std::uint16_t>& output,
    ThreadTeam& team,
    ProjectionScratch& scratch) {
    FfnTimings total;
    const int m_blocks = kTokens / m_block;
    for (int i = 0; i < repeat; ++i) {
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
        const auto total_end = Clock::now();

        total.w1_ms += elapsed_ms(w1_begin, w1_end);
        total.w3_ms += elapsed_ms(w3_begin, w3_end);
        total.gate_ms += gate_ms;
        total.w2_ms += elapsed_ms(w2_begin, w2_end);
        total.total_ms += elapsed_ms(total_begin, total_end);
    }

    const double inv = 1.0 / static_cast<double>(repeat);
    total.w1_ms *= inv;
    total.w3_ms *= inv;
    total.gate_ms *= inv;
    total.w2_ms *= inv;
    total.total_ms *= inv;
    for (float value : scratch.thread_sinks) {
        g_sink += value;
    }
    return total;
}

FfnTimings run_sme_ffn_blocked(
    int repeat,
    int m_block,
    int ffn_k_tile,
    const std::vector<std::uint16_t>& input,
    const std::vector<std::uint16_t>& w1_packed,
    const std::vector<std::uint16_t>& w3_packed,
    const std::vector<std::uint16_t>& w2_packed,
    fuxi_nova::RuntimeBuffer<std::uint16_t>& output,
    ThreadTeam& team,
    ProjectionScratch& scratch,
    BlockedFfnScratch& blocked_scratch) {
    FfnTimings total;
    const int m_blocks = kTokens / m_block;
    const int k_blocks = kFfnHidden / ffn_k_tile;

    for (int i = 0; i < repeat; ++i) {
        const auto total_begin = Clock::now();
        std::vector<FfnTimings> thread_timings(static_cast<std::size_t>(team.size()));

        team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
            FfnTimings local;
            BlockedFfnThreadScratch& ts = blocked_scratch.by_thread[static_cast<std::size_t>(tid)];
            for (int block = block_begin; block < block_end; ++block) {
                const int row_begin = block * m_block;
                const std::uint16_t* input_block =
                    input.data() + static_cast<std::size_t>(row_begin) * kHidden;
                std::uint16_t* output_block =
                    output.data() + static_cast<std::size_t>(row_begin) * kHidden;
                std::fill(ts.c_accum.begin(), ts.c_accum.end(), 0.0f);

                for (int kb = 0; kb < k_blocks; ++kb) {
                    const int k0 = kb * ffn_k_tile;

                    const auto w1_begin = Clock::now();
                    fuxi_nova::kernels::sme::gemm_4za_scratch_packed_b_strided_range(
                        0,
                        m_block,
                        m_block,
                        ffn_k_tile,
                        kHidden,
                        input_block,
                        kHidden,
                        w1_packed.data() + static_cast<std::size_t>(2) * k0,
                        kFfnHidden,
                        ts.w1_tile.data(),
                        ffn_k_tile,
                        scratch.ptrs[static_cast<std::size_t>(tid)]);
                    local.w1_ms += elapsed_ms(w1_begin, Clock::now());

                    const auto w3_begin = Clock::now();
                    fuxi_nova::kernels::sme::gemm_4za_scratch_packed_b_strided_range(
                        0,
                        m_block,
                        m_block,
                        ffn_k_tile,
                        kHidden,
                        input_block,
                        kHidden,
                        w3_packed.data() + static_cast<std::size_t>(2) * k0,
                        kFfnHidden,
                        ts.w3_tile.data(),
                        ffn_k_tile,
                        scratch.ptrs[static_cast<std::size_t>(tid)]);
                    local.w3_ms += elapsed_ms(w3_begin, Clock::now());

                    const auto gate_begin = Clock::now();
                    run_silu_gate_inplace_local(
                        ts.w1_tile.data(),
                        ts.w3_tile.data(),
                        static_cast<std::size_t>(m_block) * ffn_k_tile);
                    local.gate_ms += elapsed_ms(gate_begin, Clock::now());

                    const auto w2_begin = Clock::now();
                    fuxi_nova::kernels::sme::gemm_4za_scratch_packed_b_accum_f32_range(
                        0,
                        m_block,
                        m_block,
                        kHidden,
                        ffn_k_tile,
                        ts.w1_tile.data(),
                        ffn_k_tile,
                        w2_packed.data() + static_cast<std::size_t>(k0) * kHidden,
                        kHidden,
                        ts.c_accum.data(),
                        kHidden,
                        scratch.ptrs[static_cast<std::size_t>(tid)]);
                    local.w2_ms += elapsed_ms(w2_begin, Clock::now());
                }

                finalize_f32_accum_to_bf16_local(
                    ts.c_accum.data(),
                    output_block,
                    m_block,
                    kHidden,
                    kHidden);
            }
            thread_timings[static_cast<std::size_t>(tid)] = local;
        });

        FfnTimings iter;
        for (const FfnTimings& local : thread_timings) {
            iter.w1_ms = std::max(iter.w1_ms, local.w1_ms);
            iter.w3_ms = std::max(iter.w3_ms, local.w3_ms);
            iter.gate_ms = std::max(iter.gate_ms, local.gate_ms);
            iter.w2_ms = std::max(iter.w2_ms, local.w2_ms);
        }
        iter.total_ms = elapsed_ms(total_begin, Clock::now());

        total.w1_ms += iter.w1_ms;
        total.w3_ms += iter.w3_ms;
        total.gate_ms += iter.gate_ms;
        total.w2_ms += iter.w2_ms;
        total.total_ms += iter.total_ms;
    }

    const double inv = 1.0 / static_cast<double>(repeat);
    total.w1_ms *= inv;
    total.w3_ms *= inv;
    total.gate_ms *= inv;
    total.w2_ms *= inv;
    total.total_ms *= inv;
    for (float value : scratch.thread_sinks) {
        g_sink += value;
    }
    return total;
}

FfnTimings run_sme_ffn_fused4za(
    int repeat,
    int m_block,
    int ffn_k_tile,
    const std::vector<std::uint16_t>& input,
    const std::vector<std::uint16_t>& w1_packed,
    const std::vector<std::uint16_t>& w3_packed,
    const std::vector<std::uint16_t>& w2_packed,
    fuxi_nova::RuntimeBuffer<std::uint16_t>& output,
    ThreadTeam& team,
    ProjectionScratch& scratch,
    FusedFfnScratch& fused_scratch) {
    FfnTimings total;
    const int m_blocks = kTokens / m_block;

    for (int i = 0; i < repeat; ++i) {
        const auto begin = Clock::now();
        team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
            FusedFfnThreadScratch& ts = fused_scratch.by_thread[static_cast<std::size_t>(tid)];
            fuxi_nova::kernels::sme::ffn_fused4za_gate_a_pack_range(
                block_begin * m_block,
                block_end * m_block,
                m_block,
                kHidden,
                kFfnHidden,
                ffn_k_tile,
                input.data(),
                kHidden,
                w1_packed.data(),
                w3_packed.data(),
                w2_packed.data(),
                output.data(),
                kHidden,
                scratch.ptrs[static_cast<std::size_t>(tid)],
                ts.w1_colmajor.data(),
                ts.gate_a_packed.data(),
                ts.c_accum.data());
        });
        total.total_ms += elapsed_ms(begin, Clock::now());
    }

    total.total_ms /= static_cast<double>(repeat);
    return total;
}

double run_sme_projection(
    int m_block,
    int n,
    int k,
    const std::vector<std::uint16_t>& input,
    const std::vector<std::uint16_t>& weight_packed,
    std::uint16_t* output,
    int ldc,
    ThreadTeam& team,
    ProjectionScratch& scratch) {
    const int m_blocks = kTokens / m_block;
    const auto begin = Clock::now();
    team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
        fuxi_nova::kernels::sme::gemm_4za_scratch_packed_b_range(
            block_begin * m_block,
            block_end * m_block,
            m_block,
            n,
            k,
            input.data(),
            kHidden,
            weight_packed.data(),
            output,
            ldc,
            scratch.ptrs[static_cast<std::size_t>(tid)]);
    });
    return elapsed_ms(begin, Clock::now());
}
#endif

void print_usage(const char* argv0) {
    std::cout
        << "Usage:\n"
        << "  " << argv0 << " dump [dump_root] [weight_root] [block] [repeat] [warmup] [threads] [m_block] [gate] [memory] [numa_domain] [blocked_k_tile] [fused_mode]\n\n"
        << "Defaults:\n"
        << "  dump_root  = dump/stage4_a/py_ref/latest\n"
        << "  weight_root = .\n"
        << "  block      = 0\n"
        << "  repeat     = 3\n"
        << "  warmup     = 1\n"
        << "  threads    = hardware_concurrency or 1\n"
        << "  m_block    = 64\n"
        << "  gate       = scalar (uses compile-selected SiLU implementation)\n"
        << "  memory     = ddr|hbm_w1|hbm_w3|hbm_w1w3|hbm_output|hbm_all, default ddr\n"
        << "  numa_domain = 0, with DDR node=i and HBM node=16+i on the target machine\n"
        << "  blocked_k_tile = 0, optional Phase6C FFN hidden K-block prototype; 0 disables\n"
        << "  fused_mode = none|fused4za, optional Phase6C-B fused streaming worker\n";
}

int run_dump_mode(int argc, char** argv) {
    std::filesystem::path dump_root = "dump/stage4_a/py_ref/latest";
    std::filesystem::path weight_root = ".";
    int block = 0;
    int repeat = 3;
    int warmup = 1;
    int threads = static_cast<int>(std::thread::hardware_concurrency());
    int m_block = 64;
    std::string gate = "scalar";
    std::string memory_policy_arg = "ddr";
    int numa_domain = 0;
    int blocked_k_tile = 0;
    std::string fused_mode = "none";

    if (argc >= 3) {
        dump_root = argv[2];
    }
    if (argc >= 4) {
        weight_root = argv[3];
    }
    if (argc >= 5) {
        block = std::stoi(argv[4]);
    }
    if (argc >= 6) {
        repeat = std::max(1, std::stoi(argv[5]));
    }
    if (argc >= 7) {
        warmup = std::max(0, std::stoi(argv[6]));
    }
    if (argc >= 8) {
        threads = std::max(1, std::stoi(argv[7]));
    }
    if (argc >= 9) {
        m_block = std::max(1, std::stoi(argv[8]));
    }
    if (argc >= 10) {
        gate = argv[9];
    }
    if (argc >= 11) {
        memory_policy_arg = argv[10];
    }
    if (argc >= 12) {
        numa_domain = std::max(0, std::stoi(argv[11]));
    }
    if (argc >= 13) {
        blocked_k_tile = std::max(0, std::stoi(argv[12]));
    }
    if (argc >= 14) {
        fused_mode = argv[13];
    }
    if (threads <= 0) {
        threads = 1;
    }
    if (gate != "scalar") {
        throw std::runtime_error("Stage4-B currently supports gate=scalar only; scalar loop uses compile-selected SiLU implementation");
    }
    if (fused_mode != "none" && fused_mode != "off" && fused_mode != "0" && fused_mode != "fused4za") {
        throw std::runtime_error("fused_mode must be none|off|0|fused4za");
    }
    const bool run_fused4za = fused_mode == "fused4za";
    const FfnMemoryPolicy memory_policy = parse_memory_policy(memory_policy_arg);
    if (uses_hbm(memory_policy) && !fuxi_nova::runtime_numa_enabled()) {
        throw std::runtime_error("HBM memory policy requested but FUXI_NOVA_ENABLE_NUMA=OFF");
    }
    const int ddr_node = numa_domain;
    const int hbm_node = kHbmNodeBase + numa_domain;

    std::cout << "FuxiNova Stage4-B production dump FFN HBM/SiLU ablation bench\n";
    std::cout << "pipeline: PyTorch ffn input dump -> SME W1/W3 -> in-place scalar SiLU gate -> SME W2 -> compare PyTorch ffn output dump\n";
    std::cout << "scope: SwiGLU_FFN.forward only; no RMSNorm/scale2/gate2/residual; no streaming FFN\n";
    std::cout << "dump_root=\"" << dump_root.string() << "\" weight_root=\"" << weight_root.string() << "\" block=" << block << "\n";
    std::cout << "shape: M=" << kTokens << " hidden=" << kHidden << " ffn_hidden=" << kFfnHidden << "\n";
    std::cout << "repeat=" << repeat << " warmup=" << warmup << " threads=" << threads << " m_block=" << m_block
              << " gate=" << gate
              << " memory=" << memory_policy_name(memory_policy)
              << " numa_domain=" << numa_domain
              << " ddr_node=" << ddr_node
              << " hbm_node=" << hbm_node
              << " blocked_k_tile=" << blocked_k_tile
              << " fused_mode=" << fused_mode << "\n";
    std::cout << "build: SME=" << (FUXI_NOVA_ENABLE_SME ? "ON" : "OFF")
              << " NUMA=" << (FUXI_NOVA_ENABLE_NUMA ? "ON" : "OFF")
              << " FAST_SILU=" << (FUXI_NOVA_ENABLE_FAST_SILU ? "ON" : "OFF")
              << " silu_impl=" << fuxi_nova::silu_selected_name() << "\n";
    print_size_summary();

#if !FUXI_NOVA_ENABLE_SME
    (void)dump_root;
    (void)weight_root;
    (void)block;
    (void)warmup;
    std::cout << "\nSME build=OFF. Reconfigure with -DFUXI_NOVA_ENABLE_SME=ON on the target machine.\n";
    return 0;
#else
    const fuxi_nova::kernels::sme::RuntimeInfo sme_info = fuxi_nova::kernels::sme::query_runtime();
    std::cout << "\nSME runtime_available=" << (sme_info.available ? "yes" : "no")
              << " svcntw=" << sme_info.svcntw
              << " bf16_lanes=" << sme_info.bf16_lanes << "\n";
    if (!sme_info.available) {
        throw std::runtime_error("SME runtime is not available on this machine");
    }
    std::string reason;
    if (!check_sme_projection_shape(kTokens, m_block, kFfnHidden, kHidden, sme_info.svcntw, reason)) {
        throw std::runtime_error("W1/W3 shape not supported by current SME kernel: " + reason);
    }
    if (!check_sme_projection_shape(kTokens, m_block, kHidden, kFfnHidden, sme_info.svcntw, reason)) {
        throw std::runtime_error("W2 shape not supported by current SME kernel: " + reason);
    }
    if ((blocked_k_tile <= 0) && run_fused4za) {
        throw std::runtime_error("fused4za requires blocked_k_tile > 0; this tile is reused as the fused FFN hidden K tile");
    }
    if (blocked_k_tile > 0) {
        if ((kFfnHidden % blocked_k_tile) != 0 ||
            (blocked_k_tile % (2 * sme_info.svcntw)) != 0) {
            throw std::runtime_error(
                "blocked_k_tile must divide ffn_hidden and be a multiple of 2*svcntw");
        }
        if (!check_sme_projection_shape(m_block, m_block, blocked_k_tile, kHidden, sme_info.svcntw, reason)) {
            throw std::runtime_error("Blocked W1/W3 slice shape is not supported: " + reason);
        }
        if (!check_sme_projection_shape(m_block, m_block, kHidden, blocked_k_tile, sme_info.svcntw, reason)) {
            throw std::runtime_error("Blocked W2 slice shape is not supported: " + reason);
        }
    }

    dump_root = normalize_dump_root(dump_root);
    const std::filesystem::path input_path = dump_ffn_input_path(dump_root, block);
    const std::filesystem::path ref_path = dump_ffn_output_path(dump_root, block);

    ThreadTeam team(threads);
    std::cout << "\nLoading dump and weights...\n";
    std::cout << "  input=\"" << input_path.string() << "\"\n";
    std::cout << "  ref_output=\"" << ref_path.string() << "\"\n";

    const std::size_t hidden_count = static_cast<std::size_t>(kTokens) * kHidden;
    const std::size_t ffn_count = static_cast<std::size_t>(kTokens) * kFfnHidden;
    std::vector<float> input_f32;
    std::vector<std::uint16_t> input =
        load_f32_dump_as_bf16(input_path, hidden_count, team, &input_f32);
    std::vector<float> ref_output = read_binary_exact<float>(ref_path, hidden_count);
    print_float_check_line("input_quant_f32_bf16", compare_f32_to_bf16(input_f32.data(), input.data(), hidden_count), kHidden);

    const std::size_t w1_count = static_cast<std::size_t>(kHidden) * kFfnHidden;
    const std::size_t w2_count = static_cast<std::size_t>(kFfnHidden) * kHidden;
    std::vector<std::uint16_t> w1 = load_bf16_weight(weight_root, ffn_weight_filename(block, "w1"), w1_count);
    std::vector<std::uint16_t> w3 = load_bf16_weight(weight_root, ffn_weight_filename(block, "w3"), w1_count);
    std::vector<std::uint16_t> w2 = load_bf16_weight(weight_root, ffn_weight_filename(block, "w2"), w2_count);
    std::vector<float> w1_f32 = load_f32_weight_optional(weight_root, ffn_weight_filename(block, "w1"), w1_count);
    std::vector<float> w3_f32 = load_f32_weight_optional(weight_root, ffn_weight_filename(block, "w3"), w1_count);

    std::vector<std::uint16_t> w1_packed(w1.size());
    std::vector<std::uint16_t> w3_packed(w3.size());
    std::vector<std::uint16_t> w2_packed(w2.size());
    const auto pack_begin = Clock::now();
    pack_b_2way(w1.data(), w1_packed.data(), kHidden, kFfnHidden);
    pack_b_2way(w3.data(), w3_packed.data(), kHidden, kFfnHidden);
    pack_b_2way(w2.data(), w2_packed.data(), kFfnHidden, kHidden);
    const auto pack_end = Clock::now();
    std::cout << "  static_ffn_weight_pack_b_2way=" << elapsed_ms(pack_begin, pack_end)
              << " ms (offline/static; not counted in hot total)\n";

    const auto w1_memory_tier = w1_tier(memory_policy);
    const auto w3_memory_tier = w3_tier(memory_policy);
    const auto output_memory_tier = output_tier(memory_policy);
    fuxi_nova::RuntimeBuffer<std::uint16_t> w1_gate(
        ffn_count,
        w1_memory_tier,
        node_for_tier(w1_memory_tier, numa_domain));
    fuxi_nova::RuntimeBuffer<std::uint16_t> w3_out(
        ffn_count,
        w3_memory_tier,
        node_for_tier(w3_memory_tier, numa_domain));
    fuxi_nova::RuntimeBuffer<std::uint16_t> output(
        hidden_count,
        output_memory_tier,
        node_for_tier(output_memory_tier, numa_domain));
    std::cout << "  buffer_tiers: w1_gate=" << fuxi_nova::to_string(w1_gate.tier())
              << "(node=" << w1_gate.numa_node() << ")"
              << " w3=" << fuxi_nova::to_string(w3_out.tier())
              << "(node=" << w3_out.numa_node() << ")"
              << " output=" << fuxi_nova::to_string(output.tier())
              << "(node=" << output.numa_node() << ")"
              << " gate_alias=inplace_w1\n";
    ProjectionScratch scratch(threads, m_block, std::max(kHidden, kFfnHidden));
    std::unique_ptr<BlockedFfnScratch> blocked_scratch;
    std::unique_ptr<FusedFfnScratch> fused_scratch;
    if (blocked_k_tile > 0) {
        blocked_scratch = std::make_unique<BlockedFfnScratch>(threads, m_block, blocked_k_tile);
        const double per_thread_gate_kib =
            static_cast<double>(static_cast<std::size_t>(m_block) * blocked_k_tile * sizeof(std::uint16_t) * 2) /
            1024.0;
        const double per_thread_acc_kib =
            static_cast<double>(static_cast<std::size_t>(m_block) * kHidden * sizeof(float)) /
            1024.0;
        std::cout << "  blocked_scratch: k_tile=" << blocked_k_tile
                  << " gate_pair_per_thread=" << per_thread_gate_kib << " KiB"
                  << " c_accum_per_thread=" << per_thread_acc_kib << " KiB"
                  << " note=prototype uses repeated SME calls, not final fused streaming kernel\n";
    }
    if (run_fused4za) {
        const char* fused_gate_impl = fuxi_nova::kernels::sme::fused_ffn_gate_impl_name();
        const char* fused_za_strategy = fuxi_nova::kernels::sme::fused_ffn_za_strategy_name();
        const bool allocate_w1_colmajor = std::string(fused_za_strategy) != "2za_pair";
        fused_scratch = std::make_unique<FusedFfnScratch>(
            threads,
            m_block,
            blocked_k_tile,
            allocate_w1_colmajor);
        const double per_thread_w1_kib =
            static_cast<double>(fused_scratch->by_thread.front().w1_colmajor.size() * sizeof(float)) /
            1024.0;
        const double per_thread_gate_kib =
            static_cast<double>(static_cast<std::size_t>(m_block) * blocked_k_tile * sizeof(std::uint16_t)) /
            1024.0;
        const double per_thread_acc_kib =
            static_cast<double>(static_cast<std::size_t>(m_block) * kHidden * sizeof(float)) /
            1024.0;
        std::cout << "  fused4za_scratch: k_tile=" << blocked_k_tile
                  << " w1_colmajor_per_thread=" << per_thread_w1_kib << " KiB"
                  << " gate_a_packed_per_thread=" << per_thread_gate_kib << " KiB"
                  << " c_accum_per_thread=" << per_thread_acc_kib << " KiB"
                  << " gate_impl=" << fused_gate_impl
                  << " za_strategy=" << fused_za_strategy
                  << " note=single streaming worker per thread; gate writes W2 A-pack\n";
    }

    if (warmup > 0) {
        std::cout << "\nRunning warmup...\n";
        (void)run_sme_ffn(
            warmup,
            m_block,
            input,
            w1_packed,
            w3_packed,
            w2_packed,
            w1_gate,
            w3_out,
            output,
            team,
            scratch);
        if (blocked_scratch) {
            (void)run_sme_ffn_blocked(
                warmup,
                m_block,
                blocked_k_tile,
                input,
                w1_packed,
                w3_packed,
                w2_packed,
                output,
                team,
                scratch,
                *blocked_scratch);
        }
        if (fused_scratch) {
            (void)run_sme_ffn_fused4za(
                warmup,
                m_block,
                blocked_k_tile,
                input,
                w1_packed,
                w3_packed,
                w2_packed,
                output,
                team,
                scratch,
                *fused_scratch);
        }
    }

    std::cout << "\nVariant block" << block << "_ffn:\n";
    const FfnTimings timings =
        run_sme_ffn(
            repeat,
            m_block,
            input,
            w1_packed,
            w3_packed,
            w2_packed,
            w1_gate,
            w3_out,
            output,
            team,
            scratch);

    print_timing_line("w1_projection", timings.w1_ms);
    std::cout << "  " << std::left << std::setw(28) << "w1_projection_TF/s"
              << std::right << std::fixed << std::setprecision(6)
              << gemm_tflops(kTokens, kFfnHidden, kHidden, timings.w1_ms) << "\n";
    print_timing_line("w3_projection", timings.w3_ms);
    std::cout << "  " << std::left << std::setw(28) << "w3_projection_TF/s"
              << std::right << std::fixed << std::setprecision(6)
              << gemm_tflops(kTokens, kFfnHidden, kHidden, timings.w3_ms) << "\n";
    print_timing_line("silu_gate", timings.gate_ms);
    const double gate_melems_per_s =
        static_cast<double>(ffn_count) / (timings.gate_ms * 1000.0);
    std::cout << "  " << std::left << std::setw(28) << "silu_gate_Melem/s"
              << std::right << std::fixed << std::setprecision(6) << gate_melems_per_s << "\n";
    print_timing_line("w2_projection", timings.w2_ms);
    std::cout << "  " << std::left << std::setw(28) << "w2_projection_TF/s"
              << std::right << std::fixed << std::setprecision(6)
              << gemm_tflops(kTokens, kHidden, kFfnHidden, timings.w2_ms) << "\n";
    print_timing_line("full_total", timings.total_ms);
    std::cout << "  " << std::left << std::setw(28) << "ffn_total_TF/s"
              << std::right << std::fixed << std::setprecision(6)
              << (3.0 * 2.0 * static_cast<double>(kTokens) * kHidden * kFfnHidden) / (timings.total_ms * 1.0e9)
              << "\n";
    std::cout << "  nonfinite: w1_gate_after_silu=" << count_nonfinite_bf16(w1_gate.data(), w1_gate.size())
              << " w3=" << count_nonfinite_bf16(w3_out.data(), w3_out.size())
              << " output=" << count_nonfinite_bf16(output.data(), output.size()) << "\n";
    std::cout << "  checksum_FFN=" << sparse_checksum_bf16(output.data(), output.size()) << "\n";

    if (!w1_f32.empty()) {
        std::cout << "\nCorrectness: sampled W1 projection vs f32 PyTorch-equivalent reference\n";
        std::cout << "  note: W1 is recomputed after timed run because in-place gate overwrites W1 with gated output; recompute is not counted in hot total\n";
        const double w1_check_ms = run_sme_projection(
            m_block,
            kFfnHidden,
            kHidden,
            input,
            w1_packed,
            w1_gate.data(),
            kFfnHidden,
            team,
            scratch);
        print_timing_line("w1_recompute_for_check", w1_check_ms);
        print_float_check_line(
            "w1_proj_vs_f32_ref",
            compare_projection_sampled_f32_reference(w1_gate.data(), input_f32, w1_f32, kTokens, kFfnHidden, kHidden),
            kFfnHidden);
    } else {
        std::cout << "\nCorrectness: sampled W1 projection skipped because weights_f32 is missing\n";
    }
    if (!w3_f32.empty()) {
        std::cout << "\nCorrectness: sampled W3 projection vs f32 PyTorch-equivalent reference\n";
        print_float_check_line(
            "w3_proj_vs_f32_ref",
            compare_projection_sampled_f32_reference(w3_out.data(), input_f32, w3_f32, kTokens, kFfnHidden, kHidden),
            kFfnHidden);
    } else {
        std::cout << "\nCorrectness: sampled W3 projection skipped because weights_f32 is missing\n";
    }

    std::cout << "\nCorrectness: Nova SME FFN output vs PyTorch SwiGLU_FFN output dump\n";
    print_float_check_line("ffn_output_vs_py", compare_bf16_to_f32(output.data(), ref_output.data(), hidden_count), kHidden);

    if (blocked_scratch) {
        std::cout << "\nVariant block" << block << "_ffn_blocked_k" << blocked_k_tile << ":\n";
        const FfnTimings blocked =
            run_sme_ffn_blocked(
                repeat,
                m_block,
                blocked_k_tile,
                input,
                w1_packed,
                w3_packed,
                w2_packed,
                output,
                team,
                scratch,
                *blocked_scratch);

        print_timing_line("blocked_w1_projection", blocked.w1_ms);
        print_timing_line("blocked_w3_projection", blocked.w3_ms);
        print_timing_line("blocked_silu_gate", blocked.gate_ms);
        print_timing_line("blocked_w2_accum_fp32", blocked.w2_ms);
        print_timing_line("blocked_full_total", blocked.total_ms);
        std::cout << "  " << std::left << std::setw(28) << "blocked_ffn_total_TF/s"
                  << std::right << std::fixed << std::setprecision(6)
                  << (3.0 * 2.0 * static_cast<double>(kTokens) * kHidden * kFfnHidden) / (blocked.total_ms * 1.0e9)
                  << "\n";
        std::cout << "  nonfinite: blocked_output=" << count_nonfinite_bf16(output.data(), output.size()) << "\n";
        std::cout << "  checksum_blocked_FFN=" << sparse_checksum_bf16(output.data(), output.size()) << "\n";
        std::cout << "\nCorrectness: blocked FFN output vs PyTorch SwiGLU_FFN output dump\n";
        print_float_check_line("blocked_ffn_vs_py", compare_bf16_to_f32(output.data(), ref_output.data(), hidden_count), kHidden);
    }

    if (fused_scratch) {
        const char* fused_gate_impl = fuxi_nova::kernels::sme::fused_ffn_gate_impl_name();
        const char* fused_za_strategy = fuxi_nova::kernels::sme::fused_ffn_za_strategy_name();
        std::cout << "\nVariant block" << block << "_ffn_fused4za_k" << blocked_k_tile
                  << "_" << fused_za_strategy << "_" << fused_gate_impl << ":\n";
        const FfnTimings fused =
            run_sme_ffn_fused4za(
                repeat,
                m_block,
                blocked_k_tile,
                input,
                w1_packed,
                w3_packed,
                w2_packed,
                output,
                team,
                scratch,
                *fused_scratch);

        print_timing_line("fused4za_full_total", fused.total_ms);
        std::cout << "  " << std::left << std::setw(28) << "fused4za_ffn_total_TF/s"
                  << std::right << std::fixed << std::setprecision(6)
                  << (3.0 * 2.0 * static_cast<double>(kTokens) * kHidden * kFfnHidden) / (fused.total_ms * 1.0e9)
                  << "\n";
        std::cout << "  nonfinite: fused4za_output=" << count_nonfinite_bf16(output.data(), output.size()) << "\n";
        std::cout << "  checksum_fused4za_FFN=" << sparse_checksum_bf16(output.data(), output.size()) << "\n";
        std::cout << "  fused4za_compile_gate_impl=" << fused_gate_impl
                  << " fused4za_compile_za_strategy=" << fused_za_strategy << "\n";
        std::cout << "  note: fused4za component timing is intentionally unavailable because W1/W3/gate/W2 are inside one streaming worker\n";
        std::cout << "\nCorrectness: fused4za FFN output vs PyTorch SwiGLU_FFN output dump\n";
        print_float_check_line("fused4za_ffn_vs_py", compare_bf16_to_f32(output.data(), ref_output.data(), hidden_count), kHidden);
    }

    g_sink += sparse_checksum_bf16(output.data(), output.size());
    std::cout << "\ng_sink=" << std::fixed << std::setprecision(6) << g_sink << "\n";
    return 0;
#endif
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help") {
            print_usage(argv[0]);
            return argc < 2 ? 1 : 0;
        }
        const std::string mode = argv[1];
        if (mode == "dump") {
            return run_dump_mode(argc, argv);
        }
        throw std::runtime_error("unknown mode: " + mode);
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}
