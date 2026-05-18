#include "fuxi_nova/activation.h"
#include "fuxi_nova/static_config.h"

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
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

constexpr int kHidden = fuxi_nova::StaticConfig::kHidden;
constexpr int kBlocks = fuxi_nova::StaticConfig::kBlocks;
constexpr int kTokens = fuxi_nova::StaticConfig::kTokens;
constexpr int kModRows = 4 * kHidden;
constexpr int kFinalModRows = 2 * kHidden;
constexpr std::size_t kModElements = static_cast<std::size_t>(kModRows);
constexpr std::size_t kFinalHiddenElements = static_cast<std::size_t>(kTokens) * kHidden;
constexpr std::size_t kFinalModElements = static_cast<std::size_t>(kFinalModRows);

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
    std::size_t bad_abs_1e3 = 0;
    std::size_t bad_abs_1e2 = 0;
    std::size_t bad_abs_5e2 = 0;
    std::size_t bad_rel_1pct = 0;
    std::size_t bad_rel_5pct = 0;
    std::size_t nonfinite = 0;
    std::size_t compared = 0;
};

struct BlockWeightsBf16 {
    std::vector<std::uint16_t> weight;
    std::vector<std::uint16_t> bias;
};

struct BlockWeightsF32 {
    std::vector<float> weight;
    std::vector<float> bias;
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

bool file_has_exact_size(const std::filesystem::path& path, std::size_t expected_bytes) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return false;
    }
    const auto size = std::filesystem::file_size(path, ec);
    return !ec && size == expected_bytes;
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

std::filesystem::path dump_embed_path(const std::filesystem::path& dump_root) {
    return dump_root / "020_embed_f32_Embed_1x1536.bin";
}

std::filesystem::path dump_h0_path(const std::filesystem::path& dump_root) {
    return dump_root / "030_h0_f32_HiddenTokenMajor_80000x1536.bin";
}

std::string block_file_prefix(int block) {
    return std::string("block") + (block < 10 ? "0" : "") + std::to_string(block);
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

std::filesystem::path dump_final_h_path(const std::filesystem::path& dump_root) {
    return dump_root / "500_final_h_f32_HiddenTokenMajor_80000x1536.bin";
}

std::string adaln_weight_filename(int block) {
    return "decoder_layers_" + std::to_string(block) + "_adaln_1_weight.bin";
}

std::string adaln_bias_filename(int block) {
    return "decoder_layers_" + std::to_string(block) + "_adaln_1_bias.bin";
}

std::string final_adaln_weight_filename() {
    return "decoder_norm_layer_scale_shift_1_weight.bin";
}

std::string final_adaln_bias_filename() {
    return "decoder_norm_layer_scale_shift_1_bias.bin";
}

std::filesystem::path resolve_required_weight_file(
    const std::filesystem::path& weight_root,
    const char* subdir,
    const std::string& filename,
    std::size_t expected_bytes) {
    const std::filesystem::path nested = weight_root / subdir / filename;
    if (file_has_exact_size(nested, expected_bytes)) {
        return nested;
    }
    const std::filesystem::path direct = weight_root / filename;
    if (file_has_exact_size(direct, expected_bytes)) {
        return direct;
    }
    throw std::runtime_error(
        "missing weight file with expected size: " + nested.string() +
        " or " + direct.string());
}

std::vector<float> load_f32_weight_optional(
    const std::filesystem::path& weight_root,
    const std::string& filename,
    std::size_t expected_count) {
    const std::size_t expected_bytes = expected_count * sizeof(float);
    const std::filesystem::path nested = weight_root / "weights_f32" / filename;
    if (file_has_exact_size(nested, expected_bytes)) {
        return read_binary_exact<float>(nested, expected_count);
    }
    const std::filesystem::path direct = weight_root / filename;
    if (file_has_exact_size(direct, expected_bytes)) {
        return read_binary_exact<float>(direct, expected_count);
    }
    return {};
}

std::vector<std::uint16_t> load_bf16_weight(
    const std::filesystem::path& weight_root,
    const std::string& filename,
    std::size_t expected_count) {
    const auto path = resolve_required_weight_file(
        weight_root, "weights", filename, expected_count * sizeof(std::uint16_t));
    return read_binary_exact<std::uint16_t>(path, expected_count);
}

FloatCheckStats compare_f32_to_f32(const float* got, const float* ref, std::size_t count) {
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

    for (std::size_t i = 0; i < count; ++i) {
        const float got_value = got[i];
        const float ref_value = ref[i];
        if (!std::isfinite(got_value) || !std::isfinite(ref_value)) {
            ++stats.nonfinite;
            continue;
        }
        const float abs_error = std::fabs(got_value - ref_value);
        const float denom = std::max(std::fabs(ref_value), 1.0e-6f);
        const float rel_pct = abs_error / denom * 100.0f;
        stats.max_abs = std::max(stats.max_abs, abs_error);
        stats.max_rel_pct = std::max(stats.max_rel_pct, rel_pct);
        if (abs_error > 1.0e-3f) {
            ++stats.bad_abs_1e3;
        }
        if (abs_error > 1.0e-2f) {
            ++stats.bad_abs_1e2;
        }
        if (abs_error > 5.0e-2f) {
            ++stats.bad_abs_5e2;
        }
        if (rel_pct > 1.0f) {
            ++stats.bad_rel_1pct;
        }
        if (rel_pct > 5.0f) {
            ++stats.bad_rel_5pct;
        }
        abs_errors.push_back(abs_error);
        rel_errors.push_back(rel_pct);
        sum_abs += abs_error;
        sum_sq += static_cast<double>(abs_error) * abs_error;
        ref_sum += ref_value;
        ref_sq_sum += static_cast<double>(ref_value) * ref_value;
    }

    const std::size_t finite_count = abs_errors.size();
    if (finite_count == 0) {
        return stats;
    }

    stats.mean_abs = static_cast<float>(sum_abs / static_cast<double>(finite_count));
    stats.rmse = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(finite_count)));
    stats.ref_mean = static_cast<float>(ref_sum / static_cast<double>(finite_count));
    const double ref_var =
        std::max(0.0, ref_sq_sum / static_cast<double>(finite_count) -
                          static_cast<double>(stats.ref_mean) * stats.ref_mean);
    stats.ref_std = static_cast<float>(std::sqrt(ref_var));
    if (stats.ref_std > 0.0f) {
        stats.rmse_over_ref_std_pct = stats.rmse / stats.ref_std * 100.0f;
    }

    auto percentile = [](std::vector<float>& values, double p) {
        if (values.empty()) {
            return 0.0f;
        }
        const std::size_t idx = std::min<std::size_t>(
            values.size() - 1,
            static_cast<std::size_t>(p * static_cast<double>(values.size() - 1)));
        std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(idx), values.end());
        return values[idx];
    };

    stats.p50_abs = percentile(abs_errors, 0.50);
    stats.p90_abs = percentile(abs_errors, 0.90);
    stats.p99_abs = percentile(abs_errors, 0.99);
    stats.p50_rel_pct = percentile(rel_errors, 0.50);
    stats.p90_rel_pct = percentile(rel_errors, 0.90);
    stats.p99_rel_pct = percentile(rel_errors, 0.99);
    return stats;
}

void print_float_check_line(const char* name, const FloatCheckStats& stats) {
    std::cout << "  " << std::left << std::setw(32) << name
              << " compared=" << stats.compared
              << " max_abs=" << std::fixed << std::setprecision(6) << stats.max_abs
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
              << " bad_abs>1e-3=" << stats.bad_abs_1e3
              << " bad_abs>1e-2=" << stats.bad_abs_1e2
              << " bad_abs>5e-2=" << stats.bad_abs_5e2
              << " bad_rel>1%=" << stats.bad_rel_1pct
              << " bad_rel>5%=" << stats.bad_rel_5pct
              << " nonfinite=" << stats.nonfinite
              << "\n";
}

void compute_silu_embed(const std::vector<float>& embed, std::vector<float>& silu_embed, ThreadTeam& team) {
    silu_embed.resize(embed.size());
    team.run(kHidden, [&](int begin, int end) {
        for (int i = begin; i < end; ++i) {
            silu_embed[static_cast<std::size_t>(i)] = fuxi_nova::silu_selected(embed[static_cast<std::size_t>(i)]);
        }
    });
}

void compute_adaln_all_bf16(
    const std::vector<float>& silu_embed,
    const std::vector<BlockWeightsBf16>& weights,
    std::vector<float>& output,
    ThreadTeam& team) {
    output.resize(static_cast<std::size_t>(kBlocks) * kModElements);
    const int total_rows = kBlocks * kModRows;
    team.run(total_rows, [&](int begin, int end) {
        for (int item = begin; item < end; ++item) {
            const int block = item / kModRows;
            const int row = item - block * kModRows;
            const auto& block_weights = weights[static_cast<std::size_t>(block)];
            const std::uint16_t* weight_row =
                block_weights.weight.data() + static_cast<std::size_t>(row) * kHidden;
            float acc = bf16_to_f32(block_weights.bias[static_cast<std::size_t>(row)]);
            for (int k = 0; k < kHidden; ++k) {
                acc = std::fma(
                    bf16_to_f32(weight_row[static_cast<std::size_t>(k)]),
                    silu_embed[static_cast<std::size_t>(k)],
                    acc);
            }
            output[static_cast<std::size_t>(item)] = acc;
        }
    });
}

void compute_adaln_all_f32(
    const std::vector<float>& silu_embed,
    const std::vector<BlockWeightsF32>& weights,
    std::vector<float>& output,
    ThreadTeam& team) {
    output.resize(static_cast<std::size_t>(kBlocks) * kModElements);
    const int total_rows = kBlocks * kModRows;
    team.run(total_rows, [&](int begin, int end) {
        for (int item = begin; item < end; ++item) {
            const int block = item / kModRows;
            const int row = item - block * kModRows;
            const auto& block_weights = weights[static_cast<std::size_t>(block)];
            const float* weight_row =
                block_weights.weight.data() + static_cast<std::size_t>(row) * kHidden;
            float acc = block_weights.bias[static_cast<std::size_t>(row)];
            for (int k = 0; k < kHidden; ++k) {
                acc = std::fma(weight_row[static_cast<std::size_t>(k)], silu_embed[static_cast<std::size_t>(k)], acc);
            }
            output[static_cast<std::size_t>(item)] = acc;
        }
    });
}

void compute_final_modulation_bf16(
    const std::vector<float>& silu_embed,
    const std::vector<std::uint16_t>& weight,
    const std::vector<std::uint16_t>& bias,
    std::vector<float>& output,
    ThreadTeam& team) {
    output.resize(kFinalModElements);
    team.run(kFinalModRows, [&](int begin, int end) {
        for (int row = begin; row < end; ++row) {
            const std::uint16_t* weight_row =
                weight.data() + static_cast<std::size_t>(row) * kHidden;
            float acc = bf16_to_f32(bias[static_cast<std::size_t>(row)]);
            for (int k = 0; k < kHidden; ++k) {
                acc = std::fma(
                    bf16_to_f32(weight_row[static_cast<std::size_t>(k)]),
                    silu_embed[static_cast<std::size_t>(k)],
                    acc);
            }
            output[static_cast<std::size_t>(row)] = acc;
        }
    });
}

void compute_final_modulation_f32(
    const std::vector<float>& silu_embed,
    const std::vector<float>& weight,
    const std::vector<float>& bias,
    std::vector<float>& output,
    ThreadTeam& team) {
    output.resize(kFinalModElements);
    team.run(kFinalModRows, [&](int begin, int end) {
        for (int row = begin; row < end; ++row) {
            const float* weight_row = weight.data() + static_cast<std::size_t>(row) * kHidden;
            float acc = bias[static_cast<std::size_t>(row)];
            for (int k = 0; k < kHidden; ++k) {
                acc = std::fma(weight_row[static_cast<std::size_t>(k)], silu_embed[static_cast<std::size_t>(k)], acc);
            }
            output[static_cast<std::size_t>(row)] = acc;
        }
    });
}

void compute_final_h_from_modulation(
    const std::vector<float>& block29_output,
    const std::vector<float>& h0,
    const std::vector<float>& final_modulation,
    std::vector<float>& final_h,
    ThreadTeam& team) {
    final_h.resize(kFinalHiddenElements);
    const float* scale = final_modulation.data();
    const float* shift = final_modulation.data() + kHidden;
    team.run(kTokens, [&](int begin, int end) {
        for (int token = begin; token < end; ++token) {
            const float* src = block29_output.data() + static_cast<std::size_t>(token) * kHidden;
            const float* residual = h0.data() + static_cast<std::size_t>(token) * kHidden;
            float* dst = final_h.data() + static_cast<std::size_t>(token) * kHidden;

            double sum = 0.0;
            for (int d = 0; d < kHidden; ++d) {
                sum += src[static_cast<std::size_t>(d)];
            }
            const double mean = sum / static_cast<double>(kHidden);

            double var_sum = 0.0;
            for (int d = 0; d < kHidden; ++d) {
                const double diff = static_cast<double>(src[static_cast<std::size_t>(d)]) - mean;
                var_sum += diff * diff;
            }
            // PyTorch torch.var default matches correction=1 here, i.e. divide by K-1.
            const double var = var_sum / static_cast<double>(kHidden - 1);
            const float inv_std = 1.0f / std::sqrt(static_cast<float>(var) + 1.0e-6f);

            for (int d = 0; d < kHidden; ++d) {
                const float norm = static_cast<float>(static_cast<double>(src[static_cast<std::size_t>(d)]) - mean) * inv_std;
                dst[static_cast<std::size_t>(d)] =
                    norm * (1.0f + scale[static_cast<std::size_t>(d)]) +
                    shift[static_cast<std::size_t>(d)] +
                    residual[static_cast<std::size_t>(d)];
            }
        }
    });
}

void compute_final_h_direct_f32(
    const std::vector<float>& embed,
    const std::vector<float>& block29_output,
    const std::vector<float>& h0,
    const std::vector<float>& weight,
    const std::vector<float>& bias,
    std::vector<float>& final_modulation,
    std::vector<float>& final_h,
    ThreadTeam& team) {
    std::vector<float> silu_embed;
    compute_silu_embed(embed, silu_embed, team);
    compute_final_modulation_f32(silu_embed, weight, bias, final_modulation, team);
    compute_final_h_from_modulation(block29_output, h0, final_modulation, final_h, team);
}

void compute_final_h_direct_bf16(
    const std::vector<float>& embed,
    const std::vector<float>& block29_output,
    const std::vector<float>& h0,
    const std::vector<std::uint16_t>& weight,
    const std::vector<std::uint16_t>& bias,
    std::vector<float>& final_modulation,
    std::vector<float>& final_h,
    ThreadTeam& team) {
    std::vector<float> silu_embed;
    compute_silu_embed(embed, silu_embed, team);
    compute_final_modulation_bf16(silu_embed, weight, bias, final_modulation, team);
    compute_final_h_from_modulation(block29_output, h0, final_modulation, final_h, team);
}

std::vector<BlockWeightsBf16> load_all_bf16_adaln_weights(const std::filesystem::path& weight_root) {
    std::vector<BlockWeightsBf16> out(static_cast<std::size_t>(kBlocks));
    const std::size_t weight_count = static_cast<std::size_t>(kModRows) * kHidden;
    const std::size_t bias_count = static_cast<std::size_t>(kModRows);
    for (int block = 0; block < kBlocks; ++block) {
        out[static_cast<std::size_t>(block)].weight =
            load_bf16_weight(weight_root, adaln_weight_filename(block), weight_count);
        out[static_cast<std::size_t>(block)].bias =
            load_bf16_weight(weight_root, adaln_bias_filename(block), bias_count);
    }
    return out;
}

std::vector<BlockWeightsF32> load_all_f32_adaln_weights_optional(
    const std::filesystem::path& weight_root,
    bool* available) {
    std::vector<BlockWeightsF32> out(static_cast<std::size_t>(kBlocks));
    const std::size_t weight_count = static_cast<std::size_t>(kModRows) * kHidden;
    const std::size_t bias_count = static_cast<std::size_t>(kModRows);
    bool ok = true;
    for (int block = 0; block < kBlocks; ++block) {
        auto weight = load_f32_weight_optional(weight_root, adaln_weight_filename(block), weight_count);
        auto bias = load_f32_weight_optional(weight_root, adaln_bias_filename(block), bias_count);
        if (weight.empty() || bias.empty()) {
            ok = false;
            break;
        }
        out[static_cast<std::size_t>(block)].weight = std::move(weight);
        out[static_cast<std::size_t>(block)].bias = std::move(bias);
    }

    if (!ok) {
        *available = false;
        return {};
    }
    *available = true;
    return out;
}

double checksum_sample(const std::vector<float>& values) {
    double sum = 0.0;
    const std::size_t stride = std::max<std::size_t>(1, values.size() / 4096);
    for (std::size_t i = 0; i < values.size(); i += stride) {
        sum += values[i];
    }
    return sum;
}

void usage(const char* argv0) {
    std::cerr
        << "Usage:\n"
        << "  " << argv0 << " stage8a [dump_root] [weight_root] [repeat] [warmup] [threads] [check]\n"
        << "  " << argv0 << " stage8c1 [dump_root] [weight_root] [repeat] [warmup] [threads] [check]\n\n"
        << "Defaults:\n"
        << "  dump_root   = dump/stage8_a/py_ref/latest\n"
        << "  weight_root = .\n"
        << "  repeat      = 20\n"
        << "  warmup      = 3\n"
        << "  threads     = 36\n"
        << "  check       = check, use perf to skip modulation reference comparison\n";
}

int run_stage8a(int argc, char** argv) {
    std::filesystem::path dump_root = "dump/stage8_a/py_ref/latest";
    std::filesystem::path weight_root = ".";
    int repeat = 20;
    int warmup = 3;
    int threads = 36;
    std::string check_mode = "check";

    if (argc > 2) {
        dump_root = argv[2];
    }
    if (argc > 3) {
        weight_root = argv[3];
    }
    if (argc > 4) {
        repeat = std::max(1, std::atoi(argv[4]));
    }
    if (argc > 5) {
        warmup = std::max(0, std::atoi(argv[5]));
    }
    if (argc > 6) {
        threads = std::max(1, std::atoi(argv[6]));
    }
    if (argc > 7) {
        check_mode = argv[7];
    }
    const bool run_check = !(check_mode == "perf" || check_mode == "perf_only" || check_mode == "nocheck");

    const std::filesystem::path normalized_dump_root = normalize_dump_root(dump_root);

    std::cout << "FuxiNova Stage8-A AdaLN flow bench\n";
    std::cout << "scope: generate 30 block modulation vectors from dumped embed + exported AdaLN weights\n";
    std::cout << "dump_root=" << normalized_dump_root << "\n";
    std::cout << "weight_root=" << weight_root << "\n";
    std::cout << "repeat=" << repeat << " warmup=" << warmup
              << " threads=" << threads << " check=" << check_mode
              << " silu_impl=" << fuxi_nova::silu_selected_name() << "\n";
    std::cout << "shape: embed=[1,1536], per_block_modulation=[4,1536], blocks=30\n";
    std::cout << "optimization_note: Nova computes SiLU(embed) once and reuses it across all block AdaLN linears.\n";

    ThreadTeam team(threads);
    std::vector<float> embed = read_binary_exact<float>(dump_embed_path(normalized_dump_root), kHidden);
    std::vector<float> silu_embed;
    std::vector<float> out_bf16;
    std::vector<float> out_f32;

    std::cout << "Loading AdaLN weights...\n";
    const auto weights_bf16 = load_all_bf16_adaln_weights(weight_root);
    bool f32_available = false;
    const auto weights_f32 = load_all_f32_adaln_weights_optional(weight_root, &f32_available);
    std::cout << "weights_f32_available=" << (f32_available ? "yes" : "no") << "\n";

    double total_ms = 0.0;
    double total_silu_ms = 0.0;
    double total_linear_ms = 0.0;
    const int total_iters = warmup + repeat;
    for (int iter = 0; iter < total_iters; ++iter) {
        const auto begin = Clock::now();
        const auto silu_begin = Clock::now();
        compute_silu_embed(embed, silu_embed, team);
        const auto silu_end = Clock::now();
        compute_adaln_all_bf16(silu_embed, weights_bf16, out_bf16, team);
        const auto end = Clock::now();
        if (iter >= warmup) {
            total_ms += elapsed_ms(begin, end);
            total_silu_ms += elapsed_ms(silu_begin, silu_end);
            total_linear_ms += elapsed_ms(silu_end, end);
        }
    }

    if (f32_available) {
        compute_adaln_all_f32(silu_embed, weights_f32, out_f32, team);
    }

    const double avg_ms = total_ms / static_cast<double>(repeat);
    const double avg_silu_ms = total_silu_ms / static_cast<double>(repeat);
    const double avg_linear_ms = total_linear_ms / static_cast<double>(repeat);
    const double flops =
        static_cast<double>(kBlocks) * static_cast<double>(kModRows) * static_cast<double>(kHidden) * 2.0;
    const double gflops = avg_ms > 0.0 ? flops / (avg_ms * 1.0e6) : 0.0;

    std::cout << "\nTiming:\n";
    std::cout << "  stage8a_adaln_all_blocks      " << std::fixed << std::setprecision(6)
              << avg_ms << " ms\n";
    std::cout << "  stage8a_silu_embed_once       " << avg_silu_ms << " ms\n";
    std::cout << "  stage8a_adaln_linear_30blocks " << avg_linear_ms << " ms\n";
    std::cout << "  stage8a_adaln_GFLOP/s         " << gflops << "\n";
    std::cout << "  checksum_stage8a_modulation   " << checksum_sample(out_bf16) << "\n";

    if (!run_check) {
        std::cout << "\nCorrectness: skipped by check=" << check_mode << "\n";
        return 0;
    }

    std::cout << "\nCorrectness:\n";
    FloatCheckStats worst_bf16;
    FloatCheckStats worst_f32;
    int worst_bf16_block = -1;
    int worst_f32_block = -1;
    for (int block = 0; block < kBlocks; ++block) {
        const std::vector<float> ref =
            read_binary_exact<float>(dump_block_modulation_path(normalized_dump_root, block), kModElements);
        const float* got_bf16 = out_bf16.data() + static_cast<std::size_t>(block) * kModElements;
        const FloatCheckStats bf16_stats = compare_f32_to_f32(got_bf16, ref.data(), kModElements);
        if (worst_bf16_block < 0 ||
            bf16_stats.rmse_over_ref_std_pct > worst_bf16.rmse_over_ref_std_pct) {
            worst_bf16 = bf16_stats;
            worst_bf16_block = block;
        }

        FloatCheckStats f32_stats;
        bool has_f32_stats = false;
        if (f32_available) {
            const float* got_f32 = out_f32.data() + static_cast<std::size_t>(block) * kModElements;
            f32_stats = compare_f32_to_f32(got_f32, ref.data(), kModElements);
            has_f32_stats = true;
            if (worst_f32_block < 0 ||
                f32_stats.rmse_over_ref_std_pct > worst_f32.rmse_over_ref_std_pct) {
                worst_f32 = f32_stats;
                worst_f32_block = block;
            }
        }

        std::cout << "  stage8a_block_summary block=" << std::setw(2) << std::setfill('0') << block
                  << std::setfill(' ')
                  << " bf16_rmse/ref_std=" << std::fixed << std::setprecision(6)
                  << bf16_stats.rmse_over_ref_std_pct << "%"
                  << " bf16_max_abs=" << bf16_stats.max_abs
                  << " bf16_p99_abs=" << bf16_stats.p99_abs
                  << " bf16_nonfinite=" << bf16_stats.nonfinite;
        if (has_f32_stats) {
            std::cout << " f32_rmse/ref_std=" << f32_stats.rmse_over_ref_std_pct << "%"
                      << " f32_max_abs=" << f32_stats.max_abs
                      << " f32_p99_abs=" << f32_stats.p99_abs
                      << " f32_nonfinite=" << f32_stats.nonfinite;
        } else {
            std::cout << " f32=NA";
        }
        std::cout << "\n";
    }

    print_float_check_line("stage8a_worst_bf16_vs_py", worst_bf16);
    std::cout << "  stage8a_worst_bf16_block       block=" << worst_bf16_block << "\n";
    if (f32_available) {
        print_float_check_line("stage8a_worst_f32_vs_py", worst_f32);
        std::cout << "  stage8a_worst_f32_block        block=" << worst_f32_block << "\n";
    }

    return 0;
}

int run_stage8c1(int argc, char** argv) {
    std::filesystem::path dump_root = "dump/stage8_c/py_ref/latest";
    std::filesystem::path weight_root = ".";
    int repeat = 10;
    int warmup = 2;
    int threads = 36;
    std::string check_mode = "check";

    if (argc > 2) {
        dump_root = argv[2];
    }
    if (argc > 3) {
        weight_root = argv[3];
    }
    if (argc > 4) {
        repeat = std::max(1, std::atoi(argv[4]));
    }
    if (argc > 5) {
        warmup = std::max(0, std::atoi(argv[5]));
    }
    if (argc > 6) {
        threads = std::max(1, std::atoi(argv[6]));
    }
    if (argc > 7) {
        check_mode = argv[7];
    }
    const bool run_check = !(check_mode == "perf" || check_mode == "perf_only" || check_mode == "nocheck");

    const std::filesystem::path normalized_dump_root = normalize_dump_root(dump_root);

    std::cout << "FuxiNova Stage8-C1 final AdaLN + h0 residual bench\n";
    std::cout << "scope: PyTorch block29 TokenMajor output + h0 + embed -> Nova final AdaLN -> final_h\n";
    std::cout << "layout_policy: Stage8-C1 runs entirely in TokenMajor; WindowMajor->TokenMajor belongs to Stage8-C2/full backbone boundary.\n";
    std::cout << "layernorm_variance: PyTorch-compatible unbiased variance, divide hidden dimension by K-1=1535\n";
    std::cout << "dump_root=" << normalized_dump_root << "\n";
    std::cout << "weight_root=" << weight_root << "\n";
    std::cout << "repeat=" << repeat << " warmup=" << warmup
              << " threads=" << threads << " check=" << check_mode
              << " silu_impl=" << fuxi_nova::silu_selected_name() << "\n";
    std::cout << "shape: block29_output=[80000,1536], h0=[80000,1536], embed=[1,1536], final_h=[80000,1536]\n";

    ThreadTeam team(threads);
    std::cout << "Loading inputs and final AdaLN weights...\n";
    const std::vector<float> embed = read_binary_exact<float>(dump_embed_path(normalized_dump_root), kHidden);
    const std::vector<float> block29_output =
        read_binary_exact<float>(dump_block_output_path(normalized_dump_root, kBlocks - 1), kFinalHiddenElements);
    const std::vector<float> h0 = read_binary_exact<float>(dump_h0_path(normalized_dump_root), kFinalHiddenElements);
    const std::vector<float> ref_final_h = run_check
        ? read_binary_exact<float>(dump_final_h_path(normalized_dump_root), kFinalHiddenElements)
        : std::vector<float>{};

    const std::vector<std::uint16_t> final_weight_bf16 =
        load_bf16_weight(weight_root, final_adaln_weight_filename(), kFinalModElements * kHidden);
    const std::vector<std::uint16_t> final_bias_bf16 =
        load_bf16_weight(weight_root, final_adaln_bias_filename(), kFinalModElements);
    const std::vector<float> final_weight_f32 =
        load_f32_weight_optional(weight_root, final_adaln_weight_filename(), kFinalModElements * kHidden);
    const std::vector<float> final_bias_f32 =
        load_f32_weight_optional(weight_root, final_adaln_bias_filename(), kFinalModElements);
    const bool f32_available = !final_weight_f32.empty() && !final_bias_f32.empty();
    std::cout << "weights_f32_available=" << (f32_available ? "yes" : "no") << "\n";

    std::vector<float> final_mod_bf16;
    std::vector<float> final_h_bf16;
    double total_ms = 0.0;
    const int total_iters = warmup + repeat;
    for (int iter = 0; iter < total_iters; ++iter) {
        const auto begin = Clock::now();
        compute_final_h_direct_bf16(
            embed,
            block29_output,
            h0,
            final_weight_bf16,
            final_bias_bf16,
            final_mod_bf16,
            final_h_bf16,
            team);
        const auto end = Clock::now();
        if (iter >= warmup) {
            total_ms += elapsed_ms(begin, end);
        }
    }
    const double avg_ms = total_ms / static_cast<double>(repeat);

    std::vector<float> final_mod_f32;
    std::vector<float> final_h_f32;
    double f32_ms = 0.0;
    if (f32_available) {
        const auto begin = Clock::now();
        compute_final_h_direct_f32(
            embed,
            block29_output,
            h0,
            final_weight_f32,
            final_bias_f32,
            final_mod_f32,
            final_h_f32,
            team);
        f32_ms = elapsed_ms(begin, Clock::now());
    }

    std::cout << "\nTiming:\n";
    std::cout << "  stage8c1_final_adaln_residual_bf16 " << std::fixed << std::setprecision(6)
              << avg_ms << " ms\n";
    if (f32_available) {
        std::cout << "  stage8c1_final_adaln_residual_f32_once " << f32_ms << " ms\n";
    }
    std::cout << "  checksum_stage8c1_final_h_bf16 " << checksum_sample(final_h_bf16) << "\n";
    if (f32_available) {
        std::cout << "  checksum_stage8c1_final_h_f32  " << checksum_sample(final_h_f32) << "\n";
    }

    if (!run_check) {
        std::cout << "\nCorrectness: skipped by check=" << check_mode << "\n";
        return 0;
    }

    std::cout << "\nCorrectness:\n";
    print_float_check_line("stage8c1_final_h_bf16_vs_py", compare_f32_to_f32(final_h_bf16.data(), ref_final_h.data(), kFinalHiddenElements));
    if (f32_available) {
        print_float_check_line("stage8c1_final_h_f32_vs_py", compare_f32_to_f32(final_h_f32.data(), ref_final_h.data(), kFinalHiddenElements));
        print_float_check_line("stage8c1_bf16_vs_f32", compare_f32_to_f32(final_h_bf16.data(), final_h_f32.data(), kFinalHiddenElements));
        print_float_check_line("stage8c1_final_mod_bf16_vs_f32", compare_f32_to_f32(final_mod_bf16.data(), final_mod_f32.data(), kFinalModElements));
    }

    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "stage8a") {
            return run_stage8a(argc, argv);
        }
        if (argc > 1 && (std::string(argv[1]) == "stage8c1" || std::string(argv[1]) == "stage8-c1")) {
            return run_stage8c1(argc, argv);
        }
        usage(argv[0]);
        return 1;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}
