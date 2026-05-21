#include "fuxi_nova/activation.h"
#include "fuxi_nova/attention_ops.h"
#include "fuxi_nova/block_ops.h"
#include "fuxi_nova/channel_mapping.h"
#include "fuxi_nova/conditioning.h"
#include "fuxi_nova/layout_ops.h"
#include "fuxi_nova/patch_embed.h"
#include "fuxi_nova/static_config.h"
#include "fuxi_nova/thread_team.h"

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
#include "fuxi_nova/model_sme.h"
#endif

#include <algorithm>
#include <array>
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
constexpr int kInputChannels = fuxi_nova::StaticConfig::kInputChannels;
constexpr int kOutputChannels = fuxi_nova::StaticConfig::kOutputChannels;
constexpr int kDidaChannels = fuxi_nova::StaticConfig::kDidaChannels;
constexpr int kConstChannels = fuxi_nova::StaticConfig::kConstChannels;
constexpr int kImageH = fuxi_nova::StaticConfig::kImageH;
constexpr int kImageW = fuxi_nova::StaticConfig::kImageW;
constexpr int kPatch = fuxi_nova::StaticConfig::kPatch;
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
constexpr int kSwinBlocks = 30;
constexpr int kUpperChannels = 65;
constexpr int kLowerChannels = 20;
constexpr int kDeconvKernel = 12;
constexpr int kDeconvPad = 1;
constexpr int kDeconvStride = 9;
constexpr int kPostprocessTileTokens = 32;
constexpr int kSoftmaxDiagRowStride = 16;
constexpr int kSoftmaxDiagColStride = 16;
constexpr float kAttentionScale = 1.0f / 8.0f;
constexpr float kRopeScale = 6.25f;
constexpr float kRopeTheta = 10000.0f;
constexpr int kEmbedFreq = 32;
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

struct SoftmaxDiagStats {
    std::uint64_t sampled = 0;
    std::uint64_t lt_neg20 = 0;
    std::uint64_t lt_neg40 = 0;
    std::uint64_t lt_neg80 = 0;
    std::uint64_t lt_neg100 = 0;
    std::uint64_t lt_neg700 = 0;
    std::uint64_t masked_skipped = 0;
    double min_arg = std::numeric_limits<double>::infinity();
    double max_arg = -std::numeric_limits<double>::infinity();
};

struct AttentionWorkerTimings {
    double input_pack_ms = 0.0;
    double qk_ms = 0.0;
    double softmax_ms = 0.0;
    double p_pack_ms = 0.0;
    double pv_ms = 0.0;
    int slices = 0;
    int masked_slices = 0;
    SoftmaxDiagStats softmax_diag;
};

struct AttentionTimings {
    double input_pack_thread_avg_ms = 0.0;
    double qk_thread_avg_ms = 0.0;
    double softmax_thread_avg_ms = 0.0;
    double softmax_thread_min_ms = 0.0;
    double softmax_thread_max_ms = 0.0;
    double p_pack_thread_avg_ms = 0.0;
    double pv_thread_avg_ms = 0.0;
    double worker_thread_avg_total_ms = 0.0;
    double wall_ms = 0.0;
    int masked_slices = 0;
    SoftmaxDiagStats softmax_diag;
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

enum class ModulationSource {
    PyDump,
    NovaAdaln,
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

using ThreadTeam = fuxi_nova::ThreadTeam;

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
    return fuxi_nova::attention_fused_index(window, token, qkv_offset, head, dim);
}

std::size_t packed_index(int window, int head, int token, int dim) {
    return fuxi_nova::attention_packed_index(window, head, token, dim);
}

std::size_t scratch_index(int head, int token_in_tile, int dim) {
    return fuxi_nova::attention_rope_scratch_index(head, token_in_tile, dim);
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

template <typename T>
void write_binary_exact(const std::filesystem::path& path, const T* data, std::size_t count) {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("failed to open output file " + path.string());
    }
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
    if (!out) {
        throw std::runtime_error("failed to write output file " + path.string());
    }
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

std::filesystem::path dump_embed_path(const std::filesystem::path& dump_root) {
    return dump_root / "020_embed_f32_Embed_1x1536.bin";
}

std::filesystem::path dump_h0_path(const std::filesystem::path& dump_root) {
    return dump_root / "030_h0_f32_HiddenTokenMajor_80000x1536.bin";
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

std::filesystem::path dump_stage9a_input_path(const std::filesystem::path& dump_root) {
    return dump_root / "001_decoder_input_reset_f32_InputNTCHW_1x1x85x1801x3600.bin";
}

std::filesystem::path dump_stage9a_const_path(const std::filesystem::path& dump_root) {
    return dump_root / "002_const_f32_ConstNCHW_1x6x1801x3600.bin";
}

std::filesystem::path dump_stage9a_h_start_path(const std::filesystem::path& dump_root) {
    return dump_root / "040_h_start_f32_HiddenTokenMajor_80000x1536.bin";
}

std::filesystem::path dump_stage9b_pred_output_path(const std::filesystem::path& dump_root) {
    return dump_root / "600_pred_output_f32_OutputNCHW_1x85x1801x3600.bin";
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

std::vector<std::uint16_t> load_adaln_weight(
    const std::filesystem::path& weight_root,
    int block) {
    return load_bf16_weight(
        weight_root,
        adaln_weight_filename(block),
        static_cast<std::size_t>(4) * kHidden * kHidden);
}

std::vector<std::uint16_t> load_adaln_bias(
    const std::filesystem::path& weight_root,
    int block) {
    return load_bf16_weight(
        weight_root,
        adaln_bias_filename(block),
        static_cast<std::size_t>(4) * kHidden);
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

std::vector<float> load_f32_weight_required(
    const std::filesystem::path& weight_root,
    const std::string& filename,
    std::size_t expected_count) {
    const std::filesystem::path nested = weight_root / "weights_f32" / filename;
    if (std::filesystem::exists(nested)) {
        return read_binary_exact<float>(nested, expected_count);
    }
    const std::filesystem::path direct = weight_root / filename;
    if (std::filesystem::exists(direct)) {
        return read_binary_exact<float>(direct, expected_count);
    }
    throw std::runtime_error("missing f32 weight file: " + nested.string() + " or " + direct.string());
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

struct TimestepEmbedWeights {
    std::vector<float> w0;
    std::vector<float> b0;
    std::vector<float> w2;
    std::vector<float> b2;
    bool periodic = false;

    fuxi_nova::TimestepEmbedLayerWeights view() const {
        return fuxi_nova::TimestepEmbedLayerWeights{
            w0.data(),
            b0.data(),
            w2.data(),
            b2.data(),
            periodic,
        };
    }
};

std::string timestep_embed_filename(const std::string& name, int mlp_index, const char* kind) {
    return "decoder_" + name + "_embed_mlp_" + std::to_string(mlp_index) + "_" + kind + ".bin";
}

TimestepEmbedWeights load_timestep_embed_weights(
    const std::filesystem::path& weight_root,
    const std::string& name,
    bool periodic) {
    TimestepEmbedWeights weights;
    weights.w0 = load_f32_weight_required(
        weight_root,
        timestep_embed_filename(name, 0, "weight"),
        static_cast<std::size_t>(kHidden) * kEmbedFreq);
    weights.b0 = load_f32_weight_required(
        weight_root,
        timestep_embed_filename(name, 0, "bias"),
        kHidden);
    weights.w2 = load_f32_weight_required(
        weight_root,
        timestep_embed_filename(name, 2, "weight"),
        static_cast<std::size_t>(kHidden) * kHidden);
    weights.b2 = load_f32_weight_required(
        weight_root,
        timestep_embed_filename(name, 2, "bias"),
        kHidden);
    weights.periodic = periodic;
    return weights;
}

double generate_timestep_embed(
    double hour,
    double doy,
    double step,
    const TimestepEmbedWeights& step_weights,
    const TimestepEmbedWeights& hour_weights,
    const TimestepEmbedWeights& doy_weights,
    std::vector<float>& embed,
    ThreadTeam& team) {
    std::vector<float> hidden0(kHidden);
    std::vector<float> activated(kHidden);
    std::vector<float> layer_out(kHidden);
    embed.resize(kHidden);
    return fuxi_nova::generate_timestep_embed(
        fuxi_nova::Timestamp{
            static_cast<float>(hour),
            static_cast<float>(doy),
            static_cast<float>(step),
        },
        fuxi_nova::TimestepEmbedWeights{
            step_weights.view(),
            hour_weights.view(),
            doy_weights.view(),
        },
        fuxi_nova::TimestepEmbedWorkspace{
            hidden0.data(),
            activated.data(),
            layer_out.data(),
        },
        embed.data(),
        team);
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
    fuxi_nova::direct_rope_pack_from_fused_scalar_range(
        fuxi_nova::RopePackArgs{
            fused,
            fuxi_nova::PackedQkvView{
                q_packed,
                k_packed,
                v_packed,
                kWindowsTotal,
            },
            cos_values,
            sin_values,
            fuxi_nova::RopePackScratchView{
                scratch.q.data(),
                scratch.k.data(),
                scratch.v.data(),
            },
        },
        window_begin,
        window_end);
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
    mask.resize(static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens);
    fuxi_nova::build_shifted_last_row_mask(mask.data(), mask.size());
}

int count_nonzero_mask(const std::vector<float>& mask) {
    return fuxi_nova::count_nonzero_values(mask.data(), mask.size());
}

bool is_last_latitude_window(int window) {
    return fuxi_nova::is_last_latitude_window(window);
}

int count_masked_windows(int windows) {
    return fuxi_nova::count_masked_windows(windows);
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
    if ((row % kSoftmaxDiagRowStride) != 0 || (col % kSoftmaxDiagColStride) != 0) {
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

void softmax_valid_bf16_nomask(
    const std::uint16_t* logits,
    std::uint16_t* probs,
    float* scratch,
    SoftmaxDiagStats* diag) {
    for (int row = 0; row < kValidTokens; ++row) {
        const std::uint16_t* src = logits + static_cast<std::size_t>(row) * kPaddedTokens;
        std::uint16_t* dst = probs + static_cast<std::size_t>(row) * kPaddedTokens;

        double row_max = -std::numeric_limits<double>::infinity();
        for (int col = 0; col < kValidTokens; ++col) {
            row_max = std::max(row_max, static_cast<double>(bf16_to_f32(src[col])) * kAttentionScale);
        }

        double row_sum = 0.0;
        const bool diag_row = diag != nullptr && (row % kSoftmaxDiagRowStride) == 0;
        if (diag_row) {
            for (int col = 0; col < kValidTokens; ++col) {
                const double arg = static_cast<double>(bf16_to_f32(src[col])) * kAttentionScale - row_max;
                const double value = std::exp(arg);
                record_softmax_arg_sample(diag, row, col, arg);
                scratch[col] = static_cast<float>(value);
                row_sum += value;
            }
        } else {
            for (int col = 0; col < kValidTokens; ++col) {
                const double arg = static_cast<double>(bf16_to_f32(src[col])) * kAttentionScale - row_max;
                const double value = std::exp(arg);
                scratch[col] = static_cast<float>(value);
                row_sum += value;
            }
        }

        const double inv_sum = 1.0 / row_sum;
        for (int col = 0; col < kValidTokens; ++col) {
            dst[col] = f32_to_bf16(static_cast<float>(static_cast<double>(scratch[col]) * inv_sum));
        }
    }
}

void softmax_valid_bf16_shifted_last_row_mask(
    const std::uint16_t* logits,
    std::uint16_t* probs,
    float* scratch,
    SoftmaxDiagStats* diag) {
    const int split_row = fuxi_nova::StaticConfig::kWindowH - fuxi_nova::StaticConfig::kWindowH / 2;
    const int split_token = split_row * fuxi_nova::StaticConfig::kWindowW;
    const std::uint16_t zero = f32_to_bf16(0.0f);

    for (int row = 0; row < kValidTokens; ++row) {
        const std::uint16_t* src = logits + static_cast<std::size_t>(row) * kPaddedTokens;
        std::uint16_t* dst = probs + static_cast<std::size_t>(row) * kPaddedTokens;
        const bool upper_region = (row / fuxi_nova::StaticConfig::kWindowW) < split_row;
        const int col_begin = upper_region ? 0 : split_token;
        const int col_end = upper_region ? split_token : kValidTokens;
        if (diag != nullptr) {
            diag->masked_skipped += static_cast<std::uint64_t>(kValidTokens - (col_end - col_begin));
        }

        if (col_begin > 0) {
            std::fill(dst, dst + col_begin, zero);
        }
        if (col_end < kValidTokens) {
            std::fill(dst + col_end, dst + kValidTokens, zero);
        }

        double row_max = -std::numeric_limits<double>::infinity();
        for (int col = col_begin; col < col_end; ++col) {
            row_max = std::max(row_max, static_cast<double>(bf16_to_f32(src[col])) * kAttentionScale);
        }

        double row_sum = 0.0;
        const bool diag_row = diag != nullptr && (row % kSoftmaxDiagRowStride) == 0;
        if (diag_row) {
            for (int col = col_begin; col < col_end; ++col) {
                const double arg = static_cast<double>(bf16_to_f32(src[col])) * kAttentionScale - row_max;
                const double value = std::exp(arg);
                record_softmax_arg_sample(diag, row, col, arg);
                scratch[col] = static_cast<float>(value);
                row_sum += value;
            }
        } else {
            for (int col = col_begin; col < col_end; ++col) {
                const double arg = static_cast<double>(bf16_to_f32(src[col])) * kAttentionScale - row_max;
                const double value = std::exp(arg);
                scratch[col] = static_cast<float>(value);
                row_sum += value;
            }
        }

        const double inv_sum = 1.0 / row_sum;
        for (int col = col_begin; col < col_end; ++col) {
            dst[col] = f32_to_bf16(static_cast<float>(static_cast<double>(scratch[col]) * inv_sum));
        }
    }
}

void softmax_valid_bf16(
    const std::uint16_t* logits,
    const float* mask,
    std::uint16_t* probs,
    float* scratch,
    SoftmaxDiagStats* diag = nullptr) {
    if (mask == nullptr) {
        softmax_valid_bf16_nomask(logits, probs, scratch, diag);
        return;
    }

    // The only runtime mask in the current Swin path is the odd-block last-latitude-row
    // mask. Treat it structurally as -inf and skip masked columns instead of computing
    // exp(-100), which can create very slow FP32 subnormal intermediates.
    softmax_valid_bf16_shifted_last_row_mask(logits, probs, scratch, diag);
}

#if FUXI_NOVA_ENABLE_SME
void copy_production_softmax_diag(
    SoftmaxDiagStats& dst,
    const fuxi_nova::model::sme::SoftmaxDiagStats& src) {
    dst.sampled = src.sampled;
    dst.lt_neg20 = src.lt_neg20;
    dst.lt_neg40 = src.lt_neg40;
    dst.lt_neg80 = src.lt_neg80;
    dst.lt_neg100 = src.lt_neg100;
    dst.lt_neg700 = src.lt_neg700;
    dst.masked_skipped = src.masked_skipped;
    dst.min_arg = src.min_arg;
    dst.max_arg = src.max_arg;
}

AttentionTimings to_bench_attention_timings(
    const fuxi_nova::model::sme::AttentionCoreSmeTimings& production_timings) {
    AttentionTimings out;
    out.input_pack_thread_avg_ms = production_timings.input_pack_thread_avg_ms;
    out.qk_thread_avg_ms = production_timings.qk_thread_avg_ms;
    out.softmax_thread_avg_ms = production_timings.softmax_thread_avg_ms;
    out.softmax_thread_min_ms = production_timings.softmax_thread_min_ms;
    out.softmax_thread_max_ms = production_timings.softmax_thread_max_ms;
    out.p_pack_thread_avg_ms = production_timings.p_pack_thread_avg_ms;
    out.pv_thread_avg_ms = production_timings.pv_thread_avg_ms;
    out.worker_thread_avg_total_ms = production_timings.worker_thread_avg_total_ms;
    out.wall_ms = production_timings.wall_ms;
    out.masked_slices = production_timings.masked_slices;
    copy_production_softmax_diag(out.softmax_diag, production_timings.softmax_diag);
    return out;
}

PipelineTimings to_bench_pipeline_timings(
    const fuxi_nova::model::sme::AttentionPipelineSmeTimings& production_timings) {
    PipelineTimings out;
    out.projection_pack_only_ms = production_timings.projection_pack_only_ms;
    out.projection_ms = production_timings.projection_ms;
    out.rope_pack_ms = production_timings.rope_pack_ms;
    out.attention = to_bench_attention_timings(production_timings.attention);
    out.wo.input_layout_ms = production_timings.wo.input_layout_ms;
    out.wo.projection_ms = production_timings.wo.projection_ms;
    out.wo.total_ms = production_timings.wo.total_ms;
    out.total_ms = production_timings.total_ms;
    return out;
}

FfnTimings to_bench_ffn_timings(
    const fuxi_nova::model::sme::FfnSmeTimings& production_timings) {
    FfnTimings out;
    out.w1_ms = production_timings.w1_ms;
    out.w3_ms = production_timings.w3_ms;
    out.gate_ms = production_timings.gate_ms;
    out.w2_ms = production_timings.w2_ms;
    out.total_ms = production_timings.total_ms;
    return out;
}

BlockTimings to_bench_block_timings(
    const fuxi_nova::model::sme::SwinBlockSmeTimings& production_timings) {
    BlockTimings out;
    out.norm1_ms = production_timings.norm1_ms;
    out.token_to_windows_ms = production_timings.shift_to_attention_ms;
    out.attention = to_bench_pipeline_timings(production_timings.attention);
    out.windows_to_token_ms = production_timings.unshift_from_attention_ms;
    out.residual1_ms = production_timings.residual1_ms;
    out.norm2_ms = production_timings.norm2_ms;
    out.ffn = to_bench_ffn_timings(production_timings.ffn);
    out.residual2_ms = production_timings.residual2_ms;
    out.total_ms = production_timings.total_ms;
    return out;
}

void print_swin_block_chain_progress(
    int block,
    bool shifted,
    const fuxi_nova::model::sme::SwinBlockSmeTimings* timing,
    const void* user) {
    const char* prefix = static_cast<const char*>(user);
    if (timing == nullptr) {
        std::cout << "  " << prefix << "_progress run_block_begin block="
                  << std::setw(2) << std::setfill('0') << block << std::setfill(' ')
                  << " shifted=" << (shifted ? "yes" : "no") << "\n";
        return;
    }
    std::cout << "  " << prefix << "_progress run_block_done  block="
              << std::setw(2) << std::setfill('0') << block << std::setfill(' ')
              << " wall_ms=" << std::fixed << std::setprecision(3)
              << timing->total_ms
              << " attn_ms=" << timing->attention.total_ms
              << " ffn_ms=" << timing->ffn.total_ms
              << "\n";
}

AttentionTimings run_attention_core_sme(
    const PackedQkv& qkv,
    std::vector<std::uint16_t>& output,
    const float* shifted_last_row_mask,
    bool odd_last_row_mask,
    int windows,
    ThreadTeam& team,
    std::vector<AttentionScratch>& scratch_by_thread) {
    std::vector<fuxi_nova::model::sme::AttentionCoreScratchView> scratch_views(
        static_cast<std::size_t>(team.size()));
    for (int tid = 0; tid < team.size(); ++tid) {
        AttentionScratch& scratch = scratch_by_thread[static_cast<std::size_t>(tid)];
        scratch_views[static_cast<std::size_t>(tid)] =
            fuxi_nova::model::sme::AttentionCoreScratchView{
                scratch.q_packed.data(),
                scratch.kt_rowmajor.data(),
                scratch.kt_packed.data(),
                scratch.v_packed.data(),
                scratch.s.data(),
                scratch.p.data(),
                scratch.p_packed.data(),
                scratch.softmax_scratch.data(),
            };
    }

    const fuxi_nova::model::sme::AttentionCoreSmeTimings production_timings =
        fuxi_nova::model::sme::run_attention_core(
            fuxi_nova::model::sme::AttentionCoreSmeArgs{
                qkv.q.data(),
                qkv.k.data(),
                qkv.v.data(),
                output.data(),
                shifted_last_row_mask,
                odd_last_row_mask,
                windows,
            },
            team,
            scratch_views.data());

    return to_bench_attention_timings(production_timings);
}

double run_output_packed_to_wo_input(
    const std::vector<std::uint16_t>& output_packed,
    std::vector<std::uint16_t>& wo_input,
    int windows,
    ThreadTeam& team) {
    return fuxi_nova::output_packed_to_wo_input_bf16(
        fuxi_nova::OutputPackedToWoInputArgs{
            output_packed.data(),
            wo_input.data(),
            windows,
        },
        team);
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
    if (post_kernel == PostprocessKernel::Scalar) {
        std::vector<fuxi_nova::model::sme::AttentionPipelineScratchView> scratch_views(
            static_cast<std::size_t>(team.size()));
        for (int tid = 0; tid < team.size(); ++tid) {
            PostprocessScratch& post = post_scratch[static_cast<std::size_t>(tid)];
            AttentionScratch& attention = attention_scratch[static_cast<std::size_t>(tid)];
            scratch_views[static_cast<std::size_t>(tid)] =
                fuxi_nova::model::sme::AttentionPipelineScratchView{
                    fuxi_nova::RopePackScratchView{
                        post.q.data(),
                        post.k.data(),
                        post.v.data(),
                    },
                    fuxi_nova::model::sme::AttentionCoreScratchView{
                        attention.q_packed.data(),
                        attention.kt_rowmajor.data(),
                        attention.kt_packed.data(),
                        attention.v_packed.data(),
                        attention.s.data(),
                        attention.p.data(),
                        attention.p_packed.data(),
                        attention.softmax_scratch.data(),
                    },
                };
        }

        PipelineTimings total;
        for (int i = 0; i < repeat; ++i) {
            const fuxi_nova::model::sme::AttentionPipelineSmeTimings production_timings =
                fuxi_nova::model::sme::run_attention_pipeline_window_major(
                    fuxi_nova::model::sme::AttentionPipelineSmeArgs{
                        hidden.data(),
                        weight_packed.data(),
                        fused.data(),
                        fuxi_nova::PackedQkvView{
                            packed.q.data(),
                            packed.k.data(),
                            packed.v.data(),
                            windows,
                        },
                        output.data(),
                        enable_wo ? wo_weight_packed.data() : nullptr,
                        enable_wo ? wo_input.data() : nullptr,
                        enable_wo ? wo_output.data() : nullptr,
                        enable_wo,
                        cos_values.data(),
                        sin_values.data(),
                        shifted_last_row_mask.data(),
                        odd_last_row_mask,
                        m,
                        windows,
                        m_block,
                        true,
                    },
                    team,
                    projection_scratch.ptrs.data(),
                    scratch_views.data());
            const PipelineTimings current = to_bench_pipeline_timings(production_timings);
            total.projection_pack_only_ms += current.projection_pack_only_ms;
            total.projection_ms += current.projection_ms;
            total.rope_pack_ms += current.rope_pack_ms;
            total.attention.input_pack_thread_avg_ms += current.attention.input_pack_thread_avg_ms;
            total.attention.qk_thread_avg_ms += current.attention.qk_thread_avg_ms;
            total.attention.softmax_thread_avg_ms += current.attention.softmax_thread_avg_ms;
            total.attention.softmax_thread_min_ms += current.attention.softmax_thread_min_ms;
            total.attention.softmax_thread_max_ms += current.attention.softmax_thread_max_ms;
            total.attention.p_pack_thread_avg_ms += current.attention.p_pack_thread_avg_ms;
            total.attention.pv_thread_avg_ms += current.attention.pv_thread_avg_ms;
            total.attention.worker_thread_avg_total_ms +=
                current.attention.worker_thread_avg_total_ms;
            total.attention.wall_ms += current.attention.wall_ms;
            total.attention.masked_slices += current.attention.masked_slices;
            merge_softmax_diag(total.attention.softmax_diag, current.attention.softmax_diag);
            total.wo.input_layout_ms += current.wo.input_layout_ms;
            total.wo.projection_ms += current.wo.projection_ms;
            total.wo.total_ms += current.wo.total_ms;
            total.total_ms += current.total_ms;
        }

        const double inv = 1.0 / static_cast<double>(repeat);
        total.projection_pack_only_ms *= inv;
        total.projection_ms *= inv;
        total.rope_pack_ms *= inv;
        total.attention.input_pack_thread_avg_ms *= inv;
        total.attention.qk_thread_avg_ms *= inv;
        total.attention.softmax_thread_avg_ms *= inv;
        total.attention.softmax_thread_min_ms *= inv;
        total.attention.softmax_thread_max_ms *= inv;
        total.attention.p_pack_thread_avg_ms *= inv;
        total.attention.pv_thread_avg_ms *= inv;
        total.attention.worker_thread_avg_total_ms *= inv;
        total.attention.wall_ms *= inv;
        total.attention.masked_slices =
            static_cast<int>(std::llround(static_cast<double>(total.attention.masked_slices) * inv));
        total.wo.input_layout_ms *= inv;
        total.wo.projection_ms *= inv;
        total.wo.total_ms *= inv;
        total.total_ms *= inv;
        return total;
    }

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
        total.attention.softmax_thread_min_ms += attention.softmax_thread_min_ms;
        total.attention.softmax_thread_max_ms += attention.softmax_thread_max_ms;
        total.attention.p_pack_thread_avg_ms += attention.p_pack_thread_avg_ms;
        total.attention.pv_thread_avg_ms += attention.pv_thread_avg_ms;
        total.attention.worker_thread_avg_total_ms += attention.worker_thread_avg_total_ms;
        total.attention.wall_ms += attention.wall_ms;
        total.attention.masked_slices += attention.masked_slices;
        merge_softmax_diag(total.attention.softmax_diag, attention.softmax_diag);
        total.total_ms += elapsed_ms(total_begin, total_end);
    }

    const double inv = 1.0 / static_cast<double>(repeat);
    total.projection_pack_only_ms *= inv;
    total.projection_ms *= inv;
    total.rope_pack_ms *= inv;
    total.attention.input_pack_thread_avg_ms *= inv;
    total.attention.qk_thread_avg_ms *= inv;
    total.attention.softmax_thread_avg_ms *= inv;
    total.attention.softmax_thread_min_ms *= inv;
    total.attention.softmax_thread_max_ms *= inv;
    total.attention.p_pack_thread_avg_ms *= inv;
    total.attention.pv_thread_avg_ms *= inv;
    total.attention.worker_thread_avg_total_ms *= inv;
    total.attention.wall_ms *= inv;
    total.attention.masked_slices =
        static_cast<int>(std::llround(static_cast<double>(total.attention.masked_slices) * inv));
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
    return fuxi_nova::run_rmsnorm_scale_bf16(
        fuxi_nova::RmsNormScaleArgs{
            input.data(),
            norm_weight.data(),
            scale,
            output.data(),
            kTokens,
            kHidden,
        },
        team);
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

template <typename T>
double run_token_major_to_window_major_adapter(
    const std::vector<T>& token_major,
    std::vector<T>& window_major,
    ThreadTeam& team) {
    return fuxi_nova::hidden_token_major_to_window_major_bytes(
        token_major.data(),
        window_major.data(),
        sizeof(T),
        team);
}

template <typename T>
double run_window_major_to_token_major_adapter(
    const std::vector<T>& window_major,
    std::vector<T>& token_major,
    ThreadTeam& team) {
    return fuxi_nova::hidden_window_major_to_token_major_bytes(
        window_major.data(),
        token_major.data(),
        sizeof(T),
        team);
}

double run_window_major_to_shifted_window_major(
    const std::vector<std::uint16_t>& canonical,
    std::vector<std::uint16_t>& shifted_windows,
    ThreadTeam& team) {
    return fuxi_nova::hidden_window_major_to_shifted_window_major_bf16(
        canonical.data(),
        shifted_windows.data(),
        team);
}

double run_shifted_window_major_to_window_major(
    const std::vector<std::uint16_t>& shifted_windows,
    std::vector<std::uint16_t>& canonical,
    ThreadTeam& team) {
    return fuxi_nova::hidden_shifted_window_major_to_window_major_bf16(
        shifted_windows.data(),
        canonical.data(),
        team);
}

double run_residual_gate(
    const std::vector<std::uint16_t>& residual,
    const std::vector<std::uint16_t>& branch,
    const float* gate,
    std::vector<std::uint16_t>& output,
    ThreadTeam& team) {
    return fuxi_nova::run_residual_gate_bf16(
        fuxi_nova::ResidualGateArgs{
            residual.data(),
            branch.data(),
            gate,
            output.data(),
            kTokens,
            kHidden,
        },
        team);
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
    const fuxi_nova::model::sme::FfnSmeTimings production_timings =
        fuxi_nova::model::sme::run_ffn_token_flow(
            fuxi_nova::model::sme::FfnSmeArgs{
                input.data(),
                w1_packed.data(),
                w3_packed.data(),
                w2_packed.data(),
                w1_gate.data(),
                w3_out.data(),
                output.data(),
                kTokens,
                m_block,
                kHidden,
                kFfnHidden,
            },
            team,
            scratch.ptrs.data());

    return to_bench_ffn_timings(production_timings);
}

void accumulate_pipeline(BlockTimings& total, const PipelineTimings& value) {
    total.attention.projection_pack_only_ms += value.projection_pack_only_ms;
    total.attention.projection_ms += value.projection_ms;
    total.attention.rope_pack_ms += value.rope_pack_ms;
    total.attention.attention.input_pack_thread_avg_ms += value.attention.input_pack_thread_avg_ms;
    total.attention.attention.qk_thread_avg_ms += value.attention.qk_thread_avg_ms;
    total.attention.attention.softmax_thread_avg_ms += value.attention.softmax_thread_avg_ms;
    total.attention.attention.softmax_thread_min_ms += value.attention.softmax_thread_min_ms;
    total.attention.attention.softmax_thread_max_ms += value.attention.softmax_thread_max_ms;
    total.attention.attention.p_pack_thread_avg_ms += value.attention.p_pack_thread_avg_ms;
    total.attention.attention.pv_thread_avg_ms += value.attention.pv_thread_avg_ms;
    total.attention.attention.worker_thread_avg_total_ms += value.attention.worker_thread_avg_total_ms;
    total.attention.attention.wall_ms += value.attention.wall_ms;
    total.attention.attention.masked_slices += value.attention.masked_slices;
    merge_softmax_diag(total.attention.attention.softmax_diag, value.attention.softmax_diag);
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
    value.attention.softmax_thread_min_ms *= factor;
    value.attention.softmax_thread_max_ms *= factor;
    value.attention.p_pack_thread_avg_ms *= factor;
    value.attention.pv_thread_avg_ms *= factor;
    value.attention.worker_thread_avg_total_ms *= factor;
    value.attention.wall_ms *= factor;
    value.attention.masked_slices =
        static_cast<int>(std::llround(static_cast<double>(value.attention.masked_slices) * factor));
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

void accumulate_block_timing(BlockTimings& total, const BlockTimings& value) {
    total.norm1_ms += value.norm1_ms;
    total.token_to_windows_ms += value.token_to_windows_ms;
    accumulate_pipeline(total, value.attention);
    total.windows_to_token_ms += value.windows_to_token_ms;
    total.residual1_ms += value.residual1_ms;
    total.norm2_ms += value.norm2_ms;
    accumulate_ffn(total.ffn, value.ffn);
    total.residual2_ms += value.residual2_ms;
    total.total_ms += value.total_ms;
}

void scale_block_timing(BlockTimings& value, double factor) {
    value.norm1_ms *= factor;
    value.token_to_windows_ms *= factor;
    scale_pipeline(value.attention, factor);
    value.windows_to_token_ms *= factor;
    value.residual1_ms *= factor;
    value.norm2_ms *= factor;
    scale_ffn(value.ffn, factor);
    value.residual2_ms *= factor;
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

BlockTimings run_sme_block_flow_window_major(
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
    std::vector<std::uint16_t>& shifted_attn_input,
    std::vector<std::uint16_t>& fused,
    PackedQkv& packed,
    std::vector<std::uint16_t>& attn_packed_output,
    std::vector<std::uint16_t>& wo_input,
    std::vector<std::uint16_t>& attn_windows_output,
    std::vector<std::uint16_t>& attn_canonical_output,
    std::vector<std::uint16_t>& after_attn,
    std::vector<std::uint16_t>& norm2_out,
    std::vector<std::uint16_t>& w1_gate,
    std::vector<std::uint16_t>& w3_out,
    std::vector<std::uint16_t>& ffn_output,
    std::vector<std::uint16_t>& block_output) {
    if (post_kernel == PostprocessKernel::Scalar) {
        std::vector<fuxi_nova::model::sme::AttentionPipelineScratchView> scratch_views(
            static_cast<std::size_t>(team.size()));
        for (int tid = 0; tid < team.size(); ++tid) {
            PostprocessScratch& post = post_scratch[static_cast<std::size_t>(tid)];
            AttentionScratch& attention = attention_scratch[static_cast<std::size_t>(tid)];
            scratch_views[static_cast<std::size_t>(tid)] =
                fuxi_nova::model::sme::AttentionPipelineScratchView{
                    fuxi_nova::RopePackScratchView{
                        post.q.data(),
                        post.k.data(),
                        post.v.data(),
                    },
                    fuxi_nova::model::sme::AttentionCoreScratchView{
                        attention.q_packed.data(),
                        attention.kt_rowmajor.data(),
                        attention.kt_packed.data(),
                        attention.v_packed.data(),
                        attention.s.data(),
                        attention.p.data(),
                        attention.p_packed.data(),
                        attention.softmax_scratch.data(),
                    },
                };
        }

        BlockTimings total;
        for (int i = 0; i < repeat; ++i) {
            const fuxi_nova::model::sme::SwinBlockSmeTimings production_timings =
                fuxi_nova::model::sme::run_swin_block_window_major(
                    fuxi_nova::model::sme::SwinBlockSmeArgs{
                        block_input.data(),
                        block_output.data(),
                        scale1,
                        gate1,
                        scale2,
                        gate2,
                        norm1_weight.data(),
                        norm2_weight.data(),
                        qkv_weight_packed.data(),
                        wo_weight_packed.data(),
                        w1_packed.data(),
                        w3_packed.data(),
                        w2_packed.data(),
                        cos_values.data(),
                        sin_values.data(),
                        shifted_last_row_mask.data(),
                        fuxi_nova::model::sme::SwinBlockWorkspaceView{
                            norm1_out.data(),
                            shifted_attn_input.data(),
                            fused.data(),
                            fuxi_nova::PackedQkvView{
                                packed.q.data(),
                                packed.k.data(),
                                packed.v.data(),
                                kWindowsTotal,
                            },
                            attn_packed_output.data(),
                            wo_input.data(),
                            attn_windows_output.data(),
                            attn_canonical_output.data(),
                            after_attn.data(),
                            norm2_out.data(),
                            w1_gate.data(),
                            w3_out.data(),
                            ffn_output.data(),
                        },
                        shifted,
                        kTokens,
                        kWindowsTotal,
                        m_block,
                        true,
                    },
                    team,
                    projection_scratch.ptrs.data(),
                    scratch_views.data());
            accumulate_block_timing(total, to_bench_block_timings(production_timings));
        }

        const double inv = 1.0 / static_cast<double>(repeat);
        scale_block_timing(total, inv);
        return total;
    }

    BlockTimings total;
    const int m = kTokens;
    for (int i = 0; i < repeat; ++i) {
        const auto total_begin = Clock::now();
        total.norm1_ms += run_rmsnorm_scale(block_input, norm1_weight, scale1, norm1_out, team);

        const std::vector<std::uint16_t>* attention_input = &norm1_out;
        if (shifted) {
            total.token_to_windows_ms +=
                run_window_major_to_shifted_window_major(norm1_out, shifted_attn_input, team);
            attention_input = &shifted_attn_input;
        }

        const PipelineTimings attention = run_sme_full_flow(
            m,
            m_block,
            *attention_input,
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

        const std::vector<std::uint16_t>* attn_branch = &attn_windows_output;
        if (shifted) {
            total.windows_to_token_ms +=
                run_shifted_window_major_to_window_major(attn_windows_output, attn_canonical_output, team);
            attn_branch = &attn_canonical_output;
        }

        total.residual1_ms += run_residual_gate(block_input, *attn_branch, gate1, after_attn, team);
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

void compute_silu_embed(
    const std::vector<float>& embed,
    std::vector<float>& silu_embed,
    ThreadTeam& team) {
    silu_embed.resize(embed.size());
    fuxi_nova::compute_silu_embed(
        embed.data(),
        static_cast<int>(embed.size()),
        silu_embed.data(),
        team);
}

void compute_adaln_modulation_bf16(
    const std::vector<float>& silu_embed,
    const std::vector<std::uint16_t>& weight,
    const std::vector<std::uint16_t>& bias,
    std::vector<float>& modulation,
    ThreadTeam& team) {
    constexpr int kRows = 4 * kHidden;
    modulation.resize(static_cast<std::size_t>(kRows));
    fuxi_nova::compute_adaln_modulation_bf16(
        silu_embed.data(),
        weight.data(),
        bias.data(),
        kRows,
        modulation.data(),
        team);
}

using FinalAdalnTimings = fuxi_nova::FinalAdalnTimings;

FinalAdalnTimings run_final_adaln_residual_bf16(
    const std::vector<float>& embed,
    const std::vector<std::uint16_t>& block29_token_major,
    const std::vector<std::uint16_t>& h0_token_major,
    const std::vector<std::uint16_t>& final_weight,
    const std::vector<std::uint16_t>& final_bias,
    std::vector<std::uint16_t>& final_h,
    std::vector<float>& final_modulation,
    ThreadTeam& team) {
    std::vector<float> silu_embed;
    final_h.resize(block29_token_major.size());
    final_modulation.resize(static_cast<std::size_t>(2) * kHidden);
    silu_embed.resize(kHidden);
    return fuxi_nova::run_final_adaln_residual_bf16(
        fuxi_nova::FinalAdalnResidualArgs{
            embed.data(),
            block29_token_major.data(),
            h0_token_major.data(),
            final_weight.data(),
            final_bias.data(),
            final_h.data(),
            final_modulation.data(),
            silu_embed.data(),
        },
        team);
}

struct Stage10ConvTimings {
    double im2col_ms = 0.0;
    double gemm_ms = 0.0;
    double bias_ms = 0.0;
    double layernorm_ms = 0.0;

    double total_ms() const {
        return im2col_ms + gemm_ms + bias_ms + layernorm_ms;
    }
};

struct Stage10DeconvTimings {
    double gemm_ms = 0.0;
    double scatter_ms = 0.0;

    double total_ms() const {
        return gemm_ms + scatter_ms;
    }
};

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

void run_stage10_sme_gemm(
    int m,
    int n,
    int k,
    int m_block,
    const std::uint16_t* a,
    int lda,
    const std::uint16_t* b_packed,
    std::uint16_t* c,
    int ldc,
    ThreadTeam& team,
    ProjectionScratch& scratch) {
#if FUXI_NOVA_ENABLE_SME
    const int m_blocks = m / m_block;
    team.run_indexed(m_blocks, [&](int tid, int block_begin, int block_end) {
        fuxi_nova::model::sme::gemm_4za_scratch_packed_b_range(
            block_begin * m_block,
            block_end * m_block,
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
    (void)a;
    (void)lda;
    (void)b_packed;
    (void)c;
    (void)ldc;
    (void)team;
    (void)scratch;
    throw std::runtime_error("SME is disabled");
#endif
}

double add_bias_bf16(
    const std::vector<std::uint16_t>& gemm,
    const std::vector<std::uint16_t>& bias,
    std::vector<std::uint16_t>& middle,
    int rows,
    int cols,
    ThreadTeam& team) {
    const auto begin = Clock::now();
    team.run(rows, [&](int row_begin, int row_end) {
        fuxi_nova::add_bias_bf16_range(
            gemm.data(),
            bias.data(),
            rows,
            cols,
            row_begin,
            row_end,
            middle.data());
    });
    return elapsed_ms(begin, Clock::now());
}

double layernorm_bf16(
    const std::vector<std::uint16_t>& input,
    const std::vector<float>& weight,
    std::vector<std::uint16_t>& output,
    int rows,
    int cols,
    ThreadTeam& team) {
    const auto begin = Clock::now();
    team.run(rows, [&](int row_begin, int row_end) {
        fuxi_nova::layernorm_bf16_range(
            input.data(),
            weight.data(),
            rows,
            cols,
            row_begin,
            row_end,
            output.data());
    });
    return elapsed_ms(begin, Clock::now());
}

double add_bf16_vectors(
    const std::vector<std::uint16_t>& a,
    const std::vector<std::uint16_t>& b,
    std::vector<std::uint16_t>& out,
    ThreadTeam& team) {
    const auto begin = Clock::now();
    const std::size_t count = a.size();
    const int chunks = std::max(1, team.size() * 16);
    team.run(chunks, [&](int chunk_begin, int chunk_end) {
        for (int chunk = chunk_begin; chunk < chunk_end; ++chunk) {
            const std::size_t start = (count * static_cast<std::size_t>(chunk)) / static_cast<std::size_t>(chunks);
            const std::size_t finish = (count * static_cast<std::size_t>(chunk + 1)) / static_cast<std::size_t>(chunks);
            for (std::size_t i = start; i < finish; ++i) {
                out[i] = f32_to_bf16(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
            }
        }
    });
    return elapsed_ms(begin, Clock::now());
}

Stage10ConvTimings run_stage10_conv_embed(
    const char* label,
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
    int m_block,
    ThreadTeam& team,
    ProjectionScratch& scratch) {
#if FUXI_NOVA_ENABLE_SME
    fuxi_nova::model::sme::ConvEmbedSmeArgs args;
    args.input = fuxi_nova::ConstF32NchwView{
        src,
        channels,
        kImageH,
        kImageW,
    };
    args.im2col_shape = fuxi_nova::PatchIm2ColShape{k_padded};
    args.weight_packed = weight_packed.data();
    args.bias = bias.data();
    args.norm_weight = norm_weight.data();
    args.im2col = im2col.data();
    args.gemm = gemm.data();
    args.middle = middle.data();
    args.output = out.data();
    args.m_block = m_block;
    args.hidden = kHidden;

    const fuxi_nova::model::sme::ConvEmbedSmeTimings production_timings =
        fuxi_nova::model::sme::run_conv_embed_from_nchw(
            args,
            team,
            scratch.ptrs.data());

    Stage10ConvTimings timings;
    timings.im2col_ms = production_timings.im2col_ms;
    timings.gemm_ms = production_timings.gemm_ms;
    timings.bias_ms = production_timings.bias_ms;
    timings.layernorm_ms = production_timings.layernorm_ms;

    std::cout << "  " << label << "_im2col              " << std::fixed << std::setprecision(6) << timings.im2col_ms << " ms\n";
    std::cout << "  " << label << "_gemm                " << timings.gemm_ms << " ms\n";
    std::cout << "  " << label << "_bias_bf16           " << timings.bias_ms << " ms\n";
    std::cout << "  " << label << "_layernorm           " << timings.layernorm_ms << " ms\n";
    std::cout << "  " << label << "_total               " << timings.total_ms() << " ms\n";
    return timings;
#else
    (void)label;
    (void)src;
    (void)channels;
    (void)k_padded;
    (void)weight_packed;
    (void)bias;
    (void)norm_weight;
    (void)im2col;
    (void)gemm;
    (void)middle;
    (void)out;
    (void)m_block;
    (void)team;
    (void)scratch;
    throw std::runtime_error("SME is disabled");
#endif
}

Stage10DeconvTimings run_stage10_deconv_head(
    const char* label,
    const std::vector<std::uint16_t>& hidden,
    const std::vector<std::uint16_t>& weight_packed,
    const std::vector<std::uint16_t>& bias,
    int out_ch,
    int channel_offset,
    std::vector<std::uint16_t>& gemm,
    std::vector<float>& output,
    int m_block,
    ThreadTeam& team,
    ProjectionScratch& scratch) {
#if FUXI_NOVA_ENABLE_SME
    fuxi_nova::model::sme::DeconvHeadSmeArgs args;
    args.hidden = hidden.data();
    args.weight_packed = weight_packed.data();
    args.bias = bias.data();
    args.gemm = gemm.data();
    args.output_fuxi85 = output.data();
    args.out_channels = out_ch;
    args.channel_offset = channel_offset;
    args.m_block = m_block;
    args.hidden_dim = kHidden;

    const fuxi_nova::model::sme::DeconvSmeTimings production_timings =
        fuxi_nova::model::sme::run_deconv_head_to_fuxi(
            args,
            team,
            scratch.ptrs.data());

    Stage10DeconvTimings timings;
    timings.gemm_ms = production_timings.gemm_ms;
    timings.scatter_ms = production_timings.scatter_ms;

    std::cout << "  " << label << "_gemm                " << std::fixed << std::setprecision(6) << timings.gemm_ms << " ms\n";
    std::cout << "  " << label << "_scatter_col2im      " << timings.scatter_ms << " ms\n";
    std::cout << "  " << label << "_total               " << timings.total_ms() << " ms\n";
    return timings;
#else
    (void)label;
    (void)hidden;
    (void)weight_packed;
    (void)bias;
    (void)out_ch;
    (void)channel_offset;
    (void)gemm;
    (void)output;
    (void)m_block;
    (void)team;
    (void)scratch;
    throw std::runtime_error("SME is disabled");
#endif
}

constexpr int kStage10BForcingChannels = 2;
constexpr int kStage10BSstChannel = fuxi_nova::ChannelMapping::kFuxiSst;
constexpr int kStage10BTcwChannel = fuxi_nova::ChannelMapping::kFuxiTcw;
constexpr int kStage10BWs10mChannel = fuxi_nova::ChannelMapping::kFuxiWs10m;
constexpr int kStage10BU10mChannel = fuxi_nova::ChannelMapping::kFuxiU10m;
constexpr int kStage10BV10mChannel = fuxi_nova::ChannelMapping::kFuxiV10m;
constexpr int kStage10BLogTpChannel = fuxi_nova::ChannelMapping::kFuxiTp;

// Fuxi_channel index -> DIDA_channel index. -1 means the channel is produced by forcing,
// derived locally, or intentionally left zero before reset_input().
constexpr auto kStage10BFuxiToDida = fuxi_nova::ChannelMapping::kFuxiToDida;

// DIDA_channel index -> Fuxi_channel index for degenerate_output().
constexpr auto kStage10BDidaToFuxi = fuxi_nova::ChannelMapping::kDidaToFuxi;

constexpr auto kStage10BZeroChannels = fuxi_nova::ChannelMapping::kZeroFuxiChannels;

bool stage10b_is_q_fuxi_channel(int channel) {
    return fuxi_nova::is_fuxi_q_channel(channel);
}

bool stage10b_is_q_dida_channel(int channel) {
    return fuxi_nova::is_dida_q_channel(channel);
}

bool stage10b_is_zero_channel(int channel) {
    return fuxi_nova::is_fuxi_zero_channel(channel);
}

std::filesystem::path stage10b_model_buffer_path(
    const std::filesystem::path& root,
    const std::string& filename) {
    const std::filesystem::path nested = root / filename;
    if (std::filesystem::exists(nested)) {
        return nested;
    }
    throw std::runtime_error("missing Stage10-B model buffer: " + nested.string());
}

std::filesystem::path dump_stage10b_dida_output_path(const std::filesystem::path& dump_root) {
    return dump_root / "700_dida_output_f32_DidaNCHW_1x70x1801x3600.bin";
}

double stage10b_generate_input_70_to_85(
    const std::vector<float>& dida_input,
    const std::vector<float>& forcing,
    std::vector<float>& fuxi_input,
    ThreadTeam& team) {
    const auto begin = Clock::now();
    const std::size_t plane = static_cast<std::size_t>(kImageH) * kImageW;
    fuxi_input.assign(static_cast<std::size_t>(kInputChannels) * plane, 0.0f);

    team.run(kInputChannels, [&](int channel_begin, int channel_end) {
        for (int fc = channel_begin; fc < channel_end; ++fc) {
            const int dc = kStage10BFuxiToDida[static_cast<std::size_t>(fc)];
            if (dc < 0) {
                continue;
            }
            const float scale = stage10b_is_q_fuxi_channel(fc) ? 1000.0f : 1.0f;
            const float* src = dida_input.data() + static_cast<std::size_t>(dc) * plane;
            float* dst = fuxi_input.data() + static_cast<std::size_t>(fc) * plane;
            for (std::size_t i = 0; i < plane; ++i) {
                dst[i] = src[i] * scale;
            }
        }
    });

    team.run(kStage10BForcingChannels, [&](int forcing_begin, int forcing_end) {
        for (int f = forcing_begin; f < forcing_end; ++f) {
            const int fc = (f == 0) ? kStage10BSstChannel : kStage10BTcwChannel;
            const float* src = forcing.data() + static_cast<std::size_t>(f) * plane;
            float* dst = fuxi_input.data() + static_cast<std::size_t>(fc) * plane;
            std::copy(src, src + plane, dst);
        }
    });

    const float* u10m = fuxi_input.data() + static_cast<std::size_t>(kStage10BU10mChannel) * plane;
    const float* v10m = fuxi_input.data() + static_cast<std::size_t>(kStage10BV10mChannel) * plane;
    float* ws10m = fuxi_input.data() + static_cast<std::size_t>(kStage10BWs10mChannel) * plane;
    const int chunks = std::max(1, team.size() * 16);
    team.run(chunks, [&](int chunk_begin, int chunk_end) {
        for (int chunk = chunk_begin; chunk < chunk_end; ++chunk) {
            const std::size_t start = (plane * static_cast<std::size_t>(chunk)) / static_cast<std::size_t>(chunks);
            const std::size_t finish = (plane * static_cast<std::size_t>(chunk + 1)) / static_cast<std::size_t>(chunks);
            for (std::size_t i = start; i < finish; ++i) {
                ws10m[i] = std::sqrt(u10m[i] * u10m[i] + v10m[i] * v10m[i]);
            }
        }
    });

    return elapsed_ms(begin, Clock::now());
}

double stage10b_normalize_inplace(
    std::vector<float>& fuxi_input,
    const std::vector<float>& mean,
    const std::vector<float>& stddev,
    ThreadTeam& team) {
    const auto begin = Clock::now();
    const std::size_t plane = static_cast<std::size_t>(kImageH) * kImageW;
    team.run(kInputChannels, [&](int channel_begin, int channel_end) {
        for (int c = channel_begin; c < channel_end; ++c) {
            float* values = fuxi_input.data() + static_cast<std::size_t>(c) * plane;
            const float m = mean[static_cast<std::size_t>(c)];
            const float inv_std = 1.0f / stddev[static_cast<std::size_t>(c)];
            if (c == kStage10BLogTpChannel) {
                for (std::size_t i = 0; i < plane; ++i) {
                    float x = std::max(values[i], 0.0f);
                    x = std::log1p(x);
                    x = std::max(0.0f, std::min(7.0f, x));
                    values[i] = (x - m) * inv_std;
                }
            } else {
                for (std::size_t i = 0; i < plane; ++i) {
                    values[i] = (values[i] - m) * inv_std;
                }
            }
        }
    });
    return elapsed_ms(begin, Clock::now());
}

double stage10b_reset_input_inplace(
    std::vector<float>& fuxi_input,
    const std::vector<std::uint8_t>& channel_mask,
    ThreadTeam& team) {
    const auto begin = Clock::now();
    const std::size_t plane = static_cast<std::size_t>(kImageH) * kImageW;
    team.run(kInputChannels, [&](int channel_begin, int channel_end) {
        for (int c = channel_begin; c < channel_end; ++c) {
            float* values = fuxi_input.data() + static_cast<std::size_t>(c) * plane;
            if (stage10b_is_zero_channel(c)) {
                std::fill(values, values + plane, 0.0f);
                continue;
            }
            const std::uint8_t* mask = channel_mask.data() + static_cast<std::size_t>(c) * plane;
            for (std::size_t i = 0; i < plane; ++i) {
                if (mask[i] == 0) {
                    values[i] = 0.0f;
                }
            }
        }
    });
    return elapsed_ms(begin, Clock::now());
}

double stage10b_sst_fix_inplace(
    std::vector<float>& pred_output,
    const std::vector<float>& decoder_input_reset,
    ThreadTeam& team) {
    const auto begin = Clock::now();
    const std::size_t plane = static_cast<std::size_t>(kImageH) * kImageW;
    const float* src = decoder_input_reset.data() + static_cast<std::size_t>(kStage10BSstChannel) * plane;
    float* dst = pred_output.data() + static_cast<std::size_t>(kStage10BSstChannel) * plane;
    const int chunks = std::max(1, team.size() * 16);
    team.run(chunks, [&](int chunk_begin, int chunk_end) {
        for (int chunk = chunk_begin; chunk < chunk_end; ++chunk) {
            const std::size_t start = (plane * static_cast<std::size_t>(chunk)) / static_cast<std::size_t>(chunks);
            const std::size_t finish = (plane * static_cast<std::size_t>(chunk + 1)) / static_cast<std::size_t>(chunks);
            std::copy(src + start, src + finish, dst + start);
        }
    });
    return elapsed_ms(begin, Clock::now());
}

double stage10b_unnormalize_inplace(
    std::vector<float>& fuxi_output,
    const std::vector<float>& mean,
    const std::vector<float>& stddev,
    ThreadTeam& team) {
    const auto begin = Clock::now();
    const std::size_t plane = static_cast<std::size_t>(kImageH) * kImageW;
    team.run(kOutputChannels, [&](int channel_begin, int channel_end) {
        for (int c = channel_begin; c < channel_end; ++c) {
            float* values = fuxi_output.data() + static_cast<std::size_t>(c) * plane;
            const float m = mean[static_cast<std::size_t>(c)];
            const float s = stddev[static_cast<std::size_t>(c)];
            if (c == kStage10BLogTpChannel) {
                for (std::size_t i = 0; i < plane; ++i) {
                    float x = values[i] * s + m;
                    x = std::max(0.0f, std::min(7.0f, x));
                    values[i] = std::expm1(x);
                }
            } else {
                for (std::size_t i = 0; i < plane; ++i) {
                    values[i] = values[i] * s + m;
                }
            }
        }
    });
    return elapsed_ms(begin, Clock::now());
}

double stage10b_degenerate_output_85_to_70(
    const std::vector<float>& fuxi_output,
    std::vector<float>& dida_output,
    ThreadTeam& team) {
    const auto begin = Clock::now();
    const std::size_t plane = static_cast<std::size_t>(kImageH) * kImageW;
    dida_output.resize(static_cast<std::size_t>(kDidaChannels) * plane);
    team.run(kDidaChannels, [&](int channel_begin, int channel_end) {
        for (int dc = channel_begin; dc < channel_end; ++dc) {
            const int fc = kStage10BDidaToFuxi[static_cast<std::size_t>(dc)];
            const float inv_scale = stage10b_is_q_dida_channel(dc) ? 0.001f : 1.0f;
            const float* src = fuxi_output.data() + static_cast<std::size_t>(fc) * plane;
            float* dst = dida_output.data() + static_cast<std::size_t>(dc) * plane;
            for (std::size_t i = 0; i < plane; ++i) {
                dst[i] = src[i] * inv_scale;
            }
        }
    });
    return elapsed_ms(begin, Clock::now());
}

Stage10ConvTimings run_stage10c_direct_patch_embed(
    const std::vector<float>& dida_input,
    const std::vector<float>& forcing,
    const std::vector<float>& mean,
    const std::vector<float>& stddev,
    const std::vector<std::uint8_t>& channel_mask,
    int k_padded,
    const std::vector<std::uint16_t>& weight_packed,
    const std::vector<std::uint16_t>& bias,
    const std::vector<float>& norm_weight,
    std::vector<std::uint16_t>& im2col,
    std::vector<std::uint16_t>& gemm,
    std::vector<std::uint16_t>& middle,
    std::vector<std::uint16_t>& out,
    int m_block,
    ThreadTeam& team,
    ProjectionScratch& scratch) {
#if FUXI_NOVA_ENABLE_SME
    fuxi_nova::ConstF32NchwView dida_view{
        dida_input.data(),
        kDidaChannels,
        kImageH,
        kImageW,
    };
    fuxi_nova::ForcingState forcing_view{
        fuxi_nova::F32NchwView{
            const_cast<float*>(forcing.data()),
            kStage10BForcingChannels,
            kImageH,
            kImageW,
        },
    };
    fuxi_nova::ModelBufferViews buffers{
        mean.data(),
        stddev.data(),
        channel_mask.data(),
    };
    fuxi_nova::model::sme::PatchEmbedSmeArgs args;
    args.dida_input = dida_view;
    args.forcing = &forcing_view;
    args.buffers = buffers;
    args.im2col_shape = fuxi_nova::PatchIm2ColShape{k_padded};
    args.weight_packed = weight_packed.data();
    args.bias = bias.data();
    args.norm_weight = norm_weight.data();
    args.im2col = im2col.data();
    args.gemm = gemm.data();
    args.middle = middle.data();
    args.output = out.data();
    args.m_block = m_block;
    args.hidden = kHidden;

    const fuxi_nova::model::sme::PatchEmbedSmeTimings production_timings =
        fuxi_nova::model::sme::run_patch_embed_from_dida_direct(
            args,
            team,
            scratch.ptrs.data());

    Stage10ConvTimings timings;
    timings.im2col_ms = production_timings.im2col_ms;
    timings.gemm_ms = production_timings.gemm_ms;
    timings.bias_ms = production_timings.bias_ms;
    timings.layernorm_ms = production_timings.layernorm_ms;

    std::cout << "  stage10c_patch_direct_im2col     " << std::fixed << std::setprecision(6) << timings.im2col_ms << " ms\n";
    std::cout << "  stage10c_patch_direct_gemm       " << timings.gemm_ms << " ms\n";
    std::cout << "  stage10c_patch_direct_bias_bf16  " << timings.bias_ms << " ms\n";
    std::cout << "  stage10c_patch_direct_layernorm  " << timings.layernorm_ms << " ms\n";
    std::cout << "  stage10c_patch_direct_total      " << timings.total_ms() << " ms\n";
    return timings;
#else
    (void)dida_input;
    (void)forcing;
    (void)mean;
    (void)stddev;
    (void)channel_mask;
    (void)k_padded;
    (void)weight_packed;
    (void)bias;
    (void)norm_weight;
    (void)im2col;
    (void)gemm;
    (void)middle;
    (void)out;
    (void)m_block;
    (void)team;
    (void)scratch;
    throw std::runtime_error("SME is disabled");
#endif
}

std::vector<std::uint16_t> pack_deconv_weight_subset_for_sme(
    const std::vector<std::uint16_t>& weight,
    int in_ch,
    int out_ch,
    int kh,
    int kw,
    const std::vector<int>& selected_out_channels) {
    const int n = static_cast<int>(selected_out_channels.size()) * kh * kw;
    std::vector<std::uint16_t> packed(static_cast<std::size_t>(in_ch) * n, f32_to_bf16(0.0f));
    for (int kk = 0; kk < in_ch; kk += 2) {
        for (int col = 0; col < n; ++col) {
            const int selected_index = col / (kh * kw);
            const int oc = selected_out_channels[static_cast<std::size_t>(selected_index)];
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

std::vector<int> make_stage10c_upper_selected_channels() {
    std::vector<int> out;
    out.reserve(kUpperChannels);
    for (int c = 0; c < kUpperChannels; ++c) {
        out.push_back(c);
    }
    return out;
}

std::vector<int> make_stage10c_upper_dida_channels() {
    std::array<int, kInputChannels> fuxi_to_dida{};
    fuxi_to_dida.fill(-1);
    for (int dc = 0; dc < kDidaChannels; ++dc) {
        fuxi_to_dida[static_cast<std::size_t>(kStage10BDidaToFuxi[static_cast<std::size_t>(dc)])] = dc;
    }
    std::vector<int> out;
    out.reserve(kUpperChannels);
    for (int fc = 0; fc < kUpperChannels; ++fc) {
        out.push_back(fuxi_to_dida[static_cast<std::size_t>(fc)]);
    }
    return out;
}

void validate_stage10c_dida_channel_coverage(
    const std::vector<int>& upper_dida,
    const std::vector<int>& lower_dida) {
    std::array<int, kDidaChannels> coverage{};
    coverage.fill(0);
    auto add_channels = [&](const std::vector<int>& channels, const char* label) {
        for (std::size_t i = 0; i < channels.size(); ++i) {
            const int channel = channels[i];
            if (channel < 0 || channel >= kDidaChannels) {
                throw std::runtime_error(
                    std::string("Stage10-C invalid ") + label +
                    " DIDA channel at selected index " + std::to_string(i) +
                    ": " + std::to_string(channel));
            }
            ++coverage[static_cast<std::size_t>(channel)];
        }
    };

    add_channels(upper_dida, "upper");
    add_channels(lower_dida, "lower");
    for (int channel = 0; channel < kDidaChannels; ++channel) {
        if (coverage[static_cast<std::size_t>(channel)] != 1) {
            throw std::runtime_error(
                "Stage10-C DIDA channel coverage error at channel " +
                std::to_string(channel) + ": count=" +
                std::to_string(coverage[static_cast<std::size_t>(channel)]));
        }
    }
}

Stage10DeconvTimings run_stage10c_deconv_subset_to_dida(
    const char* label,
    const std::vector<std::uint16_t>& hidden,
    const std::vector<std::uint16_t>& weight_packed,
    const std::vector<std::uint16_t>& bias,
    const std::vector<int>& selected_local_channels,
    const std::vector<int>& dida_channels,
    int fuxi_channel_offset,
    const std::vector<float>& mean,
    const std::vector<float>& stddev,
    std::vector<std::uint16_t>& gemm,
    std::vector<float>& dida_output,
    int m_block,
    ThreadTeam& team,
    ProjectionScratch& scratch) {
#if FUXI_NOVA_ENABLE_SME
    fuxi_nova::model::sme::DeconvDidaSmeArgs args;
    args.hidden = hidden.data();
    args.weight_packed = weight_packed.data();
    args.bias = bias.data();
    args.gemm = gemm.data();
    args.output_dida70 = dida_output.data();
    args.selected_local_channels = selected_local_channels.data();
    args.dida_channels = dida_channels.data();
    args.selected_count = static_cast<int>(selected_local_channels.size());
    args.fuxi_channel_offset = fuxi_channel_offset;
    args.mean85 = mean.data();
    args.std85 = stddev.data();
    args.m_block = m_block;
    args.hidden_dim = kHidden;

    const fuxi_nova::model::sme::DeconvSmeTimings production_timings =
        fuxi_nova::model::sme::run_deconv_subset_to_dida(
            args,
            team,
            scratch.ptrs.data());

    Stage10DeconvTimings timings;
    timings.gemm_ms = production_timings.gemm_ms;
    timings.scatter_ms = production_timings.scatter_ms;

    std::cout << "  " << label << "_gemm                " << std::fixed << std::setprecision(6) << timings.gemm_ms << " ms\n";
    std::cout << "  " << label << "_scatter_unnorm_dida " << timings.scatter_ms << " ms\n";
    std::cout << "  " << label << "_total               " << timings.total_ms() << " ms\n";
    return timings;
#else
    (void)label;
    (void)hidden;
    (void)weight_packed;
    (void)bias;
    (void)selected_local_channels;
    (void)dida_channels;
    (void)fuxi_channel_offset;
    (void)mean;
    (void)stddev;
    (void)gemm;
    (void)dida_output;
    (void)m_block;
    (void)team;
    (void)scratch;
    throw std::runtime_error("SME is disabled");
#endif
}

bool stage10c_dump_path_enabled(const std::filesystem::path& path) {
    const std::string value = path.string();
    return !value.empty() && value != "none" && value != "off" && value != "0";
}

double write_stage10c_dida_output_dump(
    const std::filesystem::path& path,
    const std::vector<float>& dida_output) {
    const auto begin = Clock::now();
    write_binary_exact(path, dida_output.data(), dida_output.size());

    const std::filesystem::path meta_path = path.string() + ".meta.json";
    if (meta_path.has_parent_path()) {
        std::filesystem::create_directories(meta_path.parent_path());
    }
    std::ofstream meta(meta_path);
    if (!meta) {
        throw std::runtime_error("failed to open output meta file " + meta_path.string());
    }
    meta << "{\n";
    meta << "  \"dtype\": \"float32\",\n";
    meta << "  \"layout\": \"DidaNCHW\",\n";
    meta << "  \"shape\": [1, " << kDidaChannels << ", " << kImageH << ", " << kImageW << "],\n";
    meta << "  \"source\": \"FuxiNova Stage10-C DIDA-direct full flow\",\n";
    meta << "  \"binary\": \"" << path.filename().string() << "\"\n";
    meta << "}\n";
    if (!meta) {
        throw std::runtime_error("failed to write output meta file " + meta_path.string());
    }
    return elapsed_ms(begin, Clock::now());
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

int count_nonfinite_f32(const std::vector<float>& data) {
    int count = 0;
    for (float value : data) {
        if (!std::isfinite(value)) {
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

FUXI_NOVA_NOINLINE double sparse_checksum_f32(const float* data, std::size_t count) {
    double sum = 0.0;
    const std::size_t step = std::max<std::size_t>(1, count / 4096);
    for (std::size_t i = 0; i < count; i += step) {
        sum += data[i];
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

double ratio_pct(std::uint64_t numerator, std::uint64_t denominator) {
    if (denominator == 0) {
        return 0.0;
    }
    return 100.0 * static_cast<double>(numerator) / static_cast<double>(denominator);
}

void print_attention_diagnostics(const AttentionTimings& timing) {
    const SoftmaxDiagStats& diag = timing.softmax_diag;
    print_timing_line("attn_softmax_thread_min", timing.softmax_thread_min_ms);
    print_timing_line("attn_softmax_thread_max", timing.softmax_thread_max_ms);
    std::cout << "  attn_softmax_thread_imbalance    " << std::fixed << std::setprecision(6)
              << (timing.softmax_thread_avg_ms > 0.0
                      ? timing.softmax_thread_max_ms / timing.softmax_thread_avg_ms
                      : 0.0)
              << "x\n";
    std::cout << "  attn_masked_slices               " << timing.masked_slices << "\n";
    if (diag.sampled == 0) {
        std::cout << "  softmax_exp_arg_diag             sampled=0\n";
        return;
    }
    std::cout << "  softmax_exp_arg_diag             sampled=" << diag.sampled
              << " min=" << std::fixed << std::setprecision(6) << diag.min_arg
              << " max=" << diag.max_arg
              << " lt-20=" << ratio_pct(diag.lt_neg20, diag.sampled) << "%"
              << " lt-40=" << ratio_pct(diag.lt_neg40, diag.sampled) << "%"
              << " lt-80=" << ratio_pct(diag.lt_neg80, diag.sampled) << "%"
              << " lt-100=" << ratio_pct(diag.lt_neg100, diag.sampled) << "%"
              << " lt-700=" << ratio_pct(diag.lt_neg700, diag.sampled) << "%"
              << " masked_skipped=" << diag.masked_skipped
              << "\n";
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
    print_attention_diagnostics(timing.attention);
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
    print_attention_diagnostics(timing.attention.attention);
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

void print_window_major_block_variant(const std::string& name, const BlockTimings& timing, int threads) {
    const double qkv_flops = 2.0 * static_cast<double>(kTokens) * kHidden * kQkvDim;
    const double wo_flops = 2.0 * static_cast<double>(kTokens) * kHidden * kHidden;
    const double ffn_w13_flops = 2.0 * static_cast<double>(kTokens) * kHidden * kFfnHidden;
    const double ffn_w2_flops = 2.0 * static_cast<double>(kTokens) * kFfnHidden * kHidden;

    std::cout << "\nVariant " << name << ":\n";
    print_timing_line("norm1_rms_scale", timing.norm1_ms);
    print_timing_line("wm_shift_permutation", timing.token_to_windows_ms);
    print_timing_line("attn_qkv_projection", timing.attention.projection_ms);
    std::cout << "  attn_qkv_projection_TF/s         " << std::fixed << std::setprecision(6)
              << qkv_flops / (timing.attention.projection_ms * 1.0e9) << "\n";
    print_timing_line("attn_direct_rope_pack", timing.attention.rope_pack_ms);
    print_timing_line("attn_core_wall", timing.attention.attention.wall_ms);
    print_timing_line("attn_softmax_thread_avg", timing.attention.attention.softmax_thread_avg_ms);
    print_attention_diagnostics(timing.attention.attention);
    print_timing_line("attn_wo_input_layout", timing.attention.wo.input_layout_ms);
    print_timing_line("attn_wo_projection", timing.attention.wo.projection_ms);
    std::cout << "  attn_wo_projection_TF/s          "
              << wo_flops / (timing.attention.wo.projection_ms * 1.0e9) << "\n";
    print_timing_line("attn_total", timing.attention.total_ms);
    print_timing_line("wm_unshift_permutation", timing.windows_to_token_ms);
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

bool parse_modulation_source(const std::string& value, ModulationSource& source) {
    if (value == "py" || value == "dump" || value == "pydump" || value == "py_dump") {
        source = ModulationSource::PyDump;
        return true;
    }
    if (value == "nova" || value == "adaln" || value == "nova_adaln") {
        source = ModulationSource::NovaAdaln;
        return true;
    }
    return false;
}

const char* modulation_source_name(ModulationSource source) {
    switch (source) {
        case ModulationSource::PyDump:
            return "py_dump";
        case ModulationSource::NovaAdaln:
            return "nova_adaln";
    }
    return "unknown";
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

int run_window_major_block_dump_mode(int argc, char** argv) {
    const std::string mode = argc > 1 ? std::string(argv[1]) : std::string("window_block");
    const bool stage6b_mode = mode == "stage6b";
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

    std::cout << "FuxiNova " << (stage6b_mode ? "Stage6-B" : "Stage6-A")
              << " WindowMajor canonical SwinBlock bench\n";
    std::cout << "pipeline: offline PyTorch TokenMajor dump adapter -> WindowMajor block_input -> RMSNorm/scale1 -> optional WM shift -> SME Attention+Wo -> optional WM unshift -> gate1 residual -> RMSNorm/scale2 -> SME FFN -> gate2 residual -> compare WindowMajor block_output\n";
    std::cout << "scope: one SwinBlock.forward with WindowMajor canonical hot path; no HBM; dump adapters are offline/not counted\n";
    std::cout << "softmax_impl=nomask_fast_path+shifted_last_row_skip_masked_cols; attention_schedule=round_robin\n";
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
              << " canonical_layout=WindowMajor"
              << " shift=" << (shifted ? "wm_cyclic_12x12_with_last_row_mask" : "none")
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
    std::cout << "  block_input_token_major=" << input_path << "\n";
    std::cout << "  block_modulation=" << modulation_path << "\n";
    std::cout << "  ref_block_output_token_major=" << ref_path << "\n";

    const std::size_t hidden_count = static_cast<std::size_t>(kTokens) * kHidden;
    const std::size_t ffn_count = static_cast<std::size_t>(kTokens) * kFfnHidden;
    std::vector<float> input_f32_token;
    std::vector<std::uint16_t> block_input_token =
        load_f32_dump_as_bf16(input_path, hidden_count, team, &input_f32_token);
    std::vector<float> ref_output_token = read_binary_exact<float>(ref_path, hidden_count);
    std::vector<std::uint16_t> block_input(hidden_count);
    std::vector<float> input_f32(hidden_count);
    std::vector<float> ref_output(hidden_count);
    const double adapter_input_bf16_ms =
        run_token_major_to_window_major_adapter(block_input_token, block_input, team);
    const double adapter_input_f32_ms =
        run_token_major_to_window_major_adapter(input_f32_token, input_f32, team);
    const double adapter_ref_f32_ms =
        run_token_major_to_window_major_adapter(ref_output_token, ref_output, team);
    std::cout << "  offline_token_to_window_input_bf16=" << adapter_input_bf16_ms
              << " ms (dump adapter; not counted in hot total)\n";
    std::cout << "  offline_token_to_window_input_f32=" << adapter_input_f32_ms
              << " ms (check adapter; not counted in hot total)\n";
    std::cout << "  offline_token_to_window_ref_f32=" << adapter_ref_f32_ms
              << " ms (check adapter; not counted in hot total)\n";

    std::vector<float> modulation = read_binary_exact<float>(modulation_path, static_cast<std::size_t>(4) * kHidden);
    const float* scale1 = modulation.data();
    const float* gate1 = modulation.data() + kHidden;
    const float* scale2 = modulation.data() + 2 * kHidden;
    const float* gate2 = modulation.data() + 3 * kHidden;
    print_float_check_line("wm_block_input_quant_f32_bf16", compare_f32_to_bf16(input_f32.data(), block_input.data(), hidden_count));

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
    std::vector<std::uint16_t> shifted_attn_input(hidden_count);
    std::vector<std::uint16_t> fused(hidden_count * 3);
    PackedQkv packed = make_packed_qkv(kWindowsTotal);
    std::vector<std::uint16_t> attn_packed_output(packed_elements(kWindowsTotal));
    std::vector<std::uint16_t> wo_input(hidden_count);
    std::vector<std::uint16_t> attn_windows_output(hidden_count);
    std::vector<std::uint16_t> attn_canonical_output(hidden_count);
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
        (void)run_sme_block_flow_window_major(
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
            shifted_attn_input,
            fused,
            packed,
            attn_packed_output,
            wo_input,
            attn_windows_output,
            attn_canonical_output,
            after_attn,
            norm2_out,
            w1_gate,
            w3_out,
            ffn_output,
            block_output);
    }

    const BlockTimings timing = run_sme_block_flow_window_major(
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
        shifted_attn_input,
        fused,
        packed,
        attn_packed_output,
        wo_input,
        attn_windows_output,
        attn_canonical_output,
        after_attn,
        norm2_out,
        w1_gate,
        w3_out,
        ffn_output,
        block_output);

    const std::string variant_name =
        "wm_block" + std::to_string(block) + (shifted ? "_shifted" : "_nonshifted");
    print_window_major_block_variant(variant_name, timing, threads);
    std::cout << "  nonfinite: norm1=" << count_nonfinite_bf16(norm1_out)
              << " shifted_attn_input=" << count_nonfinite_bf16(shifted_attn_input)
              << " fused_qkv=" << count_nonfinite_bf16(fused)
              << " attn_windows_output=" << count_nonfinite_bf16(attn_windows_output)
              << " attn_canonical_output=" << count_nonfinite_bf16(attn_canonical_output)
              << " after_attn=" << count_nonfinite_bf16(after_attn)
              << " norm2=" << count_nonfinite_bf16(norm2_out)
              << " w1_gate_after_silu=" << count_nonfinite_bf16(w1_gate)
              << " w3=" << count_nonfinite_bf16(w3_out)
              << " ffn_output=" << count_nonfinite_bf16(ffn_output)
              << " block_output=" << count_nonfinite_bf16(block_output)
              << "\n";
    std::cout << "  checksum_wm_block_output=" << std::fixed << std::setprecision(6)
              << sparse_checksum_bf16(block_output.data(), block_output.size()) << "\n";

    std::cout << "\nCorrectness: Nova WindowMajor SME SwinBlock output vs PyTorch SwinBlock output dump converted to WindowMajor\n";
    print_float_check_line("wm_block_output_vs_py", compare_bf16_to_f32(block_output.data(), ref_output.data(), hidden_count));

    g_benchmark_sink += sparse_checksum_bf16(block_output.data(), block_output.size());
    std::cout << "\ng_sink=" << std::fixed << std::setprecision(6) << g_benchmark_sink << "\n";
    return 0;
#endif
}

int run_window_major_chain_dump_mode(int argc, char** argv) {
    std::filesystem::path dump_root = "dump/stage5_block/py_ref/latest/rank000";
    if (argc > 2) {
        dump_root = argv[2];
    }
    std::filesystem::path weight_root = ".";
    if (argc > 3) {
        weight_root = argv[3];
    }
    int repeat = 3;
    if (argc > 4) {
        repeat = std::max(1, std::atoi(argv[4]));
    }
    int warmup = 1;
    if (argc > 5) {
        warmup = std::max(0, std::atoi(argv[5]));
    }
    int threads = 36;
    if (argc > 6) {
        threads = std::max(1, std::atoi(argv[6]));
    }
    int m_block = 64;
    if (argc > 7) {
        m_block = std::max(64, std::atoi(argv[7]));
    }

    PostprocessKernel post_kernel =
#if FUXI_NOVA_ENABLE_SVE
        PostprocessKernel::Sve;
#else
        PostprocessKernel::Scalar;
#endif
    if (argc > 8 && !parse_post_mode(argv[8], post_kernel)) {
        std::cout << "Invalid post mode='" << argv[8] << "'. Expected scalar or sve.\n";
        return 1;
    }
    if (post_kernel == PostprocessKernel::Sve && !FUXI_NOVA_ENABLE_SVE) {
        std::cout << "Invalid post mode='sve': rebuild with -DFUXI_NOVA_ENABLE_SVE=ON.\n";
        return 1;
    }

    const int m = kTokens;
    const int slices = kWindowsTotal * kHeads;
    threads = std::min(threads, std::max(1, std::max(m / m_block, slices)));

    std::cout << "FuxiNova Stage6-C WindowMajor two-block chained SwinBlock bench\n";
    std::cout << "pipeline: offline block0 TokenMajor dump adapter -> WindowMajor block0 -> WindowMajor block1 -> compare block0/block1 PyTorch outputs\n";
    std::cout << "scope: block0 output is directly used as block1 input; no PyTorch block1 input adapter in hot path; no HBM\n";
    std::cout << "softmax_impl=nomask_fast_path+shifted_last_row_skip_masked_cols; attention_schedule=round_robin\n";
    std::cout << "dump_root=" << dump_root << " weight_root=" << weight_root << "\n";
    std::cout << "repeat=" << repeat
              << " warmup=" << warmup
              << " threads=" << threads
              << " m_block=" << m_block
              << " post=" << postprocess_kernel_name(post_kernel)
              << " canonical_layout=WindowMajor"
              << " blocks=0,1"
              << " silu_impl=" << fuxi_nova::silu_selected_name()
              << "\n";
    std::cout << "build: SVE=" << (FUXI_NOVA_ENABLE_SVE ? "ON" : "OFF")
              << " SME=" << (FUXI_NOVA_ENABLE_SME ? "ON" : "OFF")
              << " SME_OPENMP_WORKER=" << (FUXI_NOVA_USE_OPENMP ? "ON" : "OFF") << "\n";
    print_size_summary(kWindowsTotal, threads, true);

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

    struct PackedBlockAssets {
        std::vector<float> modulation;
        std::vector<std::uint16_t> norm1_weight;
        std::vector<std::uint16_t> norm2_weight;
        std::vector<std::uint16_t> qkv_weight_packed;
        std::vector<std::uint16_t> wo_weight_packed;
        std::vector<std::uint16_t> w1_packed;
        std::vector<std::uint16_t> w3_packed;
        std::vector<std::uint16_t> w2_packed;
        std::vector<std::uint16_t> adaln_weight;
        std::vector<std::uint16_t> adaln_bias;
    };

    auto load_assets = [&](int block, const std::filesystem::path& normalized_dump_root) {
        PackedBlockAssets assets;
        assets.modulation =
            read_binary_exact<float>(dump_block_modulation_path(normalized_dump_root, block), static_cast<std::size_t>(4) * kHidden);
        assets.norm1_weight = load_norm_weight(weight_root, block, "norm1");
        assets.norm2_weight = load_norm_weight(weight_root, block, "norm2");

        std::vector<std::uint16_t> qkv_weight = load_qkv_weight_transposed(weight_root, block);
        std::vector<std::uint16_t> wo_weight = load_wo_weight_transposed(weight_root, block);
        std::vector<std::uint16_t> w1 = load_ffn_weight_transposed(weight_root, block, "w1");
        std::vector<std::uint16_t> w3 = load_ffn_weight_transposed(weight_root, block, "w3");
        std::vector<std::uint16_t> w2 = load_ffn_weight_transposed(weight_root, block, "w2");

        assets.qkv_weight_packed.resize(qkv_weight.size());
        assets.wo_weight_packed.resize(wo_weight.size());
        assets.w1_packed.resize(w1.size());
        assets.w3_packed.resize(w3.size());
        assets.w2_packed.resize(w2.size());
        pack_b_2way(qkv_weight.data(), assets.qkv_weight_packed.data(), kHidden, kQkvDim);
        pack_b_2way(wo_weight.data(), assets.wo_weight_packed.data(), kHidden, kHidden);
        pack_b_2way(w1.data(), assets.w1_packed.data(), kHidden, kFfnHidden);
        pack_b_2way(w3.data(), assets.w3_packed.data(), kHidden, kFfnHidden);
        pack_b_2way(w2.data(), assets.w2_packed.data(), kFfnHidden, kHidden);
        return assets;
    };

    ThreadTeam team(threads);
    const std::filesystem::path normalized_dump_root = normalize_dump_root(dump_root);
    const std::size_t hidden_count = static_cast<std::size_t>(kTokens) * kHidden;
    const std::size_t ffn_count = static_cast<std::size_t>(kTokens) * kFfnHidden;

    std::cout << "\nLoading block0 input, block refs, modulations, and weights...\n";
    std::vector<float> input_f32_token;
    std::vector<std::uint16_t> block0_input_token =
        load_f32_dump_as_bf16(dump_block_input_path(normalized_dump_root, 0), hidden_count, team, &input_f32_token);
    std::vector<float> ref0_token =
        read_binary_exact<float>(dump_block_output_path(normalized_dump_root, 0), hidden_count);
    std::vector<float> ref1_token =
        read_binary_exact<float>(dump_block_output_path(normalized_dump_root, 1), hidden_count);
    std::vector<std::uint16_t> block0_input(hidden_count);
    std::vector<float> input_f32(hidden_count);
    std::vector<float> ref0(hidden_count);
    std::vector<float> ref1(hidden_count);
    const double adapter_input_bf16_ms =
        run_token_major_to_window_major_adapter(block0_input_token, block0_input, team);
    const double adapter_input_f32_ms =
        run_token_major_to_window_major_adapter(input_f32_token, input_f32, team);
    const double adapter_ref0_f32_ms =
        run_token_major_to_window_major_adapter(ref0_token, ref0, team);
    const double adapter_ref1_f32_ms =
        run_token_major_to_window_major_adapter(ref1_token, ref1, team);
    std::cout << "  offline_block0_token_to_window_input_bf16=" << adapter_input_bf16_ms
              << " ms (dump adapter; not counted in hot total)\n";
    std::cout << "  offline_block0_token_to_window_input_f32=" << adapter_input_f32_ms
              << " ms (check adapter; not counted in hot total)\n";
    std::cout << "  offline_block0_ref_to_window_f32=" << adapter_ref0_f32_ms
              << " ms (check adapter; not counted in hot total)\n";
    std::cout << "  offline_block1_ref_to_window_f32=" << adapter_ref1_f32_ms
              << " ms (check adapter; not counted in hot total)\n";
    print_float_check_line("chain_block0_input_quant", compare_f32_to_bf16(input_f32.data(), block0_input.data(), hidden_count));

    const auto weight_pack_begin = Clock::now();
    PackedBlockAssets block0_assets = load_assets(0, normalized_dump_root);
    PackedBlockAssets block1_assets = load_assets(1, normalized_dump_root);
    const auto weight_pack_end = Clock::now();
    std::cout << "  static_two_block_weight_pack_b_2way=" << elapsed_ms(weight_pack_begin, weight_pack_end)
              << " ms (offline/static; not counted in hot total)\n";

    std::vector<float> cos_values;
    std::vector<float> sin_values;
    build_freqs(kWindowsTotal, cos_values, sin_values);
    std::vector<float> shifted_last_row_mask;
    build_shifted_last_row_mask(shifted_last_row_mask);
    std::cout << "mask: shifted_last_row_mask nonzero=" << count_nonzero_mask(shifted_last_row_mask)
              << " / " << static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens
              << " applies_to=block1_odd_last_latitude_window_row\n";

    std::vector<std::uint16_t> norm1_out(hidden_count);
    std::vector<std::uint16_t> shifted_attn_input(hidden_count);
    std::vector<std::uint16_t> fused(hidden_count * 3);
    PackedQkv packed = make_packed_qkv(kWindowsTotal);
    std::vector<std::uint16_t> attn_packed_output(packed_elements(kWindowsTotal));
    std::vector<std::uint16_t> wo_input(hidden_count);
    std::vector<std::uint16_t> attn_windows_output(hidden_count);
    std::vector<std::uint16_t> attn_canonical_output(hidden_count);
    std::vector<std::uint16_t> after_attn(hidden_count);
    std::vector<std::uint16_t> norm2_out(hidden_count);
    std::vector<std::uint16_t> w1_gate(ffn_count);
    std::vector<std::uint16_t> w3_out(ffn_count);
    std::vector<std::uint16_t> ffn_output(hidden_count);
    std::vector<std::uint16_t> block0_output(hidden_count);
    std::vector<std::uint16_t> block1_output(hidden_count);
    ProjectionScratch projection_scratch(threads, m_block, std::max(kHidden, kFfnHidden));
    std::vector<PostprocessScratch> post_scratch(static_cast<std::size_t>(threads));
    std::vector<AttentionScratch> attention_scratch(static_cast<std::size_t>(threads));

    auto run_one_block = [&](int block,
                             const PackedBlockAssets& assets,
                             const std::vector<std::uint16_t>& input,
                             std::vector<std::uint16_t>& output) {
        const float* scale1 = assets.modulation.data();
        const float* gate1 = assets.modulation.data() + kHidden;
        const float* scale2 = assets.modulation.data() + 2 * kHidden;
        const float* gate2 = assets.modulation.data() + 3 * kHidden;
        return run_sme_block_flow_window_major(
            input,
            scale1,
            gate1,
            scale2,
            gate2,
            assets.norm1_weight,
            assets.norm2_weight,
            assets.qkv_weight_packed,
            assets.wo_weight_packed,
            assets.w1_packed,
            assets.w3_packed,
            assets.w2_packed,
            cos_values,
            sin_values,
            shifted_last_row_mask,
            (block % 2) == 1,
            1,
            m_block,
            team,
            projection_scratch,
            post_scratch,
            attention_scratch,
            post_kernel,
            norm1_out,
            shifted_attn_input,
            fused,
            packed,
            attn_packed_output,
            wo_input,
            attn_windows_output,
            attn_canonical_output,
            after_attn,
            norm2_out,
            w1_gate,
            w3_out,
            ffn_output,
            output);
    };

    std::cout << "\nRunning warmup chain...\n";
    for (int i = 0; i < warmup; ++i) {
        (void)run_one_block(0, block0_assets, block0_input, block0_output);
        (void)run_one_block(1, block1_assets, block0_output, block1_output);
    }

    BlockTimings block0_total;
    BlockTimings block1_total;
    double chain_wall_ms = 0.0;
    for (int i = 0; i < repeat; ++i) {
        const auto chain_begin = Clock::now();
        const BlockTimings block0_timing = run_one_block(0, block0_assets, block0_input, block0_output);
        const BlockTimings block1_timing = run_one_block(1, block1_assets, block0_output, block1_output);
        chain_wall_ms += elapsed_ms(chain_begin, Clock::now());
        accumulate_block_timing(block0_total, block0_timing);
        accumulate_block_timing(block1_total, block1_timing);
    }

    const double inv = 1.0 / static_cast<double>(repeat);
    scale_block_timing(block0_total, inv);
    scale_block_timing(block1_total, inv);
    chain_wall_ms *= inv;

    print_window_major_block_variant("stage6c_block0_nonshifted", block0_total, threads);
    print_window_major_block_variant("stage6c_block1_shifted_chained", block1_total, threads);
    print_timing_line("stage6c_chain_total_wall", chain_wall_ms);
    std::cout << "  stage6c_sum_block_wall           "
              << block0_total.total_ms + block1_total.total_ms << " ms\n";
    std::cout << "  nonfinite: block0_output=" << count_nonfinite_bf16(block0_output)
              << " block1_output=" << count_nonfinite_bf16(block1_output)
              << " norm1_last=" << count_nonfinite_bf16(norm1_out)
              << " fused_qkv_last=" << count_nonfinite_bf16(fused)
              << " ffn_output_last=" << count_nonfinite_bf16(ffn_output)
              << "\n";
    std::cout << "  checksum_chain_block0_output=" << std::fixed << std::setprecision(6)
              << sparse_checksum_bf16(block0_output.data(), block0_output.size()) << "\n";
    std::cout << "  checksum_chain_block1_output=" << std::fixed << std::setprecision(6)
              << sparse_checksum_bf16(block1_output.data(), block1_output.size()) << "\n";

    std::cout << "\nCorrectness: Stage6-C chained WindowMajor block outputs vs PyTorch dumps converted to WindowMajor\n";
    print_float_check_line("chain_block0_vs_py", compare_bf16_to_f32(block0_output.data(), ref0.data(), hidden_count));
    print_float_check_line("chain_block1_vs_py", compare_bf16_to_f32(block1_output.data(), ref1.data(), hidden_count));

    g_benchmark_sink += sparse_checksum_bf16(block0_output.data(), block0_output.size());
    g_benchmark_sink += sparse_checksum_bf16(block1_output.data(), block1_output.size());
    std::cout << "\ng_sink=" << std::fixed << std::setprecision(6) << g_benchmark_sink << "\n";
    return 0;
#endif
}

int run_window_major_30block_chain_dump_mode(int argc, char** argv) {
    std::cout << std::unitbuf;
    const std::string mode = argc > 1 ? argv[1] : "stage7a";
    const bool stage8b_mode = mode == "stage8b" || mode == "stage8-b";
    const bool stage8d_mode = mode == "stage8d" || mode == "stage8-d";
    const bool production_mode = stage8b_mode || stage8d_mode || mode == "stage7a2" || mode == "stage7-a2";
    std::filesystem::path dump_root = "dump/stage7_a/py_ref/latest/rank000";
    if (argc > 2) {
        dump_root = argv[2];
    }
    std::filesystem::path weight_root = ".";
    if (argc > 3) {
        weight_root = argv[3];
    }
    int repeat = 1;
    if (argc > 4) {
        repeat = std::max(1, std::atoi(argv[4]));
    }
    int warmup = 0;
    if (argc > 5) {
        warmup = std::max(0, std::atoi(argv[5]));
    }
    int threads = 36;
    if (argc > 6) {
        threads = std::max(1, std::atoi(argv[6]));
    }
    int m_block = 64;
    if (argc > 7) {
        m_block = std::max(64, std::atoi(argv[7]));
    }

    PostprocessKernel post_kernel =
#if FUXI_NOVA_ENABLE_SVE
        PostprocessKernel::Sve;
#else
        PostprocessKernel::Scalar;
#endif
    if (argc > 8 && !parse_post_mode(argv[8], post_kernel)) {
        std::cout << "Invalid post mode='" << argv[8] << "'. Expected scalar or sve.\n";
        return 1;
    }
    if (post_kernel == PostprocessKernel::Sve && !FUXI_NOVA_ENABLE_SVE) {
        std::cout << "Invalid post mode='sve': rebuild with -DFUXI_NOVA_ENABLE_SVE=ON.\n";
        return 1;
    }
    bool run_correctness = true;
    if (argc > 9) {
        const std::string check_mode = argv[9];
        if (check_mode == "check" || check_mode == "correctness") {
            run_correctness = true;
        } else if (check_mode == "perf" || check_mode == "perf_only" || check_mode == "nocheck") {
            run_correctness = false;
        } else {
            std::cout << "Invalid Stage7 correctness mode='" << check_mode
                      << "'. Expected check/correctness or perf/perf_only/nocheck.\n";
            return 1;
        }
    }
    ModulationSource modulation_source = (stage8b_mode || stage8d_mode) ? ModulationSource::NovaAdaln : ModulationSource::PyDump;
    if (argc > 10 && !parse_modulation_source(argv[10], modulation_source)) {
        std::cout << "Invalid modulation source='" << argv[10]
                  << "'. Expected py/dump or nova/adaln.\n";
        return 1;
    }
    if (stage8d_mode && modulation_source != ModulationSource::NovaAdaln) {
        std::cout << "Stage8-D requires modulation_source=nova_adaln because its minimal dump does not include per-block modulation references.\n";
        return 1;
    }

    const int m = kTokens;
    const int slices = kWindowsTotal * kHeads;
    threads = std::min(threads, std::max(1, std::max(m / m_block, slices)));

    const char* stage_name = stage8d_mode
        ? "Stage8-D final AdaLN+h0 integrated"
        : (stage8b_mode
            ? "Stage8-B Nova-AdaLN production-style"
            : (production_mode ? "Stage7-A2 production-style" : "Stage7-A"));
    std::cout << "FuxiNova " << stage_name
              << " WindowMajor 30-block Swin backbone chain bench\n";
    if (stage8d_mode) {
        std::cout << "pipeline: offline block0 TokenMajor dump adapter -> 30 Nova WindowMajor SwinBlocks -> WindowMajor-to-TokenMajor -> final AdaLN + h0 residual -> final_h comparison\n";
    } else {
        std::cout << "pipeline: offline block0 TokenMajor dump adapter -> 30 Nova WindowMajor SwinBlocks -> per-block PyTorch output comparison\n";
    }
    std::cout << "scope: block outputs are passed directly to the next block; no HBM\n";
    std::cout << "modulation_source=" << modulation_source_name(modulation_source)
              << " (py_dump=read blockXX modulation dump, nova_adaln=generate from embed+adaln weights)\n";
    std::cout << "storage_mode=" << (production_mode ? "pingpong_hidden_streaming_check" : "store_all_block_outputs_for_curve")
              << " correctness=" << (run_correctness ? "check" : "perf_only")
              << "\n";
    std::cout << "profiling: full for block0/block1/block29";
    if (stage8d_mode) {
        std::cout << "; final_h correctness only, no per-block reference I/O\n";
    } else {
        std::cout << "; compact wall+error line for every block\n";
    }
    std::cout << "softmax_impl=nomask_fast_path+shifted_last_row_skip_masked_cols; attention_schedule=round_robin\n";
    std::cout << "dump_root=" << dump_root << " weight_root=" << weight_root << "\n";
    std::cout << "repeat=" << repeat
              << " warmup=" << warmup
              << " threads=" << threads
              << " m_block=" << m_block
              << " post=" << postprocess_kernel_name(post_kernel)
              << " canonical_layout=WindowMajor"
              << " blocks=" << kSwinBlocks
              << " silu_impl=" << fuxi_nova::silu_selected_name()
              << "\n";
    std::cout << "build: SVE=" << (FUXI_NOVA_ENABLE_SVE ? "ON" : "OFF")
              << " SME=" << (FUXI_NOVA_ENABLE_SME ? "ON" : "OFF")
              << " SME_OPENMP_WORKER=" << (FUXI_NOVA_USE_OPENMP ? "ON" : "OFF") << "\n";
    print_size_summary(kWindowsTotal, threads, true);
    const double stage7a_hidden_mib =
        static_cast<double>(static_cast<std::size_t>(kTokens) * kHidden * sizeof(std::uint16_t)) /
        (1024.0 * 1024.0);
    if (production_mode) {
        std::cout << "stage7a2_memory_note: ping-pong hidden history approx "
                  << std::fixed << std::setprecision(3)
                  << stage7a_hidden_mib * 2.0
                  << " MiB, no 30-block output history\n";
    } else {
        std::cout << "stage7a_memory_note: stores " << kSwinBlocks
                  << " block outputs for correctness curve, approx "
                  << std::fixed << std::setprecision(3)
                  << stage7a_hidden_mib * static_cast<double>(kSwinBlocks)
                  << " MiB bf16 output history\n";
    }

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

    struct PackedBlockAssets {
        std::vector<float> modulation;
        std::vector<std::uint16_t> norm1_weight;
        std::vector<std::uint16_t> norm2_weight;
        std::vector<std::uint16_t> qkv_weight_packed;
        std::vector<std::uint16_t> wo_weight_packed;
        std::vector<std::uint16_t> w1_packed;
        std::vector<std::uint16_t> w3_packed;
        std::vector<std::uint16_t> w2_packed;
        std::vector<std::uint16_t> adaln_weight;
        std::vector<std::uint16_t> adaln_bias;
    };

    ThreadTeam team(threads);
    const std::filesystem::path normalized_dump_root = normalize_dump_root(dump_root);
    const std::size_t hidden_count = static_cast<std::size_t>(kTokens) * kHidden;
    const std::size_t ffn_count = static_cast<std::size_t>(kTokens) * kFfnHidden;

    auto load_assets = [&](int block) {
        std::cout << "  stage7a_progress load_assets_begin block="
                  << std::setw(2) << std::setfill('0') << block << std::setfill(' ') << "\n";
        const auto block_load_begin = Clock::now();
        PackedBlockAssets assets;
        if (modulation_source == ModulationSource::PyDump) {
            assets.modulation =
                read_binary_exact<float>(dump_block_modulation_path(normalized_dump_root, block), static_cast<std::size_t>(4) * kHidden);
        }
        assets.norm1_weight = load_norm_weight(weight_root, block, "norm1");
        assets.norm2_weight = load_norm_weight(weight_root, block, "norm2");

        std::vector<std::uint16_t> qkv_weight = load_qkv_weight_transposed(weight_root, block);
        std::vector<std::uint16_t> wo_weight = load_wo_weight_transposed(weight_root, block);
        std::vector<std::uint16_t> w1 = load_ffn_weight_transposed(weight_root, block, "w1");
        std::vector<std::uint16_t> w3 = load_ffn_weight_transposed(weight_root, block, "w3");
        std::vector<std::uint16_t> w2 = load_ffn_weight_transposed(weight_root, block, "w2");

        assets.qkv_weight_packed.resize(qkv_weight.size());
        assets.wo_weight_packed.resize(wo_weight.size());
        assets.w1_packed.resize(w1.size());
        assets.w3_packed.resize(w3.size());
        assets.w2_packed.resize(w2.size());
        pack_b_2way(qkv_weight.data(), assets.qkv_weight_packed.data(), kHidden, kQkvDim);
        pack_b_2way(wo_weight.data(), assets.wo_weight_packed.data(), kHidden, kHidden);
        pack_b_2way(w1.data(), assets.w1_packed.data(), kHidden, kFfnHidden);
        pack_b_2way(w3.data(), assets.w3_packed.data(), kHidden, kFfnHidden);
        pack_b_2way(w2.data(), assets.w2_packed.data(), kFfnHidden, kHidden);
        std::cout << "  stage7a_progress load_assets_done  block="
                  << std::setw(2) << std::setfill('0') << block << std::setfill(' ')
                  << " elapsed_ms=" << std::fixed << std::setprecision(3)
                  << elapsed_ms(block_load_begin, Clock::now()) << "\n";
        return assets;
    };

    auto generate_nova_adaln_modulations = [&](std::vector<PackedBlockAssets>& block_assets) {
        std::cout << "\nGenerating Stage8-B Nova AdaLN modulation from embed...\n";
        const auto adaln_begin = Clock::now();
        const std::vector<float> embed = read_binary_exact<float>(dump_embed_path(normalized_dump_root), kHidden);
        std::vector<float> silu_embed;
        compute_silu_embed(embed, silu_embed, team);

        double worst_rmse_ref_std = -1.0;
        int worst_block = -1;
        FloatCheckStats worst_stats;
        for (int block = 0; block < kSwinBlocks; ++block) {
            const std::vector<std::uint16_t> adaln_weight = load_adaln_weight(weight_root, block);
            const std::vector<std::uint16_t> adaln_bias = load_adaln_bias(weight_root, block);
            compute_adaln_modulation_bf16(
                silu_embed,
                adaln_weight,
                adaln_bias,
                block_assets[static_cast<std::size_t>(block)].modulation,
                team);
            if (run_correctness && !stage8d_mode) {
                const std::vector<float> ref =
                    read_binary_exact<float>(dump_block_modulation_path(normalized_dump_root, block), static_cast<std::size_t>(4) * kHidden);
                const FloatCheckStats stats = compare_f32_to_f32(
                    block_assets[static_cast<std::size_t>(block)].modulation.data(),
                    ref.data(),
                    static_cast<std::size_t>(4) * kHidden);
                if (stats.rmse_over_ref_std_pct > worst_rmse_ref_std) {
                    worst_rmse_ref_std = stats.rmse_over_ref_std_pct;
                    worst_block = block;
                    worst_stats = stats;
                }
                if (block == 0 || block == 1 || block == kSwinBlocks - 1) {
                    std::cout << "  stage8b_adaln_check block="
                              << std::setw(2) << std::setfill('0') << block << std::setfill(' ')
                              << " rmse/ref_std=" << std::fixed << std::setprecision(6)
                              << stats.rmse_over_ref_std_pct << "%"
                              << " max_abs=" << stats.max_abs
                              << " p99_abs=" << stats.p99_abs
                              << " nonfinite=" << stats.nonfinite
                              << "\n";
                }
            }
        }
        std::cout << "  static_stage8b_generate_adaln_modulation="
                  << std::fixed << std::setprecision(3)
                  << elapsed_ms(adaln_begin, Clock::now())
                  << " ms (offline/static; not counted in hot total)\n";
        if (run_correctness && !stage8d_mode) {
            std::cout << "  stage8b_adaln_worst_block       block=" << worst_block << "\n";
            print_float_check_line("stage8b_adaln_worst_vs_py", worst_stats);
        }
    };

    std::cout << "\nLoading block0 input and all block assets...\n";
    std::vector<float> input_f32_token;
    std::vector<std::uint16_t> block0_input_token =
        load_f32_dump_as_bf16(dump_block_input_path(normalized_dump_root, 0), hidden_count, team, &input_f32_token);
    std::vector<std::uint16_t> block0_input(hidden_count);
    std::vector<float> input_f32(hidden_count);
    const double adapter_input_bf16_ms =
        run_token_major_to_window_major_adapter(block0_input_token, block0_input, team);
    const double adapter_input_f32_ms =
        run_token_major_to_window_major_adapter(input_f32_token, input_f32, team);
    std::cout << "  offline_block0_token_to_window_input_bf16=" << adapter_input_bf16_ms
              << " ms (dump adapter; not counted in hot total)\n";
    std::cout << "  offline_block0_token_to_window_input_f32=" << adapter_input_f32_ms
              << " ms (check adapter; not counted in hot total)\n";
    print_float_check_line("stage7a_block0_input_quant", compare_f32_to_bf16(input_f32.data(), block0_input.data(), hidden_count));

    std::vector<float> embed;
    std::vector<std::uint16_t> h0_token;
    std::vector<std::uint16_t> final_adaln_weight;
    std::vector<std::uint16_t> final_adaln_bias;
    if (stage8d_mode) {
        std::cout << "  stage8d_progress load_final_assets_begin\n";
        const auto final_assets_begin = Clock::now();
        embed = read_binary_exact<float>(dump_embed_path(normalized_dump_root), kHidden);
        h0_token = load_f32_dump_as_bf16(dump_h0_path(normalized_dump_root), hidden_count, team);
        final_adaln_weight = load_bf16_weight(
            weight_root,
            final_adaln_weight_filename(),
            static_cast<std::size_t>(2) * kHidden * kHidden);
        final_adaln_bias = load_bf16_weight(
            weight_root,
            final_adaln_bias_filename(),
            static_cast<std::size_t>(2) * kHidden);
        std::cout << "  stage8d_progress load_final_assets_done elapsed_ms="
                  << std::fixed << std::setprecision(3)
                  << elapsed_ms(final_assets_begin, Clock::now()) << "\n";
    }

    std::vector<PackedBlockAssets> assets;
    assets.reserve(kSwinBlocks);
    const auto load_assets_begin = Clock::now();
    for (int block = 0; block < kSwinBlocks; ++block) {
        assets.push_back(load_assets(block));
    }
    if (modulation_source == ModulationSource::NovaAdaln) {
        generate_nova_adaln_modulations(assets);
    }
    const auto load_assets_end = Clock::now();
    std::cout << "  static_30block_weight_pack_b_2way=" << elapsed_ms(load_assets_begin, load_assets_end)
              << " ms (offline/static; not counted in hot total)\n";

    std::vector<float> cos_values;
    std::vector<float> sin_values;
    build_freqs(kWindowsTotal, cos_values, sin_values);
    std::vector<float> shifted_last_row_mask;
    build_shifted_last_row_mask(shifted_last_row_mask);
    std::cout << "mask: shifted_last_row_mask nonzero=" << count_nonzero_mask(shifted_last_row_mask)
              << " / " << static_cast<std::size_t>(kPaddedTokens) * kPaddedTokens
              << " applies_to=odd_blocks_last_latitude_window_row\n";

    std::vector<std::uint16_t> norm1_out(hidden_count);
    std::vector<std::uint16_t> shifted_attn_input(hidden_count);
    std::vector<std::uint16_t> fused(hidden_count * 3);
    PackedQkv packed = make_packed_qkv(kWindowsTotal);
    std::vector<std::uint16_t> attn_packed_output(packed_elements(kWindowsTotal));
    std::vector<std::uint16_t> wo_input(hidden_count);
    std::vector<std::uint16_t> attn_windows_output(hidden_count);
    std::vector<std::uint16_t> attn_canonical_output(hidden_count);
    std::vector<std::uint16_t> after_attn(hidden_count);
    std::vector<std::uint16_t> norm2_out(hidden_count);
    std::vector<std::uint16_t> w1_gate(ffn_count);
    std::vector<std::uint16_t> w3_out(ffn_count);
    std::vector<std::uint16_t> ffn_output(hidden_count);
    std::vector<std::uint16_t> ping(hidden_count);
    std::vector<std::uint16_t> pong(hidden_count);
    std::vector<std::vector<std::uint16_t>> block_outputs;
    if (!production_mode) {
        block_outputs.reserve(kSwinBlocks);
        for (int block = 0; block < kSwinBlocks; ++block) {
            block_outputs.emplace_back(hidden_count);
        }
    }
    ProjectionScratch projection_scratch(threads, m_block, std::max(kHidden, kFfnHidden));
    std::vector<PostprocessScratch> post_scratch(static_cast<std::size_t>(threads));
    std::vector<AttentionScratch> attention_scratch(static_cast<std::size_t>(threads));

    auto run_one_block = [&](int block,
                             const std::vector<std::uint16_t>& input,
                             std::vector<std::uint16_t>& output) {
        const PackedBlockAssets& block_assets = assets[static_cast<std::size_t>(block)];
        const float* scale1 = block_assets.modulation.data();
        const float* gate1 = block_assets.modulation.data() + kHidden;
        const float* scale2 = block_assets.modulation.data() + 2 * kHidden;
        const float* gate2 = block_assets.modulation.data() + 3 * kHidden;
        return run_sme_block_flow_window_major(
            input,
            scale1,
            gate1,
            scale2,
            gate2,
            block_assets.norm1_weight,
            block_assets.norm2_weight,
            block_assets.qkv_weight_packed,
            block_assets.wo_weight_packed,
            block_assets.w1_packed,
            block_assets.w3_packed,
            block_assets.w2_packed,
            cos_values,
            sin_values,
            shifted_last_row_mask,
            (block % 2) == 1,
            1,
            m_block,
            team,
            projection_scratch,
            post_scratch,
            attention_scratch,
            post_kernel,
            norm1_out,
            shifted_attn_input,
            fused,
            packed,
            attn_packed_output,
            wo_input,
            attn_windows_output,
            attn_canonical_output,
            after_attn,
            norm2_out,
            w1_gate,
            w3_out,
            ffn_output,
            output);
    };

    auto run_chain_once = [&]() {
        std::array<BlockTimings, kSwinBlocks> timings;
        const std::vector<std::uint16_t>* current_input = &block0_input;
        for (int block = 0; block < kSwinBlocks; ++block) {
            std::cout << "  stage7a_progress run_block_begin block="
                      << std::setw(2) << std::setfill('0') << block << std::setfill(' ')
                      << " shifted=" << (((block % 2) == 1) ? "yes" : "no") << "\n";
            std::vector<std::uint16_t>* output = nullptr;
            if (production_mode) {
                output = (block % 2) == 0 ? &ping : &pong;
            } else {
                output = &block_outputs[static_cast<std::size_t>(block)];
            }
            timings[static_cast<std::size_t>(block)] =
                run_one_block(block, *current_input, *output);
            std::cout << "  stage7a_progress run_block_done  block="
                      << std::setw(2) << std::setfill('0') << block << std::setfill(' ')
                      << " wall_ms=" << std::fixed << std::setprecision(3)
                      << timings[static_cast<std::size_t>(block)].total_ms
                      << " attn_ms=" << timings[static_cast<std::size_t>(block)].attention.total_ms
                      << " ffn_ms=" << timings[static_cast<std::size_t>(block)].ffn.total_ms
                      << "\n";
            current_input = output;
        }
        return timings;
    };

    auto run_chain_once_streaming = [&](std::vector<FloatCheckStats>* errors, double* hot_wall_ms) {
        std::array<BlockTimings, kSwinBlocks> timings;
        double local_hot_wall_ms = 0.0;
        const std::vector<std::uint16_t>* current_input = &block0_input;
        for (int block = 0; block < kSwinBlocks; ++block) {
            std::cout << "  stage7a2_progress run_block_begin block="
                      << std::setw(2) << std::setfill('0') << block << std::setfill(' ')
                      << " shifted=" << (((block % 2) == 1) ? "yes" : "no") << "\n";
            std::vector<std::uint16_t>& output = (block % 2) == 0 ? ping : pong;
            const auto block_begin = Clock::now();
            timings[static_cast<std::size_t>(block)] =
                run_one_block(block, *current_input, output);
            local_hot_wall_ms += elapsed_ms(block_begin, Clock::now());
            std::cout << "  stage7a2_progress run_block_done  block="
                      << std::setw(2) << std::setfill('0') << block << std::setfill(' ')
                      << " wall_ms=" << std::fixed << std::setprecision(3)
                      << timings[static_cast<std::size_t>(block)].total_ms
                      << " attn_ms=" << timings[static_cast<std::size_t>(block)].attention.total_ms
                      << " ffn_ms=" << timings[static_cast<std::size_t>(block)].ffn.total_ms
                      << "\n";
            if (errors != nullptr) {
                std::cout << "  stage7a2_progress check_block_begin block="
                          << std::setw(2) << std::setfill('0') << block << std::setfill(' ') << "\n";
                const auto check_begin = Clock::now();
                std::vector<float> ref_token =
                    read_binary_exact<float>(dump_block_output_path(normalized_dump_root, block), hidden_count);
                std::vector<float> ref_window(hidden_count);
                const double ref_adapter_ms = run_token_major_to_window_major_adapter(ref_token, ref_window, team);
                (void)ref_adapter_ms;
                (*errors)[static_cast<std::size_t>(block)] =
                    compare_bf16_to_f32(output.data(), ref_window.data(), hidden_count);
                std::cout << "  stage7a2_progress check_block_done  block="
                          << std::setw(2) << std::setfill('0') << block << std::setfill(' ')
                          << " elapsed_ms=" << std::fixed << std::setprecision(3)
                          << elapsed_ms(check_begin, Clock::now())
                          << " rmse/ref_std=" << (*errors)[static_cast<std::size_t>(block)].rmse_over_ref_std_pct
                          << "%"
                          << " nonfinite=" << (*errors)[static_cast<std::size_t>(block)].nonfinite
                          << "\n";
            }
            current_input = &output;
        }
        if (hot_wall_ms != nullptr) {
            *hot_wall_ms = local_hot_wall_ms;
        }
        return timings;
    };

    std::cout << "\nRunning warmup chain...\n";
    for (int i = 0; i < warmup; ++i) {
        if (production_mode) {
            (void)run_chain_once_streaming(nullptr, nullptr);
        } else {
            (void)run_chain_once();
        }
    }

    std::array<BlockTimings, kSwinBlocks> block_totals{};
    std::vector<FloatCheckStats> block_errors(static_cast<std::size_t>(kSwinBlocks));
    double chain_wall_ms = 0.0;
    for (int i = 0; i < repeat; ++i) {
        const auto chain_begin = Clock::now();
        std::vector<FloatCheckStats>* streaming_errors =
            (production_mode && run_correctness && !stage8d_mode && i == repeat - 1) ? &block_errors : nullptr;
        double streaming_hot_wall_ms = 0.0;
        const std::array<BlockTimings, kSwinBlocks> iter_timings =
            production_mode ? run_chain_once_streaming(streaming_errors, &streaming_hot_wall_ms) : run_chain_once();
        chain_wall_ms += production_mode ? streaming_hot_wall_ms : elapsed_ms(chain_begin, Clock::now());
        for (int block = 0; block < kSwinBlocks; ++block) {
            accumulate_block_timing(block_totals[static_cast<std::size_t>(block)], iter_timings[static_cast<std::size_t>(block)]);
        }
    }

    const double inv = 1.0 / static_cast<double>(repeat);
    chain_wall_ms *= inv;
    for (int block = 0; block < kSwinBlocks; ++block) {
        scale_block_timing(block_totals[static_cast<std::size_t>(block)], inv);
    }

    std::vector<std::uint16_t> final_block_token_major;
    std::vector<std::uint16_t> stage8d_final_h;
    std::vector<float> stage8d_final_modulation;
    FinalAdalnTimings stage8d_final_timings;
    double stage8d_window_to_token_ms = 0.0;
    FloatCheckStats stage8d_final_stats;

    const std::vector<std::uint16_t>& final_output =
        production_mode ? ((kSwinBlocks % 2) == 1 ? ping : pong) : block_outputs.back();

    if (stage8d_mode) {
        std::cout << "\nStage8-D final AdaLN + h0 residual:\n";
        final_block_token_major.resize(hidden_count);
        stage8d_window_to_token_ms =
            run_window_major_to_token_major_adapter(final_output, final_block_token_major, team);
        stage8d_final_timings = run_final_adaln_residual_bf16(
            embed,
            final_block_token_major,
            h0_token,
            final_adaln_weight,
            final_adaln_bias,
            stage8d_final_h,
            stage8d_final_modulation,
            team);
        print_timing_line("stage8d_window_to_token_final", stage8d_window_to_token_ms);
        print_timing_line("stage8d_final_silu_embed", stage8d_final_timings.silu_ms);
        print_timing_line("stage8d_final_modulation", stage8d_final_timings.modulation_ms);
        print_timing_line("stage8d_final_layernorm_affine_residual", stage8d_final_timings.layernorm_affine_residual_ms);
        print_timing_line("stage8d_final_adaln_residual_total", stage8d_final_timings.total_ms);
        std::cout << "  stage8d_backbone_plus_final_wall "
                  << std::fixed << std::setprecision(6)
                  << chain_wall_ms + stage8d_window_to_token_ms + stage8d_final_timings.total_ms
                  << " ms\n";
        std::cout << "  nonfinite_stage8d_final_h=" << count_nonfinite_bf16(stage8d_final_h) << "\n";
        std::cout << "  checksum_stage8d_final_h=" << sparse_checksum_bf16(stage8d_final_h.data(), stage8d_final_h.size()) << "\n";
        if (run_correctness) {
            const std::vector<float> ref_final_h =
                read_binary_exact<float>(dump_final_h_path(normalized_dump_root), hidden_count);
            stage8d_final_stats = compare_bf16_to_f32(stage8d_final_h.data(), ref_final_h.data(), hidden_count);
            print_float_check_line("stage8d_final_h_vs_py", stage8d_final_stats);
        }
    }

    if (!production_mode && run_correctness) {
        std::cout << "\nCorrectness Curve: Stage7-A per-block output vs PyTorch block output converted to WindowMajor\n";
        for (int block = 0; block < kSwinBlocks; ++block) {
            std::cout << "  stage7a_progress check_block_begin block="
                      << std::setw(2) << std::setfill('0') << block << std::setfill(' ') << "\n";
            const auto check_begin = Clock::now();
            std::vector<float> ref_token =
                read_binary_exact<float>(dump_block_output_path(normalized_dump_root, block), hidden_count);
            std::vector<float> ref_window(hidden_count);
            const double ref_adapter_ms = run_token_major_to_window_major_adapter(ref_token, ref_window, team);
            (void)ref_adapter_ms;
            block_errors[static_cast<std::size_t>(block)] =
                compare_bf16_to_f32(block_outputs[static_cast<std::size_t>(block)].data(), ref_window.data(), hidden_count);
            std::cout << "  stage7a_progress check_block_done  block="
                      << std::setw(2) << std::setfill('0') << block << std::setfill(' ')
                      << " elapsed_ms=" << std::fixed << std::setprecision(3)
                      << elapsed_ms(check_begin, Clock::now())
                      << " rmse/ref_std=" << block_errors[static_cast<std::size_t>(block)].rmse_over_ref_std_pct
                      << "%"
                      << " nonfinite=" << block_errors[static_cast<std::size_t>(block)].nonfinite
                      << "\n";
        }
    } else if (production_mode && run_correctness && !stage8d_mode) {
        std::cout << "\nCorrectness Curve: Stage7-A2 streaming per-block output vs PyTorch block output converted to WindowMajor\n";
    } else if (stage8d_mode && run_correctness) {
        std::cout << "\nCorrectness Curve skipped: Stage8-D uses final_h reference only\n";
    } else {
        std::cout << "\nCorrectness Curve skipped: perf_only mode\n";
    }

    std::cout << "\nFull profiling blocks:\n";
    print_window_major_block_variant("stage7a_block00_nonshifted", block_totals[0], threads);
    print_window_major_block_variant("stage7a_block01_shifted", block_totals[1], threads);
    print_window_major_block_variant("stage7a_block29_shifted", block_totals[29], threads);

    double even_wall = 0.0;
    double odd_wall = 0.0;
    double even_attn = 0.0;
    double odd_attn = 0.0;
    double even_ffn = 0.0;
    double odd_ffn = 0.0;
    double even_softmax = 0.0;
    double odd_softmax = 0.0;
    int even_count = 0;
    int odd_count = 0;
    int slowest_block = 0;
    int fastest_block = 0;
    for (int block = 0; block < kSwinBlocks; ++block) {
        const BlockTimings& timing = block_totals[static_cast<std::size_t>(block)];
        if ((block % 2) == 0) {
            even_wall += timing.total_ms;
            even_attn += timing.attention.total_ms;
            even_ffn += timing.ffn.total_ms;
            even_softmax += timing.attention.attention.softmax_thread_avg_ms;
            ++even_count;
        } else {
            odd_wall += timing.total_ms;
            odd_attn += timing.attention.total_ms;
            odd_ffn += timing.ffn.total_ms;
            odd_softmax += timing.attention.attention.softmax_thread_avg_ms;
            ++odd_count;
        }
        if (timing.total_ms > block_totals[static_cast<std::size_t>(slowest_block)].total_ms) {
            slowest_block = block;
        }
        if (timing.total_ms < block_totals[static_cast<std::size_t>(fastest_block)].total_ms) {
            fastest_block = block;
        }
    }

    std::cout << "\n" << (stage8d_mode ? "Stage8-D" : "Stage7-A") << " compact per-block curve:\n";
    for (int block = 0; block < kSwinBlocks; ++block) {
        const BlockTimings& timing = block_totals[static_cast<std::size_t>(block)];
        const FloatCheckStats& stats = block_errors[static_cast<std::size_t>(block)];
        const AttentionTimings& attn_diag = timing.attention.attention;
        const SoftmaxDiagStats& diag = attn_diag.softmax_diag;
        const double softmax_imbalance =
            attn_diag.softmax_thread_avg_ms > 0.0
                ? attn_diag.softmax_thread_max_ms / attn_diag.softmax_thread_avg_ms
                : 0.0;
        std::cout << "  stage7a_block_summary block=" << std::setw(2) << std::setfill('0') << block
                  << std::setfill(' ')
                  << " shifted=" << (((block % 2) == 1) ? "yes" : "no")
                  << " wall_ms=" << std::fixed << std::setprecision(6) << timing.total_ms
                  << " attn_ms=" << timing.attention.total_ms
                  << " ffn_ms=" << timing.ffn.total_ms
                  << " softmax_avg_ms=" << timing.attention.attention.softmax_thread_avg_ms
                  << " softmax_imbalance=" << softmax_imbalance
                  << " softmax_arg_sampled=" << diag.sampled
                  << " softmax_arg_min=" << (diag.sampled == 0 ? 0.0 : diag.min_arg)
                  << " softmax_arg_max=" << (diag.sampled == 0 ? 0.0 : diag.max_arg)
                  << " softmax_lt20_pct=" << ratio_pct(diag.lt_neg20, diag.sampled)
                  << " softmax_lt40_pct=" << ratio_pct(diag.lt_neg40, diag.sampled)
                  << " softmax_lt80_pct=" << ratio_pct(diag.lt_neg80, diag.sampled)
                  << " softmax_lt100_pct=" << ratio_pct(diag.lt_neg100, diag.sampled)
                  << " softmax_lt700_pct=" << ratio_pct(diag.lt_neg700, diag.sampled);
        if (run_correctness && !stage8d_mode) {
            std::cout << " rmse/ref_std=" << stats.rmse_over_ref_std_pct << "%"
                      << " mean_abs=" << stats.mean_abs
                      << " rmse=" << stats.rmse
                      << " p99_abs=" << stats.p99_abs
                      << " max_abs=" << stats.max_abs
                      << " nonfinite=" << stats.nonfinite;
        } else {
            std::cout << " rmse/ref_std=NA mean_abs=NA rmse=NA p99_abs=NA max_abs=NA nonfinite=NA";
        }
        std::cout << "\n";
    }

    std::cout << "\n" << (stage8d_mode ? "Stage8-D" : "Stage7-A") << " aggregate:\n";
    print_timing_line("stage7a_30block_chain_wall", chain_wall_ms);
    std::cout << "  stage7a_sum_block_wall          " << std::fixed << std::setprecision(6)
              << even_wall + odd_wall << " ms\n";
    std::cout << "  stage7a_even_avg_wall           " << even_wall / static_cast<double>(even_count) << " ms\n";
    std::cout << "  stage7a_odd_avg_wall            " << odd_wall / static_cast<double>(odd_count) << " ms\n";
    std::cout << "  stage7a_even_avg_attn           " << even_attn / static_cast<double>(even_count) << " ms\n";
    std::cout << "  stage7a_odd_avg_attn            " << odd_attn / static_cast<double>(odd_count) << " ms\n";
    std::cout << "  stage7a_even_avg_ffn            " << even_ffn / static_cast<double>(even_count) << " ms\n";
    std::cout << "  stage7a_odd_avg_ffn             " << odd_ffn / static_cast<double>(odd_count) << " ms\n";
    std::cout << "  stage7a_even_avg_softmax        " << even_softmax / static_cast<double>(even_count) << " ms\n";
    std::cout << "  stage7a_odd_avg_softmax         " << odd_softmax / static_cast<double>(odd_count) << " ms\n";
    std::cout << "  stage7a_slowest_block           block=" << slowest_block
              << " wall_ms=" << block_totals[static_cast<std::size_t>(slowest_block)].total_ms << "\n";
    std::cout << "  stage7a_fastest_block           block=" << fastest_block
              << " wall_ms=" << block_totals[static_cast<std::size_t>(fastest_block)].total_ms << "\n";
    std::cout << "  nonfinite_final_block_output=" << count_nonfinite_bf16(final_output) << "\n";
    std::cout << "  checksum_stage7a_block29_output=" << std::fixed << std::setprecision(6)
              << sparse_checksum_bf16(final_output.data(), final_output.size()) << "\n";
    if (stage8d_mode) {
        std::cout << "  stage8d_backbone_plus_final_wall "
                  << chain_wall_ms + stage8d_window_to_token_ms + stage8d_final_timings.total_ms
                  << " ms\n";
    }

    if (run_correctness && !stage8d_mode) {
        std::cout << "\nDetailed correctness blocks:\n";
        print_float_check_line("stage7a_block00_vs_py", block_errors[0]);
        print_float_check_line("stage7a_block01_vs_py", block_errors[1]);
        print_float_check_line("stage7a_block29_vs_py", block_errors[29]);
    } else if (run_correctness && stage8d_mode) {
        std::cout << "\nDetailed correctness final:\n";
        print_float_check_line("stage8d_final_h_vs_py", stage8d_final_stats);
    }

    g_benchmark_sink += sparse_checksum_bf16(final_output.data(), final_output.size());
    if (!stage8d_final_h.empty()) {
        g_benchmark_sink += sparse_checksum_bf16(stage8d_final_h.data(), stage8d_final_h.size());
    }
    std::cout << "\ng_sink=" << std::fixed << std::setprecision(6) << g_benchmark_sink << "\n";
    return 0;
#endif
}

int run_stage10a_decoder_full_flow_mode(int argc, char** argv) {
    std::cout << std::unitbuf;
    std::filesystem::path stage9a_dump_root = "dump/stage9_a/py_ref/latest";
    if (argc > 2) {
        stage9a_dump_root = argv[2];
    }
    std::filesystem::path stage9b_dump_root = "dump/stage9_b/py_ref/latest";
    if (argc > 3) {
        stage9b_dump_root = argv[3];
    }
    std::filesystem::path embed_dump_root = "dump/stage8_d/py_ref/latest";
    if (argc > 4) {
        embed_dump_root = argv[4];
    }
    std::filesystem::path weight_root = ".";
    if (argc > 5) {
        weight_root = argv[5];
    }
    int repeat = 1;
    if (argc > 6) {
        repeat = std::max(1, std::atoi(argv[6]));
    }
    int warmup = 0;
    if (argc > 7) {
        warmup = std::max(0, std::atoi(argv[7]));
    }
    int threads = 36;
    if (argc > 8) {
        threads = std::max(1, std::atoi(argv[8]));
    }
    int m_block = 64;
    if (argc > 9) {
        m_block = std::max(64, std::atoi(argv[9]));
    }

    PostprocessKernel post_kernel =
#if FUXI_NOVA_ENABLE_SVE
        PostprocessKernel::Sve;
#else
        PostprocessKernel::Scalar;
#endif
    if (argc > 10 && !parse_post_mode(argv[10], post_kernel)) {
        std::cout << "Invalid post mode='" << argv[10] << "'. Expected scalar or sve.\n";
        return 1;
    }
    if (post_kernel == PostprocessKernel::Sve && !FUXI_NOVA_ENABLE_SVE) {
        std::cout << "Invalid post mode='sve': rebuild with -DFUXI_NOVA_ENABLE_SVE=ON.\n";
        return 1;
    }
    bool run_correctness = true;
    if (argc > 11) {
        const std::string check_mode = argv[11];
        if (check_mode == "check" || check_mode == "correctness") {
            run_correctness = true;
        } else if (check_mode == "perf" || check_mode == "perf_only" || check_mode == "nocheck") {
            run_correctness = false;
        } else {
            std::cout << "Invalid Stage10-A correctness mode='" << check_mode
                      << "'. Expected check/correctness or perf/perf_only/nocheck.\n";
            return 1;
        }
    }
    std::string embed_source = "dynamic";
    if (argc > 12) {
        embed_source = argv[12];
    }
    const bool valid_dynamic_source =
        (embed_source == "dynamic" || embed_source == "cpp" || embed_source == "timestep");
    const bool valid_dump_source =
        (embed_source == "dump" || embed_source == "py_dump" || embed_source == "pydump");
    const bool use_dynamic_embed =
        valid_dynamic_source || !valid_dump_source;
    if (!valid_dynamic_source && !valid_dump_source) {
        std::cout << "Invalid Stage10-A embed source='" << embed_source
                  << "'. Expected dynamic or dump.\n";
        return 1;
    }
    double timestep_hour = 0.0;
    if (argc > 13) {
        timestep_hour = std::atof(argv[13]);
    }
    double timestep_doy = 256.0 / 365.0;
    if (argc > 14) {
        timestep_doy = std::atof(argv[14]);
    }
    double timestep_step = 0.0;
    if (argc > 15) {
        timestep_step = std::atof(argv[15]);
    }

    const int patch_k_raw = kInputChannels * kPatch * kPatch;
    const int patch_k = (patch_k_raw + 1) & ~1;
    const int const_k = kConstChannels * kPatch * kPatch;
    const int slices = kWindowsTotal * kHeads;
    threads = std::min(threads, std::max(1, std::max(kTokens / m_block, slices)));

    std::cout << "FuxiNova Stage10-A decoder core full-flow bench\n";
    std::cout << "pipeline: input_reset+const -> GEMM patch/const embed -> TokenMajor-to-WindowMajor -> 30 Nova SwinBlocks -> final AdaLN+h0 -> split deconv -> pred_output comparison\n";
    std::cout << "scope: decoder core only; excludes 70/85 outer channel glue, sst fix, unnormalize and file I/O adapters\n";
    std::cout << "stage9a_dump_root=" << stage9a_dump_root
              << " stage9b_dump_root=" << stage9b_dump_root
              << " embed_dump_root=" << embed_dump_root
              << " weight_root=" << weight_root << "\n";
    std::cout << "repeat=" << repeat
              << " warmup=" << warmup
              << " threads=" << threads
              << " m_block=" << m_block
              << " post=" << postprocess_kernel_name(post_kernel)
              << " correctness=" << (run_correctness ? "check" : "perf_only")
              << " embed_source=" << (use_dynamic_embed ? "dynamic" : "dump")
              << " hour=" << timestep_hour
              << " doy=" << timestep_doy
              << " step=" << timestep_step
              << " silu_impl=" << fuxi_nova::silu_selected_name()
              << "\n";
    std::cout << "build: SVE=" << (FUXI_NOVA_ENABLE_SVE ? "ON" : "OFF")
              << " SME=" << (FUXI_NOVA_ENABLE_SME ? "ON" : "OFF")
              << " SME_OPENMP_WORKER=" << (FUXI_NOVA_USE_OPENMP ? "ON" : "OFF") << "\n";
    print_size_summary(kWindowsTotal, threads, true);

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
    if (!check_sme_projection_shape(kTokens, m_block, kHidden, patch_k, sme_info.svcntw, shape_reason)) {
        std::cout << "patch Conv2d SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }
    if (!check_sme_projection_shape(kTokens, m_block, kHidden, const_k, sme_info.svcntw, shape_reason)) {
        std::cout << "const Conv2d SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }
    if (!check_sme_projection_shape(kTokens, m_block, kQkvDim, kHidden, sme_info.svcntw, shape_reason)) {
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
    if (!check_sme_projection_shape(kTokens, m_block, kHidden, kHidden, sme_info.svcntw, shape_reason)) {
        std::cout << "Wo/W2 projection SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }
    if (!check_sme_projection_shape(kTokens, m_block, kFfnHidden, kHidden, sme_info.svcntw, shape_reason)) {
        std::cout << "FFN W1/W3 projection SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }
    if (!check_sme_projection_shape(kTokens, m_block, kUpperChannels * kDeconvKernel * kDeconvKernel, kHidden, sme_info.svcntw, shape_reason)) {
        std::cout << "upper deconv SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }
    if (!check_sme_projection_shape(kTokens, m_block, kLowerChannels * kDeconvKernel * kDeconvKernel, kHidden, sme_info.svcntw, shape_reason)) {
        std::cout << "lower deconv SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }

    struct PackedBlockAssets {
        std::vector<float> modulation;
        std::vector<std::uint16_t> norm1_weight;
        std::vector<std::uint16_t> norm2_weight;
        std::vector<std::uint16_t> qkv_weight_packed;
        std::vector<std::uint16_t> wo_weight_packed;
        std::vector<std::uint16_t> w1_packed;
        std::vector<std::uint16_t> w3_packed;
        std::vector<std::uint16_t> w2_packed;
        std::vector<std::uint16_t> adaln_weight;
        std::vector<std::uint16_t> adaln_bias;
    };

    ThreadTeam team(threads);
    const std::filesystem::path stage9a_root = normalize_dump_root(stage9a_dump_root);
    const std::filesystem::path stage9b_root = normalize_dump_root(stage9b_dump_root);
    std::filesystem::path embed_root;
    if (run_correctness || !use_dynamic_embed) {
        embed_root = normalize_dump_root(embed_dump_root);
    }
    const std::size_t hidden_count = static_cast<std::size_t>(kTokens) * kHidden;
    const std::size_t ffn_count = static_cast<std::size_t>(kTokens) * kFfnHidden;
    const std::size_t input_count = static_cast<std::size_t>(kInputChannels) * kImageH * kImageW;
    const std::size_t const_count = static_cast<std::size_t>(kConstChannels) * kImageH * kImageW;
    const std::size_t output_count = static_cast<std::size_t>(kOutputChannels) * kImageH * kImageW;

    std::cout << "\nLoading Stage10-A dump inputs...\n";
    const auto dump_load_begin = Clock::now();
    std::vector<float> decoder_input = read_binary_exact<float>(dump_stage9a_input_path(stage9a_root), input_count);
    std::vector<float> const_input = read_binary_exact<float>(dump_stage9a_const_path(stage9a_root), const_count);
    std::vector<float> embed_ref;
    if (run_correctness || !use_dynamic_embed) {
        embed_ref = read_binary_exact<float>(dump_embed_path(embed_root), kHidden);
    }
    std::cout << "  static_stage10a_load_input_const"
              << ((run_correctness || !use_dynamic_embed) ? "_embed_ref" : "")
              << "="
              << std::fixed << std::setprecision(3)
              << elapsed_ms(dump_load_begin, Clock::now())
              << " ms (offline/static; not counted in hot total)\n";

    std::cout << "\nLoading and packing Stage10-A weights...\n";
    const auto static_begin = Clock::now();
    const auto patch_w = load_bf16_weight(weight_root, "decoder_patch_embed_input_proj_weight.bin", static_cast<std::size_t>(kHidden) * kInputChannels * kPatch * kPatch);
    const auto patch_b = load_bf16_weight(weight_root, "decoder_patch_embed_input_proj_bias.bin", kHidden);
    const auto patch_norm = load_f32_weight_required(weight_root, "decoder_patch_embed_norm_weight.bin", kHidden);
    const auto const_w = load_bf16_weight(weight_root, "decoder_const_embed_proj_weight.bin", static_cast<std::size_t>(kHidden) * kConstChannels * kPatch * kPatch);
    const auto const_b = load_bf16_weight(weight_root, "decoder_const_embed_proj_bias.bin", kHidden);
    const auto const_norm = load_f32_weight_required(weight_root, "decoder_const_embed_norm_weight.bin", kHidden);
    TimestepEmbedWeights step_embed_weights;
    TimestepEmbedWeights hour_embed_weights;
    TimestepEmbedWeights doy_embed_weights;
    if (use_dynamic_embed) {
        step_embed_weights = load_timestep_embed_weights(weight_root, "step", false);
        hour_embed_weights = load_timestep_embed_weights(weight_root, "hour", true);
        doy_embed_weights = load_timestep_embed_weights(weight_root, "doy", true);
    }

    const auto patch_weight_packed = pack_conv_weight_for_sme(patch_w, kInputChannels, kHidden, kPatch, kPatch, patch_k);
    const auto const_weight_packed = pack_conv_weight_for_sme(const_w, kConstChannels, kHidden, kPatch, kPatch, const_k);

    const auto upper_w = load_bf16_weight(weight_root, "decoder_pred_layer_upper_head_deconv_weight.bin", static_cast<std::size_t>(kHidden) * kUpperChannels * kDeconvKernel * kDeconvKernel);
    const auto upper_b = load_bf16_weight(weight_root, "decoder_pred_layer_upper_head_deconv_bias.bin", kUpperChannels);
    const auto lower_w = load_bf16_weight(weight_root, "decoder_pred_layer_lower_head_deconv_weight.bin", static_cast<std::size_t>(kHidden) * kLowerChannels * kDeconvKernel * kDeconvKernel);
    const auto lower_b = load_bf16_weight(weight_root, "decoder_pred_layer_lower_head_deconv_bias.bin", kLowerChannels);
    const auto upper_weight_packed = pack_deconv_weight_for_sme(upper_w, kHidden, kUpperChannels, kDeconvKernel, kDeconvKernel);
    const auto lower_weight_packed = pack_deconv_weight_for_sme(lower_w, kHidden, kLowerChannels, kDeconvKernel, kDeconvKernel);

    auto load_block_assets = [&](int block) {
        std::cout << "  stage10a_progress load_block_assets_begin block="
                  << std::setw(2) << std::setfill('0') << block << std::setfill(' ') << "\n";
        const auto block_load_begin = Clock::now();
        PackedBlockAssets assets;
        assets.norm1_weight = load_norm_weight(weight_root, block, "norm1");
        assets.norm2_weight = load_norm_weight(weight_root, block, "norm2");
        std::vector<std::uint16_t> qkv_weight = load_qkv_weight_transposed(weight_root, block);
        std::vector<std::uint16_t> wo_weight = load_wo_weight_transposed(weight_root, block);
        std::vector<std::uint16_t> w1 = load_ffn_weight_transposed(weight_root, block, "w1");
        std::vector<std::uint16_t> w3 = load_ffn_weight_transposed(weight_root, block, "w3");
        std::vector<std::uint16_t> w2 = load_ffn_weight_transposed(weight_root, block, "w2");
        assets.adaln_weight = load_adaln_weight(weight_root, block);
        assets.adaln_bias = load_adaln_bias(weight_root, block);
        assets.qkv_weight_packed.resize(qkv_weight.size());
        assets.wo_weight_packed.resize(wo_weight.size());
        assets.w1_packed.resize(w1.size());
        assets.w3_packed.resize(w3.size());
        assets.w2_packed.resize(w2.size());
        pack_b_2way(qkv_weight.data(), assets.qkv_weight_packed.data(), kHidden, kQkvDim);
        pack_b_2way(wo_weight.data(), assets.wo_weight_packed.data(), kHidden, kHidden);
        pack_b_2way(w1.data(), assets.w1_packed.data(), kHidden, kFfnHidden);
        pack_b_2way(w3.data(), assets.w3_packed.data(), kHidden, kFfnHidden);
        pack_b_2way(w2.data(), assets.w2_packed.data(), kFfnHidden, kHidden);
        std::cout << "  stage10a_progress load_block_assets_done  block="
                  << std::setw(2) << std::setfill('0') << block << std::setfill(' ')
                  << " elapsed_ms=" << std::fixed << std::setprecision(3)
                  << elapsed_ms(block_load_begin, Clock::now()) << "\n";
        return assets;
    };

    std::vector<PackedBlockAssets> assets;
    assets.reserve(kSwinBlocks);
    for (int block = 0; block < kSwinBlocks; ++block) {
        assets.push_back(load_block_assets(block));
    }

    const auto final_adaln_weight = load_bf16_weight(weight_root, final_adaln_weight_filename(), static_cast<std::size_t>(2) * kHidden * kHidden);
    const auto final_adaln_bias = load_bf16_weight(weight_root, final_adaln_bias_filename(), static_cast<std::size_t>(2) * kHidden);
    std::cout << "  static_stage10a_weight_pack="
              << std::fixed << std::setprecision(3)
              << elapsed_ms(static_begin, Clock::now())
              << " ms (offline/static; not counted in hot total)\n";

    std::vector<const std::uint16_t*> adaln_weight_ptrs(kSwinBlocks);
    std::vector<const std::uint16_t*> adaln_bias_ptrs(kSwinBlocks);
    std::vector<float*> adaln_modulation_ptrs(kSwinBlocks);
    for (int block = 0; block < kSwinBlocks; ++block) {
        PackedBlockAssets& block_assets = assets[static_cast<std::size_t>(block)];
        adaln_weight_ptrs[static_cast<std::size_t>(block)] = block_assets.adaln_weight.data();
        adaln_bias_ptrs[static_cast<std::size_t>(block)] = block_assets.adaln_bias.data();
        block_assets.modulation.resize(static_cast<std::size_t>(4) * kHidden);
        adaln_modulation_ptrs[static_cast<std::size_t>(block)] = block_assets.modulation.data();
    }
    std::vector<fuxi_nova::model::sme::SwinBlockParameterView> block_parameter_views(
        static_cast<std::size_t>(kSwinBlocks));
    for (int block = 0; block < kSwinBlocks; ++block) {
        const PackedBlockAssets& block_assets = assets[static_cast<std::size_t>(block)];
        block_parameter_views[static_cast<std::size_t>(block)] =
            fuxi_nova::model::sme::SwinBlockParameterView{
                block_assets.modulation.data(),
                block_assets.norm1_weight.data(),
                block_assets.norm2_weight.data(),
                block_assets.qkv_weight_packed.data(),
                block_assets.wo_weight_packed.data(),
                block_assets.w1_packed.data(),
                block_assets.w3_packed.data(),
                block_assets.w2_packed.data(),
            };
    }
    std::vector<float> adaln_silu_workspace(kHidden);
    auto generate_block_adaln_modulations = [&](const std::vector<float>& embed) {
        return fuxi_nova::generate_block_adaln_modulations_bf16(
            fuxi_nova::BlockAdalnModulationArgs{
                embed.data(),
                adaln_weight_ptrs.data(),
                adaln_bias_ptrs.data(),
                adaln_modulation_ptrs.data(),
                kSwinBlocks,
                adaln_silu_workspace.data(),
            },
            team);
    };

    std::vector<float> cos_values;
    std::vector<float> sin_values;
    build_freqs(kWindowsTotal, cos_values, sin_values);
    std::vector<float> shifted_last_row_mask;
    build_shifted_last_row_mask(shifted_last_row_mask);
    std::vector<float> embed = use_dynamic_embed ? std::vector<float>(kHidden, 0.0f) : embed_ref;

    std::vector<std::uint16_t> patch_im2col(static_cast<std::size_t>(kTokens) * patch_k);
    std::vector<std::uint16_t> const_im2col(static_cast<std::size_t>(kTokens) * const_k);
    std::vector<std::uint16_t> patch_gemm(hidden_count);
    std::vector<std::uint16_t> const_gemm(hidden_count);
    std::vector<std::uint16_t> patch_middle(hidden_count);
    std::vector<std::uint16_t> const_middle(hidden_count);
    std::vector<std::uint16_t> h0(hidden_count);
    std::vector<std::uint16_t> const_embed(hidden_count);
    std::vector<std::uint16_t> h_start(hidden_count);
    std::vector<std::uint16_t> block_hidden(hidden_count);
    std::vector<std::uint16_t> norm1_out(hidden_count);
    std::vector<std::uint16_t> shifted_attn_input(hidden_count);
    std::vector<std::uint16_t> fused(hidden_count * 3);
    PackedQkv packed = make_packed_qkv(kWindowsTotal);
    std::vector<std::uint16_t> attn_packed_output(packed_elements(kWindowsTotal));
    std::vector<std::uint16_t> wo_input(hidden_count);
    std::vector<std::uint16_t> attn_windows_output(hidden_count);
    std::vector<std::uint16_t> attn_canonical_output(hidden_count);
    std::vector<std::uint16_t> after_attn(hidden_count);
    std::vector<std::uint16_t> norm2_out(hidden_count);
    std::vector<std::uint16_t> w1_gate(ffn_count);
    std::vector<std::uint16_t> w3_out(ffn_count);
    std::vector<std::uint16_t> ffn_output(hidden_count);
    std::vector<std::uint16_t> fallback_ping;
    std::vector<std::uint16_t> fallback_pong;
    if (post_kernel != PostprocessKernel::Scalar) {
        fallback_ping.resize(hidden_count);
        fallback_pong.resize(hidden_count);
    }
    std::vector<std::uint16_t> final_block_token_major(hidden_count);
    std::vector<std::uint16_t> final_h(hidden_count);
    std::vector<float> final_modulation;
    std::vector<std::uint16_t> upper_gemm(static_cast<std::size_t>(kTokens) * kUpperChannels * kDeconvKernel * kDeconvKernel);
    std::vector<std::uint16_t> lower_gemm(static_cast<std::size_t>(kTokens) * kLowerChannels * kDeconvKernel * kDeconvKernel);
    std::vector<float> pred_output(output_count, 0.0f);
    ProjectionScratch projection_scratch(threads, m_block, std::max(patch_k, kFfnHidden));
    std::vector<PostprocessScratch> post_scratch(static_cast<std::size_t>(threads));
    std::vector<AttentionScratch> attention_scratch(static_cast<std::size_t>(threads));
    std::vector<fuxi_nova::model::sme::AttentionPipelineScratchView> attention_pipeline_scratch(
        static_cast<std::size_t>(threads));
    for (int tid = 0; tid < threads; ++tid) {
        PostprocessScratch& post = post_scratch[static_cast<std::size_t>(tid)];
        AttentionScratch& attention = attention_scratch[static_cast<std::size_t>(tid)];
        attention_pipeline_scratch[static_cast<std::size_t>(tid)] =
            fuxi_nova::model::sme::AttentionPipelineScratchView{
                fuxi_nova::RopePackScratchView{
                    post.q.data(),
                    post.k.data(),
                    post.v.data(),
                },
                fuxi_nova::model::sme::AttentionCoreScratchView{
                    attention.q_packed.data(),
                    attention.kt_rowmajor.data(),
                    attention.kt_packed.data(),
                    attention.v_packed.data(),
                    attention.s.data(),
                    attention.p.data(),
                    attention.p_packed.data(),
                    attention.softmax_scratch.data(),
                },
            };
    }

    auto run_one_block = [&](int block,
                             const std::vector<std::uint16_t>& input,
                             std::vector<std::uint16_t>& output) {
        const PackedBlockAssets& block_assets = assets[static_cast<std::size_t>(block)];
        const float* scale1 = block_assets.modulation.data();
        const float* gate1 = block_assets.modulation.data() + kHidden;
        const float* scale2 = block_assets.modulation.data() + 2 * kHidden;
        const float* gate2 = block_assets.modulation.data() + 3 * kHidden;
        return run_sme_block_flow_window_major(
            input,
            scale1,
            gate1,
            scale2,
            gate2,
            block_assets.norm1_weight,
            block_assets.norm2_weight,
            block_assets.qkv_weight_packed,
            block_assets.wo_weight_packed,
            block_assets.w1_packed,
            block_assets.w3_packed,
            block_assets.w2_packed,
            cos_values,
            sin_values,
            shifted_last_row_mask,
            (block % 2) == 1,
            1,
            m_block,
            team,
            projection_scratch,
            post_scratch,
            attention_scratch,
            post_kernel,
            norm1_out,
            shifted_attn_input,
            fused,
            packed,
            attn_packed_output,
            wo_input,
            attn_windows_output,
            attn_canonical_output,
            after_attn,
            norm2_out,
            w1_gate,
            w3_out,
            ffn_output,
            output);
    };

    Stage10ConvTimings patch_total;
    Stage10ConvTimings const_total;
    FinalAdalnTimings final_total;
    Stage10DeconvTimings upper_deconv_total;
    Stage10DeconvTimings lower_deconv_total;
    std::array<BlockTimings, kSwinBlocks> block_totals{};
    double timestep_embed_total = 0.0;
    double block_adaln_modulation_total = 0.0;
    double h_add_total = 0.0;
    double initial_token_to_window_total = 0.0;
    double chain_wall_total = 0.0;
    double final_window_to_token_total = 0.0;
    double full_wall_total = 0.0;

    std::cout << "\nRunning Stage10-A full decoder flow...\n";
    for (int iter = 0; iter < warmup + repeat; ++iter) {
        const bool measured = iter >= warmup;
        std::cout << (measured ? "Measured" : "Warmup") << " iteration " << iter << "\n";
        const auto iter_begin = Clock::now();
        double timestep_embed_ms = 0.0;
        if (use_dynamic_embed) {
            timestep_embed_ms = generate_timestep_embed(
                timestep_hour,
                timestep_doy,
                timestep_step,
                step_embed_weights,
                hour_embed_weights,
                doy_embed_weights,
                embed,
                team);
        }
        const double block_adaln_ms = generate_block_adaln_modulations(embed);
        std::cout << "  stage10a_timestep_embed          " << timestep_embed_ms << " ms\n";
        std::cout << "  stage10a_block_adaln_modulation  " << block_adaln_ms << " ms\n";
        const Stage10ConvTimings patch_t = run_stage10_conv_embed(
            "stage10a_patch",
            decoder_input.data(),
            kInputChannels,
            patch_k,
            patch_weight_packed,
            patch_b,
            patch_norm,
            patch_im2col,
            patch_gemm,
            patch_middle,
            h0,
            m_block,
            team,
            projection_scratch);
        const Stage10ConvTimings const_t = run_stage10_conv_embed(
            "stage10a_const",
            const_input.data(),
            kConstChannels,
            const_k,
            const_weight_packed,
            const_b,
            const_norm,
            const_im2col,
            const_gemm,
            const_middle,
            const_embed,
            m_block,
            team,
            projection_scratch);
        const double h_add_ms = add_bf16_vectors(h0, const_embed, h_start, team);
        std::cout << "  stage10a_h0_plus_const          " << h_add_ms << " ms\n";

        const double token_to_window_ms = run_token_major_to_window_major_adapter(h_start, block_hidden, team);
        std::cout << "  stage10a_initial_token_to_window " << token_to_window_ms << " ms\n";

        std::array<BlockTimings, kSwinBlocks> iter_block_timings{};
        double chain_ms = 0.0;
        if (post_kernel == PostprocessKernel::Scalar) {
            std::array<fuxi_nova::model::sme::SwinBlockSmeTimings, kSwinBlocks> production_block_timings{};
            const fuxi_nova::model::sme::SwinBlockChainSmeTimings chain_timing =
                fuxi_nova::model::sme::run_swin_block_chain_window_major(
                    fuxi_nova::model::sme::SwinBlockChainSmeArgs{
                        block_hidden.data(),
                        block_parameter_views.data(),
                        kSwinBlocks,
                        cos_values.data(),
                        sin_values.data(),
                        shifted_last_row_mask.data(),
                        fuxi_nova::model::sme::SwinBlockWorkspaceView{
                            norm1_out.data(),
                            shifted_attn_input.data(),
                            fused.data(),
                            fuxi_nova::PackedQkvView{
                                packed.q.data(),
                                packed.k.data(),
                                packed.v.data(),
                                kWindowsTotal,
                            },
                            attn_packed_output.data(),
                            wo_input.data(),
                            attn_windows_output.data(),
                            attn_canonical_output.data(),
                            after_attn.data(),
                            norm2_out.data(),
                            w1_gate.data(),
                            w3_out.data(),
                            ffn_output.data(),
                        },
                        production_block_timings.data(),
                        kTokens,
                        kWindowsTotal,
                        m_block,
                        true,
                        print_swin_block_chain_progress,
                        "stage10a",
                    },
                    team,
                    projection_scratch.ptrs.data(),
                    attention_pipeline_scratch.data());
            chain_ms = chain_timing.total_ms;
            for (int block = 0; block < kSwinBlocks; ++block) {
                iter_block_timings[static_cast<std::size_t>(block)] =
                    to_bench_block_timings(production_block_timings[static_cast<std::size_t>(block)]);
            }
        } else {
            const auto chain_begin = Clock::now();
            const std::vector<std::uint16_t>* current_input = &block_hidden;
            for (int block = 0; block < kSwinBlocks; ++block) {
                std::cout << "  stage10a_progress run_block_begin block="
                          << std::setw(2) << std::setfill('0') << block << std::setfill(' ')
                          << " shifted=" << (((block % 2) == 1) ? "yes" : "no") << "\n";
                std::vector<std::uint16_t>& output = (block % 2) == 0 ? fallback_ping : fallback_pong;
                iter_block_timings[static_cast<std::size_t>(block)] =
                    run_one_block(block, *current_input, output);
                std::cout << "  stage10a_progress run_block_done  block="
                          << std::setw(2) << std::setfill('0') << block << std::setfill(' ')
                          << " wall_ms=" << std::fixed << std::setprecision(3)
                          << iter_block_timings[static_cast<std::size_t>(block)].total_ms
                          << " attn_ms=" << iter_block_timings[static_cast<std::size_t>(block)].attention.total_ms
                          << " ffn_ms=" << iter_block_timings[static_cast<std::size_t>(block)].ffn.total_ms
                          << "\n";
                current_input = &output;
            }
            chain_ms = elapsed_ms(chain_begin, Clock::now());
        }

        const std::vector<std::uint16_t>& final_block_output =
            post_kernel == PostprocessKernel::Scalar
                ? block_hidden
                : ((kSwinBlocks % 2) == 1 ? fallback_ping : fallback_pong);
        const double window_to_token_ms =
            run_window_major_to_token_major_adapter(final_block_output, final_block_token_major, team);
        std::cout << "  stage10a_final_window_to_token   " << window_to_token_ms << " ms\n";

        const FinalAdalnTimings final_t = run_final_adaln_residual_bf16(
            embed,
            final_block_token_major,
            h0,
            final_adaln_weight,
            final_adaln_bias,
            final_h,
            final_modulation,
            team);
        print_timing_line("stage10a_final_silu_embed", final_t.silu_ms);
        print_timing_line("stage10a_final_modulation", final_t.modulation_ms);
        print_timing_line("stage10a_final_layernorm_affine_residual", final_t.layernorm_affine_residual_ms);
        print_timing_line("stage10a_final_adaln_residual_total", final_t.total_ms);

        const Stage10DeconvTimings upper_t = run_stage10_deconv_head(
            "stage10a_deconv_upper",
            final_h,
            upper_weight_packed,
            upper_b,
            kUpperChannels,
            0,
            upper_gemm,
            pred_output,
            m_block,
            team,
            projection_scratch);
        const Stage10DeconvTimings lower_t = run_stage10_deconv_head(
            "stage10a_deconv_lower",
            final_h,
            lower_weight_packed,
            lower_b,
            kLowerChannels,
            kUpperChannels,
            lower_gemm,
            pred_output,
            m_block,
            team,
            projection_scratch);

        const double iter_wall_ms = elapsed_ms(iter_begin, Clock::now());
        std::cout << "  stage10a_iter_full_wall          " << iter_wall_ms << " ms\n";
        if (measured) {
            timestep_embed_total += timestep_embed_ms;
            block_adaln_modulation_total += block_adaln_ms;
            patch_total.im2col_ms += patch_t.im2col_ms;
            patch_total.gemm_ms += patch_t.gemm_ms;
            patch_total.bias_ms += patch_t.bias_ms;
            patch_total.layernorm_ms += patch_t.layernorm_ms;
            const_total.im2col_ms += const_t.im2col_ms;
            const_total.gemm_ms += const_t.gemm_ms;
            const_total.bias_ms += const_t.bias_ms;
            const_total.layernorm_ms += const_t.layernorm_ms;
            h_add_total += h_add_ms;
            initial_token_to_window_total += token_to_window_ms;
            chain_wall_total += chain_ms;
            final_window_to_token_total += window_to_token_ms;
            final_total.silu_ms += final_t.silu_ms;
            final_total.modulation_ms += final_t.modulation_ms;
            final_total.layernorm_affine_residual_ms += final_t.layernorm_affine_residual_ms;
            final_total.total_ms += final_t.total_ms;
            upper_deconv_total.gemm_ms += upper_t.gemm_ms;
            upper_deconv_total.scatter_ms += upper_t.scatter_ms;
            lower_deconv_total.gemm_ms += lower_t.gemm_ms;
            lower_deconv_total.scatter_ms += lower_t.scatter_ms;
            full_wall_total += iter_wall_ms;
            for (int block = 0; block < kSwinBlocks; ++block) {
                accumulate_block_timing(block_totals[static_cast<std::size_t>(block)], iter_block_timings[static_cast<std::size_t>(block)]);
            }
        }
    }

    const double inv = 1.0 / static_cast<double>(repeat);
    timestep_embed_total *= inv;
    block_adaln_modulation_total *= inv;
    patch_total.im2col_ms *= inv;
    patch_total.gemm_ms *= inv;
    patch_total.bias_ms *= inv;
    patch_total.layernorm_ms *= inv;
    const_total.im2col_ms *= inv;
    const_total.gemm_ms *= inv;
    const_total.bias_ms *= inv;
    const_total.layernorm_ms *= inv;
    h_add_total *= inv;
    initial_token_to_window_total *= inv;
    chain_wall_total *= inv;
    final_window_to_token_total *= inv;
    final_total.silu_ms *= inv;
    final_total.modulation_ms *= inv;
    final_total.layernorm_affine_residual_ms *= inv;
    final_total.total_ms *= inv;
    upper_deconv_total.gemm_ms *= inv;
    upper_deconv_total.scatter_ms *= inv;
    lower_deconv_total.gemm_ms *= inv;
    lower_deconv_total.scatter_ms *= inv;
    full_wall_total *= inv;
    for (int block = 0; block < kSwinBlocks; ++block) {
        scale_block_timing(block_totals[static_cast<std::size_t>(block)], inv);
    }

    std::cout << "\nStage10-A aggregate:\n";
    print_timing_line("stage10a_timestep_embed_total", timestep_embed_total);
    print_timing_line("stage10a_block_adaln_modulation_total", block_adaln_modulation_total);
    print_timing_line("stage10a_patch_embed_total", patch_total.total_ms());
    print_timing_line("stage10a_const_embed_total", const_total.total_ms());
    print_timing_line("stage10a_h0_plus_const", h_add_total);
    print_timing_line("stage10a_initial_token_to_window", initial_token_to_window_total);
    print_timing_line("stage10a_30block_chain_wall", chain_wall_total);
    print_timing_line("stage10a_final_window_to_token", final_window_to_token_total);
    print_timing_line("stage10a_final_adaln_residual_total", final_total.total_ms);
    print_timing_line("stage10a_deconv_upper_total", upper_deconv_total.total_ms());
    print_timing_line("stage10a_deconv_lower_total", lower_deconv_total.total_ms());
    print_timing_line("stage10a_deconv_total", upper_deconv_total.total_ms() + lower_deconv_total.total_ms());
    print_timing_line("stage10a_decoder_core_full_wall", full_wall_total);
    std::cout << "  nonfinite_stage10a_h_start=" << count_nonfinite_bf16(h_start) << "\n";
    std::cout << "  nonfinite_stage10a_final_h=" << count_nonfinite_bf16(final_h) << "\n";
    std::cout << "  nonfinite_stage10a_pred_output=" << count_nonfinite_f32(pred_output) << "\n";
    std::cout << "  checksum_stage10a_h_start=" << sparse_checksum_bf16(h_start.data(), h_start.size()) << "\n";
    std::cout << "  checksum_stage10a_final_h=" << sparse_checksum_bf16(final_h.data(), final_h.size()) << "\n";
    std::cout << "  checksum_stage10a_pred_output_f32=" << sparse_checksum_f32(pred_output.data(), pred_output.size()) << "\n";

    std::cout << "\nStage10-A full profiling blocks:\n";
    print_window_major_block_variant("stage10a_block00_nonshifted", block_totals[0], threads);
    print_window_major_block_variant("stage10a_block01_shifted", block_totals[1], threads);
    print_window_major_block_variant("stage10a_block29_shifted", block_totals[29], threads);

    double even_wall = 0.0;
    double odd_wall = 0.0;
    double even_attn = 0.0;
    double odd_attn = 0.0;
    double even_ffn = 0.0;
    double odd_ffn = 0.0;
    int even_count = 0;
    int odd_count = 0;
    for (int block = 0; block < kSwinBlocks; ++block) {
        const BlockTimings& timing = block_totals[static_cast<std::size_t>(block)];
        if ((block % 2) == 0) {
            even_wall += timing.total_ms;
            even_attn += timing.attention.total_ms;
            even_ffn += timing.ffn.total_ms;
            ++even_count;
        } else {
            odd_wall += timing.total_ms;
            odd_attn += timing.attention.total_ms;
            odd_ffn += timing.ffn.total_ms;
            ++odd_count;
        }
    }
    std::cout << "\nStage10-A compact block aggregate:\n";
    std::cout << "  stage10a_even_avg_wall          " << even_wall / static_cast<double>(even_count) << " ms\n";
    std::cout << "  stage10a_odd_avg_wall           " << odd_wall / static_cast<double>(odd_count) << " ms\n";
    std::cout << "  stage10a_even_avg_attn          " << even_attn / static_cast<double>(even_count) << " ms\n";
    std::cout << "  stage10a_odd_avg_attn           " << odd_attn / static_cast<double>(odd_count) << " ms\n";
    std::cout << "  stage10a_even_avg_ffn           " << even_ffn / static_cast<double>(even_count) << " ms\n";
    std::cout << "  stage10a_odd_avg_ffn            " << odd_ffn / static_cast<double>(odd_count) << " ms\n";

    if (run_correctness) {
        std::cout << "\nStage10-A correctness:\n";
        if (use_dynamic_embed) {
            print_float_check_line("stage10a_dynamic_embed_vs_py", compare_f32_to_f32(embed.data(), embed_ref.data(), kHidden));
        }
        const std::vector<float> h0_ref = read_binary_exact<float>(dump_h0_path(stage9a_root), hidden_count);
        print_float_check_line("stage10a_h0_vs_py", compare_bf16_to_f32(h0.data(), h0_ref.data(), hidden_count));
        const std::vector<float> h_start_ref = read_binary_exact<float>(dump_stage9a_h_start_path(stage9a_root), hidden_count);
        print_float_check_line("stage10a_h_start_vs_py", compare_bf16_to_f32(h_start.data(), h_start_ref.data(), hidden_count));
        const std::vector<float> final_h_ref = read_binary_exact<float>(dump_final_h_path(stage9b_root), hidden_count);
        print_float_check_line("stage10a_final_h_vs_py", compare_bf16_to_f32(final_h.data(), final_h_ref.data(), hidden_count));
        const std::vector<float> pred_output_ref = read_binary_exact<float>(dump_stage9b_pred_output_path(stage9b_root), output_count);
        print_float_check_line("stage10a_pred_output_workspace_f32_vs_py", compare_f32_to_f32(pred_output.data(), pred_output_ref.data(), output_count));
        const FloatCheckStats pred_bf16_stats = compare_float_like(
            output_count,
            [&](std::size_t i) { return bf16_to_f32(f32_to_bf16(pred_output[i])); },
            [&](std::size_t i) { return pred_output_ref[i]; });
        print_float_check_line("stage10a_pred_output_bf16_vs_py", pred_bf16_stats);
    } else {
        std::cout << "\nStage10-A correctness skipped: perf_only mode\n";
    }

    g_benchmark_sink += sparse_checksum_bf16(h_start.data(), h_start.size());
    g_benchmark_sink += sparse_checksum_bf16(final_h.data(), final_h.size());
    g_benchmark_sink += sparse_checksum_f32(pred_output.data(), pred_output.size());
    std::cout << "\ng_sink=" << std::fixed << std::setprecision(6) << g_benchmark_sink << "\n";
    return 0;
#endif
}

int run_stage10b_outer_wrapper_mode(int argc, char** argv) {
    std::cout << std::unitbuf;
    std::filesystem::path dida_input_path = "data/fp32_input.bin";
    if (argc > 2) {
        dida_input_path = argv[2];
    }
    std::filesystem::path forcing_path = "data/fp32_forcing.bin";
    if (argc > 3) {
        forcing_path = argv[3];
    }
    std::filesystem::path buffer_root = "model_buffers";
    if (argc > 4) {
        buffer_root = argv[4];
    }
    std::filesystem::path stage9a_dump_root = "dump/stage9_a/py_ref/latest";
    if (argc > 5) {
        stage9a_dump_root = argv[5];
    }
    std::filesystem::path stage9b_dump_root = "dump/stage9_b/py_ref/latest";
    if (argc > 6) {
        stage9b_dump_root = argv[6];
    }
    std::filesystem::path stage10b_dump_root = "dump/stage10_b/py_ref/latest";
    if (argc > 7) {
        stage10b_dump_root = argv[7];
    }
    int repeat = 1;
    if (argc > 8) {
        repeat = std::max(1, std::atoi(argv[8]));
    }
    int warmup = 0;
    if (argc > 9) {
        warmup = std::max(0, std::atoi(argv[9]));
    }
    int threads = 36;
    if (argc > 10) {
        threads = std::max(1, std::atoi(argv[10]));
    }
    bool run_correctness = true;
    if (argc > 11) {
        const std::string check_mode = argv[11];
        if (check_mode == "check" || check_mode == "correctness") {
            run_correctness = true;
        } else if (check_mode == "perf" || check_mode == "perf_only" || check_mode == "nocheck") {
            run_correctness = false;
        } else {
            std::cout << "Invalid Stage10-B correctness mode='" << check_mode
                      << "'. Expected check/correctness or perf/perf_only/nocheck.\n";
            return 1;
        }
    }
    bool apply_sst_fix = true;
    if (argc > 12) {
        const std::string sst_mode = argv[12];
        if (sst_mode == "fix" || sst_mode == "on") {
            apply_sst_fix = true;
        } else if (sst_mode == "skip" || sst_mode == "off") {
            apply_sst_fix = false;
        } else {
            std::cout << "Invalid Stage10-B sst mode='" << sst_mode
                      << "'. Expected fix/on or skip/off.\n";
            return 1;
        }
    }
    threads = std::min(threads, kInputChannels);

    const std::size_t plane = static_cast<std::size_t>(kImageH) * kImageW;
    const std::size_t dida_count = static_cast<std::size_t>(kDidaChannels) * plane;
    const std::size_t fuxi_count = static_cast<std::size_t>(kInputChannels) * plane;
    const std::size_t forcing_count = static_cast<std::size_t>(kStage10BForcingChannels) * plane;

    std::cout << "FuxiNova Stage10-B original outer wrapper bench\n";
    std::cout << "pipeline: raw DIDA70 + forcing -> generate_input -> normalize -> reset_input; "
                 "Stage9-B pred_output -> sst fix -> unnormalize -> degenerate_output DIDA70\n";
    std::cout << "scope: outer wrapper only; decoder core is represented by Stage9-A/Stage9-B boundary dumps and Stage10-A result\n";
    std::cout << "dida_input_path=" << dida_input_path
              << " forcing_path=" << forcing_path
              << " buffer_root=" << buffer_root
              << " stage9a_dump_root=" << stage9a_dump_root
              << " stage9b_dump_root=" << stage9b_dump_root
              << " stage10b_dump_root=" << stage10b_dump_root << "\n";
    std::cout << "repeat=" << repeat
              << " warmup=" << warmup
              << " threads=" << threads
              << " correctness=" << (run_correctness ? "check" : "perf_only")
              << " sst_mode=" << (apply_sst_fix ? "fix" : "skip")
              << "\n";
    std::cout << "shape: DIDA=[1,70," << kImageH << "," << kImageW
              << "] Fuxi=[1,85," << kImageH << "," << kImageW
              << "] forcing=[2," << kImageH << "," << kImageW << "]\n";
    std::cout << "build: SVE=" << (FUXI_NOVA_ENABLE_SVE ? "ON" : "OFF")
              << " SME=" << (FUXI_NOVA_ENABLE_SME ? "ON" : "OFF")
              << " SME_OPENMP_WORKER=" << (FUXI_NOVA_USE_OPENMP ? "ON" : "OFF") << "\n";

    ThreadTeam team(threads);
    const std::filesystem::path stage9a_root = normalize_dump_root(stage9a_dump_root);
    const std::filesystem::path stage9b_root = normalize_dump_root(stage9b_dump_root);
    const std::filesystem::path stage10b_root = run_correctness ? normalize_dump_root(stage10b_dump_root) : stage10b_dump_root;

    std::cout << "\nLoading Stage10-B outer assets...\n";
    const auto load_begin = Clock::now();
    std::vector<float> dida_input = read_binary_exact<float>(dida_input_path, dida_count);
    std::vector<float> forcing = read_binary_exact<float>(forcing_path, forcing_count);
    std::vector<float> mean =
        read_binary_exact<float>(stage10b_model_buffer_path(buffer_root, "mean_f32_85.bin"), kInputChannels);
    std::vector<float> stddev =
        read_binary_exact<float>(stage10b_model_buffer_path(buffer_root, "std_f32_85.bin"), kInputChannels);
    std::vector<std::uint8_t> channel_mask =
        read_binary_exact<std::uint8_t>(
            stage10b_model_buffer_path(buffer_root, "channel_mask_u8_85x1801x3600.bin"),
            fuxi_count);
    std::vector<float> decoder_input_reset;
    std::vector<float> pred_output_template =
        read_binary_exact<float>(dump_stage9b_pred_output_path(stage9b_root), fuxi_count);
    std::cout << "  static_stage10b_load_assets="
              << std::fixed << std::setprecision(3)
              << elapsed_ms(load_begin, Clock::now())
              << " ms (not counted in hot wrapper total)\n";

    double gen_total = 0.0;
    double norm_total = 0.0;
    double reset_total = 0.0;
    double pred_copy_total = 0.0;
    double sst_total = 0.0;
    double unnorm_total = 0.0;
    double degenerate_total = 0.0;
    double full_total = 0.0;
    std::vector<float> dida_output;
    std::vector<float> pred_output;

    std::cout << "\nRunning Stage10-B original wrapper flow...\n";
    for (int iter = 0; iter < warmup + repeat; ++iter) {
        const bool measured = iter >= warmup;
        std::cout << (measured ? "Measured" : "Warmup") << " iteration " << iter << "\n";
        const auto iter_begin = Clock::now();

        const double gen_ms =
            stage10b_generate_input_70_to_85(dida_input, forcing, decoder_input_reset, team);
        const double norm_ms = stage10b_normalize_inplace(decoder_input_reset, mean, stddev, team);
        const double reset_ms = stage10b_reset_input_inplace(decoder_input_reset, channel_mask, team);

        const auto pred_copy_begin = Clock::now();
        pred_output = pred_output_template;
        const double pred_copy_ms = elapsed_ms(pred_copy_begin, Clock::now());
        const double sst_ms = apply_sst_fix
            ? stage10b_sst_fix_inplace(pred_output, decoder_input_reset, team)
            : 0.0;
        const double unnorm_ms = stage10b_unnormalize_inplace(pred_output, mean, stddev, team);
        const double degenerate_ms = stage10b_degenerate_output_85_to_70(pred_output, dida_output, team);
        const double iter_ms = elapsed_ms(iter_begin, Clock::now());

        std::cout << "  stage10b_generate_input_70_to_85 " << gen_ms << " ms\n";
        std::cout << "  stage10b_normalize               " << norm_ms << " ms\n";
        std::cout << "  stage10b_reset_input             " << reset_ms << " ms\n";
        std::cout << "  stage10b_pred_output_boundary_copy " << pred_copy_ms << " ms\n";
        std::cout << "  stage10b_sst_fix                 " << sst_ms << " ms\n";
        std::cout << "  stage10b_unnormalize             " << unnorm_ms << " ms\n";
        std::cout << "  stage10b_degenerate_output       " << degenerate_ms << " ms\n";
        std::cout << "  stage10b_iter_wrapper_wall       " << iter_ms << " ms\n";

        if (measured) {
            gen_total += gen_ms;
            norm_total += norm_ms;
            reset_total += reset_ms;
            pred_copy_total += pred_copy_ms;
            sst_total += sst_ms;
            unnorm_total += unnorm_ms;
            degenerate_total += degenerate_ms;
            full_total += iter_ms;
        }
    }

    const double inv = 1.0 / static_cast<double>(repeat);
    gen_total *= inv;
    norm_total *= inv;
    reset_total *= inv;
    pred_copy_total *= inv;
    sst_total *= inv;
    unnorm_total *= inv;
    degenerate_total *= inv;
    full_total *= inv;

    std::cout << "\nStage10-B aggregate:\n";
    print_timing_line("stage10b_generate_input_70_to_85", gen_total);
    print_timing_line("stage10b_normalize", norm_total);
    print_timing_line("stage10b_reset_input", reset_total);
    print_timing_line("stage10b_input_wrapper_total", gen_total + norm_total + reset_total);
    print_timing_line("stage10b_pred_output_boundary_copy", pred_copy_total);
    print_timing_line("stage10b_sst_fix", sst_total);
    print_timing_line("stage10b_unnormalize", unnorm_total);
    print_timing_line("stage10b_degenerate_output_85_to_70", degenerate_total);
    print_timing_line("stage10b_output_wrapper_total", pred_copy_total + sst_total + unnorm_total + degenerate_total);
    print_timing_line("stage10b_outer_wrapper_wall", full_total);
    std::cout << "  nonfinite_stage10b_decoder_input_reset=" << count_nonfinite_f32(decoder_input_reset) << "\n";
    std::cout << "  nonfinite_stage10b_pred_output_after_unnorm=" << count_nonfinite_f32(pred_output) << "\n";
    std::cout << "  nonfinite_stage10b_dida_output=" << count_nonfinite_f32(dida_output) << "\n";
    std::cout << "  checksum_stage10b_decoder_input_reset="
              << sparse_checksum_f32(decoder_input_reset.data(), decoder_input_reset.size()) << "\n";
    std::cout << "  checksum_stage10b_dida_output="
              << sparse_checksum_f32(dida_output.data(), dida_output.size()) << "\n";

    if (run_correctness) {
        std::cout << "\nStage10-B correctness:\n";
        const std::vector<float> decoder_input_ref =
            read_binary_exact<float>(dump_stage9a_input_path(stage9a_root), fuxi_count);
        print_float_check_line(
            "stage10b_decoder_input_reset_vs_stage9a_py",
            compare_f32_to_f32(decoder_input_reset.data(), decoder_input_ref.data(), fuxi_count));

        const std::vector<float> dida_ref =
            read_binary_exact<float>(dump_stage10b_dida_output_path(stage10b_root), dida_count);
        print_float_check_line(
            "stage10b_dida_output_vs_py",
            compare_f32_to_f32(dida_output.data(), dida_ref.data(), dida_count));
    } else {
        std::cout << "\nStage10-B correctness skipped: perf_only mode\n";
    }

    g_benchmark_sink += sparse_checksum_f32(decoder_input_reset.data(), decoder_input_reset.size());
    g_benchmark_sink += sparse_checksum_f32(dida_output.data(), dida_output.size());
    std::cout << "\ng_sink=" << std::fixed << std::setprecision(6) << g_benchmark_sink << "\n";
    return 0;
}

int run_stage10c_dida_direct_full_flow_mode(int argc, char** argv) {
    std::cout << std::unitbuf;
    std::filesystem::path dida_input_path = "data/fp32_input.bin";
    if (argc > 2) {
        dida_input_path = argv[2];
    }
    std::filesystem::path forcing_path = "data/fp32_forcing.bin";
    if (argc > 3) {
        forcing_path = argv[3];
    }
    std::filesystem::path buffer_root = "model_buffers";
    if (argc > 4) {
        buffer_root = argv[4];
    }
    std::filesystem::path stage9a_dump_root = "dump/stage9_a/py_ref/latest";
    if (argc > 5) {
        stage9a_dump_root = argv[5];
    }
    std::filesystem::path stage9b_dump_root = "dump/stage9_b/py_ref/latest";
    if (argc > 6) {
        stage9b_dump_root = argv[6];
    }
    std::filesystem::path stage10b_dump_root = "dump/stage10_b/py_ref/latest";
    if (argc > 7) {
        stage10b_dump_root = argv[7];
    }
    std::filesystem::path embed_dump_root = "dump/stage8_d/py_ref/latest";
    if (argc > 8) {
        embed_dump_root = argv[8];
    }
    std::filesystem::path weight_root = ".";
    if (argc > 9) {
        weight_root = argv[9];
    }
    int repeat = 1;
    if (argc > 10) {
        repeat = std::max(1, std::atoi(argv[10]));
    }
    int warmup = 0;
    if (argc > 11) {
        warmup = std::max(0, std::atoi(argv[11]));
    }
    int threads = 36;
    if (argc > 12) {
        threads = std::max(1, std::atoi(argv[12]));
    }
    int m_block = 64;
    if (argc > 13) {
        m_block = std::max(64, std::atoi(argv[13]));
    }
    PostprocessKernel post_kernel =
#if FUXI_NOVA_ENABLE_SVE
        PostprocessKernel::Sve;
#else
        PostprocessKernel::Scalar;
#endif
    if (argc > 14 && !parse_post_mode(argv[14], post_kernel)) {
        std::cout << "Invalid post mode='" << argv[14] << "'. Expected scalar or sve.\n";
        return 1;
    }
    if (post_kernel == PostprocessKernel::Sve && !FUXI_NOVA_ENABLE_SVE) {
        std::cout << "Invalid post mode='sve': rebuild with -DFUXI_NOVA_ENABLE_SVE=ON.\n";
        return 1;
    }
    bool run_correctness = true;
    if (argc > 15) {
        const std::string check_mode = argv[15];
        if (check_mode == "check" || check_mode == "correctness") {
            run_correctness = true;
        } else if (check_mode == "perf" || check_mode == "perf_only" || check_mode == "nocheck") {
            run_correctness = false;
        } else {
            std::cout << "Invalid Stage10-C correctness mode='" << check_mode
                      << "'. Expected check/correctness or perf/perf_only/nocheck.\n";
            return 1;
        }
    }
    double timestep_hour = 0.0;
    if (argc > 16) {
        timestep_hour = std::atof(argv[16]);
    }
    double timestep_doy = 256.0 / 365.0;
    if (argc > 17) {
        timestep_doy = std::atof(argv[17]);
    }
    double timestep_step = 0.0;
    if (argc > 18) {
        timestep_step = std::atof(argv[18]);
    }
    std::filesystem::path dida_output_dump_path;
    if (argc > 19) {
        dida_output_dump_path = argv[19];
    }
    const bool dump_dida_output = stage10c_dump_path_enabled(dida_output_dump_path);

    const int patch_k_raw = kInputChannels * kPatch * kPatch;
    const int patch_k = (patch_k_raw + 1) & ~1;
    const int const_k = kConstChannels * kPatch * kPatch;
    const int slices = kWindowsTotal * kHeads;
    threads = std::min(threads, std::max(1, std::max(kTokens / m_block, slices)));

    const std::size_t plane = static_cast<std::size_t>(kImageH) * kImageW;
    const std::size_t dida_count = static_cast<std::size_t>(kDidaChannels) * plane;
    const std::size_t fuxi_count = static_cast<std::size_t>(kInputChannels) * plane;
    const std::size_t forcing_count = static_cast<std::size_t>(kStage10BForcingChannels) * plane;

    std::cout << "FuxiNova Stage10-C DIDA-direct full-flow bench\n";
    std::cout << "pipeline: raw DIDA70+forcing -> direct normalized/reset patch im2col -> patch/const embed -> dynamic timestep embed -> 30 SwinBlocks -> final AdaLN+h0 -> direct DIDA70 deconv+unnormalize\n";
    std::cout << "scope: full single-step model core without materialized Fuxi85 input/output buffers; skips SST writeback because final DIDA70 has no SST channel\n";
    std::cout << "dida_input_path=" << dida_input_path
              << " forcing_path=" << forcing_path
              << " buffer_root=" << buffer_root
              << " stage9a_dump_root=" << stage9a_dump_root
              << " stage9b_dump_root=" << stage9b_dump_root
              << " stage10b_dump_root=" << stage10b_dump_root
              << " embed_dump_root=" << embed_dump_root
              << " weight_root=" << weight_root << "\n";
    std::cout << "repeat=" << repeat
              << " warmup=" << warmup
              << " threads=" << threads
              << " m_block=" << m_block
              << " post=" << postprocess_kernel_name(post_kernel)
              << " correctness=" << (run_correctness ? "check" : "perf_only")
              << " hour=" << timestep_hour
              << " doy=" << timestep_doy
              << " step=" << timestep_step
              << " dump_dida_output=" << (dump_dida_output ? dida_output_dump_path.string() : "none")
              << " silu_impl=" << fuxi_nova::silu_selected_name()
              << "\n";
    std::cout << "build: SVE=" << (FUXI_NOVA_ENABLE_SVE ? "ON" : "OFF")
              << " SME=" << (FUXI_NOVA_ENABLE_SME ? "ON" : "OFF")
              << " SME_OPENMP_WORKER=" << (FUXI_NOVA_USE_OPENMP ? "ON" : "OFF") << "\n";
    print_size_summary(kWindowsTotal, threads, true);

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
    if (!check_sme_projection_shape(kTokens, m_block, kHidden, patch_k, sme_info.svcntw, shape_reason)) {
        std::cout << "patch Conv2d SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }
    if (!check_sme_projection_shape(kTokens, m_block, kHidden, const_k, sme_info.svcntw, shape_reason)) {
        std::cout << "const Conv2d SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }
    if (!check_sme_projection_shape(kTokens, m_block, kQkvDim, kHidden, sme_info.svcntw, shape_reason) ||
        !check_sme_projection_shape(kTokens, m_block, kHidden, kHidden, sme_info.svcntw, shape_reason) ||
        !check_sme_projection_shape(kTokens, m_block, kFfnHidden, kHidden, sme_info.svcntw, shape_reason) ||
        !check_sme_projection_shape(kTokens, m_block, kHidden, kFfnHidden, sme_info.svcntw, shape_reason)) {
        std::cout << "SwinBlock SME projection shape unsupported: " << shape_reason << "\n";
        return 1;
    }
    if (!check_sme_shape(kPaddedTokens, kPaddedTokens, kHeadDim, sme_info.svcntw, shape_reason) ||
        !check_sme_shape(kPaddedTokens, kHeadDim, kPaddedTokens, sme_info.svcntw, shape_reason)) {
        std::cout << "attention SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }
    const int upper_selected_cols = kUpperChannels * kDeconvKernel * kDeconvKernel;
    const int lower_selected_cols = 5 * kDeconvKernel * kDeconvKernel;
    if (!check_sme_projection_shape(kTokens, m_block, upper_selected_cols, kHidden, sme_info.svcntw, shape_reason)) {
        std::cout << "Stage10-C upper DIDA deconv SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }
    if (!check_sme_projection_shape(kTokens, m_block, lower_selected_cols, kHidden, sme_info.svcntw, shape_reason)) {
        std::cout << "Stage10-C lower DIDA deconv SME shape unsupported: " << shape_reason << "\n";
        return 1;
    }

    struct PackedBlockAssets {
        std::vector<float> modulation;
        std::vector<std::uint16_t> norm1_weight;
        std::vector<std::uint16_t> norm2_weight;
        std::vector<std::uint16_t> qkv_weight_packed;
        std::vector<std::uint16_t> wo_weight_packed;
        std::vector<std::uint16_t> w1_packed;
        std::vector<std::uint16_t> w3_packed;
        std::vector<std::uint16_t> w2_packed;
        std::vector<std::uint16_t> adaln_weight;
        std::vector<std::uint16_t> adaln_bias;
    };

    ThreadTeam team(threads);
    const std::filesystem::path stage9a_root = normalize_dump_root(stage9a_dump_root);
    const std::filesystem::path stage9b_root = normalize_dump_root(stage9b_dump_root);
    const std::filesystem::path stage10b_root = run_correctness ? normalize_dump_root(stage10b_dump_root) : stage10b_dump_root;
    const std::filesystem::path embed_root = run_correctness ? normalize_dump_root(embed_dump_root) : embed_dump_root;
    const std::size_t hidden_count = static_cast<std::size_t>(kTokens) * kHidden;
    const std::size_t ffn_count = static_cast<std::size_t>(kTokens) * kFfnHidden;

    std::cout << "\nLoading Stage10-C inputs and buffers...\n";
    const auto input_load_begin = Clock::now();
    std::vector<float> dida_input = read_binary_exact<float>(dida_input_path, dida_count);
    std::vector<float> forcing = read_binary_exact<float>(forcing_path, forcing_count);
    std::vector<float> const_input = read_binary_exact<float>(
        stage10b_model_buffer_path(buffer_root, "const_f32_6x1801x3600.bin"),
        static_cast<std::size_t>(kConstChannels) * plane);
    std::vector<float> mean =
        read_binary_exact<float>(stage10b_model_buffer_path(buffer_root, "mean_f32_85.bin"), kInputChannels);
    std::vector<float> stddev =
        read_binary_exact<float>(stage10b_model_buffer_path(buffer_root, "std_f32_85.bin"), kInputChannels);
    std::vector<std::uint8_t> channel_mask =
        read_binary_exact<std::uint8_t>(
            stage10b_model_buffer_path(buffer_root, "channel_mask_u8_85x1801x3600.bin"),
            fuxi_count);
    std::vector<float> embed_ref;
    if (run_correctness) {
        embed_ref = read_binary_exact<float>(dump_embed_path(embed_root), kHidden);
    }
    std::cout << "  static_stage10c_load_inputs_buffers="
              << std::fixed << std::setprecision(3)
              << elapsed_ms(input_load_begin, Clock::now())
              << " ms (offline/static; not counted in hot total)\n";

    std::cout << "\nLoading and packing Stage10-C weights...\n";
    const auto static_begin = Clock::now();
    const auto patch_w = load_bf16_weight(weight_root, "decoder_patch_embed_input_proj_weight.bin", static_cast<std::size_t>(kHidden) * kInputChannels * kPatch * kPatch);
    const auto patch_b = load_bf16_weight(weight_root, "decoder_patch_embed_input_proj_bias.bin", kHidden);
    const auto patch_norm = load_f32_weight_required(weight_root, "decoder_patch_embed_norm_weight.bin", kHidden);
    const auto const_w = load_bf16_weight(weight_root, "decoder_const_embed_proj_weight.bin", static_cast<std::size_t>(kHidden) * kConstChannels * kPatch * kPatch);
    const auto const_b = load_bf16_weight(weight_root, "decoder_const_embed_proj_bias.bin", kHidden);
    const auto const_norm = load_f32_weight_required(weight_root, "decoder_const_embed_norm_weight.bin", kHidden);
    const auto patch_weight_packed = pack_conv_weight_for_sme(patch_w, kInputChannels, kHidden, kPatch, kPatch, patch_k);
    const auto const_weight_packed = pack_conv_weight_for_sme(const_w, kConstChannels, kHidden, kPatch, kPatch, const_k);

    const TimestepEmbedWeights step_embed_weights = load_timestep_embed_weights(weight_root, "step", false);
    const TimestepEmbedWeights hour_embed_weights = load_timestep_embed_weights(weight_root, "hour", true);
    const TimestepEmbedWeights doy_embed_weights = load_timestep_embed_weights(weight_root, "doy", true);

    const auto upper_w = load_bf16_weight(weight_root, "decoder_pred_layer_upper_head_deconv_weight.bin", static_cast<std::size_t>(kHidden) * kUpperChannels * kDeconvKernel * kDeconvKernel);
    const auto upper_b = load_bf16_weight(weight_root, "decoder_pred_layer_upper_head_deconv_bias.bin", kUpperChannels);
    const auto lower_w = load_bf16_weight(weight_root, "decoder_pred_layer_lower_head_deconv_weight.bin", static_cast<std::size_t>(kHidden) * kLowerChannels * kDeconvKernel * kDeconvKernel);
    const auto lower_b = load_bf16_weight(weight_root, "decoder_pred_layer_lower_head_deconv_bias.bin", kLowerChannels);
    const std::vector<int> upper_selected = make_stage10c_upper_selected_channels();
    const std::vector<int> upper_dida = make_stage10c_upper_dida_channels();
    const std::vector<int> lower_selected{0, 1, 2, 6, 7};
    const std::vector<int> lower_dida{3, 2, 4, 0, 1};
    validate_stage10c_dida_channel_coverage(upper_dida, lower_dida);
    const auto upper_weight_packed = pack_deconv_weight_subset_for_sme(upper_w, kHidden, kUpperChannels, kDeconvKernel, kDeconvKernel, upper_selected);
    const auto lower_weight_packed = pack_deconv_weight_subset_for_sme(lower_w, kHidden, kLowerChannels, kDeconvKernel, kDeconvKernel, lower_selected);

    auto load_block_assets = [&](int block) {
        std::cout << "  stage10c_progress load_block_assets_begin block="
                  << std::setw(2) << std::setfill('0') << block << std::setfill(' ') << "\n";
        const auto block_load_begin = Clock::now();
        PackedBlockAssets assets;
        assets.norm1_weight = load_norm_weight(weight_root, block, "norm1");
        assets.norm2_weight = load_norm_weight(weight_root, block, "norm2");
        std::vector<std::uint16_t> qkv_weight = load_qkv_weight_transposed(weight_root, block);
        std::vector<std::uint16_t> wo_weight = load_wo_weight_transposed(weight_root, block);
        std::vector<std::uint16_t> w1 = load_ffn_weight_transposed(weight_root, block, "w1");
        std::vector<std::uint16_t> w3 = load_ffn_weight_transposed(weight_root, block, "w3");
        std::vector<std::uint16_t> w2 = load_ffn_weight_transposed(weight_root, block, "w2");
        assets.adaln_weight = load_adaln_weight(weight_root, block);
        assets.adaln_bias = load_adaln_bias(weight_root, block);
        assets.qkv_weight_packed.resize(qkv_weight.size());
        assets.wo_weight_packed.resize(wo_weight.size());
        assets.w1_packed.resize(w1.size());
        assets.w3_packed.resize(w3.size());
        assets.w2_packed.resize(w2.size());
        pack_b_2way(qkv_weight.data(), assets.qkv_weight_packed.data(), kHidden, kQkvDim);
        pack_b_2way(wo_weight.data(), assets.wo_weight_packed.data(), kHidden, kHidden);
        pack_b_2way(w1.data(), assets.w1_packed.data(), kHidden, kFfnHidden);
        pack_b_2way(w3.data(), assets.w3_packed.data(), kHidden, kFfnHidden);
        pack_b_2way(w2.data(), assets.w2_packed.data(), kFfnHidden, kHidden);
        std::cout << "  stage10c_progress load_block_assets_done  block="
                  << std::setw(2) << std::setfill('0') << block << std::setfill(' ')
                  << " elapsed_ms=" << std::fixed << std::setprecision(3)
                  << elapsed_ms(block_load_begin, Clock::now()) << "\n";
        return assets;
    };

    std::vector<PackedBlockAssets> assets;
    assets.reserve(kSwinBlocks);
    for (int block = 0; block < kSwinBlocks; ++block) {
        assets.push_back(load_block_assets(block));
    }
    const auto final_adaln_weight = load_bf16_weight(weight_root, final_adaln_weight_filename(), static_cast<std::size_t>(2) * kHidden * kHidden);
    const auto final_adaln_bias = load_bf16_weight(weight_root, final_adaln_bias_filename(), static_cast<std::size_t>(2) * kHidden);
    std::cout << "  static_stage10c_weight_pack="
              << std::fixed << std::setprecision(3)
              << elapsed_ms(static_begin, Clock::now())
              << " ms (offline/static; not counted in hot total)\n";

    std::vector<const std::uint16_t*> adaln_weight_ptrs(kSwinBlocks);
    std::vector<const std::uint16_t*> adaln_bias_ptrs(kSwinBlocks);
    std::vector<float*> adaln_modulation_ptrs(kSwinBlocks);
    for (int block = 0; block < kSwinBlocks; ++block) {
        PackedBlockAssets& block_assets = assets[static_cast<std::size_t>(block)];
        adaln_weight_ptrs[static_cast<std::size_t>(block)] = block_assets.adaln_weight.data();
        adaln_bias_ptrs[static_cast<std::size_t>(block)] = block_assets.adaln_bias.data();
        block_assets.modulation.resize(static_cast<std::size_t>(4) * kHidden);
        adaln_modulation_ptrs[static_cast<std::size_t>(block)] = block_assets.modulation.data();
    }
    std::vector<fuxi_nova::model::sme::SwinBlockParameterView> block_parameter_views(
        static_cast<std::size_t>(kSwinBlocks));
    for (int block = 0; block < kSwinBlocks; ++block) {
        const PackedBlockAssets& block_assets = assets[static_cast<std::size_t>(block)];
        block_parameter_views[static_cast<std::size_t>(block)] =
            fuxi_nova::model::sme::SwinBlockParameterView{
                block_assets.modulation.data(),
                block_assets.norm1_weight.data(),
                block_assets.norm2_weight.data(),
                block_assets.qkv_weight_packed.data(),
                block_assets.wo_weight_packed.data(),
                block_assets.w1_packed.data(),
                block_assets.w3_packed.data(),
                block_assets.w2_packed.data(),
            };
    }
    std::vector<float> adaln_silu_workspace(kHidden);
    auto generate_block_adaln_modulations = [&](const std::vector<float>& embed) {
        return fuxi_nova::generate_block_adaln_modulations_bf16(
            fuxi_nova::BlockAdalnModulationArgs{
                embed.data(),
                adaln_weight_ptrs.data(),
                adaln_bias_ptrs.data(),
                adaln_modulation_ptrs.data(),
                kSwinBlocks,
                adaln_silu_workspace.data(),
            },
            team);
    };

    std::vector<float> cos_values;
    std::vector<float> sin_values;
    build_freqs(kWindowsTotal, cos_values, sin_values);
    std::vector<float> shifted_last_row_mask;
    build_shifted_last_row_mask(shifted_last_row_mask);

    std::vector<std::uint16_t> patch_im2col(static_cast<std::size_t>(kTokens) * patch_k);
    std::vector<std::uint16_t> const_im2col(static_cast<std::size_t>(kTokens) * const_k);
    std::vector<std::uint16_t> patch_gemm(hidden_count);
    std::vector<std::uint16_t> const_gemm(hidden_count);
    std::vector<std::uint16_t> patch_middle(hidden_count);
    std::vector<std::uint16_t> const_middle(hidden_count);
    std::vector<std::uint16_t> h0(hidden_count);
    std::vector<std::uint16_t> const_embed(hidden_count);
    std::vector<std::uint16_t> h_start(hidden_count);
    std::vector<std::uint16_t> block_hidden(hidden_count);
    std::vector<std::uint16_t> norm1_out(hidden_count);
    std::vector<std::uint16_t> shifted_attn_input(hidden_count);
    std::vector<std::uint16_t> fused(hidden_count * 3);
    PackedQkv packed = make_packed_qkv(kWindowsTotal);
    std::vector<std::uint16_t> attn_packed_output(packed_elements(kWindowsTotal));
    std::vector<std::uint16_t> wo_input(hidden_count);
    std::vector<std::uint16_t> attn_windows_output(hidden_count);
    std::vector<std::uint16_t> attn_canonical_output(hidden_count);
    std::vector<std::uint16_t> after_attn(hidden_count);
    std::vector<std::uint16_t> norm2_out(hidden_count);
    std::vector<std::uint16_t> w1_gate(ffn_count);
    std::vector<std::uint16_t> w3_out(ffn_count);
    std::vector<std::uint16_t> ffn_output(hidden_count);
    std::vector<std::uint16_t> fallback_ping;
    std::vector<std::uint16_t> fallback_pong;
    if (post_kernel != PostprocessKernel::Scalar) {
        fallback_ping.resize(hidden_count);
        fallback_pong.resize(hidden_count);
    }
    std::vector<std::uint16_t> final_block_token_major(hidden_count);
    std::vector<std::uint16_t> final_h(hidden_count);
    std::vector<float> final_modulation(static_cast<std::size_t>(2) * kHidden);
    std::vector<float> final_silu_workspace(kHidden);
    std::vector<std::uint16_t> upper_gemm(static_cast<std::size_t>(kTokens) * upper_selected.size() * kDeconvKernel * kDeconvKernel);
    std::vector<std::uint16_t> lower_gemm(static_cast<std::size_t>(kTokens) * lower_selected.size() * kDeconvKernel * kDeconvKernel);
    std::vector<float> dida_output(dida_count, 0.0f);
    std::vector<float> embed(kHidden, 0.0f);
    std::vector<float> timestep_hidden0(kHidden);
    std::vector<float> timestep_activated(kHidden);
    std::vector<float> timestep_layer_out(kHidden);
    ProjectionScratch projection_scratch(threads, m_block, std::max(patch_k, kFfnHidden));
    std::vector<PostprocessScratch> post_scratch(static_cast<std::size_t>(threads));
    std::vector<AttentionScratch> attention_scratch(static_cast<std::size_t>(threads));
    std::vector<fuxi_nova::model::sme::AttentionPipelineScratchView> attention_pipeline_scratch(
        static_cast<std::size_t>(threads));
    for (int tid = 0; tid < threads; ++tid) {
        PostprocessScratch& post = post_scratch[static_cast<std::size_t>(tid)];
        AttentionScratch& attention = attention_scratch[static_cast<std::size_t>(tid)];
        attention_pipeline_scratch[static_cast<std::size_t>(tid)] =
            fuxi_nova::model::sme::AttentionPipelineScratchView{
                fuxi_nova::RopePackScratchView{
                    post.q.data(),
                    post.k.data(),
                    post.v.data(),
                },
                fuxi_nova::model::sme::AttentionCoreScratchView{
                    attention.q_packed.data(),
                    attention.kt_rowmajor.data(),
                    attention.kt_packed.data(),
                    attention.v_packed.data(),
                    attention.s.data(),
                    attention.p.data(),
                    attention.p_packed.data(),
                    attention.softmax_scratch.data(),
                },
            };
    }

    std::array<fuxi_nova::model::sme::SwinBlockSmeTimings, kSwinBlocks> production_block_timings{};
    fuxi_nova::model::sme::DecoderOneStepSmeWeights production_weights;
    production_weights.model_buffers =
        fuxi_nova::ModelBufferViews{mean.data(), stddev.data(), channel_mask.data()};
    production_weights.const_input =
        fuxi_nova::ConstF32NchwView{const_input.data(), kConstChannels, kImageH, kImageW};
    production_weights.timestep =
        fuxi_nova::TimestepEmbedWeights{
            step_embed_weights.view(),
            hour_embed_weights.view(),
            doy_embed_weights.view(),
        };
    production_weights.patch_im2col_shape = fuxi_nova::PatchIm2ColShape{patch_k};
    production_weights.patch_weight_packed = patch_weight_packed.data();
    production_weights.patch_bias = patch_b.data();
    production_weights.patch_norm_weight = patch_norm.data();
    production_weights.const_im2col_shape = fuxi_nova::PatchIm2ColShape{const_k};
    production_weights.const_weight_packed = const_weight_packed.data();
    production_weights.const_bias = const_b.data();
    production_weights.const_norm_weight = const_norm.data();
    production_weights.block_adaln_weights = adaln_weight_ptrs.data();
    production_weights.block_adaln_biases = adaln_bias_ptrs.data();
    production_weights.block_adaln_modulations = adaln_modulation_ptrs.data();
    production_weights.blocks = block_parameter_views.data();
    production_weights.block_count = kSwinBlocks;
    production_weights.cos_values = cos_values.data();
    production_weights.sin_values = sin_values.data();
    production_weights.shifted_last_row_mask = shifted_last_row_mask.data();
    production_weights.final_adaln_weight = final_adaln_weight.data();
    production_weights.final_adaln_bias = final_adaln_bias.data();
    production_weights.upper_deconv_weight_packed = upper_weight_packed.data();
    production_weights.upper_deconv_bias = upper_b.data();
    production_weights.upper_selected_local_channels = upper_selected.data();
    production_weights.upper_dida_channels = upper_dida.data();
    production_weights.upper_selected_count = static_cast<int>(upper_selected.size());
    production_weights.upper_fuxi_channel_offset = 0;
    production_weights.lower_deconv_weight_packed = lower_weight_packed.data();
    production_weights.lower_deconv_bias = lower_b.data();
    production_weights.lower_selected_local_channels = lower_selected.data();
    production_weights.lower_dida_channels = lower_dida.data();
    production_weights.lower_selected_count = static_cast<int>(lower_selected.size());
    production_weights.lower_fuxi_channel_offset = kUpperChannels;

    fuxi_nova::model::sme::DecoderOneStepSmeRuntime production_runtime;
    production_runtime.weights = &production_weights;
    production_runtime.workspace =
        fuxi_nova::model::sme::DecoderOneStepSmeWorkspace{
            fuxi_nova::TimestepEmbedWorkspace{
                timestep_hidden0.data(),
                timestep_activated.data(),
                timestep_layer_out.data(),
            },
            embed.data(),
            adaln_silu_workspace.data(),
            patch_im2col.data(),
            const_im2col.data(),
            patch_gemm.data(),
            const_gemm.data(),
            patch_middle.data(),
            const_middle.data(),
            h0.data(),
            const_embed.data(),
            h_start.data(),
            block_hidden.data(),
            fuxi_nova::model::sme::SwinBlockWorkspaceView{
                norm1_out.data(),
                shifted_attn_input.data(),
                fused.data(),
                fuxi_nova::PackedQkvView{
                    packed.q.data(),
                    packed.k.data(),
                    packed.v.data(),
                    kWindowsTotal,
                },
                attn_packed_output.data(),
                wo_input.data(),
                attn_windows_output.data(),
                attn_canonical_output.data(),
                after_attn.data(),
                norm2_out.data(),
                w1_gate.data(),
                w3_out.data(),
                ffn_output.data(),
            },
            production_block_timings.data(),
            final_block_token_major.data(),
            final_h.data(),
            final_modulation.data(),
            final_silu_workspace.data(),
            upper_gemm.data(),
            lower_gemm.data(),
            projection_scratch.ptrs.data(),
            attention_pipeline_scratch.data(),
        };
    production_runtime.team = &team;
    production_runtime.m_block = m_block;
    production_runtime.measure_projection_pack_only = true;
    production_runtime.can_update_forcing = false;
    production_runtime.progress_callback = print_swin_block_chain_progress;
    production_runtime.progress_user = "stage10c";

    fuxi_nova::RunOptions production_options;
    production_options.threads = threads;
    production_options.m_block = m_block;
    production_options.postprocess = postprocess_kernel_name(post_kernel);
    production_options.validate_only = false;
    production_options.update_forcing_after_run = false;
    fuxi_nova::FuxiNovaModel production_model;
    production_model.init(
        fuxi_nova::ModelAssets{weight_root, buffer_root},
        production_options);
    fuxi_nova::model::sme::bind_decoder_one_step_sme_runtime(
        production_model,
        production_runtime);

    auto run_one_block = [&](int block,
                             const std::vector<std::uint16_t>& input,
                             std::vector<std::uint16_t>& output) {
        const PackedBlockAssets& block_assets = assets[static_cast<std::size_t>(block)];
        return run_sme_block_flow_window_major(
            input,
            block_assets.modulation.data(),
            block_assets.modulation.data() + kHidden,
            block_assets.modulation.data() + 2 * kHidden,
            block_assets.modulation.data() + 3 * kHidden,
            block_assets.norm1_weight,
            block_assets.norm2_weight,
            block_assets.qkv_weight_packed,
            block_assets.wo_weight_packed,
            block_assets.w1_packed,
            block_assets.w3_packed,
            block_assets.w2_packed,
            cos_values,
            sin_values,
            shifted_last_row_mask,
            (block % 2) == 1,
            1,
            m_block,
            team,
            projection_scratch,
            post_scratch,
            attention_scratch,
            post_kernel,
            norm1_out,
            shifted_attn_input,
            fused,
            packed,
            attn_packed_output,
            wo_input,
            attn_windows_output,
            attn_canonical_output,
            after_attn,
            norm2_out,
            w1_gate,
            w3_out,
            ffn_output,
            output);
    };

    Stage10ConvTimings patch_total;
    Stage10ConvTimings const_total;
    FinalAdalnTimings final_total;
    Stage10DeconvTimings upper_deconv_total;
    Stage10DeconvTimings lower_deconv_total;
    std::array<BlockTimings, kSwinBlocks> block_totals{};
    double timestep_embed_total = 0.0;
    double block_adaln_modulation_total = 0.0;
    double h_add_total = 0.0;
    double initial_token_to_window_total = 0.0;
    double chain_wall_total = 0.0;
    double final_window_to_token_total = 0.0;
    double full_wall_total = 0.0;

    std::cout << "\nRunning Stage10-C DIDA-direct full flow...\n";
    for (int iter = 0; iter < warmup + repeat; ++iter) {
        const bool measured = iter >= warmup;
        std::cout << (measured ? "Measured" : "Warmup") << " iteration " << iter << "\n";
        const auto iter_begin = Clock::now();
        if (post_kernel == PostprocessKernel::Scalar) {
            fuxi_nova::ForcingState forcing_view{
                fuxi_nova::F32NchwView{
                    forcing.data(),
                    kStage10BForcingChannels,
                    kImageH,
                    kImageW,
                },
            };
            const fuxi_nova::RunSummary summary = production_model.run_one_step(
                fuxi_nova::ConstF32NchwView{
                    dida_input.data(),
                    kDidaChannels,
                    kImageH,
                    kImageW,
                },
                forcing_view,
                fuxi_nova::Timestamp{
                    static_cast<float>(timestep_hour),
                    static_cast<float>(timestep_doy),
                    static_cast<float>(timestep_step),
                },
                fuxi_nova::F32NchwView{
                    dida_output.data(),
                    kDidaChannels,
                    kImageH,
                    kImageW,
                });
            (void)iter_begin;

            const fuxi_nova::model::sme::DecoderOneStepSmeTimings& one_step_t =
                production_runtime.last_timings;
            Stage10ConvTimings patch_t;
            patch_t.im2col_ms = one_step_t.patch.im2col_ms;
            patch_t.gemm_ms = one_step_t.patch.gemm_ms;
            patch_t.bias_ms = one_step_t.patch.bias_ms;
            patch_t.layernorm_ms = one_step_t.patch.layernorm_ms;
            Stage10ConvTimings const_t;
            const_t.im2col_ms = one_step_t.const_embed.im2col_ms;
            const_t.gemm_ms = one_step_t.const_embed.gemm_ms;
            const_t.bias_ms = one_step_t.const_embed.bias_ms;
            const_t.layernorm_ms = one_step_t.const_embed.layernorm_ms;
            Stage10DeconvTimings upper_t;
            upper_t.gemm_ms = one_step_t.upper_deconv.gemm_ms;
            upper_t.scatter_ms = one_step_t.upper_deconv.scatter_ms;
            Stage10DeconvTimings lower_t;
            lower_t.gemm_ms = one_step_t.lower_deconv.gemm_ms;
            lower_t.scatter_ms = one_step_t.lower_deconv.scatter_ms;

            std::array<BlockTimings, kSwinBlocks> iter_block_timings{};
            for (int block = 0; block < kSwinBlocks; ++block) {
                iter_block_timings[static_cast<std::size_t>(block)] =
                    to_bench_block_timings(production_block_timings[static_cast<std::size_t>(block)]);
            }

            std::cout << "  stage10c_timestep_embed          " << one_step_t.timestep_embed_ms << " ms\n";
            std::cout << "  stage10c_block_adaln_modulation  " << one_step_t.block_adaln_modulation_ms << " ms\n";
            std::cout << "  stage10c_patch_direct_im2col     " << std::fixed << std::setprecision(6) << patch_t.im2col_ms << " ms\n";
            std::cout << "  stage10c_patch_direct_gemm       " << patch_t.gemm_ms << " ms\n";
            std::cout << "  stage10c_patch_direct_bias_bf16  " << patch_t.bias_ms << " ms\n";
            std::cout << "  stage10c_patch_direct_layernorm  " << patch_t.layernorm_ms << " ms\n";
            std::cout << "  stage10c_patch_direct_total      " << patch_t.total_ms() << " ms\n";
            std::cout << "  stage10c_const_im2col              " << const_t.im2col_ms << " ms\n";
            std::cout << "  stage10c_const_gemm                " << const_t.gemm_ms << " ms\n";
            std::cout << "  stage10c_const_bias_bf16           " << const_t.bias_ms << " ms\n";
            std::cout << "  stage10c_const_layernorm           " << const_t.layernorm_ms << " ms\n";
            std::cout << "  stage10c_const_total               " << const_t.total_ms() << " ms\n";
            std::cout << "  stage10c_h0_plus_const          " << one_step_t.h0_plus_const_ms << " ms\n";
            std::cout << "  stage10c_initial_token_to_window " << one_step_t.token_to_window_ms << " ms\n";
            std::cout << "  stage10c_final_window_to_token   " << one_step_t.window_to_token_ms << " ms\n";
            print_timing_line("stage10c_final_silu_embed", one_step_t.final_adaln.silu_ms);
            print_timing_line("stage10c_final_modulation", one_step_t.final_adaln.modulation_ms);
            print_timing_line(
                "stage10c_final_layernorm_affine_residual",
                one_step_t.final_adaln.layernorm_affine_residual_ms);
            print_timing_line("stage10c_final_adaln_residual_total", one_step_t.final_adaln.total_ms);
            std::cout << "  stage10c_deconv_upper_dida_gemm                " << upper_t.gemm_ms << " ms\n";
            std::cout << "  stage10c_deconv_upper_dida_scatter_unnorm_dida " << upper_t.scatter_ms << " ms\n";
            std::cout << "  stage10c_deconv_upper_dida_total               " << upper_t.total_ms() << " ms\n";
            std::cout << "  stage10c_deconv_lower_dida_gemm                " << lower_t.gemm_ms << " ms\n";
            std::cout << "  stage10c_deconv_lower_dida_scatter_unnorm_dida " << lower_t.scatter_ms << " ms\n";
            std::cout << "  stage10c_deconv_lower_dida_total               " << lower_t.total_ms() << " ms\n";
            std::cout << "  stage10c_iter_full_wall          " << summary.wall_ms << " ms\n";

            if (measured) {
                timestep_embed_total += one_step_t.timestep_embed_ms;
                block_adaln_modulation_total += one_step_t.block_adaln_modulation_ms;
                patch_total.im2col_ms += patch_t.im2col_ms;
                patch_total.gemm_ms += patch_t.gemm_ms;
                patch_total.bias_ms += patch_t.bias_ms;
                patch_total.layernorm_ms += patch_t.layernorm_ms;
                const_total.im2col_ms += const_t.im2col_ms;
                const_total.gemm_ms += const_t.gemm_ms;
                const_total.bias_ms += const_t.bias_ms;
                const_total.layernorm_ms += const_t.layernorm_ms;
                h_add_total += one_step_t.h0_plus_const_ms;
                initial_token_to_window_total += one_step_t.token_to_window_ms;
                chain_wall_total += one_step_t.block_chain.total_ms;
                final_window_to_token_total += one_step_t.window_to_token_ms;
                final_total.silu_ms += one_step_t.final_adaln.silu_ms;
                final_total.modulation_ms += one_step_t.final_adaln.modulation_ms;
                final_total.layernorm_affine_residual_ms +=
                    one_step_t.final_adaln.layernorm_affine_residual_ms;
                final_total.total_ms += one_step_t.final_adaln.total_ms;
                upper_deconv_total.gemm_ms += upper_t.gemm_ms;
                upper_deconv_total.scatter_ms += upper_t.scatter_ms;
                lower_deconv_total.gemm_ms += lower_t.gemm_ms;
                lower_deconv_total.scatter_ms += lower_t.scatter_ms;
                full_wall_total += summary.wall_ms;
                for (int block = 0; block < kSwinBlocks; ++block) {
                    accumulate_block_timing(
                        block_totals[static_cast<std::size_t>(block)],
                        iter_block_timings[static_cast<std::size_t>(block)]);
                }
            }
            continue;
        }

        const double timestep_embed_ms = generate_timestep_embed(
            timestep_hour,
            timestep_doy,
            timestep_step,
            step_embed_weights,
            hour_embed_weights,
            doy_embed_weights,
            embed,
            team);
        const double block_adaln_ms = generate_block_adaln_modulations(embed);
        std::cout << "  stage10c_timestep_embed          " << timestep_embed_ms << " ms\n";
        std::cout << "  stage10c_block_adaln_modulation  " << block_adaln_ms << " ms\n";
        const Stage10ConvTimings patch_t = run_stage10c_direct_patch_embed(
            dida_input,
            forcing,
            mean,
            stddev,
            channel_mask,
            patch_k,
            patch_weight_packed,
            patch_b,
            patch_norm,
            patch_im2col,
            patch_gemm,
            patch_middle,
            h0,
            m_block,
            team,
            projection_scratch);
        const Stage10ConvTimings const_t = run_stage10_conv_embed(
            "stage10c_const",
            const_input.data(),
            kConstChannels,
            const_k,
            const_weight_packed,
            const_b,
            const_norm,
            const_im2col,
            const_gemm,
            const_middle,
            const_embed,
            m_block,
            team,
            projection_scratch);
        const double h_add_ms = add_bf16_vectors(h0, const_embed, h_start, team);
        std::cout << "  stage10c_h0_plus_const          " << h_add_ms << " ms\n";

        const double token_to_window_ms = run_token_major_to_window_major_adapter(h_start, block_hidden, team);
        std::cout << "  stage10c_initial_token_to_window " << token_to_window_ms << " ms\n";

        std::array<BlockTimings, kSwinBlocks> iter_block_timings{};
        double chain_ms = 0.0;
        if (post_kernel == PostprocessKernel::Scalar) {
            std::array<fuxi_nova::model::sme::SwinBlockSmeTimings, kSwinBlocks> production_block_timings{};
            const fuxi_nova::model::sme::SwinBlockChainSmeTimings chain_timing =
                fuxi_nova::model::sme::run_swin_block_chain_window_major(
                    fuxi_nova::model::sme::SwinBlockChainSmeArgs{
                        block_hidden.data(),
                        block_parameter_views.data(),
                        kSwinBlocks,
                        cos_values.data(),
                        sin_values.data(),
                        shifted_last_row_mask.data(),
                        fuxi_nova::model::sme::SwinBlockWorkspaceView{
                            norm1_out.data(),
                            shifted_attn_input.data(),
                            fused.data(),
                            fuxi_nova::PackedQkvView{
                                packed.q.data(),
                                packed.k.data(),
                                packed.v.data(),
                                kWindowsTotal,
                            },
                            attn_packed_output.data(),
                            wo_input.data(),
                            attn_windows_output.data(),
                            attn_canonical_output.data(),
                            after_attn.data(),
                            norm2_out.data(),
                            w1_gate.data(),
                            w3_out.data(),
                            ffn_output.data(),
                        },
                        production_block_timings.data(),
                        kTokens,
                        kWindowsTotal,
                        m_block,
                        true,
                        print_swin_block_chain_progress,
                        "stage10c",
                    },
                    team,
                    projection_scratch.ptrs.data(),
                    attention_pipeline_scratch.data());
            chain_ms = chain_timing.total_ms;
            for (int block = 0; block < kSwinBlocks; ++block) {
                iter_block_timings[static_cast<std::size_t>(block)] =
                    to_bench_block_timings(production_block_timings[static_cast<std::size_t>(block)]);
            }
        } else {
            const auto chain_begin = Clock::now();
            const std::vector<std::uint16_t>* current_input = &block_hidden;
            for (int block = 0; block < kSwinBlocks; ++block) {
                std::cout << "  stage10c_progress run_block_begin block="
                          << std::setw(2) << std::setfill('0') << block << std::setfill(' ')
                          << " shifted=" << (((block % 2) == 1) ? "yes" : "no") << "\n";
                std::vector<std::uint16_t>& output = (block % 2) == 0 ? fallback_ping : fallback_pong;
                iter_block_timings[static_cast<std::size_t>(block)] =
                    run_one_block(block, *current_input, output);
                std::cout << "  stage10c_progress run_block_done  block="
                          << std::setw(2) << std::setfill('0') << block << std::setfill(' ')
                          << " wall_ms=" << std::fixed << std::setprecision(3)
                          << iter_block_timings[static_cast<std::size_t>(block)].total_ms
                          << " attn_ms=" << iter_block_timings[static_cast<std::size_t>(block)].attention.total_ms
                          << " ffn_ms=" << iter_block_timings[static_cast<std::size_t>(block)].ffn.total_ms
                          << "\n";
                current_input = &output;
            }
            chain_ms = elapsed_ms(chain_begin, Clock::now());
        }

        const std::vector<std::uint16_t>& final_block_output =
            post_kernel == PostprocessKernel::Scalar
                ? block_hidden
                : ((kSwinBlocks % 2) == 1 ? fallback_ping : fallback_pong);
        const double window_to_token_ms =
            run_window_major_to_token_major_adapter(final_block_output, final_block_token_major, team);
        std::cout << "  stage10c_final_window_to_token   " << window_to_token_ms << " ms\n";

        const FinalAdalnTimings final_t = run_final_adaln_residual_bf16(
            embed,
            final_block_token_major,
            h0,
            final_adaln_weight,
            final_adaln_bias,
            final_h,
            final_modulation,
            team);
        print_timing_line("stage10c_final_silu_embed", final_t.silu_ms);
        print_timing_line("stage10c_final_modulation", final_t.modulation_ms);
        print_timing_line("stage10c_final_layernorm_affine_residual", final_t.layernorm_affine_residual_ms);
        print_timing_line("stage10c_final_adaln_residual_total", final_t.total_ms);

        const Stage10DeconvTimings upper_t = run_stage10c_deconv_subset_to_dida(
            "stage10c_deconv_upper_dida",
            final_h,
            upper_weight_packed,
            upper_b,
            upper_selected,
            upper_dida,
            0,
            mean,
            stddev,
            upper_gemm,
            dida_output,
            m_block,
            team,
            projection_scratch);
        const Stage10DeconvTimings lower_t = run_stage10c_deconv_subset_to_dida(
            "stage10c_deconv_lower_dida",
            final_h,
            lower_weight_packed,
            lower_b,
            lower_selected,
            lower_dida,
            kUpperChannels,
            mean,
            stddev,
            lower_gemm,
            dida_output,
            m_block,
            team,
            projection_scratch);

        const double iter_wall_ms = elapsed_ms(iter_begin, Clock::now());
        std::cout << "  stage10c_iter_full_wall          " << iter_wall_ms << " ms\n";
        if (measured) {
            timestep_embed_total += timestep_embed_ms;
            block_adaln_modulation_total += block_adaln_ms;
            patch_total.im2col_ms += patch_t.im2col_ms;
            patch_total.gemm_ms += patch_t.gemm_ms;
            patch_total.bias_ms += patch_t.bias_ms;
            patch_total.layernorm_ms += patch_t.layernorm_ms;
            const_total.im2col_ms += const_t.im2col_ms;
            const_total.gemm_ms += const_t.gemm_ms;
            const_total.bias_ms += const_t.bias_ms;
            const_total.layernorm_ms += const_t.layernorm_ms;
            h_add_total += h_add_ms;
            initial_token_to_window_total += token_to_window_ms;
            chain_wall_total += chain_ms;
            final_window_to_token_total += window_to_token_ms;
            final_total.silu_ms += final_t.silu_ms;
            final_total.modulation_ms += final_t.modulation_ms;
            final_total.layernorm_affine_residual_ms += final_t.layernorm_affine_residual_ms;
            final_total.total_ms += final_t.total_ms;
            upper_deconv_total.gemm_ms += upper_t.gemm_ms;
            upper_deconv_total.scatter_ms += upper_t.scatter_ms;
            lower_deconv_total.gemm_ms += lower_t.gemm_ms;
            lower_deconv_total.scatter_ms += lower_t.scatter_ms;
            full_wall_total += iter_wall_ms;
            for (int block = 0; block < kSwinBlocks; ++block) {
                accumulate_block_timing(block_totals[static_cast<std::size_t>(block)], iter_block_timings[static_cast<std::size_t>(block)]);
            }
        }
    }

    const double inv = 1.0 / static_cast<double>(repeat);
    timestep_embed_total *= inv;
    block_adaln_modulation_total *= inv;
    patch_total.im2col_ms *= inv;
    patch_total.gemm_ms *= inv;
    patch_total.bias_ms *= inv;
    patch_total.layernorm_ms *= inv;
    const_total.im2col_ms *= inv;
    const_total.gemm_ms *= inv;
    const_total.bias_ms *= inv;
    const_total.layernorm_ms *= inv;
    h_add_total *= inv;
    initial_token_to_window_total *= inv;
    chain_wall_total *= inv;
    final_window_to_token_total *= inv;
    final_total.silu_ms *= inv;
    final_total.modulation_ms *= inv;
    final_total.layernorm_affine_residual_ms *= inv;
    final_total.total_ms *= inv;
    upper_deconv_total.gemm_ms *= inv;
    upper_deconv_total.scatter_ms *= inv;
    lower_deconv_total.gemm_ms *= inv;
    lower_deconv_total.scatter_ms *= inv;
    full_wall_total *= inv;
    for (int block = 0; block < kSwinBlocks; ++block) {
        scale_block_timing(block_totals[static_cast<std::size_t>(block)], inv);
    }

    std::cout << "\nStage10-C aggregate:\n";
    print_timing_line("stage10c_timestep_embed_total", timestep_embed_total);
    print_timing_line("stage10c_block_adaln_modulation_total", block_adaln_modulation_total);
    print_timing_line("stage10c_patch_direct_embed_total", patch_total.total_ms());
    print_timing_line("stage10c_const_embed_total", const_total.total_ms());
    print_timing_line("stage10c_h0_plus_const", h_add_total);
    print_timing_line("stage10c_initial_token_to_window", initial_token_to_window_total);
    print_timing_line("stage10c_30block_chain_wall", chain_wall_total);
    print_timing_line("stage10c_final_window_to_token", final_window_to_token_total);
    print_timing_line("stage10c_final_adaln_residual_total", final_total.total_ms);
    print_timing_line("stage10c_deconv_upper_dida_total", upper_deconv_total.total_ms());
    print_timing_line("stage10c_deconv_lower_dida_total", lower_deconv_total.total_ms());
    print_timing_line("stage10c_deconv_dida_total", upper_deconv_total.total_ms() + lower_deconv_total.total_ms());
    print_timing_line("stage10c_dida_direct_full_wall", full_wall_total);
    std::cout << "  nonfinite_stage10c_h_start=" << count_nonfinite_bf16(h_start) << "\n";
    std::cout << "  nonfinite_stage10c_final_h=" << count_nonfinite_bf16(final_h) << "\n";
    std::cout << "  nonfinite_stage10c_dida_output=" << count_nonfinite_f32(dida_output) << "\n";
    std::cout << "  checksum_stage10c_h_start=" << sparse_checksum_bf16(h_start.data(), h_start.size()) << "\n";
    std::cout << "  checksum_stage10c_final_h=" << sparse_checksum_bf16(final_h.data(), final_h.size()) << "\n";
    std::cout << "  checksum_stage10c_dida_output_f32=" << sparse_checksum_f32(dida_output.data(), dida_output.size()) << "\n";

    std::cout << "\nStage10-C compact block aggregate:\n";
    double even_wall = 0.0;
    double odd_wall = 0.0;
    double even_attn = 0.0;
    double odd_attn = 0.0;
    double even_ffn = 0.0;
    double odd_ffn = 0.0;
    int even_count = 0;
    int odd_count = 0;
    for (int block = 0; block < kSwinBlocks; ++block) {
        const BlockTimings& timing = block_totals[static_cast<std::size_t>(block)];
        if ((block % 2) == 0) {
            even_wall += timing.total_ms;
            even_attn += timing.attention.total_ms;
            even_ffn += timing.ffn.total_ms;
            ++even_count;
        } else {
            odd_wall += timing.total_ms;
            odd_attn += timing.attention.total_ms;
            odd_ffn += timing.ffn.total_ms;
            ++odd_count;
        }
    }
    std::cout << "  stage10c_even_avg_wall          " << even_wall / static_cast<double>(even_count) << " ms\n";
    std::cout << "  stage10c_odd_avg_wall           " << odd_wall / static_cast<double>(odd_count) << " ms\n";
    std::cout << "  stage10c_even_avg_attn          " << even_attn / static_cast<double>(even_count) << " ms\n";
    std::cout << "  stage10c_odd_avg_attn           " << odd_attn / static_cast<double>(odd_count) << " ms\n";
    std::cout << "  stage10c_even_avg_ffn           " << even_ffn / static_cast<double>(even_count) << " ms\n";
    std::cout << "  stage10c_odd_avg_ffn            " << odd_ffn / static_cast<double>(odd_count) << " ms\n";

    if (run_correctness) {
        std::cout << "\nStage10-C correctness:\n";
        print_float_check_line("stage10c_dynamic_embed_vs_py", compare_f32_to_f32(embed.data(), embed_ref.data(), kHidden));
        const std::vector<float> h0_ref = read_binary_exact<float>(dump_h0_path(stage9a_root), hidden_count);
        print_float_check_line("stage10c_h0_vs_py", compare_bf16_to_f32(h0.data(), h0_ref.data(), hidden_count));
        const std::vector<float> h_start_ref = read_binary_exact<float>(dump_stage9a_h_start_path(stage9a_root), hidden_count);
        print_float_check_line("stage10c_h_start_vs_py", compare_bf16_to_f32(h_start.data(), h_start_ref.data(), hidden_count));
        const std::vector<float> final_h_ref = read_binary_exact<float>(dump_final_h_path(stage9b_root), hidden_count);
        print_float_check_line("stage10c_final_h_vs_py", compare_bf16_to_f32(final_h.data(), final_h_ref.data(), hidden_count));
        const std::vector<float> dida_ref = read_binary_exact<float>(dump_stage10b_dida_output_path(stage10b_root), dida_count);
        print_float_check_line("stage10c_dida_output_vs_py", compare_f32_to_f32(dida_output.data(), dida_ref.data(), dida_count));
    } else {
        std::cout << "\nStage10-C correctness skipped: perf_only mode\n";
    }

    if (dump_dida_output) {
        const double dump_ms = write_stage10c_dida_output_dump(dida_output_dump_path, dida_output);
        std::cout << "\nStage10-C DIDA output dump:\n";
        std::cout << "  stage10c_dida_output_dump_path=" << dida_output_dump_path << "\n";
        std::cout << "  stage10c_dida_output_dump_meta=" << std::filesystem::path(dida_output_dump_path.string() + ".meta.json") << "\n";
        std::cout << "  stage10c_dida_output_dump_ms  " << std::fixed << std::setprecision(6) << dump_ms << " ms (not counted in hot wall)\n";
    }

    g_benchmark_sink += sparse_checksum_bf16(h_start.data(), h_start.size());
    g_benchmark_sink += sparse_checksum_bf16(final_h.data(), final_h.size());
    g_benchmark_sink += sparse_checksum_f32(dida_output.data(), dida_output.size());
    std::cout << "\ng_sink=" << std::fixed << std::setprecision(6) << g_benchmark_sink << "\n";
    return 0;
#endif
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && (std::string(argv[1]) == "stage10c" ||
                     std::string(argv[1]) == "stage10-c" ||
                     std::string(argv[1]) == "dida_direct_full")) {
        try {
            return run_stage10c_dida_direct_full_flow_mode(argc, argv);
        } catch (const std::exception& ex) {
            std::cerr << "Stage10-C DIDA-direct full-flow bench failed: " << ex.what() << "\n";
            return 1;
        }
    }

    if (argc > 1 && (std::string(argv[1]) == "stage10b" ||
                     std::string(argv[1]) == "stage10-b" ||
                     std::string(argv[1]) == "outer_wrapper")) {
        try {
            return run_stage10b_outer_wrapper_mode(argc, argv);
        } catch (const std::exception& ex) {
            std::cerr << "Stage10-B outer wrapper bench failed: " << ex.what() << "\n";
            return 1;
        }
    }

    if (argc > 1 && (std::string(argv[1]) == "stage10a" ||
                     std::string(argv[1]) == "stage10-a" ||
                     std::string(argv[1]) == "decoder_full")) {
        try {
            return run_stage10a_decoder_full_flow_mode(argc, argv);
        } catch (const std::exception& ex) {
            std::cerr << "Stage10-A decoder full-flow bench failed: " << ex.what() << "\n";
            return 1;
        }
    }
    if (argc > 1 && (std::string(argv[1]) == "stage7a" ||
                     std::string(argv[1]) == "stage7a2" ||
                     std::string(argv[1]) == "stage7-a2" ||
                     std::string(argv[1]) == "stage8b" ||
                     std::string(argv[1]) == "stage8-b" ||
                     std::string(argv[1]) == "stage8d" ||
                     std::string(argv[1]) == "stage8-d")) {
        try {
            return run_window_major_30block_chain_dump_mode(argc, argv);
        } catch (const std::exception& ex) {
            std::cerr << "WindowMajor 30-block chain bench failed: " << ex.what() << "\n";
            return 1;
        }
    }
    if (argc > 1 && std::string(argv[1]) == "stage6c") {
        try {
            return run_window_major_chain_dump_mode(argc, argv);
        } catch (const std::exception& ex) {
            std::cerr << "Stage6-C WindowMajor chain dump bench failed: " << ex.what() << "\n";
            return 1;
        }
    }
    if (argc > 1 &&
        (std::string(argv[1]) == "window_block" ||
         std::string(argv[1]) == "wm_block" ||
         std::string(argv[1]) == "stage6a" ||
         std::string(argv[1]) == "stage6b")) {
        try {
            return run_window_major_block_dump_mode(argc, argv);
        } catch (const std::exception& ex) {
            std::cerr << "Stage6 WindowMajor block dump bench failed: " << ex.what() << "\n";
            return 1;
        }
    }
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
