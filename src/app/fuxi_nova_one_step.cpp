#include "fuxi_nova/attention_ops.h"
#include "fuxi_nova/channel_mapping.h"
#include "fuxi_nova/dtype.h"
#include "fuxi_nova/model.h"
#include "fuxi_nova/model_sme.h"
#include "fuxi_nova/runtime_allocator.h"
#include "fuxi_nova/static_config.h"
#include "fuxi_nova/thread_team.h"

#ifndef FUXI_NOVA_ENABLE_SME
#define FUXI_NOVA_ENABLE_SME 0
#endif

#ifndef FUXI_NOVA_ENABLE_MPI
#define FUXI_NOVA_ENABLE_MPI 0
#endif

#ifndef FUXI_NOVA_ENABLE_FLASH_ATTENTION
#define FUXI_NOVA_ENABLE_FLASH_ATTENTION 0
#endif

#ifndef FUXI_NOVA_ENABLE_SVE
#define FUXI_NOVA_ENABLE_SVE 0
#endif

#if FUXI_NOVA_ENABLE_SME
#include "fuxi_nova/kernels/sme_kernel.h"
#endif

#if FUXI_NOVA_ENABLE_MPI
#include <mpi.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;
using fuxi_nova::StaticConfig;

constexpr int kEmbedFreq = 32;
constexpr int kPostprocessTileTokens = 32;
constexpr int kDefaultFfnTileRows = 512;
constexpr int kDefaultCpuStride = 38;
constexpr int kHbmNodeBase = 16;
constexpr float kRopeScale = 6.25f;
constexpr float kRopeTheta = 10000.0f;
constexpr const char* kDefaultReferenceOutput =
    "dump/stage10_c/nova_dida_output_f32_DidaNCHW_1x70x1801x3600.bin";

using fuxi_nova::model::sme::AttentionSoftmaxImpl;
using fuxi_nova::model::sme::FfnGateImpl;

[[maybe_unused]] double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

const char* attention_softmax_impl_name(AttentionSoftmaxImpl impl) {
    switch (impl) {
        case AttentionSoftmaxImpl::ProdDouble:
            return "prod_double";
        case AttentionSoftmaxImpl::SvePolyExp5:
            return "sve_poly_exp5";
        case AttentionSoftmaxImpl::SvePolyExp7:
            return "sve_poly_exp7";
        case AttentionSoftmaxImpl::SveFexpaExp2:
            return "sve_fexpa_exp2";
    }
    return "unknown";
}

const char* ffn_gate_impl_name(FfnGateImpl impl) {
    switch (impl) {
        case FfnGateImpl::ScalarSelected:
            return "scalar_selected";
        case FfnGateImpl::FastRational:
            return "fast_rational";
        case FfnGateImpl::SveFastRational:
            return "sve_fast_rational";
        case FfnGateImpl::SveFexpa:
            return "sve_fexpa";
    }
    return "unknown";
}

std::size_t plane_size() {
    return static_cast<std::size_t>(StaticConfig::kImageH) * StaticConfig::kImageW;
}

std::size_t hidden_count() {
    return static_cast<std::size_t>(StaticConfig::kTokens) * StaticConfig::kHidden;
}

std::size_t ffn_count() {
    return static_cast<std::size_t>(StaticConfig::kTokens) * StaticConfig::kFfnHidden;
}

std::size_t ffn_tile_count(int threads, int tile_rows) {
    return static_cast<std::size_t>(threads) *
           static_cast<std::size_t>(tile_rows) *
           StaticConfig::kFfnHidden;
}

std::size_t attention_packed_elements(int windows) {
    return static_cast<std::size_t>(windows) *
           StaticConfig::kHeads *
           StaticConfig::kWindowTokensPadded *
           StaticConfig::kHeadDim;
}

std::size_t align_up(std::size_t value, std::size_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

std::string format_mib(std::size_t bytes) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(3)
        << (static_cast<double>(bytes) / (1024.0 * 1024.0)) << " MiB";
    return out.str();
}

std::string proc_status_value(const char* key) {
#if defined(__linux__)
    std::ifstream in("/proc/self/status");
    std::string line;
    const std::string prefix = std::string(key) + ":";
    while (std::getline(in, line)) {
        if (line.rfind(prefix, 0) == 0) {
            const std::size_t first = line.find_first_not_of(" \t", prefix.size());
            return first == std::string::npos ? std::string() : line.substr(first);
        }
    }
#else
    (void)key;
#endif
    return "unavailable";
}

[[maybe_unused]] void print_process_memory_status(int rank, const char* label) {
    std::cout << "rank=" << rank
              << " memory_status label=" << label
              << " VmRSS=\"" << proc_status_value("VmRSS") << "\""
              << " VmHWM=\"" << proc_status_value("VmHWM") << "\""
              << " VmSize=\"" << proc_status_value("VmSize") << "\""
              << "\n";
}

struct WorkspaceMemoryRecord {
    std::string name;
    std::string tier;
    std::string slot;
    int numa_node = -1;
    std::size_t logical_bytes = 0;
    std::size_t capacity_bytes = 0;
};

struct WorkspaceMemoryTotals {
    std::size_t logical_bytes = 0;
    std::size_t capacity_bytes = 0;
    std::size_t ddr_logical_bytes = 0;
    std::size_t ddr_capacity_bytes = 0;
    std::size_t hbm_logical_bytes = 0;
    std::size_t hbm_capacity_bytes = 0;
};

void add_workspace_record(
    std::vector<WorkspaceMemoryRecord>& records,
    std::string name,
    std::string tier,
    std::string slot,
    int numa_node,
    std::size_t logical_bytes,
    std::size_t capacity_bytes) {
    records.push_back(WorkspaceMemoryRecord{
        std::move(name),
        std::move(tier),
        std::move(slot),
        numa_node,
        logical_bytes,
        capacity_bytes,
    });
}

template <typename T>
void add_vector_record(
    std::vector<WorkspaceMemoryRecord>& records,
    const char* name,
    const std::vector<T>& values) {
    add_workspace_record(
        records,
        name,
        "DDR",
        "-",
        -1,
        values.size() * sizeof(T),
        values.capacity() * sizeof(T));
}

void print_workspace_memory_records(
    int rank,
    const char* label,
    const std::vector<WorkspaceMemoryRecord>& records,
    bool detail) {
    WorkspaceMemoryTotals totals;
    for (const WorkspaceMemoryRecord& record : records) {
        totals.logical_bytes += record.logical_bytes;
        totals.capacity_bytes += record.capacity_bytes;
        if (record.tier == "HBM") {
            totals.hbm_logical_bytes += record.logical_bytes;
            totals.hbm_capacity_bytes += record.capacity_bytes;
        } else {
            totals.ddr_logical_bytes += record.logical_bytes;
            totals.ddr_capacity_bytes += record.capacity_bytes;
        }
    }

    std::cout << "rank=" << rank
              << " workspace_accounting label=" << label
              << " logical_bytes=" << totals.logical_bytes
              << " logical_mib=\"" << format_mib(totals.logical_bytes) << "\""
              << " capacity_bytes=" << totals.capacity_bytes
              << " capacity_mib=\"" << format_mib(totals.capacity_bytes) << "\""
              << " ddr_logical_bytes=" << totals.ddr_logical_bytes
              << " ddr_capacity_bytes=" << totals.ddr_capacity_bytes
              << " hbm_logical_bytes=" << totals.hbm_logical_bytes
              << " hbm_capacity_bytes=" << totals.hbm_capacity_bytes
              << " hbm_capacity_mib=\"" << format_mib(totals.hbm_capacity_bytes) << "\""
              << "\n";

    if (!detail) {
        return;
    }
    for (const WorkspaceMemoryRecord& record : records) {
        if (record.logical_bytes == 0 && record.capacity_bytes == 0) {
            continue;
        }
        std::cout << "rank=" << rank
                  << " workspace_buffer label=" << label
                  << " name=" << record.name
                  << " tier=" << record.tier
                  << " slot=" << record.slot
                  << " numa_node=" << record.numa_node
                  << " logical_bytes=" << record.logical_bytes
                  << " logical_mib=\"" << format_mib(record.logical_bytes) << "\""
                  << " capacity_bytes=" << record.capacity_bytes
                  << " capacity_mib=\"" << format_mib(record.capacity_bytes) << "\""
                  << "\n";
    }
}

void print_rank_progress(
    int rank,
    const std::string& stage,
    double elapsed,
    int block = -1,
    int iter = -1) {
    std::cout << "rank=" << rank << " progress=" << stage;
    if (block >= 0) {
        std::cout << " block=" << block;
    }
    if (iter >= 0) {
        std::cout << " iter=" << iter;
    }
    if (elapsed >= 0.0) {
        std::cout << " elapsed_ms=" << std::fixed << std::setprecision(3) << elapsed;
    }
    std::cout << "\n";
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

std::filesystem::path model_buffer_path(
    const std::filesystem::path& root,
    const std::string& filename) {
    const std::filesystem::path path = root / filename;
    if (std::filesystem::exists(path)) {
        return path;
    }
    throw std::runtime_error("missing model buffer file: " + path.string());
}

std::filesystem::path resolve_weight_file(
    const std::filesystem::path& weight_root,
    const std::string& subdir,
    const std::string& filename) {
    const std::filesystem::path nested = weight_root / subdir / filename;
    if (std::filesystem::exists(nested)) {
        return nested;
    }
    const std::filesystem::path direct = weight_root / filename;
    if (std::filesystem::exists(direct)) {
        return direct;
    }
    throw std::runtime_error("missing weight file: " + nested.string() + " or " + direct.string());
}

std::vector<std::uint16_t> load_bf16_weight(
    const std::filesystem::path& weight_root,
    const std::string& filename,
    std::size_t expected_count) {
    return read_binary_exact<std::uint16_t>(
        resolve_weight_file(weight_root, "weights", filename),
        expected_count);
}

std::vector<float> load_f32_weight(
    const std::filesystem::path& weight_root,
    const std::string& filename,
    std::size_t expected_count) {
    return read_binary_exact<float>(
        resolve_weight_file(weight_root, "weights_f32", filename),
        expected_count);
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

std::string timestep_embed_filename(const std::string& name, int mlp_index, const char* kind) {
    return "decoder_" + name + "_embed_mlp_" + std::to_string(mlp_index) + "_" + kind + ".bin";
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

std::vector<std::uint16_t> pack_conv_weight_for_sme(
    const std::vector<std::uint16_t>& weight,
    int in_ch,
    int out_ch,
    int kh,
    int kw,
    int k_padded) {
    std::vector<std::uint16_t> packed(
        static_cast<std::size_t>(k_padded) * out_ch,
        fuxi_nova::f32_to_bf16(0.0f));
    const int k_raw = in_ch * kh * kw;
    for (int kk = 0; kk < k_padded; kk += 2) {
        for (int oc = 0; oc < out_ch; ++oc) {
            for (int lane = 0; lane < 2; ++lane) {
                const int k = kk + lane;
                std::uint16_t value = fuxi_nova::f32_to_bf16(0.0f);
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

std::vector<std::uint16_t> pack_deconv_weight_subset_for_sme(
    const std::vector<std::uint16_t>& weight,
    int in_ch,
    int out_ch,
    int kh,
    int kw,
    const std::vector<int>& selected_out_channels) {
    const int n = static_cast<int>(selected_out_channels.size()) * kh * kw;
    std::vector<std::uint16_t> packed(
        static_cast<std::size_t>(in_ch) * n,
        fuxi_nova::f32_to_bf16(0.0f));
    for (int kk = 0; kk < in_ch; kk += 2) {
        for (int col = 0; col < n; ++col) {
            const int selected_index = col / (kh * kw);
            const int oc = selected_out_channels[static_cast<std::size_t>(selected_index)];
            const int rem = col % (kh * kw);
            const int r = rem / kw;
            const int c = rem % kw;
            for (int lane = 0; lane < 2; ++lane) {
                const int ic = kk + lane;
                const std::uint16_t value =
                    weight[(((static_cast<std::size_t>(ic) * out_ch + oc) * kh + r) * kw + c)];
                packed[static_cast<std::size_t>(kk) * n + 2 * col + lane] = value;
            }
        }
    }
    return packed;
}

std::vector<std::uint16_t> load_qkv_weight_transposed(
    const std::filesystem::path& weight_root,
    int block) {
    const std::size_t single_count =
        static_cast<std::size_t>(StaticConfig::kHidden) * StaticConfig::kHidden;
    const std::vector<std::uint16_t> wq =
        load_bf16_weight(weight_root, attention_weight_filename(block, "wq"), single_count);
    const std::vector<std::uint16_t> wk =
        load_bf16_weight(weight_root, attention_weight_filename(block, "wk"), single_count);
    const std::vector<std::uint16_t> wv =
        load_bf16_weight(weight_root, attention_weight_filename(block, "wv"), single_count);

    std::vector<std::uint16_t> fused(
        static_cast<std::size_t>(StaticConfig::kHidden) * 3 * StaticConfig::kHidden);
    for (int row = 0; row < StaticConfig::kHidden; ++row) {
        std::uint16_t* dst =
            fused.data() + static_cast<std::size_t>(row) * 3 * StaticConfig::kHidden;
        std::copy_n(wq.data() + static_cast<std::size_t>(row) * StaticConfig::kHidden,
                    StaticConfig::kHidden,
                    dst);
        std::copy_n(wk.data() + static_cast<std::size_t>(row) * StaticConfig::kHidden,
                    StaticConfig::kHidden,
                    dst + StaticConfig::kHidden);
        std::copy_n(wv.data() + static_cast<std::size_t>(row) * StaticConfig::kHidden,
                    StaticConfig::kHidden,
                    dst + 2 * StaticConfig::kHidden);
    }
    return fused;
}

std::vector<std::uint16_t> load_ffn_weight_transposed(
    const std::filesystem::path& weight_root,
    int block,
    const char* name) {
    const std::size_t expected_count =
        (std::string(name) == "w2")
            ? static_cast<std::size_t>(StaticConfig::kFfnHidden) * StaticConfig::kHidden
            : static_cast<std::size_t>(StaticConfig::kHidden) * StaticConfig::kFfnHidden;
    return load_bf16_weight(weight_root, ffn_weight_filename(block, name), expected_count);
}

struct TimestepLayerStorage {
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

TimestepLayerStorage load_timestep_layer(
    const std::filesystem::path& weight_root,
    const std::string& name,
    bool periodic) {
    TimestepLayerStorage weights;
    weights.w0 = load_f32_weight(
        weight_root,
        timestep_embed_filename(name, 0, "weight"),
        static_cast<std::size_t>(StaticConfig::kHidden) * kEmbedFreq);
    weights.b0 = load_f32_weight(
        weight_root,
        timestep_embed_filename(name, 0, "bias"),
        StaticConfig::kHidden);
    weights.w2 = load_f32_weight(
        weight_root,
        timestep_embed_filename(name, 2, "weight"),
        static_cast<std::size_t>(StaticConfig::kHidden) * StaticConfig::kHidden);
    weights.b2 = load_f32_weight(
        weight_root,
        timestep_embed_filename(name, 2, "bias"),
        StaticConfig::kHidden);
    weights.periodic = periodic;
    return weights;
}

struct TimestepStorage {
    TimestepLayerStorage step;
    TimestepLayerStorage hour;
    TimestepLayerStorage doy;

    fuxi_nova::TimestepEmbedWeights view() const {
        return fuxi_nova::TimestepEmbedWeights{
            step.view(),
            hour.view(),
            doy.view(),
        };
    }
};

struct PackedQkvStorage {
    std::vector<std::uint16_t> q;
    std::vector<std::uint16_t> k;
    std::vector<std::uint16_t> v;

    PackedQkvStorage() = default;

    explicit PackedQkvStorage(int windows)
        : q(attention_packed_elements(windows)),
          k(attention_packed_elements(windows)),
          v(attention_packed_elements(windows)) {}

    fuxi_nova::PackedQkvView view(int windows) {
        return fuxi_nova::PackedQkvView{q.data(), k.data(), v.data(), windows};
    }
};

struct ProjectionScratch {
    std::vector<void*> raw;
    std::vector<std::uint16_t*> ptrs;
    std::size_t bytes_per_thread = 0;

    ProjectionScratch(int threads, int m_block, int max_k, int group_blocks = 1) {
        raw.resize(static_cast<std::size_t>(threads), nullptr);
        ptrs.resize(static_cast<std::size_t>(threads), nullptr);
        const int effective_group_blocks = std::max(1, group_blocks);
        const std::size_t bytes =
            static_cast<std::size_t>(m_block) *
            max_k *
            static_cast<std::size_t>(effective_group_blocks) *
            sizeof(std::uint16_t);
        bytes_per_thread = bytes;
        for (int tid = 0; tid < threads; ++tid) {
            void* ptr = nullptr;
            if (posix_memalign(&ptr, 64, bytes) != 0) {
                throw std::bad_alloc();
            }
            raw[static_cast<std::size_t>(tid)] = ptr;
            ptrs[static_cast<std::size_t>(tid)] = static_cast<std::uint16_t*>(ptr);
        }
    }

    ProjectionScratch(const ProjectionScratch&) = delete;
    ProjectionScratch& operator=(const ProjectionScratch&) = delete;

    ~ProjectionScratch() {
        for (void* ptr : raw) {
            std::free(ptr);
        }
    }

    std::size_t capacity_bytes() const {
        return raw.size() * bytes_per_thread;
    }
};

struct FloatMatrixScratch {
    std::vector<void*> raw;
    std::vector<float*> ptrs;
    std::size_t bytes_per_thread = 0;

    FloatMatrixScratch(int threads, int rows, int cols, bool enabled) {
        if (!enabled) {
            return;
        }
        raw.resize(static_cast<std::size_t>(threads), nullptr);
        ptrs.resize(static_cast<std::size_t>(threads), nullptr);
        const std::size_t bytes =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * sizeof(float);
        bytes_per_thread = bytes;
        for (int tid = 0; tid < threads; ++tid) {
            void* ptr = nullptr;
            if (posix_memalign(&ptr, 64, bytes) != 0) {
                throw std::bad_alloc();
            }
            raw[static_cast<std::size_t>(tid)] = ptr;
            ptrs[static_cast<std::size_t>(tid)] = static_cast<float*>(ptr);
        }
    }

    FloatMatrixScratch(const FloatMatrixScratch&) = delete;
    FloatMatrixScratch& operator=(const FloatMatrixScratch&) = delete;

    ~FloatMatrixScratch() {
        for (void* ptr : raw) {
            std::free(ptr);
        }
    }

    std::size_t capacity_bytes() const {
        return raw.size() * bytes_per_thread;
    }
};

struct RopeScratch {
    std::vector<std::uint16_t> q;
    std::vector<std::uint16_t> k;
    std::vector<std::uint16_t> v;

    RopeScratch()
        : q(static_cast<std::size_t>(StaticConfig::kHeads) *
            kPostprocessTileTokens *
            StaticConfig::kHeadDim),
          k(q.size()),
          v(q.size()) {}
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
    std::vector<std::uint16_t> o_partial;
    std::vector<float> flash_row_max;
    std::vector<float> flash_row_sum;
    std::vector<float> flash_o_acc;

    AttentionScratch()
        : q_packed(static_cast<std::size_t>(StaticConfig::kWindowTokensPadded) *
                   StaticConfig::kHeadDim),
          kt_rowmajor(static_cast<std::size_t>(StaticConfig::kHeadDim) *
                      StaticConfig::kWindowTokensPadded),
          kt_packed(kt_rowmajor.size()),
          v_packed(q_packed.size()),
          s(static_cast<std::size_t>(StaticConfig::kWindowTokensPadded) *
            StaticConfig::kWindowTokensPadded),
          p(s.size()),
          p_packed(s.size()),
          softmax_scratch(StaticConfig::kWindowTokens),
          o_partial(static_cast<std::size_t>(StaticConfig::kAttnTile) *
                    StaticConfig::kHeadDim),
          flash_row_max(StaticConfig::kAttnTile),
          flash_row_sum(StaticConfig::kAttnTile),
          flash_o_acc(static_cast<std::size_t>(StaticConfig::kAttnTile) *
                      StaticConfig::kHeadDim) {}
};

struct HbmWorkspaceSlots {
    static constexpr std::size_t kMiB = 1024ULL * 1024ULL;
    static constexpr std::size_t kSlotL0Bytes = 1536ULL * kMiB;
    static constexpr std::size_t kSlotL1Bytes = 768ULL * kMiB;
    static constexpr std::size_t kSlotHBytes = 256ULL * kMiB;
    static constexpr std::size_t kSlotStateBytes = 256ULL * kMiB;
    static constexpr std::size_t kSlotWeightSingleBytes = 64ULL * kMiB;
    static constexpr std::size_t kSlotWeightDoubleBytes = 128ULL * kMiB;

    bool enabled = false;
    int numa_node = -1;
    bool weight_slot_enabled = false;
    bool weight_slot_double_buffered = false;
    fuxi_nova::RuntimeAllocation slot_l0;
    fuxi_nova::RuntimeAllocation slot_l1;
    fuxi_nova::RuntimeAllocation slot_h0;
    fuxi_nova::RuntimeAllocation slot_h1;
    fuxi_nova::RuntimeAllocation slot_h2;
    fuxi_nova::RuntimeAllocation slot_state;
    fuxi_nova::RuntimeAllocation slot_weight;

    void allocate(int node, bool allocate_weight_slot, bool double_buffer_weight_slot) {
        enabled = true;
        numa_node = node;
        weight_slot_enabled = allocate_weight_slot;
        weight_slot_double_buffered = allocate_weight_slot && double_buffer_weight_slot;
        slot_l0 = fuxi_nova::allocate_runtime_bytes(
            kSlotL0Bytes,
            64,
            fuxi_nova::RuntimeMemoryTier::HBM,
            node);
        slot_l1 = fuxi_nova::allocate_runtime_bytes(
            kSlotL1Bytes,
            64,
            fuxi_nova::RuntimeMemoryTier::HBM,
            node);
        slot_h0 = fuxi_nova::allocate_runtime_bytes(
            kSlotHBytes,
            64,
            fuxi_nova::RuntimeMemoryTier::HBM,
            node);
        slot_h1 = fuxi_nova::allocate_runtime_bytes(
            kSlotHBytes,
            64,
            fuxi_nova::RuntimeMemoryTier::HBM,
            node);
        slot_h2 = fuxi_nova::allocate_runtime_bytes(
            kSlotHBytes,
            64,
            fuxi_nova::RuntimeMemoryTier::HBM,
            node);
        slot_state = fuxi_nova::allocate_runtime_bytes(
            kSlotStateBytes,
            64,
            fuxi_nova::RuntimeMemoryTier::HBM,
            node);
        if (weight_slot_enabled) {
            slot_weight = fuxi_nova::allocate_runtime_bytes(
                weight_slot_double_buffered ? kSlotWeightDoubleBytes : kSlotWeightSingleBytes,
                64,
                fuxi_nova::RuntimeMemoryTier::HBM,
                node);
        }
        std::memset(slot_l0.ptr, 0, slot_l0.bytes);
        std::memset(slot_l1.ptr, 0, slot_l1.bytes);
        std::memset(slot_h0.ptr, 0, slot_h0.bytes);
        std::memset(slot_h1.ptr, 0, slot_h1.bytes);
        std::memset(slot_h2.ptr, 0, slot_h2.bytes);
        std::memset(slot_state.ptr, 0, slot_state.bytes);
        if (weight_slot_enabled) {
            std::memset(slot_weight.ptr, 0, slot_weight.bytes);
        }
    }

    std::size_t capacity_bytes() const {
        return (slot_l0.ptr == nullptr ? 0 : slot_l0.bytes) +
               (slot_l1.ptr == nullptr ? 0 : slot_l1.bytes) +
               (slot_h0.ptr == nullptr ? 0 : slot_h0.bytes) +
               (slot_h1.ptr == nullptr ? 0 : slot_h1.bytes) +
               (slot_h2.ptr == nullptr ? 0 : slot_h2.bytes) +
               (slot_state.ptr == nullptr ? 0 : slot_state.bytes) +
               (slot_weight.ptr == nullptr ? 0 : slot_weight.bytes);
    }

    std::uint16_t* u16_ptr(
        fuxi_nova::RuntimeAllocation& slot,
        std::size_t offset_bytes,
        std::size_t elements,
        const char* name) {
        if (!enabled || slot.ptr == nullptr) {
            throw std::logic_error(std::string("HBM slot is not allocated for ") + name);
        }
        const std::size_t bytes = elements * sizeof(std::uint16_t);
        if (offset_bytes + bytes > slot.bytes) {
            throw std::runtime_error(
                std::string("HBM slot overflow for ") + name +
                ": need offset=" + std::to_string(offset_bytes) +
                " bytes=" + std::to_string(bytes) +
                " slot=" + std::to_string(slot.bytes));
        }
        auto* base = static_cast<std::uint8_t*>(slot.ptr);
        return reinterpret_cast<std::uint16_t*>(base + offset_bytes);
    }

    void append_records(std::vector<WorkspaceMemoryRecord>& records) const {
        if (!enabled) {
            return;
        }
        add_workspace_record(records, "slot_L0", "HBM", "L0", numa_node, 0, slot_l0.bytes);
        add_workspace_record(records, "slot_L1", "HBM", "L1", numa_node, 0, slot_l1.bytes);
        add_workspace_record(records, "slot_H0", "HBM", "H0", numa_node, 0, slot_h0.bytes);
        add_workspace_record(records, "slot_H1", "HBM", "H1", numa_node, 0, slot_h1.bytes);
        add_workspace_record(records, "slot_H2", "HBM", "H2", numa_node, 0, slot_h2.bytes);
        add_workspace_record(records, "slot_STATE", "HBM", "STATE", numa_node, 0, slot_state.bytes);
        if (slot_weight.ptr != nullptr) {
            add_workspace_record(records, "slot_WEIGHT", "HBM", "WEIGHT", numa_node, 0, slot_weight.bytes);
        }
    }
};

struct BlockAssets {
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

struct OneStepAssets {
    std::vector<float> const_input;
    std::vector<float> mean85;
    std::vector<float> std85;
    std::vector<std::uint8_t> channel_mask85;

    std::vector<std::uint16_t> patch_weight_packed;
    std::vector<std::uint16_t> patch_bias;
    std::vector<float> patch_norm;
    std::vector<std::uint16_t> const_weight_packed;
    std::vector<std::uint16_t> const_bias;
    std::vector<float> const_norm;

    TimestepStorage timestep;
    std::vector<BlockAssets> blocks;
    std::vector<fuxi_nova::model::sme::SwinBlockParameterView> block_views;
    std::vector<const std::uint16_t*> adaln_weight_ptrs;
    std::vector<const std::uint16_t*> adaln_bias_ptrs;
    std::vector<float*> adaln_modulation_ptrs;

    std::vector<float> cos_values;
    std::vector<float> sin_values;
    std::vector<float> shifted_last_row_mask;

    std::vector<std::uint16_t> final_adaln_weight;
    std::vector<std::uint16_t> final_adaln_bias;

    std::vector<int> upper_selected;
    std::vector<int> upper_dida;
    std::vector<int> lower_selected;
    std::vector<int> lower_dida;
    std::vector<std::uint16_t> upper_weight_packed;
    std::vector<std::uint16_t> upper_bias;
    std::vector<std::uint16_t> lower_weight_packed;
    std::vector<std::uint16_t> lower_bias;
};

void build_freqs(std::vector<float>& cos_values, std::vector<float>& sin_values) {
    constexpr int kHalfDim = StaticConfig::kHeadDim / 2;
    const int positions = StaticConfig::kWindows * StaticConfig::kWindowTokens;
    cos_values.resize(static_cast<std::size_t>(positions) * kHalfDim);
    sin_values.resize(static_cast<std::size_t>(positions) * kHalfDim);

    std::array<float, kHalfDim> inv_freq{};
    for (int d = 0; d < kHalfDim; ++d) {
        inv_freq[static_cast<std::size_t>(d)] =
            1.0f / std::pow(kRopeTheta,
                            (2.0f * static_cast<float>(d)) /
                                static_cast<float>(StaticConfig::kHeadDim));
    }

    for (int pos = 0; pos < positions; ++pos) {
        const float t = static_cast<float>(pos) / kRopeScale;
        for (int d = 0; d < kHalfDim; ++d) {
            const float phase = t * inv_freq[static_cast<std::size_t>(d)];
            cos_values[static_cast<std::size_t>(pos) * kHalfDim + d] = std::cos(phase);
            sin_values[static_cast<std::size_t>(pos) * kHalfDim + d] = std::sin(phase);
        }
    }
}

std::vector<int> make_upper_selected_channels() {
    std::vector<int> out;
    out.reserve(StaticConfig::kUpperChannels);
    for (int c = 0; c < StaticConfig::kUpperChannels; ++c) {
        out.push_back(c);
    }
    return out;
}

std::vector<int> map_fuxi_channels_to_dida(
    const std::vector<int>& local_channels,
    int fuxi_offset) {
    std::vector<int> out;
    out.reserve(local_channels.size());
    for (const int local : local_channels) {
        const int dida = fuxi_nova::fuxi_to_dida_channel(fuxi_offset + local);
        if (dida < 0) {
            throw std::runtime_error(
                "selected Fuxi channel has no DIDA output mapping: " +
                std::to_string(fuxi_offset + local));
        }
        out.push_back(dida);
    }
    return out;
}

void validate_dida_coverage(const std::vector<int>& upper, const std::vector<int>& lower) {
    std::array<int, StaticConfig::kDidaChannels> coverage{};
    coverage.fill(0);
    for (const int c : upper) {
        ++coverage[static_cast<std::size_t>(c)];
    }
    for (const int c : lower) {
        ++coverage[static_cast<std::size_t>(c)];
    }
    for (int c = 0; c < StaticConfig::kDidaChannels; ++c) {
        if (coverage[static_cast<std::size_t>(c)] != 1) {
            throw std::runtime_error(
                "DIDA output channel coverage mismatch at channel " + std::to_string(c));
        }
    }
}

[[maybe_unused]] OneStepAssets load_one_step_assets(
    const std::filesystem::path& weight_root,
    const std::filesystem::path& buffer_root,
    int rank,
    int world_size,
    bool progress) {
    const auto load_begin = Clock::now();
    const std::size_t plane = plane_size();
    const int patch_k_raw = StaticConfig::kInputChannels * StaticConfig::kPatch * StaticConfig::kPatch;
    const int patch_k = (patch_k_raw + 1) & ~1;
    const int const_k = StaticConfig::kConstChannels * StaticConfig::kPatch * StaticConfig::kPatch;

    OneStepAssets assets;
    assets.const_input = read_binary_exact<float>(
        model_buffer_path(buffer_root, "const_f32_6x1801x3600.bin"),
        static_cast<std::size_t>(StaticConfig::kConstChannels) * plane);
    assets.mean85 = read_binary_exact<float>(
        model_buffer_path(buffer_root, "mean_f32_85.bin"),
        StaticConfig::kInputChannels);
    assets.std85 = read_binary_exact<float>(
        model_buffer_path(buffer_root, "std_f32_85.bin"),
        StaticConfig::kInputChannels);
    assets.channel_mask85 = read_binary_exact<std::uint8_t>(
        model_buffer_path(buffer_root, "channel_mask_u8_85x1801x3600.bin"),
        static_cast<std::size_t>(StaticConfig::kInputChannels) * plane);
    if (progress) {
        print_rank_progress(rank, "assets_model_buffers_done", elapsed_ms(load_begin, Clock::now()));
    }

    if (rank == 0) {
        std::cout << "loading and packing weights for " << world_size << " rank(s)\n";
    }

    const auto patch_w = load_bf16_weight(
        weight_root,
        "decoder_patch_embed_input_proj_weight.bin",
        static_cast<std::size_t>(StaticConfig::kHidden) *
            StaticConfig::kInputChannels *
            StaticConfig::kPatch *
            StaticConfig::kPatch);
    assets.patch_bias = load_bf16_weight(
        weight_root,
        "decoder_patch_embed_input_proj_bias.bin",
        StaticConfig::kHidden);
    assets.patch_norm = load_f32_weight(
        weight_root,
        "decoder_patch_embed_norm_weight.bin",
        StaticConfig::kHidden);

    const auto const_w = load_bf16_weight(
        weight_root,
        "decoder_const_embed_proj_weight.bin",
        static_cast<std::size_t>(StaticConfig::kHidden) *
            StaticConfig::kConstChannels *
            StaticConfig::kPatch *
            StaticConfig::kPatch);
    assets.const_bias = load_bf16_weight(
        weight_root,
        "decoder_const_embed_proj_bias.bin",
        StaticConfig::kHidden);
    assets.const_norm = load_f32_weight(
        weight_root,
        "decoder_const_embed_norm_weight.bin",
        StaticConfig::kHidden);
    assets.patch_weight_packed = pack_conv_weight_for_sme(
        patch_w,
        StaticConfig::kInputChannels,
        StaticConfig::kHidden,
        StaticConfig::kPatch,
        StaticConfig::kPatch,
        patch_k);
    assets.const_weight_packed = pack_conv_weight_for_sme(
        const_w,
        StaticConfig::kConstChannels,
        StaticConfig::kHidden,
        StaticConfig::kPatch,
        StaticConfig::kPatch,
        const_k);
    if (progress) {
        print_rank_progress(rank, "assets_embed_weights_done", elapsed_ms(load_begin, Clock::now()));
    }

    assets.timestep.step = load_timestep_layer(weight_root, "step", false);
    assets.timestep.hour = load_timestep_layer(weight_root, "hour", true);
    assets.timestep.doy = load_timestep_layer(weight_root, "doy", true);
    if (progress) {
        print_rank_progress(rank, "assets_timestep_weights_done", elapsed_ms(load_begin, Clock::now()));
    }

    assets.blocks.resize(StaticConfig::kBlocks);
    assets.block_views.resize(StaticConfig::kBlocks);
    assets.adaln_weight_ptrs.resize(StaticConfig::kBlocks);
    assets.adaln_bias_ptrs.resize(StaticConfig::kBlocks);
    assets.adaln_modulation_ptrs.resize(StaticConfig::kBlocks);
    for (int block = 0; block < StaticConfig::kBlocks; ++block) {
        BlockAssets& block_assets = assets.blocks[static_cast<std::size_t>(block)];
        block_assets.norm1_weight = load_bf16_weight(
            weight_root,
            norm_weight_filename(block, "norm1"),
            StaticConfig::kHidden);
        block_assets.norm2_weight = load_bf16_weight(
            weight_root,
            norm_weight_filename(block, "norm2"),
            StaticConfig::kHidden);

        const auto qkv = load_qkv_weight_transposed(weight_root, block);
        const auto wo = load_bf16_weight(
            weight_root,
            attention_weight_filename(block, "wo"),
            static_cast<std::size_t>(StaticConfig::kHidden) * StaticConfig::kHidden);
        const auto w1 = load_ffn_weight_transposed(weight_root, block, "w1");
        const auto w3 = load_ffn_weight_transposed(weight_root, block, "w3");
        const auto w2 = load_ffn_weight_transposed(weight_root, block, "w2");

        block_assets.qkv_weight_packed.resize(qkv.size());
        block_assets.wo_weight_packed.resize(wo.size());
        block_assets.w1_packed.resize(w1.size());
        block_assets.w3_packed.resize(w3.size());
        block_assets.w2_packed.resize(w2.size());
        pack_b_2way(qkv.data(), block_assets.qkv_weight_packed.data(), StaticConfig::kHidden, 3 * StaticConfig::kHidden);
        pack_b_2way(wo.data(), block_assets.wo_weight_packed.data(), StaticConfig::kHidden, StaticConfig::kHidden);
        pack_b_2way(w1.data(), block_assets.w1_packed.data(), StaticConfig::kHidden, StaticConfig::kFfnHidden);
        pack_b_2way(w3.data(), block_assets.w3_packed.data(), StaticConfig::kHidden, StaticConfig::kFfnHidden);
        pack_b_2way(w2.data(), block_assets.w2_packed.data(), StaticConfig::kFfnHidden, StaticConfig::kHidden);

        block_assets.adaln_weight = load_bf16_weight(
            weight_root,
            adaln_weight_filename(block),
            static_cast<std::size_t>(4) * StaticConfig::kHidden * StaticConfig::kHidden);
        block_assets.adaln_bias = load_bf16_weight(
            weight_root,
            adaln_bias_filename(block),
            static_cast<std::size_t>(4) * StaticConfig::kHidden);
        block_assets.modulation.resize(static_cast<std::size_t>(4) * StaticConfig::kHidden);

        assets.adaln_weight_ptrs[static_cast<std::size_t>(block)] = block_assets.adaln_weight.data();
        assets.adaln_bias_ptrs[static_cast<std::size_t>(block)] = block_assets.adaln_bias.data();
        assets.adaln_modulation_ptrs[static_cast<std::size_t>(block)] = block_assets.modulation.data();
        assets.block_views[static_cast<std::size_t>(block)] =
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
        if (progress && ((block + 1) % 5 == 0 || block + 1 == StaticConfig::kBlocks)) {
            print_rank_progress(rank, "assets_block_weights_done", elapsed_ms(load_begin, Clock::now()), block);
        }
    }

    build_freqs(assets.cos_values, assets.sin_values);
    assets.shifted_last_row_mask.resize(
        static_cast<std::size_t>(StaticConfig::kWindowTokensPadded) *
        StaticConfig::kWindowTokensPadded);
    fuxi_nova::build_shifted_last_row_mask(
        assets.shifted_last_row_mask.data(),
        assets.shifted_last_row_mask.size());

    assets.final_adaln_weight = load_bf16_weight(
        weight_root,
        "decoder_norm_layer_scale_shift_1_weight.bin",
        static_cast<std::size_t>(2) * StaticConfig::kHidden * StaticConfig::kHidden);
    assets.final_adaln_bias = load_bf16_weight(
        weight_root,
        "decoder_norm_layer_scale_shift_1_bias.bin",
        static_cast<std::size_t>(2) * StaticConfig::kHidden);

    const auto upper_w = load_bf16_weight(
        weight_root,
        "decoder_pred_layer_upper_head_deconv_weight.bin",
        static_cast<std::size_t>(StaticConfig::kHidden) *
            StaticConfig::kUpperChannels *
            StaticConfig::kDeconvKernel *
            StaticConfig::kDeconvKernel);
    assets.upper_bias = load_bf16_weight(
        weight_root,
        "decoder_pred_layer_upper_head_deconv_bias.bin",
        StaticConfig::kUpperChannels);
    const auto lower_w = load_bf16_weight(
        weight_root,
        "decoder_pred_layer_lower_head_deconv_weight.bin",
        static_cast<std::size_t>(StaticConfig::kHidden) *
            StaticConfig::kLowerChannels *
            StaticConfig::kDeconvKernel *
            StaticConfig::kDeconvKernel);
    assets.lower_bias = load_bf16_weight(
        weight_root,
        "decoder_pred_layer_lower_head_deconv_bias.bin",
        StaticConfig::kLowerChannels);
    assets.upper_selected = make_upper_selected_channels();
    assets.upper_dida = map_fuxi_channels_to_dida(assets.upper_selected, 0);
    assets.lower_selected = {0, 1, 2, 6, 7};
    assets.lower_dida = map_fuxi_channels_to_dida(assets.lower_selected, StaticConfig::kUpperChannels);
    validate_dida_coverage(assets.upper_dida, assets.lower_dida);
    assets.upper_weight_packed = pack_deconv_weight_subset_for_sme(
        upper_w,
        StaticConfig::kHidden,
        StaticConfig::kUpperChannels,
        StaticConfig::kDeconvKernel,
        StaticConfig::kDeconvKernel,
        assets.upper_selected);
    assets.lower_weight_packed = pack_deconv_weight_subset_for_sme(
        lower_w,
        StaticConfig::kHidden,
        StaticConfig::kLowerChannels,
        StaticConfig::kDeconvKernel,
        StaticConfig::kDeconvKernel,
        assets.lower_selected);
    if (progress) {
        print_rank_progress(rank, "assets_all_done", elapsed_ms(load_begin, Clock::now()));
    }

    return assets;
}

struct OneStepWorkspace {
    bool hbm_workspace = false;
    int hbm_node = -1;
    int threads_config = 0;
    int patch_k_config = 0;
    int upper_selected_config = 0;
    int lower_selected_config = 0;
    bool ffn_tiled_config = false;
    int ffn_tile_rows_config = 0;
    bool ffn_fused_config = false;
    int ffn_fused_k_tile_config = 0;
    bool ffn_weight_stage_config = false;
    bool ffn_weight_prefetch_config = false;
    bool attention_weight_stage_config = false;
    bool patch_gemm_kblocked_config = false;
    int patch_gemm_k_tile_config = 0;
    bool patch_im2col_pack_fusion_config = false;
    int patch_im2col_pack_group_blocks_config = 1;
    HbmWorkspaceSlots hbm_slots;

    std::vector<float> embed;
    std::vector<float> timestep_hidden0;
    std::vector<float> timestep_activated;
    std::vector<float> timestep_layer_out;
    std::vector<float> block_adaln_silu;
    std::vector<float> final_modulation;
    std::vector<float> final_silu;

    std::vector<std::uint16_t> patch_im2col;
    std::vector<std::uint16_t> const_im2col;
    std::vector<std::uint16_t> patch_gemm;
    std::vector<std::uint16_t> const_gemm;
    std::vector<std::uint16_t> patch_middle;
    std::vector<std::uint16_t> const_middle;
    std::vector<std::uint16_t> h0;
    std::vector<std::uint16_t> const_embed;
    std::vector<std::uint16_t> h_start;
    std::vector<std::uint16_t> block_hidden;

    std::vector<std::uint16_t> norm1_out;
    std::vector<std::uint16_t> shifted_attn_input;
    std::vector<std::uint16_t> fused_qkv;
    PackedQkvStorage packed_qkv;
    std::vector<std::uint16_t> attn_packed_output;
    std::vector<std::uint16_t> wo_input;
    std::vector<std::uint16_t> attn_windows_output;
    std::vector<std::uint16_t> attn_canonical_output;
    std::vector<std::uint16_t> after_attn;
    std::vector<std::uint16_t> norm2_out;
    std::vector<std::uint16_t> w1_gate;
    std::vector<std::uint16_t> w3_out;
    std::vector<std::uint16_t> ffn_output;
    std::vector<float> ffn_fused_w1_colmajor;
    std::vector<std::uint16_t> ffn_fused_gate_a_packed;
    std::vector<float> ffn_fused_c_accum;

    std::vector<std::uint16_t> final_block_token_major;
    std::vector<std::uint16_t> final_h;
    std::vector<std::uint16_t> upper_gemm;
    std::vector<std::uint16_t> lower_gemm;

    std::uint16_t* patch_im2col_ptr = nullptr;
    std::uint16_t* const_im2col_ptr = nullptr;
    std::uint16_t* patch_gemm_ptr = nullptr;
    std::uint16_t* const_gemm_ptr = nullptr;
    std::uint16_t* patch_middle_ptr = nullptr;
    std::uint16_t* const_middle_ptr = nullptr;
    std::uint16_t* h0_ptr = nullptr;
    std::uint16_t* const_embed_ptr = nullptr;
    std::uint16_t* h_start_ptr = nullptr;
    std::uint16_t* block_hidden_ptr = nullptr;

    std::uint16_t* norm1_out_ptr = nullptr;
    std::uint16_t* shifted_attn_input_ptr = nullptr;
    std::uint16_t* fused_qkv_ptr = nullptr;
    fuxi_nova::PackedQkvView packed_qkv_view{};
    std::uint16_t* attn_packed_output_ptr = nullptr;
    std::uint16_t* wo_input_ptr = nullptr;
    std::uint16_t* attn_windows_output_ptr = nullptr;
    std::uint16_t* attn_canonical_output_ptr = nullptr;
    std::uint16_t* after_attn_ptr = nullptr;
    std::uint16_t* norm2_out_ptr = nullptr;
    std::uint16_t* w1_gate_ptr = nullptr;
    std::uint16_t* w3_out_ptr = nullptr;
    std::uint16_t* ffn_output_ptr = nullptr;

    std::uint16_t* final_block_token_major_ptr = nullptr;
    std::uint16_t* final_h_ptr = nullptr;
    std::uint16_t* upper_gemm_ptr = nullptr;
    std::uint16_t* lower_gemm_ptr = nullptr;
    fuxi_nova::model::sme::FfnWeightStageView ffn_weight_stage_view{};
    fuxi_nova::model::sme::FfnWeightStageView ffn_weight_stage_next_view{};
    fuxi_nova::model::sme::AttentionWeightStageView attention_weight_stage_view{};
    fuxi_nova::model::sme::AttentionWeightStageView attention_weight_stage_next_view{};

    std::vector<fuxi_nova::model::sme::SwinBlockSmeTimings> block_timings;
    ProjectionScratch gemm_scratch;
    FloatMatrixScratch patch_gemm_accum_scratch;
    std::vector<RopeScratch> rope_scratch;
    std::vector<AttentionScratch> attention_scratch;
    std::vector<fuxi_nova::model::sme::AttentionPipelineScratchView> attention_pipeline_scratch;
    std::vector<fuxi_nova::model::sme::FfnTileScratchView> ffn_tile_scratch;
    std::vector<fuxi_nova::model::sme::FfnFusedScratchView> ffn_fused_scratch;

    OneStepWorkspace(
        int threads,
        int m_block,
        int patch_k,
        int const_k,
        int upper_selected,
        int lower_selected,
        bool ffn_tiled,
        int ffn_tile_rows,
        bool ffn_fused,
        int ffn_fused_k_tile,
        bool ffn_weight_stage,
        bool ffn_weight_prefetch,
        bool attention_weight_stage,
        bool patch_gemm_kblocked,
        int patch_gemm_k_tile,
        bool patch_im2col_pack_fusion,
        int patch_im2col_pack_group_blocks,
        bool use_hbm_workspace,
        int requested_hbm_node)
        : hbm_workspace(use_hbm_workspace),
          hbm_node(requested_hbm_node),
          threads_config(threads),
          patch_k_config(patch_k),
          upper_selected_config(upper_selected),
          lower_selected_config(lower_selected),
          ffn_tiled_config(ffn_tiled),
          ffn_tile_rows_config(ffn_tile_rows),
          ffn_fused_config(ffn_fused),
          ffn_fused_k_tile_config(ffn_fused_k_tile),
          ffn_weight_stage_config(ffn_weight_stage),
          ffn_weight_prefetch_config(ffn_weight_prefetch),
          attention_weight_stage_config(attention_weight_stage),
          patch_gemm_kblocked_config(patch_gemm_kblocked),
          patch_gemm_k_tile_config(patch_gemm_k_tile),
          patch_im2col_pack_fusion_config(patch_im2col_pack_fusion),
          patch_im2col_pack_group_blocks_config(std::max(1, patch_im2col_pack_group_blocks)),
          embed(StaticConfig::kHidden),
          timestep_hidden0(StaticConfig::kHidden),
          timestep_activated(StaticConfig::kHidden),
          timestep_layer_out(StaticConfig::kHidden),
          block_adaln_silu(StaticConfig::kHidden),
          final_modulation(static_cast<std::size_t>(2) * StaticConfig::kHidden),
          final_silu(StaticConfig::kHidden),
          patch_im2col((use_hbm_workspace || patch_im2col_pack_fusion) ? 0 :
                       static_cast<std::size_t>(StaticConfig::kTokens) * patch_k),
          const_im2col(static_cast<std::size_t>(StaticConfig::kTokens) * const_k),
          patch_gemm(use_hbm_workspace ? 0 : hidden_count()),
          const_gemm(use_hbm_workspace ? 0 : hidden_count()),
          patch_middle(use_hbm_workspace ? 0 : hidden_count()),
          const_middle(use_hbm_workspace ? 0 : hidden_count()),
          h0(hidden_count()),
          const_embed(use_hbm_workspace ? 0 : hidden_count()),
          h_start(use_hbm_workspace ? 0 : hidden_count()),
          block_hidden(use_hbm_workspace ? 0 : hidden_count()),
          norm1_out(use_hbm_workspace ? 0 : hidden_count()),
          shifted_attn_input(use_hbm_workspace ? 0 : hidden_count()),
          fused_qkv(use_hbm_workspace ? 0 : hidden_count() * 3),
          packed_qkv(use_hbm_workspace ? 0 : StaticConfig::kWindows),
          attn_packed_output(use_hbm_workspace ? 0 : attention_packed_elements(StaticConfig::kWindows)),
          wo_input(use_hbm_workspace ? 0 : hidden_count()),
          attn_windows_output(use_hbm_workspace ? 0 : hidden_count()),
          attn_canonical_output(use_hbm_workspace ? 0 : hidden_count()),
          after_attn(use_hbm_workspace ? 0 : hidden_count()),
          norm2_out(use_hbm_workspace ? 0 : hidden_count()),
          w1_gate(ffn_fused ? 0 :
                  ((use_hbm_workspace && ffn_tiled) ? 0 :
                   (ffn_tiled ? ffn_tile_count(threads, ffn_tile_rows) : ffn_count()))),
          w3_out(ffn_fused ? 0 :
                 ((use_hbm_workspace && ffn_tiled) ? 0 :
                  (ffn_tiled ? ffn_tile_count(threads, ffn_tile_rows) : ffn_count()))),
          ffn_output(use_hbm_workspace ? 0 : hidden_count()),
          ffn_fused_w1_colmajor(
              ffn_fused ? static_cast<std::size_t>(threads) * m_block * ffn_fused_k_tile : 0),
          ffn_fused_gate_a_packed(
              ffn_fused ? static_cast<std::size_t>(threads) * m_block * ffn_fused_k_tile : 0),
          ffn_fused_c_accum(
              ffn_fused ? static_cast<std::size_t>(threads) * m_block * StaticConfig::kHidden : 0),
          final_block_token_major(use_hbm_workspace ? 0 : hidden_count()),
          final_h(use_hbm_workspace ? 0 : hidden_count()),
          upper_gemm(use_hbm_workspace ? 0 :
                     static_cast<std::size_t>(StaticConfig::kTokens) *
                     upper_selected *
                     StaticConfig::kDeconvKernel *
                     StaticConfig::kDeconvKernel),
          lower_gemm(use_hbm_workspace ? 0 :
                     static_cast<std::size_t>(StaticConfig::kTokens) *
                     lower_selected *
                     StaticConfig::kDeconvKernel *
                     StaticConfig::kDeconvKernel),
          block_timings(StaticConfig::kBlocks),
          gemm_scratch(
              threads,
              m_block,
              std::max(patch_k, StaticConfig::kFfnHidden),
              patch_im2col_pack_fusion ? std::max(1, patch_im2col_pack_group_blocks) : 1),
          patch_gemm_accum_scratch(threads, m_block, StaticConfig::kHidden, patch_gemm_kblocked),
          rope_scratch(static_cast<std::size_t>(threads)),
          attention_scratch(static_cast<std::size_t>(threads)),
          attention_pipeline_scratch(static_cast<std::size_t>(threads)),
          ffn_tile_scratch(static_cast<std::size_t>(threads)),
          ffn_fused_scratch(static_cast<std::size_t>(threads)) {
        patch_im2col_ptr = patch_im2col.data();
        const_im2col_ptr = const_im2col.data();
        patch_gemm_ptr = patch_gemm.data();
        const_gemm_ptr = const_gemm.data();
        patch_middle_ptr = patch_middle.data();
        const_middle_ptr = const_middle.data();
        h0_ptr = h0.data();
        const_embed_ptr = const_embed.data();
        h_start_ptr = h_start.data();
        block_hidden_ptr = block_hidden.data();

        norm1_out_ptr = norm1_out.data();
        shifted_attn_input_ptr = shifted_attn_input.data();
        fused_qkv_ptr = fused_qkv.data();
        packed_qkv_view = packed_qkv.view(StaticConfig::kWindows);
        attn_packed_output_ptr = attn_packed_output.data();
        wo_input_ptr = wo_input.data();
        attn_windows_output_ptr = attn_windows_output.data();
        attn_canonical_output_ptr = attn_canonical_output.data();
        after_attn_ptr = after_attn.data();
        norm2_out_ptr = norm2_out.data();
        w1_gate_ptr = w1_gate.data();
        w3_out_ptr = w3_out.data();
        ffn_output_ptr = ffn_output.data();

        final_block_token_major_ptr = final_block_token_major.data();
        final_h_ptr = final_h.data();
        upper_gemm_ptr = upper_gemm.data();
        lower_gemm_ptr = lower_gemm.data();

        if (hbm_workspace) {
            if (hbm_node < 0) {
                throw std::invalid_argument("HBM workspace requires a resolved HBM NUMA node");
            }
            hbm_slots.allocate(
                hbm_node,
                ffn_weight_stage || attention_weight_stage,
                ffn_weight_prefetch);

            const std::size_t patch_im2col_elems =
                static_cast<std::size_t>(StaticConfig::kTokens) * patch_k;
            const std::size_t fused_qkv_elems = hidden_count() * 3;
            const std::size_t packed_elems = attention_packed_elements(StaticConfig::kWindows);
            const std::size_t tile_elems = ffn_tile_count(threads, ffn_tile_rows);
            const std::size_t upper_gemm_elems =
                static_cast<std::size_t>(StaticConfig::kTokens) *
                upper_selected *
                StaticConfig::kDeconvKernel *
                StaticConfig::kDeconvKernel;
            const std::size_t lower_gemm_elems =
                static_cast<std::size_t>(StaticConfig::kTokens) *
                lower_selected *
                StaticConfig::kDeconvKernel *
                StaticConfig::kDeconvKernel;

            // Phase 2B v2: 大块和 hidden 临时槽进入 HBM；h0 保留 DDR，避免长期占用热 HBM。
            if (!patch_im2col_pack_fusion) {
                patch_im2col_ptr =
                    hbm_slots.u16_ptr(hbm_slots.slot_l0, 0, patch_im2col_elems, "patch_im2col");
            }
            fused_qkv_ptr =
                hbm_slots.u16_ptr(hbm_slots.slot_l0, 0, fused_qkv_elems, "fused_qkv");
            const std::size_t attn_output_offset =
                align_up(fused_qkv_elems * sizeof(std::uint16_t), 64);
            attn_packed_output_ptr = hbm_slots.u16_ptr(
                hbm_slots.slot_l0,
                attn_output_offset,
                packed_elems,
                "attention_packed_output");
            upper_gemm_ptr =
                hbm_slots.u16_ptr(hbm_slots.slot_l0, 0, upper_gemm_elems, "upper_deconv_gemm");

            const std::size_t packed_stride = align_up(packed_elems * sizeof(std::uint16_t), 64);
            packed_qkv_view = fuxi_nova::PackedQkvView{
                hbm_slots.u16_ptr(hbm_slots.slot_l1, 0, packed_elems, "packed_q"),
                hbm_slots.u16_ptr(hbm_slots.slot_l1, packed_stride, packed_elems, "packed_k"),
                hbm_slots.u16_ptr(hbm_slots.slot_l1, 2 * packed_stride, packed_elems, "packed_v"),
                StaticConfig::kWindows,
            };
            if (ffn_tiled) {
                w1_gate_ptr =
                    hbm_slots.u16_ptr(hbm_slots.slot_l1, 0, tile_elems, "ffn_tile_w1_gate");
                const std::size_t ffn_w3_offset = align_up(tile_elems * sizeof(std::uint16_t), 64);
                w3_out_ptr = hbm_slots.u16_ptr(
                    hbm_slots.slot_l1,
                    ffn_w3_offset,
                    tile_elems,
                    "ffn_tile_w3_out");
            }
            lower_gemm_ptr =
                hbm_slots.u16_ptr(hbm_slots.slot_l1, 0, lower_gemm_elems, "lower_deconv_gemm");

            patch_gemm_ptr =
                hbm_slots.u16_ptr(hbm_slots.slot_h0, 0, hidden_count(), "patch_gemm");
            const_gemm_ptr =
                hbm_slots.u16_ptr(hbm_slots.slot_h0, 0, hidden_count(), "const_gemm");
            norm1_out_ptr =
                hbm_slots.u16_ptr(hbm_slots.slot_h0, 0, hidden_count(), "norm1_out");
            wo_input_ptr =
                hbm_slots.u16_ptr(hbm_slots.slot_h0, 0, hidden_count(), "wo_input");
            attn_canonical_output_ptr =
                hbm_slots.u16_ptr(hbm_slots.slot_h0, 0, hidden_count(), "attention_canonical_output");
            norm2_out_ptr =
                hbm_slots.u16_ptr(hbm_slots.slot_h0, 0, hidden_count(), "norm2_out");
            final_block_token_major_ptr =
                hbm_slots.u16_ptr(hbm_slots.slot_h0, 0, hidden_count(), "final_block_token_major");

            patch_middle_ptr =
                hbm_slots.u16_ptr(hbm_slots.slot_h1, 0, hidden_count(), "patch_middle");
            const_middle_ptr =
                hbm_slots.u16_ptr(hbm_slots.slot_h1, 0, hidden_count(), "const_middle");
            h_start_ptr =
                hbm_slots.u16_ptr(hbm_slots.slot_h1, 0, hidden_count(), "h_start");
            shifted_attn_input_ptr =
                hbm_slots.u16_ptr(hbm_slots.slot_h1, 0, hidden_count(), "shifted_attention_input");
            attn_windows_output_ptr =
                hbm_slots.u16_ptr(hbm_slots.slot_h1, 0, hidden_count(), "attention_windows_output");
            ffn_output_ptr =
                hbm_slots.u16_ptr(hbm_slots.slot_h1, 0, hidden_count(), "ffn_output");

            const_embed_ptr =
                hbm_slots.u16_ptr(hbm_slots.slot_h2, 0, hidden_count(), "const_embed");
            after_attn_ptr =
                hbm_slots.u16_ptr(hbm_slots.slot_h2, 0, hidden_count(), "after_attention");
            final_h_ptr =
                hbm_slots.u16_ptr(hbm_slots.slot_h2, 0, hidden_count(), "final_h");
            block_hidden_ptr =
                hbm_slots.u16_ptr(hbm_slots.slot_state, 0, hidden_count(), "block_hidden");
            if (ffn_weight_stage || attention_weight_stage) {
                const std::size_t ffn_weight_elems =
                    static_cast<std::size_t>(StaticConfig::kHidden) * StaticConfig::kFfnHidden;
                const std::size_t ffn_weight_stride =
                    align_up(ffn_weight_elems * sizeof(std::uint16_t), 64);
                const std::size_t attention_qkv_elems =
                    static_cast<std::size_t>(StaticConfig::kHidden) *
                    3 * StaticConfig::kHidden;
                const std::size_t attention_wo_elems =
                    static_cast<std::size_t>(StaticConfig::kHidden) * StaticConfig::kHidden;
                const std::size_t attention_qkv_stride =
                    align_up(attention_qkv_elems * sizeof(std::uint16_t), 64);
                const std::size_t attention_offset = 3 * ffn_weight_stride;
                if (ffn_weight_stage) {
                    ffn_weight_stage_view = fuxi_nova::model::sme::FfnWeightStageView{
                        hbm_slots.u16_ptr(
                            hbm_slots.slot_weight,
                            0,
                            ffn_weight_elems,
                            "ffn_stage_w1_packed"),
                        hbm_slots.u16_ptr(
                            hbm_slots.slot_weight,
                            ffn_weight_stride,
                            ffn_weight_elems,
                            "ffn_stage_w3_packed"),
                        hbm_slots.u16_ptr(
                            hbm_slots.slot_weight,
                            2 * ffn_weight_stride,
                            ffn_weight_elems,
                            "ffn_stage_w2_packed"),
                    };
                    if (ffn_weight_prefetch) {
                        const std::size_t next_buffer_offset =
                            HbmWorkspaceSlots::kSlotWeightSingleBytes;
                        ffn_weight_stage_next_view = fuxi_nova::model::sme::FfnWeightStageView{
                            hbm_slots.u16_ptr(
                                hbm_slots.slot_weight,
                                next_buffer_offset,
                                ffn_weight_elems,
                                "ffn_stage_next_w1_packed"),
                            hbm_slots.u16_ptr(
                                hbm_slots.slot_weight,
                                next_buffer_offset + ffn_weight_stride,
                                ffn_weight_elems,
                                "ffn_stage_next_w3_packed"),
                            hbm_slots.u16_ptr(
                                hbm_slots.slot_weight,
                                next_buffer_offset + 2 * ffn_weight_stride,
                                ffn_weight_elems,
                                "ffn_stage_next_w2_packed"),
                        };
                    }
                }
                if (attention_weight_stage) {
                    attention_weight_stage_view = fuxi_nova::model::sme::AttentionWeightStageView{
                        hbm_slots.u16_ptr(
                            hbm_slots.slot_weight,
                            attention_offset,
                            attention_qkv_elems,
                            "attention_stage_qkv_packed"),
                        hbm_slots.u16_ptr(
                            hbm_slots.slot_weight,
                            attention_offset + attention_qkv_stride,
                            attention_wo_elems,
                            "attention_stage_wo_packed"),
                    };
                    if (ffn_weight_prefetch) {
                        const std::size_t next_buffer_offset =
                            HbmWorkspaceSlots::kSlotWeightSingleBytes;
                        attention_weight_stage_next_view =
                            fuxi_nova::model::sme::AttentionWeightStageView{
                                hbm_slots.u16_ptr(
                                    hbm_slots.slot_weight,
                                    next_buffer_offset + attention_offset,
                                    attention_qkv_elems,
                                    "attention_stage_next_qkv_packed"),
                                hbm_slots.u16_ptr(
                                    hbm_slots.slot_weight,
                                    next_buffer_offset + attention_offset + attention_qkv_stride,
                                    attention_wo_elems,
                                    "attention_stage_next_wo_packed"),
                            };
                    }
                }
            }
        }

        for (int tid = 0; tid < threads; ++tid) {
            RopeScratch& rope = rope_scratch[static_cast<std::size_t>(tid)];
            AttentionScratch& attn = attention_scratch[static_cast<std::size_t>(tid)];
            attention_pipeline_scratch[static_cast<std::size_t>(tid)] =
                fuxi_nova::model::sme::AttentionPipelineScratchView{
                    fuxi_nova::RopePackScratchView{
                        rope.q.data(),
                        rope.k.data(),
                        rope.v.data(),
                    },
                    fuxi_nova::model::sme::AttentionCoreScratchView{
                        attn.q_packed.data(),
                        attn.kt_rowmajor.data(),
                        attn.kt_packed.data(),
                        attn.v_packed.data(),
                        attn.s.data(),
                        attn.p.data(),
                        attn.p_packed.data(),
                        attn.softmax_scratch.data(),
                        attn.o_partial.data(),
                        attn.flash_row_max.data(),
                        attn.flash_row_sum.data(),
                        attn.flash_o_acc.data(),
                    },
                };
            if (ffn_tiled) {
                const std::size_t tile_elements =
                    static_cast<std::size_t>(ffn_tile_rows) * StaticConfig::kFfnHidden;
                ffn_tile_scratch[static_cast<std::size_t>(tid)] =
                    fuxi_nova::model::sme::FfnTileScratchView{
                        w1_gate_ptr + static_cast<std::size_t>(tid) * tile_elements,
                        w3_out_ptr + static_cast<std::size_t>(tid) * tile_elements,
                    };
            }
            if (ffn_fused) {
                const std::size_t fused_gate_elements =
                    static_cast<std::size_t>(m_block) * ffn_fused_k_tile;
                const std::size_t fused_accum_elements =
                    static_cast<std::size_t>(m_block) * StaticConfig::kHidden;
                ffn_fused_scratch[static_cast<std::size_t>(tid)] =
                    fuxi_nova::model::sme::FfnFusedScratchView{
                        ffn_fused_w1_colmajor.data() +
                            static_cast<std::size_t>(tid) * fused_gate_elements,
                        ffn_fused_gate_a_packed.data() +
                            static_cast<std::size_t>(tid) * fused_gate_elements,
                        ffn_fused_c_accum.data() +
                            static_cast<std::size_t>(tid) * fused_accum_elements,
                    };
            }
        }
    }

    void append_memory_records(std::vector<WorkspaceMemoryRecord>& records) const {
        add_vector_record(records, "embed", embed);
        add_vector_record(records, "timestep_hidden0", timestep_hidden0);
        add_vector_record(records, "timestep_activated", timestep_activated);
        add_vector_record(records, "timestep_layer_out", timestep_layer_out);
        add_vector_record(records, "block_adaln_silu", block_adaln_silu);
        add_vector_record(records, "final_modulation", final_modulation);
        add_vector_record(records, "final_silu", final_silu);

        add_vector_record(records, "patch_im2col", patch_im2col);
        add_vector_record(records, "const_im2col", const_im2col);
        add_vector_record(records, "patch_gemm", patch_gemm);
        add_vector_record(records, "const_gemm", const_gemm);
        add_vector_record(records, "patch_middle", patch_middle);
        add_vector_record(records, "const_middle", const_middle);
        add_vector_record(records, "h0", h0);
        add_vector_record(records, "const_embed", const_embed);
        add_vector_record(records, "h_start", h_start);
        add_vector_record(records, "block_hidden", block_hidden);

        add_vector_record(records, "norm1_out", norm1_out);
        add_vector_record(records, "shifted_attn_input", shifted_attn_input);
        add_vector_record(records, "fused_qkv", fused_qkv);
        add_vector_record(records, "packed_q", packed_qkv.q);
        add_vector_record(records, "packed_k", packed_qkv.k);
        add_vector_record(records, "packed_v", packed_qkv.v);
        add_vector_record(records, "attn_packed_output", attn_packed_output);
        add_vector_record(records, "wo_input", wo_input);
        add_vector_record(records, "attn_windows_output", attn_windows_output);
        add_vector_record(records, "attn_canonical_output", attn_canonical_output);
        add_vector_record(records, "after_attn", after_attn);
        add_vector_record(records, "norm2_out", norm2_out);
        add_vector_record(records, "w1_gate", w1_gate);
        add_vector_record(records, "w3_out", w3_out);
        add_vector_record(records, "ffn_output", ffn_output);
        add_vector_record(records, "ffn_fused_w1_colmajor", ffn_fused_w1_colmajor);
        add_vector_record(records, "ffn_fused_gate_a_packed", ffn_fused_gate_a_packed);
        add_vector_record(records, "ffn_fused_c_accum", ffn_fused_c_accum);

        add_vector_record(records, "final_block_token_major", final_block_token_major);
        add_vector_record(records, "final_h", final_h);
        add_vector_record(records, "upper_gemm", upper_gemm);
        add_vector_record(records, "lower_gemm", lower_gemm);
        add_vector_record(records, "block_timings", block_timings);
        add_vector_record(records, "attention_pipeline_scratch_views", attention_pipeline_scratch);
        add_vector_record(records, "ffn_tile_scratch_views", ffn_tile_scratch);
        add_vector_record(records, "ffn_fused_scratch_views", ffn_fused_scratch);

        add_workspace_record(
            records,
            "gemm_scratch_raw",
            "DDR",
            "-",
            -1,
            gemm_scratch.capacity_bytes(),
            gemm_scratch.capacity_bytes());
        if (patch_gemm_accum_scratch.capacity_bytes() > 0) {
            add_workspace_record(
                records,
                "patch_gemm_accum_scratch_raw",
                "DDR",
                "-",
                -1,
                patch_gemm_accum_scratch.capacity_bytes(),
                patch_gemm_accum_scratch.capacity_bytes());
        }

        std::size_t rope_bytes = 0;
        for (const RopeScratch& scratch : rope_scratch) {
            rope_bytes += scratch.q.capacity() * sizeof(std::uint16_t);
            rope_bytes += scratch.k.capacity() * sizeof(std::uint16_t);
            rope_bytes += scratch.v.capacity() * sizeof(std::uint16_t);
        }
        add_workspace_record(records, "rope_scratch_vectors", "DDR", "-", -1, rope_bytes, rope_bytes);

        std::size_t attention_bytes = 0;
        for (const AttentionScratch& scratch : attention_scratch) {
            attention_bytes += scratch.q_packed.capacity() * sizeof(std::uint16_t);
            attention_bytes += scratch.kt_rowmajor.capacity() * sizeof(std::uint16_t);
            attention_bytes += scratch.kt_packed.capacity() * sizeof(std::uint16_t);
            attention_bytes += scratch.v_packed.capacity() * sizeof(std::uint16_t);
            attention_bytes += scratch.s.capacity() * sizeof(std::uint16_t);
            attention_bytes += scratch.p.capacity() * sizeof(std::uint16_t);
            attention_bytes += scratch.p_packed.capacity() * sizeof(std::uint16_t);
            attention_bytes += scratch.softmax_scratch.capacity() * sizeof(float);
            attention_bytes += scratch.o_partial.capacity() * sizeof(std::uint16_t);
            attention_bytes += scratch.flash_row_max.capacity() * sizeof(float);
            attention_bytes += scratch.flash_row_sum.capacity() * sizeof(float);
            attention_bytes += scratch.flash_o_acc.capacity() * sizeof(float);
        }
        add_workspace_record(records, "attention_core_scratch_vectors", "DDR", "-", -1, attention_bytes, attention_bytes);

        if (hbm_workspace) {
            const std::size_t patch_im2col_bytes =
                static_cast<std::size_t>(StaticConfig::kTokens) *
                patch_k_config *
                sizeof(std::uint16_t);
            const std::size_t fused_qkv_bytes = hidden_count() * 3 * sizeof(std::uint16_t);
            const std::size_t packed_bytes =
                attention_packed_elements(StaticConfig::kWindows) * sizeof(std::uint16_t);
            const std::size_t ffn_tile_bytes =
                ffn_tile_count(threads_config, ffn_tile_rows_config) * sizeof(std::uint16_t);
            const std::size_t hidden_bytes = hidden_count() * sizeof(std::uint16_t);
            const std::size_t ffn_weight_stage_bytes =
                static_cast<std::size_t>(StaticConfig::kHidden) *
                StaticConfig::kFfnHidden *
                sizeof(std::uint16_t);
            const std::size_t attention_qkv_weight_stage_bytes =
                static_cast<std::size_t>(StaticConfig::kHidden) *
                3 * StaticConfig::kHidden *
                sizeof(std::uint16_t);
            const std::size_t attention_wo_weight_stage_bytes =
                static_cast<std::size_t>(StaticConfig::kHidden) *
                StaticConfig::kHidden *
                sizeof(std::uint16_t);
            const std::size_t upper_gemm_bytes =
                static_cast<std::size_t>(StaticConfig::kTokens) *
                upper_selected_config *
                StaticConfig::kDeconvKernel *
                StaticConfig::kDeconvKernel *
                sizeof(std::uint16_t);
            const std::size_t lower_gemm_bytes =
                static_cast<std::size_t>(StaticConfig::kTokens) *
                lower_selected_config *
                StaticConfig::kDeconvKernel *
                StaticConfig::kDeconvKernel *
                sizeof(std::uint16_t);

            if (!patch_im2col_pack_fusion_config) {
                add_workspace_record(records, "patch_im2col_hbm_tensor", "HBM", "L0", hbm_node, patch_im2col_bytes, 0);
            }
            add_workspace_record(records, "fused_qkv_hbm_tensor", "HBM", "L0", hbm_node, fused_qkv_bytes, 0);
            add_workspace_record(records, "attn_packed_output_hbm_tensor", "HBM", "L0", hbm_node, packed_bytes, 0);
            add_workspace_record(records, "packed_q_hbm_tensor", "HBM", "L1", hbm_node, packed_bytes, 0);
            add_workspace_record(records, "packed_k_hbm_tensor", "HBM", "L1", hbm_node, packed_bytes, 0);
            add_workspace_record(records, "packed_v_hbm_tensor", "HBM", "L1", hbm_node, packed_bytes, 0);
            if (!ffn_tiled_config || !w1_gate.empty() || !w3_out.empty()) {
                // non-tiled FFN 或关闭 HBM tile 时仍由 DDR vector 承载。
            } else {
                add_workspace_record(records, "ffn_tile_w1_hbm_tensor", "HBM", "L1", hbm_node, ffn_tile_bytes, 0);
                add_workspace_record(records, "ffn_tile_w3_hbm_tensor", "HBM", "L1", hbm_node, ffn_tile_bytes, 0);
            }
            add_workspace_record(records, "patch_gemm_hbm_tensor", "HBM", "H0", hbm_node, hidden_bytes, 0);
            add_workspace_record(records, "const_gemm_hbm_tensor", "HBM", "H0", hbm_node, hidden_bytes, 0);
            add_workspace_record(records, "norm1_out_hbm_tensor", "HBM", "H0", hbm_node, hidden_bytes, 0);
            add_workspace_record(records, "wo_input_hbm_tensor", "HBM", "H0", hbm_node, hidden_bytes, 0);
            add_workspace_record(records, "attn_canonical_output_hbm_tensor", "HBM", "H0", hbm_node, hidden_bytes, 0);
            add_workspace_record(records, "norm2_out_hbm_tensor", "HBM", "H0", hbm_node, hidden_bytes, 0);
            add_workspace_record(records, "final_block_token_major_hbm_tensor", "HBM", "H0", hbm_node, hidden_bytes, 0);
            add_workspace_record(records, "patch_middle_hbm_tensor", "HBM", "H1", hbm_node, hidden_bytes, 0);
            add_workspace_record(records, "const_middle_hbm_tensor", "HBM", "H1", hbm_node, hidden_bytes, 0);
            add_workspace_record(records, "h_start_hbm_tensor", "HBM", "H1", hbm_node, hidden_bytes, 0);
            add_workspace_record(records, "shifted_attn_input_hbm_tensor", "HBM", "H1", hbm_node, hidden_bytes, 0);
            add_workspace_record(records, "attn_windows_output_hbm_tensor", "HBM", "H1", hbm_node, hidden_bytes, 0);
            add_workspace_record(records, "ffn_output_hbm_tensor", "HBM", "H1", hbm_node, hidden_bytes, 0);
            add_workspace_record(records, "const_embed_hbm_tensor", "HBM", "H2", hbm_node, hidden_bytes, 0);
            add_workspace_record(records, "after_attn_hbm_tensor", "HBM", "H2", hbm_node, hidden_bytes, 0);
            add_workspace_record(records, "final_h_hbm_tensor", "HBM", "H2", hbm_node, hidden_bytes, 0);
            add_workspace_record(records, "block_hidden_hbm_tensor", "HBM", "STATE", hbm_node, hidden_count() * sizeof(std::uint16_t), 0);
            if (ffn_weight_stage_config) {
                add_workspace_record(records, "ffn_stage_w1_packed_hbm_tensor", "HBM", "WEIGHT", hbm_node, ffn_weight_stage_bytes, 0);
                add_workspace_record(records, "ffn_stage_w3_packed_hbm_tensor", "HBM", "WEIGHT", hbm_node, ffn_weight_stage_bytes, 0);
                add_workspace_record(records, "ffn_stage_w2_packed_hbm_tensor", "HBM", "WEIGHT", hbm_node, ffn_weight_stage_bytes, 0);
                if (ffn_weight_prefetch_config) {
                    add_workspace_record(records, "ffn_stage_next_w1_packed_hbm_tensor", "HBM", "WEIGHT", hbm_node, ffn_weight_stage_bytes, 0);
                    add_workspace_record(records, "ffn_stage_next_w3_packed_hbm_tensor", "HBM", "WEIGHT", hbm_node, ffn_weight_stage_bytes, 0);
                    add_workspace_record(records, "ffn_stage_next_w2_packed_hbm_tensor", "HBM", "WEIGHT", hbm_node, ffn_weight_stage_bytes, 0);
                }
            }
            if (attention_weight_stage_config) {
                add_workspace_record(records, "attention_stage_qkv_packed_hbm_tensor", "HBM", "WEIGHT", hbm_node, attention_qkv_weight_stage_bytes, 0);
                add_workspace_record(records, "attention_stage_wo_packed_hbm_tensor", "HBM", "WEIGHT", hbm_node, attention_wo_weight_stage_bytes, 0);
                if (ffn_weight_prefetch_config) {
                    add_workspace_record(records, "attention_stage_next_qkv_packed_hbm_tensor", "HBM", "WEIGHT", hbm_node, attention_qkv_weight_stage_bytes, 0);
                    add_workspace_record(records, "attention_stage_next_wo_packed_hbm_tensor", "HBM", "WEIGHT", hbm_node, attention_wo_weight_stage_bytes, 0);
                }
            }
            add_workspace_record(records, "upper_gemm_hbm_tensor", "HBM", "L0", hbm_node, upper_gemm_bytes, 0);
            add_workspace_record(records, "lower_gemm_hbm_tensor", "HBM", "L1", hbm_node, lower_gemm_bytes, 0);
            hbm_slots.append_records(records);
        }
    }

    void print_memory_report(int rank, const char* label, bool detail) const {
        std::vector<WorkspaceMemoryRecord> records;
        append_memory_records(records);
        print_workspace_memory_records(rank, label, records, detail);
    }
};

[[maybe_unused]] fuxi_nova::model::sme::DecoderOneStepSmeRuntime make_runtime(
    OneStepAssets& assets,
    OneStepWorkspace& workspace,
    fuxi_nova::ThreadTeam& team,
    int m_block,
    bool ffn_tiled,
    int ffn_tile_rows,
    int ffn_w2_tile_rows,
    bool ffn_fused,
    int ffn_fused_k_tile,
    bool small_op_sve,
    bool ffn_residual2_fusion,
    bool ffn_gate_pack,
    FfnGateImpl ffn_gate_impl,
    bool ffn_weight_stage,
    bool ffn_weight_prefetch,
    bool ffn_weight_prefetch_async,
    bool attention_weight_stage,
    bool flash_attention,
    bool flash_qkv_prepack,
    bool flash_kv_cache,
    int flash_kv_tile,
    bool attention_core_detail_timing,
    AttentionSoftmaxImpl attention_softmax_impl,
    bool patch_gemm_kblocked,
    int patch_gemm_k_tile,
    bool patch_im2col_pack_fusion,
    int patch_im2col_pack_group_blocks) {
    static fuxi_nova::model::sme::DecoderOneStepSmeWeights weights;
    weights = {};
    weights.model_buffers =
        fuxi_nova::ModelBufferViews{
            assets.mean85.data(),
            assets.std85.data(),
            assets.channel_mask85.data(),
        };
    weights.const_input =
        fuxi_nova::ConstF32NchwView{
            assets.const_input.data(),
            StaticConfig::kConstChannels,
            StaticConfig::kImageH,
            StaticConfig::kImageW,
        };
    weights.timestep = assets.timestep.view();
    weights.patch_im2col_shape = fuxi_nova::PatchIm2ColShape{
        (StaticConfig::kInputChannels * StaticConfig::kPatch * StaticConfig::kPatch + 1) & ~1,
    };
    weights.patch_weight_packed = assets.patch_weight_packed.data();
    weights.patch_bias = assets.patch_bias.data();
    weights.patch_norm_weight = assets.patch_norm.data();
    weights.const_im2col_shape = fuxi_nova::PatchIm2ColShape{
        StaticConfig::kConstChannels * StaticConfig::kPatch * StaticConfig::kPatch,
    };
    weights.const_weight_packed = assets.const_weight_packed.data();
    weights.const_bias = assets.const_bias.data();
    weights.const_norm_weight = assets.const_norm.data();
    weights.block_adaln_weights = assets.adaln_weight_ptrs.data();
    weights.block_adaln_biases = assets.adaln_bias_ptrs.data();
    weights.block_adaln_modulations = assets.adaln_modulation_ptrs.data();
    weights.blocks = assets.block_views.data();
    weights.block_count = StaticConfig::kBlocks;
    weights.cos_values = assets.cos_values.data();
    weights.sin_values = assets.sin_values.data();
    weights.shifted_last_row_mask = assets.shifted_last_row_mask.data();
    weights.final_adaln_weight = assets.final_adaln_weight.data();
    weights.final_adaln_bias = assets.final_adaln_bias.data();
    weights.upper_deconv_weight_packed = assets.upper_weight_packed.data();
    weights.upper_deconv_bias = assets.upper_bias.data();
    weights.upper_selected_local_channels = assets.upper_selected.data();
    weights.upper_dida_channels = assets.upper_dida.data();
    weights.upper_selected_count = static_cast<int>(assets.upper_selected.size());
    weights.upper_fuxi_channel_offset = 0;
    weights.lower_deconv_weight_packed = assets.lower_weight_packed.data();
    weights.lower_deconv_bias = assets.lower_bias.data();
    weights.lower_selected_local_channels = assets.lower_selected.data();
    weights.lower_dida_channels = assets.lower_dida.data();
    weights.lower_selected_count = static_cast<int>(assets.lower_selected.size());
    weights.lower_fuxi_channel_offset = StaticConfig::kUpperChannels;

    fuxi_nova::model::sme::DecoderOneStepSmeRuntime runtime;
    runtime.weights = &weights;
    runtime.workspace.timestep =
        fuxi_nova::TimestepEmbedWorkspace{
            workspace.timestep_hidden0.data(),
            workspace.timestep_activated.data(),
            workspace.timestep_layer_out.data(),
        };
    runtime.workspace.embed = workspace.embed.data();
    runtime.workspace.block_adaln_silu = workspace.block_adaln_silu.data();
    runtime.workspace.patch_im2col = workspace.patch_im2col_ptr;
    runtime.workspace.const_im2col = workspace.const_im2col_ptr;
    runtime.workspace.patch_gemm = workspace.patch_gemm_ptr;
    runtime.workspace.const_gemm = workspace.const_gemm_ptr;
    runtime.workspace.patch_middle = workspace.patch_middle_ptr;
    runtime.workspace.const_middle = workspace.const_middle_ptr;
    runtime.workspace.h0 = workspace.h0_ptr;
    runtime.workspace.const_embed = workspace.const_embed_ptr;
    runtime.workspace.h_start = workspace.h_start_ptr;
    runtime.workspace.block_hidden = workspace.block_hidden_ptr;
    runtime.workspace.block =
        fuxi_nova::model::sme::SwinBlockWorkspaceView{
            workspace.norm1_out_ptr,
            workspace.shifted_attn_input_ptr,
            workspace.fused_qkv_ptr,
            workspace.packed_qkv_view,
            workspace.attn_packed_output_ptr,
            workspace.wo_input_ptr,
            workspace.attn_windows_output_ptr,
            workspace.attn_canonical_output_ptr,
            workspace.after_attn_ptr,
            workspace.norm2_out_ptr,
            workspace.w1_gate_ptr,
            workspace.w3_out_ptr,
            workspace.ffn_output_ptr,
    };
    runtime.workspace.block_timings = workspace.block_timings.data();
    runtime.workspace.ffn_weight_stage = workspace.ffn_weight_stage_view;
    runtime.workspace.ffn_weight_stage_next = workspace.ffn_weight_stage_next_view;
    runtime.workspace.attention_weight_stage = workspace.attention_weight_stage_view;
    runtime.workspace.attention_weight_stage_next = workspace.attention_weight_stage_next_view;
    runtime.workspace.final_block_token_major = workspace.final_block_token_major_ptr;
    runtime.workspace.final_h = workspace.final_h_ptr;
    runtime.workspace.final_modulation = workspace.final_modulation.data();
    runtime.workspace.final_silu = workspace.final_silu.data();
    runtime.workspace.upper_deconv_gemm = workspace.upper_gemm_ptr;
    runtime.workspace.lower_deconv_gemm = workspace.lower_gemm_ptr;
    runtime.workspace.gemm_scratch_by_thread = workspace.gemm_scratch.ptrs.data();
    runtime.workspace.patch_gemm_accum_by_thread =
        patch_gemm_kblocked ? workspace.patch_gemm_accum_scratch.ptrs.data() : nullptr;
    runtime.workspace.attention_scratch_by_thread = workspace.attention_pipeline_scratch.data();
    runtime.workspace.ffn_tile_scratch_by_thread =
        ffn_tiled ? workspace.ffn_tile_scratch.data() : nullptr;
    runtime.workspace.ffn_fused_scratch_by_thread =
        ffn_fused ? workspace.ffn_fused_scratch.data() : nullptr;
    runtime.team = &team;
    runtime.m_block = m_block;
    runtime.measure_projection_pack_only = true;
    runtime.use_tiled_ffn = ffn_tiled;
    runtime.ffn_tile_rows = ffn_tiled ? ffn_tile_rows : 0;
    runtime.ffn_w2_tile_rows = ffn_tiled ? ffn_w2_tile_rows : 0;
    runtime.use_ffn_gate_pack_fusion = ffn_tiled && ffn_gate_pack;
    runtime.ffn_gate_impl = ffn_gate_impl;
    runtime.use_fused_ffn = ffn_fused;
    runtime.ffn_fused_k_tile = ffn_fused ? ffn_fused_k_tile : 0;
    runtime.use_small_op_sve = small_op_sve;
    runtime.use_ffn_residual2_fusion = ffn_residual2_fusion;
    runtime.use_ffn_weight_hbm_stage = ffn_weight_stage;
    runtime.use_ffn_weight_prefetch = ffn_weight_prefetch;
    runtime.use_ffn_weight_prefetch_async = ffn_weight_prefetch_async;
    runtime.use_attention_weight_hbm_stage = attention_weight_stage;
    runtime.use_flash_attention = flash_attention;
    runtime.use_flash_qkv_prepack = flash_qkv_prepack;
    runtime.use_flash_kv_cache = flash_kv_cache;
    runtime.flash_kv_tile = flash_kv_tile;
    runtime.use_attention_core_detail_timing = attention_core_detail_timing;
    runtime.attention_softmax_impl = attention_softmax_impl;
    runtime.use_patch_gemm_kblocked = patch_gemm_kblocked;
    runtime.patch_gemm_k_tile = patch_gemm_k_tile;
    runtime.use_patch_im2col_pack_fusion = patch_im2col_pack_fusion;
    runtime.patch_im2col_pack_group_blocks = std::max(1, patch_im2col_pack_group_blocks);
    runtime.can_update_forcing = false;
    return runtime;
}

struct AppConfig {
    std::filesystem::path dida_input_path = "data/fp32_input.bin";
    std::filesystem::path forcing_path = "data/fp32_forcing.bin";
    std::filesystem::path buffer_root = "model_buffers";
    std::filesystem::path weight_root = ".";
    std::filesystem::path rank_asset_root;
    std::filesystem::path output_path;
    std::filesystem::path reference_output_path = kDefaultReferenceOutput;
    int repeat = 1;
    int warmup = 0;
    int threads = 36;
    int m_block = 64;
    int ffn_tile_rows = kDefaultFfnTileRows;
    int ffn_w2_tile_rows = 0;
    int hbm_node = -1;
    int hbm_node_base = kHbmNodeBase;
    int cpu_stride = kDefaultCpuStride;
    std::string hbm_node_map;
    float hour = 0.0f;
    float doy = 0.7013698630136986f;
    float step = 0.0f;
    bool update_forcing = false;
    bool dump_output = false;
    bool check_reference = false;
    bool check_all_ranks = false;
    bool progress = false;
    bool block_summary = false;
    bool block_detail = false;
    bool patch_embed_detail = false;
    bool print_affinity = false;
    bool ffn_tiled = true;
    bool ffn_fused = false;
    int ffn_fused_k_tile = 1024;
    bool small_op_sve = false;
    bool ffn_residual2_fusion = false;
    bool ffn_gate_pack = false;
    FfnGateImpl ffn_gate_impl = FfnGateImpl::ScalarSelected;
    bool ffn_weight_stage = false;
    bool ffn_weight_prefetch = false;
    bool ffn_weight_prefetch_async = false;
    bool attention_weight_stage = false;
    bool flash_attention = false;
    bool flash_qkv_prepack = false;
    bool flash_kv_cache = false;
    int flash_kv_tile = StaticConfig::kAttnTile;
    bool attention_core_detail_timing = false;
    AttentionSoftmaxImpl attention_softmax_impl = AttentionSoftmaxImpl::ProdDouble;
    bool patch_gemm_kblocked = false;
    int patch_gemm_k_tile = 1536;
    bool patch_im2col_pack_fusion = false;
    int patch_im2col_pack_group_blocks = 1;
    bool hbm_workspace = false;
    bool memory_report = false;
    bool memory_detail = false;
    bool use_rank_asset_root = false;
};

struct RuntimeProgressContext {
    int rank = 0;
    Clock::time_point app_begin{};
    fuxi_nova::ThreadTeam* team = nullptr;
    double slow_block_threshold_ms = 3500.0;
};

[[maybe_unused]] void decoder_stage_progress_callback(const char* stage, double stage_ms, const void* user) {
    const auto* context = static_cast<const RuntimeProgressContext*>(user);
    if (context == nullptr) {
        return;
    }
    std::cout << "rank=" << context->rank
              << " progress=decoder_" << stage
              << " elapsed_ms=" << std::fixed << std::setprecision(3)
              << elapsed_ms(context->app_begin, Clock::now());
    if (stage_ms >= 0.0) {
        std::cout << " stage_ms=" << std::fixed << std::setprecision(6) << stage_ms;
    }
    std::cout << "\n";
}

[[maybe_unused]] void block_progress_callback(
    int block,
    bool shifted,
    const fuxi_nova::model::sme::SwinBlockSmeTimings* timing,
    const void* user) {
    const auto* context = static_cast<const RuntimeProgressContext*>(user);
    if (context == nullptr) {
        return;
    }
    std::cout << "rank=" << context->rank
              << " progress=" << (timing == nullptr ? "block_begin" : "block_done")
              << " block=" << block
              << " shifted=" << (shifted ? 1 : 0)
              << " elapsed_ms=" << std::fixed << std::setprecision(3)
              << elapsed_ms(context->app_begin, Clock::now());
    if (timing != nullptr) {
        std::cout << " block_ms=" << std::fixed << std::setprecision(6) << timing->total_ms
                  << " attn_ms=" << timing->attention.total_ms
                  << " ffn_ms=" << timing->ffn.total_ms;
    }
    std::cout << "\n";
    if (timing != nullptr &&
        context->team != nullptr &&
        context->team->thread_timing_enabled() &&
        timing->total_ms >= context->slow_block_threshold_ms) {
        std::cout << "rank=" << context->rank
                  << " thread_timing_after_slow_block block=" << block
                  << " block_ms=" << std::fixed << std::setprecision(6) << timing->total_ms
                  << " " << context->team->thread_timing_summary_string()
                  << "\n";
    }
}

bool is_enabled_path(const std::filesystem::path& path) {
    const std::string value = path.string();
    return !value.empty() && value != "none" && value != "off" && value != "0";
}

[[maybe_unused]] bool env_flag_enabled(const char* name, bool default_value) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') {
        return default_value;
    }

    std::string value(raw);
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (value == "0" || value == "false" || value == "off" || value == "no") {
        return false;
    }
    if (value == "1" || value == "true" || value == "on" || value == "yes") {
        return true;
    }
    return default_value;
}

[[maybe_unused]] int env_int_value(const char* name, int default_value) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') {
        return default_value;
    }
    char* end = nullptr;
    const long parsed = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0') {
        return default_value;
    }
    return static_cast<int>(parsed);
}

std::string current_affinity_string() {
#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) {
        return "unavailable";
    }

    std::ostringstream out;
    bool first_range = true;
    int cpu = 0;
    while (cpu < CPU_SETSIZE) {
        while (cpu < CPU_SETSIZE && !CPU_ISSET(cpu, &mask)) {
            ++cpu;
        }
        if (cpu >= CPU_SETSIZE) {
            break;
        }
        const int begin = cpu;
        while (cpu + 1 < CPU_SETSIZE && CPU_ISSET(cpu + 1, &mask)) {
            ++cpu;
        }
        const int end = cpu;
        if (!first_range) {
            out << ",";
        }
        first_range = false;
        if (begin == end) {
            out << begin;
        } else {
            out << begin << "-" << end;
        }
        ++cpu;
    }
    return first_range ? "empty" : out.str();
#else
    return "unavailable";
#endif
}

int first_cpu_from_affinity_string(const std::string& affinity) {
    std::size_t pos = 0;
    while (pos < affinity.size() && !std::isdigit(static_cast<unsigned char>(affinity[pos]))) {
        ++pos;
    }
    if (pos == affinity.size()) {
        return -1;
    }
    std::size_t end = pos;
    while (end < affinity.size() && std::isdigit(static_cast<unsigned char>(affinity[end]))) {
        ++end;
    }
    char* parsed_end = nullptr;
    const std::string token = affinity.substr(pos, end - pos);
    const long parsed = std::strtol(token.c_str(), &parsed_end, 10);
    if (parsed_end == token.c_str() || *parsed_end != '\0') {
        return -1;
    }
    return static_cast<int>(parsed);
}

int infer_cpu_numa_from_affinity(int cpu_stride) {
    if (cpu_stride <= 0) {
        throw std::invalid_argument("cpu_stride must be positive when inferring CPU NUMA node");
    }
    const std::string affinity = current_affinity_string();
    const int first_cpu = first_cpu_from_affinity_string(affinity);
    if (first_cpu < 0) {
        throw std::runtime_error("cannot infer CPU NUMA node from CPU affinity: " + affinity);
    }
    return first_cpu / cpu_stride;
}

int parse_int(const std::string& value, const char* name) {
    char* end = nullptr;
    const long parsed = std::strtol(value.c_str(), &end, 10);
    if (end == value.c_str() || *end != '\0') {
        throw std::invalid_argument(std::string("invalid integer for ") + name + ": " + value);
    }
    return static_cast<int>(parsed);
}

AttentionSoftmaxImpl parse_attention_softmax_impl(const std::string& value) {
    std::string lower(value);
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (lower == "prod_double" || lower == "double" || lower == "default") {
        return AttentionSoftmaxImpl::ProdDouble;
    }
    if (lower == "sve_poly_exp5" || lower == "sve_poly5" || lower == "sve5") {
        return AttentionSoftmaxImpl::SvePolyExp5;
    }
    if (lower == "sve_poly_exp7" || lower == "sve_poly7" || lower == "sve7") {
        return AttentionSoftmaxImpl::SvePolyExp7;
    }
    if (lower == "sve_fexpa_exp2" || lower == "sve_fexpa" || lower == "fexpa") {
        return AttentionSoftmaxImpl::SveFexpaExp2;
    }
    throw std::invalid_argument("unknown --attention-softmax-impl: " + value);
}

FfnGateImpl parse_ffn_gate_impl(const std::string& value) {
    std::string lower(value);
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (lower == "scalar_selected" || lower == "scalar" || lower == "default") {
        return FfnGateImpl::ScalarSelected;
    }
    if (lower == "fast_rational" || lower == "rational" || lower == "fuxicpp") {
        return FfnGateImpl::FastRational;
    }
    if (lower == "sve_fast_rational" || lower == "sve_rational" || lower == "sve_fuxicpp") {
        return FfnGateImpl::SveFastRational;
    }
    if (lower == "sve_fexpa" || lower == "fexpa") {
        return FfnGateImpl::SveFexpa;
    }
    throw std::invalid_argument("unknown --ffn-gate-impl: " + value);
}

struct HbmNodeMapEntry {
    int cpu_numa = -1;
    int hbm_node = -1;
};

std::vector<HbmNodeMapEntry> parse_hbm_node_map(const std::string& raw) {
    std::string compact;
    compact.reserve(raw.size());
    for (char c : raw) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            compact.push_back(c);
        }
    }
    if (compact.empty() || compact == "none" || compact == "off" || compact == "0") {
        return {};
    }

    std::vector<HbmNodeMapEntry> entries;
    std::size_t begin = 0;
    while (begin <= compact.size()) {
        const std::size_t end = compact.find(',', begin);
        const std::string token = compact.substr(begin, end == std::string::npos ? end : end - begin);
        if (token.empty()) {
            throw std::invalid_argument("empty token in --hbm-node-map: " + raw);
        }
        const std::size_t colon = token.find(':');
        if (colon == std::string::npos || token.find(':', colon + 1) != std::string::npos) {
            throw std::invalid_argument("invalid --hbm-node-map token, expected cpu_numa:hbm_node: " + token);
        }
        HbmNodeMapEntry entry;
        entry.cpu_numa = parse_int(token.substr(0, colon), "--hbm-node-map cpu_numa");
        entry.hbm_node = parse_int(token.substr(colon + 1), "--hbm-node-map hbm_node");
        if (entry.cpu_numa < 0 || entry.hbm_node < 0) {
            throw std::invalid_argument("--hbm-node-map values must be non-negative: " + token);
        }
        for (const HbmNodeMapEntry& existing : entries) {
            if (existing.cpu_numa == entry.cpu_numa) {
                throw std::invalid_argument("duplicate cpu_numa in --hbm-node-map: " + token);
            }
        }
        entries.push_back(entry);
        if (end == std::string::npos) {
            break;
        }
        begin = end + 1;
    }
    return entries;
}

int resolve_hbm_node_from_affinity(int cpu_stride, int hbm_node_base, const std::string& hbm_node_map) {
    const int cpu_numa = infer_cpu_numa_from_affinity(cpu_stride);
    for (const HbmNodeMapEntry& entry : parse_hbm_node_map(hbm_node_map)) {
        if (entry.cpu_numa == cpu_numa) {
            return entry.hbm_node;
        }
    }
    return hbm_node_base + cpu_numa;
}

float parse_float(const std::string& value, const char* name) {
    char* end = nullptr;
    const float parsed = std::strtof(value.c_str(), &end);
    if (end == value.c_str() || *end != '\0') {
        throw std::invalid_argument(std::string("invalid float for ") + name + ": " + value);
    }
    return parsed;
}

bool is_supported_flash_kv_tile(int tile) {
    return tile == 64 || tile == 128 || tile == 256 || tile == 320 || tile == 640;
}

void print_usage(const char* argv0) {
    std::cout
        << "Usage: " << argv0 << " [options]\n\n"
        << "Options:\n"
        << "  --dida-input PATH       default: data/fp32_input.bin\n"
        << "  --forcing PATH          default: data/fp32_forcing.bin\n"
        << "  --buffer-root PATH      default: model_buffers\n"
        << "  --weight-root PATH      default: .\n"
        << "  --output PATH           optional DIDA70 f32 output dump; multi-rank appends .rankXXX\n"
        << "  --reference-output PATH Stage10-C DIDA70 f32 oracle; default: " << kDefaultReferenceOutput << "\n"
        << "  --check-reference 0|1   final DIDA70 check against reference; default: 0\n"
        << "  --check-all-ranks 0|1   compare every MPI rank; default: 0, rank0 only\n"
        << "  --progress 0|1          print per-rank lifecycle progress; default: 0\n"
        << "  --block-summary 0|1     print per-rank 30-block timing summary; default: 0\n"
        << "  --block-detail 0|1      print every block timing; default: 0\n"
        << "  --patch-embed-detail 0|1 Phase4B: split Patch/Const Embed timing; default: 0\n"
        << "  --print-affinity 0|1    print Linux CPU affinity; default: 0\n"
        << "  --repeat N              default: 1\n"
        << "  --warmup N              default: 0\n"
        << "  --threads N             default: 36\n"
        << "  --m-block N             default: 64\n"
        << "  --ffn-tiled 0|1         Phase2A tiled FFN; default: 1\n"
        << "  --ffn-tile-rows N       tiled FFN row tile, m-block aligned; default: "
        << kDefaultFfnTileRows << "\n"
        << "  --ffn-w2-tile-rows N    Phase6B W2-only row tile, 0 means ffn-tile-rows; default: 0\n"
        << "  --ffn-fused 0|1         Phase6C-C fused streaming FFN worker; default: 0\n"
        << "  --ffn-fused-k-tile N    FFN hidden K tile for fused worker; default: 1024\n"
        << "  --small-op-sve 0|1      Phase8A: use SVE residual-gate small-op path; default: 0\n"
        << "  --ffn-residual2-fusion 0|1 Phase8A: fuse residual2 into fused FFN output; default: 0\n"
        << "  --ffn-gate-pack 0|1     Phase3B: write SiLU gate directly into W2 A-pack scratch; default: 0\n"
        << "  --ffn-gate-impl NAME    FFN SiLU gate impl: scalar_selected|fast_rational|sve_fast_rational|sve_fexpa; default: scalar_selected\n"
        << "  --ffn-weight-stage 0|1  Phase3C: stage current block packed FFN weights in HBM; default: 0\n"
        << "  --ffn-weight-prefetch 0|1 Phase3D-A: double-buffer FFN weight prefetch mock; default: 0\n"
        << "  --ffn-weight-prefetch-async 0|1 Phase3D-B: async worker backend for FFN weight prefetch; default: 0\n"
        << "  --attention-weight-stage 0|1 Phase3E-A: stage current block packed QKV/Wo weights in HBM; default: 0\n"
        << "  --flash-attention 0|1   Phase2D FlashAttention core path; requires build option; default: 0\n"
        << "  --flash-qkv-prepack 0|1 Phase2D-B2 RoPE emits Flash-packed Q/K/V; default: 0\n"
        << "  --flash-kv-cache 0|1    Phase2D-B3 cache packed K/V tiles inside Flash core; default: 0\n"
        << "  --flash-kv-tile N       Phase7A FlashAttention KV tile: 64|128|256|320|640; default: 128\n"
        << "  --attention-core-detail-timing 0|1 Phase4A: split Flash core timing; default: 0\n"
        << "  --attention-softmax-impl NAME FlashAttention softmax impl: prod_double|sve_poly_exp5|sve_poly_exp7|sve_fexpa_exp2; default: prod_double\n"
        << "  --patch-gemm-kblocked 0|1 Phase4C-A: K-blocked Patch Embed GEMM; default: 0\n"
        << "  --patch-gemm-k-tile N  Phase4C-A K tile for Patch GEMM; default: 1536\n"
        << "  --patch-im2col-pack-fusion 0|1 Phase9A: direct DIDA patch producer to SME A-pack; default: 0\n"
        << "  --patch-im2col-pack-group-blocks N Phase9B: grouped m-blocks per fused Patch GEMM call; default: 1\n"
        << "  --hbm-workspace 0|1     Phase2B HBM workspace slots; default: 0\n"
        << "  --hbm-node N            HBM NUMA node; default: -1 auto from CPU affinity\n"
        << "  --hbm-node-base N       default: " << kHbmNodeBase << "\n"
        << "  --hbm-node-map MAP      optional cpu_numa:hbm_node overrides when --hbm-node -1, e.g. 0:17,1:16\n"
        << "  --cpu-stride N          physical CPUs per NUMA domain for HBM auto inference; default: "
        << kDefaultCpuStride << "\n"
        << "  --memory-report 0|1     print workspace/RSS memory accounting; default: 0\n"
        << "  --memory-detail 0|1     print per-buffer workspace accounting; default: 0\n"
        << "  --hour X                default: 0.0\n"
        << "  --doy X                 default: 0.7013698630136986\n"
        << "  --step X                default: 0.0\n"
        << "  --update-forcing 0|1    default: 0; DIDA-direct runtime currently supports 0 only\n";
}

AppConfig parse_args(int argc, char** argv) {
    AppConfig cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        auto require_value = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string("missing value for ") + name);
            }
            return argv[++i];
        };

        if (key == "-h" || key == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (key == "--dida-input") {
            cfg.dida_input_path = require_value("--dida-input");
        } else if (key == "--forcing") {
            cfg.forcing_path = require_value("--forcing");
        } else if (key == "--buffer-root") {
            cfg.buffer_root = require_value("--buffer-root");
        } else if (key == "--weight-root") {
            cfg.weight_root = require_value("--weight-root");
        } else if (key == "--output") {
            cfg.output_path = require_value("--output");
            cfg.dump_output = is_enabled_path(cfg.output_path);
        } else if (key == "--reference-output") {
            cfg.reference_output_path = require_value("--reference-output");
            if (is_enabled_path(cfg.reference_output_path)) {
                cfg.check_reference = true;
            }
        } else if (key == "--check-reference") {
            cfg.check_reference = parse_int(require_value("--check-reference"), "--check-reference") != 0;
        } else if (key == "--check-all-ranks") {
            cfg.check_all_ranks = parse_int(require_value("--check-all-ranks"), "--check-all-ranks") != 0;
        } else if (key == "--progress") {
            cfg.progress = parse_int(require_value("--progress"), "--progress") != 0;
        } else if (key == "--block-summary") {
            cfg.block_summary = parse_int(require_value("--block-summary"), "--block-summary") != 0;
        } else if (key == "--block-detail") {
            cfg.block_detail = parse_int(require_value("--block-detail"), "--block-detail") != 0;
            if (cfg.block_detail) {
                cfg.block_summary = true;
            }
        } else if (key == "--patch-embed-detail") {
            cfg.patch_embed_detail =
                parse_int(require_value("--patch-embed-detail"), "--patch-embed-detail") != 0;
        } else if (key == "--print-affinity") {
            cfg.print_affinity = parse_int(require_value("--print-affinity"), "--print-affinity") != 0;
        } else if (key == "--repeat") {
            cfg.repeat = std::max(1, parse_int(require_value("--repeat"), "--repeat"));
        } else if (key == "--warmup") {
            cfg.warmup = std::max(0, parse_int(require_value("--warmup"), "--warmup"));
        } else if (key == "--threads") {
            cfg.threads = std::max(1, parse_int(require_value("--threads"), "--threads"));
        } else if (key == "--m-block") {
            cfg.m_block = std::max(1, parse_int(require_value("--m-block"), "--m-block"));
        } else if (key == "--ffn-tiled") {
            cfg.ffn_tiled = parse_int(require_value("--ffn-tiled"), "--ffn-tiled") != 0;
        } else if (key == "--ffn-tile-rows") {
            cfg.ffn_tile_rows =
                std::max(1, parse_int(require_value("--ffn-tile-rows"), "--ffn-tile-rows"));
        } else if (key == "--ffn-w2-tile-rows") {
            cfg.ffn_w2_tile_rows =
                std::max(0, parse_int(require_value("--ffn-w2-tile-rows"), "--ffn-w2-tile-rows"));
        } else if (key == "--ffn-fused") {
            cfg.ffn_fused = parse_int(require_value("--ffn-fused"), "--ffn-fused") != 0;
        } else if (key == "--ffn-fused-k-tile") {
            cfg.ffn_fused_k_tile =
                std::max(1, parse_int(require_value("--ffn-fused-k-tile"), "--ffn-fused-k-tile"));
        } else if (key == "--small-op-sve") {
            cfg.small_op_sve =
                parse_int(require_value("--small-op-sve"), "--small-op-sve") != 0;
        } else if (key == "--ffn-residual2-fusion") {
            cfg.ffn_residual2_fusion =
                parse_int(require_value("--ffn-residual2-fusion"), "--ffn-residual2-fusion") != 0;
        } else if (key == "--ffn-gate-pack") {
            cfg.ffn_gate_pack = parse_int(require_value("--ffn-gate-pack"), "--ffn-gate-pack") != 0;
        } else if (key == "--ffn-gate-impl") {
            cfg.ffn_gate_impl = parse_ffn_gate_impl(require_value("--ffn-gate-impl"));
        } else if (key == "--ffn-weight-stage") {
            cfg.ffn_weight_stage =
                parse_int(require_value("--ffn-weight-stage"), "--ffn-weight-stage") != 0;
        } else if (key == "--ffn-weight-prefetch") {
            cfg.ffn_weight_prefetch =
                parse_int(require_value("--ffn-weight-prefetch"), "--ffn-weight-prefetch") != 0;
        } else if (key == "--ffn-weight-prefetch-async") {
            cfg.ffn_weight_prefetch_async =
                parse_int(require_value("--ffn-weight-prefetch-async"), "--ffn-weight-prefetch-async") != 0;
        } else if (key == "--attention-weight-stage") {
            cfg.attention_weight_stage =
                parse_int(require_value("--attention-weight-stage"), "--attention-weight-stage") != 0;
        } else if (key == "--flash-attention") {
            cfg.flash_attention =
                parse_int(require_value("--flash-attention"), "--flash-attention") != 0;
        } else if (key == "--flash-qkv-prepack") {
            cfg.flash_qkv_prepack =
                parse_int(require_value("--flash-qkv-prepack"), "--flash-qkv-prepack") != 0;
        } else if (key == "--flash-kv-cache") {
            cfg.flash_kv_cache =
                parse_int(require_value("--flash-kv-cache"), "--flash-kv-cache") != 0;
        } else if (key == "--flash-kv-tile") {
            cfg.flash_kv_tile =
                parse_int(require_value("--flash-kv-tile"), "--flash-kv-tile");
        } else if (key == "--attention-core-detail-timing") {
            cfg.attention_core_detail_timing =
                parse_int(require_value("--attention-core-detail-timing"),
                          "--attention-core-detail-timing") != 0;
        } else if (key == "--attention-softmax-impl") {
            cfg.attention_softmax_impl =
                parse_attention_softmax_impl(require_value("--attention-softmax-impl"));
        } else if (key == "--patch-gemm-kblocked") {
            cfg.patch_gemm_kblocked =
                parse_int(require_value("--patch-gemm-kblocked"), "--patch-gemm-kblocked") != 0;
        } else if (key == "--patch-gemm-k-tile") {
            cfg.patch_gemm_k_tile =
                std::max(1, parse_int(require_value("--patch-gemm-k-tile"), "--patch-gemm-k-tile"));
        } else if (key == "--patch-im2col-pack-fusion") {
            cfg.patch_im2col_pack_fusion =
                parse_int(require_value("--patch-im2col-pack-fusion"),
                          "--patch-im2col-pack-fusion") != 0;
        } else if (key == "--patch-im2col-pack-group-blocks") {
            cfg.patch_im2col_pack_group_blocks =
                std::max(1,
                         parse_int(require_value("--patch-im2col-pack-group-blocks"),
                                   "--patch-im2col-pack-group-blocks"));
        } else if (key == "--hbm-workspace") {
            cfg.hbm_workspace = parse_int(require_value("--hbm-workspace"), "--hbm-workspace") != 0;
        } else if (key == "--hbm-node") {
            cfg.hbm_node = parse_int(require_value("--hbm-node"), "--hbm-node");
        } else if (key == "--hbm-node-base") {
            cfg.hbm_node_base = parse_int(require_value("--hbm-node-base"), "--hbm-node-base");
        } else if (key == "--hbm-node-map") {
            cfg.hbm_node_map = require_value("--hbm-node-map");
        } else if (key == "--cpu-stride") {
            cfg.cpu_stride = std::max(1, parse_int(require_value("--cpu-stride"), "--cpu-stride"));
        } else if (key == "--memory-report") {
            cfg.memory_report = parse_int(require_value("--memory-report"), "--memory-report") != 0;
        } else if (key == "--memory-detail") {
            cfg.memory_detail = parse_int(require_value("--memory-detail"), "--memory-detail") != 0;
            if (cfg.memory_detail) {
                cfg.memory_report = true;
            }
        } else if (key == "--hour") {
            cfg.hour = parse_float(require_value("--hour"), "--hour");
        } else if (key == "--doy") {
            cfg.doy = parse_float(require_value("--doy"), "--doy");
        } else if (key == "--step") {
            cfg.step = parse_float(require_value("--step"), "--step");
        } else if (key == "--update-forcing") {
            cfg.update_forcing = parse_int(require_value("--update-forcing"), "--update-forcing") != 0;
        } else {
            throw std::invalid_argument("unknown option: " + key);
        }
    }
    return cfg;
}

std::filesystem::path rank_asset_path(
    const std::filesystem::path& root,
    const std::filesystem::path& path) {
    if (path.empty() || path.is_absolute() || !is_enabled_path(path)) {
        return path;
    }
    return root / path;
}

AppConfig resolve_rank_asset_paths(AppConfig cfg) {
    const char* raw_root = std::getenv("FUXI_NOVA_RANK_ASSET_DIR");
    if (raw_root == nullptr || raw_root[0] == '\0') {
        return cfg;
    }

    cfg.rank_asset_root = raw_root;
    cfg.use_rank_asset_root = true;

    // NUMA asset duplication 不再要求 launcher 在 MPI_Init 前 chdir。
    // 应用进入 main 后再把输入、权重和静态 buffer 的相对路径重定位到
    // 当前 rank 的 asset 根目录，避免 MPI runtime 在非项目目录初始化。
    cfg.dida_input_path = rank_asset_path(cfg.rank_asset_root, cfg.dida_input_path);
    cfg.forcing_path = rank_asset_path(cfg.rank_asset_root, cfg.forcing_path);
    cfg.buffer_root = rank_asset_path(cfg.rank_asset_root, cfg.buffer_root);
    cfg.weight_root = rank_asset_path(cfg.rank_asset_root, cfg.weight_root);
    return cfg;
}

[[maybe_unused]] std::filesystem::path rank_output_path(const std::filesystem::path& path, int rank, int size) {
    if (size <= 1) {
        return path;
    }
    std::ostringstream suffix;
    suffix << ".rank" << std::setw(3) << std::setfill('0') << rank;
    if (path.has_extension()) {
        return path.parent_path() /
               (path.stem().string() + suffix.str() + path.extension().string());
    }
    return path.parent_path() / (path.filename().string() + suffix.str());
}

[[maybe_unused]] std::size_t count_nonfinite(const std::vector<float>& values) {
    std::size_t count = 0;
    for (const float value : values) {
        if (!std::isfinite(value)) {
            ++count;
        }
    }
    return count;
}

[[maybe_unused]] double sparse_checksum(const std::vector<float>& values) {
    if (values.empty()) {
        return 0.0;
    }
    const std::size_t stride = std::max<std::size_t>(1, values.size() / 4096);
    double sum = 0.0;
    for (std::size_t i = 0; i < values.size(); i += stride) {
        sum += static_cast<double>(values[i]) *
               static_cast<double>(1 + static_cast<int>(i % 97));
    }
    return sum;
}

#if FUXI_NOVA_ENABLE_SME
[[maybe_unused]] void print_block_timing_summary(
    int rank,
    int iter,
    const fuxi_nova::model::sme::SwinBlockSmeTimings* timings,
    int count) {
    if (timings == nullptr || count <= 0) {
        return;
    }

    double even_sum = 0.0;
    double odd_sum = 0.0;
    int even_count = 0;
    int odd_count = 0;
    int slowest_block = 0;
    int slowest_attn_block = 0;
    int slowest_ffn_block = 0;
    double slowest_ms = timings[0].total_ms;
    double slowest_attn_ms = timings[0].attention.total_ms;
    double slowest_ffn_ms = timings[0].ffn.total_ms;

    for (int block = 0; block < count; ++block) {
        const auto& item = timings[block];
        if ((block % 2) == 0) {
            even_sum += item.total_ms;
            ++even_count;
        } else {
            odd_sum += item.total_ms;
            ++odd_count;
        }
        if (item.total_ms > slowest_ms) {
            slowest_ms = item.total_ms;
            slowest_block = block;
        }
        if (item.attention.total_ms > slowest_attn_ms) {
            slowest_attn_ms = item.attention.total_ms;
            slowest_attn_block = block;
        }
        if (item.ffn.total_ms > slowest_ffn_ms) {
            slowest_ffn_ms = item.ffn.total_ms;
            slowest_ffn_block = block;
        }
    }

    std::cout << "rank=" << rank
              << " block_timing_summary iter=" << iter
              << " even_avg_ms=" << std::fixed << std::setprecision(6)
              << (even_count > 0 ? even_sum / static_cast<double>(even_count) : 0.0)
              << " odd_avg_ms=" << (odd_count > 0 ? odd_sum / static_cast<double>(odd_count) : 0.0)
              << " slowest_block=" << slowest_block
              << " slowest_ms=" << slowest_ms
              << " slowest_attn_block=" << slowest_attn_block
              << " slowest_attn_ms=" << slowest_attn_ms
              << " slowest_ffn_block=" << slowest_ffn_block
              << " slowest_ffn_ms=" << slowest_ffn_ms
              << "\n";
}

[[maybe_unused]] void print_ffn_timing_summary(
    int rank,
    int iter,
    const fuxi_nova::model::sme::SwinBlockSmeTimings* timings,
    int count,
    bool ffn_tiled,
    int ffn_tile_rows,
    int ffn_w2_tile_rows,
    bool ffn_fused,
    int ffn_fused_k_tile,
    bool ffn_gate_pack,
    FfnGateImpl ffn_gate_impl,
    bool ffn_weight_stage,
    bool ffn_weight_prefetch,
    bool ffn_weight_prefetch_async) {
    if (timings == nullptr || count <= 0) {
        return;
    }

    std::vector<double> totals;
    totals.reserve(static_cast<std::size_t>(count));

    double total_sum = 0.0;
    double w1_sum = 0.0;
    double w3_sum = 0.0;
    double gate_sum = 0.0;
    double w2_sum = 0.0;
    int slowest_block = 0;
    double slowest_ms = timings[0].ffn.total_ms;

    for (int block = 0; block < count; ++block) {
        const auto& ffn = timings[block].ffn;
        totals.push_back(ffn.total_ms);
        total_sum += ffn.total_ms;
        w1_sum += ffn.w1_ms;
        w3_sum += ffn.w3_ms;
        gate_sum += ffn.gate_ms;
        w2_sum += ffn.w2_ms;
        if (ffn.total_ms > slowest_ms) {
            slowest_ms = ffn.total_ms;
            slowest_block = block;
        }
    }

    std::sort(totals.begin(), totals.end());
    const auto percentile = [&](double q) {
        if (totals.empty()) {
            return 0.0;
        }
        const double raw = q * static_cast<double>(totals.size() - 1);
        const auto index = static_cast<std::size_t>(std::llround(raw));
        return totals[std::min(index, totals.size() - 1)];
    };

    const double inv = 1.0 / static_cast<double>(count);
    const double ffn_avg = total_sum * inv;
    const double w1_avg = w1_sum * inv;
    const double w3_avg = w3_sum * inv;
    const double gate_avg = gate_sum * inv;
    const double w2_avg = w2_sum * inv;
    const double component_sum = w1_avg + w3_avg + gate_avg + w2_avg;
    const double w2_share = component_sum > 0.0 ? w2_avg / component_sum : 0.0;

    std::ostringstream line;
    line << "rank=" << rank
         << " ffn_timing_summary iter=" << iter
         << " blocks=" << count
         << " ffn_tiled=" << (ffn_tiled ? 1 : 0)
         << " ffn_tile_rows=" << ffn_tile_rows
         << " ffn_fused=" << (ffn_fused ? 1 : 0)
         << " ffn_fused_k_tile=" << (ffn_fused ? ffn_fused_k_tile : 0)
         << " ffn_avg_ms=" << std::fixed << std::setprecision(6) << ffn_avg
         << " ffn_min_ms=" << totals.front()
         << " ffn_p50_ms=" << percentile(0.50)
         << " ffn_p95_ms=" << percentile(0.95)
         << " ffn_max_ms=" << totals.back()
         << " ffn_slowest_block=" << slowest_block
         << " ffn_w1_avg_ms=" << w1_avg
         << " ffn_w3_avg_ms=" << w3_avg
         << " ffn_gate_avg_ms=" << gate_avg
         << " ffn_w2_avg_ms=" << w2_avg
         << " ffn_component_sum_avg_ms=" << component_sum
         << " ffn_w2_component_share=" << w2_share
         << " ffn_gate_pack=" << (ffn_gate_pack ? 1 : 0)
         << " ffn_weight_stage=" << (ffn_weight_stage ? 1 : 0)
         << " ffn_weight_prefetch=" << (ffn_weight_prefetch ? 1 : 0)
         << " ffn_weight_prefetch_async=" << (ffn_weight_prefetch_async ? 1 : 0)
         << " ffn_gate_impl=" << ffn_gate_impl_name(ffn_gate_impl)
         << " ffn_w2_tile_rows=" << ffn_w2_tile_rows;
    std::cout << line.str() << "\n";
}

[[maybe_unused]] void print_attention_timing_summary(
    int rank,
    int iter,
    const fuxi_nova::model::sme::SwinBlockSmeTimings* timings,
    int count,
    bool attention_weight_stage) {
    if (timings == nullptr || count <= 0) {
        return;
    }

    double total_sum = 0.0;
    double projection_sum = 0.0;
    double rope_pack_sum = 0.0;
    double core_wall_sum = 0.0;
    double wo_layout_sum = 0.0;
    double wo_projection_sum = 0.0;
    double wo_total_sum = 0.0;
    int slowest_block = 0;
    double slowest_ms = timings[0].attention.total_ms;

    for (int block = 0; block < count; ++block) {
        const auto& attn = timings[block].attention;
        total_sum += attn.total_ms;
        projection_sum += attn.projection_ms;
        rope_pack_sum += attn.rope_pack_ms;
        core_wall_sum += attn.attention.wall_ms;
        wo_layout_sum += attn.wo.input_layout_ms;
        wo_projection_sum += attn.wo.projection_ms;
        wo_total_sum += attn.wo.total_ms;
        if (attn.total_ms > slowest_ms) {
            slowest_ms = attn.total_ms;
            slowest_block = block;
        }
    }

    const double inv = 1.0 / static_cast<double>(count);
    std::cout << "rank=" << rank
              << " attention_timing_summary iter=" << iter
              << " blocks=" << count
              << " attention_avg_ms=" << std::fixed << std::setprecision(6)
              << total_sum * inv
              << " attention_projection_avg_ms=" << projection_sum * inv
              << " attention_rope_pack_avg_ms=" << rope_pack_sum * inv
              << " attention_core_wall_avg_ms=" << core_wall_sum * inv
              << " attention_wo_layout_avg_ms=" << wo_layout_sum * inv
              << " attention_wo_projection_avg_ms=" << wo_projection_sum * inv
              << " attention_wo_total_avg_ms=" << wo_total_sum * inv
              << " attention_slowest_block=" << slowest_block
              << " attention_slowest_ms=" << slowest_ms
              << " attention_weight_stage=" << (attention_weight_stage ? 1 : 0)
              << "\n";
}

[[maybe_unused]] void print_attention_core_timing_summary(
    int rank,
    int iter,
    const fuxi_nova::model::sme::SwinBlockSmeTimings* timings,
    int count) {
    if (timings == nullptr || count <= 0) {
        return;
    }

    struct CoreAccum {
        double wall_ms = 0.0;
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
        double worker_total_ms = 0.0;
        double softmax_thread_max_ms = 0.0;
        double softmax_thread_min_ms = 0.0;
        int blocks = 0;
        int masked_slices = 0;
        int flash_q_tiles = 0;
        int flash_kv_tiles = 0;
        int flash_active_pv_tiles = 0;
        int flash_skipped_pv_tiles = 0;
    };

    const auto add_core = [](CoreAccum& acc, const fuxi_nova::model::sme::AttentionCoreSmeTimings& core) {
        acc.wall_ms += core.wall_ms;
        acc.input_pack_ms += core.input_pack_thread_avg_ms;
        acc.q_pack_ms += core.q_pack_thread_avg_ms;
        acc.kv_pack_ms += core.kv_pack_thread_avg_ms;
        acc.qk_ms += core.qk_thread_avg_ms;
        acc.p_zero_ms += core.p_zero_thread_avg_ms;
        acc.online_softmax_ms += core.online_softmax_thread_avg_ms;
        acc.softmax_ms += core.softmax_thread_avg_ms;
        acc.p_pack_ms += core.p_pack_thread_avg_ms;
        acc.pv_gemm_ms += core.pv_gemm_thread_avg_ms;
        acc.pv_accumulate_ms += core.pv_accumulate_thread_avg_ms;
        acc.finalize_ms += core.finalize_thread_avg_ms;
        acc.pv_ms += core.pv_thread_avg_ms;
        acc.worker_total_ms += core.worker_thread_avg_total_ms;
        acc.softmax_thread_max_ms += core.softmax_thread_max_ms;
        acc.softmax_thread_min_ms += core.softmax_thread_min_ms;
        acc.masked_slices += core.masked_slices;
        acc.flash_q_tiles += core.flash_q_tiles;
        acc.flash_kv_tiles += core.flash_kv_tiles;
        acc.flash_active_pv_tiles += core.flash_active_pv_tiles;
        acc.flash_skipped_pv_tiles += core.flash_skipped_pv_tiles;
        ++acc.blocks;
    };

    CoreAccum all;
    CoreAccum even;
    CoreAccum odd;
    int slowest_block = 0;
    double slowest_wall_ms = timings[0].attention.attention.wall_ms;
    for (int block = 0; block < count; ++block) {
        const auto& core = timings[block].attention.attention;
        add_core(all, core);
        add_core((block % 2) == 0 ? even : odd, core);
        if (core.wall_ms > slowest_wall_ms) {
            slowest_wall_ms = core.wall_ms;
            slowest_block = block;
        }
    }

    const auto avg = [](double value, int n) {
        return n > 0 ? value / static_cast<double>(n) : 0.0;
    };
    const auto avg_i = [](int value, int n) {
        return n > 0 ? static_cast<double>(value) / static_cast<double>(n) : 0.0;
    };

    std::cout << "rank=" << rank
              << " attention_core_timing_summary iter=" << iter
              << " blocks=" << count
              << " core_wall_avg_ms=" << std::fixed << std::setprecision(6)
              << avg(all.wall_ms, all.blocks)
              << " core_even_wall_avg_ms=" << avg(even.wall_ms, even.blocks)
              << " core_odd_wall_avg_ms=" << avg(odd.wall_ms, odd.blocks)
              << " input_pack_thread_avg_ms=" << avg(all.input_pack_ms, all.blocks)
              << " q_pack_thread_avg_ms=" << avg(all.q_pack_ms, all.blocks)
              << " kv_pack_thread_avg_ms=" << avg(all.kv_pack_ms, all.blocks)
              << " qk_thread_avg_ms=" << avg(all.qk_ms, all.blocks)
              << " p_zero_thread_avg_ms=" << avg(all.p_zero_ms, all.blocks)
              << " online_softmax_thread_avg_ms=" << avg(all.online_softmax_ms, all.blocks)
              << " softmax_thread_avg_ms=" << avg(all.softmax_ms, all.blocks)
              << " softmax_even_thread_avg_ms=" << avg(even.softmax_ms, even.blocks)
              << " softmax_odd_thread_avg_ms=" << avg(odd.softmax_ms, odd.blocks)
              << " softmax_thread_min_avg_ms=" << avg(all.softmax_thread_min_ms, all.blocks)
              << " softmax_thread_max_avg_ms=" << avg(all.softmax_thread_max_ms, all.blocks)
              << " p_pack_thread_avg_ms=" << avg(all.p_pack_ms, all.blocks)
              << " pv_gemm_thread_avg_ms=" << avg(all.pv_gemm_ms, all.blocks)
              << " pv_accumulate_thread_avg_ms=" << avg(all.pv_accumulate_ms, all.blocks)
              << " finalize_thread_avg_ms=" << avg(all.finalize_ms, all.blocks)
              << " pv_thread_avg_ms=" << avg(all.pv_ms, all.blocks)
              << " worker_thread_avg_total_ms=" << avg(all.worker_total_ms, all.blocks)
              << " masked_slices_avg=" << avg_i(all.masked_slices, all.blocks)
              << " flash_q_tiles_avg=" << avg_i(all.flash_q_tiles, all.blocks)
              << " flash_kv_tiles_avg=" << avg_i(all.flash_kv_tiles, all.blocks)
              << " flash_active_pv_tiles_avg=" << avg_i(all.flash_active_pv_tiles, all.blocks)
              << " flash_skipped_pv_tiles_avg=" << avg_i(all.flash_skipped_pv_tiles, all.blocks)
              << " slowest_core_block=" << slowest_block
              << " slowest_core_wall_ms=" << slowest_wall_ms
              << "\n";
}

[[maybe_unused]] void print_block_timing_detail(
    int rank,
    int iter,
    const fuxi_nova::model::sme::SwinBlockSmeTimings* timings,
    int count) {
    if (timings == nullptr || count <= 0) {
        return;
    }
    for (int block = 0; block < count; ++block) {
        const auto& item = timings[block];
        const auto& attn = item.attention;
        const auto& core = attn.attention;
        const auto& softmax_diag = core.softmax_diag;
        const auto& wo = attn.wo;
        const auto& ffn = item.ffn;
        std::cout << "rank=" << rank
                  << " block_timing iter=" << iter
                  << " block=" << block
                  << " shifted=" << (((block % 2) == 1) ? 1 : 0)
                  << " total_ms=" << std::fixed << std::setprecision(6) << item.total_ms
                  << " attn_ms=" << attn.total_ms
                  << " ffn_ms=" << ffn.total_ms
                  << " norm1_ms=" << item.norm1_ms
                  << " shift_to_attention_ms=" << item.shift_to_attention_ms
                  << " norm2_ms=" << item.norm2_ms
                  << " unshift_from_attention_ms=" << item.unshift_from_attention_ms
                  << " residual1_ms=" << item.residual1_ms
                  << " residual2_ms=" << item.residual2_ms
                  << "\n";
        std::cout << "rank=" << rank
                  << " block_timing_deep iter=" << iter
                  << " block=" << block
                  << " shifted=" << (((block % 2) == 1) ? 1 : 0)
                  << " attn_total_ms=" << std::fixed << std::setprecision(6) << attn.total_ms
                  << " attn_projection_pack_only_ms=" << attn.projection_pack_only_ms
                  << " attn_projection_ms=" << attn.projection_ms
                  << " attn_rope_pack_ms=" << attn.rope_pack_ms
                  << " attn_core_wall_ms=" << core.wall_ms
                  << " attn_core_input_pack_thread_avg_ms=" << core.input_pack_thread_avg_ms
                  << " attn_core_q_pack_thread_avg_ms=" << core.q_pack_thread_avg_ms
                  << " attn_core_kv_pack_thread_avg_ms=" << core.kv_pack_thread_avg_ms
                  << " attn_core_qk_thread_avg_ms=" << core.qk_thread_avg_ms
                  << " attn_core_p_zero_thread_avg_ms=" << core.p_zero_thread_avg_ms
                  << " attn_core_online_softmax_thread_avg_ms=" << core.online_softmax_thread_avg_ms
                  << " attn_core_softmax_thread_avg_ms=" << core.softmax_thread_avg_ms
                  << " attn_core_softmax_thread_min_ms=" << core.softmax_thread_min_ms
                  << " attn_core_softmax_thread_max_ms=" << core.softmax_thread_max_ms
                  << " attn_core_p_pack_thread_avg_ms=" << core.p_pack_thread_avg_ms
                  << " attn_core_pv_gemm_thread_avg_ms=" << core.pv_gemm_thread_avg_ms
                  << " attn_core_pv_accumulate_thread_avg_ms=" << core.pv_accumulate_thread_avg_ms
                  << " attn_core_finalize_thread_avg_ms=" << core.finalize_thread_avg_ms
                  << " attn_core_pv_thread_avg_ms=" << core.pv_thread_avg_ms
                  << " attn_core_worker_thread_avg_total_ms=" << core.worker_thread_avg_total_ms
                  << " attn_core_masked_slices=" << core.masked_slices
                  << " attn_core_flash_q_tiles=" << core.flash_q_tiles
                  << " attn_core_flash_kv_tiles=" << core.flash_kv_tiles
                  << " attn_core_flash_active_pv_tiles=" << core.flash_active_pv_tiles
                  << " attn_core_flash_skipped_pv_tiles=" << core.flash_skipped_pv_tiles
                  << " attn_wo_input_layout_ms=" << wo.input_layout_ms
                  << " attn_wo_projection_ms=" << wo.projection_ms
                  << " attn_wo_total_ms=" << wo.total_ms
                  << " ffn_total_ms=" << ffn.total_ms
                  << " ffn_w1_ms=" << ffn.w1_ms
                  << " ffn_w3_ms=" << ffn.w3_ms
                  << " ffn_gate_ms=" << ffn.gate_ms
                  << " ffn_w2_ms=" << ffn.w2_ms
                  << " softmax_diag_sampled=" << softmax_diag.sampled
                  << " softmax_diag_masked_skipped=" << softmax_diag.masked_skipped
                  << " softmax_diag_lt_neg20=" << softmax_diag.lt_neg20
                  << " softmax_diag_lt_neg40=" << softmax_diag.lt_neg40
                  << " softmax_diag_lt_neg80=" << softmax_diag.lt_neg80
                  << " softmax_diag_lt_neg100=" << softmax_diag.lt_neg100
                  << " softmax_diag_lt_neg700=" << softmax_diag.lt_neg700
                  << " softmax_diag_min_arg=" << softmax_diag.min_arg
                  << " softmax_diag_max_arg=" << softmax_diag.max_arg
                  << "\n";
    }
}

[[maybe_unused]] void print_patch_embed_timing_summary(
    int rank,
    int iter,
    const fuxi_nova::model::sme::DecoderOneStepSmeTimings& timings,
    int patch_k,
    int const_k,
    int m_block,
    bool patch_gemm_kblocked,
    int patch_gemm_k_tile,
    bool patch_im2col_pack_fusion,
    int patch_im2col_pack_group_blocks) {
    const auto print_one = [&](const char* label,
                               const fuxi_nova::model::sme::PatchEmbedSmeTimings& item,
                               int k,
                               bool use_kblocked,
                               int k_tile,
                               bool pack_fusion) {
        constexpr double kMiB = 1024.0 * 1024.0;
        const double m = static_cast<double>(StaticConfig::kTokens);
        const double n = static_cast<double>(StaticConfig::kHidden);
        const double kk = static_cast<double>(k);
        const double gemm_gflop = 2.0 * m * n * kk / 1.0e9;
        const double gemm_gflops =
            item.gemm_ms > 0.0 ? gemm_gflop * 1000.0 / item.gemm_ms : 0.0;
        const double logical_im2col_mib =
            static_cast<double>(StaticConfig::kTokens) *
            static_cast<double>(k) *
            static_cast<double>(sizeof(std::uint16_t)) / kMiB;
        const double im2col_mib = pack_fusion ? 0.0 : logical_im2col_mib;
        const double hidden_mib =
            static_cast<double>(StaticConfig::kTokens) *
            static_cast<double>(StaticConfig::kHidden) *
            static_cast<double>(sizeof(std::uint16_t)) / kMiB;
        const int effective_scratch_k =
            pack_fusion ? k : ((use_kblocked && k_tile > 0 && k_tile < k) ? k_tile : k);
        const int effective_group_blocks =
            pack_fusion ? std::max(1, patch_im2col_pack_group_blocks) : 1;
        const double scratch_kib =
            static_cast<double>(m_block) *
            static_cast<double>(effective_scratch_k) *
            static_cast<double>(effective_group_blocks) *
            static_cast<double>(sizeof(std::uint16_t)) / 1024.0;
        const double component_sum =
            item.im2col_ms + item.gemm_ms + item.bias_ms + item.layernorm_ms;
        const double im2col_share =
            component_sum > 0.0 ? item.im2col_ms / component_sum : 0.0;
        const double gemm_share =
            component_sum > 0.0 ? item.gemm_ms / component_sum : 0.0;
        const double layernorm_share =
            component_sum > 0.0 ? item.layernorm_ms / component_sum : 0.0;

        std::cout << "rank=" << rank
                  << " patch_embed_timing_summary iter=" << iter
                  << " label=" << label
                  << " total_ms=" << std::fixed << std::setprecision(6) << item.total_ms()
                  << " im2col_ms=" << item.im2col_ms
                  << " gemm_ms=" << item.gemm_ms
                  << " bias_ms=" << item.bias_ms
                  << " layernorm_ms=" << item.layernorm_ms
                  << " component_sum_ms=" << component_sum
                  << " im2col_share=" << im2col_share
                  << " gemm_share=" << gemm_share
                  << " layernorm_share=" << layernorm_share
                  << " tokens=" << StaticConfig::kTokens
                  << " hidden=" << StaticConfig::kHidden
                  << " k_padded=" << k
                  << " m_block=" << m_block
                  << " patch_gemm_kblocked=" << (use_kblocked ? 1 : 0)
                  << " patch_gemm_k_tile=" << (use_kblocked ? k_tile : 0)
                  << " patch_im2col_pack_fusion=" << (pack_fusion ? 1 : 0)
                  << " patch_im2col_pack_group_blocks=" << effective_group_blocks
                  << " gemm_gflop=" << gemm_gflop
                  << " gemm_gflops=" << gemm_gflops
                  << " im2col_write_mib=" << im2col_mib
                  << " logical_im2col_mib=" << logical_im2col_mib
                  << " hidden_tensor_mib=" << hidden_mib
                  << " a_pack_scratch_kib=" << scratch_kib
                  << " private_l2_kib=768"
                  << "\n";
    };

    print_one(
        "patch_dida_direct",
        timings.patch,
        patch_k,
        patch_gemm_kblocked,
        patch_gemm_k_tile,
        patch_im2col_pack_fusion);
    print_one("const_nchw", timings.const_embed, const_k, false, 0, false);
}
#endif

struct FinalOutputCheckStats {
    std::size_t total = 0;
    std::size_t compared = 0;
    std::size_t actual_nonfinite = 0;
    std::size_t reference_nonfinite = 0;
    std::size_t bad_abs_1e2 = 0;
    std::size_t bad_abs_5e2 = 0;
    std::size_t bad_abs_1e1 = 0;
    std::size_t rel_count = 0;
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double rmse = 0.0;
    double ref_mean = 0.0;
    double ref_std = 0.0;
    double rmse_ref_std_percent = 0.0;
    double max_rel_percent = 0.0;
    double mean_rel_percent = 0.0;
};

[[maybe_unused]] FinalOutputCheckStats compare_output_with_reference_streaming(
    const std::filesystem::path& reference_path,
    const std::vector<float>& actual) {
    std::ifstream in(reference_path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("failed to open reference output " + reference_path.string());
    }
    const std::streamoff file_size = in.tellg();
    const std::size_t expected_bytes = actual.size() * sizeof(float);
    if (file_size < 0 || static_cast<std::size_t>(file_size) != expected_bytes) {
        throw std::runtime_error(
            "unexpected reference output size for " + reference_path.string() +
            ": got " + std::to_string(static_cast<long long>(file_size)) +
            " bytes, expected " + std::to_string(expected_bytes));
    }
    in.seekg(0);

    constexpr std::size_t kChunkFloats = 1u << 20;
    std::vector<float> reference(kChunkFloats);

    FinalOutputCheckStats stats;
    stats.total = actual.size();
    long double sum_abs = 0.0L;
    long double sum_sq = 0.0L;
    long double ref_sum = 0.0L;
    long double ref_sq_sum = 0.0L;
    long double rel_sum = 0.0L;

    std::size_t offset = 0;
    while (offset < actual.size()) {
        const std::size_t count = std::min(kChunkFloats, actual.size() - offset);
        in.read(reinterpret_cast<char*>(reference.data()), static_cast<std::streamsize>(count * sizeof(float)));
        if (!in) {
            throw std::runtime_error("failed to read reference output " + reference_path.string());
        }
        for (std::size_t i = 0; i < count; ++i) {
            const float a = actual[offset + i];
            const float r = reference[i];
            const bool finite_a = std::isfinite(a);
            const bool finite_r = std::isfinite(r);
            if (!finite_a) {
                ++stats.actual_nonfinite;
            }
            if (!finite_r) {
                ++stats.reference_nonfinite;
            }
            if (!finite_a || !finite_r) {
                continue;
            }

            const double ad = static_cast<double>(a);
            const double rd = static_cast<double>(r);
            const double abs_diff = std::fabs(ad - rd);
            stats.max_abs = std::max(stats.max_abs, abs_diff);
            sum_abs += abs_diff;
            sum_sq += abs_diff * abs_diff;
            ref_sum += rd;
            ref_sq_sum += rd * rd;
            ++stats.compared;

            if (abs_diff > 1.0e-2) {
                ++stats.bad_abs_1e2;
            }
            if (abs_diff > 5.0e-2) {
                ++stats.bad_abs_5e2;
            }
            if (abs_diff > 1.0e-1) {
                ++stats.bad_abs_1e1;
            }

            const double denom = std::fabs(rd);
            if (denom > 1.0e-12) {
                const double rel = abs_diff / denom;
                stats.max_rel_percent = std::max(stats.max_rel_percent, rel * 100.0);
                rel_sum += rel;
                ++stats.rel_count;
            }
        }
        offset += count;
    }

    if (stats.compared > 0) {
        const long double inv = 1.0L / static_cast<long double>(stats.compared);
        stats.mean_abs = static_cast<double>(sum_abs * inv);
        stats.rmse = std::sqrt(static_cast<double>(sum_sq * inv));
        stats.ref_mean = static_cast<double>(ref_sum * inv);
        const long double ref_mean_ld = ref_sum * inv;
        const long double ref_var = std::max(0.0L, ref_sq_sum * inv - ref_mean_ld * ref_mean_ld);
        stats.ref_std = std::sqrt(static_cast<double>(ref_var));
        stats.rmse_ref_std_percent =
            (stats.ref_std > 0.0) ? (stats.rmse / stats.ref_std * 100.0) : 0.0;
    }
    if (stats.rel_count > 0) {
        stats.mean_rel_percent =
            static_cast<double>(rel_sum / static_cast<long double>(stats.rel_count) * 100.0L);
    }
    return stats;
}

[[maybe_unused]] void print_final_output_check(
    int rank,
    const std::filesystem::path& reference_path,
    const FinalOutputCheckStats& stats) {
    std::cout << "rank=" << rank
              << " final_output_check reference=" << reference_path
              << " total=" << stats.total
              << " compared=" << stats.compared
              << " actual_nonfinite=" << stats.actual_nonfinite
              << " reference_nonfinite=" << stats.reference_nonfinite << "\n";
    std::cout << "rank=" << rank
              << " dida_output_vs_stage10"
              << " max_abs=" << std::fixed << std::setprecision(9) << stats.max_abs
              << " mean_abs=" << stats.mean_abs
              << " rmse=" << stats.rmse
              << " ref_mean=" << stats.ref_mean
              << " ref_std=" << stats.ref_std
              << " rmse/ref_std=" << stats.rmse_ref_std_percent << "%"
              << " max_rel=" << stats.max_rel_percent << "%"
              << " mean_rel=" << stats.mean_rel_percent << "%"
              << " bad_abs>1e-2=" << stats.bad_abs_1e2
              << " bad_abs>5e-2=" << stats.bad_abs_5e2
              << " bad_abs>1e-1=" << stats.bad_abs_1e1
              << "\n";
}

struct MpiSession {
    int rank = 0;
    int size = 1;
    bool enabled = false;
    bool passive_wait = false;
    int passive_poll_us = 1000;

    MpiSession(int* argc, char*** argv) {
#if FUXI_NOVA_ENABLE_MPI
        int provided = 0;
        const int init_rc = MPI_Init_thread(argc, argv, MPI_THREAD_FUNNELED, &provided);
        if (init_rc != MPI_SUCCESS) {
            std::cerr << "FuxiNova MPI_Init_thread failed rc=" << init_rc << "\n";
            std::exit(2);
        }
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        enabled = true;
        passive_wait = env_flag_enabled("FUXI_NOVA_MPI_PASSIVE_WAIT", false);
        passive_poll_us = std::max(0, env_int_value("FUXI_NOVA_MPI_POLL_US", 1000));
#else
        (void)argc;
        (void)argv;
#endif
    }

    ~MpiSession() {
#if FUXI_NOVA_ENABLE_MPI
        if (enabled) {
            MPI_Finalize();
        }
#endif
    }

    void barrier() const {
#if FUXI_NOVA_ENABLE_MPI
        if (enabled) {
            MPI_Barrier(MPI_COMM_WORLD);
        }
#endif
    }

    void post_iteration_barrier() const {
#if FUXI_NOVA_ENABLE_MPI
        if (!enabled) {
            return;
        }
        if (!passive_wait) {
            MPI_Barrier(MPI_COMM_WORLD);
            return;
        }

        // 快 rank 完成计算后如果在 MPI_Barrier 内 aggressive polling，会干扰同
        // die 上仍在运行的慢 rank。这里用非阻塞 barrier 加低频 sleep/poll，
        // 让等待 rank 主线程主动让出 CPU，避免污染热计算阶段。
        MPI_Request request = MPI_REQUEST_NULL;
        MPI_Ibarrier(MPI_COMM_WORLD, &request);
        int done = 0;
        while (!done) {
            MPI_Test(&request, &done, MPI_STATUS_IGNORE);
            if (!done && passive_poll_us > 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(passive_poll_us));
            } else if (!done) {
                std::this_thread::yield();
            }
        }
#endif
    }

    double reduce_max(double value) const {
#if FUXI_NOVA_ENABLE_MPI
        double out = value;
        if (enabled) {
            MPI_Reduce(&value, &out, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        }
        return out;
#else
        return value;
#endif
    }

    double reduce_min(double value) const {
#if FUXI_NOVA_ENABLE_MPI
        double out = value;
        if (enabled) {
            MPI_Reduce(&value, &out, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
        }
        return out;
#else
        return value;
#endif
    }

    double reduce_sum(double value) const {
#if FUXI_NOVA_ENABLE_MPI
        double out = value;
        if (enabled) {
            MPI_Reduce(&value, &out, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        }
        return out;
#else
        return value;
#endif
    }
};

void print_config(const AppConfig& cfg, const MpiSession& mpi) {
    if (mpi.rank != 0) {
        return;
    }
    std::cout << "FuxiNova one-step production runner\n";
    std::cout << "build: SME=" << (FUXI_NOVA_ENABLE_SME ? "ON" : "OFF")
              << " SVE=" << (FUXI_NOVA_ENABLE_SVE ? "ON" : "OFF")
              << " MPI=" << (FUXI_NOVA_ENABLE_MPI ? "ON" : "OFF")
              << " FLASH_ATTENTION="
              << (FUXI_NOVA_ENABLE_FLASH_ATTENTION ? "ON" : "OFF") << "\n";
    std::cout << "mpi_size=" << mpi.size << " threads=" << cfg.threads
              << " m_block=" << cfg.m_block
              << " ffn_tiled=" << (cfg.ffn_tiled ? 1 : 0)
              << " ffn_tile_rows=" << cfg.ffn_tile_rows
              << " ffn_w2_tile_rows=" << cfg.ffn_w2_tile_rows
              << " ffn_fused=" << (cfg.ffn_fused ? 1 : 0)
              << " ffn_fused_k_tile=" << cfg.ffn_fused_k_tile
              << " small_op_sve=" << (cfg.small_op_sve ? 1 : 0)
              << " ffn_residual2_fusion=" << (cfg.ffn_residual2_fusion ? 1 : 0)
              << " ffn_gate_pack=" << (cfg.ffn_gate_pack ? 1 : 0)
              << " ffn_gate_impl=" << ffn_gate_impl_name(cfg.ffn_gate_impl)
              << " ffn_weight_stage=" << (cfg.ffn_weight_stage ? 1 : 0)
              << " ffn_weight_prefetch=" << (cfg.ffn_weight_prefetch ? 1 : 0)
              << " ffn_weight_prefetch_async=" << (cfg.ffn_weight_prefetch_async ? 1 : 0)
              << " attention_weight_stage=" << (cfg.attention_weight_stage ? 1 : 0)
              << " flash_attention=" << (cfg.flash_attention ? 1 : 0)
              << " flash_qkv_prepack=" << (cfg.flash_qkv_prepack ? 1 : 0)
              << " flash_kv_cache=" << (cfg.flash_kv_cache ? 1 : 0)
              << " flash_kv_tile=" << cfg.flash_kv_tile
              << " attention_core_detail_timing="
              << (cfg.attention_core_detail_timing ? 1 : 0)
              << " attention_softmax_impl=" << attention_softmax_impl_name(cfg.attention_softmax_impl)
              << " patch_gemm_kblocked=" << (cfg.patch_gemm_kblocked ? 1 : 0)
              << " patch_gemm_k_tile=" << cfg.patch_gemm_k_tile
              << " patch_im2col_pack_fusion=" << (cfg.patch_im2col_pack_fusion ? 1 : 0)
              << " patch_im2col_pack_group_blocks=" << cfg.patch_im2col_pack_group_blocks
              << " repeat=" << cfg.repeat
              << " warmup=" << cfg.warmup << "\n";
#if FUXI_NOVA_ENABLE_SME
    if (cfg.ffn_fused) {
        std::cout << "fused_ffn_compile_gate="
                  << fuxi_nova::kernels::sme::fused_ffn_gate_impl_name()
                  << " fused_ffn_compile_za="
                  << fuxi_nova::kernels::sme::fused_ffn_za_strategy_name()
                  << "\n";
    }
#endif
    std::cout << "dida_input=" << cfg.dida_input_path
              << " forcing=" << cfg.forcing_path
              << " buffer_root=" << cfg.buffer_root
              << " weight_root=" << cfg.weight_root << "\n";
    if (cfg.use_rank_asset_root) {
        std::cout << "rank_asset_root=" << cfg.rank_asset_root << "\n";
    }
    std::cout << "reference_output=" << cfg.reference_output_path
              << " check_reference=" << (cfg.check_reference ? 1 : 0)
              << " check_all_ranks=" << (cfg.check_all_ranks ? 1 : 0)
              << " progress=" << (cfg.progress ? 1 : 0) << "\n";
    std::cout << "block_summary=" << (cfg.block_summary ? 1 : 0)
              << " block_detail=" << (cfg.block_detail ? 1 : 0)
              << " patch_embed_detail=" << (cfg.patch_embed_detail ? 1 : 0)
              << " print_affinity=" << (cfg.print_affinity ? 1 : 0) << "\n";
    std::cout << "hbm_workspace=" << (cfg.hbm_workspace ? 1 : 0)
              << " hbm_node=" << cfg.hbm_node
              << " hbm_node_base=" << cfg.hbm_node_base
              << " hbm_node_map=" << (cfg.hbm_node_map.empty() ? "<none>" : cfg.hbm_node_map)
              << " cpu_stride=" << cfg.cpu_stride
              << " memory_report=" << (cfg.memory_report ? 1 : 0)
              << " memory_detail=" << (cfg.memory_detail ? 1 : 0) << "\n";
    std::cout << "mpi_passive_wait=" << (mpi.passive_wait ? 1 : 0)
              << " mpi_poll_us=" << mpi.passive_poll_us << "\n";
    std::cout << "timestamp: hour=" << cfg.hour
              << " doy=" << cfg.doy
              << " step=" << cfg.step << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    std::cerr << std::unitbuf;
    if (env_flag_enabled("FUXI_NOVA_MPI_INIT_DEBUG", false)) {
        std::cerr << "rank_env=" << (std::getenv("OMPI_COMM_WORLD_RANK") == nullptr
                                      ? "unknown"
                                      : std::getenv("OMPI_COMM_WORLD_RANK"))
                  << " progress=pre_mpi_init"
                  << " cpu_affinity=" << current_affinity_string() << "\n";
    }
    MpiSession mpi(&argc, &argv);
    if (env_flag_enabled("FUXI_NOVA_MPI_INIT_DEBUG", false)) {
        std::cerr << "rank=" << mpi.rank
                  << " size=" << mpi.size
                  << " progress=post_mpi_init\n";
    }
    try {
        AppConfig cfg = resolve_rank_asset_paths(parse_args(argc, argv));
        const auto app_begin = Clock::now();
        if (cfg.flash_attention && !FUXI_NOVA_ENABLE_FLASH_ATTENTION) {
            throw std::logic_error(
                "--flash-attention 1 requires a binary built with "
                "-DFUXI_NOVA_ENABLE_FLASH_ATTENTION=ON");
        }
        if (cfg.flash_attention) {
            if (!is_supported_flash_kv_tile(cfg.flash_kv_tile)) {
                throw std::invalid_argument(
                    "--flash-kv-tile must be one of 64,128,256,320,640");
            }
            if (cfg.flash_qkv_prepack && cfg.flash_kv_tile != StaticConfig::kAttnTile) {
                throw std::invalid_argument(
                    "--flash-qkv-prepack currently requires --flash-kv-tile 128");
            }
        }
        if (cfg.attention_softmax_impl != AttentionSoftmaxImpl::ProdDouble) {
            if (!cfg.flash_attention) {
                throw std::logic_error(
                    "--attention-softmax-impl non-default SVE path requires --flash-attention 1");
            }
            if (!FUXI_NOVA_ENABLE_SVE) {
                throw std::logic_error(
                    "--attention-softmax-impl non-default SVE path requires a binary built with "
                    "-DFUXI_NOVA_ENABLE_SVE=ON");
            }
        }
        if (cfg.hbm_workspace && cfg.hbm_node < 0) {
            cfg.hbm_node =
                resolve_hbm_node_from_affinity(cfg.cpu_stride, cfg.hbm_node_base, cfg.hbm_node_map);
        }
        print_config(cfg, mpi);
        if (cfg.print_affinity) {
            std::cout << "rank=" << mpi.rank
                      << " cpu_affinity=" << current_affinity_string() << "\n";
        }
        if (cfg.hbm_workspace) {
            std::cout << "rank=" << mpi.rank
                      << " hbm_workspace=1"
                      << " hbm_node=" << cfg.hbm_node
                      << " numa_allocator_enabled=" << (fuxi_nova::runtime_numa_enabled() ? 1 : 0)
                      << "\n";
            if (!fuxi_nova::runtime_numa_enabled()) {
                throw std::runtime_error(
                    "HBM workspace requires a binary configured with -DFUXI_NOVA_ENABLE_NUMA=ON");
            }
        }
        if (cfg.progress) {
            print_rank_progress(mpi.rank, "start", elapsed_ms(app_begin, Clock::now()));
        }

#if !FUXI_NOVA_ENABLE_SME
        if (mpi.rank == 0) {
            std::cout << "SME build=OFF. Reconfigure with -DFUXI_NOVA_ENABLE_SME=ON on the target machine.\n";
        }
        return 0;
#else
        const auto sme_info = fuxi_nova::kernels::sme::query_runtime();
        if (mpi.rank == 0) {
            std::cout << "SME runtime_available=" << (sme_info.available ? "yes" : "no")
                      << " svcntw=" << sme_info.svcntw
                      << " bf16_lanes=" << sme_info.bf16_lanes << "\n";
        }
        if (!sme_info.available) {
            return 0;
        }
        if ((StaticConfig::kTokens % cfg.m_block) != 0) {
            throw std::invalid_argument("m_block must divide token count");
        }
        if (cfg.ffn_tiled &&
            (cfg.ffn_tile_rows < cfg.m_block ||
             cfg.ffn_tile_rows > StaticConfig::kTokens ||
             (cfg.ffn_tile_rows % cfg.m_block) != 0)) {
            throw std::invalid_argument(
                "ffn_tile_rows must be >= m_block, <= token count, and divisible by m_block");
        }
        if (cfg.ffn_tiled && cfg.ffn_w2_tile_rows > 0 &&
            (cfg.ffn_w2_tile_rows < cfg.m_block ||
             cfg.ffn_w2_tile_rows > cfg.ffn_tile_rows ||
             (cfg.ffn_w2_tile_rows % cfg.m_block) != 0)) {
            throw std::invalid_argument(
                "ffn_w2_tile_rows must be 0 or an m_block-aligned row count <= ffn_tile_rows");
        }
        if (cfg.ffn_gate_pack && !cfg.ffn_tiled) {
            throw std::invalid_argument("ffn_gate_pack requires ffn_tiled=1");
        }
        if (cfg.ffn_fused) {
            if (cfg.ffn_fused_k_tile <= 0 ||
                (StaticConfig::kFfnHidden % cfg.ffn_fused_k_tile) != 0 ||
                (cfg.ffn_fused_k_tile % (2 * sme_info.svcntw)) != 0) {
                throw std::invalid_argument(
                    "ffn_fused_k_tile must divide ffn_hidden and be a multiple of 2*svcntw");
            }
        }
        if (cfg.ffn_residual2_fusion && !cfg.ffn_fused) {
            throw std::invalid_argument("ffn_residual2_fusion requires ffn_fused=1");
        }
        if (cfg.ffn_gate_pack &&
            (cfg.ffn_gate_impl == FfnGateImpl::SveFastRational ||
             cfg.ffn_gate_impl == FfnGateImpl::SveFexpa)) {
            throw std::invalid_argument("SVE ffn_gate_impl currently requires ffn_gate_pack=0");
        }
#if !FUXI_NOVA_ENABLE_SVE
        if (cfg.small_op_sve) {
            throw std::invalid_argument("small_op_sve requires FUXI_NOVA_ENABLE_SVE=ON");
        }
        if (cfg.ffn_gate_impl == FfnGateImpl::SveFastRational ||
            cfg.ffn_gate_impl == FfnGateImpl::SveFexpa) {
            throw std::invalid_argument("SVE ffn_gate_impl requires FUXI_NOVA_ENABLE_SVE=ON");
        }
#endif
        if (cfg.ffn_weight_stage && !cfg.hbm_workspace) {
            throw std::invalid_argument("ffn_weight_stage requires hbm_workspace=1");
        }
        if (cfg.attention_weight_stage && !cfg.hbm_workspace) {
            throw std::invalid_argument("attention_weight_stage requires hbm_workspace=1");
        }
        if (cfg.ffn_weight_prefetch && !cfg.ffn_weight_stage) {
            throw std::invalid_argument("ffn_weight_prefetch requires ffn_weight_stage=1");
        }
        if (cfg.ffn_weight_prefetch_async && !cfg.ffn_weight_prefetch) {
            throw std::invalid_argument("ffn_weight_prefetch_async requires ffn_weight_prefetch=1");
        }

        const std::size_t dida_count =
            static_cast<std::size_t>(StaticConfig::kDidaChannels) * plane_size();
        const std::size_t forcing_count =
            static_cast<std::size_t>(fuxi_nova::ForcingState::kChannels) * plane_size();
        const int patch_k =
            (StaticConfig::kInputChannels * StaticConfig::kPatch * StaticConfig::kPatch + 1) & ~1;
        const int const_k =
            StaticConfig::kConstChannels * StaticConfig::kPatch * StaticConfig::kPatch;
        if (cfg.patch_gemm_kblocked &&
            (cfg.patch_gemm_k_tile <= 0 ||
             cfg.patch_gemm_k_tile > patch_k ||
             (cfg.patch_gemm_k_tile % 2) != 0)) {
            throw std::invalid_argument(
                "patch_gemm_k_tile must be positive, even, and <= patch K");
        }
        if (cfg.patch_im2col_pack_fusion && !cfg.patch_gemm_kblocked) {
            throw std::invalid_argument(
                "patch_im2col_pack_fusion requires patch_gemm_kblocked=1");
        }
        if (cfg.patch_im2col_pack_group_blocks <= 0) {
            throw std::invalid_argument("patch_im2col_pack_group_blocks must be positive");
        }
        if (!cfg.patch_im2col_pack_fusion && cfg.patch_im2col_pack_group_blocks != 1) {
            throw std::invalid_argument(
                "patch_im2col_pack_group_blocks > 1 requires patch_im2col_pack_fusion=1");
        }
        if (cfg.patch_im2col_pack_group_blocks > 16) {
            throw std::invalid_argument(
                "patch_im2col_pack_group_blocks is capped at 16 to avoid excessive per-thread scratch");
        }

        const auto input_begin = Clock::now();
        if (cfg.progress) {
            print_rank_progress(mpi.rank, "input_load_begin", elapsed_ms(app_begin, Clock::now()));
        }
        std::vector<float> dida_input = read_binary_exact<float>(cfg.dida_input_path, dida_count);
        if (cfg.progress) {
            print_rank_progress(mpi.rank, "dida_input_loaded", elapsed_ms(app_begin, Clock::now()));
        }
        std::vector<float> forcing_values = read_binary_exact<float>(cfg.forcing_path, forcing_count);
        if (cfg.memory_report) {
            print_process_memory_status(mpi.rank, "after_input_load");
        }
        if (cfg.progress) {
            print_rank_progress(mpi.rank, "forcing_loaded", elapsed_ms(app_begin, Clock::now()));
            print_rank_progress(mpi.rank, "assets_load_pack_begin", elapsed_ms(app_begin, Clock::now()));
        }
        OneStepAssets assets = load_one_step_assets(
            cfg.weight_root,
            cfg.buffer_root,
            mpi.rank,
            mpi.size,
            cfg.progress);
        const double static_load_ms = elapsed_ms(input_begin, Clock::now());
        if (cfg.memory_report) {
            print_process_memory_status(mpi.rank, "after_assets_load_pack");
        }
        if (cfg.progress) {
            print_rank_progress(mpi.rank, "assets_load_pack_done", elapsed_ms(app_begin, Clock::now()));
            print_rank_progress(mpi.rank, "thread_team_begin", elapsed_ms(app_begin, Clock::now()));
        }

        fuxi_nova::ThreadTeam team(cfg.threads);
        if (cfg.print_affinity) {
            std::cout << "rank=" << mpi.rank
                      << " worker_pinning=" << (team.worker_pinning_enabled() ? 1 : 0)
                      << " worker_pin_map=" << team.worker_pin_map_string() << "\n";
        }
        if (cfg.progress) {
            print_rank_progress(mpi.rank, "thread_team_done", elapsed_ms(app_begin, Clock::now()));
            print_rank_progress(mpi.rank, "workspace_alloc_begin", elapsed_ms(app_begin, Clock::now()));
        }
        const bool effective_ffn_tiled = cfg.ffn_tiled && !cfg.ffn_fused;
        OneStepWorkspace workspace(
            cfg.threads,
            cfg.m_block,
            patch_k,
            const_k,
            static_cast<int>(assets.upper_selected.size()),
            static_cast<int>(assets.lower_selected.size()),
            effective_ffn_tiled,
            cfg.ffn_tile_rows,
            cfg.ffn_fused,
            cfg.ffn_fused_k_tile,
            cfg.ffn_weight_stage,
            cfg.ffn_weight_prefetch,
            cfg.attention_weight_stage,
            cfg.patch_gemm_kblocked,
            cfg.patch_gemm_k_tile,
            cfg.patch_im2col_pack_fusion,
            cfg.patch_im2col_pack_group_blocks,
            cfg.hbm_workspace,
            cfg.hbm_node);
        std::vector<float> dida_output(dida_count, 0.0f);
        if (cfg.memory_report) {
            workspace.print_memory_report(mpi.rank, "after_workspace_alloc", cfg.memory_detail);
            print_process_memory_status(mpi.rank, "after_workspace_alloc");
        }
        if (cfg.progress) {
            print_rank_progress(mpi.rank, "workspace_alloc_done", elapsed_ms(app_begin, Clock::now()));
            print_rank_progress(mpi.rank, "model_bind_begin", elapsed_ms(app_begin, Clock::now()));
        }

        fuxi_nova::model::sme::DecoderOneStepSmeRuntime runtime =
            make_runtime(
                assets,
                workspace,
                team,
                cfg.m_block,
                effective_ffn_tiled,
                cfg.ffn_tile_rows,
                cfg.ffn_w2_tile_rows,
                cfg.ffn_fused,
                cfg.ffn_fused_k_tile,
                cfg.small_op_sve,
                cfg.ffn_residual2_fusion,
                cfg.ffn_gate_pack,
                cfg.ffn_gate_impl,
                cfg.ffn_weight_stage,
                cfg.ffn_weight_prefetch,
                cfg.ffn_weight_prefetch_async,
                cfg.attention_weight_stage,
                cfg.flash_attention,
                cfg.flash_qkv_prepack,
                cfg.flash_kv_cache,
                cfg.flash_kv_tile,
                cfg.attention_core_detail_timing,
                cfg.attention_softmax_impl,
                cfg.patch_gemm_kblocked,
                cfg.patch_gemm_k_tile,
                cfg.patch_im2col_pack_fusion,
                cfg.patch_im2col_pack_group_blocks);
        runtime.can_update_forcing = false;
        RuntimeProgressContext runtime_progress{mpi.rank, app_begin, &team, 3500.0};
        if (cfg.progress) {
            runtime.progress_callback = block_progress_callback;
            runtime.decoder_progress_callback = decoder_stage_progress_callback;
            runtime.progress_user = &runtime_progress;
        }

        fuxi_nova::RunOptions options;
        options.threads = cfg.threads;
        options.m_block = cfg.m_block;
        options.postprocess = "scalar";
        options.validate_only = false;
        options.update_forcing_after_run = cfg.update_forcing;

        fuxi_nova::FuxiNovaModel model;
        model.init(fuxi_nova::ModelAssets{cfg.weight_root, cfg.buffer_root}, options);
        fuxi_nova::model::sme::bind_decoder_one_step_sme_runtime(model, runtime);
        if (cfg.progress) {
            print_rank_progress(mpi.rank, "model_bind_done", elapsed_ms(app_begin, Clock::now()));
        }

        fuxi_nova::ForcingState forcing{
            fuxi_nova::F32NchwView{
                forcing_values.data(),
                fuxi_nova::ForcingState::kChannels,
                StaticConfig::kImageH,
                StaticConfig::kImageW,
            },
        };

        double measured_sum = 0.0;
        double last_wall = 0.0;
        for (int iter = 0; iter < cfg.warmup + cfg.repeat; ++iter) {
            const bool measured = iter >= cfg.warmup;
            if (cfg.progress) {
                print_rank_progress(mpi.rank, "before_iter_barrier", elapsed_ms(app_begin, Clock::now()), -1, iter);
            }
            mpi.barrier();
            if (cfg.progress) {
                print_rank_progress(mpi.rank, "after_iter_barrier", elapsed_ms(app_begin, Clock::now()), -1, iter);
                print_rank_progress(mpi.rank, "run_one_step_begin", elapsed_ms(app_begin, Clock::now()), -1, iter);
            }
            const fuxi_nova::RunSummary summary = model.run_one_step(
                fuxi_nova::ConstF32NchwView{
                    dida_input.data(),
                    StaticConfig::kDidaChannels,
                    StaticConfig::kImageH,
                    StaticConfig::kImageW,
                },
                forcing,
                fuxi_nova::Timestamp{cfg.hour, cfg.doy, cfg.step},
                fuxi_nova::F32NchwView{
                    dida_output.data(),
                    StaticConfig::kDidaChannels,
                    StaticConfig::kImageH,
                    StaticConfig::kImageW,
                });
            last_wall = summary.wall_ms;
            if (measured) {
                measured_sum += summary.wall_ms;
            }
            if (cfg.progress) {
                print_rank_progress(mpi.rank, "run_one_step_done", elapsed_ms(app_begin, Clock::now()), -1, iter);
            }
            if (cfg.memory_report) {
                std::ostringstream label;
                label << "after_iter_" << iter;
                print_process_memory_status(mpi.rank, label.str().c_str());
            }
            std::cout << "rank=" << mpi.rank
                      << " iter=" << iter
                      << " measured=" << (measured ? "yes" : "no")
                      << " wall_ms=" << std::fixed << std::setprecision(6)
                      << summary.wall_ms
                      << " block_chain_ms=" << runtime.last_timings.block_chain.total_ms
                      << " attention_weight_stage_ms="
                      << runtime.last_timings.block_chain.attention_weight_stage_ms
                      << " ffn_weight_stage_ms="
                      << runtime.last_timings.block_chain.ffn_weight_stage_ms
                      << " ffn_weight_prefetch_submit_ms="
                      << runtime.last_timings.block_chain.ffn_weight_prefetch_submit_ms
                      << " ffn_weight_prefetch_wait_ms="
                      << runtime.last_timings.block_chain.ffn_weight_prefetch_wait_ms
                      << " ffn_weight_prefetch_sync_copy_ms="
                      << runtime.last_timings.block_chain.ffn_weight_prefetch_sync_copy_ms
                      << " ffn_weight_prefetch_async_copy_ms="
                      << runtime.last_timings.block_chain.ffn_weight_prefetch_async_copy_ms
                      << " final_ms=" << runtime.last_timings.final_adaln.total_ms
                      << "\n";
            if (cfg.block_summary) {
                print_block_timing_summary(
                    mpi.rank,
                    iter,
                    workspace.block_timings.data(),
                    StaticConfig::kBlocks);
                print_attention_timing_summary(
                    mpi.rank,
                    iter,
                    workspace.block_timings.data(),
                    StaticConfig::kBlocks,
                    cfg.attention_weight_stage);
                print_attention_core_timing_summary(
                    mpi.rank,
                    iter,
                    workspace.block_timings.data(),
                    StaticConfig::kBlocks);
                print_ffn_timing_summary(
                    mpi.rank,
                    iter,
                    workspace.block_timings.data(),
                    StaticConfig::kBlocks,
                    effective_ffn_tiled,
                    effective_ffn_tiled ? cfg.ffn_tile_rows : 0,
                    effective_ffn_tiled ? cfg.ffn_w2_tile_rows : 0,
                    cfg.ffn_fused,
                    cfg.ffn_fused_k_tile,
                    cfg.ffn_gate_pack,
                    cfg.ffn_gate_impl,
                    cfg.ffn_weight_stage,
                    cfg.ffn_weight_prefetch,
                    cfg.ffn_weight_prefetch_async);
            }
            if (cfg.patch_embed_detail) {
                print_patch_embed_timing_summary(
                    mpi.rank,
                    iter,
                    runtime.last_timings,
                    patch_k,
                    const_k,
                    cfg.m_block,
                    cfg.patch_gemm_kblocked,
                    cfg.patch_gemm_k_tile,
                    cfg.patch_im2col_pack_fusion,
                    cfg.patch_im2col_pack_group_blocks);
            }
            if (cfg.block_detail) {
                print_block_timing_detail(
                    mpi.rank,
                    iter,
                    workspace.block_timings.data(),
                    StaticConfig::kBlocks);
            }
            if (cfg.progress) {
                print_rank_progress(mpi.rank, "before_post_barrier", elapsed_ms(app_begin, Clock::now()), -1, iter);
            }
            mpi.post_iteration_barrier();
            if (cfg.progress) {
                print_rank_progress(mpi.rank, "after_post_barrier", elapsed_ms(app_begin, Clock::now()), -1, iter);
            }
        }

        const double avg_wall = measured_sum / static_cast<double>(cfg.repeat);
        const double global_min = mpi.reduce_min(avg_wall);
        const double global_max = mpi.reduce_max(avg_wall);
        const double global_sum = mpi.reduce_sum(avg_wall);
        if (mpi.rank == 0) {
            std::cout << "static_input_weight_load_ms=" << std::fixed << std::setprecision(3)
                      << static_load_ms << "\n";
            std::cout << "one_step_wall_avg_ms rank_avg=" << global_sum / static_cast<double>(mpi.size)
                      << " rank_min=" << global_min
                      << " rank_max=" << global_max << "\n";
        }

        const std::size_t nonfinite = count_nonfinite(dida_output);
        const double checksum = sparse_checksum(dida_output);
        std::cout << "rank=" << mpi.rank
                  << " nonfinite_dida_output=" << nonfinite
                  << " checksum_dida_output=" << std::fixed << std::setprecision(6)
                  << checksum
                  << " last_wall_ms=" << last_wall << "\n";
        if (team.thread_timing_enabled()) {
            std::cout << "rank=" << mpi.rank << " " << team.thread_timing_summary_string() << "\n";
        }

        const bool should_check_reference =
            cfg.check_reference &&
            is_enabled_path(cfg.reference_output_path) &&
            (cfg.check_all_ranks || mpi.rank == 0);
        if (should_check_reference) {
            if (cfg.progress) {
                print_rank_progress(mpi.rank, "final_reference_check_begin", elapsed_ms(app_begin, Clock::now()));
            }
            const FinalOutputCheckStats check = compare_output_with_reference_streaming(
                cfg.reference_output_path,
                dida_output);
            print_final_output_check(mpi.rank, cfg.reference_output_path, check);
            if (cfg.progress) {
                print_rank_progress(mpi.rank, "final_reference_check_done", elapsed_ms(app_begin, Clock::now()));
            }
            if (cfg.memory_report) {
                print_process_memory_status(mpi.rank, "after_reference_check");
            }
        }

        if (cfg.dump_output) {
            const std::filesystem::path out_path = rank_output_path(cfg.output_path, mpi.rank, mpi.size);
            write_binary_exact(out_path, dida_output.data(), dida_output.size());
            std::cout << "rank=" << mpi.rank << " output_dump=" << out_path << "\n";
        }
        if (cfg.memory_report) {
            print_process_memory_status(mpi.rank, "before_exit");
        }
        return 0;
#endif
    } catch (const std::exception& ex) {
        std::cerr << "rank=" << mpi.rank << " FuxiNova one-step failed: " << ex.what() << "\n";
        return 1;
    }
}
