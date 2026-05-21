#pragma once

#include "fuxi_nova/static_config.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace fuxi_nova {

// FuxiNova 当前只面向固定 9km 单步推理。这里的 view 不拥有内存，
// 只描述调用方传入的连续 NCHW float32 tensor。
struct F32NchwView {
    float* data = nullptr;
    int channels = 0;
    int height = 0;
    int width = 0;

    std::size_t elements() const;
    std::size_t bytes() const;
    bool matches(int expected_channels) const;
    float* channel(int c) const;
};

// 只读输入使用单独类型，避免生产接口中误写外部 DIDA 输入。
struct ConstF32NchwView {
    const float* data = nullptr;
    int channels = 0;
    int height = 0;
    int width = 0;

    std::size_t elements() const;
    std::size_t bytes() const;
    bool matches(int expected_channels) const;
    const float* channel(int c) const;
};

// FuXi 的 forcing 不是只读常量。Python/FuxiCpp 中 forcing_var={sst,tcw}，
// rollout={false,true}：sst 作为外部给定场进入下一步，tcw 会在每一步
// degenerate_output 后被模型输出覆盖，再供下一步 generate_input 使用。
struct ForcingState {
    static constexpr int kChannels = 2;
    static constexpr int kSstIndex = 0;
    static constexpr int kTcwIndex = 1;

    F32NchwView tensor;
    bool rollout_sst = false;
    bool rollout_tcw = true;

    bool valid() const;
    float* sst();
    float* tcw();
    const float* sst() const;
    const float* tcw() const;
};

struct Timestamp {
    // 与现有 Stage10-C 参数保持一致：hour/doy/step 已经是模型使用的
    // 连续数值，不在生产 hot path 中解析字符串时间。
    float hour = 0.0f;
    float doy = 0.0f;
    float step = 0.0f;
};

struct ModelAssets {
    std::filesystem::path weight_root = ".";
    std::filesystem::path model_buffer_root = "model_buffers";
};

struct RunOptions {
    int threads = 36;
    int m_block = 64;
    std::string postprocess = "scalar";

    // Phase 1 先建立生产接口和状态契约。热路径拆出前，validate_only
    // 可用于本地/目标机检查输入、forcing、oracle 路径等生产运行前置条件。
    bool validate_only = false;

    // 多步 rollout 时必须更新 forcing.tcw。单步性能 bench 可关闭该项，
    // 但生产默认应该开启。
    bool update_forcing_after_run = true;

    // Stage10-C 的目标机 dump 是只读 oracle，不能被生产运行覆盖。
    // 默认路径对应用户当前保留的目标机文件。
    std::filesystem::path stage10c_oracle_output =
        "dump/stage10_c/nova_dida_output_f32_DidaNCHW_1x70x1801x3600.bin";
    bool protect_stage10c_oracle = true;
};

struct RunSummary {
    bool executed_model = false;
    bool forcing_updated = false;
    double wall_ms = 0.0;
};

using RunOneStepExecutor = RunSummary (*)(
    void* runtime,
    const RunOptions& options,
    ConstF32NchwView dida_input,
    ForcingState& forcing,
    Timestamp timestamp,
    F32NchwView dida_output);

enum class FullFlowStage {
    TimestepEmbed,
    BlockAdalnModulation,
    DidaDirectPatchEmbed,
    ConstEmbed,
    H0PlusConst,
    TokenToWindow,
    SwinBlocks,
    WindowToToken,
    FinalAdalnResidual,
    DidaDirectDeconv,
    ForcingUpdate,
};

constexpr int kFullFlowStageCount = 11;

// 生产版 run_one_step 的固定数据流骨架。这里先把 stage 顺序显式写入
// model 层，后续把 bench 中剩余 block chain 迁入时按该顺序串接。
std::array<FullFlowStage, kFullFlowStageCount> full_flow_stage_order();
const char* full_flow_stage_name(FullFlowStage stage);

class FuxiNovaModel {
public:
    FuxiNovaModel() = default;

    void init(ModelAssets assets, RunOptions options = {});
    void bind_runtime(void* runtime, RunOneStepExecutor executor);

    // forcing 使用非常量引用：生产语义需要允许 run_one_step 在输出阶段
    // 更新 rollout forcing，例如 tcw。dida_input 可以只读，dida_output 由
    // 调用方提供并接收 DIDA70 float32 输出。
    RunSummary run_one_step(
        ConstF32NchwView dida_input,
        ForcingState& forcing,
        Timestamp timestamp,
        F32NchwView dida_output);

    const ModelAssets& assets() const noexcept { return assets_; }
    const RunOptions& options() const noexcept { return options_; }
    bool initialized() const noexcept { return initialized_; }

private:
    ModelAssets assets_;
    RunOptions options_;
    void* runtime_ = nullptr;
    RunOneStepExecutor executor_ = nullptr;
    bool initialized_ = false;
};

void validate_dida_input(ConstF32NchwView input);
void validate_dida_output(F32NchwView output);
void validate_forcing_state(const ForcingState& forcing);

// 从完整 Fuxi85 output 更新 forcing。Stage10-C DIDA-direct 当前只输出 DIDA70，
// 因此未来多步生产路径必须额外保留或计算 Fuxi85::tcw，不能只依赖 DIDA70。
void update_forcing_from_fuxi85_output(ConstF32NchwView fuxi85_output, ForcingState& forcing);

}  // namespace fuxi_nova
