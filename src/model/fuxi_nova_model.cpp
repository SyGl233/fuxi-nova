#include "fuxi_nova/model.h"

#include "fuxi_nova/channel_mapping.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace fuxi_nova {
namespace {

constexpr int kFuxiChannels = StaticConfig::kInputChannels;

std::size_t plane_size(int height, int width) {
    return static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
}

void require_shape(bool ok, const char* name) {
    if (!ok) {
        throw std::invalid_argument(std::string(name) + " has invalid shape or null data");
    }
}

}  // namespace

std::size_t F32NchwView::elements() const {
    if (channels <= 0 || height <= 0 || width <= 0) {
        return 0;
    }
    return static_cast<std::size_t>(channels) * plane_size(height, width);
}

std::size_t F32NchwView::bytes() const {
    return elements() * sizeof(float);
}

bool F32NchwView::matches(int expected_channels) const {
    return data != nullptr &&
           channels == expected_channels &&
           height == StaticConfig::kImageH &&
           width == StaticConfig::kImageW;
}

float* F32NchwView::channel(int c) const {
    if (data == nullptr || c < 0 || c >= channels) {
        throw std::out_of_range("F32NchwView channel out of range");
    }
    return data + static_cast<std::size_t>(c) * plane_size(height, width);
}

std::size_t ConstF32NchwView::elements() const {
    if (channels <= 0 || height <= 0 || width <= 0) {
        return 0;
    }
    return static_cast<std::size_t>(channels) * plane_size(height, width);
}

std::size_t ConstF32NchwView::bytes() const {
    return elements() * sizeof(float);
}

bool ConstF32NchwView::matches(int expected_channels) const {
    return data != nullptr &&
           channels == expected_channels &&
           height == StaticConfig::kImageH &&
           width == StaticConfig::kImageW;
}

const float* ConstF32NchwView::channel(int c) const {
    if (data == nullptr || c < 0 || c >= channels) {
        throw std::out_of_range("ConstF32NchwView channel out of range");
    }
    return data + static_cast<std::size_t>(c) * plane_size(height, width);
}

bool ForcingState::valid() const {
    return tensor.matches(kChannels);
}

float* ForcingState::sst() {
    return tensor.channel(kSstIndex);
}

float* ForcingState::tcw() {
    return tensor.channel(kTcwIndex);
}

const float* ForcingState::sst() const {
    return tensor.channel(kSstIndex);
}

const float* ForcingState::tcw() const {
    return tensor.channel(kTcwIndex);
}

void validate_dida_input(ConstF32NchwView input) {
    require_shape(input.matches(StaticConfig::kDidaChannels), "DIDA input");
}

void validate_dida_output(F32NchwView output) {
    require_shape(output.matches(StaticConfig::kDidaChannels), "DIDA output");
}

void validate_forcing_state(const ForcingState& forcing) {
    require_shape(forcing.valid(), "Forcing state");
}

void update_forcing_from_fuxi85_output(ConstF32NchwView fuxi85_output, ForcingState& forcing) {
    require_shape(fuxi85_output.matches(kFuxiChannels), "Fuxi85 output");
    validate_forcing_state(forcing);

    const std::size_t plane = plane_size(StaticConfig::kImageH, StaticConfig::kImageW);

    // FuxiCpp/Python 语义：sst 的 rollout=false，因此这里默认不覆盖。
    // 如果未来业务显式打开 rollout_sst，也可以复用同一条更新逻辑。
    if (forcing.rollout_sst) {
        std::copy_n(fuxi85_output.channel(ChannelMapping::kFuxiSst), plane, forcing.sst());
    }
    if (forcing.rollout_tcw) {
        std::copy_n(fuxi85_output.channel(ChannelMapping::kFuxiTcw), plane, forcing.tcw());
    }
}

std::array<FullFlowStage, kFullFlowStageCount> full_flow_stage_order() {
    return {
        FullFlowStage::TimestepEmbed,
        FullFlowStage::BlockAdalnModulation,
        FullFlowStage::DidaDirectPatchEmbed,
        FullFlowStage::ConstEmbed,
        FullFlowStage::H0PlusConst,
        FullFlowStage::TokenToWindow,
        FullFlowStage::SwinBlocks,
        FullFlowStage::WindowToToken,
        FullFlowStage::FinalAdalnResidual,
        FullFlowStage::DidaDirectDeconv,
        FullFlowStage::ForcingUpdate,
    };
}

const char* full_flow_stage_name(FullFlowStage stage) {
    switch (stage) {
        case FullFlowStage::TimestepEmbed:
            return "timestep_embed";
        case FullFlowStage::BlockAdalnModulation:
            return "block_adaln_modulation";
        case FullFlowStage::DidaDirectPatchEmbed:
            return "dida_direct_patch_embed";
        case FullFlowStage::ConstEmbed:
            return "const_embed";
        case FullFlowStage::H0PlusConst:
            return "h0_plus_const";
        case FullFlowStage::TokenToWindow:
            return "token_to_window";
        case FullFlowStage::SwinBlocks:
            return "swin_blocks";
        case FullFlowStage::WindowToToken:
            return "window_to_token";
        case FullFlowStage::FinalAdalnResidual:
            return "final_adaln_residual";
        case FullFlowStage::DidaDirectDeconv:
            return "dida_direct_deconv";
        case FullFlowStage::ForcingUpdate:
            return "forcing_update";
    }
    return "unknown";
}

void FuxiNovaModel::init(ModelAssets assets, RunOptions options) {
    if (options.threads <= 0) {
        throw std::invalid_argument("RunOptions::threads must be positive");
    }
    if (options.m_block <= 0) {
        throw std::invalid_argument("RunOptions::m_block must be positive");
    }
    assets_ = std::move(assets);
    options_ = std::move(options);
    runtime_ = nullptr;
    executor_ = nullptr;
    initialized_ = true;
}

void FuxiNovaModel::bind_runtime(void* runtime, RunOneStepExecutor executor) {
    if (runtime == nullptr || executor == nullptr) {
        throw std::invalid_argument("FuxiNovaModel runtime binding requires non-null runtime and executor");
    }
    runtime_ = runtime;
    executor_ = executor;
}

RunSummary FuxiNovaModel::run_one_step(
    ConstF32NchwView dida_input,
    ForcingState& forcing,
    Timestamp timestamp,
    F32NchwView dida_output) {
    if (!initialized_) {
        throw std::logic_error("FuxiNovaModel::init must be called before run_one_step");
    }

    validate_dida_input(dida_input);
    validate_dida_output(dida_output);
    validate_forcing_state(forcing);

    const auto start = std::chrono::steady_clock::now();
    RunSummary summary;

    if (!options_.validate_only) {
        if (runtime_ == nullptr || executor_ == nullptr) {
            throw std::logic_error(
                "FuxiNovaModel::run_one_step requires a bound production runtime. "
                "Use model::sme::bind_decoder_one_step_sme_runtime() for the current SME path.");
        }
        summary = executor_(runtime_, options_, dida_input, forcing, timestamp, dida_output);
    }

    if (summary.wall_ms == 0.0) {
        const auto end = std::chrono::steady_clock::now();
        summary.wall_ms = std::chrono::duration<double, std::milli>(end - start).count();
    }
    return summary;
}

}  // namespace fuxi_nova
