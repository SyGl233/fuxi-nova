#pragma once

#include <cstddef>
#include <cstdint>

namespace fuxi_nova {

struct StaticConfig {
    static constexpr int kBatch = 1;
    static constexpr int kSteps = 1;
    static constexpr int kInputChannels = 85;
    static constexpr int kOutputChannels = 85;
    static constexpr int kDidaChannels = 70;
    static constexpr int kConstChannels = 6;
    static constexpr int kImageH = 1801;
    static constexpr int kImageW = 3600;
    static constexpr int kPatch = 9;
    static constexpr int kGridH = 200;
    static constexpr int kGridW = 400;
    static constexpr int kTokens = kGridH * kGridW;
    static constexpr int kHidden = 1536;
    static constexpr int kFfnHidden = 4096;
    static constexpr int kHeads = 24;
    static constexpr int kHeadDim = kHidden / kHeads;
    static constexpr int kWindowH = 25;
    static constexpr int kWindowW = 25;
    static constexpr int kWindowTokens = kWindowH * kWindowW;
    static constexpr int kWindowTokensPadded = 640;
    static constexpr int kWindowGridH = kGridH / kWindowH;
    static constexpr int kWindowGridW = kGridW / kWindowW;
    static constexpr int kWindows = kWindowGridH * kWindowGridW;
    static constexpr int kAttnTile = 128;
    static constexpr int kBlocks = 30;
    static constexpr int kUpperChannels = 65;
    static constexpr int kLowerChannels = 20;
    static constexpr int kDeconvKernel = 12;
    static constexpr int kDeconvPad = 1;
    static constexpr int kDeconvStride = 9;
};

static_assert(StaticConfig::kHidden == StaticConfig::kHeads * StaticConfig::kHeadDim);
static_assert(StaticConfig::kTokens == StaticConfig::kWindows * StaticConfig::kWindowTokens);
static_assert(StaticConfig::kWindowTokensPadded >= StaticConfig::kWindowTokens);
static_assert(StaticConfig::kWindowTokensPadded % StaticConfig::kAttnTile == 0);
static_assert(StaticConfig::kBlocks == 30);

constexpr std::size_t mib(std::size_t bytes) {
    return bytes / (1024ULL * 1024ULL);
}

constexpr std::size_t bytes_input70_f32() {
    return static_cast<std::size_t>(StaticConfig::kDidaChannels) *
           StaticConfig::kImageH * StaticConfig::kImageW * sizeof(float);
}

constexpr std::size_t bytes_hidden_bf16() {
    return static_cast<std::size_t>(StaticConfig::kWindows) *
           StaticConfig::kWindowTokens * StaticConfig::kHidden * sizeof(std::uint16_t);
}

constexpr std::size_t bytes_attention_qkv_bf16(bool padded = true) {
    return static_cast<std::size_t>(StaticConfig::kWindows) *
           StaticConfig::kHeads *
           (padded ? StaticConfig::kWindowTokensPadded : StaticConfig::kWindowTokens) *
           StaticConfig::kHeadDim * sizeof(std::uint16_t);
}

constexpr std::size_t bytes_ffn_intermediate_bf16() {
    return static_cast<std::size_t>(StaticConfig::kWindows) *
           StaticConfig::kWindowTokens * StaticConfig::kFfnHidden * sizeof(std::uint16_t);
}

}  // namespace fuxi_nova
