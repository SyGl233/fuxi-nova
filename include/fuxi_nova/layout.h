#pragma once

#include "fuxi_nova/dtype.h"

#include <array>
#include <cstdint>
#include <string_view>

namespace fuxi_nova {

enum class MemoryTier {
    DDR,
    HBM,
};

enum class Layout {
    Unknown,
    InputNCHW,
    HiddenTokenMajor,
    HiddenGridNHWC,
    HiddenWindowMajor,
    QkvSimpleWindowHead,
    QPackedAttention,
    KPackedAttention,
    VPackedAttention,
    OPackedAttention,
    SmeA2Way,
    SmeB2Way,
    FfnIntermediate,
    BlockMajorMask,
    OutputNCHW,
    Vector,
};

enum class BufferId {
    Input85,
    Output85,
    Output70,
    HiddenPing,
    HiddenPong,
    H0Skip,
    Embed,
    ConstEmbed,
    QkvWorkspace,
    AttentionQ,
    AttentionK,
    AttentionV,
    AttentionO,
    AttentionScratch,
    FfnW1,
    FfnW3,
    FfnScratch,
    DeconvScratch,
    DumpScratch,
    SmallScratch,
};

struct TensorView {
    void* data = nullptr;
    DType dtype = DType::BF16;
    Layout layout = Layout::Unknown;
    MemoryTier tier = MemoryTier::DDR;
    std::array<std::int64_t, 6> shape{};
    std::array<std::int64_t, 6> stride{};
    int rank = 0;
};

constexpr std::string_view to_string(MemoryTier tier) {
    switch (tier) {
        case MemoryTier::DDR:
            return "DDR";
        case MemoryTier::HBM:
            return "HBM";
    }
    return "UnknownTier";
}

constexpr std::string_view to_string(Layout layout) {
    switch (layout) {
        case Layout::Unknown:
            return "Unknown";
        case Layout::InputNCHW:
            return "InputNCHW";
        case Layout::HiddenTokenMajor:
            return "HiddenTokenMajor";
        case Layout::HiddenGridNHWC:
            return "HiddenGridNHWC";
        case Layout::HiddenWindowMajor:
            return "HiddenWindowMajor";
        case Layout::QkvSimpleWindowHead:
            return "QkvSimpleWindowHead";
        case Layout::QPackedAttention:
            return "QPackedAttention";
        case Layout::KPackedAttention:
            return "KPackedAttention";
        case Layout::VPackedAttention:
            return "VPackedAttention";
        case Layout::OPackedAttention:
            return "OPackedAttention";
        case Layout::SmeA2Way:
            return "SmeA2Way";
        case Layout::SmeB2Way:
            return "SmeB2Way";
        case Layout::FfnIntermediate:
            return "FfnIntermediate";
        case Layout::BlockMajorMask:
            return "BlockMajorMask";
        case Layout::OutputNCHW:
            return "OutputNCHW";
        case Layout::Vector:
            return "Vector";
    }
    return "Unknown";
}

constexpr std::string_view to_string(BufferId id) {
    switch (id) {
        case BufferId::Input85:
            return "Input85";
        case BufferId::Output85:
            return "Output85";
        case BufferId::Output70:
            return "Output70";
        case BufferId::HiddenPing:
            return "HiddenPing";
        case BufferId::HiddenPong:
            return "HiddenPong";
        case BufferId::H0Skip:
            return "H0Skip";
        case BufferId::Embed:
            return "Embed";
        case BufferId::ConstEmbed:
            return "ConstEmbed";
        case BufferId::QkvWorkspace:
            return "QkvWorkspace";
        case BufferId::AttentionQ:
            return "AttentionQ";
        case BufferId::AttentionK:
            return "AttentionK";
        case BufferId::AttentionV:
            return "AttentionV";
        case BufferId::AttentionO:
            return "AttentionO";
        case BufferId::AttentionScratch:
            return "AttentionScratch";
        case BufferId::FfnW1:
            return "FfnW1";
        case BufferId::FfnW3:
            return "FfnW3";
        case BufferId::FfnScratch:
            return "FfnScratch";
        case BufferId::DeconvScratch:
            return "DeconvScratch";
        case BufferId::DumpScratch:
            return "DumpScratch";
        case BufferId::SmallScratch:
            return "SmallScratch";
    }
    return "UnknownBuffer";
}

}  // namespace fuxi_nova

