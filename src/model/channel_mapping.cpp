#include "fuxi_nova/channel_mapping.h"

#include <array>

namespace fuxi_nova {
namespace {

constexpr std::array<std::string_view, StaticConfig::kInputChannels> kFuxiNames = {
    "z50", "z100", "z150", "z200", "z250", "z300", "z400", "z500", "z600", "z700", "z850", "z925", "z1000",
    "t50", "t100", "t150", "t200", "t250", "t300", "t400", "t500", "t600", "t700", "t850", "t925", "t1000",
    "u50", "u100", "u150", "u200", "u250", "u300", "u400", "u500", "u600", "u700", "u850", "u925", "u1000",
    "v50", "v100", "v150", "v200", "v250", "v300", "v400", "v500", "v600", "v700", "v850", "v925", "v1000",
    "q50", "q100", "q150", "q200", "q250", "q300", "q400", "q500", "q600", "q700", "q850", "q925", "q1000",
    "msl", "t2m", "d2m", "sst", "ws10m", "ws100m", "u10m", "v10m", "u100m", "v100m",
    "lcc", "mcc", "hcc", "tcc", "ssr", "ssrd", "fdir", "ttr", "tcw", "tp",
};

constexpr std::array<std::string_view, StaticConfig::kDidaChannels> kDidaNames = {
    "u10m", "v10m", "t2m", "msl", "d2m",
    "z50", "z100", "z150", "z200", "z250", "z300", "z400", "z500", "z600", "z700", "z850", "z925", "z1000",
    "q50", "q100", "q150", "q200", "q250", "q300", "q400", "q500", "q600", "q700", "q850", "q925", "q1000",
    "u50", "u100", "u150", "u200", "u250", "u300", "u400", "u500", "u600", "u700", "u850", "u925", "u1000",
    "v50", "v100", "v150", "v200", "v250", "v300", "v400", "v500", "v600", "v700", "v850", "v925", "v1000",
    "t50", "t100", "t150", "t200", "t250", "t300", "t400", "t500", "t600", "t700", "t850", "t925", "t1000",
};

}  // namespace

std::string_view fuxi_channel_name(int fuxi_channel) {
    if (fuxi_channel < 0 || fuxi_channel >= StaticConfig::kInputChannels) {
        return "invalid";
    }
    return kFuxiNames[static_cast<std::size_t>(fuxi_channel)];
}

std::string_view dida_channel_name(int dida_channel) {
    if (dida_channel < 0 || dida_channel >= StaticConfig::kDidaChannels) {
        return "invalid";
    }
    return kDidaNames[static_cast<std::size_t>(dida_channel)];
}

}  // namespace fuxi_nova
