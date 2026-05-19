#include "fuxi_nova/dida_io.h"

#include "fuxi_nova/channel_mapping.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace fuxi_nova {
namespace {

std::size_t fixed_plane_size() {
    return static_cast<std::size_t>(StaticConfig::kImageH) *
           static_cast<std::size_t>(StaticConfig::kImageW);
}

void validate_pixel(std::size_t pixel) {
    if (pixel >= fixed_plane_size()) {
        throw std::out_of_range("pixel index out of range for fixed 9km image");
    }
}

float clamp_tp_log(float value) {
    value = std::max(value, 0.0f);
    value = std::log1p(value);
    return std::max(0.0f, std::min(7.0f, value));
}

}  // namespace

void validate_model_buffers(const ModelBufferViews& buffers) {
    if (buffers.mean85 == nullptr) {
        throw std::invalid_argument("ModelBufferViews::mean85 is null");
    }
    if (buffers.std85 == nullptr) {
        throw std::invalid_argument("ModelBufferViews::std85 is null");
    }
    if (buffers.channel_mask85 == nullptr) {
        throw std::invalid_argument("ModelBufferViews::channel_mask85 is null");
    }
}

float dida_direct_normalized_reset_value(
    int fuxi_channel,
    std::size_t pixel,
    ConstF32NchwView dida_input,
    const ForcingState& forcing,
    const ModelBufferViews& buffers) {
    validate_dida_input(dida_input);
    validate_forcing_state(forcing);
    validate_model_buffers(buffers);
    validate_pixel(pixel);

    if (fuxi_channel < 0 || fuxi_channel >= StaticConfig::kInputChannels) {
        throw std::out_of_range("fuxi channel out of range");
    }

    if (is_fuxi_zero_channel(fuxi_channel)) {
        return 0.0f;
    }

    float value = 0.0f;
    const int dida_channel = fuxi_to_dida_channel(fuxi_channel);
    if (dida_channel >= 0) {
        value = dida_input.channel(dida_channel)[pixel];
        if (is_fuxi_q_channel(fuxi_channel)) {
            value *= 1000.0f;
        }
    } else if (fuxi_channel == ChannelMapping::kFuxiSst) {
        value = forcing.sst()[pixel];
    } else if (fuxi_channel == ChannelMapping::kFuxiTcw) {
        value = forcing.tcw()[pixel];
    } else if (fuxi_channel == ChannelMapping::kFuxiWs10m) {
        const float u10m = dida_input.channel(ChannelMapping::kDidaU10m)[pixel];
        const float v10m = dida_input.channel(ChannelMapping::kDidaV10m)[pixel];
        value = std::sqrt(u10m * u10m + v10m * v10m);
    }

    if (fuxi_channel == ChannelMapping::kFuxiTp) {
        value = clamp_tp_log(value);
    }

    const float mean = buffers.mean85[static_cast<std::size_t>(fuxi_channel)];
    const float stddev = buffers.std85[static_cast<std::size_t>(fuxi_channel)];
    value = (value - mean) / stddev;

    const std::size_t mask_index =
        static_cast<std::size_t>(fuxi_channel) * fixed_plane_size() + pixel;
    return buffers.channel_mask85[mask_index] == 0 ? 0.0f : value;
}

void materialize_reset_fuxi85_for_debug(
    ConstF32NchwView dida_input,
    const ForcingState& forcing,
    const ModelBufferViews& buffers,
    F32NchwView fuxi85_output) {
    validate_dida_input(dida_input);
    validate_forcing_state(forcing);
    validate_model_buffers(buffers);
    if (!fuxi85_output.matches(StaticConfig::kInputChannels)) {
        throw std::invalid_argument("Fuxi85 debug output has invalid shape");
    }

    const std::size_t plane = fixed_plane_size();
    for (int fc = 0; fc < StaticConfig::kInputChannels; ++fc) {
        float* dst = fuxi85_output.channel(fc);
        for (std::size_t pixel = 0; pixel < plane; ++pixel) {
            dst[pixel] = dida_direct_normalized_reset_value(
                fc,
                pixel,
                dida_input,
                forcing,
                buffers);
        }
    }
}

}  // namespace fuxi_nova
