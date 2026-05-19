#include "fuxi_nova/deconv.h"

#include "fuxi_nova/channel_mapping.h"
#include "fuxi_nova/dtype.h"
#include "fuxi_nova/static_config.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace fuxi_nova {
namespace {

constexpr int kKernel = StaticConfig::kDeconvKernel;
constexpr int kPad = StaticConfig::kDeconvPad;
constexpr int kStride = StaticConfig::kDeconvStride;

std::size_t plane_size() {
    return static_cast<std::size_t>(StaticConfig::kImageH) *
           static_cast<std::size_t>(StaticConfig::kImageW);
}

void validate_channel_range(int begin, int end, int channels) {
    if (begin < 0 || end < begin || end > channels) {
        throw std::out_of_range("deconv channel range is invalid");
    }
}

void validate_head_args(const DeconvHeadScatterArgs& args) {
    if (args.gemm == nullptr || args.bias == nullptr || args.output_fuxi85 == nullptr) {
        throw std::invalid_argument("DeconvHeadScatterArgs contains null buffer");
    }
    if (args.out_channels <= 0) {
        throw std::invalid_argument("deconv out_channels must be positive");
    }
    if (args.channel_offset < 0 ||
        args.channel_offset + args.out_channels > StaticConfig::kOutputChannels) {
        throw std::invalid_argument("deconv head channel range exceeds Fuxi85 output");
    }
}

void validate_dida_args(const DeconvDidaScatterArgs& args) {
    if (args.gemm == nullptr || args.bias == nullptr ||
        args.selected_local_channels == nullptr || args.dida_channels == nullptr ||
        args.mean85 == nullptr || args.std85 == nullptr || args.output_dida70 == nullptr) {
        throw std::invalid_argument("DeconvDidaScatterArgs contains null buffer");
    }
    if (args.selected_count <= 0) {
        throw std::invalid_argument("deconv selected_count must be positive");
    }
    if (args.fuxi_channel_offset < 0 ||
        args.fuxi_channel_offset >= StaticConfig::kOutputChannels) {
        throw std::invalid_argument("deconv fuxi_channel_offset is invalid");
    }
}

}  // namespace

void scatter_deconv_head_range(
    const DeconvHeadScatterArgs& args,
    int channel_begin,
    int channel_end) {
    validate_head_args(args);
    validate_channel_range(channel_begin, channel_end, args.out_channels);

    const int cols = args.out_channels * kKernel * kKernel;
    const std::size_t plane = plane_size();
    for (int oc = channel_begin; oc < channel_end; ++oc) {
        float* out_plane = args.output_fuxi85 +
                           static_cast<std::size_t>(args.channel_offset + oc) * plane;
        std::fill(
            out_plane,
            out_plane + plane,
            bf16_to_f32(args.bias[static_cast<std::size_t>(oc)]));

        for (int ih = 0; ih < StaticConfig::kGridH; ++ih) {
            for (int iw = 0; iw < StaticConfig::kGridW; ++iw) {
                const int token = ih * StaticConfig::kGridW + iw;
                const std::uint16_t* row =
                    args.gemm + static_cast<std::size_t>(token) * cols;
                for (int kh = 0; kh < kKernel; ++kh) {
                    const int oh = ih * kStride - kPad + kh;
                    if (oh < 0 || oh >= StaticConfig::kImageH) {
                        continue;
                    }
                    for (int kw = 0; kw < kKernel; ++kw) {
                        const int ow = iw * kStride - kPad + kw;
                        if (ow < 0 || ow >= StaticConfig::kImageW) {
                            continue;
                        }
                        const int col = (oc * kKernel + kh) * kKernel + kw;
                        out_plane[static_cast<std::size_t>(oh) * StaticConfig::kImageW + ow] +=
                            bf16_to_f32(row[col]);
                    }
                }
            }
        }
    }
}

void scatter_deconv_head(
    const DeconvHeadScatterArgs& args,
    ThreadTeam& team) {
    validate_head_args(args);
    team.run(args.out_channels, [&](int channel_begin, int channel_end) {
        scatter_deconv_head_range(args, channel_begin, channel_end);
    });
}

void scatter_deconv_subset_to_dida_range(
    const DeconvDidaScatterArgs& args,
    int selected_begin,
    int selected_end) {
    validate_dida_args(args);
    validate_channel_range(selected_begin, selected_end, args.selected_count);

    const int cols = args.selected_count * kKernel * kKernel;
    const std::size_t plane = plane_size();
    for (int s = selected_begin; s < selected_end; ++s) {
        const int local_channel = args.selected_local_channels[static_cast<std::size_t>(s)];
        const int fuxi_channel = args.fuxi_channel_offset + local_channel;
        const int dida_channel = args.dida_channels[static_cast<std::size_t>(s)];
        if (local_channel < 0 || fuxi_channel < 0 ||
            fuxi_channel >= StaticConfig::kOutputChannels ||
            dida_channel < 0 || dida_channel >= StaticConfig::kDidaChannels) {
            throw std::out_of_range("deconv DIDA channel mapping is invalid");
        }

        float* out_plane =
            args.output_dida70 + static_cast<std::size_t>(dida_channel) * plane;
        std::fill(
            out_plane,
            out_plane + plane,
            bf16_to_f32(args.bias[static_cast<std::size_t>(local_channel)]));

        for (int ih = 0; ih < StaticConfig::kGridH; ++ih) {
            for (int iw = 0; iw < StaticConfig::kGridW; ++iw) {
                const int token = ih * StaticConfig::kGridW + iw;
                const std::uint16_t* row =
                    args.gemm + static_cast<std::size_t>(token) * cols;
                for (int kh = 0; kh < kKernel; ++kh) {
                    const int oh = ih * kStride - kPad + kh;
                    if (oh < 0 || oh >= StaticConfig::kImageH) {
                        continue;
                    }
                    for (int kw = 0; kw < kKernel; ++kw) {
                        const int ow = iw * kStride - kPad + kw;
                        if (ow < 0 || ow >= StaticConfig::kImageW) {
                            continue;
                        }
                        const int col = (s * kKernel + kh) * kKernel + kw;
                        out_plane[static_cast<std::size_t>(oh) * StaticConfig::kImageW + ow] +=
                            bf16_to_f32(row[col]);
                    }
                }
            }
        }

        const float mean = args.mean85[static_cast<std::size_t>(fuxi_channel)];
        const float stddev = args.std85[static_cast<std::size_t>(fuxi_channel)];
        const float out_scale = is_dida_q_channel(dida_channel) ? 0.001f : 1.0f;
        for (std::size_t i = 0; i < plane; ++i) {
            out_plane[i] = (out_plane[i] * stddev + mean) * out_scale;
        }
    }
}

void scatter_deconv_subset_to_dida(
    const DeconvDidaScatterArgs& args,
    ThreadTeam& team) {
    validate_dida_args(args);
    team.run(args.selected_count, [&](int selected_begin, int selected_end) {
        scatter_deconv_subset_to_dida_range(args, selected_begin, selected_end);
    });
}

}  // namespace fuxi_nova
