#include "fuxi_nova/patch_embed.h"

#include "fuxi_nova/channel_mapping.h"
#include "fuxi_nova/dtype.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace fuxi_nova {
namespace {

constexpr int kRawK =
    StaticConfig::kInputChannels * StaticConfig::kPatch * StaticConfig::kPatch;

std::size_t fixed_plane_size() {
    return static_cast<std::size_t>(StaticConfig::kImageH) *
           static_cast<std::size_t>(StaticConfig::kImageW);
}

float normalized_reset_value_unchecked(
    int fuxi_channel,
    std::size_t pixel,
    std::size_t plane,
    ConstF32NchwView dida_input,
    const float* forcing_sst,
    const float* forcing_tcw,
    const ModelBufferViews& buffers) {
    if (is_fuxi_zero_channel(fuxi_channel)) {
        return 0.0f;
    }

    float value = 0.0f;
    const int dida_channel = fuxi_to_dida_channel(fuxi_channel);
    if (dida_channel >= 0) {
        value = dida_input.data[static_cast<std::size_t>(dida_channel) * plane + pixel];
        if (is_fuxi_q_channel(fuxi_channel)) {
            value *= 1000.0f;
        }
    } else if (fuxi_channel == ChannelMapping::kFuxiSst) {
        value = forcing_sst[pixel];
    } else if (fuxi_channel == ChannelMapping::kFuxiTcw) {
        value = forcing_tcw[pixel];
    } else if (fuxi_channel == ChannelMapping::kFuxiWs10m) {
        const float u10m = dida_input.data[
            static_cast<std::size_t>(ChannelMapping::kDidaU10m) * plane + pixel];
        const float v10m = dida_input.data[
            static_cast<std::size_t>(ChannelMapping::kDidaV10m) * plane + pixel];
        value = std::sqrt(u10m * u10m + v10m * v10m);
    }

    if (fuxi_channel == ChannelMapping::kFuxiTp) {
        value = std::max(value, 0.0f);
        value = std::log1p(value);
        value = std::max(0.0f, std::min(7.0f, value));
    }

    value = (value - buffers.mean85[static_cast<std::size_t>(fuxi_channel)]) /
            buffers.std85[static_cast<std::size_t>(fuxi_channel)];

    const std::size_t mask_index =
        static_cast<std::size_t>(fuxi_channel) * plane + pixel;
    return buffers.channel_mask85[mask_index] == 0 ? 0.0f : value;
}

void validate_token_range(int token_begin, int token_end) {
    if (token_begin < 0 || token_end < token_begin || token_end > StaticConfig::kTokens) {
        throw std::out_of_range("patch im2col token range is invalid");
    }
}

void validate_even_padded_k(PatchIm2ColShape shape) {
    if ((shape.k_padded % 2) != 0) {
        throw std::invalid_argument("patch im2col A-pack requires even k_padded");
    }
}

std::uint16_t dida_direct_patch_value_bf16_unchecked(
    int token,
    int k,
    PatchIm2ColShape shape,
    ConstF32NchwView dida_input,
    const float* forcing_sst,
    const float* forcing_tcw,
    const ModelBufferViews& buffers,
    std::size_t plane) {
    if (k >= kRawK || k >= shape.k_padded) {
        return 0;
    }

    constexpr int patch_area = StaticConfig::kPatch * StaticConfig::kPatch;
    const int fc = k / patch_area;
    const int patch_offset = k - fc * patch_area;
    const int kh = patch_offset / StaticConfig::kPatch;
    const int kw = patch_offset - kh * StaticConfig::kPatch;
    const int oh = token / StaticConfig::kGridW;
    const int ow = token - oh * StaticConfig::kGridW;
    const int ih = oh * StaticConfig::kPatch + kh;
    const int iw = ow * StaticConfig::kPatch + kw;
    const std::size_t pixel =
        static_cast<std::size_t>(ih) * StaticConfig::kImageW +
        static_cast<std::size_t>(iw);

    return f32_to_bf16(normalized_reset_value_unchecked(
        fc,
        pixel,
        plane,
        dida_input,
        forcing_sst,
        forcing_tcw,
        buffers));
}

void validate_row_range(int rows, int cols, int row_begin, int row_end) {
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("row-major bf16 tensor shape is invalid");
    }
    if (row_begin < 0 || row_end < row_begin || row_end > rows) {
        throw std::out_of_range("row-major bf16 tensor row range is invalid");
    }
}

}  // namespace

int patch_im2col_raw_k() {
    return kRawK;
}

int patch_im2col_raw_k_for_channels(int channels) {
    if (channels <= 0) {
        throw std::invalid_argument("patch im2col channels must be positive");
    }
    return channels * StaticConfig::kPatch * StaticConfig::kPatch;
}

void validate_patch_im2col_shape(PatchIm2ColShape shape) {
    if (shape.k_padded < kRawK) {
        throw std::invalid_argument("patch im2col k_padded is smaller than raw K");
    }
}

void validate_patch_im2col_shape_for_channels(int channels, PatchIm2ColShape shape) {
    const int raw_k = patch_im2col_raw_k_for_channels(channels);
    if (shape.k_padded < raw_k) {
        throw std::invalid_argument("patch im2col k_padded is smaller than channel raw K");
    }
}

void build_patch_im2col_from_nchw_bf16_range(
    ConstF32NchwView input,
    PatchIm2ColShape shape,
    int token_begin,
    int token_end,
    std::uint16_t* im2col) {
    if (input.data == nullptr) {
        throw std::invalid_argument("NCHW patch input is null");
    }
    if (input.channels <= 0 ||
        input.height != StaticConfig::kImageH ||
        input.width != StaticConfig::kImageW) {
        throw std::invalid_argument("NCHW patch input shape is invalid");
    }
    validate_patch_im2col_shape_for_channels(input.channels, shape);
    validate_token_range(token_begin, token_end);
    if (im2col == nullptr) {
        throw std::invalid_argument("NCHW patch im2col output is null");
    }

    const int raw_k = patch_im2col_raw_k_for_channels(input.channels);
    constexpr std::uint16_t zero = 0;
    for (int token = token_begin; token < token_end; ++token) {
        const int oh = token / StaticConfig::kGridW;
        const int ow = token % StaticConfig::kGridW;
        std::uint16_t* row = im2col + static_cast<std::size_t>(token) * shape.k_padded;

        for (int ic = 0; ic < input.channels; ++ic) {
            for (int kh = 0; kh < StaticConfig::kPatch; ++kh) {
                const int ih = oh * StaticConfig::kPatch + kh;
                for (int kw = 0; kw < StaticConfig::kPatch; ++kw) {
                    const int iw = ow * StaticConfig::kPatch + kw;
                    const int k =
                        (ic * StaticConfig::kPatch + kh) * StaticConfig::kPatch + kw;
                    row[k] = f32_to_bf16(input.data[
                        (static_cast<std::size_t>(ic) * StaticConfig::kImageH + ih) *
                            StaticConfig::kImageW +
                        iw]);
                }
            }
        }
        for (int k = raw_k; k < shape.k_padded; ++k) {
            row[k] = zero;
        }
    }
}

void build_patch_im2col_from_nchw_bf16(
    ConstF32NchwView input,
    PatchIm2ColShape shape,
    std::uint16_t* im2col) {
    build_patch_im2col_from_nchw_bf16_range(
        input,
        shape,
        0,
        StaticConfig::kTokens,
        im2col);
}

void build_patch_im2col_from_dida_direct_bf16_range(
    ConstF32NchwView dida_input,
    const ForcingState& forcing,
    const ModelBufferViews& buffers,
    PatchIm2ColShape shape,
    int token_begin,
    int token_end,
    std::uint16_t* im2col) {
    validate_dida_input(dida_input);
    validate_forcing_state(forcing);
    validate_model_buffers(buffers);
    validate_patch_im2col_shape(shape);
    validate_token_range(token_begin, token_end);
    if (im2col == nullptr) {
        throw std::invalid_argument("patch im2col output is null");
    }

    const float* forcing_sst = forcing.sst();
    const float* forcing_tcw = forcing.tcw();
    const std::size_t plane = fixed_plane_size();
    constexpr std::uint16_t zero = 0;

    for (int token = token_begin; token < token_end; ++token) {
        const int oh = token / StaticConfig::kGridW;
        const int ow = token % StaticConfig::kGridW;
        std::uint16_t* row = im2col + static_cast<std::size_t>(token) * shape.k_padded;

        for (int fc = 0; fc < StaticConfig::kInputChannels; ++fc) {
            for (int kh = 0; kh < StaticConfig::kPatch; ++kh) {
                const int ih = oh * StaticConfig::kPatch + kh;
                for (int kw = 0; kw < StaticConfig::kPatch; ++kw) {
                    const int iw = ow * StaticConfig::kPatch + kw;
                    const int k = (fc * StaticConfig::kPatch + kh) * StaticConfig::kPatch + kw;
                    const std::size_t pixel =
                        static_cast<std::size_t>(ih) * StaticConfig::kImageW +
                        static_cast<std::size_t>(iw);
                    row[k] = f32_to_bf16(normalized_reset_value_unchecked(
                        fc,
                        pixel,
                        plane,
                        dida_input,
                        forcing_sst,
                        forcing_tcw,
                        buffers));
                }
            }
        }
        for (int k = kRawK; k < shape.k_padded; ++k) {
            row[k] = zero;
        }
    }
}

void build_patch_im2col_from_dida_direct_bf16(
    ConstF32NchwView dida_input,
    const ForcingState& forcing,
    const ModelBufferViews& buffers,
    PatchIm2ColShape shape,
    std::uint16_t* im2col) {
    build_patch_im2col_from_dida_direct_bf16_range(
        dida_input,
        forcing,
        buffers,
        shape,
        0,
        StaticConfig::kTokens,
        im2col);
}

void build_patch_im2col_a_packed_from_dida_direct_bf16_block(
    ConstF32NchwView dida_input,
    const ForcingState& forcing,
    const ModelBufferViews& buffers,
    PatchIm2ColShape shape,
    int token_begin,
    int rows,
    std::uint16_t* a_packed) {
    validate_dida_input(dida_input);
    validate_forcing_state(forcing);
    validate_model_buffers(buffers);
    validate_patch_im2col_shape(shape);
    validate_even_padded_k(shape);
    if (rows <= 0) {
        throw std::invalid_argument("patch im2col A-pack rows must be positive");
    }
    validate_token_range(token_begin, token_begin + rows);
    if (a_packed == nullptr) {
        throw std::invalid_argument("patch im2col A-pack output is null");
    }

    const float* forcing_sst = forcing.sst();
    const float* forcing_tcw = forcing.tcw();
    const std::size_t plane = fixed_plane_size();
    const int k_pairs = shape.k_padded / 2;

    for (int pair = 0; pair < k_pairs; ++pair) {
        const int k0 = 2 * pair;
        std::uint16_t* packed_pair =
            a_packed + static_cast<std::size_t>(pair) * 2 * rows;
        for (int row = 0; row < rows; ++row) {
            const int token = token_begin + row;
            packed_pair[2 * row + 0] = dida_direct_patch_value_bf16_unchecked(
                token,
                k0 + 0,
                shape,
                dida_input,
                forcing_sst,
                forcing_tcw,
                buffers,
                plane);
            packed_pair[2 * row + 1] = dida_direct_patch_value_bf16_unchecked(
                token,
                k0 + 1,
                shape,
                dida_input,
                forcing_sst,
                forcing_tcw,
                buffers,
                plane);
        }
    }
}

void add_bias_bf16_range(
    const std::uint16_t* input,
    const std::uint16_t* bias,
    int rows,
    int cols,
    int row_begin,
    int row_end,
    std::uint16_t* output) {
    validate_row_range(rows, cols, row_begin, row_end);
    if (input == nullptr || bias == nullptr || output == nullptr) {
        throw std::invalid_argument("add_bias_bf16_range received null pointer");
    }

    for (int row = row_begin; row < row_end; ++row) {
        const std::uint16_t* src = input + static_cast<std::size_t>(row) * cols;
        std::uint16_t* dst = output + static_cast<std::size_t>(row) * cols;
        for (int col = 0; col < cols; ++col) {
            dst[col] = f32_to_bf16(
                bf16_to_f32(src[col]) + bf16_to_f32(bias[static_cast<std::size_t>(col)]));
        }
    }
}

void layernorm_bf16_range(
    const std::uint16_t* input,
    const float* weight,
    int rows,
    int cols,
    int row_begin,
    int row_end,
    std::uint16_t* output) {
    validate_row_range(rows, cols, row_begin, row_end);
    if (cols <= 1) {
        throw std::invalid_argument("layernorm_bf16_range requires cols > 1");
    }
    if (input == nullptr || weight == nullptr || output == nullptr) {
        throw std::invalid_argument("layernorm_bf16_range received null pointer");
    }

    for (int row = row_begin; row < row_end; ++row) {
        const std::uint16_t* in = input + static_cast<std::size_t>(row) * cols;
        std::uint16_t* out = output + static_cast<std::size_t>(row) * cols;

        double sum = 0.0;
        for (int col = 0; col < cols; ++col) {
            sum += bf16_to_f32(in[col]);
        }
        const double mean = sum / static_cast<double>(cols);

        double var_sum = 0.0;
        for (int col = 0; col < cols; ++col) {
            const double diff = static_cast<double>(bf16_to_f32(in[col])) - mean;
            var_sum += diff * diff;
        }

        // 当前 PyTorch dump/FuxiCpp 手写 LayerNorm 对拍使用 cols - 1。
        // 这个细节会造成 sqrt(cols / (cols - 1)) 级别的系统性差异。
        const double var = var_sum / static_cast<double>(cols - 1);
        const float inv_std = 1.0f / std::sqrt(static_cast<float>(var) + 1.0e-6f);
        for (int col = 0; col < cols; ++col) {
            const float norm =
                static_cast<float>(static_cast<double>(bf16_to_f32(in[col])) - mean) * inv_std;
            out[col] = f32_to_bf16(norm * weight[static_cast<std::size_t>(col)]);
        }
    }
}

}  // namespace fuxi_nova
