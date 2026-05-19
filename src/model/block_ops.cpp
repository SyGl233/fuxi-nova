#include "fuxi_nova/block_ops.h"

#include "fuxi_nova/activation.h"
#include "fuxi_nova/dtype.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace fuxi_nova {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

void validate_rmsnorm_args(const RmsNormScaleArgs& args) {
    if (args.input == nullptr || args.norm_weight == nullptr ||
        args.scale == nullptr || args.output == nullptr ||
        args.rows <= 0 || args.cols <= 0) {
        throw std::invalid_argument("RmsNormScaleArgs contains invalid buffer or shape");
    }
}

void validate_residual_gate_args(const ResidualGateArgs& args) {
    if (args.residual == nullptr || args.branch == nullptr ||
        args.gate == nullptr || args.output == nullptr ||
        args.rows <= 0 || args.cols <= 0) {
        throw std::invalid_argument("ResidualGateArgs contains invalid buffer or shape");
    }
}

}  // namespace

double run_rmsnorm_scale_bf16(const RmsNormScaleArgs& args, ThreadTeam& team) {
    validate_rmsnorm_args(args);

    const auto begin = Clock::now();
    team.run(args.rows, [&](int row_begin, int row_end) {
        for (int row = row_begin; row < row_end; ++row) {
            const std::uint16_t* src =
                args.input + static_cast<std::size_t>(row) * args.cols;
            std::uint16_t* dst =
                args.output + static_cast<std::size_t>(row) * args.cols;
            double sum_sq = 0.0;
            for (int col = 0; col < args.cols; ++col) {
                const float value = bf16_to_f32(src[static_cast<std::size_t>(col)]);
                sum_sq += static_cast<double>(value) * static_cast<double>(value);
            }
            const float inv_rms = 1.0f / std::sqrt(
                static_cast<float>(sum_sq / static_cast<double>(args.cols)) + 1.0e-6f);
            for (int col = 0; col < args.cols; ++col) {
                const std::size_t idx = static_cast<std::size_t>(col);
                const float value =
                    bf16_to_f32(src[idx]) *
                    inv_rms *
                    bf16_to_f32(args.norm_weight[idx]) *
                    (1.0f + args.scale[idx]);
                dst[idx] = f32_to_bf16(value);
            }
        }
    });

    return elapsed_ms(begin, Clock::now());
}

double run_residual_gate_bf16(const ResidualGateArgs& args, ThreadTeam& team) {
    validate_residual_gate_args(args);

    const auto begin = Clock::now();
    team.run(args.rows, [&](int row_begin, int row_end) {
        for (int row = row_begin; row < row_end; ++row) {
            const std::uint16_t* residual_row =
                args.residual + static_cast<std::size_t>(row) * args.cols;
            const std::uint16_t* branch_row =
                args.branch + static_cast<std::size_t>(row) * args.cols;
            std::uint16_t* dst =
                args.output + static_cast<std::size_t>(row) * args.cols;
            for (int col = 0; col < args.cols; ++col) {
                const std::size_t idx = static_cast<std::size_t>(col);
                const float value =
                    bf16_to_f32(residual_row[idx]) +
                    args.gate[idx] * bf16_to_f32(branch_row[idx]);
                dst[idx] = f32_to_bf16(value);
            }
        }
    });

    return elapsed_ms(begin, Clock::now());
}

double run_silu_gate_inplace_bf16(
    std::uint16_t* w1_gate,
    const std::uint16_t* w3,
    std::size_t count,
    ThreadTeam& team) {
    if (w1_gate == nullptr || w3 == nullptr || count == 0) {
        throw std::invalid_argument("run_silu_gate_inplace_bf16 received invalid buffer");
    }

    const auto begin = Clock::now();
    const int chunks = std::max(1, team.size() * 16);
    team.run(chunks, [&](int chunk_begin, int chunk_end) {
        for (int chunk = chunk_begin; chunk < chunk_end; ++chunk) {
            const std::size_t start =
                (count * static_cast<std::size_t>(chunk)) /
                static_cast<std::size_t>(chunks);
            const std::size_t finish =
                (count * static_cast<std::size_t>(chunk + 1)) /
                static_cast<std::size_t>(chunks);
            for (std::size_t i = start; i < finish; ++i) {
                const float lhs = bf16_to_f32(w1_gate[i]);
                const float rhs = bf16_to_f32(w3[i]);
                w1_gate[i] = f32_to_bf16(silu_selected(lhs) * rhs);
            }
        }
    });

    return elapsed_ms(begin, Clock::now());
}

}  // namespace fuxi_nova
