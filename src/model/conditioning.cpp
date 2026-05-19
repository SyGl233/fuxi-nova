#include "fuxi_nova/conditioning.h"

#include "fuxi_nova/activation.h"
#include "fuxi_nova/dtype.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace fuxi_nova {
namespace {

using Clock = std::chrono::steady_clock;

constexpr int kEmbedFreq = 32;
constexpr double kTimestepMaxPeriod = 10000.0;

double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

void validate_timestep_layer(const TimestepEmbedLayerWeights& weights) {
    if (weights.w0 == nullptr || weights.b0 == nullptr ||
        weights.w2 == nullptr || weights.b2 == nullptr) {
        throw std::invalid_argument("TimestepEmbedLayerWeights contains null buffer");
    }
}

void validate_timestep_args(
    const TimestepEmbedWeights& weights,
    TimestepEmbedWorkspace workspace,
    const float* embed) {
    validate_timestep_layer(weights.step);
    validate_timestep_layer(weights.hour);
    validate_timestep_layer(weights.doy);
    if (workspace.hidden0 == nullptr ||
        workspace.activated == nullptr ||
        workspace.layer_out == nullptr ||
        embed == nullptr) {
        throw std::invalid_argument("timestep embed workspace/output contains null buffer");
    }
}

void build_sincos_embedding(
    double value,
    bool periodic,
    std::array<float, kEmbedFreq>& out) {
    if (periodic) {
        value *= 2.0 * std::acos(-1.0);
    }
    constexpr int half = kEmbedFreq / 2;
    for (int i = 0; i < half; ++i) {
        double omega = static_cast<double>(i);
        if (!periodic) {
            omega /= static_cast<double>(half);
            omega = 1.0 / std::pow(kTimestepMaxPeriod, omega);
        }
        const double phase = value * omega;
        out[static_cast<std::size_t>(i)] = static_cast<float>(std::sin(phase));
        out[static_cast<std::size_t>(half + i)] = static_cast<float>(std::cos(phase));
    }
}

void run_one_timestep_embed_layer(
    double value,
    const TimestepEmbedLayerWeights& weights,
    TimestepEmbedWorkspace workspace,
    ThreadTeam& team) {
    std::array<float, kEmbedFreq> sincos{};
    build_sincos_embedding(value, weights.periodic, sincos);

    team.run(StaticConfig::kHidden, [&](int row_begin, int row_end) {
        for (int row = row_begin; row < row_end; ++row) {
            const float* w =
                weights.w0 + static_cast<std::size_t>(row) * kEmbedFreq;
            float acc = weights.b0[static_cast<std::size_t>(row)];
            for (int col = 0; col < kEmbedFreq; ++col) {
                acc = std::fma(w[col], sincos[static_cast<std::size_t>(col)], acc);
            }
            workspace.hidden0[static_cast<std::size_t>(row)] = acc;
            // Timestep MLP 对拍使用精确 SiLU，不受 fast-silu ablation 影响。
            workspace.activated[static_cast<std::size_t>(row)] = silu_reference(acc);
        }
    });

    team.run(StaticConfig::kHidden, [&](int row_begin, int row_end) {
        for (int row = row_begin; row < row_end; ++row) {
            const float* w =
                weights.w2 + static_cast<std::size_t>(row) * StaticConfig::kHidden;
            float acc = weights.b2[static_cast<std::size_t>(row)];
            for (int col = 0; col < StaticConfig::kHidden; ++col) {
                acc = std::fma(
                    w[col],
                    workspace.activated[static_cast<std::size_t>(col)],
                    acc);
            }
            workspace.layer_out[static_cast<std::size_t>(row)] = acc;
        }
    });
}

void validate_block_adaln_args(const BlockAdalnModulationArgs& args) {
    if (args.embed == nullptr || args.weights == nullptr || args.biases == nullptr ||
        args.modulations == nullptr || args.silu_workspace == nullptr) {
        throw std::invalid_argument("BlockAdalnModulationArgs contains null buffer");
    }
    if (args.blocks <= 0) {
        throw std::invalid_argument("BlockAdalnModulationArgs blocks must be positive");
    }
    for (int block = 0; block < args.blocks; ++block) {
        if (args.weights[block] == nullptr ||
            args.biases[block] == nullptr ||
            args.modulations[block] == nullptr) {
            throw std::invalid_argument("BlockAdalnModulationArgs contains null block buffer");
        }
    }
}

void validate_final_adaln_args(const FinalAdalnResidualArgs& args) {
    if (args.embed == nullptr || args.block29_token_major == nullptr ||
        args.h0_token_major == nullptr || args.weight == nullptr ||
        args.bias == nullptr || args.final_h == nullptr ||
        args.final_modulation == nullptr || args.silu_workspace == nullptr) {
        throw std::invalid_argument("FinalAdalnResidualArgs contains null buffer");
    }
}

}  // namespace

double generate_timestep_embed(
    Timestamp timestamp,
    const TimestepEmbedWeights& weights,
    TimestepEmbedWorkspace workspace,
    float* embed,
    ThreadTeam& team) {
    validate_timestep_args(weights, workspace, embed);
    const auto begin = Clock::now();

    team.run(StaticConfig::kHidden, [&](int row_begin, int row_end) {
        for (int row = row_begin; row < row_end; ++row) {
            embed[static_cast<std::size_t>(row)] = 0.0f;
        }
    });

    auto accumulate_layer = [&](double value, const TimestepEmbedLayerWeights& layer) {
        run_one_timestep_embed_layer(value, layer, workspace, team);
        team.run(StaticConfig::kHidden, [&](int row_begin, int row_end) {
            for (int row = row_begin; row < row_end; ++row) {
                embed[static_cast<std::size_t>(row)] +=
                    workspace.layer_out[static_cast<std::size_t>(row)];
            }
        });
    };

    accumulate_layer(timestamp.step, weights.step);
    accumulate_layer(timestamp.hour, weights.hour);
    accumulate_layer(timestamp.doy, weights.doy);
    return elapsed_ms(begin, Clock::now());
}

void compute_silu_embed(
    const float* embed,
    int count,
    float* silu_embed,
    ThreadTeam& team) {
    if (embed == nullptr || silu_embed == nullptr || count <= 0) {
        throw std::invalid_argument("compute_silu_embed received invalid input");
    }
    team.run(count, [&](int begin, int end) {
        for (int i = begin; i < end; ++i) {
            silu_embed[static_cast<std::size_t>(i)] =
                silu_selected(embed[static_cast<std::size_t>(i)]);
        }
    });
}

void compute_adaln_modulation_bf16(
    const float* silu_embed,
    const std::uint16_t* weight,
    const std::uint16_t* bias,
    int rows,
    float* modulation,
    ThreadTeam& team) {
    if (silu_embed == nullptr || weight == nullptr || bias == nullptr ||
        modulation == nullptr || rows <= 0) {
        throw std::invalid_argument("compute_adaln_modulation_bf16 received invalid input");
    }

    team.run(rows, [&](int begin, int end) {
        for (int row = begin; row < end; ++row) {
            const std::uint16_t* weight_row =
                weight + static_cast<std::size_t>(row) * StaticConfig::kHidden;
            float acc = bf16_to_f32(bias[static_cast<std::size_t>(row)]);
            for (int k = 0; k < StaticConfig::kHidden; ++k) {
                acc = std::fma(
                    bf16_to_f32(weight_row[static_cast<std::size_t>(k)]),
                    silu_embed[static_cast<std::size_t>(k)],
                    acc);
            }
            modulation[static_cast<std::size_t>(row)] = acc;
        }
    });
}

double generate_block_adaln_modulations_bf16(
    const BlockAdalnModulationArgs& args,
    ThreadTeam& team) {
    validate_block_adaln_args(args);
    const auto begin = Clock::now();

    compute_silu_embed(args.embed, StaticConfig::kHidden, args.silu_workspace, team);
    constexpr int rows = 4 * StaticConfig::kHidden;
    for (int block = 0; block < args.blocks; ++block) {
        compute_adaln_modulation_bf16(
            args.silu_workspace,
            args.weights[block],
            args.biases[block],
            rows,
            args.modulations[block],
            team);
    }

    return elapsed_ms(begin, Clock::now());
}

FinalAdalnTimings run_final_adaln_residual_bf16(
    const FinalAdalnResidualArgs& args,
    ThreadTeam& team) {
    validate_final_adaln_args(args);

    FinalAdalnTimings timings;
    const auto total_begin = Clock::now();

    const auto silu_begin = Clock::now();
    compute_silu_embed(
        args.embed,
        StaticConfig::kHidden,
        args.silu_workspace,
        team);
    timings.silu_ms = elapsed_ms(silu_begin, Clock::now());

    const auto modulation_begin = Clock::now();
    compute_adaln_modulation_bf16(
        args.silu_workspace,
        args.weight,
        args.bias,
        2 * StaticConfig::kHidden,
        args.final_modulation,
        team);
    timings.modulation_ms = elapsed_ms(modulation_begin, Clock::now());

    const auto body_begin = Clock::now();
    const float* scale = args.final_modulation;
    const float* shift = args.final_modulation + StaticConfig::kHidden;
    team.run(StaticConfig::kTokens, [&](int token_begin, int token_end) {
        for (int token = token_begin; token < token_end; ++token) {
            const std::uint16_t* src =
                args.block29_token_major +
                static_cast<std::size_t>(token) * StaticConfig::kHidden;
            const std::uint16_t* residual =
                args.h0_token_major +
                static_cast<std::size_t>(token) * StaticConfig::kHidden;
            std::uint16_t* dst =
                args.final_h + static_cast<std::size_t>(token) * StaticConfig::kHidden;

            double sum = 0.0;
            for (int d = 0; d < StaticConfig::kHidden; ++d) {
                sum += bf16_to_f32(src[static_cast<std::size_t>(d)]);
            }
            const double mean = sum / static_cast<double>(StaticConfig::kHidden);

            double var_sum = 0.0;
            for (int d = 0; d < StaticConfig::kHidden; ++d) {
                const double diff =
                    static_cast<double>(bf16_to_f32(src[static_cast<std::size_t>(d)])) - mean;
                var_sum += diff * diff;
            }
            const double var = var_sum / static_cast<double>(StaticConfig::kHidden - 1);
            const float inv_std = 1.0f / std::sqrt(static_cast<float>(var) + 1.0e-6f);

            for (int d = 0; d < StaticConfig::kHidden; ++d) {
                const std::size_t idx = static_cast<std::size_t>(d);
                const float norm =
                    static_cast<float>(static_cast<double>(bf16_to_f32(src[idx])) - mean) *
                    inv_std;
                const std::uint16_t norm_bf16 = f32_to_bf16(norm);
                const std::uint16_t affine_bf16 =
                    f32_to_bf16(bf16_to_f32(norm_bf16) * (1.0f + scale[idx]) + shift[idx]);
                dst[idx] = f32_to_bf16(bf16_to_f32(affine_bf16) + bf16_to_f32(residual[idx]));
            }
        }
    });
    timings.layernorm_affine_residual_ms = elapsed_ms(body_begin, Clock::now());
    timings.total_ms = elapsed_ms(total_begin, Clock::now());
    return timings;
}

}  // namespace fuxi_nova
