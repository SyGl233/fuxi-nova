#include "fuxi_nova/channel_mapping.h"
#include "fuxi_nova/model.h"

#include <cstddef>
#include <exception>
#include <iostream>

int main() {
    using namespace fuxi_nova;

    try {
        RunOptions options;
        options.validate_only = true;

        FuxiNovaModel model;
        model.init(ModelAssets{}, options);

        // Phase 1 smoke 只验证生产接口和状态契约，不访问完整 1.7GiB tensor。
        // 因此这里用非空哑指针承载固定 shape；真正运行必须传入完整连续内存。
        float dummy_input = 0.0f;
        float dummy_forcing = 0.0f;
        float dummy_output = 0.0f;

        ConstF32NchwView dida_input{
            &dummy_input,
            StaticConfig::kDidaChannels,
            StaticConfig::kImageH,
            StaticConfig::kImageW,
        };
        ForcingState forcing{
            F32NchwView{
                &dummy_forcing,
                ForcingState::kChannels,
                StaticConfig::kImageH,
                StaticConfig::kImageW,
            },
        };
        F32NchwView dida_output{
            &dummy_output,
            StaticConfig::kDidaChannels,
            StaticConfig::kImageH,
            StaticConfig::kImageW,
        };

        const RunSummary summary = model.run_one_step(
            dida_input,
            forcing,
            Timestamp{0.0f, 0.701369863f, 0.0f},
            dida_output);

        std::cout << "FuxiNova Phase1 production skeleton smoke ok\n";
        std::cout << "executed_model=" << summary.executed_model << "\n";
        std::cout << "forcing_rollout_sst=" << forcing.rollout_sst << "\n";
        std::cout << "forcing_rollout_tcw=" << forcing.rollout_tcw << "\n";
        std::cout << "fuxi_sst_channel=" << ChannelMapping::kFuxiSst
                  << " name=" << fuxi_channel_name(ChannelMapping::kFuxiSst) << "\n";
        std::cout << "fuxi_tcw_channel=" << ChannelMapping::kFuxiTcw
                  << " name=" << fuxi_channel_name(ChannelMapping::kFuxiTcw) << "\n";
        std::cout << "stage10c_oracle_output=" << model.options().stage10c_oracle_output << "\n";
        std::cout << "full_flow_stage_order=";
        const auto stages = full_flow_stage_order();
        for (std::size_t i = 0; i < stages.size(); ++i) {
            if (i != 0) {
                std::cout << ",";
            }
            std::cout << full_flow_stage_name(stages[i]);
        }
        std::cout << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FuxiNova Phase1 production skeleton smoke failed: " << ex.what() << "\n";
        return 1;
    }
}
