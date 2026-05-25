# FuxiNova 更新日志

本文档记录 FuxiNova 新实现的设计、文档和代码变更。后续每次修改 FuxiNova 的设计假设、数据流、layout、memory plan、kernel 行为、benchmark 或验证标准，都应该在这里追加记录。

## 记录规则

- 按时间倒序记录。
- 每条记录写清楚修改范围、关键决策和影响。
- 文档变更、代码变更、benchmark 结果和验证结论都可以记录。
- 用户在仓库中的无关操作不需要记录，例如删除 `README.md`。
- 如果某次变更会影响论文叙述，应在记录中明确写出它的设计意义。

## 2026-05-25

### Phase 10A：HBM/DDR 用量统计与全参数进 HBM 判断

本次基于 Phase10A 稳定日志、Phase9B 同配置 memory report 和当前代码静态 shape，新增内存层级统计文档与图：

```text
docs/phase10a_memory_tier_usage.md
docs/figures/phase10a_memory_tier_usage.svg
```

当前 Phase10A 稳定运行结果：

| 运行 | NUMA | wall avg | rank min | rank max | correctness |
| --- | --- | ---: | ---: | ---: | --- |
| 1p | `8` | `21.547s` | `21.547s` | `21.547s` | final check 通过，`RMSE/ref_std=0.008910378%` |
| 8p | `8-15` | `24.037s` | `23.878s` | `24.315s` | rank checksum 一致 |
| 16p | `0-15` | `23.814s` | `22.788s` | `24.807s` | rank checksum 一致 |

当前每 rank workspace 统计：

```text
workspace logical       = 8777.221 MiB
workspace physical cap  = 3878.915 MiB
DDR workspace cap       = 486.915 MiB
HBM workspace cap       = 3392.000 MiB
HBM logical tensors     = 8290.306 MiB
```

常驻物理容量估算：

| 类别 | Tier | MiB |
| --- | --- | ---: |
| DIDA input/output + forcing | DDR | `3512.1` |
| resident weights | DDR | `2249.0` |
| const/mask/RoPE assets | DDR | `695.1` |
| DDR workspace | DDR | `486.9` |
| HBM workspace physical | HBM | `3392.0` |

关于“全部参数直接常驻 HBM”的判断：

- 当前单 NUMA HBM 容量是 `4096 MiB`。
- 当前 HBM workspace physical 已占 `3392 MiB`，只剩 `704 MiB`。
- 全部 resident weights 约 `2249 MiB`，其中 30 个 Swin block 约 `2161 MiB`。
- 直接把全部 resident weights 放到 HBM 后需要 `3392 + 2249 = 5641 MiB`，超出单 NUMA HBM 约 `1545 MiB`。

结论：

- 当前 memory plan 下，全参数常驻 HBM 不可行。
- 更合理的论文叙述是：Nova 通过生命周期 alias 把 `8290 MiB` HBM logical workspace 压缩到 `3392 MiB` HBM physical slots，并通过 `64 MiB` weight staging 对当前 block 的热权重做搬运。
- 如果后续继续研究 HBM，应优先改进 weight staging/prefetch 或减少 L0 大 slot，而不是直接做 full-weight residency。

补充 staging 开销判断：

| 运行 | Attention staging | FFN staging | total staging | wall | share |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1p | `70.1ms` | `122.9ms` | `193.0ms` | `21.547s` | `0.90%` |
| 8p avg | `83.4ms` | `147.3ms` | `230.7ms` | `24.037s` | `0.96%` |
| 16p avg | `86.6ms` | `148.4ms` | `235.0ms` | `23.814s` | `0.99%` |

当前 30 blocks staging 总拷贝量约 `1620 MiB`，其中 Attention `540 MiB`、FFN `1080 MiB`。即使完全隐藏，理论收益上限也只有约 `0.2s`。旧 Phase3D 异步 prefetch 实验没有形成稳定 wall 收益，因此短期不建议继续把异步预取作为主优化方向；若后续做论文 ablation，应以双缓冲 FFN+Attention staging 为边界实验，并要求稳定下降至少 `0.15s` 才接入默认路径。

### Phase 10A：稳定优化版本运行脚本

本次新增稳定优化版本运行脚本：

```text
scripts/run_phase10a_stable_optimized.sh
docs/phase10a_stable_optimized_run.md
```

脚本用途：

- 固化当前适合复测的稳定优化组合。
- 支持 `1p`、`8p`、`16p` 和 `custom` 模式。
- 支持通过 `FUXI_NOVA_NUMA_LIST` 自定义 rank 的 NUMA 绑定，例如 `0-15`、`8-15`、`0-3,8-15`。
- 继续复用 `run_one_step_mpi.sh` 的 MPI rankfile、NUMA duplication、HBM node 自动推断和 per-NUMA asset 逻辑。

默认稳定组合：

```text
HBM workspace = 1
FFN weight stage = 1
Attention weight stage = 1
FlashAttention = 1
Flash KV cache = 1
Flash KV tile = 640
Attention softmax = sve_fexpa_exp2
Patch GEMM K-blocked = 1, K tile = 1536
Fused FFN = 1, K tile = 1024
Fused FFN gate = poly5
Fused FFN ZA = 4za_alt
FFN residual2 fusion = 1
```

默认不启用：

- `small_op_sve`：Phase8A 中没有稳定收益。
- `patch_im2col_pack_fusion`：Phase9A 对 Patch Embed 本身有效，但 8p end-to-end wall 未形成稳定收益，继续作为 ablation。
- FFN async prefetch：当前稳定路径只保留 weight staging。

运行示例：

```bash
./scripts/run_phase10a_stable_optimized.sh 1p
./scripts/run_phase10a_stable_optimized.sh 8p
./scripts/run_phase10a_stable_optimized.sh 16p

FUXI_NOVA_MPI_NP=12 \
FUXI_NOVA_NUMA_LIST=0-3,8-15 \
./scripts/run_phase10a_stable_optimized.sh custom
```

用户用 Phase8A 脚本临时跑出的 16p 日志已拉取：

```text
logs_nova/phase10-a/16p.log
```

该日志包含多个 Phase8A variant，均能完成 16p 推理，且 checksum 一致。四组 `one_step_wall_avg_ms` 约为：

| 组 | rank avg | rank min | rank max |
| ---: | ---: | ---: | ---: |
| 0 | `23.985s` | `23.222s` | `25.041s` |
| 1 | `24.151s` | `23.745s` | `24.707s` |
| 2 | `24.066s` | `23.429s` | `24.774s` |
| 3 | `24.173s` | `23.580s` | `24.725s` |

结论：

- 16p 当前至少具备可运行性，没有复现早期 rank 长尾卡死问题。
- 后续应用 Phase10A 脚本固定参数和日志命名，重新做 1p/8p/16p 横向对比。

## 2026-05-24

### Phase 9B：Patch A-pack group sweep

本次在 Phase9A 的基础上加入 Patch Embed fusion 分组对比。Phase9A 的 `group=1` 路径虽然移除了全局 `patch_im2col`，但会对每个 `m_block` 调一次 prepacked-A SME GEMM；默认 `80000/64=1250` 次 block 调用可能带来 streaming worker 入口开销。Phase9B 新增可调 group，使一个线程一次生成多个连续 `m_block` 的 A-pack scratch，再在同一次 SME worker 调用中处理这些 block。

新增开关：

```text
FUXI_NOVA_PATCH_IM2COL_PACK_GROUP_BLOCKS=N
--patch-im2col-pack-group-blocks N
```

实现范围：

- `include/fuxi_nova/kernels/sme_kernel.h`、`src/kernels/sme/sme_kernel.cpp`：
  - 新增 `gemm_4za_prepacked_a_kblocked_accum_packed_b_group()`。
  - prepacked-A SME worker 支持 `block_count`，一次 streaming 入口内顺序处理多个连续 m-block。
- `include/fuxi_nova/model_sme.h`、`src/model/sme_model.cpp`：
  - `PatchEmbedSmeArgs`、`DecoderOneStepSmeRuntime` 新增 `im2col_pack_group_blocks`。
  - `run_patch_embed_from_dida_direct()` 的 fusion 分支改成按 group 先写 `a_pack_group[local_block]`，再调用 grouped GEMM。
- `src/app/fuxi_nova_one_step.cpp`：
  - `ProjectionScratch` 支持按 group 扩大每线程 scratch。
  - CLI/config/打印/校验接入 `patch_im2col_pack_group_blocks`。
  - `patch_embed_timing_summary` 输出 group 后的 `a_pack_scratch_kib`。
- `scripts/run_one_step.sh`、`scripts/run_one_step_mpi.sh`：
  - 新增 `FUXI_NOVA_PATCH_IM2COL_PACK_GROUP_BLOCKS` 透传。
- 新增 `scripts/run_phase9b_patch_pack_group_sweep.sh` 和 `docs/phase9b_patch_pack_group_sweep.md`。

关键约束：

- sweep 脚本中的 `group=0` 表示 no-fusion base 路径，日志命名为 `base-*`。
- `group=1` 等价 Phase9A，也是运行时开关的默认值。
- `group>1` 要求 `patch_im2col_pack_fusion=1`。
- 当前运行时把 group 限制在 `1..16`，避免每线程 scratch 被误设到过大。
- group 越大，A-pack scratch 越大：`group=1/2/4/8` 分别约 `860.750KiB / 1.682MiB / 3.362MiB / 6.725MiB`。这可能减少 SME 入口次数，也可能进一步破坏 L2 局部性，因此本阶段是对比实验，不改变默认策略。

推荐运行：

```bash
./scripts/run_phase9b_patch_pack_group_sweep.sh
```

默认输出：

```text
logs_nova/phase9-b/base-8p.log
logs_nova/phase9-b/group1-8p.log
logs_nova/phase9-b/group2-8p.log
logs_nova/phase9-b/group4-8p.log
logs_nova/phase9-b/group8-8p.log
logs_nova/phase9-b/base-1p-check.log
logs_nova/phase9-b/group1-1p-check.log
...
```

当前已拉取部分结果：

```text
logs_nova/phase9-b/base-1p-check.log
logs_nova/phase9-b/base-8p.log
```

这批日志只有 base/no-fusion，没有 `group1/group2/group4/group8`，因此不能判断 Phase9B group 是否有效。base 结果如下：

| 路径 | wall | Patch total | im2col/A-pack | GEMM | 正确性 |
| --- | ---: | ---: | ---: | ---: | --- |
| base 1p | `21.648s` | `631.088ms` | `395.877ms` | `204.788ms` | `RMSE/ref_std=0.008910378%`, nonfinite `0` |
| base 8p avg | `23.914s` | `1046.720ms` | `553.965ms` | `461.766ms` | checksum 各 rank 一致 |

与 Phase9A base 相比，1p 基本一致；8p Patch Embed 本次更慢，推测主要是机器状态或并发环境波动。后续需要补跑：

```bash
FUXI_NOVA_SKIP_BUILD=1 \
FUXI_NOVA_PHASE9B_GROUPS=1,2,4,8 \
./scripts/run_phase9b_patch_pack_group_sweep.sh
```

### Phase 9A：Patch Embed im2col-to-A-pack fusion 实验入口

本次实现优先级1：把 DIDA-direct Patch Embed 的 producer 从“完整物化 row-major `patch_im2col`”改成可选的“直接写 SME A-pack scratch”。

新增开关：

```text
FUXI_NOVA_PATCH_IM2COL_PACK_FUSION=1
--patch-im2col-pack-fusion 1
```

实现范围：

- `include/fuxi_nova/patch_embed.h`、`src/model/patch_embed.cpp`：
  - 新增 `build_patch_im2col_a_packed_from_dida_direct_bf16_block()`。
  - 它按 SME A 侧 layout 直接生成一个 `m_block x K` 的 packed scratch：
    `a_packed[(k/2), row, lane2]`。
- `include/fuxi_nova/kernels/sme_kernel.h`、`src/kernels/sme/sme_kernel.cpp`：
  - 新增 `gemm_4za_prepacked_a_kblocked_accum_packed_b()`。
  - 该 kernel 不再做 A-pack，只读取已经打包好的 A scratch，并复用 Phase4C 的 K-blocked FP32 accumulation 口径。
- `include/fuxi_nova/model_sme.h`、`src/model/sme_model.cpp`：
  - `PatchEmbedSmeArgs` 和 `DecoderOneStepSmeRuntime` 新增 `use_patch_im2col_pack_fusion`。
  - `run_patch_embed_from_dida_direct()` 在开启 fusion 时按 `m_block` 交错执行 direct A-pack producer 和 prepacked-A GEMM。
- `src/app/fuxi_nova_one_step.cpp`：
  - 新增 CLI 配置、运行配置打印和校验。
  - 开启 fusion 时 `OneStepWorkspace` 不再分配 `patch_im2col` DDR vector；HBM memory detail 也不再记录 `patch_im2col_hbm_tensor`。
- `scripts/run_one_step.sh`、`scripts/run_one_step_mpi.sh`：
  - 新增 `FUXI_NOVA_PATCH_IM2COL_PACK_FUSION` 透传。
- 新增 `scripts/run_phase9a_patch_im2col_pack_fusion.sh` 和 `docs/phase9a_patch_im2col_pack_fusion.md`。

关键约束：

- Phase9A 第一版要求 `patch_gemm_kblocked=1`，否则启动时报错。原因是当前正确性和性能基线都建立在 Phase4C 的 K-blocked FP32 partial accumulation 上。
- `const_embed` 暂不改，因为其 `K=486` 且没有 DIDA/forcing/reset 动态逻辑；本轮只处理 `patch_dida_direct`。
- 新计时口径中，fusion 路径的 `im2col_ms/gemm_ms` 是每线程 block 累计时间最大值，不再是两个独立全局 pass 的 wall time。日志通过 `patch_im2col_pack_fusion=1` 标记该口径。

推荐运行：

```bash
./scripts/run_phase9a_patch_im2col_pack_fusion.sh
```

默认输出：

```text
logs_nova/phase9-a/base-8p.log
logs_nova/phase9-a/fusion-8p.log
logs_nova/phase9-a/base-1p-check.log
logs_nova/phase9-a/fusion-1p-check.log
```

设计意义：

- 如果目标机验证通过，这一阶段可以作为论文中的 producer-consumer layout fusion 案例：消除 `patch_im2col [80000,6886] bf16` 这个约 `1050.7MiB` 的中间张量。
- 该版本仍可能受到每个 `m_block` 一次 SME kernel 入口的开销影响。若性能收益不足，下一步应考虑“多 m-block A-pack buffer + range prepacked-A kernel”，在保持不物化全局 im2col 的同时减少 streaming-mode 入口次数。

目标机结果已拉取：

```text
logs_nova/phase9-a/base-1p-check.log
logs_nova/phase9-a/fusion-1p-check.log
logs_nova/phase9-a/base-8p.log
logs_nova/phase9-a/fusion-8p.log
docs/figures/phase9a_patch_im2col_pack_fusion.svg
```

正确性：

- base/fusion 的 1p final checksum 完全一致：`3247754114.622570`。
- base/fusion 的 `RMSE/ref_std` 完全一致：`0.008910378%`。
- `actual_nonfinite=0`，没有引入 NaN/Inf。

性能结果：

| 路径 | 1p wall | 1p Patch total | 1p Patch im2col/A-pack | 1p Patch GEMM | 8p wall avg | 8p Patch total | 8p Patch im2col/A-pack | 8p Patch GEMM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | `21.645s` | `626.793ms` | `392.311ms` | `204.043ms` | `23.770s` | `942.752ms` | `471.312ms` | `440.684ms` |
| fusion | `21.402s` | `534.852ms` | `327.169ms` | `177.753ms` | `23.902s` | `787.779ms` | `360.006ms` | `397.136ms` |

内存结果：

| 路径 | workspace logical | HBM logical | HBM capacity | patch im2col logical write |
| --- | ---: | ---: | ---: | ---: |
| base | `8777.221MiB` | `8290.306MiB` | `3392.000MiB` | `1050.720MiB` |
| fusion | `7726.501MiB` | `7239.586MiB` | `3392.000MiB` | `0MiB` |

结论：

- Phase9A 的数据流目标成立：`patch_im2col_hbm_tensor` 在 fusion memory detail 中消失，logical workspace 和 logical HBM 都减少 `1050.720MiB`。
- Patch Embed 本身有稳定收益：1p `626.793ms -> 534.852ms`，约 `14.7%`；8p `942.752ms -> 787.779ms`，约 `16.4%`。
- 8p end-to-end wall 未同步提升，rank 平均 `23.770s -> 23.902s`。这一轮 fusion 的 block chain 更慢，FFN 平均 `322.936ms/block -> 328.974ms/block`，Attention 平均 `356.726ms/block -> 358.553ms/block`，足以抵消一次性 Patch Embed 节省的约 `155ms`。
- 物理 HBM capacity 不变是预期现象，因为 `slot_L0` 仍需要容纳后续 `upper_deconv_gemm`。这说明 Phase9A 是 logical tensor/lifetime 和热路径访存优化，不是当前静态 pool 的物理容量压缩。
- 当前 fusion 的 A scratch 仍是完整 `K=6886`，`a_pack_scratch_kib=860.750`，超过单核 `768KiB L2`。后续若继续优化 Patch Embed，应做多 m-block group 或 K-tile-aware prepacked-A range kernel，减少 streaming-mode 入口并改善 L2 局部性。

## 2026-05-23

### Phase 8A：小算子 SVE 化与 residual2 fusion 开关

本轮切换到 Attention 以外的边角优化，新增两个独立 ablation 开关：

- `FUXI_NOVA_SMALL_OP_SVE` / `--small-op-sve`：把 SwinBlock residual gate 切到 SVE 向量路径。第一版覆盖 `residual1`，以及未开启 residual2 fusion 时的 `residual2`。
- `FUXI_NOVA_FFN_RESIDUAL2_FUSION` / `--ffn-residual2-fusion`：要求 `ffn_fused=1`，在 fused FFN final store 阶段直接执行 `after_attention + gate2 * FFN(output)`，移除独立的 residual2 pass。

实现决策：

- residual2 fusion 保留旧路径的数值舍入语义：先把 W2 FP32 accumulator 按 BF16 舍入，再参与 `gate2` residual，避免直接用 FP32 accumulator 带来额外数值漂移。
- 开启 residual2 fusion 后，`residual2_ms=0` 是预期计时口径；对应工作并入 `ffn.total_ms`。
- small-op SVE 暂不覆盖 RMSNorm，因为 RMSNorm 是 row reduction + scale，和 residual gate 的纯逐元素向量化不同，适合单独作为后续实验。

新增/修改：

- `include/fuxi_nova/model_sme.h`：`FfnSmeArgs`、`SwinBlockSmeArgs`、`SwinBlockChainSmeArgs`、`DecoderOneStepSmeRuntime` 增加 Phase8A 开关字段。
- `src/model/sme_model.cpp`：新增 SVE residual gate 路径；block 调度根据开关选择 residual2 独立 pass 或 fused FFN 输出融合。
- `src/kernels/sme/sme_kernel.cpp`：fused FFN kernel final store 支持可选 residual/gate，直接输出 residual2 后结果。
- `src/app/fuxi_nova_one_step.cpp`、`scripts/run_one_step.sh`、`scripts/run_one_step_mpi.sh`：新增 CLI/env 透传和配置打印。
- 新增 `scripts/run_phase8a_edge_ops.sh` 和 `docs/phase8a_edge_ops.md`。

推荐运行：

```bash
./scripts/run_phase8a_edge_ops.sh
```

默认输出：

```text
logs_nova/phase8-a/base-8p.log
logs_nova/phase8-a/small-sve-8p.log
logs_nova/phase8-a/residual2-8p.log
logs_nova/phase8-a/both-8p.log
```

本地验证：

```bash
bash -n scripts/run_one_step.sh scripts/run_one_step_mpi.sh scripts/run_phase8a_edge_ops.sh
c++ -std=c++17 -Iinclude -DFUXI_NOVA_ENABLE_SME=0 -DFUXI_NOVA_ENABLE_MPI=0 -DFUXI_NOVA_ENABLE_FLASH_ATTENTION=1 -DFUXI_NOVA_ENABLE_SVE=0 -DFUXI_NOVA_ENABLE_NUMA=0 -fsyntax-only src/model/sme_model.cpp src/app/fuxi_nova_one_step.cpp
git diff --check
```

目标机结果已拉取：

```text
logs_nova/phase8-a/base-8p.log
logs_nova/phase8-a/small-sve-8p.log
logs_nova/phase8-a/residual2-8p.log
logs_nova/phase8-a/both-8p.log
logs_nova/phase8-a/*-1p-check.log
docs/figures/phase8a_edge_ops.svg
```

8p 结果：

| 路径 | wall avg | block avg | Attention/block | FFN/block | Other/block |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | `24.115s` | `738.913ms` | `361.653ms` | `316.024ms` | `61.237ms` |
| small-sve | `24.131s` | `738.364ms` | `361.999ms` | `317.305ms` | `59.059ms` |
| residual2 | `23.371s` | `715.658ms` | `354.950ms` | `310.644ms` | `50.065ms` |
| both | `24.127s` | `737.228ms` | `358.123ms` | `328.657ms` | `50.449ms` |

1p correctness：

| 路径 | wall | checksum | RMSE/ref std | nonfinite |
| --- | ---: | ---: | ---: | ---: |
| base | `21.396s` | `3247754114.622570` | `0.008910378%` | `0` |
| small-sve | `21.741s` | `3247754114.622570` | `0.008910378%` | `0` |
| residual2 | `21.432s` | `3247754114.622570` | `0.008910378%` | `0` |
| both | `21.735s` | `3247754114.622570` | `0.008910378%` | `0` |

结论：

- 正确性完全健康，四组 checksum 和 final reference 误差完全一致。
- `residual2 fusion` 是本轮唯一有效优化：8p wall `24.115s -> 23.371s`，约 `3.09%`；block avg 减少 `23.255ms/block`。
- 1p 下 residual2 fusion 基本持平，说明它更像是减少 8p 并行下的物化中间张量读写/带宽压力，而不是降低单进程纯算力瓶颈。
- `small-op SVE` 不建议默认开启：8p 无收益，1p 明显变慢。推测 residual gate 已经是内存带宽受限，当前手写 SVE BF16 load/round/store 不优于标量/编译器路径。
- 推荐当前默认组合：`FUXI_NOVA_FFN_RESIDUAL2_FUSION=1`，`FUXI_NOVA_SMALL_OP_SVE=0`。

### Phase 7B-A2：single-KV 路径恢复 FP32 accumulator/finalize

第一次 Phase7B 结果显示，single-KV softmax 专用化本身有效，但 direct finalize 从 BF16 `o_partial` 直接做 `bf16_to_f32 -> scale -> f32_to_bf16`，导致 finalize 从约 `2.3ms/block` 回退到 `8.5-8.9ms/block`，抵消了 softmax 收益。

本轮做 A2 修正：

- 保留 `kv_tile=640` single-KV fast path 和 no-mask / shifted-last-row-mask 两条 softmax 专用路径。
- `P@V` 后重新把 BF16 `o_partial` 解码到 FP32 `flash_o_acc`。
- finalize 从 FP32 `flash_o_acc` 读取并乘 `row_sum^-1`，恢复 Phase7A 的 accumulator/finalize 组织。
- 这会重新引入 `pv_accumulate_thread_avg_ms`，但目标是把 `finalize_thread_avg_ms` 从 A1 的 `8.5ms` 拉回 Phase7A 的 `2.3ms` 附近。

脚本变更：

- `scripts/run_phase7b_attention_single_tile.sh` 新增 `FUXI_NOVA_PHASE7B_LOG_TAG`。
- 默认 tag 改为 `single-kv640-a2`，避免覆盖第一次 Phase7B direct-finalize 日志。

默认输出：

```text
logs_nova/phase7-b/single-kv640-a2-8p.log
logs_nova/phase7-b/single-kv640-a2-1p-check.log
```

运行方式：

```bash
./scripts/run_phase7b_attention_single_tile.sh
```

目标机 A2 结果已拉取：

```text
logs_nova/phase7-b/single-kv640-a2-8p.log
logs_nova/phase7-b/single-kv640-a2-1p-check.log
docs/figures/phase7b_a2_result.svg
```

1p final check：

| 路径 | wall | Attention/block | Core wall | Softmax thread | PV total | PV accumulate | Finalize | RMSE/ref std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase7A `kv640` | `21.970s` | `343.050ms` | `211.125ms` | `170.587ms` | `11.497ms` | `0.626ms` | `2.285ms` | `0.008910378%` |
| Phase7B A1 direct finalize | `21.770s` | `342.039ms` | `210.603ms` | `164.646ms` | `17.034ms` | `0.000ms` | `8.476ms` | `0.008910378%` |
| Phase7B A2 FP32 accumulator | `21.457s` | `336.340ms` | `204.852ms` | `164.171ms` | `11.271ms` | `0.450ms` | `2.292ms` | `0.008910378%` |

8p rank average：

| 路径 | wall avg | Attention/block | Core wall | Softmax thread | PV total | PV accumulate | Finalize | FFN/block |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase7A `kv640` | `24.553s` | `365.551ms` | `222.843ms` | `176.650ms` | `11.540ms` | `0.711ms` | `2.363ms` | `325.707ms` |
| Phase7B A1 direct finalize | `24.280s` | `364.405ms` | `222.965ms` | `172.742ms` | `16.894ms` | `0.000ms` | `8.852ms` | `319.780ms` |
| Phase7B A2 FP32 accumulator | `24.383s` | `361.063ms` | `217.906ms` | `171.702ms` | `11.042ms` | `0.541ms` | `2.444ms` | `323.588ms` |

结论：

- A2 正确性完全健康：`nonfinite_dida_output=0`，checksum 与 Phase7A `kv640` 一致，`rmse/ref_std=0.008910378%`。
- A2 成功修复 A1 的 finalize 回退：1p finalize `8.476ms -> 2.292ms`，8p `8.852ms -> 2.444ms`。
- 相比 Phase7A，A2 的 softmax 专用化收益保留：1p softmax `170.587ms -> 164.171ms`，8p `176.650ms -> 171.702ms`。
- Attention core 得到实质收益：1p `211.125ms -> 204.852ms`，8p `222.843ms -> 217.906ms`。
- Phase7B-A2 可以作为当前 best path 的 Attention core 实现；后续 Attention 优化应转向 softmax 行内进一步向量化或减少 P-packed 写入，而不是继续切 KV tile。

### Phase 7B：FlashAttention `kv_tile=640` single-KV 专用路径

Phase7A 证明 `kv_tile=640` 是当前最佳 KV tile。由此可以进一步简化 FlashAttention core：当 KV 方向只有一个 tile 时，不再需要通用 online multi-tile softmax 的跨 tile `old_max/new_max/alpha` rescale 和 `O_acc` 累加逻辑。

新增文档和脚本：

```text
docs/phase7b_attention_single_tile.md
scripts/run_phase7b_attention_single_tile.sh
```

代码变更：

- `src/model/sme_model.cpp` 新增 `run_attention_slice_flash_single_kv_tile()`，当 `flash_kv_tile=640` 且 `qkv_flash_packed=0` 时自动进入该路径。
- 新增 no-mask 和 shifted last-row mask 两条 single-tile softmax 行路径：

```text
run_flash_softmax_rows_single_tile_nomask()
run_flash_softmax_rows_single_tile_shifted_last_row()
```

- `prod_double`、`sve_poly_exp5`、`sve_poly_exp7`、`sve_fexpa_exp2` 都有对应 single-tile row softmax 实现。
- single-tile 路径仍保持 Phase7A 的数值结构：写未归一化的 `P` 到 A-packed layout，执行 `P@V` 后再按 `row_sum` 归一化输出。这避免了把概率先归一化再 BF16 化导致额外数值差异。
- 奇数块与偶数块没有复制整条 pipeline。core 内只拆真正有语义差异的部分：偶数块和奇数块非最后纬度窗口走 no-mask，奇数块最后纬度窗口走 shifted last-row mask。

运行方式：

```bash
./scripts/run_phase7b_attention_single_tile.sh
```

默认输出：

```text
logs_nova/phase7-b/single-kv640-8p.log
logs_nova/phase7-b/single-kv640-1p-check.log
```

预期观察：

- `softmax_thread_avg_ms` 应下降，因为 single tile 下不再做跨 tile rescale。
- `pv_accumulate_thread_avg_ms` 应接近 `0`，因为只有一个 `P@V` partial，不需要累加到 `O_acc`。
- `finalize_thread_avg_ms` 仍然存在，因为当前保留了 `O_partial / row_sum` 的数值路径。
- 正确性仍以 1p final DIDA 对 Stage10-C dump 的 `rmse/ref_std` 为准。

目标机结果已拉取，并更新文档图表：

```text
logs_nova/phase7-b/single-kv640-8p.log
logs_nova/phase7-b/single-kv640-1p-check.log
docs/figures/phase7b_single_tile_breakdown.svg
```

1p final check：

| 路径 | wall | Attention/block | Core wall | Softmax thread | PV total | PV accumulate | Finalize | RMSE/ref std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase7A `kv640` | `21.970s` | `343.050ms` | `211.125ms` | `170.587ms` | `11.497ms` | `0.626ms` | `2.285ms` | `0.008910378%` |
| Phase7B single-KV | `21.770s` | `342.039ms` | `210.603ms` | `164.646ms` | `17.034ms` | `0.000ms` | `8.476ms` | `0.008910378%` |

8p rank average：

| 路径 | wall avg | Attention/block | Core wall | Softmax thread | PV total | PV accumulate | Finalize | FFN/block |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase7A `kv640` | `24.553s` | `365.551ms` | `222.843ms` | `176.650ms` | `11.540ms` | `0.711ms` | `2.363ms` | `325.707ms` |
| Phase7B single-KV | `24.280s` | `364.405ms` | `222.965ms` | `172.742ms` | `16.894ms` | `0.000ms` | `8.852ms` | `319.780ms` |

结论：

- 正确性完全健康：`nonfinite_dida_output=0`，checksum 与 Phase7A `kv640` 一致，`rmse/ref_std=0.008910378%`。
- softmax 专用化有效：1p softmax thread 下降 `5.941ms/block`，8p 下降 `3.908ms/block`。
- 但 direct finalize 明显回退：1p finalize 增加 `6.191ms/block`，8p 增加 `6.489ms/block`，基本抵消甚至超过 softmax 收益。
- 8p wall 虽然从 `24.553s` 降到 `24.280s`，但 Attention core 几乎没有变快，且 FFN/block 同时下降，不能把 wall 降幅完全归因于 Phase7B。
- Phase7B 目前不能作为最终 best path；下一步应做 Phase7B-A2，保留 single-KV softmax 专用逻辑，但恢复 Phase7A 的 FP32 accumulator/finalize 组织，或者写 SVE finalize kernel。

### Phase 7A：FlashAttention KV tile sweep 与 masked 空 tile 跳过

本轮新增 Phase7A，用于在当前最佳生产路径上研究 Attention core 的 tile 粒度，而不是直接替换默认路径。

新增文档和脚本：

```text
docs/phase7a_attention_tile_sweep.md
scripts/run_phase7a_attention_tile_sweep.sh
```

代码变更：

- `AttentionCoreSmeArgs`、`AttentionPipelineSmeArgs`、`SwinBlockSmeArgs`、`SwinBlockChainSmeArgs`、`DecoderOneStepSmeRuntime` 新增 `flash_kv_tile` 字段，默认仍为 `StaticConfig::kAttnTile=128`。
- `fuxi_nova_one_step` 新增运行参数 `--flash-kv-tile N`，脚本环境变量为 `FUXI_NOVA_FLASH_KV_TILE`。
- `scripts/run_one_step.sh` 和 `scripts/run_one_step_mpi.sh` 已透传 `flash_kv_tile` 并在日志配置行中打印。
- FlashAttention 内核保持 Q tile 固定 `128`，KV tile 支持 `64/128/256/320/640`；其中 `256` 会产生最后一个 `128` 列的 tail tile，K/V cache 使用 `kb * head_dim` 紧凑偏移，不扩大 scratch。
- `qkv_flash_prepack=1` 的 B2 layout 仍固定为 `128` tile；因此运行时强制 `--flash-qkv-prepack 1` 只能搭配 `--flash-kv-tile 128`。
- shifted odd block 的 masked attention 新增空 tile 提前跳过：如果一个 Q/KV tile 对所有有效 row 都没有合法 column，就不再做 QK、softmax 和 PV。该优化只减少无效计算，不改变数值语义。

默认 sweep 使用当前最佳栈：

```text
HBM workspace=1
FFN weight staging=1
Attention weight staging=1
FlashAttention=1
Flash KV cache=1
Attention softmax=sve_fexpa_exp2
Patch GEMM K-blocking=1, K_TILE=1536
FFN fused=1, K_TILE=1024
Fused FFN=4za_alt + poly5
```

运行方式：

```bash
./scripts/run_phase7a_attention_tile_sweep.sh
```

默认输出：

```text
logs_nova/phase7-a/kv64-8p.log
logs_nova/phase7-a/kv128-8p.log
logs_nova/phase7-a/kv256-8p.log
logs_nova/phase7-a/kv320-8p.log
logs_nova/phase7-a/kv640-8p.log
```

本地验证只做脚本语法和静态检查；SME/MPI 目标性能仍需要在 920F 上运行后拉取日志分析。

目标机 8p sweep 结果已拉取，并更新文档图表：

```text
docs/phase7a_attention_tile_sweep.md
docs/figures/phase7a_attention_kv_tile_sweep.svg
```

结果汇总：

| KV tile | 8p wall avg | rank range | Attention/block | Core wall | Softmax thread | QK thread | PV thread | KV tiles | active/skipped |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | `26.538s` | `26.393-26.649s` | `427.110ms` | `284.561ms` | `221.382ms` | `10.630ms` | `19.124ms` | `153600` | `150144/3456` |
| 128 | `25.560s` | `25.456-25.649s` | `393.668ms` | `250.538ms` | `198.893ms` | `10.757ms` | `15.229ms` | `76800` | `75264/1536` |
| 256 | `25.102s` | `25.003-25.145s` | `377.409ms` | `233.564ms` | `188.281ms` | `11.036ms` | `12.907ms` | `46080` | `45312/768` |
| 320 | `24.771s` | `24.520-24.858s` | `368.754ms` | `225.446ms` | `182.554ms` | `10.530ms` | `11.968ms` | `30720` | `30336/384` |
| 640 | `24.553s` | `24.412-24.690s` | `365.551ms` | `222.843ms` | `176.650ms` | `12.688ms` | `11.540ms` | `15360` | `15360/0` |

结论：

- `kv_tile=640` 是本轮最快配置，相比默认 `128` 的 `25.560s` 快 `1.007s`，约 `3.94%`。
- Attention/block `393.668ms -> 365.551ms`，core wall `250.538ms -> 222.843ms`，说明收益直接来自 Attention core。
- 主要收益来自减少 online softmax/PV tile loop：softmax thread `198.893ms -> 176.650ms`，PV thread `15.229ms -> 11.540ms`。
- QK thread `10.757ms -> 12.688ms` 反而略变慢，说明大 KV tile 不是让 GEMM 更快，而是让 softmax 和 accumulation 的分段次数减少。
- masked 空 tile skip 正确但不是主收益。`kv64` skip 最多却最慢，`kv640` 不发生 tile-level skip 却最快。
- 所有 8p 日志 `nonfinite_dida_output=0` 且同一日志内 rank checksum 一致；但本轮未开启 Stage10-C reference check，不同 KV tile checksum 不同属于 online softmax 分块顺序变化导致的预期非结合性差异。接入默认前建议先跑 `kv640` 的 1p final reference check。

补充 1p final reference check 结果：

```text
logs_nova/phase7-a/kv320-1p-check.log
logs_nova/phase7-a/kv640-1p-check.log
```

性能与最终输出误差：

| KV tile | 1p wall | Attention/block | Core wall | Softmax thread | FFN/block | nonfinite | RMSE/ref std | mean abs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 320 | `22.187s` | `350.028ms` | `218.384ms` | `177.406ms` | `289.695ms` | `0` | `0.008931153%` | `0.538579` |
| 640 | `21.970s` | `343.050ms` | `211.125ms` | `170.587ms` | `288.472ms` | `0` | `0.008910378%` | `0.536205` |

最终判断：

- `kv_tile=640` 不仅在 8p sweep 中最快，在 1p final reference check 中也略快于 `320`，并且最终 DIDA 输出误差略小。
- `kv_tile=640` 的 `rmse/ref_std=0.008910378%`，与 Phase6C-D 最佳路径约 `0.009%` 的误差量级一致，没有观察到因为改变 online softmax tile 顺序导致的异常误差放大。
- 当前最佳生产配置建议显式设置 `FUXI_NOVA_FLASH_KV_TILE=640`；C++ 默认值暂时仍保留 `128` 以维持历史兼容。

### 阶段性优化总结：整理 Phase2D 到 Phase6C-D 的主路径收益

新增阶段性总结文档和总览图：

```text
docs/phase_summary_optimization.md
docs/figures/phase_summary_progression.svg
```

总结口径：

- 主性能曲线采用稳定的 `8p NUMA8-15` rank average，避免把早期 `NUMA0/Die1` 异常混入连续优化曲线。
- 曲线起点为 `Phase2D materialized rerun = 66.576s`，终点为 `Phase6C-D hbm-best = 25.154s`，约 `2.65x` 加速，wall time 下降约 `62.2%`。
- 文档把优化分为数据流/生产化、HBM 与内存复用、Attention、Patch Embed/Deconv、FFN、MPI 稳定性六类，并单独记录 QKV prepack、gate-pack、CPU worker async prefetch、W2-only blocking、`2za_pair` 等中性或负向 ablation。
- 当前瓶颈判断更新为：最佳 8p 下 Attention/block `390.657ms`，FFN/block `321.261ms`，Patch Embed `1039.479ms`；后续主线应优先回到 Attention softmax/P-packed 写入和进一步 fused kernel 设计。

### Phase 6C-D：将 `4za_alt + poly5` fused FFN 接入生产 one-step 入口

本轮把 Phase6C-C 中表现最好的 `4za_alt + poly5` fused FFN worker 接入生产 `fuxi_nova_one_step` 路径，目标是直接在 full-flow 上验证总耗时和最终 DIDA 输出误差，而不再只看 `ffn_dump_flow_bench`。

新增生产运行选项：

```text
--ffn-fused 0|1
--ffn-fused-k-tile N
```

对应脚本环境变量：

```text
FUXI_NOVA_FFN_FUSED=1
FUXI_NOVA_FFN_FUSED_K_TILE=1024
FUXI_NOVA_FUSED_FFN_ZA=4za_alt
FUXI_NOVA_FUSED_FFN_GATE=poly5
```

实现范围：

```text
include/fuxi_nova/model_sme.h
src/model/sme_model.cpp
src/app/fuxi_nova_one_step.cpp
scripts/run_one_step.sh
scripts/run_one_step_mpi.sh
docs/phase6c_blocked_ffn.md
```

关键设计：

- `FfnSmeArgs` 新增 `fused`、`fused_k_tile` 和 `FfnFusedScratchView`，生产 block 可以直接调用 `ffn_fused4za_gate_a_pack_range()`。
- fused FFN 启用时不再分配 `w1_gate/w3_out` 的大中间张量，也不启用 Phase2A tiled FFN scratch；这避免了 full-flow 中继续物化 GiB 级 FFN 中间结果。
- `4za_alt + poly5` 仍然是编译期选择，不是运行期分派；运行脚本会在 `FUXI_NOVA_FFN_FUSED=1` 且用户没有显式指定 gate 时默认使用 `poly5`，ZA 默认 `4za_alt`。
- `ffn_timing_summary` 中 `ffn_avg_ms` 仍然有效，但 fused worker 当前没有拆分 W1/W3/gate/W2 内部阶段，因此 `ffn_w1_avg_ms`、`ffn_w3_avg_ms`、`ffn_gate_avg_ms`、`ffn_w2_avg_ms` 在 fused 模式下预计为 `0`。

验证说明：

- 本地只做脚本语法、diff whitespace 和非目标语法检查；SME ACLE 编译和运行必须在 920F 目标机完成。
- 生产 1p 正确性建议继续对拍 `dump/stage10_c/nova_dida_output_f32_DidaNCHW_1x70x1801x3600.bin`。
- 8p/16p 性能测试可以先不开最终正确性校验，避免多 rank 重复读 reference dump。

补充：第一次给出的 Phase6C-D 运行命令只开启了 fused FFN，没有开启 HBM/FlashAttention/Patch K-blocking/Attention FEXPA softmax，因此它只能作为 fused FFN 隔离验证，不能代表当前最佳 full-flow 路径。`docs/phase6c_blocked_ffn.md` 已补充 `hbm-best` 生产命令，包含：

```text
FUXI_NOVA_HBM_WORKSPACE=1
FUXI_NOVA_FFN_WEIGHT_STAGE=1
FUXI_NOVA_ATTENTION_WEIGHT_STAGE=1
FUXI_NOVA_FLASH_ATTENTION=1
FUXI_NOVA_FLASH_KV_CACHE=1
FUXI_NOVA_ATTENTION_SOFTMAX_IMPL=sve_fexpa_exp2
FUXI_NOVA_PATCH_GEMM_KBLOCKED=1
FUXI_NOVA_PATCH_GEMM_K_TILE=1536
```

目标机 `hbm-best` 生产结果已拉取：

```text
logs_nova/phase6-c-production/fused4za-poly5-hbm-best-1p.log
logs_nova/phase6-c-production/fused4za-poly5-hbm-best-8p.log
docs/figures/phase6c_production_fullflow.svg
```

结果汇总：

| 路径 | wall | block chain | Attention/block | FFN/block | Patch embed | 最终误差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase6C-D `hbm-best` 1p | `22.732s` | `21.622s` | `376.774ms` | `283.932ms` | `572.121ms` | `0.008941%` |
| Phase6C-D `hbm-best` 8p avg | `25.154s` | `23.411s` | `390.657ms` | `321.261ms` | `1039.479ms` | 未做多 rank reference check |
| Phase6C-D `hbm-best` 8p range | `24.505-25.411s` | `22.783-23.596s` | `385.925-396.716ms` | `293.682-331.767ms` | `1033.046-1047.012ms` | `nonfinite=0` |

关键对比：

- 相比 Phase5C 1p FEXPA full-flow `29.160s`，Phase6C-D 1p 降到 `22.732s`，约 `1.28x`，主要来自 FFN/block `468.466ms -> 283.932ms`。
- 相比 Phase5C 8p attention-stage full-flow avg `30.877s`，Phase6C-D 8p avg 降到 `25.154s`，约 `1.23x`。
- 相比 Phase6A 8p SVE-FEXPA FFN full-flow avg `27.592s`，Phase6C-D 8p avg 进一步降到 `25.154s`，约 `1.10x`；FFN/block 从 `407.936ms` 降到 `321.261ms`。
- 8p 下 `wall max/min = 25.411s / 24.505s = 1.04x`，rank 间同步性很好，没有之前 NUMA0/NUMA4 式长尾。
- 1p 最终 DIDA 对 Stage10-C dump 的 `rmse/ref_std=0.008941%`，与之前 `0.00879%` 量级一致，说明 fused `poly5` FFN 没有引入明显全流程误差放大。

### Phase 6C-C：新增 fused FFN 四组合 ablation

本轮把 Phase6C fused FFN 的两个核心设计点改成编译期选项：

```text
FUXI_NOVA_FUSED_FFN_ZA=4za_alt|2za_pair
FUXI_NOVA_FUSED_FFN_GATE=fast_rational|poly5
```

形成四个目标机 ablation 组合：

| ZA strategy | Gate impl | 目的 |
| --- | --- | --- |
| `4za_alt` | `fast_rational` | Phase6C-B 已验证路径，作为 fused approximate FFN 性能基线。 |
| `4za_alt` | `poly5` | 保持 W1/W3 交替 4ZA 结构，只替换为更接近 exp-SiLU 的 streaming-safe gate。 |
| `2za_pair` | `fast_rational` | 用 ZA0/ZA1 算 W1、ZA2/ZA3 算 W3，共享 A 读取并取消 W1 FP32 col-major temp。 |
| `2za_pair` | `poly5` | 同时验证 2ZA pair 结构和 polynomial SiLU 的精度/性能权衡。 |

新增/修改范围：

```text
CMakeLists.txt
include/fuxi_nova/kernels/sme_kernel.h
src/kernels/sme/sme_kernel.cpp
bench/ffn_dump_flow_bench.cpp
scripts/compile.sh
scripts/run_phase6c_ffn_blocked.sh
scripts/run_phase6c_fused_ablation.sh
docs/phase6c_blocked_ffn.md
```

`poly5` 的背景是：目标编译器不允许在 SME streaming mode 内调用 `svexpa_f32`，因此 fused FFN worker 不能直接使用 Phase5/Phase6 生产路径中的 FEXPA SiLU。本轮实现的 `poly5` 完全由 streaming-safe SVE arithmetic 组成：

```text
scaled = x / ln(2)
n      = round(scaled)
r      = x - n * ln(2)
exp(x) ~= 2^n * (1 + r + r^2/2! + r^3/3! + r^4/4! + r^5/5!)
```

多项式使用 Horner 形式，并用 `svmla_f32_x(pg, coeff, r, tail)` 表达 `coeff + r * tail`，目的是让目标编译器生成 fused multiply-add，同时保持 `__arm_streaming` 可用。

`2za_pair` 的关键区别是：

```text
4za_alt:
    4ZA compute W1 tile -> store W1 FP32 col-major temp
    4ZA compute W3 tile -> read W3 ZA vertically
    load W1 temp -> gate -> W2 A-pack

2za_pair:
    ZA0/ZA1 accumulate W1
    ZA2/ZA3 accumulate W3
    read W1/W3 vertically
    gate -> W2 A-pack
```

这个版本减少了 W1 FP32 临时区的写回/读回，并共享 A 侧输入读取；代价是同一个 reduction loop 中同时读取 W1/W3 两套 B 侧权重。实际优劣需要目标机日志判断。

新增脚本：

```bash
FUXI_NOVA_PHASE6C_LOG_DIR=../logs_nova/phase6-c-fused-ablation \
FUXI_NOVA_DUMP_ROOT=dump/stage4_a/py_ref/latest \
FUXI_NOVA_WEIGHT_ROOT=. \
FUXI_NOVA_CPU_BIND=304-339 \
./scripts/run_phase6c_fused_ablation.sh
```

默认只跑 `k_tile=1024` 的四组合；如需扫更多 K tile，可设置：

```bash
FUXI_NOVA_PHASE6C_K_TILES="512 1024" \
./scripts/run_phase6c_fused_ablation.sh
```

注意：本轮本地只能验证 CMake 配置、脚本语法和非 SME target 的可构建性；`poly5`/`2za_pair` 的 ACLE streaming 兼容性和数值正确性必须由目标机 SME 编译运行确认。

目标机结果已拉取：

```text
logs_nova/phase6-c-fused-ablation/blocked-k1024-4za_alt-fast_rational.log
logs_nova/phase6-c-fused-ablation/blocked-k1024-4za_alt-poly5.log
logs_nova/phase6-c-fused-ablation/blocked-k1024-2za_pair-fast_rational.log
logs_nova/phase6-c-fused-ablation/blocked-k1024-2za_pair-poly5.log
docs/figures/phase6c_blocked_ffn_k_tile.svg
```

汇总：

| ZA strategy | Gate impl | baseline total | blocked total | fused total | fused speedup | fused vs blocked | fused TF/s | fused rmse/ref_std | nonfinite |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4za_alt` | `fast_rational` | `747.521ms` | `585.118ms` | `484.424ms` | `1.54x` | `1.21x` | `6.234` | `2.213844%` | `0` |
| `4za_alt` | `poly5` | `718.305ms` | `620.742ms` | `450.392ms` | `1.59x` | `1.38x` | `6.705` | `0.241939%` | `0` |
| `2za_pair` | `fast_rational` | `760.672ms` | `621.246ms` | `557.993ms` | `1.36x` | `1.11x` | `5.412` | `2.213844%` | `0` |
| `2za_pair` | `poly5` | `708.229ms` | `582.002ms` | `592.335ms` | `1.20x` | `0.98x` | `5.098` | `0.241939%` | `0` |

结论：

- `4za_alt + poly5` 是当前最佳组合，`450.392ms`，比同日志 baseline 快 `1.59x`，比 blocked helper 快 `1.38x`。
- `poly5` 相比 fast-rational 把 fused FFN 误差从 `2.213844%` 降到 `0.241939%`，且没有 NaN/Inf。
- `poly5` fused 误差低于普通 baseline 的 `0.283117%`，原因很可能是 fused worker 在 ZA FP32 accumulator 读出后直接做 SiLU/gate，最后才转 BF16 给 W2 A-pack；普通 baseline 先把 W1/W3 中间结果物化为 BF16。
- `2za_pair` 虽然把 `w1_colmajor_per_thread` 从 `256KiB` 降到 `0KiB`，但性能明显差于 `4za_alt`。它节省的是 A scratch 读取，代价是 B 侧 W1/W3 权重读取压力上升；在当前 workload 下 B 侧更关键。
- 后续生产化应优先接入 `4za_alt + poly5`，`fast_rational` 只保留为近似 SiLU ablation，`2za_pair` 暂时搁置。

### Phase 6C-B：新增 fused4za FFN streaming worker 初版

本轮开始实现真正的 fused streaming FFN worker。第一版选择更保守的 `4ZA W1/W3 交替`，而不是直接做 `2ZA W1 + 2ZA W3`：

```text
X block pack once
for FFN hidden K tile:
    4ZA compute W1 tile
    store W1 as FP32 col-major temp
    4ZA compute W3 tile
    read W3 ZA vertically
    streaming-safe SVE fast-rational gate with W1 FP32 temp
    write gate directly into W2 A-pack scratch
    W2 partial GEMM accumulates into FP32 C_accum
final bf16 store
```

新增 SME kernel 接口：

```text
include/fuxi_nova/kernels/sme_kernel.h
src/kernels/sme/sme_kernel.cpp

ffn_fused4za_gate_a_pack_range()
```

这个 worker 使用 `__arm_streaming __arm_new("za")` 包住 thread-owned M-block range，不再每个 M-block 或每个 K-block 反复进入 streaming helper。Gate 使用 streaming-safe SVE fast-rational SiLU，且直接写入 W2 A-pack scratch。

目标机编译确认：`svexpa_f32` 不能在 SME streaming mode 中调用，因此 fused worker 不能直接复用生产非 streaming 路径中的 `sve_fexpa` gate。当前版本改用与 `sve_fast_rational` ablation 同语义的截断 rational SiLU；这会带来更激进的近似误差，但能保持整个 FFN worker 不退出 streaming mode。

`ffn_dump_flow_bench` 新增第 13 个可选参数：

```text
fused_mode = none|fused4za
```

脚本 `scripts/run_phase6c_ffn_blocked.sh` 默认启用：

```text
FUXI_NOVA_PHASE6C_FUSED_MODE=fused4za
```

如需只跑 Phase6C-A helper 原型，可设置：

```bash
FUXI_NOVA_PHASE6C_FUSED_MODE=none
```

阶段判断：

- 如果 `fused4za_ffn_vs_py` 健康，说明 ZA 纵向读出、W1 FP32 col-major temp、gate-to-A-pack layout 和 W2 FP32 accumulation 的组合是正确的。
- 如果性能优于 Phase6C-A `blocked_k1024`，下一步做 `2ZA W1 + 2ZA W3` 对照版本。
- 如果性能不优，先不要否定 fused FFN；需要看成本是否来自 W1 FP32 temp 写入、fast-rational gate、或 W2 A-pack 写入。

目标机结果已拉取：

```text
logs_nova/phase6-c-fused4za/blocked-k256.log
logs_nova/phase6-c-fused4za/blocked-k512.log
logs_nova/phase6-c-fused4za/blocked-k1024.log
docs/figures/phase6c_blocked_ffn_k_tile.svg
```

汇总：

| k_tile | baseline total | blocked total | fused4za total | fused speedup | fused vs blocked | fused TF/s | fused rmse/ref_std | nonfinite |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `256` | `727.902ms` | `753.894ms` | `508.923ms` | `1.43x` | `1.48x` | `5.934` | `2.213845%` | `0` |
| `512` | `716.447ms` | `623.682ms` | `447.128ms` | `1.60x` | `1.39x` | `6.754` | `2.213847%` | `0` |
| `1024` | `697.821ms` | `607.981ms` | `439.345ms` | `1.59x` | `1.38x` | `6.874` | `2.213844%` | `0` |

结果判断：

- `fused4za` 方向成立：`k1024` 下同日志内从 baseline `697.821ms` 降到 `439.345ms`，约 `1.59x`；相比 Phase6C-A blocked `607.981ms` 也有 `1.38x`。
- `fused4za_output nonfinite=0`，说明 ZA 纵向读出、gate-to-A-pack layout 和 W2 FP32 accumulation 没有暴露明显 layout/数值错误。
- 误差口径必须单独说明：`fused4za_ffn_vs_py rmse/ref_std=2.2138%`，显著高于 baseline/blocked 的 `0.2831%`，主要来自 streaming worker 内只能使用 fast-rational SiLU，不能使用 `svexpa_f32` FEXPA。
- 该版本暂定位为“高性能 approximate-SiLU fused FFN ablation”，不直接替代默认高精度生产路径。
- 下一步建议做 `2ZA W1 + 2ZA W3` 对照版本，重点验证共享 A 读取和取消 W1 FP32 col-major temp 是否继续带来收益。

### Phase 6C-A：新增 Blocked FFN 原型，验证 FFN hidden 维度分块和 FP32 partial accumulation

本轮开始研究 FFN 的二维分块方案：

```text
Y = sum_j (silu(X @ W1_j) * (X @ W3_j)) @ W2_j
```

其中 `j` 是 FFN hidden 维度 block。这个方向比 Phase 6B 的 row blocking 更接近“减少中间张量物化、提高缓存局部性”的结构性优化。

关键设计判断：

- W2 的 K 维被拆开后，partial GEMM 不能先写 BF16 再相加，否则会引入额外舍入误差。
- 正确路径是 `C_accum_fp32 += Gate_j @ W2_j`，最后只做一次 BF16 转换。
- SME 可以支持这个口径：`svmopa_za32_bf16_m` 在 ZA 中做 FP32 累加；从 ZA 读出 `svfloat32_t` 后，用 SVE `svadd` 累加到 `float* C_accum`。

新增 SME kernel 边界：

```text
include/fuxi_nova/kernels/sme_kernel.h
src/kernels/sme/sme_kernel.cpp

gemm_4za_scratch_packed_b_strided_range()
gemm_4za_scratch_packed_b_accum_f32_range()
```

用途：

- `gemm_4za_scratch_packed_b_strided_range()`：从完整 packed B 中按列切出 W1/W3 的 FFN-hidden block，不需要运行时 repack W1/W3。
- `gemm_4za_scratch_packed_b_accum_f32_range()`：把 W2 partial GEMM 直接累加到 FP32 `C_accum`，不产生 BF16 partial output。

`ffn_dump_flow_bench` 新增 `blocked_k_tile` 参数，作为第 12 个可选参数：

```text
ffn_dump_flow_bench dump ... [numa_domain] [blocked_k_tile]
```

当 `blocked_k_tile=0` 时只运行原 baseline；当 `blocked_k_tile>0` 时额外运行 blocked FFN prototype。

新增脚本和文档：

```text
scripts/run_phase6c_ffn_blocked.sh
docs/phase6c_blocked_ffn.md
```

默认运行：

```bash
FUXI_NOVA_PHASE6C_LOG_DIR=../logs_nova/phase6-c \
FUXI_NOVA_DUMP_ROOT=dump/stage4_a/py_ref/latest \
FUXI_NOVA_WEIGHT_ROOT=. \
FUXI_NOVA_CPU_BIND=304-339 \
./scripts/run_phase6c_ffn_blocked.sh
```

默认 sweep：

```text
blocked_k_tile=256/512/1024
```

重要限制：

- 这只是 Phase 6C-A 诊断原型，不是最终 fused FFN kernel。
- 当前原型仍然对每个 K block 多次调用 SME helper，因此会包含反复 streaming transition 和函数边界开销。
- 如果原型很慢，不能直接否定 blocked FFN 思路；要看 `blocked_k_tile=512/1024` 是否接近 baseline，并判断开销是否来自 repeated helper calls。
- 真正的目标形态应是一个 streaming FFN worker：在一个 SME streaming 区域内完成 `W1/W3 slice -> gate -> W2 partial accumulate -> final store`。
- `C_accum` 可以保持 FP32；但如果 W2 继续走 BF16 SME MOPA，Gate 仍需作为 BF16 输入。可优化的是从 W1/W3 的 ZA FP32 结果读出后，用 SVE 直接生成 W2 A-pack layout，避免普通 row-major Gate 和后续 A-pack。
- “2ZA 算 W1、2ZA 算 W3”理论上可用于共享 A 侧读取和减少 streaming helper 调用，但它不是 W1/W3/W2 三个 GEMM 同时并行；W2 必须等待 `silu(W1) * W3` 形成后才能做 partial GEMM。
- 修正 `scripts/run_phase6c_ffn_blocked.sh`：默认 `FUXI_NOVA_ENABLE_NUMA=ON`。Phase 6C 默认 `numa_domain=8`，即使 `memory=ddr` 也会显式请求 DDR NUMA allocation；如果用 `NUMA=OFF` binary 运行会触发 `explicit DDR NUMA allocation requested` 错误。

目标机结果已拉取：

```text
logs_nova/phase6-c/blocked-k256.log
logs_nova/phase6-c/blocked-k512.log
logs_nova/phase6-c/blocked-k1024.log
docs/figures/phase6c_blocked_ffn_k_tile.svg
```

结果口径为 `block=0, repeat=1, threads=36, m_block=64, memory=ddr, numa_domain=8, FAST_SILU=OFF/reference_exp`。汇总：

| blocked_k_tile | baseline total | blocked total | speedup | blocked W1 | blocked W3 | blocked gate | blocked W2 accum | rmse/ref_std | nonfinite |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `256` | `690.086ms` | `729.935ms` | `0.95x` | `224.393ms` | `217.152ms` | `130.440ms` | `160.205ms` | `0.283106%` | `0` |
| `512` | `759.533ms` | `634.761ms` | `1.20x` | `191.401ms` | `190.083ms` | `137.169ms` | `138.653ms` | `0.283104%` | `0` |
| `1024` | `718.272ms` | `564.587ms` | `1.27x` | `148.370ms` | `160.066ms` | `150.362ms` | `119.401ms` | `0.283108%` | `0` |

阶段结论：

- Correctness 健康：blocked 输出与 PyTorch FFN dump 的 `rmse/ref_std` 和原 baseline 基本一致，且 `blocked_output nonfinite=0`。
- `blocked_k_tile=1024` 是当前最优点，同日志内比 baseline 快 `1.27x`。
- `blocked_k_tile=256` 变慢，说明过小 K block 会被 repeated SME helper calls、A scratch packing 和函数边界开销吞掉收益。
- 当前最强信号来自 W2：`k1024` 下 W2 partial accumulation 为 `119.4ms`，明显低于 baseline W2 约 `245.6ms`。
- 内存收益明确：baseline 需要物化 `ffn_w1=625MiB` 和 `ffn_w3=625MiB`，blocked 原型在 `k1024` 时只需要约 `640KiB/thread` scratch，36 线程约 `22.5MiB`。
- 下一步不应继续在 helper 拼装原型上做细碎优化，而应进入 Phase6C-B：写专用 fused streaming FFN worker，把 `W1/W3 slice -> streaming-safe SVE gate -> W2 A-pack scratch -> W2 FP32 accumulation` 放在一个 streaming 区域内。

### Phase 6B 结果：FFN row blocking 有小幅收益，W2-only 分块不是明确主线

本轮目标机 8p 日志：

```text
logs_nova/phase6-b/tile256-w2same-8p.log
logs_nova/phase6-b/tile384-w2same-8p.log
logs_nova/phase6-b/tile512-w2same-8p.log
logs_nova/phase6-b/tile768-w2same-8p.log
logs_nova/phase6-b/tile1024-w2same-8p.log
logs_nova/phase6-b/tile512-w264-8p.log
logs_nova/phase6-b/tile512-w2128-8p.log
logs_nova/phase6-b/tile512-w2256-8p.log
logs_nova/phase6-b/tile512-w2512-8p.log
docs/figures/phase6b_ffn_tile_rows_8p.svg
docs/figures/phase6b_ffn_w2_tile_rows_8p.svg
```

汇总结果：

| case | sweep | wall avg | wall max | FFN avg | W2 avg | W2 share |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `tile256-w2same` | full tile | `27.666s` | `28.025s` | `408.5ms/block` | `197.1ms/block` | `47.0%` |
| `tile384-w2same` | full tile | `27.007s` | `27.616s` | `388.4ms/block` | `175.9ms/block` | `44.0%` |
| `tile512-w2same` | full tile | `27.869s` | `28.242s` | `415.8ms/block` | `208.2ms/block` | `48.9%` |
| `tile768-w2same` | full tile | `27.302s` | `28.276s` | `401.2ms/block` | `187.3ms/block` | `45.8%` |
| `tile1024-w2same` | full tile | `28.450s` | `28.948s` | `437.3ms/block` | `228.7ms/block` | `51.4%` |
| `tile512-w264` | W2-only | `27.728s` | `28.339s` | `410.6ms/block` | `198.9ms/block` | `47.3%` |
| `tile512-w2128` | W2-only | `28.367s` | `28.541s` | `437.0ms/block` | `231.2ms/block` | `51.9%` |
| `tile512-w2256` | W2-only | `26.898s` | `27.349s` | `391.2ms/block` | `183.0ms/block` | `45.6%` |
| `tile512-w2512` | W2-only | `28.476s` | `28.894s` | `438.6ms/block` | `231.9ms/block` | `51.8%` |

阶段判断：

- 相比当前 `tile512-w2same`，`tile384-w2same` 的 wall 从 `27.869s` 降到 `27.007s`，约 `3.1%`；FFN 从 `415.8ms/block` 降到 `388.4ms/block`，W2 从 `208.2ms/block` 降到 `175.9ms/block`。这说明 FFN row tile 粒度确实会影响 W2 和总 FFN 性能。
- `tile512-w2256` 的 wall 最低，为 `26.898s`，比 `tile512-w2same` 快约 `3.5%`；但它的 FFN/W2 分项不如 `tile384-w2same`，且只比 `tile384-w2same` 快 `0.109s`，这个差距已经接近一次运行的机器波动范围。
- `w2_tile_rows=64/128/512` 都不理想，尤其 `128/512` 明显退化，说明把 W2 单独切得更碎并不是稳定收益来源；过多 W2 GEMM 调用和 A packing/函数边界开销会抵消甚至超过局部性收益。
- `tile1024` 明显退化，符合预期：每线程 FFN tile scratch 和 W2 活跃集过大，HBM/L2 局部性变差。
- 暂不建议把 `FFN_W2_TILE_ROWS=256` 固化为默认。更稳妥的下一步是保留默认 `FFN_W2_TILE_ROWS=0`，优先考虑把 `FUXI_NOVA_FFN_TILE_ROWS` 从 `512` 调整到 `384` 或对 `384/512-w2256` 做 repeat 验证。
- 从论文角度，Phase 6B 可以作为“tile 粒度影响 FFN/W2 局部性”的小优化结果；但它不是新的大收益主线。若继续深挖 FFN，下一阶段应考虑 W2 K-blocking 或 gate 输出直接生成 W2 A-pack layout。

### Phase 6B：新增 FFN W2 行分块诊断参数和 sweep 脚本

Phase 6A 后，`sve_fexpa` 已经把 FFN gate 降到约 `17ms/block`，FFN 的主要热点转移到 W2 GEMM。因此本轮新增一个低风险诊断参数，用来区分“W2 tile 行数过大”与“W2 本身 GEMM/权重读取仍是主瓶颈”：

```text
FUXI_NOVA_FFN_W2_TILE_ROWS=0|64|128|256|512...
--ffn-w2-tile-rows 0|64|128|256|512...
```

语义：

- 默认 `0` 表示保持原行为：W2 使用 `FUXI_NOVA_FFN_TILE_ROWS`。
- 非零时只在 tiled FFN 的非 gate-pack 路径生效：W1/W3/gate 仍按 `FFN_TILE_ROWS` 处理，gate 后的 W2 GEMM 再按 `FFN_W2_TILE_ROWS` 拆成更小 row chunks。
- 约束为 `m_block` 对齐，且 `FFN_W2_TILE_ROWS <= FFN_TILE_ROWS`。
- 该参数不改变数学结果，只改变 W2 GEMM 的 row blocking 粒度。

新增脚本和文档：

```text
scripts/run_phase6b_ffn_w2_tile_sweep.sh
docs/phase6b_ffn_w2_tile_sweep.md
```

默认 Phase6B 运行路径固定为当前推荐主优化组合：

```text
FlashAttention=1
Flash KV cache=1
Attention softmax=sve_fexpa_exp2
HBM workspace=1
FFN weight staging=1
Attention weight staging=1
Patch GEMM K-blocked=1, k_tile=1536
FFN gate impl=sve_fexpa
```

脚本默认生成两组 8p sweep：

```text
tile256/384/512/768/1024 + W2 same tile
base tile512 + W2 tile64/128/256/512
```

图表脚本新增 Phase6B 解析和输出：

```text
docs/figures/phase6b_ffn_tile_rows_8p.svg
docs/figures/phase6b_ffn_w2_tile_rows_8p.svg
```

阶段判断标准：

- 如果更小的 W2 row chunk 同时降低 `ffn_w2_avg_ms` 和 wall，说明 W2 当前 row tile 过大，可以固化 W2 独立 row blocking。
- 如果 W2 分项下降但 wall 不降，要优先怀疑额外 pack/kernel 调用开销或 rank spread 抵消收益。
- 如果 W2 分项也不降，则 Phase6B 后续应转向 W2 K-blocking 或预取策略，而不是继续缩小 row tile。

### Phase 6A 结果：推荐 `sve_fexpa` 作为 FFN gate 主路径，`sve_fast_rational` 保留为激进近似 ablation

本轮目标机结果：

```text
logs_nova/phase6-a/ffn-gate-sve-rational-1p.log
logs_nova/phase6-a/ffn-gate-sve-rational-8p.log
logs_nova/phase6-a/ffn-gate-sve-fexpa-1p.log
logs_nova/phase6-a/ffn-gate-sve-fexpa-8p.log
docs/figures/phase6a_ffn_gate_silu.svg
```

关键对比：

| 路径 | 8p wall avg | 8p wall max | 8p FFN avg | 8p gate avg | 1p mean_abs | 1p rmse | 1p rmse/ref_std | `bad_abs>0.1` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase 5C 主路径 | `30.877s` | `31.967s` | `528.50ms/block` | `169.26ms/block` | `0.5222` | `3.6114` | `0.008794%` | `43,668,913` |
| `sve_fast_rational` | `26.705s` | `27.563s` | `377.50ms/block` | `6.44ms/block` | `4.9148` | `23.0531` | `0.056136%` | `216,948,208` |
| `sve_fexpa` | `27.592s` | `28.011s` | `407.94ms/block` | `16.88ms/block` | `0.5235` | `3.6128` | `0.008798%` | `43,779,855` |

结论：

- 两个 SVE gate 实现都有效。`sve_fast_rational` 把 gate 从约 `169ms/block` 降到 `6.4ms/block`，`sve_fexpa` 降到 `16.9ms/block`。
- `sve_fast_rational` 的 wall 更快：8p 平均比 `sve_fexpa` 快约 `0.89s`。但它的最终输出误差明显更大，`rmse/ref_std` 从原主路径的 `0.008794%` 放大到 `0.056136%`，约 `6.4x`；`bad_abs>0.1` 也从约 `4.37e7` 增加到约 `2.17e8`。
- `sve_fexpa` 的最终误差几乎贴合 Phase 5C 原主路径：`rmse/ref_std` 为 `0.008798%`，与原主路径 `0.008794%` 基本相同；`mean_abs` 和 `bad_abs>0.1` 也只发生极小变化。
- 因此后续主优化路径建议使用 `FUXI_NOVA_FFN_GATE_IMPL=sve_fexpa`。它可以被叙述为“精度保持型 fast SiLU/FEXPA 优化”；`sve_fast_rational` 更适合作为“更激进近似、速度更高但误差更大”的 ablation。
- Phase 6A 后 gate 已不再是 FFN 主瓶颈。`sve_fexpa` 8p 下 `ffn_w2_avg_ms` 约 `195ms/block`，明显高于 gate 的 `17ms/block`，后续如果继续优化 FFN，应优先看 W2/GEMM 分块、权重访存、rank spread，而不是继续压 gate。

### Phase 6A：新增 FFN gate SiLU ablation，支持 FuxiCpp rational 与 SVE/FEXPA

本轮开始转向当前主路径最大的剩余热点之一：FFN 内部的 `silu(W1) * W3` gate。最新稳定 8p 主路径中，FFN gate 约为 `169ms/block`，30 层约 `5.08s`，已经比继续隐藏 attention weight staging copy 更值得优化。

新增运行时选项：

```text
--ffn-gate-impl scalar_selected|fast_rational|sve_fast_rational|sve_fexpa
FUXI_NOVA_FFN_GATE_IMPL=scalar_selected|fast_rational|sve_fast_rational|sve_fexpa
```

实现口径：

- `scalar_selected` 保持原有行为：使用编译期 `FUXI_NOVA_ENABLE_FAST_SILU` 选择 reference exp 或 fast poly5。
- `fast_rational` 复现 FuxiCpp 的 fast SiLU 语义，不是裸 `0.5 + x/(4+|x|)`，而是带截断：

```text
x >= 4  -> silu(x) = x
x <= -4 -> silu(x) = 0
else    -> silu(x) = x * (0.5 + x / (4 + |x|))
```

- `sve_fast_rational` 对上述 rational 公式做 SVE 向量化，直接处理 bf16 gate buffer。
- `sve_fexpa` 使用稳定分支的 SiLU：

```text
x >= 0: x / (1 + exp(-x))
x <  0: x * exp(x) / (1 + exp(x))
```

其中 `exp()` 使用前面 Phase 5C 验证过的 Arm FEXPA + 二阶残差近似。

约束：

- SVE gate 实现要求 `FUXI_NOVA_ENABLE_SVE=ON`；`run_one_step.sh` 和 `run_one_step_mpi.sh` 会在 `FUXI_NOVA_FFN_GATE_IMPL` 包含 `sve` 时自动打开 SVE build。
- 当前 SVE gate 只作用于默认的 tiled FFN 非 gate-pack 路径。`ffn_gate_pack=1` 与 `sve_fast_rational/sve_fexpa` 暂不组合，因为 gate-pack 路径直接写 W2 A-pack scratch，访存布局不同；此前 gate-pack 本身也没有稳定收益。

建议验证：

```bash
FUXI_NOVA_LOG_DIR=../logs_nova/phase6-a \
FUXI_NOVA_LOG_NAME=ffn-gate-rational-8p.log \
FUXI_NOVA_NUMA_LIST=8-15 \
FUXI_NOVA_FLASH_ATTENTION=1 \
FUXI_NOVA_FLASH_KV_CACHE=1 \
FUXI_NOVA_ATTENTION_SOFTMAX_IMPL=sve_fexpa_exp2 \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_FFN_WEIGHT_STAGE=1 \
FUXI_NOVA_ATTENTION_WEIGHT_STAGE=1 \
FUXI_NOVA_PATCH_GEMM_KBLOCKED=1 \
FUXI_NOVA_PATCH_GEMM_K_TILE=1536 \
FUXI_NOVA_FFN_GATE_IMPL=sve_fast_rational \
./scripts/run_one_step_mpi.sh
```

然后把 `FUXI_NOVA_FFN_GATE_IMPL` 换成 `sve_fexpa` 做对照。重点看：

- `ffn_gate_avg_ms`：直接衡量 gate 算子收益。
- `ffn_avg_ms`：确认 gate 收益是否传导到 FFN。
- `wall_ms/rank_max`：最终 MPI 同步收益。
- 1p correctness：确认 rational 近似是否会带来不可接受的最终 DIDA 误差。

### Phase 5C-C 复测：Attention weight staging 的 rank3 outlier 不可复现，可按机器瞬态不稳定处理

复测日志：

```text
logs_nova/phase5-c/fexpa-8p-attn-stage-new.log
docs/figures/phase5c_attention_stage_rerun.svg
```

新日志中 `attention_weight_stage=1` 没有复现上一轮 `rank=3 / NUMA=11 / HBM=27` 的严重退化。`rank=3` 本轮 wall 为 `30.889s`，与其他 rank 处于同一量级；上一轮 outlier 的 `52.571s` 可以视为机器状态或调度状态导致的瞬态异常，不纳入优化策略判断。

复测关键数据：

- `wall`：平均 `30.877s`，最小 `29.173s`，最大 `31.967s`，spread `2.794s`。
- `attention_avg_ms`：平均 `379.87ms/block`，spread `8.25ms/block`。
- `attention_projection_avg_ms`：平均 `84.75ms/block`，spread `3.17ms/block`。
- `attention_wo_projection_avg_ms`：平均 `30.00ms/block`，spread `0.60ms/block`。
- `attention_core_wall_avg_ms`：平均 `243.99ms/block`，spread `6.72ms/block`。

与无 attention staging 的 `fexpa-8p.log` 相比，复测的正常结论仍成立：

- `attention_avg_ms` 从 `439.67ms/block` 降到 `379.87ms/block`，约 `1.16x`。
- `QKV projection` 从 `124.96ms/block` 降到 `84.75ms/block`，约 `1.47x`。
- `Wo projection` 从 `49.69ms/block` 降到 `30.00ms/block`，约 `1.66x`。
- `attention_core_wall_avg_ms` 基本不变，说明收益主要来自权重读取/投影 GEMM，而不是 FlashAttention core。

阶段结论更新：

- `attention_weight_stage=1` 应继续作为有效优化保留。
- 之前 `rank3/NUMA11/HBM27` 的异常 run 不作为是否采用 attention staging 的依据。
- 后续论文/实验记录中应使用多次运行的稳定结果、rank 平均/中位数和 rank max 的组合口径，单次极端 outlier 只作为机器稳定性说明，不作为算法优化结论。

## 2026-05-22

### Phase 5C-C 结果：Attention weight staging 有正常收益，但本轮 8p 出现 NUMA11/HBM27 outlier

本轮对比了 FEXPA 生产路径下的 8p 日志：

```text
logs_nova/phase5-c/fexpa-8p.log
logs_nova/phase5-c/fexpa-8p-attn-stage.log
docs/figures/phase5c_attention_stage_outlier.svg
```

关键观察：

- `attention_weight_stage=1` 对正常 rank 是有效的：排除异常 `rank=3` 后，`attention_avg_ms` 从约 `439.3ms/block` 降到约 `381.4ms/block`，其中 `QKV projection` 从约 `125.1ms/block` 降到约 `84.7ms/block`，`Wo projection` 从约 `49.1ms/block` 降到约 `30.4ms/block`。
- 本轮异常进程是 `rank=3`，映射到 `NUMA=11 / HBM=27 / CPU=418-453`。该 rank 的 wall time 从 `32.245s` 退化到 `52.571s`，`block_chain_ms` 从 `30.566s` 退化到 `50.151s`。
- 退化不能用 attention staging 拷贝本身解释：`rank=3` 的 `attention_weight_stage_ms` 只有 `58.9ms`，远小于 wall 增量 `~20.3s`。
- `rank=3` 是整条计算路径一起变慢：`patch_embed total` 从 `1045.8ms` 到 `1393.5ms`，`attention_core_wall_avg` 从 `244.1ms/block` 到 `470.5ms/block`，`ffn_avg` 从 `514.8ms/block` 到 `847.6ms/block`，`ffn_gate_avg` 从 `169.2ms/block` 到 `323.9ms/block`。
- `softmax_thread_avg_ms` 本身变化很小：`195.0ms/block -> 201.4ms/block`，但 `softmax_thread_max_avg_ms` 从 `208.2ms/block` 放大到 `394.8ms/block`，说明更像 worker/rank 内部 straggler 或该 NUMA/HBM 状态异常，而不是 softmax 算法整体退化。
- attention staging 只把 workspace logical size 从 `9020.220 MiB` 增加到 `9038.220 MiB`，HBM physical capacity 仍为 `3392.000 MiB`，因此目前没有证据表明这是 HBM 容量溢出导致的退化。

阶段结论：

- `attention_weight_stage=1` 可以继续保留为 ablation：它确实减少了 Attention QKV/Wo 权重读取成本。
- 当前不应直接把本轮 8p 的 rank max 当成 attention staging 的真实收益或真实损失；本轮数据混入了 `NUMA11/HBM27` outlier。
- 下一步诊断建议是对同一配置做 rank/NUMA 归因：重复运行；使用 rank-to-NUMA offset；或者排除/替换 `NUMA11`，确认退化是跟随 `rank=3`、`NUMA11` 还是 `HBM27`。

### Phase 5C-B：FEXPA 接入生产 FlashAttention softmax

根据 `attention_softmax_fexpa.log` 的 microbench 结果，本轮将 `sve_fexpa_exp2` 接入 `fuxi_nova_one_step` 生产路径，作为新的 Attention softmax ablation 选项。默认仍保持 `prod_double`，避免无显式参数时改变基线。

修改范围：

```text
include/fuxi_nova/model_sme.h
src/model/sme_model.cpp
src/app/fuxi_nova_one_step.cpp
scripts/run_one_step.sh
scripts/run_one_step_mpi.sh
```

新增生产运行开关：

```text
--attention-softmax-impl prod_double|sve_poly_exp5|sve_poly_exp7|sve_fexpa_exp2
FUXI_NOVA_ATTENTION_SOFTMAX_IMPL=prod_double|sve_poly_exp5|sve_poly_exp7|sve_fexpa_exp2
```

实现口径：

- `AttentionSoftmaxImpl` 新增 `SveFexpaExp2`，从 app runtime 继续传递到 `AttentionCoreSmeArgs`。
- `sve_fexpa_exp2` 仍只允许在 `--flash-attention 1` 下使用；非 FlashAttention 路径没有实现对应 materialized softmax。
- 行内 probability 的 `exp(score-new_max)` 使用 Arm FEXPA + 二阶残差公式。
- online softmax 的标量 `alpha=exp(old_max-new_max)` 继续使用 scalar `poly_exp5`，因为它每行每 tile 只调用一次，不是主热点；为了单个标量进入 SVE/FEXPA 反而可能引入额外开销。
- `P_packed` 写入、`P` 清零、`O accumulator` 缩放和 PV GEMM 路径保持不变，便于只观察 exp 实现替换带来的生产收益。
- `run_one_step.sh` 和 `run_one_step_mpi.sh` 已经通过 `*sve*` 自动启用 `FUXI_NOVA_ENABLE_SVE=ON`，因此新选项不需要额外脚本逻辑。

建议目标机验证：

```bash
FUXI_NOVA_LOG_NAME=phase5c-fexpa-1p.log \
FUXI_NOVA_FLASH_ATTENTION=1 \
FUXI_NOVA_FLASH_KV_CACHE=1 \
FUXI_NOVA_ATTENTION_SOFTMAX_IMPL=sve_fexpa_exp2 \
FUXI_NOVA_ATTENTION_CORE_DETAIL_TIMING=1 \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_FFN_WEIGHT_STAGE=1 \
FUXI_NOVA_PATCH_GEMM_KBLOCKED=1 \
FUXI_NOVA_PATCH_GEMM_K_TILE=1536 \
FUXI_NOVA_CPU_BIND=304-339 \
./scripts/run_one_step.sh
```

8p 验证：

```bash
FUXI_NOVA_LOG_NAME=phase5c-fexpa-8p.log \
FUXI_NOVA_NUMA_LIST=8-15 \
FUXI_NOVA_FLASH_ATTENTION=1 \
FUXI_NOVA_FLASH_KV_CACHE=1 \
FUXI_NOVA_ATTENTION_SOFTMAX_IMPL=sve_fexpa_exp2 \
FUXI_NOVA_ATTENTION_CORE_DETAIL_TIMING=1 \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_FFN_WEIGHT_STAGE=1 \
FUXI_NOVA_PATCH_GEMM_KBLOCKED=1 \
FUXI_NOVA_PATCH_GEMM_K_TILE=1536 \
FUXI_NOVA_CHECK=0 \
FUXI_NOVA_BLOCK_SUMMARY=1 \
./scripts/run_one_step_mpi.sh
```

预期：

- microbench 中 FEXPA 比 `sve_poly_exp5` 的 `full` 模式快约 `1.10x`，生产中应主要反映到 `attention_core_detail` 的 `softmax_thread_avg_ms`。
- 因为生产 Attention 还包含 QK、PV、pack、清零和写 P，端到端收益预计不会大，合理预期是 8p step 再减少 `0.5s-1s` 量级。
- 如果生产收益低于预期，下一步不应继续堆更复杂的 exp，而应转向 `P_packed` 写入/PV 融合、FFN W2/权重 staging、Patch/Const Embed 的 im2col-to-pack 融合。

### Phase 5C-A 结果：FEXPA 比 SVE poly5 更快，正确性接近 SVE poly7

用户已拉取：

```text
logs_nova/phase5-a/attention_softmax_fexpa.log
```

补充图表：

```text
docs/figures/phase5c_fexpa_softmax.svg
docs/figures/phase5a_attention_softmax.svg
```

运行配置：

```text
threads=36 repeat=5 warmup=1 slices=3072
cpu_bind=304-339
cases=nomask,odd_mix,masked
impls=prod_double,float_expf,sve_poly_exp5,sve_poly_exp7,sve_fexpa_exp2
modes=full,math_only
sve=1 svcntw=16
```

正确性结论：

| case | impl | nonfinite | max_abs | rmse | max_rel | row_sum_max_abs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `nomask` | `sve_fexpa_exp2` | `0` | `1.117587e-08` | `4.970914e-10` | `9.314424e-07` | `3.119411e-07` |
| `masked` | `sve_fexpa_exp2` | `0` | `2.235174e-08` | `7.841018e-10` | `9.459901e-07` | `3.131292e-07` |

对比判断：

- FEXPA 没有出现非有限值，归一化后每行概率和误差仍为 `~3e-7`，是健康结果。
- FEXPA 的概率分布误差明显小于 `sve_poly_exp5`：`nomask rmse 4.97e-10 vs 2.82e-09`，`masked rmse 7.84e-10 vs 5.38e-09`。
- FEXPA 的误差接近 `sve_poly_exp7`：`nomask rmse 4.97e-10 vs 4.66e-10`，`masked rmse 7.84e-10 vs 7.17e-10`。这说明 Arm FEXPA 的二阶残差近似在当前 softmax 输入范围内足够稳定。

性能结论，`thread_avg_ms`：

| case | mode | double | SVE poly5 | SVE poly7 | FEXPA | FEXPA vs poly5 | FEXPA vs double |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `nomask` | `full` | `474.376ms` | `161.517ms` | `169.098ms` | `147.033ms` | `1.10x` | `3.23x` |
| `odd_mix` | `full` | `445.945ms` | `151.954ms` | `159.063ms` | `138.340ms` | `1.10x` | `3.22x` |
| `masked` | `full` | `243.238ms` | `85.080ms` | `88.839ms` | `77.036ms` | `1.10x` | `3.16x` |
| `nomask` | `math_only` | `412.180ms` | `123.446ms` | `131.174ms` | `109.719ms` | `1.13x` | `3.76x` |
| `odd_mix` | `math_only` | `387.173ms` | `116.097ms` | `123.446ms` | `103.161ms` | `1.13x` | `3.75x` |
| `masked` | `math_only` | `210.214ms` | `64.714ms` | `68.967ms` | `57.622ms` | `1.12x` | `3.65x` |

判断：

- FEXPA 相对 SVE poly5 的收益稳定在 `1.10x` 左右；在 `math_only` 中提升到 `1.12x-1.13x`，说明它确实降低了 exp/reduction 主数学路径成本。
- `full` 的提升比 `math_only` 小是正常的，因为 `full` 还包含 `P_packed` 写入、`P` 清零和 `O accumulator` 缩放，FEXPA 不能优化这些内存/非 exp 成本。
- 从生产路径预期看，FEXPA 替换当前 `sve_poly_exp5` 后，不应期待再次带来 Phase5B 那种 `~9s` 级收益；更现实的目标是把当前 8p softmax 分项再压缩约 `10%`，端到端可能是 `0.5s-1s` 级收益。
- 由于 FEXPA 的正确性接近 poly7、性能优于 poly5，下一步可以作为生产 softmax 的新 ablation 选项接入，例如 `--attention-softmax-impl sve_fexpa_exp2`。

### Phase 5C-A：新增 Arm FEXPA softmax microbench

本轮在 `attention_softmax_bench` 中新增 `sve_fexpa_exp2` 指数实现，用于单独评估 Arm FEXPA 对 FlashAttention online softmax 的收益，暂不进入生产路径。

实现口径：

```text
z = x / ln2 + 196735
k = z - 196735
r = x - k * ln2
scale = svexpa(reinterpret_u32(z))
exp(x) ~= scale * (1 + r * (c0 + c1*r))
```

关键说明：

- `svexpa()` 可以理解为硬件完成的 `2^(j/64)` lookup/指数构造，不是普通内存查表。
- 由于 `k` 被量化到 `1/64`，残差 `r` 的范围约为 `[-ln2/128, ln2/128]`，所以只用二阶多项式即可把残差误差压到很小。
- bench 中行内 probability 的 `exp(score-new_max)` 使用 FEXPA；online softmax 的标量 `alpha=exp(old_max-new_max)` 继续使用 scalar `poly_exp5`，避免为了单个标量调用 SVE 指令引入额外成本。
- `scripts/run_phase5a_attention_softmax_bench.sh` 已支持通过 `FUXI_NOVA_PHASE5A_IMPLS=...sve_fexpa_exp2` 自动启用 SVE 编译。
- `docs/phase5a_attention_softmax_bench.md` 和 `scripts/plot_perf_charts.py` 已加入 FEXPA 的运行说明和图表标签。

推荐目标机运行：

```bash
FUXI_NOVA_PHASE5A_LOG_NAME=attention_softmax_fexpa.log \
FUXI_NOVA_PHASE5A_MODES=full,math_only \
FUXI_NOVA_PHASE5A_IMPLS=prod_double,float_expf,sve_poly_exp5,sve_poly_exp7,sve_fexpa_exp2 \
FUXI_NOVA_REPEAT=5 \
FUXI_NOVA_WARMUP=1 \
FUXI_NOVA_CPU_BIND=304-339 \
./scripts/run_phase5a_attention_softmax_bench.sh
```

### Phase 5B fixed 结果：HBM/FFN staging 恢复后，8p 全流程降到 32.58s

用户已拉取修正后的 8p 组合日志：

```text
logs_nova/phase5-b/v1-8p-fixed.log
```

补充图表：

```text
docs/figures/phase5b_production.svg
```

关键配置已经对齐前面有效优化：

```text
SVE=ON MPI=ON FLASH_ATTENTION=ON
mpi_size=8 threads=36
ffn_weight_stage=1
hbm_workspace=1
patch_gemm_kblocked=1
patch_gemm_k_tile=1536
attention_softmax_impl=sve_poly_exp5
```

8p fixed 结果汇总：

| item | value |
| --- | ---: |
| `wall_ms` rank avg | `32.585s` |
| `block_chain_ms` rank avg | `30.889s` |
| `attention_avg_ms` rank avg | `457.792ms/block` |
| `attention_core_wall_avg_ms` rank avg | `260.045ms/block` |
| `softmax_thread_avg_ms` rank avg | `206.877ms/block` |
| `ffn_avg_ms` rank avg | `508.881ms/block` |
| `ffn_w1_avg_ms` rank avg | `97.894ms/block` |
| `ffn_w3_avg_ms` rank avg | `96.690ms/block` |
| `ffn_gate_avg_ms` rank avg | `170.064ms/block` |
| `ffn_w2_avg_ms` rank avg | `160.525ms/block` |

对比前一版错误配置：

| log | key config | wall | attention avg | FFN avg | W1 | W3 | gate | W2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `phase5-b/v1-8p.log` | `hbm_workspace=0`, `ffn_weight_stage=0` | `64.091s` | `533.026ms` | `1323.820ms` | `268.524ms` | `271.581ms` | `186.684ms` | `625.509ms` |
| `phase5-b/v1-8p-fixed.log` | `hbm_workspace=1`, `ffn_weight_stage=1` | `32.585s` | `457.792ms` | `508.881ms` | `97.894ms` | `96.690ms` | `170.064ms` | `160.525ms` |

判断：

- 上一版 8p FFN 退化的归因被确认：问题来自没有启用 HBM/FFN weight staging，而不是 SVE softmax。
- fixed 后 FFN 回到 `~509ms/block`，与 Phase4C `~513ms/block` 基本一致。
- fixed 版本比错误配置快约 `1.97x`：`64.091s -> 32.585s`。
- fixed 版本也明显优于 Phase4C `ktile1536-8p.log`：`41.661s -> 32.585s`，约 `1.28x`。主要收益来自 Attention：Phase4C 的 `attention_avg_ms=757.295ms`，fixed 后降到 `457.792ms`。
- Attention core 中 softmax 从 Phase4C 的约 `504.984ms` 降到 fixed 的 `206.877ms`，约 `2.44x`。这低于 microbench 中 `~2.8x` 的理想值，但考虑生产路径仍有 `tile_max`、`P_packed` 写入、PV/finalize 等非 exp 部分，结果合理。
- 当前 8p 下 block 内两大主瓶颈已经接近平衡：Attention `~458ms/block`，FFN `~509ms/block`。继续只优化单边会有收益递减，后续应优先挑选“对论文解释清楚且对全流程有 1~2s 级别潜在收益”的点。

下一步建议：

- Phase5C 可以实现 Arm FEXPA fast exp 版本，作为 `sve_fexpa_exp2` 或类似名字加入 `attention_softmax_bench` 和生产 softmax ablation。
- FEXPA 的收益上限不是把全流程再快 `2x`，而是进一步压缩当前 `~206.9ms/block` 的 softmax 分项。若 FEXPA 相对 `sve_poly_exp5` 再快 `1.2~1.5x`，全流程预计能再省约 `1~2s`。
- 如果 FEXPA 收益低于预期，下一步应看 `P_packed` 写入/PV 融合，或者 FFN GEMM 的 W2 路径，而不是继续堆更复杂的 exp 多项式。

### Phase 5B 结果分析：1p softmax 收益明确，8p FFN 退化来自未启用 HBM/FFN weight staging

用户已拉取：

```text
logs_nova/phase5-b/v1-baseline.log
logs_nova/phase5-b/v1-1p.log
logs_nova/phase5-b/v1-8p.log
```

1p 对比：

| log | softmax impl | wall | block_chain | block attention avg | block FFN avg | correctness |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `v1-baseline.log` | `prod_double` | `45.176s` | `43.142s` | `750.626ms` | `627.963ms` | `nonfinite=0`, `rmse/ref_std=0.008786693%` |
| `v1-1p.log` | `sve_poly_exp5` | `35.810s` | `33.790s` | `430.422ms` | `636.445ms` | `nonfinite=0`, `rmse/ref_std=0.008848485%` |

判断：

- 1p 路径符合预期：SVE polynomial softmax 将 Attention 平均耗时从约 `750.6ms/block` 降到 `430.4ms/block`，整步从 `45.18s` 降到 `35.81s`。
- FFN 在 1p 中基本没有变化：`627.963ms` vs `636.445ms`。这说明 `FUXI_NOVA_ENABLE_SVE=ON` 本身没有把 FFN 代码路径明显拖慢。
- 输出正确性仍健康：没有非有限值，`rmse/ref_std` 仍为 `0.009%` 量级，和 `prod_double` 基线非常接近。

8p 结果：

```text
logs_nova/phase5-b/v1-8p.log
```

关键配置：

```text
SVE=ON MPI=ON FLASH_ATTENTION=ON
mpi_size=8 threads=36
ffn_tiled=1 ffn_tile_rows=512
ffn_weight_stage=0
ffn_weight_prefetch=0
ffn_weight_prefetch_async=0
attention_weight_stage=0
hbm_workspace=0
flash_attention=1 flash_kv_cache=1
attention_softmax_impl=sve_poly_exp5
patch_gemm_kblocked=0
patch_gemm_k_tile=1536
```

8p Phase5B 汇总：

| item | value |
| --- | ---: |
| `wall_ms` rank avg | `64.091s` |
| `block_chain_ms` rank avg | `57.910s` |
| `attention_avg_ms` rank avg | `533.026ms` |
| `attention_core_wall_avg_ms` rank avg | `261.304ms` |
| `online_softmax_thread_avg_ms` rank avg | `206.170ms` |
| `ffn_avg_ms` rank avg | `1323.820ms` |
| `ffn_w1_avg_ms` rank avg | `268.524ms` |
| `ffn_w3_avg_ms` rank avg | `271.581ms` |
| `ffn_gate_avg_ms` rank avg | `186.684ms` |
| `ffn_w2_avg_ms` rank avg | `625.509ms` |

和之前最佳 8p 对比：

| log | key config | wall | attention avg | FFN avg | W1 | W3 | gate | W2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `phase4-c/ktile1536-8p.log` | `hbm_workspace=1`, `ffn_weight_stage=1`, `patch_gemm_kblocked=1` | `41.661s` | `757.295ms` | `512.700ms` | `100.286ms` | `99.458ms` | `173.063ms` | `158.342ms` |
| `phase5-b/v1-8p.log` | `hbm_workspace=0`, `ffn_weight_stage=0`, `sve_poly_exp5` | `64.091s` | `533.026ms` | `1323.820ms` | `268.524ms` | `271.581ms` | `186.684ms` | `625.509ms` |

结论：

- Phase5B 8p 的 FFN 退化主要不是 softmax 代码导致的，而是运行配置退回了 DDR 权重读取路径：`hbm_workspace=0` 且 `ffn_weight_stage=0`。
- 退化集中在 FFN 的三个 GEMM 分项，尤其是 W2：`158.342ms -> 625.509ms`，约 `3.95x`。`gate` 只从 `173.063ms` 到 `186.684ms`，变化很小。这说明瓶颈是 FFN GEMM 权重/内存路径，而不是 SiLU/gate 元素计算。
- 之前 Phase3/Phase4 已经证明 FFN weight staging 有决定性作用：无 staging 的 `phase3-e/baseline-tile512-8p.log` 中 FFN 平均约 `989.029ms`，启用 staging 的 `phase3-e/ffnstage-tile512-8p.log` 降到 `502.609ms`。
- Phase5B 的 FFN 比早期无 staging baseline 还慢，合理解释是 SVE softmax 把 Attention 缩短后，各 rank 更同步地进入 FFN，大量 FFN 权重读取更集中地打到同 die DDR 带宽；没有 HBM staging 时，FFN GEMM 更容易暴露权重读取带宽瓶颈。

下一轮建议直接复跑 8p 的组合配置，把 SVE softmax 和之前有效的 HBM/FFN staging 同时打开：

```bash
FUXI_NOVA_LOG_NAME=phase5b-sve-poly5-8p-hbm-ffnstage.log \
FUXI_NOVA_NUMA_LIST=8-15 \
FUXI_NOVA_FLASH_ATTENTION=1 \
FUXI_NOVA_FLASH_KV_CACHE=1 \
FUXI_NOVA_ATTENTION_SOFTMAX_IMPL=sve_poly_exp5 \
FUXI_NOVA_ATTENTION_CORE_DETAIL_TIMING=1 \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_FFN_WEIGHT_STAGE=1 \
FUXI_NOVA_PATCH_GEMM_KBLOCKED=1 \
FUXI_NOVA_PATCH_GEMM_K_TILE=1536 \
FUXI_NOVA_CHECK=0 \
FUXI_NOVA_BLOCK_SUMMARY=1 \
FUXI_NOVA_PATCH_EMBED_DETAIL=1 \
./scripts/run_one_step_mpi.sh
```

预期：

- 如果判断正确，FFN 应回到 `~500ms/block` 量级，Attention 应保持 Phase5B 的 `~530ms/block` 或更好。
- 8p 全流程应该接近或优于 Phase4C 的 `41.7s`，因为 Phase4C Attention 仍是 `~757ms/block`，而 Phase5B SVE softmax 已经把 Attention 降到 `~533ms/block`。
- 若 FFN 仍退化，再优先检查 `ffn_weight_stage=1` 是否确实出现在 app 配置行和 `ffn_timing_summary` 中，而不是继续优化 FFN kernel。

### Phase 5B：SVE polynomial softmax 接入生产 FlashAttention 路径

根据 Phase5A-C 的 microbench 结果，将 `sve_poly_exp5/sve_poly_exp7` 接入 `fuxi_nova_one_step` 生产路径。默认路径仍保持 `prod_double`，避免在没有显式 ablation 时改变基线正确性。

修改范围：

```text
CMakeLists.txt
include/fuxi_nova/model_sme.h
src/model/sme_model.cpp
src/app/fuxi_nova_one_step.cpp
scripts/compile.sh
scripts/run_one_step.sh
scripts/run_one_step_mpi.sh
```

新增生产运行开关：

```text
--attention-softmax-impl prod_double|sve_poly_exp5|sve_poly_exp7
FUXI_NOVA_ATTENTION_SOFTMAX_IMPL=prod_double|sve_poly_exp5|sve_poly_exp7
```

实现决策：

- `AttentionSoftmaxImpl` 从 `DecoderOneStepSmeRuntime` 逐层传递到 `AttentionCoreSmeArgs`，因此 `run_decoder_one_step_dida_direct()` 的完整生产路径可以选择 softmax 实现。
- `prod_double` 保留原逻辑：online softmax 中 `tile_max/new_sum/alpha` 使用 double `std::exp`，作为最高保守性基线。
- `sve_poly_exp5/sve_poly_exp7` 只在 FlashAttention 路径启用；如果没有 `--flash-attention 1`，程序会直接报错，避免 materialized attention 路径出现语义不一致。
- SVE 实现复用 Phase5A 的 range reduction + Horner polynomial + bit-scale `2^n` 方案，对每个 Flash tile 的 probability exp 做 `svfloat32_t` 向量化。
- `alpha = exp(old_max-new_max)` 仍是每行每 tile 一次的标量 polynomial；主要热点是每个 probability 元素的 exp，因此先不复杂化这部分。
- `tile_max` 和 `P_packed` 写入仍保持标量逻辑。这是有意保守接入，便于先验证 full-flow 正确性与收益；如果收益不足，再继续优化 max pass 和 P 写入/PV 融合。
- `scripts/run_one_step.sh` 和 `scripts/run_one_step_mpi.sh` 在检测到 `FUXI_NOVA_ATTENTION_SOFTMAX_IMPL` 包含 `sve` 时，会自动用 `FUXI_NOVA_ENABLE_SVE=ON` 重新编译。
- `scripts/compile.sh` 增加 `FUXI_NOVA_SVE_MARCH` 预检查；目标机环境不匹配时，会在 CMake 前直接报告当前编译器不支持 SVE march。
- `fuxi_nova_one_step` 会打印 `SVE=ON/OFF` 和 `attention_softmax_impl=...`，便于从日志确认实际运行路径。

需要目标机验证：

```bash
cd /root/shy/fuxi_nova
source /root/shy/fuxi_cpp/scripts-shy/kp.sourceme

FUXI_NOVA_LOG_NAME=phase5b-prod-double-1p.log \
FUXI_NOVA_FLASH_ATTENTION=1 \
FUXI_NOVA_FLASH_KV_CACHE=1 \
FUXI_NOVA_ATTENTION_SOFTMAX_IMPL=prod_double \
FUXI_NOVA_ATTENTION_CORE_DETAIL_TIMING=1 \
FUXI_NOVA_CHECK=1 \
FUXI_NOVA_CPU_BIND=304-339 \
./scripts/run_one_step.sh

FUXI_NOVA_LOG_NAME=phase5b-sve-poly5-1p.log \
FUXI_NOVA_FLASH_ATTENTION=1 \
FUXI_NOVA_FLASH_KV_CACHE=1 \
FUXI_NOVA_ATTENTION_SOFTMAX_IMPL=sve_poly_exp5 \
FUXI_NOVA_ATTENTION_CORE_DETAIL_TIMING=1 \
FUXI_NOVA_CHECK=1 \
FUXI_NOVA_CPU_BIND=304-339 \
./scripts/run_one_step.sh
```

8p 路径建议先不做最终 correctness，对比性能和分段计时：

```bash
FUXI_NOVA_LOG_NAME=phase5b-sve-poly5-8p.log \
FUXI_NOVA_NUMA_LIST=8-15 \
FUXI_NOVA_FLASH_ATTENTION=1 \
FUXI_NOVA_FLASH_KV_CACHE=1 \
FUXI_NOVA_ATTENTION_SOFTMAX_IMPL=sve_poly_exp5 \
FUXI_NOVA_ATTENTION_CORE_DETAIL_TIMING=1 \
FUXI_NOVA_CHECK=0 \
FUXI_NOVA_BLOCK_SUMMARY=1 \
./scripts/run_one_step_mpi.sh
```

预期判断口径：

- 如果接入符合 Phase5A 预期，`attention_core` 中的 online softmax 分项应明显下降。
- Phase4A 生产 detail 中 softmax 约为 `500ms/block` 量级；microbench 中 `sve_poly_exp5` 相对 `prod_double` 有约 `2.8x` 优势，因此生产中 softmax 有机会降到 `170~200ms/block` 附近。
- 真实 full-flow 收益会小于 softmax 分项收益，因为 QK/PV SME GEMM、FFN、Patch Embed 和 deconv 仍占主要时间。
- 即使 1p 最终 DIDA dump 正确，也应记录 `max_abs/max_rel/rmse` 是否相对 `prod_double` 有放大；若 `sve_poly_exp5` 放大明显，再测试 `sve_poly_exp7`。

本地验证：

```text
bash -n scripts/run_one_step.sh
bash -n scripts/run_one_step_mpi.sh
git diff --check
cmake/build non-SME fuxi_nova_one_step passed on local AppleClang
cmake/build non-SVE attention_softmax_bench passed on local AppleClang
```

### Phase 5A-C 结果分析：SVE polynomial exp 正确性健康且显著加速

用户已拉取 SVE polynomial exp 日志：

```text
logs_nova/phase5-a/attention_softmax_sve_poly.log
```

补充图表已更新：

```text
docs/figures/phase5a_attention_softmax.svg
```

运行确认：

```text
sve=1
svcntw=16
threads=36
slices=3072
modes=full,math_only
```

`full` 模式 `thread_avg_ms`：

| case | prod_double | float_expf | poly_exp5 | poly_exp7 | sve_poly_exp5 | sve_poly_exp7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `nomask` | 473.603ms | 449.141ms | 457.990ms | 521.540ms | 164.090ms | 171.858ms |
| `odd_mix` | 444.855ms | 421.913ms | 430.217ms | 489.591ms | 154.364ms | 161.678ms |
| `masked` | 242.317ms | 229.554ms | 233.922ms | 265.574ms | 85.915ms | 89.946ms |

相对 `float_expf/full` 和 `prod_double/full`：

| case | sve_poly_exp5 vs float | sve_poly_exp7 vs float | sve_poly_exp5 vs double |
| --- | ---: | ---: | ---: |
| `nomask` | 2.74x | 2.61x | 2.89x |
| `odd_mix` | 2.73x | 2.61x | 2.88x |
| `masked` | 2.67x | 2.55x | 2.82x |

`math_only` 进一步确认 SVE exp 主体有效：

| case | poly_exp5 math_only | sve_poly_exp5 math_only | speedup |
| --- | ---: | ---: | ---: |
| `nomask` | 400.502ms | 126.143ms | 3.18x |
| `odd_mix` | 376.152ms | 118.695ms | 3.17x |
| `masked` | 203.999ms | 65.805ms | 3.10x |

正确性：

| impl | case | nonfinite | max_abs | rmse | max_rel | row_sum_max_abs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `sve_poly_exp5` | `nomask` | 0 | `1.043e-07` | `2.823e-09` | `3.094e-06` | `3.328e-07` |
| `sve_poly_exp5` | `masked` | 0 | `1.602e-07` | `5.379e-09` | `3.100e-06` | `2.666e-07` |
| `sve_poly_exp7` | `nomask` | 0 | `1.118e-08` | `4.660e-10` | `8.936e-07` | `3.128e-07` |
| `sve_poly_exp7` | `masked` | 0 | `2.235e-08` | `7.175e-10` | `8.677e-07` | `3.144e-07` |

结论：

- 没有发现 softmax probability 层面的正确性问题：`nonfinite=0`，`sve_poly_exp5` 最大绝对误差为 `1e-7` 量级，`sve_poly_exp7` 为 `1e-8` 量级。
- `sve_poly_exp5` 是当前最值得生产化的候选。生产相关的 `odd_mix/full` 中，它比 `float_expf` 快 `2.73x`，比 `prod_double` 快 `2.88x`。
- `sve_poly_exp7` 精度更好但略慢；如果后续 full-flow 对 `sve_poly_exp5` 的误差敏感，可以把 `sve_poly_exp7` 作为保守备选。
- 与之前 `fast_exp_bits` 相比，`sve_poly_exp5` 同时更快且误差小得多：`odd_mix/full` 约 `154ms` vs `fast_exp_bits` 约 `222ms`，误差约 `1e-7` vs `1e-3`。
- 当前验证仍只是 synthetic score 的 softmax probability check。接入生产后必须继续用 Stage10-C dump 做最终输出对拍。

下一步：

- Phase5B 应优先把 `sve_poly_exp5` 接入生产 FlashAttention online softmax，并保留编译/运行开关。
- 接入后先跑 1p NUMA8，再跑 8p NUMA8-15，重点看 `attention_core/softmax` 是否按 microbench 下降。
- 若收益不足，再拆解 `tile_max`、bf16 score 转换和 `P_packed` scatter；若收益符合预期，再考虑 P 写入/PV 融合。

### Phase 5A-C：追加 SVE polynomial exp softmax bench

根据标量 `poly_exp5/poly_exp7` 结果，继续实现 SVE 版本，用于判断 polynomial exp 的真正上限是否来自向量化，而不是标量多项式本身。

修改范围：

```text
CMakeLists.txt
bench/attention_softmax_bench.cpp
scripts/run_phase5a_attention_softmax_bench.sh
scripts/plot_perf_charts.py
docs/phase5a_attention_softmax_bench.md
```

新增 impl：

```text
sve_poly_exp5
sve_poly_exp7
```

实现决策：

- `attention_softmax_bench` 现在支持 `FUXI_NOVA_ENABLE_SVE=ON`，portable bench 目标会在开启时使用 `FUXI_NOVA_SVE_MARCH` 编译。
- `sve_poly_exp5/7` 使用 `svfloat32_t` 对 `score-new_max` 做向量 range reduction、Horner polynomial、`2^n` bit-scale 和 `svaddv_f32` 求和。
- 当前 SVE 版本仍保留标量 `tile_max` 和标量 `P_packed` scatter 写入。这是有意的：先隔离“向量 exp 主体是否有效”，避免同时改 packed P layout 导致问题难以归因。
- `alpha = exp(old_max-new_max)` 仍用标量 polynomial，因为它每行每 tile 只计算一次，数量远小于 probability exp。
- check 路径对 `sve_poly_exp5/7` 使用同一套 SVE exp 计算 probability，并与 `prod_double` 对比。

目标机运行：

```bash
cd /root/shy/fuxi_nova
source /root/shy/fuxi_cpp/scripts-shy/kp.sourceme
FUXI_NOVA_PHASE5A_LOG_NAME=attention_softmax_sve_poly.log \
FUXI_NOVA_PHASE5A_MODES=full,math_only \
FUXI_NOVA_PHASE5A_IMPLS=prod_double,float_expf,poly_exp5,poly_exp7,sve_poly_exp5,sve_poly_exp7 \
./scripts/run_phase5a_attention_softmax_bench.sh
```

分析口径：

- 如果 `math_only` 下 SVE polynomial 明显快于标量 polynomial，说明 SVE exp 主体有效。
- 如果 `math_only` 快但 `full` 不快，说明剩余瓶颈主要是 `P_packed` 写入、bf16 score 转换或 max pass，而不是 exp 多项式本身。
- 如果 `sve_poly_exp5` 能在精度接近标量 `poly_exp5` 的同时快于 `float_expf`，才考虑生产化；否则短期 Phase5B 仍优先 `float_expf`。

### Phase 5A-B 结果分析：标量 polynomial exp 精度健康但性能不如 float_expf

用户已拉取 polynomial exp 日志：

```text
logs_nova/phase5-a/attention_softmax_poly.log
```

补充图表：

```text
docs/figures/phase5a_attention_softmax.svg
```

需要明确：当前 `poly_exp5/poly_exp7` 没有做 SIMD/SVE。它们是标量实现，每个 softmax 元素逐个执行 range reduction、多项式和 bit-scale。这个实验只验证“用手写标量 polynomial 替代 libm exp 是否有价值”，不是验证“向量化 polynomial exp”的上限。

`full` 模式结果：

| case | prod_double | float_expf | poly_exp5 | poly_exp7 | fast_exp_bits |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nomask` | 471.930ms | 450.851ms | 455.817ms | 520.485ms | 236.419ms |
| `odd_mix` | 443.586ms | 423.445ms | 428.217ms | 488.635ms | 222.168ms |
| `masked` | 243.345ms | 230.156ms | 232.826ms | 265.302ms | 121.380ms |

相对 `prod_double`：

| case | float_expf | poly_exp5 | poly_exp7 | fast_exp_bits |
| --- | ---: | ---: | ---: | ---: |
| `nomask` | 1.047x | 1.035x | 0.907x | 1.996x |
| `odd_mix` | 1.048x | 1.036x | 0.908x | 1.997x |
| `masked` | 1.057x | 1.045x | 0.917x | 2.005x |

正确性：

| impl | case | max_abs | rmse | max_rel | row_sum_max_abs |
| --- | --- | ---: | ---: | ---: | ---: |
| `float_expf` | `nomask` | `5.215e-08` | `1.567e-09` | `1.229e-06` | `1.100e-06` |
| `float_expf` | `masked` | `8.196e-08` | `2.301e-09` | `1.292e-06` | `1.203e-06` |
| `poly_exp5` | `nomask` | `1.043e-07` | `3.282e-09` | `3.651e-06` | `1.385e-06` |
| `poly_exp5` | `masked` | `1.602e-07` | `5.824e-09` | `3.811e-06` | `1.158e-06` |
| `poly_exp7` | `nomask` | `5.215e-08` | `1.571e-09` | `1.279e-06` | `1.094e-06` |
| `poly_exp7` | `masked` | `8.196e-08` | `2.299e-09` | `1.400e-06` | `1.212e-06` |

判断：

- `poly_exp5` 精度可接受，但速度不如 `float_expf`。生产相关的 `odd_mix/full` 中，`float_expf=423.445ms`，`poly_exp5=428.217ms`。
- `poly_exp7` 精度接近 `float_expf`，但明显更慢，`odd_mix/full=488.635ms`，甚至慢于 `prod_double=443.586ms`。
- 当前标量 polynomial 不值得进入生产路径。原因是它虽然避免 libm exp 调用，但每个元素引入 range reduction、取整、多个乘加和 bit-scale；没有 SIMD 时，这些标量操作没有击败目标机上的 `std::expf`。
- `fast_exp_bits` 仍接近 `2x`，但误差仍为 `1e-3~3e-3` 量级，不适合作为直接生产路径。

下一步建议：

- Phase5B 仍优先生产化 `float_expf` online softmax。
- 如果继续研究 polynomial exp，应直接做 SVE/SIMD 版本，而不是继续微调标量 polynomial。
- 更进一步可以研究 SVE minimax polynomial：用低阶、更小最大误差的多项式，并让 range reduction、polynomial、`2^n` 构造全部向量化。

### Phase 5A-B：追加 polynomial exp softmax bench

根据 Phase5A 结果，`float_expf` 虽然误差极小，但 `odd_mix/full` 只从 `445.965ms` 降到 `421.071ms`，收益约 `1.06x`；而 `fast_exp_bits` 虽有约 `2.03x`，但 probability 误差达到 `1e-3~3e-3`，不能直接生产化。因此本次在 `attention_softmax_bench` 中追加更保守的 polynomial exp 变体，用于测试速度和精度折中。

修改范围：

```text
bench/attention_softmax_bench.cpp
scripts/run_phase5a_attention_softmax_bench.sh
docs/phase5a_attention_softmax_bench.md
```

新增 impl：

```text
poly_exp5
poly_exp7
```

算法：

```text
x = n * ln2 + r,  r in [-ln2/2, ln2/2]
exp(x) = 2^n * exp(r)
exp(r) 使用 5 阶或 7 阶 Taylor polynomial 近似
2^n 使用 float exponent bits 构造，避免 std::ldexp
```

说明：

- softmax 中 `exp` 输入理论上都不大于 0，因此 polynomial 主要覆盖负半轴。
- 实现仍保留一般保护：`x <= -87.3365` 返回 `0`，`x >= 88.7228` 返回 `inf`。
- `poly_exp5` 预期更快但误差更大，`poly_exp7` 预期更准但稍慢。
- 默认 Phase5A 脚本现在会同时测试 `prod_double,float_expf,poly_exp5,poly_exp7,fast_exp_bits`。

目标机建议运行：

```bash
cd /root/shy/fuxi_nova
source /root/shy/fuxi_cpp/scripts-shy/kp.sourceme
FUXI_NOVA_PHASE5A_LOG_NAME=attention_softmax_poly.log \
./scripts/run_phase5a_attention_softmax_bench.sh
```

快速版本：

```bash
FUXI_NOVA_PHASE5A_LOG_NAME=attention_softmax_poly_full.log \
FUXI_NOVA_PHASE5A_MODES=full \
FUXI_NOVA_REPEAT=8 \
./scripts/run_phase5a_attention_softmax_bench.sh
```

判断标准：

- 如果 `poly_exp5/poly_exp7` 精度接近 `float_expf` 且速度明显更快，则下一步可优先生产化 polynomial softmax。
- 如果 polynomial 速度接近或慢于 `float_expf`，则不值得复杂化生产路径。
- 如果 `poly_exp5` 误差偏大但 `poly_exp7` 可接受，可考虑只保留 `poly_exp7` 或进一步研究 minimax polynomial。

### Phase 5A 结果分析：softmax 主瓶颈确认，下一步优先生产化 float exp

用户已拉取 Phase 5A 日志：

```text
logs_nova/phase5-a/attention_softmax_bench.log
```

本次将 Phase5A 解析和画图接入：

```text
scripts/plot_perf_charts.py
docs/figures/phase5a_attention_softmax.svg
```

并补充结果分析：

```text
docs/phase5a_attention_softmax_bench.md
```

运行配置：

```text
threads=36
repeat=5
warmup=1
slices=3072
cpu_bind=304-339
cases=nomask,odd_mix,masked
impls=prod_double,float_expf,fast_exp_bits
modes=full,no_zero,no_write,no_acc_scale,math_only
```

关键结果一：Phase5A 和生产 detail 同量级。

```text
Phase5A odd_mix/prod_double/full:
  wall_ms        = 451.403ms
  thread_avg_ms  = 445.965ms
  active_elements = 1,125,120,000
  melem_per_s    = 2492.5

生产路径参考:
  Phase4A 1p softmax_thread_avg_ms = 499.399ms
  Phase4A 8p softmax_thread_avg_ms = 约 510.5ms
  Phase4D 8p NUMA8-15 softmax_thread_avg_ms = 约 504-507ms
```

判断：microbench 比生产 detail 低约 `10%-13%`，但数量级一致。差距可能来自真实 QK 输出分布、前后 SME GEMM 对 scratch/cache 的扰动、以及计时口径差异。结论是 Phase5A 已经抓住当前 Attention core 的主瓶颈：scalar online softmax 的 max/sum/exp 主循环。

关键结果二：`float_expf` 低风险但收益有限。

| case | prod_double full | float_expf full | speedup |
| --- | ---: | ---: | ---: |
| `nomask` | 474.223ms | 448.270ms | 1.058x |
| `odd_mix` | 445.965ms | 421.071ms | 1.059x |
| `masked` | 244.295ms | 229.370ms | 1.065x |

`float_expf` 正确性：

| case | max_abs | rmse | max_rel | row_sum_max_abs |
| --- | ---: | ---: | ---: | ---: |
| `nomask` | `5.215e-08` | `1.567e-09` | `1.229e-06` | `1.100e-06` |
| `masked` | `8.196e-08` | `2.301e-09` | `1.292e-06` | `1.203e-06` |

判断：`float_expf` 的 probability 分布误差非常小，适合作为 Phase5B 的生产路径实验。预期端到端收益不会很大，但这是低风险、可解释的优化。

关键结果三：粗糙 fast exp 很快但误差过大。

| case | prod_double full | fast_exp_bits full | speedup |
| --- | ---: | ---: | ---: |
| `nomask` | 474.223ms | 233.520ms | 2.031x |
| `odd_mix` | 445.965ms | 219.345ms | 2.033x |
| `masked` | 244.295ms | 119.595ms | 2.043x |

`fast_exp_bits` 正确性：

```text
nomask max_abs=1.595e-03 rmse=7.800e-05 max_rel=4.317e-02
masked max_abs=2.933e-03 rmse=1.551e-04 max_rel=4.307e-02
```

判断：fast exp 证明了 exp 是当前 softmax 的大头，但这个 bit approximation 误差过大，不能直接生产化。如果后续继续研究 fast exp，应改成更保守的 range-reduced polynomial exp，并用 full model dump 对拍。

关键结果四：减少 `P_packed` 写入有价值，但不是第一优先级。

`odd_mix/prod_double` mode 拆分：

| mode | thread_avg_ms | 相对 full 节省 |
| --- | ---: | ---: |
| `full` | 445.965ms | 0.000ms |
| `no_zero` | 444.791ms | 1.174ms |
| `no_write` | 390.597ms | 55.368ms |
| `no_acc_scale` | 441.439ms | 4.525ms |
| `math_only` | 384.811ms | 61.154ms |

判断：

- `P_packed` 清零几乎无关紧要，只有约 `1.2ms/block`。
- `O accumulator` alpha 缩放也不是主问题，约 `4.5ms/block`。
- `P_packed` 写入有约 `55ms/block` 的成本，但 `math_only` 仍占 `full` 的 `86.3%`，说明主瓶颈仍然是 max/sum/exp。

下一步建议：

- Phase5B：在生产 FlashAttention online softmax 中加入 `float_expf` 路径，用编译选项或 runtime 参数控制，跑 1p NUMA8 与 8p NUMA8-15。
- Phase5C 或后续：如果 float path 端到端收益可复现，再考虑 SVE exp/reduction。
- 暂缓复杂 P/PV 融合，因为它牵涉 SME PV 输入 layout，工程风险比 float exp 更高。

### Phase 5A：Attention online softmax microbench

新增 Phase 5A 独立 benchmark，用于把当前 FlashAttention 路径中的 online softmax 单独测出来，避免直接在生产路径里盲目替换 exp 或改写 P layout。

新增文件：

```text
bench/attention_softmax_bench.cpp
scripts/run_phase5a_attention_softmax_bench.sh
docs/phase5a_attention_softmax_bench.md
```

新增 CMake target：

```text
attention_softmax_bench
```

设计口径：

- bench 固定采用生产 Attention 形状：`windows=128`、`heads=24`、`slices=3072`、`valid_tokens=625`、`padded_tokens=640`、`tile=128`、`head_dim=64`。
- bench 不依赖 SME，也不运行 QK/PV GEMM；它假设 QK 已经生成 `S_tile[128,128] BF16`，专门测试当前 FlashAttention online softmax 中的 `P tile 清零 / max-sum-exp / packed P 写入 / O accumulator alpha 缩放`。
- 默认 case 包括 `nomask`、`masked`、`odd_mix`。其中 `odd_mix` 与生产奇数 block 对齐：只对最后一行 latitude windows 加 shifted mask。
- 默认实现包括 `prod_double`、`float_expf`、`fast_exp_bits`。`prod_double` 对齐当前生产风格；`float_expf` 用于判断是否可安全降到 float exp；`fast_exp_bits` 只作为速度/误差边界，不直接推荐生产化。
- 默认 mode 包括 `full`、`no_zero`、`no_write`、`no_acc_scale`、`math_only`，用于拆分 softmax 成本来源。

目标机默认运行：

```bash
cd /root/shy/fuxi_nova
source /root/shy/fuxi_cpp/scripts-shy/kp.sourceme
./scripts/run_phase5a_attention_softmax_bench.sh
```

默认日志：

```text
logs_nova/phase5-a/attention_softmax_bench.log
```

这个阶段的预期判断标准：

- 若 `prod_double/full` 的 `thread_avg_ms` 与生产 Phase4A 的 `softmax_thread_avg` 同量级，则 bench 能代表当前主瓶颈。
- 若 `float_expf/full` 明显更快且 `phase5a_check` 误差可控，Phase5B 可以尝试生产 softmax float 化。
- 若 `no_write` 明显快于 `full`，后续应研究 softmax 直接输出 PV 需要的 packed layout，减少 `P_packed` 写流量。
- 若 `math_only` 与 `full` 接近，说明主要成本来自 exp/reduction，后续应优先做 SVE/向量化 exp。

### Phase 4D-A 结果分析：4p/8p 扩展健康，NUMA0 仍异常

用户已拉取 Phase 4D-A die sweep 日志：

```text
logs_nova/phase4-d/die-sweep/1die-4p-numa12-15.log
logs_nova/phase4-d/die-sweep/2die-8p-numa8-15.log
logs_nova/phase4-d/die-sweep/3die-12p-numa0-3_8-15.log
```

其中 3die 被手动停止，因此只能用于诊断 NUMA0/NUMA1 异常，不适合作为正常 12p 扩展性数据。新增图表：

```text
docs/figures/phase4d_die_sweep.svg
```

整体结果：

| 配置 | NUMA | 完成情况 | wall avg | wall min/max | block_chain avg | Attention avg/block | FFN avg/block | Patch total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1p 对照 | 8 | 1/1 | 38.670s | 38.670/38.670s | 37.554s | 728.9ms | 464.1ms | 565.3ms |
| 1die 4p | 12-15 | 4/4 | 40.840s | 40.521/41.210s | 39.187s | 749.6ms | 496.1ms | 1008.2ms |
| 2die 8p | 8-15 | 8/8 | 41.986s | 41.662/42.335s | 约 40.2s | 约 760ms | 约 519ms | 约 1043ms |
| 3die 12p | 0-3,8-15 | 11/12 | 41.680s | 40.591/43.879s | 约 40.0s | 约 756ms | 约 515ms | 约 1030ms |

说明：

- 2die 日志有 MPI stdout 交错，个别 rank 的 summary 行被拼接污染；`wall` 优先采用 `one_step_wall_avg_ms` 和 `nonfinite_dida_output last_wall_ms`，分项采用未污染的 summary 行均值。
- 3die 的 `rank0 -> NUMA0` 没有完成，只跑到 `block22`，并在多个 block 出现明显 FFN 长尾，例如 `block14 ffn_ms=1520.7ms`、`block18 ffn_ms=1493.5ms`、`block21 ffn_ms=1324.1ms`。
- 3die 的 `rank1 -> NUMA1` 虽然完成，但 wall 达到 `43.879s`，并在 `block28` 出现 `ffn_ms=1386.4ms`；这说明 NUMA0 异常可能会牵连同 die 或相邻资源，至少本轮不能把 3die 视作健康扩展。

4p 与 8p 对比：

```text
4p wall avg = 40.840s
8p wall avg = 41.986s
delta = +1.146s = +2.8%

4p Attention avg = 749.6ms/block
8p Attention avg = ~760ms/block
delta = +1.4%

4p FFN avg = 496.1ms/block
8p FFN avg = ~519ms/block
delta = +4.6%

4p Patch total = 1008.2ms
8p Patch total = ~1043ms
delta = +3.4%
```

判断：

- 4p 到 8p 的 per-rank 扩展是健康的，差距只有 `2.8%`。这比之前未做 HBM staging、未做 Patch K-blocking 时的多进程退化小得多。
- 1p 与 8p 的差距也已经缩小到约 `3s`：Phase 4C `K1536` 的 1p 为 `38.670s`，本轮 8p 为 `41.986s`。这支持用户判断：大量 HBM 利用和 Patch 大 K 分块后，同 die DDR 带宽竞争已经不是主导瓶颈。
- 当前主要耗时更像是 rank 内部计算/局部访存：Attention core 仍主要是 softmax，FFN 仍有 gate/W2 等 per-block 成本，Patch Embed 现在主要是 im2col 和 K-blocked GEMM 的本地工作集。
- HBM 带宽按 NUMA 独享，理论上受 1p/8p 影响应较小；本轮数据也与这个判断一致。但仍不能说 DDR 完全无关，因为 FFN weight staging、Patch im2col 输入读取、deconv、输出写回、NUMA duplication 失败时的权重读取，仍可能触发 DDR 或互连流量。
- 如果 NUMA0/NUMA1 问题不存在，按 4p/8p 和 3die 健康 rank 的表现推断，16p 的健康 per-rank wall 应大致在 `42s` 左右，保守估计 `42-43s`。但实际 16p 会包含 NUMA0/NUMA1，因此短期仍建议主线使用稳定的 NUMA8-15 做 8p 优化与论文图表，16p 作为机器异常诊断项单独说明。

后续策略：

- 先回到稳定 8p NUMA8-15 做主线优化，不再把 NUMA0/NUMA1 纳入性能判断。
- 后续每个优化仍保留 1p + 8p 两个主指标；如果 8p 相比 1p 只慢几秒，说明优化没有引入严重共享 DDR 竞争。
- 若后续要写 16p，可先等待机器/管理员确认 NUMA0/NUMA1 状态；否则论文里更稳妥的主图应使用 8p，16p 作为“受机器状态影响的扩展实验”。

### Phase 4D-A：full-die MPI sweep 运行入口

根据用户计划，新增 full-die MPI sweep，用于确认之前观察到的 rank/NUMA 不稳定是否来自其它用户或系统占用，并验证在“每个 die 被用满”的前提下 `4p/8p/12p/16p` 的 per-rank 性能是否接近。

新增脚本：

```text
scripts/run_phase4d_die_sweep.sh
```

默认 case：

```text
1die = NUMA 12-15      = 4p
2die = NUMA 8-15       = 8p
3die = NUMA 0-3,8-15   = 12p
4die = NUMA 0-15       = 16p
```

说明：用户消息中写的 `3die(0-4,8-15)` 会变成 13p，并且引入 NUMA4，不是干净的 3die full-die 对照。因此脚本默认采用 `0-3,8-15`。如需复现 13p 诊断组合，可以通过 `FUXI_NOVA_PHASE4D_THREE_DIE_NUMA_LIST=0-4,8-15` 覆盖。

默认运行路径使用当前主要优化组合：

```text
FFN tiled = 1
FFN packed-weight HBM staging = 1
FlashAttention = 1
Flash KV cache = 1
HBM workspace = 1
Patch GEMM K-blocking = 1
Patch GEMM K_TILE = 1536
Patch/Const Embed detail = 1
```

目标机运行：

```bash
cd /root/shy/fuxi_nova
source /root/shy/fuxi_cpp/scripts-shy/kp.sourceme
./scripts/run_phase4d_die_sweep.sh
```

默认日志：

```text
logs_nova/phase4-d/die-sweep/1die-4p-numa12-15.log
logs_nova/phase4-d/die-sweep/2die-8p-numa8-15.log
logs_nova/phase4-d/die-sweep/3die-12p-numa0-3_8-15.log
logs_nova/phase4-d/die-sweep/4die-16p-numa0-15.log
```

理论预期：

- 如果瓶颈主要来自每 NUMA 私有资源，例如 36 核、私有 L2、独享 HBM，并且每个 die 都被用满，那么 4p、8p、12p、16p 的 per-rank 时间应接近。
- 这个预期不是绝对的。每 die DDR 带宽、die 内/间互连、功耗/频率策略、OS jitter、MPI runtime、日志输出、NUMA duplication/local allocation 都可能让 16p 与 4p/8p 出现差异。
- 后续分析应按 rank->真实 NUMA 的 timeline 做图，重点看慢 rank 是否固定落在某些 NUMA/die，以及其它 rank 结束后剩余 rank 是否出现拖尾。

### Phase 4C-A 默认值调整：Patch GEMM K_TILE=1536

根据 Phase 4C-A 结果，Patch GEMM 本身在 `K_TILE=1536` 下最快：

```text
1p Patch GEMM: K1536 = 199.112ms
8p Patch GEMM: K1536 = 428.105ms/rank
```

本次将默认 Patch GEMM K tile 从 `1024` 调整为 `1536`，涉及：

```text
include/fuxi_nova/model_sme.h
src/app/fuxi_nova_one_step.cpp
scripts/run_one_step.sh
scripts/run_one_step_mpi.sh
scripts/run_phase4c_patch_gemm_kblocked.sh
docs/phase4c_patch_gemm_kblocked.md
```

注意：这次只调整 `K_TILE` 默认值；是否启用 `Patch GEMM K-blocking` 仍由 `FUXI_NOVA_PATCH_GEMM_KBLOCKED` 或 `--patch-gemm-kblocked` 控制。Phase 4D sweep 会显式打开该优化。

### Phase 4C-A 结果分析：K-blocking 修复 Patch GEMM 大 K 退化

用户已拉取 Phase 4C 日志：

```text
logs_nova/phase4-c/baseline-1p.log
logs_nova/phase4-c/baseline-8p.log
logs_nova/phase4-c/ktile{512,768,1024,1536,2048}-{1p,8p}.log
```

本次新增图表：

```text
docs/figures/phase4c_patch_gemm_kblocked.svg
```

聚合结果如下，8p 数据为 8 个 rank 的均值：

| 配置 | 1p wall | 1p Patch total | 1p Patch GEMM | 1p GEMM吞吐 | 8p wall avg | 8p Patch total | 8p Patch GEMM | 8p GEMM吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full-K | 39.495s | 1454.954ms | 1088.158ms | 1.555TF/s | 45.700s | 5081.399ms | 4480.824ms | 0.378TF/s/rank |
| K512 | 38.619s | 606.480ms | 239.214ms | 7.074TF/s | 42.079s | 1273.669ms | 673.318ms | 2.514TF/s/rank |
| K768 | 38.744s | 582.664ms | 216.538ms | 7.815TF/s | 41.258s | 1087.447ms | 488.625ms | 3.465TF/s/rank |
| K1024 | 38.696s | 569.330ms | 201.754ms | 8.388TF/s | 41.576s | 1057.267ms | 457.948ms | 3.697TF/s/rank |
| K1536 | 38.670s | 565.284ms | 199.112ms | 8.499TF/s | 41.661s | 1029.427ms | 428.105ms | 3.954TF/s/rank |
| K2048 | 38.910s | 574.742ms | 207.936ms | 8.139TF/s | 41.549s | 1107.240ms | 506.514ms | 3.345TF/s/rank |

核心判断：

- K-blocking 是有效优化。1p Patch GEMM 从 `1088.158ms` 降到 `199.112ms`，约 `5.46x`；8p Patch GEMM 从 `4480.824ms` 降到 `428.105ms`，约 `10.47x`。
- 8p 端到端 wall 从 `45.700s` 降到 `41.258s`，节省 `4.442s`；这是目前 Patch Embed 路径最明确的一次收益。
- 1p 端到端收益较小，从 `39.495s` 到 `38.670s`，节省 `0.825s`。原因是 1p 的主耗时仍在 30 个 SwinBlock；Patch Embed 只出现一次。
- `K_TILE=1536` 的 Patch GEMM 本身最快，1p `199.112ms`、8p `428.105ms`。`K_TILE=768` 的 8p wall 最低，但它的 Patch GEMM 不是最低，因此更可能受 block chain 抖动影响。默认值候选更倾向 `K_TILE=1536`，后续可用稳定 NUMA8-15 重跑确认。
- 优化后 Patch Embed 已经从 GEMM-dominated 转为 im2col-dominated。以 8p `K1536` 为例，`im2col=570.195ms`，`GEMM=428.105ms`；以 1p `K1536` 为例，`im2col=336.341ms`，`GEMM=199.112ms`。
- 结果验证了 Phase 4B 的 L2 working-set 判断。full-K A-pack scratch 为 `860.75KiB`，超过单核私有 `768KiB L2`；K-blocking 后有效 A-pack scratch 变为 `K_TILE*64*2B`，例如 `K1536=192KiB`、`K1024=128KiB`，显著更适合 L2 保活。

正确性：

- 1p 所有 K-blocked 版本均 `actual_nonfinite=0`，与 Stage10 reference 的 `rmse/ref_std` 在 `0.008745%~0.008836%`，与 full-K baseline 同量级。
- 8p 默认不做最终 reference 对拍，但各版本均输出 `nonfinite_dida_output=0`，同一 K_TILE 下各 rank checksum 一致。不同 K_TILE 的 checksum 不同是预期现象，因为 K-blocking 改变了 BF16/FP32 累加顺序。

本次还修正了后续日志输出口径：

- `patch_embed_timing_summary` 中 `a_pack_scratch_kib` 在 K-blocked Patch 路径下改为按 `K_TILE` 统计，而不是继续按完整 `K=6886` 统计。
- `const_nchw` 的 timing summary 不再继承 Patch GEMM 的 `patch_gemm_kblocked/patch_gemm_k_tile` 标记。

下一步建议：

- 将 Patch GEMM K-blocking 设为默认路径，默认 `K_TILE=1536`，并保留命令行/环境变量开关用于 ablation。
- Patch Embed 后续重点不再是单纯 GEMM 微调，而是 `DIDA-direct im2col -> A panel pack` 融合：当前仍完整物化 `patch_im2col`，写出量约 `1050.7MiB`，这已经成为新的主要慢项。
- HBM 对 Patch Embed 的优先级应低于 im2col/A-pack fusion。K-blocking 后 GEMM 已经较健康，单纯搬权重/中间块到 HBM 的收益可能不如减少一次 1GiB 级中间写入。

### Phase 4C-A：Patch GEMM K-blocking 纯 SME 实验入口

根据 Phase 4B 结果，Patch Embed 的主要慢项是 `Patch GEMM`：

```text
Nova 1p Patch GEMM = 945.955ms, 1.789 TF/s
Nova 8p Patch GEMM = 4577.098ms, 0.370 TF/s/rank
```

本次不引入 KBLAS fallback，而是新增 pure SME 的 K-blocked Patch GEMM 路径，用于验证 full-K A-pack 是否是主要瓶颈。

新增 SME kernel：

```text
fuxi_nova::kernels::sme::gemm_4za_kblocked_accum_packed_b_range()
fuxi_nova::model::sme::gemm_4za_kblocked_accum_packed_b_range()
```

算法结构：

```text
for each M block [m0, m0+64):
    zero fp32 C_acc[64,1536]
    for each K tile:
        pack A[m0:m0+64, k0:k0+K_TILE] -> A_scratch
        SME ZA partial = A_panel x B_panel
        C_acc += ZA partial
    bf16 C = convert(C_acc)
```

设计意义：

- 原 full-K A-pack scratch 为 `64*6886*2 = 860.75KiB`，超过单核私有 L2 `768KiB`。
- `K_TILE=1024` 时，A scratch 约 `128KiB`，C_acc 约 `384KiB`，当前 B j-tile 约 `32KiB`，核心活跃集约 `544KiB`，更符合 Flash/SME kernel 希望保活跃数据在 L2 的设计目标。
- 第一版仍然读取物化后的 `patch_im2col`，不融合 DIDA-direct im2col；这样可以把变量控制在 GEMM kernel 本身。

新增运行开关：

```text
--patch-gemm-kblocked 0|1
--patch-gemm-k-tile N

FUXI_NOVA_PATCH_GEMM_KBLOCKED=0|1
FUXI_NOVA_PATCH_GEMM_K_TILE=N
```

新增 workspace：

```text
patch_gemm_accum_scratch_raw = threads * m_block * hidden * sizeof(float)
```

默认 `36t, m_block=64, hidden=1536` 时约 `13.5MiB` DDR scratch，仅在 `patch_gemm_kblocked=1` 时分配。

新增脚本：

```text
scripts/run_phase4c_patch_gemm_kblocked.sh
```

默认 sweep：

```text
baseline full-K
K_TILE = 512, 768, 1024, 1536, 2048
1p + 8p
```

目标机推荐先跑最小验证：

```bash
cd /root/shy/fuxi_nova
source /root/shy/fuxi_cpp/scripts-shy/kp.sourceme
FUXI_NOVA_PHASE4C_RUN_8P=0 \
FUXI_NOVA_PHASE4C_K_TILES="1024" \
./scripts/run_phase4c_patch_gemm_kblocked.sh
```

完整 sweep：

```bash
./scripts/run_phase4c_patch_gemm_kblocked.sh
```

详细说明：

```text
docs/phase4c_patch_gemm_kblocked.md
```

## 2026-05-21

### Phase 4B 结果分析：Patch Embed 慢项确认在 Patch GEMM

用户已拉取 Phase 4B 日志：

```text
logs_nova/phase4-b/main-hbm-tile512-1p.log
logs_nova/phase4-b/main-hbm-tile512-8p.log
```

主路径整体结果：

```text
Nova 1p wall_avg = 39.080s
Nova 1p block_chain = 37.222s
Nova 1p attention_avg = 721.878ms/block
Nova 1p ffn_avg = 459.642ms/block

Nova 8p wall_avg = 46.738s
Nova 8p wall_min = 46.158s
Nova 8p wall_max = 47.069s
Nova 8p block_chain = 40.790s
Nova 8p attention_avg = 772.363ms/block
Nova 8p ffn_avg = 523.538ms/block
```

与 Phase 4A 相比，8p wall 从 `46.935s` 到 `46.738s`，基本处于同一水平；说明 `patch_embed_detail` 输出没有明显扰动主路径。1p patch 从 Phase 4A 的 `1568ms` 到本轮 `1314ms`，更像机器状态/运行抖动差异，不能视作代码收益。

Patch DIDA-direct 分项：

```text
Nova 1p patch_total = 1313.988ms
Nova 1p patch_im2col = 338.282ms
Nova 1p patch_gemm = 945.955ms
Nova 1p patch_bias = 8.664ms
Nova 1p patch_layernorm = 21.086ms
Nova 1p patch_gemm_share = 72.0%
Nova 1p patch_gemm_gflops = 1789.0 GF/s

Nova 8p patch_total = 5239.651ms
Nova 8p patch_im2col = 629.926ms
Nova 8p patch_gemm = 4577.098ms
Nova 8p patch_bias = 10.421ms
Nova 8p patch_layernorm = 22.207ms
Nova 8p patch_gemm_share = 87.4%
Nova 8p patch_gemm_gflops = 369.8 GF/s
```

Const Embed 对照：

```text
Nova 1p const_total = 47.354ms
Nova 1p const_gemm = 14.416ms
Nova 1p const_gemm_gflops = 8285.2 GF/s

Nova 8p const_total = 60.856ms
Nova 8p const_gemm = 23.842ms
Nova 8p const_gemm_gflops = 5036.9 GF/s
```

判断：

- Patch Embed 慢项已经确认是 `Patch GEMM`，不是 LayerNorm，也不是 bias。
- DIDA-direct im2col/preprocess 在 1p 为 `338ms`，8p 为 `630ms`，确实有优化空间，但不是主要瓶颈。
- `const_nchw` 的 GEMM 形状 `K=486`，1p 可达到 `8.29TF/s`，8p 仍有 `5.04TF/s`；同一 SME kernel 在小 K 下表现正常。
- `patch_dida_direct` 的 GEMM 形状 `K=6886`，1p 只有 `1.79TF/s`，8p 降到 `0.37TF/s/rank`。这说明问题高度集中在大 K Patch GEMM 与当前通用 SME kernel 的匹配性。
- 当前 `m_block=64` 时 A-pack scratch 为 `860.75KiB`，超过单核私有 L2 `768KiB`；Phase 4B 结果与此前“Patch GEMM K 过大、当前 kernel 无 K-blocking、A-pack/权重读取不友好”的判断一致。

与 FuxiCpp Stage17 对比：

```text
FuxiCpp17A 1p Patch Embed = 386.000ms
FuxiCpp17B 1p Patch Embed = 384.000ms
Nova 1p Patch Embed = 1313.988ms

FuxiCpp17A 16p Patch Embed = 997.750ms
FuxiCpp17B 16p Patch Embed = 973.062ms
Nova 8p Patch Embed = 5239.651ms
```

这说明 Patch Embed 是 Nova 当前相对 FuxiCpp 最薄弱的非 block 段。若 1p Patch Embed 能接近 FuxiCpp 的 `~386ms`，理论上可节省约 `0.93s`；若 8p Patch Embed 能接近 FuxiCpp 16p 的 `~1.0s`，可节省约 `4.2s`。

图表：

```text
docs/figures/phase4b_patch_embed_detail.svg
```

后续建议：

- 短期工程优先级：给 Patch Embed 做可选 KBLAS fallback，对比 `SME Patch GEMM` 与 `KBLAS Patch GEMM`。如果 KBLAS 能接近 FuxiCpp Stage17，先保留 fallback 作为生产路径，论文中解释为“对不适合当前手写 SME microkernel 的超大 K 卷积使用库 fallback”。
- 中期 SME 优化方向：做 Patch-specific K-blocked GEMM。当前通用 kernel 以 full-K A-pack 为前提，`K=6886` 会让 A scratch 超 L2；真正的 SME 解法需要重构为 K panel / N panel / FP32 partial accumulation 的 blocked kernel，而不是简单改 `m_block`。
- 低优先级优化：DIDA-direct im2col/preprocess 可继续优化，但即使 1p 完全消掉 `338ms`，也不如解决 `946ms` Patch GEMM 重要；8p 下同理。

### Phase 4B：Patch Embed detail 诊断入口

根据 Phase 4A 与 FuxiCpp Stage17 对比，Nova 当前 `Patch Embed` 是明显薄弱项：

```text
Nova Phase4A 1p Patch Embed = 1568.243ms
FuxiCpp Stage17A 1p Patch Embed = 386.000ms
FuxiCpp Stage17B 1p Patch Embed = 384.000ms
```

本次新增 Patch/Const Embed 分段输出，目标是确认 Nova 慢在：

```text
DIDA-direct im2col/preprocess
SME GEMM
bias
LayerNorm
```

新增运行时开关：

```text
--patch-embed-detail 0|1
FUXI_NOVA_PATCH_EMBED_DETAIL=0|1
```

开启后每轮输出两行：

```text
rank=<r> patch_embed_timing_summary iter=<i> label=patch_dida_direct ...
rank=<r> patch_embed_timing_summary iter=<i> label=const_nchw ...
```

关键字段：

```text
total_ms
im2col_ms
gemm_ms
bias_ms
layernorm_ms
im2col_share
gemm_share
layernorm_share
tokens
hidden
k_padded
m_block
gemm_gflop
gemm_gflops
im2col_write_mib
hidden_tensor_mib
a_pack_scratch_kib
private_l2_kib
```

对比实现差异：

- FuxiCpp 的 Stage17 `Patch Embed` 计时从 `Transformer::forward()` 中的 `patch_embed_->forward(input, h0, stream)` 开始，输入已经是模型内部输入张量。
- FuxiCpp `CubeEmbed/PatchEmbed` 内部调用 GEMM-based `Conv2d`：`im2col_cpu<bf16>() -> cblas_bgemm() -> add_bias_and_format() -> reorder -> LayerNorm`。
- Nova 的 `run_patch_embed_from_dida_direct()` 计时包含 `DIDA70 + forcing -> Fuxi85 channel mapping -> q/tp/ws10m 处理 -> mean/std normalize -> channel_mask reset -> bf16 im2col -> SME GEMM -> bias -> LayerNorm`。
- 因此 Nova 的 `patch_embed` 口径天然更重，但 `1568ms` 对 `384~386ms` 的差距仍然过大，需要拆分后判断是否有实现级瓶颈。

当前重点怀疑：

- Nova Patch GEMM 的形状是 `[80000,6886] x [6886,1536]`，默认 `m_block=64` 时每线程 A-pack scratch 约 `64*6886*2 = 881KiB`，已经超过单核私有 L2 `768KiB`。
- FuxiCpp 使用 KBLAS `cblas_bgemm`，库内部很可能对大 K 维做了 blocking；Nova 当前通用 SME GEMM 没有 K-blocking，所以 Patch Embed 可能是当前 GEMM kernel 最不友好的形状之一。
- 当前 4ZA SME kernel 的基本行 tile 是 `4*VL`，920F 上通常对应 64 行，因此不能简单把 `m_block` 改成 32；如果 detail 证明 GEMM 是主因，后续应做 patch-specific K-blocked kernel 或 KBLAS fallback。

新增脚本：

```text
scripts/run_phase4b_patch_embed_detail.sh
```

推荐目标机运行：

```bash
cd /root/shy/fuxi_nova
source /root/shy/fuxi_cpp/scripts-shy/kp.sourceme
./scripts/run_phase4b_patch_embed_detail.sh
```

可选 DDR workspace 对照：

```bash
FUXI_NOVA_PHASE4B_RUN_DDR=1 \
./scripts/run_phase4b_patch_embed_detail.sh
```

详细说明见：

```text
docs/phase4b_patch_embed_detail.md
```

### Phase 4A 结果分析：Attention core 主要瓶颈是 online softmax，Nova 相比 FuxiCpp 的薄弱项转向 FFN 与 Patch Embed

用户已拉取 Phase 4A 主路径日志：

```text
logs_nova/phase4-a/main-tile512-1p.log
logs_nova/phase4-a/main-tile512-8p.log
```

本次对比同时参考 FuxiCpp Stage17：

```text
logs/stage17a/9km-1p-rankfile-bf16.log
logs/stage17a/9km-16p-rankfile-bf16.log
logs/stage17b/9km-1p-rankfile-bf16.log
logs/stage17b/9km-16p-rankfile-bf16.log
```

Nova Phase 4A 主路径结果：

```text
Nova 1p wall_avg = 39.606s
Nova 1p block_chain = 37.471s
Nova 1p attention_avg = 726.788ms/block
Nova 1p attention_core_wall = 557.065ms/block
Nova 1p ffn_avg = 462.333ms/block
Nova 1p patch_embed = 1568.243ms
Nova 1p deconv_total = 439.896ms

Nova 8p wall_avg = 46.935s
Nova 8p wall_min = 46.236s
Nova 8p wall_max = 47.686s
Nova 8p block_chain = 41.014s
Nova 8p attention_avg = 772.266ms/block
Nova 8p attention_core_wall = 569.548ms/block
Nova 8p ffn_avg = 531.611ms/block
Nova 8p patch_embed = 5211.086ms
Nova 8p deconv_total = 534.141ms
```

Attention core deep-detail 结论：

```text
Nova 1p attention_core_wall = 557.065ms/block
Nova 1p input_pack = 10.294ms
Nova 1p qk = 11.301ms
Nova 1p softmax_total = 499.399ms
Nova 1p pv_total = 19.753ms
Nova 1p softmax/core_wall = 89.6%

Nova 8p attention_core_wall = 569.548ms/block
Nova 8p input_pack = 9.583ms
Nova 8p qk = 10.749ms
Nova 8p softmax_total = 510.482ms
Nova 8p pv_total = 19.576ms
Nova 8p softmax/core_wall = 89.6%
```

判断：

- 当前 FlashAttention core 的主要瓶颈已经非常明确：不是 QK SME GEMM、PV SME GEMM，也不是 Q/K/V packing，而是 online softmax 的 max/sum/update、指数计算和 P-packed 写入路径。
- 继续优化 QK/PV kernel 或 Q/K/V packing 的收益上限较低；即使完全消掉 `qk + pv + input_pack`，1p 每个 block 也只释放约 `41ms`，而 softmax 单项接近 `500ms/block`。
- 这说明 Phase 2D/Phase 4A 的 FlashAttention 路径已经把 GEMM 部分压得足够低，后续 Attention 继续优化应优先考虑 softmax 向量化、mask 专门化、P materialization 消除或更激进的 streaming PV 设计。

与 FuxiCpp Stage17 的对比：

```text
FuxiCpp17A 1p run_time = 38.096s
FuxiCpp17B 1p run_time = 38.307s
Nova 1p wall_avg = 39.606s

FuxiCpp17A 1p Attention = 728.867ms/block
FuxiCpp17B 1p Attention = 731.767ms/block
Nova 1p Attention = 726.788ms/block

FuxiCpp17A 1p Attention Tiling = 563.667ms/block
FuxiCpp17B 1p Attention Tiling = 565.667ms/block
Nova 1p Attention Core = 557.065ms/block

FuxiCpp17A 1p MLP = 253.833ms/block
FuxiCpp17B 1p MLP = 255.300ms/block
Nova 1p FFN = 462.333ms/block

FuxiCpp17A 1p Patch Embed = 386.000ms
FuxiCpp17B 1p Patch Embed = 384.000ms
Nova 1p Patch Embed = 1568.243ms

FuxiCpp17A 1p Pred Layer = 1318.000ms
FuxiCpp17B 1p Pred Layer = 1313.000ms
Nova 1p Deconv Total = 439.896ms
```

对比结论：

- Nova 的 Attention 已经与 FuxiCpp Stage17 持平，甚至在 1p 上略快：`726.788ms/block` 对 `728.867~731.767ms/block`。
- Nova 的 Attention Core 也略快于 FuxiCpp 的 Attention Tiling：`557.065ms/block` 对 `563.667~565.667ms/block`。
- Nova 当前最明显薄弱项是 FFN：`462.333ms/block` 对 FuxiCpp `253.833~255.300ms/block`，单 block 慢约 `207~209ms`，30 个 block 约损失 `6.2s`。
- Nova 第二个明显薄弱项是 Patch Embed：`1568ms` 对 FuxiCpp `384~386ms`，单次前处理约损失 `1.18s`；8p 下 Nova Patch Embed 达到 `5211ms`，也明显偏高。
- Nova 的反卷积/预测层明显优于 FuxiCpp：`upper_deconv + lower_deconv = 439.896ms`，而 FuxiCpp `Pred Layer` 约 `1.31s`。
- Nova 8p 与 FuxiCpp 16p 不能直接当成同进程数对比；但在当前稳定的 NUMA8-15 8p 策略下，Nova `46.935s` 已明显低于 FuxiCpp Stage17 16p 的 `59.4s` 左右。

图表：

```text
docs/figures/phase4a_attention_core_detail.svg
```

后续建议：

- 如果目标是缩小与 FuxiCpp Stage17 的差距，优先做 Patch Embed detail 与 FFN gap diagnosis，而不是继续深挖 QK/PV。
- Patch Embed 是一个孤立阶段，`1.57s` 对 `0.38s` 的差距非常异常，适合先拆 `im2col/GEMM/reorder/output cast` 细项，确认是否存在实现路径或 layout 选择问题。
- FFN 是 block 内最大的结构性差距，应对照 FuxiCpp Stage17 与 Op_new 的 FFN 路径，重点检查 W1/W3/W2 SME kernel 形状、packed weight layout、HBM staging、gate/SILU 写回与 W2 输入 layout。
- Attention 的下一步优化应作为独立论文点推进，方向是 softmax，而不是当前已经很小的 SME GEMM 部分。

### Phase 4A：Attention core deep-detail 诊断入口

根据 Phase 3E-A 结果，当前主路径中 `attention_core_wall` 约 `563ms/block`，已经成为与 FFN 同等级的主要瓶颈。Phase 4A 不改变默认计算语义，目标是先把 FlashAttention core 内部拆开计时，避免继续把 `attention_core_wall` 当成一个黑盒。

设计决策：

- 新增运行时开关：

```text
--attention-core-detail-timing 0|1
FUXI_NOVA_ATTENTION_CORE_DETAIL_TIMING=0|1
```

- 默认值为 `0`，普通性能路径不启用新增细粒度计时，避免额外 `Clock::now()` 干扰默认性能测试。
- Phase 4A 脚本会显式设置 `FUXI_NOVA_ATTENTION_CORE_DETAIL_TIMING=1`。
- 原有 `attention_timing_summary` 保持兼容；新增独立聚合行：

```text
rank=<r> attention_core_timing_summary iter=<i> ...
```

新增/细化的 Flash core 统计：

```text
core_wall_avg_ms
core_even_wall_avg_ms
core_odd_wall_avg_ms
input_pack_thread_avg_ms
q_pack_thread_avg_ms
kv_pack_thread_avg_ms
qk_thread_avg_ms
p_zero_thread_avg_ms
online_softmax_thread_avg_ms
softmax_thread_avg_ms
softmax_even_thread_avg_ms
softmax_odd_thread_avg_ms
p_pack_thread_avg_ms
pv_gemm_thread_avg_ms
pv_accumulate_thread_avg_ms
finalize_thread_avg_ms
pv_thread_avg_ms
worker_thread_avg_total_ms
masked_slices_avg
flash_q_tiles_avg
flash_kv_tiles_avg
flash_active_pv_tiles_avg
flash_skipped_pv_tiles_avg
slowest_core_block
slowest_core_wall_ms
```

字段解释：

- `q_pack_thread_avg_ms`: canonical Q tile 到 SME A-pack 的时间；若未来启用 QKV prepack，该项应趋近 0。
- `kv_pack_thread_avg_ms`: B3 KV cache 中 K/V tile pack 时间，或非 cache 路径中的逐 tile K/V pack 时间。
- `qk_thread_avg_ms`: QK tile GEMM 时间。
- `p_zero_thread_avg_ms`: 每个 QK tile 前清零 `P packed tile` 的时间。
- `online_softmax_thread_avg_ms`: online softmax 的 max/sum/update、exp 和 P-packed 写入时间。
- `softmax_thread_avg_ms`: `p_zero + online_softmax`，用于兼容此前 softmax 口径。
- `pv_gemm_thread_avg_ms`: P tile 乘 V tile 的 SME GEMM 时间。
- `pv_accumulate_thread_avg_ms`: PV partial 结果累加到 `flash_o_acc` 的时间。
- `finalize_thread_avg_ms`: 每个 Q tile 最后除以 row sum 并写回 bf16 O 的时间。
- `pv_thread_avg_ms`: `pv_gemm + pv_accumulate + finalize`，用于兼容此前 PV 口径。

代码变更：

- `include/fuxi_nova/model_sme.h`
  - `AttentionCoreSmeTimings` 增加 Flash core 细分字段和 tile 计数。
  - `AttentionCoreSmeArgs`、`AttentionPipelineSmeArgs`、`SwinBlockSmeArgs`、`SwinBlockChainSmeArgs`、`DecoderOneStepSmeRuntime` 增加 detail timing 开关传递字段。
- `src/model/sme_model.cpp`
  - FlashAttention core 内部将 `input_pack` 拆为 `q_pack/kv_pack`。
  - 将 softmax 拆为 `p_zero/online_softmax`。
  - 将 PV 拆为 `pv_gemm/pv_accumulate/finalize`。
  - 这些新增分段只在 `detail_timing=1` 时启用；默认路径仍只保留原有大项计时。
- `src/app/fuxi_nova_one_step.cpp`
  - CLI 支持 `--attention-core-detail-timing`。
  - `block_summary=1` 时新增 `attention_core_timing_summary`。
  - `block_detail=1` 的 `block_timing_deep` 也追加对应细分字段。
- `scripts/run_one_step.sh` 和 `scripts/run_one_step_mpi.sh`
  - 支持 `FUXI_NOVA_ATTENTION_CORE_DETAIL_TIMING` 并传递到生产入口。
- 新增 `scripts/run_phase4a_attention_core_detail.sh`，默认运行当前推荐主路径：

```text
ffn_tiled=1
ffn_tile_rows=512
ffn_weight_stage=1
attention_weight_stage=0
flash_attention=1
flash_qkv_prepack=0
flash_kv_cache=1
hbm_workspace=1
attention_core_detail_timing=1
```

推荐目标机运行：

```bash
cd /root/shy/fuxi_nova
source /root/shy/fuxi_cpp/scripts-shy/kp.sourceme
FUXI_NOVA_PHASE4A_RUN_1P=1 \
FUXI_NOVA_PHASE4A_RUN_8P=1 \
./scripts/run_phase4a_attention_core_detail.sh
```

只跑 8p 可用：

```bash
FUXI_NOVA_PHASE4A_RUN_1P=0 \
FUXI_NOVA_PHASE4A_RUN_8P=1 \
./scripts/run_phase4a_attention_core_detail.sh
```

如需同时观察 Phase 3E 的 combo 路径：

```bash
FUXI_NOVA_PHASE4A_RUN_COMBO=1 \
./scripts/run_phase4a_attention_core_detail.sh
```

预期输出日志：

```text
logs_nova/phase4-a/main-tile512-1p.log
logs_nova/phase4-a/main-tile512-8p.log
logs_nova/phase4-a/combo-tile512-1p.log   # optional
logs_nova/phase4-a/combo-tile512-8p.log   # optional
```

本地验证：

```text
c++ -std=c++17 -Iinclude -DFUXI_NOVA_ENABLE_FLASH_ATTENTION=1 -fsyntax-only src/model/sme_model.cpp
c++ -std=c++17 -Iinclude -DFUXI_NOVA_ENABLE_SME=0 -DFUXI_NOVA_ENABLE_MPI=0 -DFUXI_NOVA_ENABLE_FLASH_ATTENTION=1 -DFUXI_NOVA_ENABLE_NUMA=0 -fsyntax-only src/app/fuxi_nova_one_step.cpp
bash -n scripts/run_one_step.sh scripts/run_one_step_mpi.sh scripts/run_phase4a_attention_core_detail.sh
```

均通过。尚未在本地运行目标 SME/MPI 性能测试，等待目标机拉取日志后再做 Phase 4A 结果分析和图表。

### Phase 3E-A 结果分析：Attention staging 子段有效，但端到端增量较小

用户拉取 `logs_nova/phase3-e/` 四组 8p NUMA8-15 结果：

```text
baseline-tile512-8p.log
ffnstage-tile512-8p.log
attnstage-tile512-8p.log
combo-tile512-8p.log
```

四组均使用：

```text
ffn_tiled=1
ffn_tile_rows=512
flash_attention=1
flash_kv_cache=1
8p NUMA8-15
```

关键结果汇总：

```text
case       HBM MiB  wall avg/max ms        block_chain avg ms  attn_stage ms  ffn_stage ms
baseline   3328.0  60445.545 / 61587.664  54752.869          0.000          0.000
ffnstage   3392.0  45363.925 / 45731.076  39657.052          0.000          139.333
attnstage  3392.0  55251.333 / 57220.995  49546.895          89.260         0.000
combo      3392.0  44511.810 / 45531.593  38812.208          73.988         132.186
```

Attention 子段：

```text
case       attn avg  QKV proj  rope_pack  core_wall  Wo proj  Wo total  (ms/block)
baseline   778.741   145.406   18.795     561.126    51.680   53.381
ffnstage   757.374   125.939   18.930     562.977    47.862   49.499
attnstage  695.645   82.976    19.036     561.882    29.959   31.720
combo      698.565   83.949    19.248     563.781    29.885   31.558
```

FFN 子段：

```text
case       ffn avg  W1       W3       gate     W2       (ms/block)
baseline   989.029  197.997  188.636  166.836  456.193
ffnstage   502.609  98.765   95.609   168.838  155.803
attnstage  895.680  185.276  173.420  166.724  391.842
combo      530.958  98.215   96.197   169.063  183.761
```

判断：

- 单独开启 `attention_weight_stage` 时，端到端 `wall avg` 从 `60.446s` 降到 `55.251s`，有约 `8.6%` 收益；但这不是最终主路径，因为 FFN 权重仍在 DDR。
- 更关键的口径是 `combo` 对比 `ffnstage`：`wall avg` 从 `45.364s` 降到 `44.512s`，收益约 `0.852s / 1.9%`；`rank max` 只从 `45.731s` 降到 `45.532s`，收益约 `0.199s / 0.4%`。
- `attention_weight_stage` 对 attention projection 本身是有效的：在最终主路径口径下，`QKV projection` 从 `125.939ms/block` 降到 `83.949ms/block`，`Wo projection` 从 `47.862ms/block` 降到 `29.885ms/block`，合计每层节省约 `59.97ms`，30 层约 `1.80s`。
- `attention_core_wall` 基本不变，始终约 `562-564ms/block`；这说明当前 staging 只解决 QKV/Wo 权重读取，不会改善 softmax/Flash attention core。
- `combo` 中 FFN 反而从 `502.609ms/block` 退化到 `530.958ms/block`，约增加 `28.35ms/block`，30 层约 `0.85s`，几乎抵消了一半 attention projection 收益。这很可能来自额外 attention 权重同步 copy 对内存系统、cache 或 HBM/DDR 路径的扰动，也可能包含 8p 运行波动。
- HBM 容量没有增加：`ffnstage/attnstage/combo` 都是 `3392 MiB`，说明 64 MiB `WEIGHT` slot 复用设计正确。

阶段结论：

- `attention_weight_stage` 可以保留为 ablation 开关，它证明 attention QKV/Wo packed weights 也存在权重读取带宽敏感性。
- 当前不建议把 `attention_weight_stage=1` 作为默认性能路径，因为对 MPI 同步场景更重要的 `rank max` 收益只有约 `0.4%`。
- 如果继续沿 staging 路线推进，下一步更适合接入 KUPL/DMA 异步预取，而不是继续增加 CPU 同步 copy；同步 attention staging 的子段收益明确，但端到端收益被 copy 干扰和 FFN 退化压缩。
- 默认主路径暂定仍为 `ffn_weight_stage=1`、`attention_weight_stage=0`；论文中可把 attention staging 写成“子段有效但端到端受剩余瓶颈和同步搬运干扰限制”的 ablation。

补充生成图表：

```text
docs/figures/phase3e_attention_weight_stage_8p.svg
```

图中同时展示：

- 8p one-step wall time 的 rank avg/min/max。
- Attention per-block 子段拆分：stage copy、QKV projection、RoPE pack、attention core、Wo。
- FFN per-block 子段拆分：stage copy、W1、W3、gate、W2。
- `ffnstage -> combo` 的关键 delta：端到端平均提升 `0.852s`，rank max 仅提升 `0.199s`；Attention projection 每层节省约 `60.0ms`，但 FFN 每层退化约 `28.3ms`。

### Phase 3E-A：Attention packed weight 同步 HBM staging

本阶段实现 attention packed 权重同步搬入 HBM 的 ablation 路径，用于验证 `QKV projection` 和 `Wo projection` 是否受 DDR 权重读取带宽限制。当前只做同步 staging，不做 CPU worker async，也不接 KUPL/DMA。

设计决策：

- 新增运行时开关：

```text
--attention-weight-stage 0|1
FUXI_NOVA_ATTENTION_WEIGHT_STAGE=0|1
```

- 该开关要求同时开启 `--hbm-workspace 1`。
- 当前不新增额外 HBM slot，而是复用已有 `WEIGHT` slot。
- 单个 64 MiB `WEIGHT` buffer 的布局为：

```text
offset 0 MiB:
  FFN W1 packed     12.0 MiB
  FFN W3 packed     12.0 MiB
  FFN W2 packed     12.0 MiB

offset 36 MiB:
  Attention QKV packed 13.5 MiB
  Attention Wo packed   4.5 MiB

total used: 54.0 MiB < 64 MiB
```

- 因此 `ffn_weight_stage=1 + attention_weight_stage=1` 仍只需要单个 64 MiB `WEIGHT` slot，不增加 HBM physical capacity。
- 若未来同时使用 FFN double-buffer prefetch，则每个 64 MiB slice 内都保留同样布局：当前 block 用当前 slice，下一 block 的 FFN prefetch 写另一个 slice；attention staging 写当前 slice 的 attention offset，不覆盖当前 FFN staged weights。

代码变更：

- `include/fuxi_nova/model_sme.h`
  - 新增 `AttentionWeightStageView`。
  - `SwinBlockChainSmeTimings` 新增 `attention_weight_stage_ms`。
  - `SwinBlockChainSmeArgs` 和 `DecoderOneStepSmeRuntime` 新增 attention weight staging 配置和 HBM 指针。
- `src/model/sme_model.cpp`
  - 新增 `copy_attention_packed_weights_to_stage()`。
  - 在每个 SwinBlock 进入 attention 前，同步复制当前 block 的 `qkv_weight_packed/wo_weight_packed` 到 HBM staged view，并把 staged pointer 传给 `run_swin_block_window_major()`。
  - 保持默认路径完全不变。
- `src/app/fuxi_nova_one_step.cpp`
  - `OneStepWorkspace` 在 `attention_weight_stage=1` 时分配/绑定 `WEIGHT` slot 中的 attention staging 区域。
  - 输出新增：

```text
attention_weight_stage_ms
attention_timing_summary
```

其中 `attention_timing_summary` 包含：

```text
attention_avg_ms
attention_projection_avg_ms
attention_rope_pack_avg_ms
attention_core_wall_avg_ms
attention_wo_layout_avg_ms
attention_wo_projection_avg_ms
attention_wo_total_avg_ms
```

脚本变更：

- `scripts/run_one_step.sh` 和 `scripts/run_one_step_mpi.sh` 支持 `FUXI_NOVA_ATTENTION_WEIGHT_STAGE`。
- 新增 `scripts/run_phase3e_attention_weight_stage.sh`，默认跑 8p NUMA8-15，并生成：

```text
logs_nova/phase3-e/baseline-tile512-8p.log
logs_nova/phase3-e/ffnstage-tile512-8p.log
logs_nova/phase3-e/attnstage-tile512-8p.log
logs_nova/phase3-e/combo-tile512-8p.log
```

推荐目标机运行：

```bash
cd /root/shy/fuxi_nova
source /root/shy/fuxi_cpp/scripts-shy/kp.sourceme
FUXI_NOVA_PHASE3E_RUN_8P=1 \
FUXI_NOVA_PHASE3E_RUN_1P=0 \
FUXI_NOVA_PHASE3E_TILE_ROWS=512 \
./scripts/run_phase3e_attention_weight_stage.sh
```

如果只跑 combo 单项，可直接使用：

```bash
FUXI_NOVA_NUMA_LIST=8-15 \
FUXI_NOVA_FFN_TILED=1 \
FUXI_NOVA_FFN_TILE_ROWS=512 \
FUXI_NOVA_FFN_WEIGHT_STAGE=1 \
FUXI_NOVA_ATTENTION_WEIGHT_STAGE=1 \
FUXI_NOVA_FLASH_ATTENTION=1 \
FUXI_NOVA_FLASH_KV_CACHE=1 \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_BLOCK_SUMMARY=1 \
FUXI_NOVA_LOG_PATH=../logs_nova/phase3-e/combo-manual-8p.log \
./scripts/run_one_step_mpi.sh
```

预期判断方式：

- 如果 `attention_weight_stage_ms` 明显小于 `attention_projection_avg_ms + attention_wo_projection_avg_ms` 的下降量，说明 attention 权重读取是有效瓶颈，后续可以考虑 KUPL/DMA prefetch。
- 如果 `attention_projection_avg_ms` 和 `attention_wo_projection_avg_ms` 基本不变，说明 attention 权重 staging 无收益，后续不应继续在 attention 权重 prefetch 上投入。
- `combo` 与 `ffnstage` 的差异是最关键口径，因为当前默认性能路径已经证明 FFN weight staging 有收益；attention staging 应该在这个路径上验证增量收益。

本地验证：

```text
c++ -std=c++17 -Iinclude -DFUXI_NOVA_ENABLE_FLASH_ATTENTION=0 -fsyntax-only src/model/sme_model.cpp
c++ -std=c++17 -Iinclude -DFUXI_NOVA_ENABLE_SME=0 -DFUXI_NOVA_ENABLE_MPI=0 -DFUXI_NOVA_ENABLE_FLASH_ATTENTION=0 -DFUXI_NOVA_ENABLE_NUMA=0 -fsyntax-only src/app/fuxi_nova_one_step.cpp
bash -n scripts/run_one_step.sh scripts/run_one_step_mpi.sh scripts/run_phase3e_attention_weight_stage.sh
```

均通过。尚未在本地运行目标 SME/MPI 性能测试，等待目标机验证。

### Phase 3D-B 补充：37 CPU async prefetch 未带来可见收益

用户补充拉取：

```text
logs_nova/phase3-d/prefetchasync-37cpu-tile512-8p.log
```

运行口径：

```text
8p NUMA8-15
cpus_per_rank=37
threads=36
ffn_weight_stage=1
ffn_weight_prefetch=1
ffn_weight_prefetch_async=1
```

关键观察：

- rankfile 每个 rank 的 affinity 扩到 37 个 CPU，例如 rank0 为 `304-340`。
- 计算 worker 仍然只绑定 36 个 CPU，例如 rank0 的 worker pin map 为 `304-339`，留下 `340` 未被计算 worker 使用。
- 当前 async prefetch 线程没有显式 pin 到第 37 个 CPU；因此这次实验不是“预取线程独占 spare CPU”，而是“调度器可以把预取线程调度到 affinity 中的额外 CPU”。

结果对比：

| 版本 | wall avg/min/max (s) | block_chain avg (s) | FFN avg (ms) | stage / submit / wait / async_copy (ms/step) |
| --- | ---: | ---: | ---: | ---: |
| prefetchasync 36CPU | 45.493 / 44.635 / 45.955 | 39.771 | 505.9 | 131.7 / 127.7 / 3.970 / 133.0 |
| prefetchasync 37CPU | 45.614 / 44.767 / 46.083 | 39.910 | 511.4 | 137.3 / 133.2 / 4.080 / 139.3 |
| syncstage 36CPU | 45.229 / 44.687 / 45.769 | 39.521 | 501.5 | 133.7 / 0 / 0 / 0 |

结论：

- 37CPU async 相比 36CPU async 没有提升：wall avg 从 `45.493s` 变为 `45.614s`，慢约 `0.12s`；rank max 从 `45.955s` 变为 `46.083s`。
- 37CPU async 仍慢于更简单的 syncstage：wall avg 慢约 `0.39s`，FFN avg 慢约 `9.8ms/block`。
- `submit_ms` 没有下降，反而从 `127.7ms` 增加到 `133.2ms`；`wait_ms` 基本不变；`async_copy_ms` 从 `133.0ms` 增加到 `139.3ms`。
- 这说明额外 CPU 没有解决当前 CPU worker prefetch 的核心问题。原因可能有两层：一是 prefetch 线程没有显式 pin 到 spare CPU；二是 CPU `memcpy` 搬运本身仍然消耗 DDR/HBM 带宽、cache 和互连资源，单纯多给一个 CPU 并不能消除与 SME 计算路径的资源竞争。

后续判断：

- 不建议把 CPU worker async 作为默认路径；当前默认仍应使用 `syncstage`。
- 如果继续研究 CPU worker，需要先实现 async prefetch 线程显式绑核，例如把它 pin 到当前 rank affinity mask 的最后一个 CPU，再重新测 37CPU。
- 更有论文价值和工程价值的方向仍然是 KUPL/DMA backend：让搬运脱离计算 CPU，目标是保留小 `wait_ms`，同时让 `submit_ms` 接近 0，并且 wall 稳定优于 syncstage。

### Phase 3D-B 结果：CPU worker 异步 prefetch 能 overlap，但端到端收益不稳定

用户拉取：

```text
logs_nova/phase3-d/baseline-tile512-8p.log
logs_nova/phase3-d/syncstage-tile512-8p.log
logs_nova/phase3-d/prefetchsync-tile512-8p.log
logs_nova/phase3-d/prefetchasync-tile512-8p.log
```

补充图表：

```text
docs/figures/phase3d_ffn_weight_prefetch_8p.svg
```

运行口径：

```text
8p NUMA8-15
B3 FlashAttention
HBM workspace
ffn_tiled=1
ffn_tile_rows=512
ffn_gate_pack=0
```

结果汇总：

| 版本 | stage | prefetch | async | wall avg/min/max (s) | block avg (ms) | attn avg (ms) | FFN avg (ms) | FFN p95 (ms) | W1/W3/gate/W2 avg (ms) | stage / submit / wait / sync_copy / async_copy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0 | 0 | 0 | 60.599 / 59.271 / 62.160 | 1826.3 | 779.7 | 989.8 | 1150.6 | 196.3 / 186.7 / 166.8 / 461.9 | 0 / 0 / 0 / 0 / 0 |
| syncstage | 1 | 0 | 0 | 45.229 / 44.687 / 45.769 | 1311.3 | 754.1 | 501.5 | 539.0 | 97.2 / 97.0 / 168.0 / 155.8 | 133.7 / 0 / 0 / 0 / 0 |
| prefetchsync | 1 | 1 | 0 | 45.678 / 45.275 / 45.939 | 1326.2 | 759.2 | 510.2 | 558.8 | 99.3 / 99.2 / 169.5 / 159.8 | 146.5 / 146.5 / 0.002 / 146.5 / 0 |
| prefetchasync | 1 | 1 | 1 | 45.493 / 44.635 / 45.955 | 1320.6 | 757.5 | 505.9 | 545.6 | 98.9 / 97.5 / 171.0 / 156.5 | 131.7 / 127.7 / 3.970 / 0 / 133.0 |

正确性：

- 四组均有 `nonfinite_dida_output=0`。
- 可见 checksum 均为 `3247774071.250635`。
- 因此 CPU worker async prefetch 不改变数值路径。

结论：

- HBM staging 的收益依然显著：本轮 baseline `60.599s`，syncstage `45.229s`，减少 `15.37s`，约 `25.4%`。
- `prefetchsync` 比 `syncstage` 慢约 `0.45s`，属于同步 mock 版本的调度/运行波动成本；它没有 overlap，主要作为生命周期对照。
- `prefetchasync` 比 `prefetchsync` 快约 `0.19s`，但比 `syncstage` 慢约 `0.26s`。因此当前 CPU worker async 不是一个稳定优于 syncstage 的优化。
- `prefetchasync` 的 `async_copy_ms=133.0ms/step`，`wait_ms=3.97ms/step`。这说明后台 copy 绝大部分确实被 block compute 覆盖，主线程真正等待的 copy 剩余时间很小。
- 但 `prefetchasync` 的 `submit_ms=127.7ms/step` 异常偏大。理论上 submit 只应设置任务并唤醒后台线程，应该接近 0；现在它接近 copy 总时间，说明 CPU worker 唤醒后很可能导致主线程被调度延迟，或者与 36 个计算 worker 争抢同一 NUMA affinity 内的 CPU/内存资源。
- 所以本轮实验支持“异步搬运有 overlap 空间”，但不支持“CPU memcpy worker 是最终方案”。真正值得继续的是 KUPL/DMA 异步预取，或者至少给 CPU prefetch worker 单独绑定一个不参与计算的 spare CPU。

对论文/优化路线的意义：

- 可以把 Phase3D-B 写成负/中性结果：CPU worker 方案证明了调度框架和 overlap 空间，但由于占用 CPU 资源，端到端收益不稳定。
- 这反而强化了使用 DMA/KUPL 的动机：如果搬运由 DMA engine 完成，理论上可以保留 `wait_ms` 很小的优点，同时避免 CPU worker 对 SME 计算线程的干扰。
- 在提交期限内，如果不继续接 KUPL，可以保留 `syncstage` 作为默认 FFN HBM weight staging 路径；`prefetchasync` 作为 ablation，不建议默认开启。

后续建议：

- 短期：默认使用 `FUXI_NOVA_FFN_WEIGHT_STAGE=1`，保持 `FUXI_NOVA_FFN_WEIGHT_PREFETCH_ASYNC=0`。
- 如果继续研究 CPU worker：把 MPI rankfile 的 `CPUS_PER_RANK` 扩到 37 或 38，并把 async copy thread 显式 pin 到每个 NUMA 下未参与 SME 计算的 spare CPU，再测一次。
- 更推荐：接 KUPL/DMA backend。目标指标是 `submit_ms≈0`，`wait_ms` 明显小于 `async_copy_ms`，且 wall 稳定低于 syncstage。

图表脚本修正：

- 本轮 `syncstage` 的 `one_step_wall_avg_ms` 行被 MPI stdout 交织破坏，脚本已改成在 summary 行不可解析时，回退到每 rank 的 `iter=0 measured=yes wall_ms` 计算 avg/min/max。
- `progress` 行也继续跳过坏浮点数字段，避免 MPI 输出交织导致画图失败。

### Phase 3D-B：FFN packed weight 异步 prefetch（CPU worker 后端）

用户拉取 Phase3D-A 结果：

```text
logs_nova/phase3-d/baseline-tile512-8p.log
logs_nova/phase3-d/syncstage-tile512-8p.log
logs_nova/phase3-d/prefetchsync-tile512-8p.log
```

补充图表：

```text
docs/figures/phase3d_ffn_weight_prefetch_8p.svg
```

运行口径：

```text
8p NUMA8-15
B3 FlashAttention
HBM workspace
ffn_tiled=1
ffn_tile_rows=512
ffn_gate_pack=0
```

Phase3D-A 结果汇总：

| 版本 | weight_stage | prefetch | async | wall avg/min/max (s) | block avg (ms) | attn avg (ms) | FFN avg (ms) | FFN p95 (ms) | W1/W3/gate/W2 avg (ms) | stage/copy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0 | 0 | 0 | 63.987 / 63.690 / 64.319 | 1942.1 | 774.1 | 1111.0 | 1235.9 | 213.1 / 207.8 / 168.3 / 542.3 | 0 |
| syncstage | 1 | 0 | 0 | 45.887 / 45.485 / 46.144 | 1333.9 | 761.5 | 515.2 | 550.8 | 99.8 / 99.9 / 171.8 / 162.0 | 138.9 ms/step |
| prefetchsync | 1 | 1 | 0 | 45.995 / 44.966 / 46.343 | 1337.4 | 762.8 | 518.1 | 560.9 | 99.8 / 97.7 / 171.4 / 168.0 | submit/sync_copy 138.3 ms/step, wait 0.003 ms/step |

结果判断：

- Phase3D-A 行为符合预期：`syncstage` 和 `prefetchsync` 几乎等价，二者都显著快于 baseline。
- baseline 到 syncstage：wall `63.987s -> 45.887s`，减少 `18.10s`，约 `28.3%`。
- baseline 到 prefetchsync：wall `63.987s -> 45.995s`，减少 `17.99s`，约 `28.1%`。
- syncstage 与 prefetchsync 只差 `0.108s`，说明双缓冲调度本身没有引入明显额外开销。
- prefetchsync 的 `wait=0.003ms/step`，`submit=sync_copy=138.3ms/step`，说明 Phase3D-A 的 submit/wait 计时口径正确：当前版本 submit 仍然同步做 memcpy，因此没有 overlap。
- HBM 占用符合设计：baseline `3328 MiB`，syncstage `3392 MiB`，prefetchsync `3456 MiB`。双缓冲相比单缓冲多 `64 MiB`，正好是一套 `W1/W3/W2` staging slot。
- 三组都有 `nonfinite_dida_output=0` 且 checksum 为 `3247774071.250635`，说明 HBM staging 和 double-buffer prefetch 不改变数值路径。

Phase3D-B 实现：

- 保留 Phase3D-A 的 `prefetchsync` 作为对照。
- 新增 `prefetchasync` 路径：仍然使用 stage0/stage1 两套 HBM buffer，但 `submit` 只向后台 worker 线程提交拷贝任务，主线程随后进入当前 block 计算；下一个 block 使用权重前调用 `wait`。
- 当前 Phase3D-B 后端仍然是 CPU `memcpy`，不是 KUPL DMA。它能验证软件层的 overlap 上限，但可能因为额外 CPU copy 线程与 36 个计算 worker 争抢 CPU 而低估真正 DMA 方案。
- 以后接入 KUPL 时，目标是替换 `FfnWeightAsyncPrefetcher::submit()/wait()` 的内部实现；`run_swin_block_chain_window_major()` 的整体调度不需要重写。

Phase3D-B 调度：

```text
submit_async(block 0)                       // block0 无法被上一层计算隐藏
for block in 0..29:
  wait(block)                               // 只等待未被隐藏的剩余部分
  submit_async(block + 1) if exists         // 与当前 block 计算重叠
  run block with staged W1/W3/W2
```

计时口径：

- `ffn_weight_prefetch_submit_ms`：主线程提交任务的耗时。async 模式下预期很小。
- `ffn_weight_prefetch_wait_ms`：主线程真正等待当前 block 权重可用的耗时。真实 overlap 是否有效主要看这个字段。
- `ffn_weight_prefetch_sync_copy_ms`：同步 mock 后端的拷贝耗时。async 模式下应为 0。
- `ffn_weight_prefetch_async_copy_ms`：后台 worker 实际执行 memcpy 的总耗时。这个表示搬运总工作量，不等于关键路径等待时间。
- `ffn_weight_stage_ms`：在 async 模式下表示 submit + wait 的关键路径开销；在 sync 模式下仍约等于同步 copy 耗时。

新增运行参数：

```bash
--ffn-weight-prefetch-async 0|1
```

新增环境变量：

```bash
FUXI_NOVA_FFN_WEIGHT_PREFETCH_ASYNC=0|1
```

开启异步 prefetch 必须同时开启：

```bash
FUXI_NOVA_FFN_WEIGHT_STAGE=1
FUXI_NOVA_FFN_WEIGHT_PREFETCH=1
FUXI_NOVA_HBM_WORKSPACE=1
```

否则程序会直接报错，避免误测。

Phase3D 脚本更新：

```bash
cd /root/shy/fuxi_nova
./scripts/run_phase3d_ffn_weight_prefetch.sh
```

现在默认输出四组：

```text
../logs_nova/phase3-d/baseline-tile512-8p.log
../logs_nova/phase3-d/syncstage-tile512-8p.log
../logs_nova/phase3-d/prefetchsync-tile512-8p.log
../logs_nova/phase3-d/prefetchasync-tile512-8p.log
```

预期判断：

- 如果 `prefetchasync` 的 `ffn_weight_prefetch_wait_ms` 明显小于 `ffn_weight_prefetch_async_copy_ms`，说明拷贝确实被 block compute 隐藏。
- 如果 wall 明显优于 `syncstage`，说明 CPU worker 方案已经能带来真实收益。
- 如果 `wait_ms` 下降但 wall 不降甚至变慢，通常说明后台 CPU memcpy 线程抢占了计算核；这种情况下仍然支持 KUPL DMA 方案，因为 DMA 不应消耗计算线程。
- 如果 `wait_ms` 接近 `async_copy_ms`，说明 block 计算没有足够长的重叠窗口，或者后台线程没有及时调度。

图表脚本修正：

- `scripts/plot_perf_charts.py` 现在会跳过 MPI stdout 交织造成的坏 `progress` 数字行，例如两个 rank 同时打印导致的 `18885.69118885.668`。
- Phase3D 图表解析新增 `prefetchasync`、`ffn_weight_prefetch_async`、`ffn_weight_prefetch_async_copy_ms`。

本地验证：

```bash
c++ -std=c++17 -Iinclude -DFUXI_NOVA_ENABLE_FLASH_ATTENTION=0 -fsyntax-only src/model/sme_model.cpp
c++ -std=c++17 -Iinclude -DFUXI_NOVA_ENABLE_SME=0 -DFUXI_NOVA_ENABLE_MPI=0 -DFUXI_NOVA_ENABLE_FLASH_ATTENTION=0 -fsyntax-only src/app/fuxi_nova_one_step.cpp
bash -n scripts/run_one_step.sh scripts/run_one_step_mpi.sh scripts/run_phase3d_ffn_weight_prefetch.sh
PYTHONPYCACHEPREFIX=/private/tmp/fuxi_nova_pycache python3 -m py_compile scripts/plot_perf_charts.py
python3 scripts/plot_perf_charts.py --logs-root ../logs_nova --output-dir docs/figures
```

均通过。尚未在本机运行目标 SME/MPI 性能测试，等待目标机验证 `prefetchasync`。

### Phase 3D-A：FFN packed weight 双缓冲 prefetch 框架（同步 mock 后端）

本阶段先实现 FFN packed weight prefetch 的生产代码骨架，但暂不接入真实 KUPL/DMA 异步后端。核心目标不是立即提速，而是把后续异步预取需要的执行结构、双缓冲生命周期和计时口径先固定下来。

背景：

- Phase3C 稳定结果显示，FFN 的 `W1/W3/W2` packed-B 权重从 DDR 读取是 8p 下的重要瓶颈。
- 当前同步 HBM staging 每步需要约 `131.4ms/step` 的拷贝成本，但带来的 FFN GEMM 收益远大于拷贝成本。
- 下一步真正有价值的是异步预取：在 `block i` 计算时搬运 `block i+1` 的 FFN packed weights，把同步拷贝隐藏到 block 计算后面。

Phase3D-A 设计：

```text
stage0: HBM buffer for even blocks
stage1: HBM buffer for odd blocks

submit(block 0)                       // 目前是同步 memcpy
for block in 0..29:
  wait(block)                          // 目前只是一个计时点，几乎为 0
  submit(block + 1) if exists          // 目前仍是同步 memcpy，后续替换为 KUPL async submit
  run block with staged W1/W3/W2
```

说明：

- 当前 `submit` 仍然立刻执行三次 `memcpy`，因此 Phase3D-A 不应该期待显著快于 Phase3C。
- `wait` 当前没有真实异步任务可等，预期接近 `0ms`。
- 这一路径的意义是让真实 KUPL 后端只需要替换 `submit/wait` 内部实现，而不需要重写 `run_swin_block_chain_window_major()` 的整体调度。

代码变更：

- `SwinBlockChainSmeTimings` 新增：

```cpp
double ffn_weight_prefetch_submit_ms;
double ffn_weight_prefetch_wait_ms;
double ffn_weight_prefetch_sync_copy_ms;
```

- `SwinBlockChainSmeArgs` 与 `DecoderOneStepSmeRuntime` 新增 `ffn_weight_prefetch` 和第二个 `FfnWeightStageView`。
- `OneStepWorkspace` 在开启 prefetch 时把 HBM `WEIGHT` slot 从 `64 MiB` 扩展为 `128 MiB`，分别承载 stage0/stage1 两套 FFN packed weight staging buffer。
- `fuxi_nova_one_step` 新增参数：

```bash
--ffn-weight-prefetch 0|1
```

- `scripts/run_one_step.sh` 和 `scripts/run_one_step_mpi.sh` 新增环境变量：

```bash
FUXI_NOVA_FFN_WEIGHT_PREFETCH=0|1
```

- `ffn_weight_prefetch=1` 要求同时开启：

```bash
FUXI_NOVA_FFN_WEIGHT_STAGE=1
FUXI_NOVA_HBM_WORKSPACE=1
```

否则程序会直接报错，避免误测。

新增 Phase3D-A 对比脚本：

```bash
cd /root/shy/fuxi_nova
./scripts/run_phase3d_ffn_weight_prefetch.sh
```

默认运行：

```text
8p NUMA8-15
B3 FlashAttention
HBM workspace
ffn_tiled=1
ffn_tile_rows=512
ffn_gate_pack=0
```

默认输出：

```text
../logs_nova/phase3-d/baseline-tile512-8p.log
../logs_nova/phase3-d/syncstage-tile512-8p.log
../logs_nova/phase3-d/prefetchsync-tile512-8p.log
```

图表支持：

- `scripts/plot_perf_charts.py` 支持解析 `ffn_weight_prefetch`、`ffn_weight_prefetch_submit_ms`、`ffn_weight_prefetch_wait_ms`、`ffn_weight_prefetch_sync_copy_ms`。
- 拉取 Phase3D 日志后会生成：

```text
docs/figures/phase3d_ffn_weight_prefetch_8p.svg
```

预期判断：

- Phase3D-A `prefetchsync` 的 `submit_ms` 和 `sync_copy_ms` 应基本等于总 staging copy；`wait_ms` 应接近 0。
- 如果 `prefetchsync` 比 `syncstage` 略慢，通常是双缓冲调度和计时增加导致，不代表真实 async 路径无效。
- 真正的 Phase3D-B 应接入 KUPL async 后端，并观察 `wait_ms` 是否显著小于当前 `sync_copy_ms`；如果是，说明拷贝被 block compute 有效隐藏。

本地验证：

```bash
c++ -std=c++17 -Iinclude -DFUXI_NOVA_ENABLE_FLASH_ATTENTION=0 -fsyntax-only src/model/sme_model.cpp
c++ -std=c++17 -Iinclude -DFUXI_NOVA_ENABLE_SME=0 -DFUXI_NOVA_ENABLE_MPI=0 -DFUXI_NOVA_ENABLE_FLASH_ATTENTION=0 -fsyntax-only src/app/fuxi_nova_one_step.cpp
bash -n scripts/run_one_step.sh scripts/run_one_step_mpi.sh scripts/run_phase3c_ffn_weight_hbm_stage.sh scripts/run_phase3d_ffn_weight_prefetch.sh
PYTHONPYCACHEPREFIX=/private/tmp/fuxi_nova_pycache python3 -m py_compile scripts/plot_perf_charts.py
git diff --check
```

均通过。尚未在本机运行目标 SME/MPI 性能测试，等待目标机拉取后运行 Phase3D-A。

### Phase 3C 结果更新：baseline 恢复稳定，HBM staging 仍显著有效

用户拉取：

```text
logs_nova/phase3-c/baseline-tile512-8p.log
logs_nova/phase3-c/weightstage-tile512-8p.log
```

说明：上一轮 Phase3C baseline 曾出现 `75.941s` 的异常慢结果。用户重新运行后，baseline 恢复到 `63.064s`，与 Phase3B baseline 的 `61.038s` 同量级。因此上一轮应判定为机器运行环境突变/系统状态异常样本，不再作为 Phase3C 的稳定 baseline 使用。

补充图表：

```text
docs/figures/phase3c_ffn_weight_hbm_stage_8p.svg
```

运行口径：

```text
8p NUMA8-15
B3 FlashAttention
HBM workspace
ffn_tiled=1
ffn_tile_rows=512
ffn_gate_pack=0
baseline:    ffn_weight_stage=0
weightstage: ffn_weight_stage=1
```

结果汇总：

| 版本 | weight_stage | wall avg/min/max (s) | block avg (ms) | attn avg (ms) | FFN avg (ms) | FFN p95 (ms) | W1/W3/gate/W2 avg (ms) | staging copy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase3B baseline | 0 | 61.038 / 59.464 / 61.754 | 1843.7 | 783.8 | 1002.9 | 1183.7 | 204.4 / 194.2 / 167.8 / 461.7 | 0 |
| Phase3C baseline | 0 | 63.064 / 62.454 / 63.626 | 1910.6 | 769.5 | 1083.9 | 1189.2 | 212.1 / 206.2 / 167.9 / 515.4 | 0 |
| Phase3C weightstage | 1 | 45.515 / 44.575 / 45.971 | 1321.2 | 759.2 | 505.6 | 543.5 | 99.3 / 95.8 / 169.4 / 158.9 | 131.4 ms/step |

正确性观察：

- Phase3C baseline 与 weightstage 都有 `nonfinite_dida_output=0`。
- 两者 checksum 均为 `3247774071.250635`，与 Phase2D/Phase3B 一致。
- staging 不改变数值路径，只改变 FFN packed-B 权重的读取 tier。

对上一轮异常 baseline 的修正：

- 配置没有跑错。Phase3C baseline 日志明确为 `ffn_weight_stage=0`，`hbm_workspace=1`，`flash_attention=1`，`flash_kv_cache=1`，`tile_rows=512`；rankfile 仍是 NUMA8-15，worker pinning 也正常。
- 新 baseline 结果中，rank wall 为 `62.45s ~ 63.63s`，spread 约 `1.17s`，没有上一轮多数 block 后半段整体升到 `2.5s~2.6s/block` 的异常现象。
- 新 baseline 的 attention 为 `769.5ms/block`，甚至略低于 Phase3B baseline 的 `783.8ms/block`；说明上一轮 attention 退化不是 Phase3C 代码必然导致。
- 新 baseline 的 FFN 为 `1083.9ms/block`，比 Phase3B baseline 的 `1002.9ms/block` 慢约 `81.0ms/block`，但仍属于同量级波动，不再是上一轮的异常 `1215.1ms/block`。
- 因此，上一轮 `75.941s` baseline 应当视为机器运行环境突变导致的异常样本。Phase3C 的稳定对比应使用本轮 `63.064s` baseline。

分段趋势：

| 版本 | block 0-4 | block 5-14 | block 15-24 | block 25-29 |
| --- | ---: | ---: | ---: | ---: |
| Phase3B baseline block/attn/ffn | 1938.7 / 766.8 / 1114.2 | 1819.9 / 784.9 / 978.3 | 1821.3 / 777.6 / 987.0 | 1843.6 / 810.7 / 976.1 |
| Phase3C baseline block/attn/ffn | 1936.3 / 766.1 / 1112.2 | 1912.3 / 768.8 / 1086.6 | 1884.0 / 765.7 / 1061.4 | 1934.5 / 782.3 / 1095.1 |
| Phase3C weightstage block/attn/ffn | 1331.2 / 758.7 / 515.3 | 1327.1 / 756.9 / 513.5 | 1307.6 / 755.2 / 495.9 | 1327.4 / 773.1 / 497.1 |

判断：

- Phase3C baseline 恢复稳定后，HBM staging 仍然带来非常明确的收益：wall 从 `63.064s` 降到 `45.515s`，减少 `17.55s`，约 `27.8%`。
- block 平均从 `1910.6ms` 降到 `1321.2ms`，主要来自 FFN：`1083.9ms/block -> 505.6ms/block`，减少约 `578.3ms/block`。
- `W1/W3/W2` 是主要收益来源：`W1 212.1 -> 99.3ms`，`W3 206.2 -> 95.8ms`，`W2 515.4 -> 158.9ms`。这说明 packed-B 权重读 HBM 对三个 FFN GEMM 都有效。
- gate 分项几乎不受益，`167.9 -> 169.4ms`，符合预期：gate 是激活/逐元素计算，不读取 packed-B 权重。
- staging 同步拷贝成本约 `131.4ms/step`，折合 `4.4ms/block`，远小于 FFN GEMM 节省的约 `578ms/block`。
- attention 基本持平，`769.5 -> 759.2ms/block`，说明这次收益主要来自 FFN，不需要再把 attention 改善作为 Phase3C 的核心论据。

当前结论：

- Phase3C 的核心假设成立：FFN packed-B 权重读取是 8p 下的重要瓶颈，把当前 block 的 packed weights staging 到 HBM 可以显著提升 FFN GEMM。
- 上一轮 baseline 异常慢应从稳定结论中剔除，但它仍提示 baseline 对机器状态可能敏感。论文中不应使用异常样本作为主对比，只可作为“系统噪声/运行环境”备注。
- 稳定样本下，Phase3C weightstage 的 `45.515s` 仍明显优于 Phase3A/Phase3B 的约 `59s~63s`，是目前最有效的 FFN 优化结果。
- 这一路径值得保留为默认候选，后续可以继续做异步 prefetch/双缓冲，把 `131.4ms/step` 的同步拷贝进一步隐藏。

后续需要补的验证：

- 对最终论文数据，建议每个配置至少跑 `3` 次，记录均值、最好值和 rank max，避免单次机器状态异常污染结论。
- 下一步优化方向是异步 HBM staging/prefetch：`block i` 计算时预取 `block i+1` 的 `W1/W3/W2`，把当前 `131.4ms/step` 的同步拷贝隐藏掉。
- 另一个方向是把 QKV/WO 等 attention packed 权重也做类似 staging，但从本轮数据看，优先级低于 FFN，因为 attention 在 baseline 与 staging 间基本持平。

### Phase 3C：FFN packed weight HBM staging 实验路径

本阶段实现同步版 FFN packed weight HBM staging，目标是验证 FFN 的 `W1/W3/W2` packed-B 权重读取是否受 DDR 带宽影响。这里先不做异步 DMA/prefetch，只做最小可控 ablation：

```text
for block in 0..29:
  memcpy W1_packed[block] from DDR assets to HBM staging buffer
  memcpy W3_packed[block] from DDR assets to HBM staging buffer
  memcpy W2_packed[block] from DDR assets to HBM staging buffer
  run SwinBlock with staged W1/W3/W2 packed pointers
```

设计参数：

- 每个 packed FFN 权重大小为 `1536 * 4096 * sizeof(bf16) = 12 MiB`。
- 每个 block 需要 staging `W1/W3/W2` 共约 `36 MiB`。
- `OneStepWorkspace` 在 HBM workspace 下新增可选 `WEIGHT` slot，容量 `64 MiB`，只在开启 `ffn_weight_stage` 时分配。
- staging buffer 与 `L0/L1/H0/H1/H2/STATE` 分离，避免和 attention scratch、FFN tile scratch、hidden state 的生命周期重叠。
- `SwinBlockChainSmeTimings` 新增 `ffn_weight_stage_ms`，统计 30 个 block 的同步拷贝总耗时；`block_chain_ms` 仍包含这部分耗时。

代码变更：

- `model_sme.h` 新增 `FfnWeightStageView`。
- `SwinBlockChainSmeArgs` 新增：

```cpp
bool ffn_weight_hbm_stage;
FfnWeightStageView ffn_weight_stage;
```

- `DecoderOneStepSmeRuntime` 新增 `use_ffn_weight_hbm_stage`，并从 one-step runner 透传到 30-block chain。
- `run_swin_block_chain_window_major()` 在每个 block 进入 `run_swin_block_window_major()` 前执行三次 `memcpy`，然后把 staged `W1/W3/W2` 指针传给 FFN。
- `fuxi_nova_one_step` 新增参数：

```bash
--ffn-weight-stage 0|1
```

- `scripts/run_one_step.sh` 与 `scripts/run_one_step_mpi.sh` 新增环境变量：

```bash
FUXI_NOVA_FFN_WEIGHT_STAGE=0|1
```

- 开启 staging 必须同时开启：

```bash
FUXI_NOVA_HBM_WORKSPACE=1
```

否则程序会直接报错，避免误以为 staging 已生效。

新增 Phase3C 对比脚本：

```bash
cd /root/shy/fuxi_nova
./scripts/run_phase3c_ffn_weight_hbm_stage.sh
```

默认运行口径：

```text
8p NUMA8-15
B3 FlashAttention
HBM workspace
ffn_tiled=1
ffn_tile_rows=512
ffn_gate_pack=0
baseline vs weightstage
```

默认输出：

```text
../logs_nova/phase3-c/baseline-tile512-8p.log
../logs_nova/phase3-c/weightstage-tile512-8p.log
```

如需同步跑 1p：

```bash
FUXI_NOVA_PHASE3C_RUN_1P=1 ./scripts/run_phase3c_ffn_weight_hbm_stage.sh
```

图表支持：

- `scripts/plot_perf_charts.py` 新增 Phase3C 解析逻辑。
- 拉取 Phase3C 日志后运行：

```bash
cd /root/shy/fuxi_nova
./scripts/plot_perf_charts.py
```

会生成：

```text
docs/figures/phase3c_ffn_weight_hbm_stage_8p.svg
```

预期判断标准：

- 如果 `W1/W3/W2` 分项下降幅度明显大于 `ffn_weight_stage_ms / 30`，说明 FFN packed-B 权重读取确实受 DDR 带宽限制，后续值得做异步 HBM prefetch。
- 如果 `W1/W3/W2` 基本不变或变慢，说明当前 FFN 更可能受 SME kernel compute/locality、A-pack 或调度影响，而不是 packed 权重所在 tier 主导。
- 如果 wall 改善但 `ffn_weight_stage_ms` 较大，下一步应把同步 staging 改成跨 block 异步预取：`block i` 计算时预取 `block i+1` 的 FFN packed weights。

本地验证：

```bash
c++ -std=c++17 -Iinclude -DFUXI_NOVA_ENABLE_FLASH_ATTENTION=0 -fsyntax-only src/model/sme_model.cpp
c++ -std=c++17 -Iinclude -DFUXI_NOVA_ENABLE_SME=0 -DFUXI_NOVA_ENABLE_MPI=0 -DFUXI_NOVA_ENABLE_FLASH_ATTENTION=0 -fsyntax-only src/app/fuxi_nova_one_step.cpp
bash -n scripts/run_one_step.sh scripts/run_one_step_mpi.sh scripts/run_phase3b_w2_gate_pack.sh scripts/run_phase3c_ffn_weight_hbm_stage.sh
PYTHONPYCACHEPREFIX=/private/tmp/fuxi_nova_pycache python3 -m py_compile scripts/plot_perf_charts.py
```

均通过。目标机需要验证 Phase3C 两组日志的正确性、`ffn_weight_stage_ms`、FFN 分项和 8p wall time。

### Phase 3B 结果分析：gate-pack 正确但平均性能收益很小

用户拉取：

```text
logs_nova/phase3-b/baseline-tile512-8p.log
logs_nova/phase3-b/gatepack-tile512-8p.log
```

补充图表：

```text
docs/figures/phase3b_w2_gate_pack_8p.svg
```

运行口径：

```text
8p NUMA8-15
B3 FlashAttention
HBM workspace
ffn_tiled=1
ffn_tile_rows=512
baseline vs gatepack
check=0
```

结果汇总：

| 版本 | gate_pack | wall avg/min/max (s) | block avg (ms) | attn avg (ms) | FFN avg (ms) | FFN p95 (ms) | W1/W3/gate/W2 avg (ms) | W2 share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0 | 61.038 / 59.464 / 61.754 | 1843.7 | 783.8 | 1002.9 | 1183.7 | 204.4 / 194.2 / 167.8 / 461.7 | 44.9% |
| gatepack | 1 | 60.730 / 60.426 / 60.920 | 1833.2 | 786.1 | 990.0 | 1100.0 | 207.0 / 205.3 / 135.8 / 468.1 | 46.1% |

正确性观察：

- 可见输出中 `nonfinite_dida_output=0`。
- `checksum_dida_output=3247774071.250635` 与 baseline/Phase2D B3 一致。
- 部分 checksum 行受 MPI stdout 交织影响被截断，但没有观察到数值异常。

性能判断：

- gate-pack 的平均 wall 只从 `61.038s` 降到 `60.730s`，收益约 `0.31s`，不到 `1%`，可以认为平均性能基本没有实质提升。
- FFN 平均从 `1002.9ms/block` 降到 `990.0ms/block`，约 `12.9ms/block`；30 个 block 累计约 `0.39s`，与全流程 wall 的 `0.31s` 改善量级一致。
- gate 分项从 `167.8ms/block` 降到 `135.8ms/block`，说明“直接写 W2 A-pack scratch”确实减少了 gate/pack 侧开销。
- 但是 W2 分项从 `461.7ms/block` 升到 `468.1ms/block`，W1/W3 也略升，因此 gate 侧节省被 W2 调用粒度和运行波动抵消。
- tail 指标有改善：FFN p95 从 `1183.7ms` 降到 `1100.0ms`，FFN max 从 `1214.9ms` 降到 `1119.0ms`，rank wall spread 从约 `2.29s` 降到约 `0.49s`。这说明 gatepack 可能改善了局部尾部波动，但不是主导瓶颈。

原因分析：

- 当前 Phase3B 实现为了不新增大 buffer，只能按 `m_block=64` 生成一块 W2 A-packed scratch，然后调用一次 `gemm_4za_packed()`。
- 这样确实省掉了 row-major gated 写回和 W2 内部 A-pack，但也把 W2 从“每个 `tile_rows` 范围内一个 streaming worker 调用”拆成了“每个 `m_block` 一次 packed GEMM 调用”。
- `tile_rows=512` 时，每个 tile 内有 8 个 `m_block`。W2 kernel 入口次数增加，且每次都重新进入/退出 SME streaming/ZA 路径，抵消了 pack 访存节省。
- W2 的主要成本仍然是 `M=80000, K=4096, N=1536` GEMM 自身和权重 B 的反复流式读取。gate-pack 只减少 gated 中间数据流，不能减少 W2 flops，也没有减少 W2 packed weight 的读取。

结论：

- Phase3B 当前版本可以保留为 ablation：它证明局部 layout fusion 能减少 gate/pack 侧开销，但单独做不够改变 FFN 总体瓶颈。
- 不建议把当前 `FUXI_NOVA_FFN_GATE_PACK=1` 作为默认路径。
- 如果继续沿这个方向，应做 `Phase3B2`：增加一个 full-tile packed gate buffer，把整个 `tile_rows` 的 gated 输出一次性写成 A-packed layout，然后对整个 tile 调一次 `gemm_4za_packed(current_rows, hidden, ffn_hidden, ...)`，避免 per-`m_block` kernel 入口开销。代价是每线程多一个 `tile_rows * ffn_hidden * sizeof(bf16)` scratch，`tile_rows=512, threads=36` 时约 `144MiB` 额外 HBM。
- 从性价比看，下一步更建议优先做 FFN packed weights 的 HBM staging。当前 W2 仍是最大分项，而 W1/W3/W2 的 packed B 权重在每个 m_block 反复读取，8p 下更可能受 die 内 DDR 带宽约束。

### Phase 3B：W2 gate-pack fusion 实验路径

本阶段实现 FFN 局部 producer-consumer layout fusion，目标是减少 gated 中间结果到 W2 之间的冗余访存和 A-pack。

原 tiled FFN 路径：

```text
for each thread-owned row tile:
  W1: norm2_out[tile] @ w1 -> w1_gate row-major [tile_rows, 4096]
  W3: norm2_out[tile] @ w3 -> w3_out  row-major [tile_rows, 4096]
  gate: w1_gate = bf16(SiLU(w1_gate) * w3_out)
  W2:  pack row-major w1_gate by m_block -> W2 SME GEMM
```

Phase3B gate-pack fusion 路径：

```text
for each thread-owned row tile:
  W1/W3 仍输出 row-major tile scratch
  for each m_block inside tile:
    gate_pack:
      read W1/W3 row-major
      compute bf16(SiLU(W1) * W3)
      directly write W2 A-packed layout into existing per-thread GEMM scratch
    W2:
      call packed-A + packed-B SME GEMM for this m_block
```

设计取舍：

- 不新增第三个 `tile_rows * ffn_hidden * threads` 大 buffer，直接复用已有 `gemm_scratch_by_thread[tid]` 作为 W2 的 A-packed scratch，因此 workspace 内存占用不增加。
- 节省的部分是 gated row-major 写回、W2 A-pack 对 gated row-major 的再读取，以及 W2 A-pack 的重排循环。
- 代价是 W2 从“每个 tile 调一次 range GEMM”变为“每个 `m_block` 调一次 packed GEMM”，会增加 SME kernel 入口次数。这个代价是否小于 pack 访存节省，需要以目标机实测为准。
- 数值上应与旧路径 bit-level 接近：二者都先把 `SiLU(W1_bf16) * W3_bf16` 转成 bf16，再作为 W2 输入；区别只是写入 row-major 还是 packed layout。

代码变更：

- `FfnSmeArgs` 新增 `gate_pack_fusion`。
- `SwinBlockSmeArgs`、`SwinBlockChainSmeArgs`、`DecoderOneStepSmeRuntime` 增加对应开关并向 FFN 生产路径透传。
- `src/model/sme_model.cpp` 新增 `silu_gate_pack_a_2way_bf16()`，按 SME A-pack layout 直接生成 W2 输入。
- `fuxi_nova_one_step` 新增运行参数：

```bash
--ffn-gate-pack 0|1
```

- `scripts/run_one_step.sh` 和 `scripts/run_one_step_mpi.sh` 新增环境变量：

```bash
FUXI_NOVA_FFN_GATE_PACK=0|1
```

- 新增 Phase3B 对比脚本：

```bash
cd /root/shy/fuxi_nova
./scripts/run_phase3b_w2_gate_pack.sh
```

默认运行口径：

```text
8p NUMA8-15
B3 FlashAttention
HBM workspace
ffn_tiled=1
ffn_tile_rows=512
baseline vs gatepack
```

默认输出：

```text
../logs_nova/phase3-b/baseline-tile512-8p.log
../logs_nova/phase3-b/gatepack-tile512-8p.log
```

可选同时跑 1p：

```bash
FUXI_NOVA_PHASE3B_RUN_1P=1 ./scripts/run_phase3b_w2_gate_pack.sh
```

可选测试 `tile_rows=768`：

```bash
FUXI_NOVA_PHASE3B_TILE_ROWS=768 ./scripts/run_phase3b_w2_gate_pack.sh
```

本地验证：

```text
c++ -std=c++17 -Iinclude -DFUXI_NOVA_ENABLE_FLASH_ATTENTION=0 -fsyntax-only src/model/sme_model.cpp
c++ -std=c++17 -Iinclude -DFUXI_NOVA_ENABLE_SME=0 -DFUXI_NOVA_ENABLE_MPI=0 -DFUXI_NOVA_ENABLE_FLASH_ATTENTION=0 -fsyntax-only src/app/fuxi_nova_one_step.cpp
bash -n scripts/run_one_step.sh scripts/run_one_step_mpi.sh scripts/run_phase3b_w2_gate_pack.sh
```

### Phase 3A 结果分析：FFN `tile_rows` sweep 与性能图表

用户拉取：

```text
logs_nova/phase3-a/tile256-8p.log
logs_nova/phase3-a/tile512-8p.log
logs_nova/phase3-a/tile768-8p.log
logs_nova/phase3-a/tile1024-8p.log
```

本次开始，性能分析默认补充图表。新增本地标准库绘图脚本：

```bash
cd fuxi_nova
./scripts/plot_perf_charts.py
```

生成图表：

```text
docs/figures/phase2d_attention_packing_perf_8p.svg
docs/figures/phase3a_ffn_tile_sweep_wall_8p.svg
docs/figures/phase3a_ffn_tile_sweep_components_8p.svg
```

其中 `phase2d_attention_packing_perf_8p.svg` 补充之前 attention packing/FlashAttention 路径的性能对比；已有的 `phase2d_flash_attention.svg` 和 `phase2d_pack_layout.svg` 继续作为算法与 layout 示意图。

Phase3A 8p `tile_rows` sweep 汇总：

| tile_rows | wall avg/min/max (s) | block avg (ms) | attn avg (ms) | FFN avg (ms) | FFN p95 (ms) | W1/W3/gate/W2 avg (ms) | W2 share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 63.729 / 63.137 / 64.196 | 1931.7 | 785.7 | 1089.5 | 1218.4 | 224.2 / 211.1 / 155.6 / 529.5 | 47.2% |
| 512 | 59.682 / 58.523 / 60.818 | 1799.4 | 791.5 | 950.4 | 1159.7 | 194.1 / 184.9 / 154.8 / 437.0 | 45.0% |
| 768 | 59.380 / 58.318 / 60.274 | 1788.7 | 786.1 | 945.7 | 1090.9 | 189.8 / 185.3 / 154.5 / 431.1 | 44.8% |
| 1024 | 59.923 / 57.520 / 61.297 | 1805.6 | 787.7 | 960.1 | 1171.6 | 181.4 / 180.9 / 154.4 / 456.0 | 46.8% |

判断：

- `tile_rows=256` 明显偏小，wall avg 比 `768` 慢 `4.35s`，约 `6.8%`；主要来自 FFN 分项变慢，W1/W3/W2 都更高。
- `512/768/1024` 属于同一性能档位。本轮 `768` 最快，wall avg 比 `512` 快 `0.30s`，比 `1024` 快 `0.54s`，但这个差距小于常见机器状态波动，暂时不建议只凭一轮把默认值从 `512` 改成 `768`。
- `attention avg` 在四组之间基本稳定，约 `786-792ms/block`，说明 sweep 主要影响 FFN 而不是 attention。
- `W2` 在所有 tile 下都是 FFN 最大组件，约占组件和的 `44.8%-47.2%`。这支持下一步继续做 `W2 gate-pack fusion` 或 FFN weight HBM staging，而不是继续优先优化 SiLU/gate。
- `progress=block_done` 行在部分 MPI 日志中受 stdout 交织影响少于理论 `240` 行，因此本次 FFN 分项以完整的 8 行 `ffn_timing_summary` 为准；block/attention 平均值只作为辅助参考。

Phase2D attention packing 性能图表的关键结论：

| 版本 | wall avg/min/max (s) | block avg (ms) | attn avg (ms) | FFN avg (ms) |
| --- | ---: | ---: | ---: | ---: |
| Materialized | 66.576 / 65.807 / 67.165 | 2027.6 | 932.6 | 1036.5 |
| Flash B1 | 60.402 / 57.953 / 62.722 | 1822.2 | 807.2 | 957.8 |
| Flash B2 prepack | 62.793 / 59.998 / 64.728 | 1889.2 | 792.0 | 1037.8 |
| Flash B3 KV cache | 59.621 / 58.414 / 60.500 | 1796.0 | 774.3 | 964.6 |
| B3 repeat | 61.473 / 59.054 / 62.577 | 1857.4 | 778.8 | 1021.4 |

判断：

- Flash B1/B3 相比 materialized 有稳定收益，证明减少 `S/P [640,640]` 物化和把 tile working set 压进 L2 是正确路线。
- B2 QKV prepack 在这组日志中反而退化，说明“生产者直接输出 packed layout”不是无条件成立；如果写入顺序破坏连续访存或引入跨 tile 写，可能抵消 pack 节省。
- B3 KV cache 是当前 attention 主线中最合理的版本；下一步 attention 侧如果继续优化，应优先沿 B3 做小步局部改动，而不是回到大范围 QKV 预打包。

### Phase 3A：FFN detail 汇总与 `tile_rows` sweep 脚本

本阶段正式改用 `Phase 3` 编号，避免继续把 FFN 后续优化拆成过细的 Phase2 子版本。

Phase 3A 目标：

```text
在 B3 FlashAttention + HBM workspace 的稳定口径下，
对 FFN tiled 路径做 detail 汇总和 tile_rows sweep，
确认 W2 是否仍为 8p FFN 的最大瓶颈，并选择后续 Phase3B 的默认 tile 参数。
```

代码变更：

- `src/app/fuxi_nova_one_step.cpp` 新增 `ffn_timing_summary` 输出。
- 只要开启 `--block-summary 1`，每个 rank 每轮会额外输出一行 FFN 汇总，不需要开启 `--block-detail 1`。
- 新增脚本 `scripts/run_phase3a_ffn_sweep.sh`，默认跑 8p NUMA8-15，B3 FlashAttention，HBM workspace，扫 `tile_rows=256/512/768/1024`。

新增日志行格式示例：

```text
rank=0 ffn_timing_summary iter=0 blocks=30 ffn_tiled=1 ffn_tile_rows=512 \
  ffn_avg_ms=... ffn_min_ms=... ffn_p50_ms=... ffn_p95_ms=... ffn_max_ms=... \
  ffn_slowest_block=... ffn_w1_avg_ms=... ffn_w3_avg_ms=... \
  ffn_gate_avg_ms=... ffn_w2_avg_ms=... \
  ffn_component_sum_avg_ms=... ffn_w2_component_share=...
```

注意：

- tiled FFN 路径下，`ffn_w1/w3/gate/w2` 仍然是每个 worker 的累计子阶段耗时再取最大值，不是带全局 barrier 的分段 wall time。
- `ffn_total_ms` 是真实 FFN wall time。
- `ffn_w2_component_share` 用于判断 W2 在组件计时中的相对占比，而不是严格 wall-time 占比。

推荐目标机运行：

```bash
cd /root/shy/fuxi_nova
./scripts/run_phase3a_ffn_sweep.sh
```

默认输出：

```text
../logs_nova/phase3-a/tile256-8p.log
../logs_nova/phase3-a/tile512-8p.log
../logs_nova/phase3-a/tile768-8p.log
../logs_nova/phase3-a/tile1024-8p.log
```

可选只跑少量 tile：

```bash
FUXI_NOVA_PHASE3A_TILE_ROWS="512 1024" ./scripts/run_phase3a_ffn_sweep.sh
```

可选同时跑 1p：

```bash
FUXI_NOVA_PHASE3A_RUN_1P=1 ./scripts/run_phase3a_ffn_sweep.sh
```

本地验证：

```text
bash -n scripts/run_phase3a_ffn_sweep.sh scripts/run_one_step.sh scripts/run_one_step_mpi.sh
c++ -std=c++17 -Iinclude -DFUXI_NOVA_ENABLE_SME=0 -DFUXI_NOVA_ENABLE_MPI=0 -DFUXI_NOVA_ENABLE_FLASH_ATTENTION=0 -fsyntax-only src/app/fuxi_nova_one_step.cpp
git diff --check
```

### Phase 2D repeat：B3 稳定，后续优化重心转向 FFN

用户拉取：

```text
logs_nova/phase2-d/b3-repeat.log
```

运行口径：

```text
np=8
numa_list=8,9,10,11,12,13,14,15
hbm_workspace=1
ffn_tiled=1
ffn_tile_rows=512
flash_attention=1
flash_qkv_prepack=0
flash_kv_cache=1
check=0
block_detail=0
```

B3 repeat 汇总：

```text
one_step_wall:
  rank_avg / min / max = 61.473 / 59.054 / 62.577 s

stage avg:
  patch_embed = 5045.9 ms
  block_chain = 55750.0 ms
  upper_deconv = 449.5 ms
  lower_deconv = 85.9 ms

block avg:
  total = 1857.4 ms
  attention = 778.8 ms
  FFN = 1021.4 ms
  FFN p95 = 1194.2 ms
  FFN max = 1338.0 ms
```

与上一轮 B3 `flash-b3-kv-cache-8p.log` 对比：

```text
previous B3:
  rank_avg / min / max = 59.621 / 58.414 / 60.500 s
  block avg = 1796.0 ms
  attention avg = 774.3 ms
  FFN avg = 964.6 ms

B3 repeat:
  rank_avg / min / max = 61.473 / 59.054 / 62.577 s
  block avg = 1857.4 ms
  attention avg = 778.8 ms
  FFN avg = 1021.4 ms
```

判断：

- B3 已经稳定在同一性能档位。repeat 比上一轮慢约 `1.85s`，但主要来自 FFN 波动：attention 基本不变 `774.3 -> 778.8 ms/block`，FFN 从 `964.6 -> 1021.4 ms/block`。
- 相比 materialized rerun 的 `rank_avg/rank_max = 66.576/67.165s`，B3 repeat 仍有明确正收益：`rank_avg -7.67%`，`rank_max -6.83%`。
- 当前 8p B3 下，FFN 已经超过 attention：`1021.4ms/block` vs `778.8ms/block`。后续若以 8p 为主目标，继续优化 FFN 的优先级高于继续小修 attention。

FFN 当前实现路径：

```text
for each thread-owned row tile:
  norm2_out[row_tile]
    -> W1 SME GEMM -> w1_gate[row_tile, 4096]
    -> W3 SME GEMM -> w3_out[row_tile, 4096]
    -> SiLU(w1) * w3，当前写回 row-major w1_gate
    -> W2 SME GEMM -> ffn_output[row_tile, 1536]
```

关键观察：

- Phase 2C deep-detail 中，8p FFN 内部最大项是 W2，约占 FFN `48%`：`W2 ~= 506ms`，W1/W3 各约 `200ms`，gate 约 `155ms`。
- W2 的形状是 `M=80000, K=4096, N=1536`。当前 SME kernel 会对每个 `m_block=64` 的 A tile 做一次 A-pack；W2 的 A scratch 大小为 `64*4096*2 = 512KiB`，已经接近每核 `768KiB L2`，明显比 W1/W3 的 `64*1536*2 = 192KiB` 更紧张。
- gated 中间结果只被 W2 消费，因此把 gate 输出写成 row-major 再由 W2 重新 pack，属于局部冗余访存。这里比 B2 的 QKV prepack 更适合做 producer-consumer layout fusion，因为没有 softmax 和多消费者语义。
- FFN 权重每个 GEMM 的 packed B 大小约 `1536*4096*2 = 12MiB`。当前 4ZA kernel 对每个 64-row block 都会流式读取一次 B；每个 GEMM 每个 Swin block 约读取 `1250*12MiB ~= 14.6GiB` 的权重流，W1/W3/W2 合计约 `43.9GiB/block/process`。8p 时这很容易变成 die 内 DDR 带宽瓶颈。

后续优化优先级：

1. `Phase 2E-A`: 先补 B3 + FFN deep detail 或 tile_rows sweep，确认 B3 口径下 W2 仍是最大项。
2. `Phase 2E-B`: 做 W2 gate-pack 融合。SiLU gate 不再写回 row-major gated buffer，而是按 W2 所需 A-packed layout 写入每线程 scratch，然后调用不做 A-pack 的 `gemm_4za_packed()` 完成 W2。预期减少一次 gated 中间的 HBM 写回、一次 W2 A 读取和一次 W2 A-pack。
3. `Phase 2E-C`: 做当前 block FFN packed weights 的 HBM staging。每个 block 只需把 W1/W3/W2 packed weights 约 `36MiB` 拷入 HBM，随后 GEMM 热循环从 HBM 读权重；copy 成本远小于 GEMM 内反复流式读 B 的成本，8p 预期收益比 1p 更明显。
4. `Phase 2E-D`: 再考虑 W1/W3 共享 A-pack 或 W1/W3 fused projection。W1 和 W3 读同一个 `norm2_out`，当前会 pack 两次 A；融合可以减少 A-pack/input 读取，但不能减少主要 flops 和 B 权重流，因此优先级低于 W2 gate-pack 与 FFN weight HBM。

不建议作为下一步主线：

- 单独做 fast/approx SiLU：此前 fast SiLU 收益不明显，且 8p 下 gate 不是最大项。
- 继续做大范围 QKV/FFN 全局 layout 改写：B2 已经说明 producer-direct-packed 只有在访存连续、消费者唯一、语义简单时才划算。FFN W2 gate-pack 是更局部、更安全的版本。

### 运行脚本修复：支持 `FUXI_NOVA_LOG_PATH` 指定完整日志路径

修复 `scripts/run_one_step.sh` 和 `scripts/run_one_step_mpi.sh` 的日志路径行为：

- 两个脚本现在都支持 `FUXI_NOVA_LOG_PATH=/path/to/log`。
- 若设置 `FUXI_NOVA_LOG_PATH`，完整路径优先，覆盖 `FUXI_NOVA_LOG_DIR/FUXI_NOVA_LOG_NAME`。
- 若不设置 `FUXI_NOVA_LOG_PATH`，仍写入默认目录：单进程为 `../logs_nova/one-step/v1.log`，MPI 为 `../logs_nova/one-step-mpi/v1.log`。
- `mkdir` 逻辑改为创建 `dirname(LOG_PATH)`，避免自定义完整路径时目录不存在。

这次问题的根因是 MPI 脚本仍固定使用 `FUXI_NOVA_LOG_DIR/FUXI_NOVA_LOG_NAME`，导致用户命令里设置的 `FUXI_NOVA_LOG_PATH=../logs_nova/phase2-d/xxx.log` 被静默忽略，日志实际落到了默认目录。

本地验证：

```text
bash -n scripts/run_one_step.sh scripts/run_one_step_mpi.sh
```

### Phase 2D 后续优化判断：主线保留 B3，下一阶段转向 FFN/内存路径

基于 NUMA8/NUMA8-15 的 rerun，当前判断如下：

- `FUXI_NOVA_FLASH_ATTENTION=1, FUXI_NOVA_FLASH_KV_CACHE=1` 的 B3 是当前最合理的 FlashAttention 主线候选。它相比 materialized attention 在 8p 下有稳定正收益，相比 Flash B1 也进一步降低 K/V tile 重复 packing。
- `FUXI_NOVA_FLASH_QKV_PREPACK=1` 的 B2 不进入主线。它证明“生产者直接输出下游 packed layout”不是无条件成立：若为了写入 packed tile 引入稀疏写、跨 tile 写或破坏 RoPE/reorder 的顺序访存，整体可能退化。
- 1p 日志里 `flash-original-1p.log` 的 `decoder_patch_embed_ms` 异常偏大，不能直接用来判断 Flash 本身；后续 1p 对比默认固定 NUMA8，并建议 materialized/B1/B3 连续跑同一组条件。
- 8p 当前更有论文价值，因为 NUMA8-15 已经消除了 NUMA0/Die1 的大部分不稳定因素，且能体现 Flash 减少 S/P 物化访存的收益。

下一阶段优化优先级：

- 优先保持 B3 作为 Flash 主线，补一轮稳定性 rerun 后可默认开启或作为论文中的主要 attention 优化版本。
- 下一步不再优先做 B2 式 QKV 预打包，而应转向 FFN 与 workspace/HBM 路径。Flash 后 attention 已下降，FFN 仍是 30 个 block 中最大的稳定成本之一。
- FFN 后续重点不是单纯减少 workspace，而是检查 W1/W3/gate/W2 的 tile 粒度、HBM 复用和 W2 输入布局，避免 tiled FFN 只减少中间内存、却没有减少实际访存或 GEMM 等待。
- 若继续优化 attention，应针对 Flash 内部 softmax 与 K/V tile cache 做小步 ablation，而不是再引入大范围 layout 改写。

### Phase 2D rerun：NUMA8-15 下 Flash 路径恢复，B3 可作为正向 ablation 继续观察

用户确认 1p 指定 NUMA8 后恢复正常，说明此前不指定绑核导致的退化主要来自默认 NUMA0/HBM16 组合或机器状态，而不是 FlashAttention 算法路径本身。

本次同时调整默认运行策略：

- `scripts/run_one_step.sh` 的 `FUXI_NOVA_CPU_BIND` 默认从 `0-35` 改为 `304-339`，即 NUMA8 的前 36 个 CPU。
- `scripts/run_one_step_mpi.sh` 的 `FUXI_NOVA_NUMA_LIST` 默认从空列表改为 `8-15`，因此默认 `NP=8`，rank0-7 绑定 NUMA8-15。
- 显式指定 `FUXI_NOVA_CPU_BIND` 或 `FUXI_NOVA_NUMA_LIST` 时仍覆盖默认值。

目标机 rerun 日志：

```text
logs_nova/phase2-d/materialized-8p-rerun.log
logs_nova/phase2-d/flash-original-8p.log
logs_nova/phase2-d/flash-b3-kv-cache-8p.log
logs_nova/phase2-d/flash-b2-qkv-prepack-8p.log
```

运行条件均为：

```text
np=8
numa_list=8,9,10,11,12,13,14,15
hbm_workspace=1
check=0
block_detail=0
```

8p 汇总：

```text
materialized rerun:
  rank_avg / min / max = 66.576 / 65.807 / 67.165 s
  block avg            = 2027.6 ms
  attention avg        =  932.6 ms
  FFN avg              = 1036.5 ms
  checksum             = 3247763017.717733

Flash original / B1:
  rank_avg / min / max = 60.402 / 57.953 / 62.722 s
  block avg            = 1822.2 ms
  attention avg        =  807.2 ms
  FFN avg              =  957.8 ms
  checksum             = 3247774071.250635

Flash B3 K/V cache:
  rank_avg / min / max = 59.621 / 58.414 / 60.500 s
  block avg            = 1796.0 ms
  attention avg        =  774.3 ms
  FFN avg              =  964.6 ms
  checksum             = 3247774071.250635

Flash B2 QKV prepack:
  rank_avg / min / max = 62.793 / 59.998 / 64.728 s
  block avg            = 1889.2 ms
  attention avg        =  792.0 ms
  FFN avg              = 1037.8 ms
  checksum             = 3247774071.250635
```

相对 materialized rerun：

```text
Flash original / B1:
  rank_avg  -9.27%
  rank_max  -6.62%
  block    -10.13%
  attention -13.45%
  FFN       -7.59%

Flash B3:
  rank_avg -10.45%
  rank_max  -9.92%
  block    -11.42%
  attention -16.97%
  FFN       -6.94%

Flash B2:
  rank_avg  -5.68%
  rank_max  -3.63%
  block     -6.83%
  attention -15.08%
  FFN       +0.13%
```

相对 Flash original / B1：

```text
Flash B3:
  rank_avg  -1.29%
  rank_max  -3.54%
  block     -1.44%
  attention -4.08%
  FFN       +0.71%

Flash B2:
  rank_avg  +3.96%
  rank_max  +3.20%
  block     +3.68%
  attention -1.88%
  FFN       +8.35%
```

结论：

- Flash original / B1 在 NUMA8-15 下恢复为正收益。此前 original 退化不是算法本身失败，而是 1p 默认 NUMA0 或机器局部状态导致。
- B3 在本轮 8p 是正向：attention 平均从 `807.2ms` 降到 `774.3ms`，rank_max 从 `62.722s` 降到 `60.500s`。它不再应被直接判为负向，但仍需要至少再跑一轮确认稳定性。
- B2 仍不建议继续作为生产路径：attention 本身比 B1 略快，但 FFN 明显变慢，rank_max 也比 B1 慢约 `3.20%`。这符合此前对 B2 packed layout 破坏局部性的判断。
- 后续性能报告应默认使用 NUMA8 for 1p、NUMA8-15 for 8p；NUMA0/HBM16 的异常另作机器状态备注，不纳入主线 ablation 结论。

### Phase 2D-B3：Flash core 内缓存 K/V packed tile，避免重复 pack

B2 的实测结果说明 RoPE 直接输出 Flash-packed Q/K/V 会破坏生产者侧局部性，因此本次改为更保守的数据流：

```text
QKV projection -> canonical RoPE Q/K/V
              -> Flash core 内每个 (window, head) 先缓存 5 个 K/V packed tile
              -> 5 个 Q tile 复用缓存的 K/V packed tile
```

代码变更：

- `src/model/sme_model.cpp` 新增 `prepare_flash_kv_tile_cache()`。
- B3 显式启用且 `qkv_flash_packed=false` 时，在每个 `(window, head)` slice 开始处一次性 pack/cache 5 个 K tile 和 5 个 V tile。
- Flash 内层 `(qb,kb)` 循环不再重复执行 `pack_flash_k_tile()` 和 `pack_flash_v_tile()`，而是按 `kb / 128` 取缓存指针。
- Q tile 仍在每个 `qb` pack 一次，因为 Q tile 只被当前 `qb` 使用，缓存收益较小。
- 显式 B2 路径 `qkv_flash_packed=true` 不变，仍通过 `FUXI_NOVA_FLASH_QKV_PREPACK=1` 启用。
- 由于此前在不稳定 NUMA 条件下观察到退化，新增运行开关 `--flash-kv-cache 0|1` 和脚本环境变量 `FUXI_NOVA_FLASH_KV_CACHE`。默认 `0`，即恢复到刚实现 Flash 时的现场 K/V pack 路径；显式设为 `1` 时才启用 B3，用于对照实验。
- `bench/sme_attention_full_flow_bench.cpp` 的 `AttentionScratch` 补齐 Flash scratch 字段，并统一通过 `make_attention_core_scratch_view()` 生成 production scratch view，避免 bench 调 Flash production core 时缺少 Flash scratch。
- 新增文档 `docs/phase2d_b2_pack_pseudocode.md`，记录 B2 第一版和修正版 pack 伪代码，以及退化原因。

预期影响：

```text
B1 / B2 前默认 Flash core:
  Q pack: 5 次 / slice
  K pack: 25 次 / slice
  V pack: 25 次 / slice

B3 显式启用:
  Q pack: 5 次 / slice
  K pack: 5 次 / slice
  V pack: 5 次 / slice
```

- `attn_core_input_pack_thread_avg_ms` 应明显低于 B1，但不会像 B2 那样接近 0，因为 Q/K/V 仍在 Flash core 内 pack。
- `rope_pack_ms` 应保持 B1 水平，因为 RoPE 仍输出 canonical Q/K/V。
- correctness 应与 B1 完全一致或只出现极小浮点累计顺序差异；B3 不改变 QK、online softmax、PV 的数学顺序。
- 如果收益不明显，说明 `input_pack≈35ms/block` 不是当前端到端主瓶颈，后续应继续转向 softmax 或 FFN/多进程内存压力。

建议目标机先重新验证“刚实现 Flash”的对照路径：

```bash
cd /root/shy/fuxi_nova
FUXI_NOVA_FLASH_ATTENTION=1 \
FUXI_NOVA_FLASH_QKV_PREPACK=0 \
FUXI_NOVA_FLASH_KV_CACHE=0 \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_CHECK_REFERENCE=1 \
FUXI_NOVA_BLOCK_DETAIL=1 \
FUXI_NOVA_LOG_PATH=../logs_nova/phase2-d/flash-original-1p.log \
./scripts/run_one_step.sh
```

然后显式启用 B3 做同 binary 对照：

```bash
FUXI_NOVA_FLASH_ATTENTION=1 \
FUXI_NOVA_FLASH_QKV_PREPACK=0 \
FUXI_NOVA_FLASH_KV_CACHE=1 \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_CHECK_REFERENCE=1 \
FUXI_NOVA_BLOCK_DETAIL=1 \
FUXI_NOVA_LOG_PATH=../logs_nova/phase2-d/b3-kv-cache-1p.log \
./scripts/run_one_step.sh
```

8p 对照继续用当前较稳定的 `NUMA8-15`：

```bash
FUXI_NOVA_FLASH_ATTENTION=1 \
FUXI_NOVA_FLASH_QKV_PREPACK=0 \
FUXI_NOVA_FLASH_KV_CACHE=0 \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_NUMA_LIST=8,9,10,11,12,13,14,15 \
FUXI_NOVA_NP=8 \
FUXI_NOVA_CHECK_REFERENCE=0 \
FUXI_NOVA_BLOCK_DETAIL=0 \
FUXI_NOVA_LOG_PATH=../logs_nova/phase2-d/flash-original-8p.log \
./scripts/run_one_step_mpi.sh
```

重点观察：

1. `attn_core_input_pack_thread_avg_ms` 是否从 B1 的约 `35ms/block` 明显下降。
2. `attention avg`、`block avg`、`rank_max` 是否同步下降，避免只看 pack 子项。
3. checksum 和 final reference check 是否与 Flash B1 保持一致。

### Phase 2D-B2：Flash Q/K/V 在 RoPE 阶段直接生成 tile-packed layout

本次优化继续沿用 `FUXI_NOVA_FLASH_ATTENTION=1` 路径，并新增独立开关 `FUXI_NOVA_FLASH_QKV_PREPACK`。默认值为 `0`，即不启用 B2；只有显式设为 `1` 时才启用 B2。后续 Phase2D-B3 添加了可选 K/V tile cache，但默认仍保持 B1 现场 pack 路径，便于复现实验对照。`--flash-attention 0` 的 materialized fallback 不变。

目标：

- Phase2D-A/B1 中 FlashAttention 的 `input_pack_thread_avg≈35 ms/block` 主要来自每个 Q tile 都重复 pack K/V tile。
- B2 将这部分 pack 前移到 RoPE 阶段：QKV projection 后，RoPE 不再输出 canonical `[window, head, token, dim]` 给 Flash core，而是直接输出 Flash tile-packed Q/K/V。
- Flash core 内部如果发现 `qkv_flash_packed=true`，直接把 Q/K/V tile 指针传给 SME GEMM，跳过 `pack_flash_q_tile()`、`pack_flash_k_tile()` 和 `pack_flash_v_tile()`。

代码变更：

- `include/fuxi_nova/attention_ops.h` 新增 Flash tile-packed offset helper：

```text
attention_flash_qk_packed_index(window, head, token, dim)
attention_flash_v_packed_index(window, head, token, dim)
```

- `src/model/attention_ops.cpp` 新增 `direct_rope_pack_from_fused_scalar_flash()`。
- `include/fuxi_nova/model_sme.h` 的 `AttentionCoreSmeArgs` 新增 `qkv_flash_packed` 标志。
- `src/model/sme_model.cpp` 中 `run_attention_pipeline_window_major()` 在 `use_flash_attention=true` 时调用 Flash RoPE pack，并向 core 传入 `qkv_flash_packed=true`。
- `run_attention_slice_flash()` 保留兼容路径：如果 `qkv_flash_packed=false`，仍从 canonical Q/K/V 做运行时 tile pack，方便旧 bench 或直接调用继续工作；Phase2D-B3 的 K/V tile cache 由独立开关控制。
- 新增运行开关 `--flash-qkv-prepack 0|1` 和脚本环境变量 `FUXI_NOVA_FLASH_QKV_PREPACK`。默认 `0`，即 `FLASH_ATTENTION=1` 仍使用稳定的 B1 canonical RoPE + core 内 tile pack；设为 `1` 时才启用 B2，用于显式 ablation。

Flash B2 layout：

```text
Q/K for QK GEMM:
  logical tile [token=128, dim=64]
  packed as [dim_pair=32, token=128, lane2]

  offset within one tile:
    (dim / 2) * 2 * 128 + 2 * local_token + (dim % 2)

V for PV GEMM:
  logical tile [token=128, dim=64]
  packed as [token_pair=64, dim=64, lane2]

  offset within one tile:
    (local_token / 2) * 2 * 64 + 2 * dim + (local_token % 2)
```

预期计时变化：

- `attn_core_input_pack_thread_avg_ms` 应从 B1 的约 `35 ms/block` 降到接近 0。
- `rope_pack_ms` 会增加，因为 Q/K/V 的 pack 工作从 attention core 前移到了 RoPE 阶段。
- 总收益取决于“前移后只 pack 一次”是否足以抵消 Flash RoPE 的非 row-major 写入成本。特别是 Q/K 的 packed layout 是 dim-pair major，固定 token 写 dim 时不连续，因此实现中按 dim-pair 外层、token 内层写 Q/K，以尽量保持 packed 输出连续。
- B2 不改变 softmax/PV 的数学顺序；如果 correctness 变化，首要怀疑是 Q/K/V packed offset 或 V 的 token-pair layout。

目标机反馈与修正：

- 第一版 B2 在 1p 出现严重退化，约 `18s/block`。
- 原因判断：第一版为了让 Q/K packed 输出连续，直接按 `dim_pair -> token` 顺序从 `fused_qkv` 读取 Q/K。这样固定 dim 递增 token 时，输入地址每次跨 `3*hidden=4608` 个 bf16 元素，形成大步长扫描，破坏 cache/TLB/prefetch；这比在 attention core 内重复 pack 更糟。
- 修正实现改为两段式：
  - 第一段沿用 canonical RoPE 的 token-major 读取方式，把 `32` 个 token 的 Q/K/V 放入每线程 scratch，保证 `fused_qkv` 读取连续。
  - 第二段从线程 scratch 写入 Flash tile-packed Q/K/V。此时跨步访问只发生在很小的 scratch 内，不再作用于完整 `fused_qkv` 大张量。
- 这个修正仍保持 B2 的目标：K/V tile 在 RoPE 阶段只 pack 一次，Flash core 内不再按每个 Q tile 重复 pack。
- 目标机反馈显示两段式修正后仍退化到约 `5~10s/block`，比第一版 `18s/block` 好，但仍远慢于稳定 B1。进一步修正了 V packed 写入顺序：从逐 token 写改为 token-pair 写，避免每次只写偶/奇 lane 导致 store-combine 很差；但这类局部 store 修正不足以改变 B2 的总体负收益判断。
- 进一步分析：当前两段式用 `32-token` scratch 来填 `128-token` Flash tile。对 Q/K packed layout `[dim_pair, token=128, lane2]` 来说，每次只填一个 tile 的 1/4 token，会变成“写一小段、跳过 3/4 tile、下一维再写”的带空洞 store；V packed layout 也存在类似的分段填充。也就是说，B2 修掉了输入大步长读取，却引入了 packed 输出端的 cacheline/RFO/store-combine 压力。这解释了为什么 B2 仍然不稳定且远慢于 B1。
- 由于 B2 当前仍未证明有效，生产默认已改回 B1：`FUXI_NOVA_FLASH_ATTENTION=1` 默认不会启用 QKV prepack。B2 暂时作为负向/探索性 ablation，只有显式设置 `FUXI_NOVA_FLASH_QKV_PREPACK=1` 才运行。

本地验证：

- `src/model/attention_ops.cpp` 在 `FUXI_NOVA_ENABLE_FLASH_ATTENTION=1` 下 `-fsyntax-only` 通过。
- `src/model/sme_model.cpp` 在 SME/Flash 宏打开时 `-fsyntax-only` 通过。
- `src/app/fuxi_nova_one_step.cpp` 在 SME/Flash 宏打开时 `-fsyntax-only` 通过。
- 本地 non-SME fallback `fuxi_nova_one_step` 构建通过。
- `git diff --check` 通过。

建议目标机验证默认生产路径是否已经回到 B1：

```bash
cd /root/shy/fuxi_nova
FUXI_NOVA_FLASH_ATTENTION=1 \
FUXI_NOVA_FLASH_QKV_PREPACK=0 \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_CHECK_REFERENCE=1 \
FUXI_NOVA_BLOCK_DETAIL=1 \
FUXI_NOVA_LOG_PATH=../logs_nova/phase2-d/b2-default-b1-1p.log \
./scripts/run_one_step.sh
```

如需保留 B2 作为负向 ablation，再显式打开：

```bash
FUXI_NOVA_FLASH_ATTENTION=1 \
FUXI_NOVA_FLASH_QKV_PREPACK=1 \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_CHECK_REFERENCE=1 \
FUXI_NOVA_BLOCK_DETAIL=1 \
FUXI_NOVA_LOG_PATH=../logs_nova/phase2-d/b2-explicit-prepack-1p.log \
./scripts/run_one_step.sh
```

8p 默认路径继续用当前较稳定的 `NUMA8-15`：

```bash
FUXI_NOVA_FLASH_ATTENTION=1 \
FUXI_NOVA_FLASH_QKV_PREPACK=0 \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_NUMA_LIST=8,9,10,11,12,13,14,15 \
FUXI_NOVA_NP=8 \
FUXI_NOVA_CHECK_REFERENCE=0 \
FUXI_NOVA_BLOCK_DETAIL=0 \
FUXI_NOVA_LOG_PATH=../logs_nova/phase2-d/b2-default-b1-8p.log \
./scripts/run_one_step_mpi.sh
```

重点观察：

1. correctness 是否仍为 `nonfinite=0`，checksum 是否与 Flash v0/B1 接近或完全一致。
2. `attn_core_input_pack_thread_avg_ms` 是否接近 0。
3. `rope_pack_ms + attn_core_wall_ms` 是否低于 B1，而不是只看 core 内部分项。
4. 8p 仍应以 `rank_max` 作为同步推理主指标。

### Phase 2D-B1 实测分析：P-pack 已消除，但收益部分转移到 softmax 写入成本

用户拉取修正版日志：

```text
logs_nova/phase2-d/v1-1p.log
logs_nova/phase2-d/v1-16p.log
```

其中 `v1-16p.log` 的文件名是 16p，但日志头部实际为：

```text
np=8
numa_list=8,9,10,11,12,13,14,15
flash_attention=1
hbm_workspace=1
```

因此本节按 `NUMA8-15` 的 8p 结果分析。

1p 对比，均为 HBM workspace、36 线程、`m_block=64`、`ffn_tiled=1`：

```text
materialized-1p:
  wall                         = 44068.277 ms
  block_chain                  = 42222.742 ms
  block avg                    = 1406.118 ms
  attention avg                =  763.677 ms
  FFN avg                      =  586.413 ms
  attention core wall avg      =  597.422 ms
  input_pack thread avg        =   10.482 ms
  qk thread avg                =   14.567 ms
  softmax thread avg           =  508.637 ms
  p_pack thread avg            =   33.760 ms
  pv thread avg                =   12.256 ms
  checksum                     = 3247763017.717733
  rmse/ref_std vs Stage10-C    = 0.008327%

flash-v0-1p:
  wall                         = 44335.173 ms
  block_chain                  = 42367.979 ms
  block avg                    = 1411.396 ms
  attention avg                =  755.654 ms
  FFN avg                      =  599.582 ms
  attention core wall avg      =  589.612 ms
  input_pack thread avg        =   35.131 ms
  qk thread avg                =   10.398 ms
  softmax thread avg           =  486.624 ms
  p_pack thread avg            =   19.779 ms
  pv thread avg                =   17.386 ms
  checksum                     = 3247774071.250635
  rmse/ref_std vs Stage10-C    = 0.008787%

flash-B1-1p:
  wall                         = 43954.768 ms
  block_chain                  = 42030.676 ms
  block avg                    = 1400.148 ms
  attention avg                =  751.110 ms
  FFN avg                      =  592.824 ms
  attention core wall avg      =  585.091 ms
  input_pack thread avg        =   35.022 ms
  qk thread avg                =   10.392 ms
  softmax thread avg           =  501.942 ms
  p_pack thread avg            =    0.000 ms
  pv thread avg                =   17.344 ms
  checksum                     = 3247774071.250635
  rmse/ref_std vs Stage10-C    = 0.008787%
```

1p 结论：

- B1 已经生效：`attn_core_p_pack_thread_avg_ms = 0`，说明 Flash 路径不再执行单独的 `P_tile -> P_packed` pack。
- 相比 Flash v0，B1 的 attention total `755.654 -> 751.110 ms/block`，约 `-0.60%`；attention core wall `589.612 -> 585.091 ms/block`，约 `-0.77%`；整步 wall `44335.173 -> 43954.768 ms`，约 `-0.86%`。
- 相比 materialized，B1 的 attention total `763.677 -> 751.110 ms/block`，约 `-1.65%`；整步 wall `44068.277 -> 43954.768 ms`，约 `-0.26%`。
- 不能把 `p_pack 19.779 ms` 全部视为净收益，因为 B1 的 softmax 从 `486.624` 增到 `501.942 ms`。原因是 direct P-packed 写入对 row-wise softmax 不连续：固定 `row` 递增 `col` 时，A-pack offset 大致每两列跳 `2*Br=256` 个 bf16 元素，写入局部性比先写 row-major `P_tile` 更差。
- correctness 与 Flash v0 完全一致：checksum 同为 `3247774071.250635`，`rmse/ref_std=0.008787%`，`nonfinite=0`。这符合预期，因为 B1 没改 online softmax 的数学顺序，只改了概率 tile 的落址方式。

8p 对比，`v1-16p.log` 实际是 `np=8, NUMA8-15`：

```text
materialized-8p:
  wall avg/min/max             = 67141.910 / 66241.057 / 67804.368 ms
  block_chain avg              = 61377.119 ms
  block avg                    = 2045.439 ms
  attention avg                =  916.040 ms
  FFN avg                      = 1071.844 ms
  checksum                     = 3247763017.717733

flash-v0-8p:
  wall avg/min/max             = 63405.368 / 63148.944 / 63780.597 ms
  block_chain avg              = 57671.068 ms
  block avg                    = 1921.604 ms
  attention avg                =  809.599 ms
  FFN avg                      = 1054.937 ms
  checksum                     = 3247774071.250635

flash-B1-8p:
  wall avg/min/max             = 60607.609 / 57668.004 / 63048.935 ms
  block_chain avg              = 54910.436 ms
  block avg                    = 1829.970 ms
  attention avg                =  811.692 ms
  FFN avg                      =  961.226 ms
  checksum                     = 3247774071.250635
```

8p rank wall：

```text
rank0 numa8  = 62905.813 ms
rank1 numa9  = 62729.414 ms
rank2 numa10 = 62863.927 ms
rank3 numa11 = 63048.935 ms
rank4 numa12 = 57684.804 ms
rank5 numa13 = 57668.004 ms
rank6 numa14 = 58952.468 ms
rank7 numa15 = 59007.508 ms
```

8p 结论：

- 相比 materialized，Flash-B1 的 rank avg `67141.910 -> 60607.609 ms`，约 `-9.73%`；rank max `67804.368 -> 63048.935 ms`，约 `-7.01%`。这个可以视为 FlashAttention 路径整体在多进程下的有效收益。
- 相比 Flash v0，Flash-B1 的 rank avg `63405.368 -> 60607.609 ms`，约 `-4.41%`，但 rank max 只从 `63780.597 -> 63048.935 ms`，约 `-1.15%`。同步 MPI 推理更应该看 rank max，因此 B1 对多进程端到端的保守收益约为 `1%` 级别。
- 8p 的 attention avg `809.599 -> 811.692 ms/block` 基本持平，反而是 FFN avg `1054.937 -> 961.226 ms/block` 变化很大。B1 的代码只改 Flash softmax/P-pack，不应直接优化 FFN，因此这部分更可能来自本轮 rank/NUMA/机器状态波动，不应归因给 B1。
- 本轮 8p rank 出现明显分层：NUMA8-11 约 `62.7~63.0s`，NUMA12-15 约 `57.7~59.0s`。这说明当前 8p 数据仍需要多轮中位数或最慢 rank 口径，不能只看 rank avg。
- 8p 日志没有 `block_timing_deep`，因此只能从 1p 深度日志确认 `p_pack=0`；若要论文级表格，建议再跑一组 8p deep-detail 或重复运行取中位数。

下一步建议：

1. 保留 B1：它减少了一个显式 pack 阶段，正确性稳定，并且 1p 有小幅正收益。
2. 不把 B1 描述为大优化：其核心收益被 direct packed scatter store 抵消了一部分，论文中应写成 FlashAttention 数据流整理的一步。
3. Phase2D-B2 优先做 Q/K/V 生产者侧预打包：当前 `input_pack_thread_avg≈35 ms/block` 仍来自每个 Q tile 重复 pack K/V tile；更合理的布局是 RoPE 后直接生成按 Flash tile 组织的 Q/K/V packed layout。
4. softmax 仍是 attention core 主瓶颈：B1 后 1p `softmax_thread_avg≈502 ms/block`，远大于 QK/PV。B2 之后如果还要继续压 attention，应该转向 softmax 向量化/近似 exp/更强的 online softmax+PV 融合，而不是继续微调 SME GEMM。
5. 多进程性能报告建议同时给 `rank_avg` 和 `rank_max`，同步推理主结论用 `rank_max`，避免被部分 rank 异常变快或变慢误导。

### Phase 2D-B1：Flash softmax 直接输出 P-packed

本次优化只影响 FlashAttention v0 路径，默认 materialized attention core 不变。

代码变更：

- `src/model/sme_model.cpp` 新增 `flash_p_tile_a_packed_offset(row, col)`，显式描述 `P_tile[Br,Bc]` 的 A-pack offset。
- `run_attention_slice_flash()` 中 online softmax 不再先写 row-major `scratch.p [128,128]`，而是直接写 `scratch.p_packed`。
- 删除 Flash 路径中的 `pack_a_2way(scratch.p, scratch.p_packed, 128, 128)` 调用。

layout 语义：

```text
逻辑值:
  P_tile[row, col]

直接写入:
  p_packed[(col / 2), row, (col % 2)]

线性 offset:
  (col / 2) * 2 * Br + 2 * row + (col % 2)

当前 Br=128:
  (col >> 1) * 256 + 2 * row + (col & 1)
```

预期影响：

- Flash 路径的 `attn_core_p_pack_thread_avg_ms` 应接近 0。
- 原本 P pack 的部分写入成本会转移进 `attn_core_softmax_thread_avg_ms`，因为 softmax 循环直接生成 packed 概率。
- correctness 风险较低，因为 online softmax 的 `m/l/O_acc` 更新顺序没有改变，只改变 `P_tile` 的落址方式。
- 这个优化不解决 K/V tile 被每个 Q tile 重复 pack 的问题；`input_pack_thread_avg_ms` 仍可能较高，后续需要 Phase2D-B2 在 RoPE/QKV 生产者处直接生成 Flash Q/K/V packed layout。

本地验证：

- `src/model/sme_model.cpp` 在 `FUXI_NOVA_ENABLE_FLASH_ATTENTION=1` 下 `-fsyntax-only` 通过。
- `src/app/fuxi_nova_one_step.cpp` 在 SME/Flash 宏打开时 `-fsyntax-only` 通过。
- 本地 non-SME fallback `fuxi_nova_one_step` 构建通过。
- `git diff --check` 通过。

### Phase 2D-A pack layout 说明文档

新增文档和示意图：

```text
docs/phase2d_pack_layout.md
docs/figures/phase2d_pack_layout.svg
```

记录当前 Attention SME pack 规则：

- Flash v0 没有引入新的 SME pack layout，仍复用 `pack_a_2way` 和 `pack_b_2way`。
- `pack_a_2way(A[m,k])` 输出逻辑可视为 `out[pair_k, row_m, lane2]`，即 A 的 K 维两列一组，然后按 row 连续。
- `pack_b_2way(B[k,n])` 输出逻辑可视为 `out[pair_k, col_n, lane2]`，即 B 的 K 维两行一组，然后按 col 连续。
- materialized attention 每个 `(window, head)` slice 一次性 pack 完整 `Q [640,64]`、`K^T [64,640]`、`V [640,64]` 和 `P [640,640]`。
- Flash v0 改为按 `Br=Bc=128` tile pack：`Q_tile [128,64]`、`K_tile^T [64,128]`、`V_tile [128,64]`、`P_tile [128,128]`。
- 因此 Phase2D-A 中 `input_pack` 变慢不是 layout 错误，而是 K/V tile 被每个 Q tile 重新 pack；`p_pack` 变快则来自小 tile cache locality。

### Phase 2D-A 实测分析：FlashAttention v0 对 8p 有收益，1p 收益被非 Attention 波动覆盖

用户拉取日志：

```text
logs_nova/phase2-d/materialized-1p.log
logs_nova/phase2-d/v0-1p.log
logs_nova/phase2-d/v0-8p.log
```

1p 同 binary 对比，`materialized-1p` 使用 `--flash-attention 0`，`v0-1p` 使用 `--flash-attention 1`，均开启 HBM workspace、36 线程、final reference check：

```text
materialized-1p:
  wall                         = 44068.277 ms
  block_chain                  = 42222.742 ms
  block avg                    = 1406.118 ms
  attention avg                =  763.677 ms
  FFN avg                      =  586.413 ms
  attention core wall avg      =  597.422 ms
  softmax thread avg           =  508.637 ms
  checksum                     = 3247763017.717733
  rmse/ref_std vs Stage10-C    = 0.008327%

flash-v0-1p:
  wall                         = 44335.173 ms
  block_chain                  = 42367.979 ms
  block avg                    = 1411.396 ms
  attention avg                =  755.654 ms
  FFN avg                      =  599.582 ms
  attention core wall avg      =  589.612 ms
  softmax thread avg           =  486.624 ms
  checksum                     = 3247774071.250635
  rmse/ref_std vs Stage10-C    = 0.008787%
```

1p 结论：

- Flash v0 的 attention core 实际略快：`597.422 -> 589.612 ms/block`，约 `-1.31%`；attention total `763.677 -> 755.654 ms/block`，约 `-1.05%`。
- 但整步 wall `44068.277 -> 44335.173 ms`，约 `+0.61%`，不能说 1p 变快。
- 原因是 attention 每 block 只省约 `8 ms`，30 层合计约 `240 ms`；而本轮 FFN 平均 `586.413 -> 599.582 ms/block`，增加约 `395 ms`，patch embed 也从 `1294.555 ms` 波动到 `1427.078 ms`。这些变化理论上不应由 FlashAttention 直接导致，更像单次运行波动，因此 1p 需要多轮取中位数才能判断小于 1% 的收益。
- Flash v0 内部分项符合预期：
  - `input_pack_thread_avg` 从 `10.482` 增到 `35.131 ms`，因为 v0 对每个 Q tile 反复 pack K/V tile。
  - `qk_thread_avg` 从 `14.567` 降到 `10.398 ms`。
  - `softmax_thread_avg` 从 `508.637` 降到 `486.624 ms`，约 `-4.33%`。
  - `p_pack_thread_avg` 从 `33.760` 降到 `19.779 ms`。
  - `pv_thread_avg` 从 `12.256` 增到 `17.386 ms`，因为 v0 做多个 tile PV，并把 BF16 partial 转 FP32 累加。
- correctness 健康：Flash v0 无 nonfinite，`rmse/ref_std` 从 materialized 的 `0.008327%` 增到 `0.008787%`，误差略大但仍处于当前 bf16 全流程可接受范围。checksum 改变符合 Flash v0 partial accumulation 顺序和 BF16 partial 舍入预期。

8p 以 Phase2C materialized deep-detail 作为近似基线，对比本轮 `v0-8p`：

```text
Phase2C materialized 8p:
  wall avg/min/max     = 66602.091 / 66192.515 / 67496.720 ms
  block avg            = 2025.479 ms
  attention avg        =  926.556 ms
  FFN avg              = 1041.436 ms
  checksum             = 3247763017.717733

Phase2D Flash v0 8p:
  wall avg/min/max     = 63405.368 / 63148.944 / 63780.597 ms
  block avg            = 1921.604 ms
  attention avg        =  809.599 ms
  FFN avg              = 1054.937 ms
  checksum             = 3247774071.250635
```

8p 结论：

- 8p wall avg 约 `-4.80%`，rank max 约 `-5.51%`，确实有收益。
- block 平均 `2025.479 -> 1921.604 ms`，约 `-5.13%`。
- 收益主要来自 attention：`926.556 -> 809.599 ms/block`，约 `-12.62%`；FFN 反而略慢 `+1.30%`。
- 这与 FlashAttention 的动机一致：8p 同时运行时，materialized attention 的大 `S/P/P_packed` scratch 更容易形成 L2/HBM/DDR 压力；Flash v0 虽然增加小 tile packing 和 PV 调用，但 active tile 工作集更小，因而在多进程下更容易体现收益。
- 8p rank spread 也改善：Phase2C `rank_max-rank_min = 1304.205 ms`，Flash v0 为 `631.653 ms`。

注意事项：

- 8p 本轮不是严格 apples-to-apples：Phase2C 8p 是 deep-detail 日志，Phase2D 8p 没有 `block_timing_deep`，stdout 开销和构建细节不完全一致。收益方向可信，但若要用于论文表格，应该补一组同 binary、同日志强度、同 `NUMA8-15` 的 `FUXI_NOVA_FLASH_ATTENTION=0` 8p 对照。
- 当前 Flash v0 没有减少 workspace accounting 中的已分配容量，因为为了 runtime fallback，`AttentionScratch` 仍同时分配 materialized `S/P/P_packed` 和 Flash scratch。现在减少的是运行时 active working set，而不是进程 RSS。若论文要展示 memory footprint 下降，需要增加 Flash-only scratch allocation 或在 memory report 中区分 allocated scratch 与 active scratch。

建议下一步：

1. 先补同 binary 的 8p materialized 对照，确认 `-4% ~ -5%` 不是 logging 差异。
2. 若 8p 对照仍确认收益，保留 Flash v0 作为论文 ablation。
3. 后续优化方向优先考虑 Flash-only scratch allocation 和 Flash v1：减少重复 K/V tile packing，或新增 `P_tile @ V_tile` 直接 FP32 accumulate 的 SME kernel。

### Phase 2D-A：Flash Attention v0 接入生产 one-step 路径

本次把 Flash Attention 做成独立 ablation 路径，默认仍保持原 materialized attention core。

代码范围：

- `CMakeLists.txt` 新增 `FUXI_NOVA_ENABLE_FLASH_ATTENTION=ON/OFF`，仅控制是否编译 FlashAttention core。
- `scripts/compile.sh`、`scripts/run_one_step.sh`、`scripts/run_one_step_mpi.sh` 新增 `FUXI_NOVA_FLASH_ATTENTION=0/1` 运行开关；当运行开关为 1 时，脚本会自动把编译选项打开。
- `include/fuxi_nova/model_sme.h` 在 attention/core/pipeline/block/one-step runtime 参数中加入 `use_flash_attention`，并给每线程 attention scratch 增加 `o_partial`、`flash_row_max`、`flash_row_sum`、`flash_o_acc`。
- `src/app/fuxi_nova_one_step.cpp` 支持 CLI `--flash-attention 0|1`，并把 runtime 开关下传到 `DecoderOneStepSmeRuntime`。
- `src/model/sme_model.cpp` 在 `run_attention_core()` 内部按 `use_flash_attention` 分发；Flash 路径不可用时会显式报错，避免误以为已经启用 Flash。

Flash v0 算法：

- tile 尺寸固定为 `Br=Bc=128`，因为当前窗口 padded token 为 `640=5*128`。
- 对每个 `(window, head)` slice，按 Q tile 维护 FP32 online softmax 状态 `m[128]`、`l[128]`、`O_acc[128,64]`。
- 每个 K/V tile 内仍复用现有 `kernels::sme::gemm_4za_packed()`：
  - `Q_tile @ K_tile^T -> S_tile`
  - online softmax 生成未归一化 `P_tile`
  - `P_tile @ V_tile -> O_partial`
  - `O_partial` 转 FP32 累加进 `O_acc`
- 结束一个 Q tile 后执行 `O_acc / l`，写回原有 `O_packed [windows, heads, 640, 64] BF16` layout，因此 WO projection 和后续全流程不需要改。
- 奇数块 shifted last-row mask 沿用现有 hard-coded 语义：最后一行 latitude windows 按上下两段屏蔽，经度方向不屏蔽；Flash 路径不读取 mask 数值本身，只根据 `odd_last_row_mask && is_last_latitude_window(window)` 复现相同列范围。

当前 v0 的预期和风险：

- 预期收益主要来自减少每线程 active `S/P/P_packed` 工作集，而不是减少 QK/PV FLOPs 或 exp 次数。
- v0 会把单 slice 的 QK/PV 从 2 次大 GEMM 变成 25 次 QK tile GEMM + 25 次 PV tile GEMM；如果 SME 小 GEMM 调用/packing 开销较大，性能可能不升反降。
- `P_tile @ V_tile` 目前仍使用 BF16 output SME kernel，然后再转 FP32 累加；这比理想 Flash Attention 的 FP32 partial accumulation 多一次 BF16 舍入，必须以后续 target 结果判断误差是否健康。
- 计时字段暂时复用现有 attention core 字段：`qk`、`softmax`、`p_pack`、`pv`。其中 Flash 路径的 `pv` 包含 PV tile GEMM、BF16 partial 累加和最终归一化写回。

本地验证：

- `c++ -std=c++17 -Iinclude -DFUXI_NOVA_ENABLE_FLASH_ATTENTION=1 ... -fsyntax-only src/model/sme_model.cpp` 通过。
- `c++ -std=c++17 -Iinclude -DFUXI_NOVA_ENABLE_SME=1 -DFUXI_NOVA_ENABLE_FLASH_ATTENTION=1 ... -fsyntax-only src/app/fuxi_nova_one_step.cpp` 通过。
- `FUXI_NOVA_ENABLE_SME=OFF` 的本地 `fuxi_nova_one_step` fallback 构建通过。
- `bash -n scripts/compile.sh`、`bash -n scripts/run_one_step.sh`、`bash -n scripts/run_one_step_mpi.sh` 通过。
- `git diff --check` 通过。

下一步 target 机验证口径：

1. 先跑 1p + `--check-reference 1`，确认最终 DIDA dump 与 Stage10-C reference 误差健康。
2. 同一个 Flash-enabled binary 下再跑 `--flash-attention 0`，确认 materialized fallback 性能和历史 Phase2C 接近。
3. 8p 建议继续使用当前稳定的 `NUMA8-15` 子集，先不做 correctness，只看 wall time、block detail 和 rank 同步性。
4. 如果 v0 正确但慢，优先判断慢在 small GEMM/packing 还是 softmax；前者转向 row-tiled stepping stone 或 fused streaming kernel，后者转向 SVE/近似 softmax。

### Phase 2D：Flash Attention 当前尺寸算法分析

新增设计文档：

```text
docs/phase2d_flash_attention_analysis.md
docs/figures/phase2d_flash_attention.svg
```

核心分析：

- 当前生产 Attention core 没有全局物化 `S/P [128,24,640,640]`，而是每个 worker 对单个 window-head slice 使用局部 scratch。
- 但局部 scratch 中 `S/P/P_packed [640,640] BF16` 各约 800 KiB，单 worker 合计约 2.66 MiB，明显超过每核私有 768 KiB L2。
- Flash Attention 在当前尺寸下的主要价值是把单 slice active working set 降到 tile 级别，例如 `Br=Bc=128` 时约 193 KiB，适合 L2；它不是减少 QK/PV FLOPs，也不会天然减少 exp 次数。
- Phase 2C deep-detail 显示 1p attention core 中 softmax 约 509.5ms，QK/PV 合计只有约 28.6ms。因此如果 Flash v0 仍用 scalar `std::exp(double)`，不能预期仅靠 Flash 得到数量级提升。
- 仍建议做 Flash，因为它有明确论文价值：L2/cache affinity、减少大 scratch、online softmax 数据流、为后续 SVE/近似 softmax 和 WO tile-consume 铺路。

建议实现路线：

1. `FUXI_NOVA_ENABLE_FLASH_ATTENTION=ON/OFF` 编译选项，最好同时保留 `--flash-attention 0/1` runtime fallback，便于 ablation 和 correctness bisect。
2. Phase2D-A：先做真正 online FlashAttention v0，保留 QKV/RoPE/O packed/WO 上层路径，只替换 `run_attention_core()`。
3. v0 使用 `Br=Bc=128`，用现有 SME GEMM 做 `Q_tile @ K_tile^T` 和 `P_tile @ V_tile`，用 FP32 `m/l/O_acc` 做 online softmax 状态。
4. v0 风险是小 GEMM 调用增多，以及 `P_tile @ V_tile` 若复用当前 BF16-output SME kernel，会产生 partial BF16 舍入；正确性必须实测。
5. 如果 v0 小 GEMM 调用开销过大，可补 row-tiled attention 作为 stepping stone；如果 correctness 误差偏大，再做 FP32 accumulation SME kernel。

### Phase 2C deep-detail 结果分析：Attention 内部瓶颈集中在 softmax，8p 下 FFN/W2 变成同等优先级

用户拉取 deep-detail 日志：

```text
logs_nova/phase2-c/deep-detail-1p.log
logs_nova/phase2-c/deep-detail-8p.log
```

运行口径：

```text
1p:
  CPU bind=304-339
  HBM workspace=on, hbm_node=24
  wall=44887.141ms
  block_chain=42973.556ms
  nonfinite=0
  checksum=3247763017.717733

8p:
  NUMA list=8-15
  HBM workspace=on, hbm_node auto
  wall avg=66602.091ms
  wall min=66192.515ms
  wall max=67496.720ms
  all ranks nonfinite=0
  all ranks checksum=3247763017.717733
```

注意：8p 日志中多个 rank 同时写 stdout，`block_timing_deep` 有交错污染；本轮统计对 239 条 deep 行做了字段范围过滤，保留 214 条 clean 记录。8p 的比例结论可信，但后续如果要做正式图表，应改成 per-rank log 或带互斥/汇总输出，避免并发 stdout 破坏单行记录。

1p 的 30 个 block 平均分项：

```text
attn_total_avg = 773.964ms
ffn_total_avg  = 601.013ms

Attention:
  projection   = 111.232ms  (14.35% of attention)
  rope_pack    =  18.278ms  ( 2.36% of attention)
  core_wall    = 598.715ms  (77.37% of attention)
  wo_total     =  45.713ms  ( 5.92% of attention)

Attention core diagnostic:
  input_pack   =  10.4ms   (~1.74% of core)
  QK           =  15.4ms   (~2.57% of core)
  softmax      = 509.5ms   (~85.13% of core)
  P pack       =  33.9ms   (~5.66% of core)
  PV           =  13.2ms   (~2.21% of core)

FFN diagnostic:
  W1           = 136.614ms (~22.75% of FFN)
  W3           = 133.716ms (~22.24% of FFN)
  gate         = 152.984ms (~25.50% of FFN)
  W2           = 188.546ms (~31.32% of FFN)
```

1p 结论：

- Attention 仍重于 FFN，但 Attention 内部的主要瓶颈不是 SME QK/PV GEMM，而是 scalar/row softmax。QK 与 PV 合计只有约 28.6ms 线程平均量级，即使继续优化 GEMM kernel，对 attention core 的收益上限也很小。
- QKV projection 仍有约 111ms，占 Attention 约 14.35%，属于第二优先级。未来 `QKV projection -> RoPE -> packed layout` 生产者直出仍有论文价值，但从本轮数据看，它不是当前最大单点。
- `rope_pack` 约 18ms，已经不是主要矛盾。继续微调 RoPE 的边际收益预计小于 softmax/FFN。
- FFN 中 W2 最大，gate 次之，W1/W3 也接近。当前 tiled FFN 已经压缩中间内存，但计算/访存压力仍明显。
- shifted/masked block 没有稳定更慢：本轮 1p `shifted=0` 平均 Attention/FFN 反而略高于 `shifted=1`，说明 mask/shift 不是当前一阶瓶颈。

8p clean 记录平均分项：

```text
attn_total_avg = 928.743ms
ffn_total_avg  = 1042.517ms

Attention:
  projection   = 165.179ms  (17.67% of attention)
  rope_pack    =  19.080ms  ( 2.06% of attention)
  core_wall    = 690.204ms  (74.44% of attention)
  wo_total     =  55.423ms  ( 5.95% of attention)

Attention core diagnostic:
  input_pack   =  ~14.6ms  (~2.11% of core)
  QK           =  25.4ms   (~3.68% of core)
  softmax      = 539.6ms   (~78.29% of core)
  P pack       =  56.8ms   (~8.21% of core)
  PV           =  31.3ms   (~4.52% of core)

FFN diagnostic:
  W1           = 205.937ms (~19.90% of FFN)
  W3           = 196.156ms (~18.98% of FFN)
  gate         = 155.014ms (~15.00% of FFN)
  W2           = 506.147ms (~48.11% of FFN)
```

8p 结论：

- 多进程下瓶颈明显向 FFN 偏移：FFN 平均约 1042.5ms，已经高于 Attention 的约 928.7ms。论文目标如果强调多进程吞吐，FFN 优化优先级不应低于 Attention。
- FFN 的 W2 在 8p 下放大最明显：1p W2 约 188.5ms，8p clean 平均约 506.1ms，成为 FFN 内部最大项。这更像是 W2 输入读取、输出写回、权重读取和 die 内共享带宽共同作用，而不是 gate 的 `exp` 单点问题。
- Attention core 中 softmax 仍是最大项，但从 1p 的约 509.5ms 只涨到 8p 的约 539.6ms；相比之下 QK/PV/P pack 和 projection 都有更明显的多进程放大。这符合此前经验：attention softmax 本身更偏每核局部计算，layout/GEMM/大带宽项在多进程下更敏感。
- rank 间在稳定 NUMA8-15 子集内没有灾难性长尾：wall `66.19s~67.50s`，spread 约 2.0%。rank6 稍慢，clean 记录中 hot block 平均约 2004.6ms，但仍是正常范围。

优化决策：

1. 短期如果追 1p：优先研究 Attention softmax。方向包括 SVE row softmax、减少 P 物化/pack、重新评估 online/FlashAttention；但此前 fast-exp 精度与收益都不理想，不能直接把近似 exp 作为默认路径。
2. 短期如果追 8p：优先研究 FFN W2 与 tile 调度。当前 W2 是 8p 最大子项，应考虑更细的 `tile_rows` sweep、W1/W3/gate/W2 的 tile 内流水、W2 输入 layout、以及权重/输入访问对 HBM/DDR 的敏感性。
3. `QKV projection -> RoPE -> pack` 融合仍值得做，但应定位为 dataflow/layout 融合优化，而不是当前最大性能瓶颈。它更适合作为论文中的“减少冗余 layout 与中间物化”的优化组。
4. 下一步若继续做 HBM，优先补 scratch/tile arena 的 HBM 管理和 per-rank clean profiling；但当前 HBM v2 后 DDR workspace 已经较小，继续单纯搬大 buffer 的收益会递减。

### Phase 2C：加入 deep block detail 输出，为下一步优化决策做分项证据

用户补充 `analysis/user-optimize-analyze.md`，从论文叙述角度将当前优化分为：

```text
计算层优化：
  GEMM-based conv/deconv

存储层优化：
  HBM 静态分配
  HBM 动态预取
  缓存亲和性优化：Flash Attention、FFN 分块
  算子融合
```

这个分类适合论文大块 ablation。后续建议把“算子融合/dataflow layout”单独强调，因为 Nova 中很多关键收益来自减少冗余中间张量和 layout/reorder，例如 DIDA-direct、WindowMajor canonical layout、QKV/RoPE/pack 未来融合，而不仅是把内存放到 DDR/HBM 的 tier 选择。

本次代码变更：

- `--block-detail 1` 保留原有 `block_timing` 行。
- 新增 `block_timing_deep` 行，展开 `SwinBlockSmeTimings` 中已经存在的嵌套计时，不改变计算路径。

新增字段：

```text
Attention:
  attn_total_ms
  attn_projection_pack_only_ms
  attn_projection_ms
  attn_rope_pack_ms
  attn_core_wall_ms
  attn_core_input_pack_thread_avg_ms
  attn_core_qk_thread_avg_ms
  attn_core_softmax_thread_avg_ms
  attn_core_softmax_thread_min_ms
  attn_core_softmax_thread_max_ms
  attn_core_p_pack_thread_avg_ms
  attn_core_pv_thread_avg_ms
  attn_core_worker_thread_avg_total_ms
  attn_core_masked_slices
  attn_wo_input_layout_ms
  attn_wo_projection_ms
  attn_wo_total_ms

FFN:
  ffn_total_ms
  ffn_w1_ms
  ffn_w3_ms
  ffn_gate_ms
  ffn_w2_ms

Softmax diagnostics:
  softmax_diag_sampled
  softmax_diag_masked_skipped
  softmax_diag_lt_neg20 / lt_neg40 / lt_neg80 / lt_neg100 / lt_neg700
  softmax_diag_min_arg / max_arg
```

注意：tiled FFN 路径下 `ffn_w1_ms/w3_ms/gate_ms/w2_ms` 仍是各 worker 对该子阶段累计耗时的最大值，不是全局 barrier 分段 wall time；`ffn_total_ms` 才是 FFN wall time。

建议目标机运行：

```bash
FUXI_NOVA_LOG_DIR=../logs_nova/phase2-c \
FUXI_NOVA_LOG_NAME=deep-detail-1p-numa8.log \
FUXI_NOVA_CPU_BIND=304-339 \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_HBM_NODE=-1 \
FUXI_NOVA_BLOCK_DETAIL=1 \
FUXI_NOVA_CHECK=0 \
scripts/run_one_step.sh
```

```bash
FUXI_NOVA_LOG_DIR=../logs_nova/phase2-c \
FUXI_NOVA_LOG_NAME=deep-detail-8p-numa8-15.log \
FUXI_NOVA_NUMA_LIST=8-15 \
FUXI_NOVA_MPI_NP=8 \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_HBM_NODE=-1 \
FUXI_NOVA_BLOCK_DETAIL=1 \
FUXI_NOVA_MEMORY_REPORT=0 \
scripts/run_one_step_mpi.sh
```

下一轮分析重点：

- 如果 `attn_projection_ms + attn_rope_pack_ms + attn_wo_input_layout_ms` 占 Attention 大头，优先做 QKV projection 直出 packed+RoPE layout。
- 如果 `attn_core_qk_thread_avg_ms / pv_thread_avg_ms` 占大头，优先看 Attention core SME/scratch。
- 如果 `attn_core_softmax_thread_avg_ms` 占大头，优先看 softmax/SVE/fast-exp/mask 跳过。
- 如果 `ffn_w2_ms` 或 `ffn_w1_ms + ffn_w3_ms` 占大头，优先做 FFN tile/GEMM 调度优化。

本地验证：

```text
cmake --build build-phase2a-local --target fuxi_nova_one_step -j 8
bash -n scripts/run_one_step.sh
bash -n scripts/run_one_step_mpi.sh
```

结果：本地非 SME 构建通过，脚本语法通过。目标机需要运行上述 deep detail 日志。

### Phase 2B v2-detail：8p 下 FFN 与 Attention 已接近同等瓶颈

用户拉取 detail 日志：

```text
logs_nova/phase2-b/v2-1p-detail.log
logs_nova/phase2-b/v2-8p-detail.log
```

注意：当前 `block_detail=1` 只输出 block 顶层分项：

```text
total_ms / attn_ms / ffn_ms / norm1_ms / norm2_ms / residual1_ms / residual2_ms
```

它没有继续展开 Attention 内部的 `QKV projection / RoPE pack / QK / softmax / P pack / PV / WO`，也没有展开 FFN 内部的 `W1/W3/gate/W2`。因此本轮 detail 可以判断 Attention vs FFN 的主次，但还不能决定 Attention 内部下一刀应该砍哪一段。

1p 结果：

```text
v2-1p-detail:
  one_step_wall_avg=44217.518ms
  block_chain=42322.888ms
  30 blocks 平均:
    total=1410.040ms
    attention=764.520ms
    ffn=589.577ms
    norm1=15.340ms
    norm2=15.271ms
    residual1=9.295ms
    residual2=9.197ms
```

占比：

```text
attention: 54.22%
ffn:       41.81%
norm/residual/other 合计约 3.97%
```

8p 结果：

```text
v2-8p-detail:
  one_step_wall_avg=65326.560ms
  rank_min=64336.109ms
  rank_max=66184.063ms
  block_chain by rank:
    numa8  58525.276ms
    numa9  59746.879ms
    numa10 58580.176ms
    numa11 58907.489ms
    numa12 59999.421ms
    numa13 59870.896ms
    numa14 60240.431ms
    numa15 60484.396ms
```

240 个 block 样本平均：

```text
total=1984.470ms
attention=926.558ms
ffn=1000.696ms
norm1=15.681ms
norm2=15.587ms
residual1=9.402ms
residual2=9.493ms
unaccounted=7.053ms
```

占比：

```text
ffn:       50.43%
attention: 46.69%
norm/residual/other 合计约 2.88%
```

8p 的偶数/奇数 block：

```text
even blocks:
  total=1995.236ms
  attention=931.362ms
  ffn=1008.127ms

odd blocks:
  total=1973.703ms
  attention=921.755ms
  ffn=993.265ms
```

结论：v2 之后奇偶 block 已经没有明显系统性差异。mask/shift 不再是可见的一阶瓶颈；多进程下主要压力是 FFN 和 Attention 两个大算子本身。

rank 间分布：

```text
rank0 numa8:  total=1950.572ms, attention=927.579ms, ffn=965.626ms
rank1 numa9:  total=1991.132ms, attention=938.669ms, ffn=994.863ms
rank2 numa10: total=1952.238ms, attention=921.272ms, ffn=973.592ms
rank3 numa11: total=1963.125ms, attention=922.110ms, ffn=983.688ms
rank4 numa12: total=1999.736ms, attention=934.443ms, ffn=1008.397ms
rank5 numa13: total=1995.446ms, attention=956.351ms, ffn=982.142ms
rank6 numa14: total=2007.595ms, attention=905.656ms, ffn=1045.006ms
rank7 numa15: total=2015.915ms, attention=906.386ms, ffn=1052.257ms
```

这说明 NUMA8-15 的 8p 口径比较稳定，长尾不是主要问题。`numa14/15` 的 FFN 略慢，`numa13` 的 attention 略慢，但差距在合理范围内。

与 1p 的差异：

- 1p：Attention 更重，`764.5ms` vs FFN `589.6ms`。
- 8p：FFN 略重，`1000.7ms` vs Attention `926.6ms`。

这符合之前的经验：多进程下 GEMM/FFN 对 die 内 DDR/HBM/权重读带宽和共享资源更敏感，Attention tiling 本身扩展性相对更好。即使当前 FFN intermediate 已经 tiled 并且部分进 HBM，FFN 的三次大 GEMM 仍然是 8p 下最重部分。

优化判断：

```text
短期 P0:
  需要新增更深的 detail 输出，展开 AttentionPipeline 和 FFN 内部分项。
  当前日志还不能回答 QKV/RoPE/QK/softmax/PV/WO 谁最重，也不能回答 FFN 的 W1/W3/W2 谁最重。

短期 P1:
  如果不先加更深 detail，盲目做 QKV 直出 packed 风险偏高。
  因为当前 8p 中 FFN 已经略重于 Attention，单做 Attention 未必给 8p 带来最大收益。

短期 P2:
  scratch HBM 仍可做，但它只剩约 136 MiB，预期收益可能小于 H0/H1/H2。
  它的价值更偏向完善 HBM workspace 设计，而不是最大性能收益。

中期:
  8p/16p 目标下应把 FFN 作为同等优先级优化对象。
  可优先研究 FFN tile_rows、W1/W3 同 tile 调度、W2 输入布局和 FFN scratch/tile HBM 细节。

中期:
  Attention 方向仍最有论文价值的是 QKV projection 直出 packed+RoPE layout，取消 fused_qkv。
  但在动手前需要先知道 Attention 内部 projection/rope/core/wo 的占比。
```

建议下一步：

```text
先实现 Phase2C-detail：增加 deep block detail。
每个 block 输出：
  Attention:
    projection_pack_only_ms
    projection_ms
    rope_pack_ms
    attention.wall_ms
    qk_thread_avg_ms
    softmax_thread_avg_ms/min/max
    pv_thread_avg_ms
    p_pack_thread_avg_ms
    wo.input_layout_ms
    wo.projection_ms
  FFN:
    w1_ms
    w3_ms
    gate_ms
    w2_ms
    total_ms

再用 NUMA8-15 跑 8p deep detail。
```

只有拿到这个 deep detail 后，下一步选择才有足够依据：

- 如果 Attention 的 `projection + rope_pack + wo.input_layout` 很大，做 QKV 直出 packed+RoPE。
- 如果 Attention core 的 `qk/pv` 很大，继续优化 SME attention core 或 scratch HBM。
- 如果 `softmax` 很大，考虑 SVE softmax/近似 exp/按 mask 跳过。
- 如果 FFN 的 `w2_ms` 或 `w1+w3` 主导，优先 FFN tile/GEMM 调度。

### Phase 2B v2 结果分析：HBM hidden slot 明显改善 8p，后续转向 scratch/deconv/QKV 融合

用户拉取日志：

```text
logs_nova/phase2-b/v2-1p.log
logs_nova/phase2-b/v2-8p.log
```

运行配置：

```text
v2-1p:
  CPU_BIND=304-339
  hbm_workspace=1
  hbm_node=24
  check_reference=1

v2-8p:
  NUMA_LIST=8-15
  MPI_NP=8
  hbm_workspace=1
  hbm_node=24..31
  check_reference=0
```

正确性：

```text
v2-1p:
  nonfinite_dida_output=0
  checksum_dida_output=3247763017.717733
  dida_output_vs_stage10:
    max_abs=1117.609375
    mean_abs=0.474815932
    rmse=3.419591769
    rmse/ref_std=0.008327023%

v2-8p:
  各 rank nonfinite_dida_output=0
  各 rank checksum_dida_output=3247763017.717733
```

该 correctness 与 Phase2A 1p 完全一致，说明 `H0/H1/H2` alias 没有破坏数值语义。

内存统计：

```text
Phase2B v1:
  workspace logical=8968.995 MiB
  workspace capacity=6754.688 MiB
  DDR capacity bytes=4398449616
  HBM logical bytes=5006222848
  HBM physical capacity=2560.000 MiB
  VmRSS after_workspace_alloc 约 13548.7 MB

Phase2B v2:
  workspace logical=8968.995 MiB
  workspace capacity=3772.688 MiB
  DDR capacity bytes=466289616
  HBM logical bytes=8938382848
  HBM physical capacity=3328.000 MiB
  VmRSS after_workspace_alloc 约 10494.0 MB
```

变化：

```text
workspace physical capacity: 6754.688 -> 3772.688 MiB，减少 44.1%
DDR workspace capacity:      4398.4 MB -> 466.3 MB，减少约 89.4%
after_workspace_alloc RSS:   13.55 GB -> 10.49 GB，减少约 22.5%
```

性能：

```text
v2-1p:
  one_step_wall=44379.246ms
  block_chain=42470.085ms

Phase2A v1-1p:
  one_step_wall=48033.842ms
  block_chain=46061.125ms

v2-1p 相比 Phase2A v1-1p 提升约 7.6%。
```

8p 结果：

```text
v2-8p:
  rank_avg=65725.296ms
  rank_min=64763.082ms
  rank_max=67127.196ms
```

与历史日志中同 `NUMA8-15` 子集对比：

```text
Phase2A 12p 中 NUMA8-15 子集:
  one_step 平均约 77203.028ms
  block_chain 平均约 70983.084ms
  block 平均约 2365.563ms

Phase2B v1 12p 中 NUMA8-15 子集:
  one_step 平均约 69641.861ms
  block_chain 平均约 63700.460ms
  block 平均约 2122.733ms

Phase2B v2 8p NUMA8-15:
  one_step 平均 65725.296ms
  block_chain 平均约 59982.099ms
  block 平均约 1999.029ms
```

收益：

```text
v2 vs Phase2A 同 NUMA8-15 子集:
  one_step 提升约 14.9%
  block_chain 提升约 15.5%

v2 vs Phase2B v1 同 NUMA8-15 子集:
  one_step 提升约 5.6%
  block_chain 提升约 5.8%
  block 平均耗时提升约 5.8%
```

解释：

- v2 迁移的是 block 内反复读写的 hidden 临时槽，因此收益主要体现在 30 层 Swin block chain，而不是 patch/deconv 等一次性阶段。
- `token_to_window/window_to_token` 从 4ms 级下降到约 1.5ms，符合 hidden layout copy 读写 HBM 后带宽更好的预期，但这部分绝对耗时很小，不是主收益来源。
- `block_avg` 从 v1 子集的约 2123ms 降到 v2 的约 1999ms，说明 HBM hidden slot 对 Attention/FFN 主体也有实际帮助。
- v2-8p 的 rank 分布较健康：`64.76s ~ 67.13s`，没有 NUMA0 那种异常长尾。

当前瓶颈判断：

- v2 后 workspace DDR capacity 已只剩约 466 MB，继续简单“搬大 buffer 到 HBM”的空间已经不大。
- Swin block 仍占绝大多数 wall time：v2-8p 中 block_chain 平均约 59.98s / one_step 65.73s。
- 单 block 平均约 2.0s，slowest attention 约 0.95~1.22s，slowest FFN 约 1.22~1.28s。Attention 与 FFN 都是核心瓶颈，不能只优化其中一个。

后续建议优先级：

```text
P0: 先补一次 v2 block_detail 诊断。
    需要平均 attention.total / qkv / rope_pack / qk / softmax / pv / wo / ffn 分项，
    现在只有 summary 的 slowest_attn/slowest_ffn，不足以决定下一刀。

P1: Phase2B v3 迁移 per-thread scratch 到 HBM arena。
    当前 scratch 仍是 DDR vector/posix allocation，逻辑约 136 MiB。
    这不一定带来大收益，但能完成 Phase2A HBM plan，且论文叙述上形成完整 workspace tier 管理。

P2: QKV projection 直出 packed+RoPE layout，取消 fused_qkv 中间。
    当前每层仍写 fused_qkv [80000,4608] 约 703 MiB，再读它做 RoPE+pack。
    如果把 QKV GEMM 输出直接按 window/head/padded-token layout 写入 packed Q/K/V，并融合 RoPE，
    可以减少一轮大中间读写，并缩小/释放 slot_L0 中的 fused_qkv 生命周期。

P3: deconv tiled，取消完整 upper_deconv_gemm。
    当前 upper_deconv_gemm 约 1.39 GiB，占据 slot_L0 尺寸上限。
    性能上 deconv 只占几百 ms，不是最大瓶颈；但做 tiled 后可把 slot_L0 从 1536 MiB 降下来，
    给未来 scratch、输入 staging 或更激进的 HBM 预取留空间。

P4: FFN 更深优化。
    当前 tiled FFN 已减少容量，但 W1/W3/W2 GEMM 仍是大量 BF16 GEMM。
    后续可尝试 FFN tile_rows sweep、W1/W3 同 tile 内调度融合、或权重/输出 layout 进一步减少写回。
```

短期推荐下一步：

```text
先做 P0：给 v2 加/跑 block_detail 汇总脚本或日志解析，明确平均分项。
如果 attention 的 QKV/RoPE/layout 占比高，优先 P2。
如果 FFN 占比更高，优先 FFN tile/GEMM 调度。
如果二者接近，先做 P1 scratch HBM，因为工程风险最低。
```

### Phase 2B v2：迁移 H0/H1/H2 hidden 临时槽到 HBM，8p 暂定使用 NUMA8-15

用户完成 `swap01` 后继续观察到 NUMA0 仍可能不稳定，因此短期不再把 NUMA0 稳定性作为主线问题处理。后续多进程调优优先使用：

```text
NUMA_LIST=8-15
MPI_NP=8
```

理由是当前机器带宽瓶颈主要发生在 die 内；在规避异常 NUMA0 的前提下，`8-15` 的 8p 结果仍可用于判断单 die/多 die 带宽压力、HBM workspace、Attention/FFN 优化方向。论文中若使用该口径，需要明确写为稳定 NUMA 子集实验，不能直接冒充完整 16p。

本次代码变更把 Phase2A HBM 计划中的 `H0/H1/H2` 三个 hidden 临时槽接入 `fuxi_nova_one_step`：

```text
slot_H0 256 MiB:
  patch_gemm / const_gemm
  norm1_out / wo_input / attention_canonical_output / norm2_out
  final_block_token_major

slot_H1 256 MiB:
  patch_middle / const_middle / h_start
  shifted_attention_input / attention_windows_output / ffn_output

slot_H2 256 MiB:
  const_embed / after_attention / final_h
```

这些对象的逻辑大小都是 `[80000,1536] bf16 = 234.375 MiB`，可以放入单个 256 MiB slot。`h0` 仍保留在 DDR，因为它从 patch embed 后一直活到 final AdaLN，但 30 个 Swin blocks 中间不访问；放入 HBM 会长期占用 234 MiB 热容量，收益不明确。

重要 alias 安全点：

- `wo_input` 与 `attention_windows_output` 没有放到同一个 slot，避免 WO GEMM 输入输出别名。
- shifted block 中 `attention_windows_output` 与 `attention_canonical_output` 分别放在 `H1/H0`，避免 unshift 输入输出别名。
- `after_attention` 放在 `H2`，`norm2_out` 放在 `H0`，`ffn_output` 放在 `H1`，满足 FFN 前后 residual 的三路输入输出需求。

HBM 物理容量从 v1 的：

```text
slot_L0 1536 MiB + slot_L1 768 MiB + slot_STATE 256 MiB = 2560 MiB
```

变为 v2 的：

```text
slot_L0 1536 MiB + slot_L1 768 MiB + slot_H0/H1/H2 768 MiB + slot_STATE 256 MiB = 3328 MiB
```

仍低于单 NUMA 4 GiB HBM。由于 16 个 hidden tensor 从 DDR vector 迁移到 3 个 HBM alias slot，预期 `workspace_accounting` 的总 physical capacity 会从 v1 的约 `6754.7 MiB` 降到约 `3772.7 MiB`，但 logical tensor 总量基本不变；变化的本质是 lifetime alias 和 tier 迁移，而不是模型中间语义减少。

`slot_SCRATCH 192 MiB` 暂未迁移，因为当前 per-thread scratch 由 `ProjectionScratch`、`RopeScratch`、`AttentionScratch` 的 `posix_memalign/std::vector` 管理；迁移它需要单独重写 scratch arena 和 memory accounting，适合作为 Phase2B v3。

建议目标机验证：

```bash
FUXI_NOVA_LOG_DIR=../logs_nova/phase2-b \
FUXI_NOVA_LOG_NAME=v2-8p-numa8-15-hbm-hidden.log \
FUXI_NOVA_NUMA_LIST=8-15 \
FUXI_NOVA_MPI_NP=8 \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_HBM_NODE=-1 \
FUXI_NOVA_MEMORY_REPORT=1 \
FUXI_NOVA_MEMORY_DETAIL=0 \
scripts/run_one_step_mpi.sh
```

可选 correctness 只建议 1p 做：

```bash
FUXI_NOVA_LOG_DIR=../logs_nova/phase2-b \
FUXI_NOVA_LOG_NAME=v2-1p-numa8-hbm-hidden-check.log \
FUXI_NOVA_CPU_BIND=304-339 \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_HBM_NODE=-1 \
FUXI_NOVA_CHECK=1 \
scripts/run_one_step.sh
```

本地验证：

```text
cmake --build build-phase2a-local --target fuxi_nova_one_step -j 8
bash -n scripts/run_one_step.sh
bash -n scripts/run_one_step_mpi.sh
```

结果：本地非 SME 构建通过，脚本语法通过。目标机需要验证 HBM v2 correctness 和 8p 性能。

### Phase 2B 补充诊断：异常限定为 `CPU NUMA0 + HBM16` 配对

用户完成 1p 交叉诊断，结论为：

```text
CPU NUMA0 + HBM16: 不稳定
CPU NUMA0 + HBM17: 稳定
CPU NUMA1 + HBM16: 稳定
CPU NUMA1 + HBM17: 稳定
```

这说明问题不是单纯的 NUMA0 计算侧异常，也不是单纯的 HBM16 内存节点异常，而是 `NUMA0 -> HBM16` 这条本地 CPU/HBM 配对路径异常。它也解释了为什么 Stage10-C、Phase2A 或 HBM-off 的 NUMA0 路径可以正常，而 Phase2B 默认自动映射 `0->16` 后出现 attention 长尾。

本次代码变更：

- `fuxi_nova_one_step` 新增 `--hbm-node-map MAP`，格式为 `cpu_numa:hbm_node`，仅在 `--hbm-node -1` 自动推断模式下生效。
- `scripts/run_one_step.sh` 与 `scripts/run_one_step_mpi.sh` 新增 `FUXI_NOVA_HBM_NODE_MAP`。
- 默认行为不变：没有设置 map 时仍为 `hbm_node = hbm_node_base + first_cpu / cpu_stride`。

建议的规避策略：

```bash
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_HBM_NODE=-1 \
FUXI_NOVA_HBM_NODE_MAP=0:17,1:16 \
scripts/run_one_step_mpi.sh
```

这里不建议只写 `0:17`，因为 12p/16p 同时包含 NUMA0 和 NUMA1 时，NUMA1 默认也会使用 HBM17，两个 rank 的 Phase2B HBM workspace 可能挤到同一个 4GB HBM 节点上。`0:17,1:16` 是交换 NUMA0/NUMA1 的 HBM 节点；根据交叉诊断，`0+17` 和 `1+16` 都稳定，而且避免 HBM17 双重占用。

论文记录口径：

- 原始 topology 下可以记录 `0->16` 异常作为硬件/拓扑诊断现象。
- 后续优化对比建议使用固定、可复现的 HBM map，而不是“每轮剔除最慢 rank”。
- 多进程结果同时保留 `raw max`、`median rank` 和固定 topology 策略，避免只报告有利数字。

## 2026-05-20

### Phase 2B 补充实验：MPI 不是必要条件，更可疑的是 HBM node16/numa0 路径

用户继续拉取：

```text
logs_nova/phase2-b/v1-12p-repeat1.log
logs_nova/phase2-b/v1-11p-no-numa0.log
logs_nova/phase2-b/v1-12p-skip-first-cpu.log
logs_nova/phase2-b/v1-1p.log
```

12p 对照：

```text
v1-12p:
  avg=69605.386ms, median=69448.538ms, max=85761.925ms
  慢 rank=rank0/numa0

v1-12p-repeat1:
  avg=69290.901ms, median=69426.193ms, max=77065.835ms
  慢 rank=rank0/numa0

v1-12p-skip-first-cpu:
  avg=69204.103ms, median=69554.370ms, max=76550.027ms
  慢 rank 仍为 rank0/numa0，跳过首核不能根治。

v1-11p-no-numa0:
  avg=67629.415ms, median=69481.868ms, max=71590.404ms
  避开 numa0 后稳定很多，不再出现 85s/77s 级长尾。
```

更关键的是 `v1-1p.log`：它不是 MPI 路径，而是单进程：

```text
numactl --physcpubind=0-35 --localalloc ... --hbm-workspace 1
实际 hbm_node=16
```

该 1p HBM 路径在 numa0 上极端不稳定：

```text
block1: block=5344.9ms, attention=4725.6ms
block2: block=4289.4ms, attention=3629.7ms
block3: block=5086.3ms, attention=4425.7ms
block6: block=8047.6ms, attention=7442.4ms
block7: block=7070.6ms, attention=6444.8ms
```

对照：

```text
phase2-a/v1-1p:
  wall=48033.842ms, max_block=2557.1ms, max_attn=1896.1ms

phase1-b/v33-1p:
  wall=45661.020ms, max_block=1562.7ms, max_attn=835.8ms

stage10-c/v1:
  wall=41675.039ms, max_block=1397.9ms, max_attn=774.5ms
```

判断修正：

- MPI 不是异常的必要条件；非 MPI 1p HBM 也能复现。
- 当前 CPU 绑核/rankfile 逻辑与 FuxiCpp 基本一致：rankfile slot 使用 `numa*38 .. +threads-1`，launcher 通过 affinity 最小 CPU 推断 NUMA。
- Nova 额外有 `ThreadTeam` 的 pthread 级显式 pinning，但 `skip-first-cpu` 不能根治，说明“首核”不是主要因素。
- 当前最可疑的是 Phase2B HBM 路径，尤其是 `numa0 -> hbm_node16`。Stage10-C 与 Phase2A 1p 没有把 Attention 的大中间张量放进 HBM slot，因此它们在 NUMA0 稳定不能证明 HBM16 稳定。

建议下一步做 4 个 1p 诊断：

```text
A. CPU0-35 + HBM off
B. CPU0-35 + force hbm_node=17
C. CPU38-73 + auto hbm_node=17
D. CPU38-73 + force hbm_node=16
```

判读：

```text
如果 A 稳定，说明当前 one_step 生产代码本身不是问题。
如果 B 稳定而 D 不稳定，基本指向 hbm_node16。
如果 C 稳定，说明 HBM17/numa1 单进程路径可用。
如果 A/B 都不稳定，则更像 CPU0-35/numa0 计算侧或系统噪声。
```

指标口径：

- 工程调优阶段可以同时记录 `raw_avg/raw_max/median/avg_excluding_slowest_rank`。
- 论文中不建议只报告剔除长尾后的数值；更稳妥是同时报告原始 worst-rank 和剔除已知异常 NUMA 后的 stable-subset，明确说明排除规则。

详细记录见：

```text
analysis/phase2b_hbm_runtime/v1_12p_analysis.md
```

### Phase 2B v1-12p：HBM 生效，但 rank0/numa0 出现 attention 长尾

用户拉取日志：

```text
logs_nova/phase2-b/v1-12p.log
```

运行配置：

```text
np=12
NUMA_LIST=0,1,2,3,8,9,10,11,12,13,14,15
hbm_workspace=1
threads=36
ffn_tiled=1
ffn_tile_rows=512
memory_report=1
```

正确性：

```text
nonfinite_dida_output=0
所有 rank checksum_dida_output=3247763017.717733
```

内存统计每个 rank 一致：

```text
workspace logical=8968.995 MiB
workspace capacity=6754.688 MiB
HBM logical bytes=5006222848
HBM physical capacity=2560.000 MiB
```

这说明 HBM slot 已按预期生效：约 4774.3 MiB 的逻辑 HBM 对象通过 alias 复用到 2560 MiB 物理 HBM。

性能：

```text
Phase2A v1-12p:
  rank_avg=79549.6ms
  rank_min=67639.8ms
  rank_max=129916.6ms

Phase2B HBM v1-12p:
  rank_avg=69605.4ms
  rank_min=62374.1ms
  rank_max=85761.9ms
```

HBM v1 相比 Phase2A 明显改善平均值和最坏值，但仍有长尾。本次长尾集中在 `rank0/numa0`，不是之前重点观察的 `numa4/numa12`：

```text
rank0 block26: block=3663.5ms  attention=2988.6ms  ffn=621.6ms
rank0 block27: block=5076.2ms  attention=4451.2ms  ffn=562.5ms
rank0 block28: block=8136.9ms  attention=7487.4ms  ffn=596.8ms
rank0 block29: block=5966.5ms  attention=5373.8ms  ffn=530.2ms
```

判断：

- 这不像 HBM slot alias 或 correctness 问题；如果是 HBM 绑定错误，应该稳定影响某个算子或所有 rank，而不是只在 `rank0` 后 4 个 block 暴涨。
- 这不像单纯内存带宽瓶颈；异常 block 中 FFN 反而较快，主要慢在 attention。
- 更像外部 CPU 抢占、系统噪声、IRQ/ksoftirqd、MPI/launcher 噪声或其他未绑定进程干扰。`numa0` 使用 CPU0-35，通常更容易承载系统 housekeeping。

建议下一步验证：

```text
1. 用 FUXI_NOVA_SKIP_BUILD=1 重复跑 Phase2B 12p 2-3 次，确认慢 rank 是否固定在 rank0/numa0。
2. 跑避开 numa0 的对照，例如 FUXI_NOVA_NUMA_LIST=1-3,8-15 的 11p。
3. 跑保留 numa0 但跳过每个 NUMA 首核的对照，例如 FUXI_NOVA_THREADS=35 FUXI_NOVA_CPUS_PER_RANK=36 FUXI_NOVA_PIN_CPU_OFFSET=1。
4. 若要证明外部进程干扰，需要加入 OS noise monitor，运行期间采样 rank CPU 范围内的 ps/pidstat。
```

详细分析见：

```text
analysis/phase2b_hbm_runtime/v1_12p_analysis.md
```

### Phase 2B：加入 workspace 内存监控与第一版 HBM slot runtime

本次把 Phase2A-HBM 设计落到 `fuxi_nova_one_step` 生产入口中，先实现保守但可验证的 HBM v1：

```text
slot_L0 1536 MiB:
  patch_im2col
  fused_qkv + attention_packed_output
  upper_deconv_gemm

slot_L1 768 MiB:
  packed_q + packed_k + packed_v
  tiled FFN w1_gate + w3_out
  lower_deconv_gemm

slot_STATE 256 MiB:
  block_hidden
```

默认 `threads=36, ffn_tile_rows=512` 时，迁移到 HBM slot 的逻辑对象合计约 4774.3 MiB；由于生命周期复用，实际 HBM 物理分配为 2560 MiB，理论上比逐对象常驻分配少约 2214.3 MiB。

关键决策：

- 第一版不迁移 `norm1_out/shifted_attn_input/wo_input/after_attn/norm2_out/ffn_output` 等 hidden 临时槽，避免一次性引入过多 alias 语义导致正确性问题难以定位。
- `patch_im2col`、`fused_qkv`、`upper_deconv_gemm` 复用 `slot_L0`；这些对象生命周期不重叠。
- packed Q/K/V、tiled FFN 两个 tile、`lower_deconv_gemm` 复用 `slot_L1`；Attention 和 FFN/deconv 生命周期不重叠。
- `block_hidden` 单独放入 `slot_STATE`，因为它贯穿 30 个 Swin blocks，并且每层都读写。
- HBM slot 分配后会清零一次，使语义对齐原先 `std::vector(size)` 的零初始化；这只影响初始化阶段，不计入单步推理 wall time。
- 若 `--hbm-workspace 1` 且 `--hbm-node -1`，程序根据当前 CPU affinity 自动推断 HBM NUMA node：`hbm_node = hbm_node_base + first_allowed_cpu / cpu_stride`，默认即 `16 + first_cpu / 38`。
- `scripts/run_one_step.sh` 与 `scripts/run_one_step_mpi.sh` 在 `FUXI_NOVA_HBM_WORKSPACE=1` 时自动用 `FUXI_NOVA_ENABLE_NUMA=ON` 编译；如果跳过编译但 binary 不是 NUMA build，程序会显式报错。

新增运行参数：

```text
--hbm-workspace 0|1
--hbm-node N
--hbm-node-base N
--cpu-stride N
--memory-report 0|1
--memory-detail 0|1
```

新增脚本环境变量：

```text
FUXI_NOVA_HBM_WORKSPACE
FUXI_NOVA_HBM_NODE
FUXI_NOVA_HBM_NODE_BASE
FUXI_NOVA_CPU_STRIDE
FUXI_NOVA_MEMORY_REPORT
FUXI_NOVA_MEMORY_DETAIL
```

内存监控输出：

- `memory_status`：读取 `/proc/self/status` 的 `VmRSS/VmHWM/VmSize`，用于观察完整进程 RSS 峰值。
- `workspace_accounting`：统计 `OneStepWorkspace` 具名 tensor 的 logical bytes、DDR vector/scratch capacity bytes、HBM slot physical capacity bytes。
- `workspace_buffer`：仅在 `--memory-detail 1` 时输出每个 buffer 的明细；MPI 多进程默认不建议打开，避免日志过长。

统计口径说明：

- workspace accounting 对 `OneStepWorkspace` 的 vector capacity、raw scratch 和 HBM slot 是运行时实测/构造期精确统计。
- 它仍不等于完整 RSS；完整 RSS 还包含输入输出 f32 buffer、`OneStepAssets` 权重与 packed weights、初始化临时权重、MPI runtime、线程栈、动态库和文件缓存。
- HBM tensor 的 `logical_bytes` 是“被映射到 HBM 的逻辑对象总量”，HBM slot 的 `capacity_bytes` 是真实物理分配量；由于 slot alias，HBM logical 可以大于 HBM physical，这是预期现象。

配套文档：

```text
analysis/phase2b_hbm_runtime/README.md
```

本地验证：

```text
cmake --build build-phase2a-local --target fuxi_nova_one_step -j 8
bash -n scripts/run_one_step.sh
bash -n scripts/run_one_step_mpi.sh
./build-phase2a-local/fuxi_nova_one_step --help
```

结果：本地非 SME 构建通过，脚本语法通过，CLI 新参数可见。HBM/SME runtime 需要目标机验证。

### Phase 2A-HBM：设计 4 GiB HBM workspace 静态复用方案

用户拉取 Phase2A 结果：

```text
phase2-a/v1-1p.log:
  one_step_wall=48033.8ms
  block_chain=46061.1ms
  ffn_ms 平均约 582.7ms，attention 有个别 outlier，最大约 1896.1ms。

phase2-a/v1-12p.log:
  rank_avg=79549.6ms
  rank_min=67639.8ms
  rank_max=129916.6ms
  rank0 后段仍出现 attention 长尾，block29 attention=10514.9ms。
```

判断：

- Phase2A 的性能与 Phase1-B 基本同量级，1p/12p 的 wall time 差异主要受 Attention outlier 和多进程长尾影响，不能说明 tiled FFN 本身退化。
- Phase2A 的主要价值是把 `w1_gate + w3_out` 从 1250.0 MiB 降到 288.0 MiB，为 HBM workspace 复用创造空间。

本次生成 HBM workspace 方案：

```text
analysis/phase2a_hbm_plan/phase2a_hbm_workspace_plan.svg
analysis/phase2a_hbm_plan/phase2a_workspace_sizes.csv
analysis/phase2a_hbm_plan/hbm_slots.csv
analysis/phase2a_hbm_plan/README.md
analysis/phase2a_hbm_plan/generate_hbm_plan.py
```

Phase2A 默认 `threads=36, ffn_tile_rows=512` 时，`OneStepWorkspace` 具名逻辑 tensor 合计约：

```text
8968.9 MiB / 8.76 GiB
```

因此即使做了 tiled FFN，也不能把当前全部 workspace 独立放进单 NUMA 4 GiB HBM；必须做静态 arena + 生命周期 alias。

推荐 HBM slot：

```text
slot_L0      1536 MiB  patch_im2col -> fused_qkv/O_packed -> upper_deconv_gemm
slot_L1       768 MiB  packed Q/K/V -> Phase2A FFN tile -> lower_deconv_gemm
slot_H0       256 MiB  hidden 临时槽 1
slot_H1       256 MiB  hidden 临时槽 2
slot_H2       256 MiB  hidden 临时槽 3
slot_STATE    256 MiB  block_hidden，30 blocks HBM 常驻
slot_SCRATCH  192 MiB  Projection/RoPE/Attention scratch
guard         576 MiB  对齐、页粒度、未来 metadata 和调试余量
```

主动 HBM 分配合计 3520 MiB / 3.44 GiB，保留 576 MiB guard。

关键决策：

- `patch_im2col` 应进入 HBM，但 patch 结束后必须 alias 给 Attention/deconv 大槽，不能作为独立常驻 vector。
- `block_hidden` 建议 HBM 常驻，因为它贯穿 30 个 blocks，并且每层都读写。
- `h0` 默认放 DDR。它虽然从 patch 保留到 final AdaLN，但中间 30 blocks 不访问，放 HBM 会长期占用 234.4 MiB 热容量。
- `fused_qkv`、packed Q/K/V、Phase2A FFN tile 是 block 内 HBM 优先对象；Attention 与 FFN 生命周期不重叠，应复用 `slot_L1`。
- `upper_deconv_gemm` 当前完整物化 1.39 GiB，可以复用 `slot_L0`。后续 deconv tiled 后，`slot_L0` 有机会缩小。

关于统计口径：

- 当前 CSV/SVG 对 `OneStepWorkspace` 中具名 tensor 的逻辑元素数是精确的，shape/dtype/元素数来自当前代码常量和构造函数。
- 这不是完整进程 RSS，也不是 allocator 实测值。未包含 `std::vector::capacity()` 可能大于 `size()` 的实现细节、malloc/libnuma metadata、页对齐、外部 f32 输入输出、`OneStepAssets` 权重和 packed weights、初始化阶段临时权重副本、MPI runtime、线程栈、动态库、文件缓存以及 reference check dump。
- 如果要精确到运行时内存，需要下一步新增 `WorkspaceAccounting`，打印每个 vector 的 `size/capacity/bytes/tier/numa_node`，并结合 `/proc/self/status` 的 `VmRSS/VmHWM`。

### Phase 2A：FFN tiled 中间内存压缩

本次把 SwinBlock 内部 FFN 从全量物化路径改成默认启用的 row-tiled 流水路径。

原始路径：

```text
norm2_out
  -> W1 GEMM -> w1_gate [80000,4096] 625.0 MiB
  -> W3 GEMM -> w3_out  [80000,4096] 625.0 MiB
  -> SiLU(w1) * w3，原位写回 w1_gate
  -> W2 GEMM -> ffn_output [80000,1536]
```

Phase 2A 路径：

```text
for each thread-owned row tile:
  norm2_out[row_tile]
    -> W1 GEMM -> thread_local_w1_gate [tile_rows,4096]
    -> W3 GEMM -> thread_local_w3_out  [tile_rows,4096]
    -> SiLU(w1) * w3
    -> W2 GEMM -> ffn_output[row_tile]
```

默认参数：

```text
--ffn-tiled 1
--ffn-tile-rows 512
```

在 `threads=36, tile_rows=512` 下：

```text
旧 w1_gate + w3_out: 1250.0 MiB
新 thread-local tile: 288.0 MiB
理论减少: 962.0 MiB
```

实现范围：

- `model_sme.h` 新增 `FfnTileScratchView`，`FfnSmeArgs`、`SwinBlockSmeArgs`、`SwinBlockChainSmeArgs`、`DecoderOneStepSmeRuntime` 均携带 tiled FFN 开关和 tile scratch 表。
- `run_ffn_token_flow()` 在 `args.tiled=true` 时进入 tiled 路径，每个线程使用自己的 `w1_gate/w3_out` tile buffer，按 row tile 执行 W1/W3/gate/W2，再写回全量 `ffn_output`。
- `OneStepWorkspace` 在 tiled FFN 默认开启时不再分配完整 `w1_gate/w3_out`，而是分配 `threads * ffn_tile_rows * ffn_hidden` 的 tile backing storage。
- `fuxi_nova_one_step` 新增运行参数 `--ffn-tiled 0|1` 和 `--ffn-tile-rows N`。
- `scripts/run_one_step.sh` 与 `scripts/run_one_step_mpi.sh` 新增环境变量 `FUXI_NOVA_FFN_TILED`、`FUXI_NOVA_FFN_TILE_ROWS`。

计时口径变化：

- `ffn.total_ms` 仍是真实 FFN wall time。
- tiled 路径下 `ffn.w1_ms/w3_ms/gate_ms/w2_ms` 是各线程累计子阶段耗时的最大值，不再是全局 barrier wall time；这是因为 tiled 路径没有全局 W1/W3/gate/W2 分段 barrier。

配套说明：

```text
analysis/phase2a_ffn_tiled/README.md
```

建议目标机验证：

```bash
FUXI_NOVA_LOG_DIR=../logs_nova/phase2-a \
FUXI_NOVA_LOG_NAME=v1-1p-tile512.log \
FUXI_NOVA_FFN_TILED=1 \
FUXI_NOVA_FFN_TILE_ROWS=512 \
scripts/run_one_step.sh

FUXI_NOVA_LOG_DIR=../logs_nova/phase2-a \
FUXI_NOVA_LOG_NAME=v1-12p-tile512.log \
FUXI_NOVA_NUMA_LIST=0-3,8-15 \
FUXI_NOVA_MPI_NP=12 \
FUXI_NOVA_FFN_TILED=1 \
FUXI_NOVA_FFN_TILE_ROWS=512 \
scripts/run_one_step_mpi.sh
```

如果性能退化，优先 sweep `FUXI_NOVA_FFN_TILE_ROWS=512/1024/2048`。`1024` 会把 FFN tile buffer 提升到 576.0 MiB，但 kernel 调用次数更少，可能更快。

本地验证：

```text
cmake --build build-phase2a-local --target fuxi_nova_one_step -j 8
c++ -std=c++17 -Wall -Wextra -Wpedantic -Iinclude -c src/model/sme_model.cpp -o /private/tmp/fuxi_nova_sme_model_phase2a.o
cmake --build build-phase2a-bench-local -j 8
```

结果：本地非 SME app/bench 构建通过；`sme_model.cpp` 作为普通 C++ 翻译单元编译通过。目标机 SME runtime 正确性和性能需要用户运行上述脚本验证。

### Phase 1-B v33：生成当前 one-step 物化张量数据流图，确认 HBM 前应先压缩中间内存

用户补充当前 1p 与 12p baseline：

```text
v33-1p-baseline:
  one_step_wall=45661.0ms
  block_chain=43734.3ms
  even_avg_block=1444.2ms, odd_avg_block=1470.9ms

v33-12p-baseline:
  rank_avg=76424.0ms
  rank_min=68526.0ms
  rank_max=101813.1ms
  慢 rank 主要在后段 Attention 出现长尾。
```

本次生成当前生产路径的物化张量数据流图和尺寸表：

```text
analysis/phase1_b_memory_flow/current_one_step_materialized_tensors.svg
analysis/phase1_b_memory_flow/workspace_sizes.csv
analysis/phase1_b_memory_flow/README.md
analysis/phase1_b_memory_flow/generate_memory_flow.py
```

关键尺寸来自 `src/app/fuxi_nova_one_step.cpp::OneStepWorkspace` 与 `src/model/sme_model.cpp::run_decoder_one_step_dida_direct`：

```text
当前 OneStepWorkspace 合计约 9930.9 MiB / 9.70 GiB。
Embedding/入口阶段 + block_hidden: 2999.9 MiB / 2.93 GiB
Attention 逻辑中间: 3069.4 MiB / 3.00 GiB
FFN 逻辑中间: 1718.8 MiB / 1.68 GiB
Final/deconv: 2006.8 MiB / 1.96 GiB
Per-thread scratch: 136.1 MiB
```

最重要的单项中间张量：

```text
patch_im2col [80000,6886] bf16: 1050.7 MiB
fused_qkv [80000,4608] bf16: 703.1 MiB
packed Q/K/V/O [128,24,640,64] bf16: 4 * 240.0 MiB
w1_gate + w3_out [80000,4096] bf16: 2 * 625.0 MiB
upper_deconv_gemm [80000,65*144] bf16: 1428.2 MiB
hidden 类 [80000,1536] bf16: 单个 234.4 MiB，当前有多份常驻。
```

结论：

- 当前实现仍是“每个逻辑 tensor 一个 `std::vector`”的静态常驻 workspace，不是 lifetime alias 的静态内存池。
- 单 NUMA HBM 只有 4 GiB，而当前 workspace 约 9.70 GiB，因此不应该直接尝试把完整 workspace 搬进 HBM。
- HBM 前先做 Attention/FFN/deconv 中间内存压缩是合理的。这样既能让 HBM ablation 更可控，也能减少 DDR/HBM 之间的容量压力和带宽压力。
- 优先级建议：
  - P0：FFN 分块/融合，避免完整物化 `w1_gate` 和 `w3_out` 两个 625 MiB buffer。
  - P1：Attention QKV projection 直出 packed layout，避免 `fused_qkv` 常驻，并逐步合并 O layout 与 WO A-packing。
  - P2：deconv tiled GEMM + scatter，避免完整物化 1.39 GiB 的 `upper_deconv_gemm`。
  - P3：建立 lifetime-based static workspace pool，让 patch im2col、Attention、FFN、deconv 的互斥生命周期复用同一批 slot。
  - P4：在完成 P0/P2 或静态复用后，再把 `block_hidden`、Attention/FFN hot tiles、deconv tile buffer 放入 HBM 做 ablation。

### Phase 1-B v32：确认 die1 问题独立于 35t/36t 与 NUMA 副本路径，新增 die-level memory bench

用户补充目标机实验：

```text
die0-only 36t:
  正常。

v31 A: die1-only 36t，pin_cpu_offset=0:
  完美复现问题。rank1/NUMA5 偏慢，rank0/NUMA4 直接无法启动/无法进入有效 block。

v31 B: die1-only 关闭 duplicated binary/assets:
  同样完美复现问题。rank1/NUMA5 偏慢，rank0/NUMA4 直接无法启动/无法进入有效 block。
```

结论更新：

- die1 异常已经基本排除 `35t + pin_cpu_offset=1` 的副作用。
- die1 异常也基本排除 Nova executable/assets NUMA duplication 路径的副作用。
- 早期 `0-3` rank0 拖尾和当前 die1 问题应继续视为两类问题：前者主要由 ThreadTeam 主线程参与计算、消除 rank 内超订阅解决；后者跟随物理 die1/NUMA4/5。
- 论文和性能优化主线先转向稳定的 `12p on die0/2/3`，即 NUMA `0-3,8-15`。die1 作为机器状态/系统层异常单独诊断，不阻塞 Nova 主线。

本次代码改动：

- `RuntimeAllocator` 支持在 `FUXI_NOVA_ENABLE_NUMA=ON` 时对 `RuntimeMemoryTier::DDR + explicit numa_node` 也使用 `numa_alloc_onnode()`，不再只有 HBM 能显式按 NUMA node 分配。
- `memory_bandwidth_bench` 改为使用生产 `fuxi_nova::ThreadTeam`，让内存测试的线程池语义和 one-step hot path 一致：`threads` 是总计算线程数，主线程参与计算。
- `memory_bandwidth_bench` 新增参数：

```text
memory_bandwidth_bench \
  [stream_mib_per_array=512] \
  [threads=hardware] \
  [repeat=10] \
  [warmup=2] \
  [layout_windows=128] \
  [alloc=posix|ddr|hbm] \
  [numa_node=-1]
```

- `alloc=posix` 保持原先 `posix_memalign + first-touch` 行为。
- `alloc=ddr numa_node=i` 显式在 DDR NUMA node `i` 上分配。
- `alloc=hbm numa_node=16+i` 显式在 HBM NUMA node `16+i` 上分配。
- 输出增加 `runtime numa_enabled`、当前 CPU、`Cpus_allowed_list`、allocation mode、allocation node、`ThreadTeam` pin map。
- 新增 `scripts/run_memory_numa_bench.sh`，用于按 NUMA list 顺序运行 DDR/HBM 诊断。

推荐 die1 内存诊断：

```bash
FUXI_NOVA_NUMA_LIST=4-7 \
FUXI_NOVA_MEMORY_TIERS=ddr,hbm \
FUXI_NOVA_THREADS=36 \
FUXI_NOVA_CPUS_PER_RANK=36 \
FUXI_NOVA_PIN_CPU_OFFSET=0 \
FUXI_NOVA_LOG_PATH=../logs_nova/phase1-b/v32-memory-die1.log \
./scripts/run_memory_numa_bench.sh
```

如果想对齐此前保守运行方式：

```bash
FUXI_NOVA_NUMA_LIST=4-7 \
FUXI_NOVA_MEMORY_TIERS=ddr,hbm \
FUXI_NOVA_THREADS=35 \
FUXI_NOVA_CPUS_PER_RANK=36 \
FUXI_NOVA_PIN_CPU_OFFSET=1 \
FUXI_NOVA_LOG_PATH=../logs_nova/phase1-b/v32-memory-die1-35t-offset1.log \
./scripts/run_memory_numa_bench.sh
```

推荐健康 12p 对照：

```bash
FUXI_NOVA_NUMA_LIST=0-3,8-15 \
FUXI_NOVA_MEMORY_TIERS=ddr,hbm \
FUXI_NOVA_THREADS=36 \
FUXI_NOVA_CPUS_PER_RANK=36 \
FUXI_NOVA_PIN_CPU_OFFSET=0 \
FUXI_NOVA_LOG_PATH=../logs_nova/phase1-b/v32-memory-12p-healthy.log \
./scripts/run_memory_numa_bench.sh
```

判定口径：

- 如果 die1 的 DDR/HBM STREAM bandwidth 或 QKV layout-copy bandwidth 明显低于 die0/2/3，说明 Nova 长尾很可能由该 die 的内存/频率/系统状态触发。
- 如果 memory bench 正常，而 one-step 仍在 die1 挂住，下一步应测 SME GEMM microbench 和 ThreadTeam barrier/static scheduling microbench。
- 12p 优化主线不等待 die1 结论。后续性能报告可以明确写成“稳定 NUMA 集合：die0/2/3，12 ranks；die1 因机器状态异常单独排除并诊断”。

本地验证：

```text
cmake -S fuxi_nova -B fuxi_nova/build-memory-local \
  -DFUXI_NOVA_BUILD_APP=OFF \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SME=OFF \
  -DFUXI_NOVA_ENABLE_NUMA=OFF
cmake --build fuxi_nova/build-memory-local --target memory_bandwidth_bench -j 8
./fuxi_nova/build-memory-local/memory_bandwidth_bench 1 2 1 0 1 posix -1
```

结果：本地 `NUMA=OFF` 默认 `posix` 路径编译和最小运行通过。目标机 `ddr/hbm` 路径需要 `FUXI_NOVA_ENABLE_NUMA=ON`，由 `run_memory_numa_bench.sh` 自动配置。

补充：用户运行 die1 memory bench 时，第一项 `numa=4 cpu_bind=152-187 tier=ddr alloc_node=4` 直接触发 `Segmentation fault`。这不是 Nova one-step 的 SME kernel 崩溃，而是显式 DDR node=4 分配并进入 memory bench 后崩溃，进一步支持 NUMA4 系统状态异常的判断。

本次补丁：

- `memory_bandwidth_bench` 在 `main()` 开始设置 `std::cout << std::unitbuf`，避免崩溃时关键诊断输出仍留在 stdout buffer 中。
- `scripts/run_memory_numa_bench.sh` 新增逐项容错：单个 NUMA/tier 失败后输出 `memory_bench_done numa=... tier=... status=...`，默认继续跑后续节点，最后汇总 `memory_bench_failures`。如果要失败即停止，可设置 `FUXI_NOVA_CONTINUE_ON_ERROR=0`。

建议下一轮命令改为同时包含 `posix`：

```bash
FUXI_NOVA_NUMA_LIST=4-7 \
FUXI_NOVA_MEMORY_TIERS=posix,ddr,hbm \
FUXI_NOVA_THREADS=36 \
FUXI_NOVA_CPUS_PER_RANK=36 \
FUXI_NOVA_PIN_CPU_OFFSET=0 \
FUXI_NOVA_LOG_PATH=../logs_nova/phase1-b/v32-memory-die1-posix-ddr-hbm.log \
./scripts/run_memory_numa_bench.sh
```

判读：

- `posix` 若正常、`ddr node=4` 崩溃，问题更接近 DDR node=4 显式内存分配/页错误/NUMA 内存控制器状态。
- `posix` 若也在 CPU152-187 上崩溃，问题更接近 NUMA4 CPU/调度/系统状态。
- `ddr node=4` 崩但 `hbm node=20` 正常，则后续可以考虑 Nova 在问题 NUMA 上强制 HBM workspace 或避开 DDR node=4；但生产主线仍先使用稳定 12p。

用户还补充了 `v31-14p.log`，NUMA list 为 `0,1,2,3,6,7,8,9,10,11,12,13,14,15`，即排除 NUMA4/5、保留 NUMA6/7。解析结果：

```text
14 ranks 全部有最终 wall 输出。
wall min=62.94s, max=75.19s, avg=71.32s, max/min=1.195。
NUMA6: wall=67.44s，完成 30 blocks，但 block1 有一次 4401.7ms attention outlier。
NUMA7: wall=62.94s，完成 30 blocks，表现正常。
NUMA8-15: wall≈72.3-75.2s，整体同步。
```

因此异常范围从“die1 整体”进一步缩小为“NUMA4/5 或 NUMA4/5 相关系统资源”。NUMA6/7 可以参与运行，虽然 NUMA6 偶发 attention outlier，但没有出现 NUMA4/5 那种无法启动或长时间无 `block_done` 的严重问题。

再次补充：用户拉取 `v32-die0.log` 和 `v32-die1.log` 后，发现 die0/die1 的 memory bench 全部项目都以 `status=139` 崩溃：

```text
v32-die0.log:
  NUMA0/1/2/3 的 posix/ddr/hbm 共 12 项全部 Segmentation fault。

v32-die1.log:
  NUMA4/5/6/7 的 posix/ddr/hbm 共 12 项全部 Segmentation fault。
```

该结果反而说明 memory bench 自身仍有 bug，不能用于判断 NUMA4/5 内存状态。崩溃点发生在 `STREAM-like bandwidth` 打印之后、第一条 bandwidth 结果之前，即进入 first-touch/fill 循环后。

根因定位：

- `memory_bandwidth_bench` 改用生产 `ThreadTeam::run_indexed()` 后，直接把 `elements=512MiB / sizeof(double)=67108864` 作为 `work_items` 传入。
- `ThreadTeam` 生产实现内部用 `int` 计算分片：`begin = (work_items_ * tid) / threads_`。
- 对 memory bench 来说，`67108864 * 35 = 2348810240`，超过 32-bit signed int 范围，触发有符号整型溢出，进而产生错误 begin/end 并越界写，导致所有 NUMA/tier 都崩溃。
- 这不影响 one-step 生产路径，因为生产路径传入 `ThreadTeam` 的 work item 通常是窗口数、block 数或 GEMM 行块数，例如 128、560、1250，远小于溢出范围。

修复：

- `memory_bandwidth_bench::run_team()` 不再把大数组元素数直接传给 `ThreadTeam`。
- 新逻辑只向 `ThreadTeam` 分发 `team.size()` 个 thread slot，然后在 bench 内部用 `std::size_t` 计算每个 slot 对应的大数组 `[begin,end)`。
- 这样保留生产 `ThreadTeam` 的线程/绑核语义，同时避免 benchmark 大数组触发 `int` 分片溢出。

本地验证：

```text
cmake --build fuxi_nova/build-memory-local --target memory_bandwidth_bench -j 8
./fuxi_nova/build-memory-local/memory_bandwidth_bench 16 8 1 0 2 posix -1
```

结果：本地 `NUMA=OFF` 下 16MiB/array、8 threads、QKV windows=2 的最小压力测试正常完成，STREAM 和 QKV layout-copy 均输出结果。

需要重新在目标机跑 v32 memory bench。旧的 `v32-die0.log/v32-die1.log` 应标记为“bench bug，无效结果”，不能用于 die0/die1 内存健康性判断。

用户重新拉取 `v32-die0-fixed.log` 和 `v32-die1-fixed.log` 后，fixed memory bench 已全部正常完成：

```text
v32-die0-fixed:
  NUMA0-3 posix/ddr/hbm 共 12 项全部 status=0。

v32-die1-fixed:
  NUMA4-7 posix/ddr/hbm 共 12 项全部 status=0。
```

STREAM-like 带宽摘要：

```text
die0 posix:
  fill avg=127.8 GB/s, copy avg=123.3 GB/s, triad avg=129.5 GB/s, read avg=153.5 GB/s
die1 posix:
  fill avg=126.6 GB/s, copy avg=122.6 GB/s, triad avg=130.2 GB/s, read avg=153.6 GB/s

die0 DDR explicit:
  fill avg=128.0 GB/s, copy avg=128.9 GB/s, triad avg=134.7 GB/s, read avg=153.7 GB/s
die1 DDR explicit:
  fill avg=126.7 GB/s, copy avg=128.6 GB/s, triad avg=134.7 GB/s, read avg=153.2 GB/s

die0 HBM explicit:
  fill avg=281.5 GB/s, copy avg=362.4 GB/s, triad avg=375.0 GB/s, read avg=180.3 GB/s
die1 HBM explicit:
  fill avg=275.1 GB/s, copy avg=360.8 GB/s, triad avg=371.5 GB/s, read avg=177.6 GB/s
```

结论：

- die1 的 DDR/HBM 基础带宽与 die0 同量级，差距通常只有几个百分点，不能解释 `NUMA4/5` 在 one-step 中无法启动或严重长尾的问题。
- 因此当前没有证据说明 die1 是“内存带宽坏”。更可能的方向是：Nova 生产路径里的 SME kernel、ThreadTeam barrier/同步、某些大算子调度、MPI 进程状态、频率/功耗策略或系统噪声在 NUMA4/5 上被放大。
- fixed 日志中的 QKV layout-copy 数字不能作为严格多核 layout 带宽依据，因为 STREAM 阶段结束后重新创建第二个 `ThreadTeam` 时，主线程已经被前一个 team pin 到单核，导致第二个 team 的 `pin_map` 退化为全线程同一个 CPU。STREAM 数字不受此影响。

本次追加修复：

- `memory_bandwidth_bench` 改为在 `main()` 中创建一个 `ThreadTeam` 并复用到 STREAM 和 QKV layout-copy 两段，避免第二次构造 `ThreadTeam` 时继承单核 main-thread affinity。

阶段策略：

- 暂停继续追 die1。后续如果生产路径启用 HBM workspace、减少 DDR 中间张量、优化同步后，die1 问题可能自然缓解；如果不缓解，再做 SME GEMM microbench / barrier microbench / per-stage thread timing。
- 立即进入 `12p = NUMA0-3,8-15` 优化阶段。该配置拓扑规整、结果稳定，适合作为论文主实验的多进程性能口径。

### Phase 1-B v30 分析：多组 NUMA list 实验指向物理 die1 异常

用户拉取多组 `v30-*` 日志后，按显式 NUMA list 做了组合测试。本次解析并生成 timeline 图：

```text
analysis/phase1_b_v30_numa_timeline/v30-1235679abdef_timeline.svg
analysis/phase1_b_v30_numa_timeline/v30-048c_timeline.svg
analysis/phase1_b_v30_numa_timeline/v30-159d_timeline.svg
analysis/phase1_b_v30_numa_timeline/v30-012389abcdef_timeline.svg
analysis/phase1_b_v30_numa_timeline/v30_wall_overview.svg
analysis/phase1_b_v30_numa_timeline/v30_rank_summary.csv
```

图中每一行标注 `rank / physical NUMA / die=NUMA//4`，横轴使用日志中的 `progress elapsed_ms`，每个 block 用 `block_done elapsed_ms - block_ms -> block_done elapsed_ms` 画出执行区间。

主要结果：

```text
v30-1235679abdef: NUMA 1,2,3,5,6,7,9,10,11,13,14,15
  die1 仍有异常：
  rank3 / NUMA5 / die1 只完成 23 个 block，未输出最终 wall。
  rank4 / NUMA6 / die1 完成，但 wall=67.2s，且 block28=4007.7ms。
  NUMA7 完成且正常，说明不是 die1 内每个 NUMA 都完全不可用，但 die1 组明显更不稳定。

v30-048c: NUMA 0,4,8,12
  rank1 / NUMA4 / die1 进入 block0 后没有任何 block_done。
  rank0 / NUMA0 / die0 只完成 16 个 block，后续很慢；rank2/NUMA8、rank3/NUMA12 能完成。

v30-159d: NUMA 1,5,9,13
  rank1 / NUMA5 / die1 进入 block0 后没有任何 block_done。
  rank0 / NUMA1 / die0 完成但 wall=94.5s，明显异常；rank2/NUMA9、rank3/NUMA13 正常完成。

v30-012389abcdef: NUMA 0,1,2,3,8,9,10,11,12,13,14,15
  完全排除 die1 后，12p 全部 rank 都能完成。
  wall 大致在 70.3s 到 80.0s，max/min=1.138，没有出现 die1 相关实验中的 block0 无完成或 90s+ 长尾。

v30-1239abdef:
  当前本地文件是 0 行空日志，无法解析；用户口头观察为该 9p 组合基本同步完成。
```

当前判断：

- 结合 `v29` 的 `RANK_NUMA_OFFSET=1` 结果，慢不跟随 MPI rank id，而跟随物理 NUMA/die。
- `v30` 进一步显示：只要包含 die1 的 NUMA4/NUMA5，就容易出现“进入 block0 后没有 block_done”的严重异常；去掉 die1 后，0/2/3 三个 die 可以稳定完成。
- 因此问题已经不像 Nova 代码路径、SME kernel、ThreadTeam 单 worker 或 rankfile rank id 的问题，而更像目标机物理 die1 的系统状态、硬件资源、频率/功耗策略、内存控制器、OS 中断/后台任务或 NUMA 绑定环境问题。
- 需要谨慎表述：日志证明的是“die1 在当前机器/当前环境下系统性异常”，不等价于硬件物理损坏。若要确认，需要跑独立的 die1-only microbench 和系统工具检查。

建议下一步：

```bash
# 只测 die1，确认 die1 单独运行是否也异常。
FUXI_NOVA_MPI_NP=4 \
FUXI_NOVA_NUMA_LIST=4-7 \
FUXI_NOVA_THREADS=35 \
FUXI_NOVA_CPUS_PER_RANK=36 \
FUXI_NOVA_PIN_CPU_OFFSET=1 \
FUXI_NOVA_LOG_NAME=v31-4p-die1-only.log \
./scripts/run_one_step_mpi.sh
```

如果 die1-only 仍异常，优先跑内存带宽/GEMM microbench 和系统侧检查；如果 die1-only 正常而跨 die 并发异常，则问题更像跨 die 并发、功耗/频率或 MPI/OS runtime 干扰。

生产策略上，在论文时间有限的情况下，可以先把 die1 排除作为稳定性能实验路径，报告 `12p on die0/2/3`，同时保留 `16p` 作为“目标机 die1 异常导致长尾”的诊断结果。若必须给出 16p，后续需要针对 die1 降线程、换 CPU 列表、调整频率/中断绑定或请求目标机系统层排查。

### Phase 1-B v31 补充分析：die0-only 健康、die1-only 异常，且 FuxiCpp 16p 不复现 Nova 长尾

用户补充了只跑 die0 和只跑 die1 的实验，并重新验证 FuxiCpp 最新 16p 可以正常完成。本次把该结果和早期 `0-3` rank0 长尾问题分开判断。

die0/die1 单独运行结果：

```text
v30-die0.log:
  NUMA list=0,1,2,3，threads=35，cpus_per_rank=36，pin_cpu_offset=1。
  rank0/NUMA0 wall=71.08s，30 blocks，avg_block=2169.1ms。
  rank1/NUMA1 wall=70.77s，30 blocks，avg_block=2160.1ms。
  rank2/NUMA2 wall=71.11s，30 blocks，avg_block=2168.8ms。
  rank3/NUMA3 wall=71.23s，30 blocks，avg_block=2174.1ms。

v30-die1.log:
  NUMA list=4,5,6,7，threads=35，cpus_per_rank=36，pin_cpu_offset=1。
  rank0/NUMA4 进入运行路径后没有 block_done。
  rank1/NUMA5 只完成 13 blocks，avg_block=6865.2ms，block12=22026.9ms，其中 attention=21293.1ms。
  rank2/NUMA6 wall=59.21s，30 blocks，avg_block=1781.9ms。
  rank3/NUMA7 wall=58.61s，30 blocks，avg_block=1758.5ms。
```

该结果比 v30 组合实验更直接：die0 单独运行稳定，die1 单独运行不稳定；但 die1 内部并非四个 NUMA 全部同等失败，NUMA6/7 在本轮可以完成，NUMA4/5 明显异常。

早期 `0-3` rank0 拖尾不是当前 die1 问题的同一根因。关键对比：

```text
v20-mpi-2p:
  rank0/NUMA0 只完成 4 blocks，avg_block=10755.8ms。
  rank1/NUMA1 完成，wall=51.04s。

v20-mpi-2p-35t:
  rank0/NUMA0 只完成 3 blocks，avg_block=9076.2ms。
  说明仅把线程数降到 35 不能解决当时问题。

v23-4p-pin:
  rank0/NUMA0 只完成 28 blocks，后段 FFN 多次 9-10s。
  worker pinning 单独不足以解决。

v24-4p-passive:
  rank0/NUMA0 虽完成，但 wall=113.29s，明显拖尾。
  MPI passive wait 单独不足以解决。

v25-4p-mainparticipates:
  rank0-3 全部完成，wall=72.2-73.9s。
  这是第一次把 `threads=36` 语义改为“总计算线程数”，主线程作为 tid=0 参与计算，避免 36 worker + 1 main 落在 36 CPU rankfile 上造成超订阅。
```

因此，对疑点 1 的判断是：早期只跑 `0-3` 时 rank0 拖尾，主要由 ThreadTeam 线程语义/超订阅修复，不是 35t 本身修复。当前 `v30-die0` 使用 `35t + offset=1` 只是更保守的诊断配置；决定性修复发生在 v25 的主线程参与计算和 worker 数量语义调整。

FuxiCpp 最新 16p 对照：

```text
logs/stage17b/9km-16p-rankfile-bf16.log:
  启动时 rank0-15 均使用 NUMA duplicated executable，包含 NUMA4/5/6/7。
  日志显示 MemoryManager DDR node i, HBM node i+16 available。
  每 rank 申请 DDR 约 7.85GB，HBM 约 3.40GB。
  Run time: avg=59483.7ms, std=780.5ms, min=57361.2ms, max=60331.6ms，max/min≈1.052。
  Swin Block: avg=1713.2ms, max=2227.0ms。
  Attention: avg=1025.5ms, max=1431.0ms。
  MLP: avg=431.8ms, max=567.0ms。
```

这说明不能简单写成“die1 硬件损坏”。更准确的表述是：目标机 die1 在 Nova 当前 runtime/hot path 下暴露出严重长尾，但 FuxiCpp 的运行方式能规避或掩盖这个问题。

当前最可能的差异：

- FuxiCpp 热算子主要由 KBLAS/oneDNN/OpenMP 承担，Nova 主要由 persistent `ThreadTeam` 加手写 SME kernel 承担；前者的内部调度、等待策略和分块方式可能对 die 内噪声更不敏感。
- FuxiCpp 明确把 hidden、attention workspace、FFN intermediate 等热 buffer 放入本地 HBM；Nova 当前 one-step 生产路径基本仍是 DDR workspace。若 die1 的 DDR/内存控制器/频率状态有问题，Nova 会更容易放大该问题。
- FuxiCpp 的 FFN intermediate 在 HBM 压缩复用策略下减少了 DDR 大中间张量压力；Nova 当前 full-flow 仍保留较大的 DDR 中间张量和手写逐元素路径。
- FuxiCpp 的 NUMA duplication 运行路径和库链路更完整；Nova 目前默认是 executable-only duplication，未复制/patchelf MPI/KML/系统库。不过当前异常发生在 block hot path 内，不像纯启动或动态链接问题。
- Nova 的 ThreadTeam 是静态分片和强 barrier 模式，一旦某个 NUMA 的部分线程组、内存带宽或频率异常，rank wall 会直接被长尾线程拖住；FuxiCpp/OpenMP/KBLAS 可能有更细粒度调度或内部补偿。

建议后续验证顺序：

```bash
# A. die1-only 改回 36t，排除 35t+offset 对 die1 的副作用。
FUXI_NOVA_MPI_NP=4 \
FUXI_NOVA_NUMA_LIST=4-7 \
FUXI_NOVA_THREADS=36 \
FUXI_NOVA_CPUS_PER_RANK=36 \
FUXI_NOVA_PIN_CPU_OFFSET=0 \
FUXI_NOVA_THREAD_TIMING=1 \
FUXI_NOVA_LOG_NAME=v31-4p-die1-only-36t.log \
./scripts/run_one_step_mpi.sh

# B. die1-only 关闭 duplicated binary/assets，排除副本路径影响。
FUXI_NOVA_ENABLE_NUMA_DUPLICATION=0 \
FUXI_NOVA_USE_NUMA_ASSETS=0 \
FUXI_NOVA_MPI_NP=4 \
FUXI_NOVA_NUMA_LIST=4-7 \
FUXI_NOVA_THREADS=35 \
FUXI_NOVA_CPUS_PER_RANK=36 \
FUXI_NOVA_PIN_CPU_OFFSET=1 \
FUXI_NOVA_THREAD_TIMING=1 \
FUXI_NOVA_LOG_NAME=v31-4p-die1-no-dup.log \
./scripts/run_one_step_mpi.sh
```

如果 A/B 都仍复现 die1 异常，下一步不应继续盲改模型逻辑，而应做 die1-only microbench：本地 DDR/HBM 带宽、SME GEMM 循环、ThreadTeam barrier/静态分片耗时、以及大数组逐元素写回。若 microbench 正常而 full-flow 异常，再优先把 Nova HBM workspace 接入，做 `DDR vs HBM` 的 die1 对照。

### Phase 1-B v29 结论与脚本增强：慢 rank 跟随 NUMA4/NUMA12，加入非连续 NUMA 列表运行

用户完成 `FUXI_NOVA_RANK_NUMA_OFFSET=1` 实验后，结论是慢 rank 从原来的 rank4/rank12 变成 rank3/rank11，但它们仍然对应物理 NUMA4/NUMA12。这说明上一轮判断成立：慢不跟随 MPI rank id，而是跟随具体 NUMA id。

当前重要观察：

- 曾经出现慢问题的 NUMA 包括 NUMA0、NUMA4、NUMA12。
- 它们都是某个 4-NUMA die 组里的第一个 NUMA。
- 因此下一步应验证“每个 die 的第一个 NUMA 是否系统性更容易受 OS/MPI/硬件资源干扰”，而不是继续在 rank id 或单个 worker CPU 上排查。

本次增强 `scripts/run_one_step_mpi.sh`：

- 新增 `FUXI_NOVA_NUMA_LIST`，支持显式选择不连续 NUMA。
- 支持逗号和范围混写，例如：

```text
FUXI_NOVA_NUMA_LIST=1-3,5-7,9-11,13-15
```

- 如果设置了 `FUXI_NOVA_NUMA_LIST` 且没有显式设置 `FUXI_NOVA_MPI_NP`，`NP` 默认等于 NUMA 列表长度。
- 如果显式设置的 `FUXI_NOVA_MPI_NP` 大于列表长度，脚本直接报错，避免同一个 NUMA 被重复使用。
- `FUXI_NOVA_RANK_NUMA_OFFSET` 在列表模式下仍可用，语义变为：

```text
rank i -> NUMA_LIST[(i + FUXI_NOVA_RANK_NUMA_OFFSET) % len]
```

- rankfile 生成、NUMA duplicated binary 检查、NUMA assets 检查都统一调用同一个 `numa_for_rank()` 映射函数。
- rankfile 的 CPU 起点从硬编码 `numa * 38` 改为 `numa * FUXI_NOVA_CPU_STRIDE`，和 launcher 的 NUMA 推导保持一致。

推荐下一轮测试：跳过每个 4-NUMA die 组的第一个 NUMA，只跑 12p：

```bash
FUXI_NOVA_NUMA_LIST=1-3,5-7,9-11,13-15 \
FUXI_NOVA_THREADS=35 \
FUXI_NOVA_CPUS_PER_RANK=36 \
FUXI_NOVA_PIN_CPU_OFFSET=1 \
FUXI_NOVA_LOG_NAME=v30-12p-skip-die-first-numa.log \
./scripts/run_one_step_mpi.sh
```

判定：

- 如果 12p 跳过 die-first NUMA 后所有 rank 基本一致，说明慢点大概率和这些 NUMA 的系统角色、OS 噪声、频率/带宽状态或硬件资源分配有关。生产 16p 若必须使用全部 NUMA，就需要继续做系统层规避或把 die-first NUMA 作为低优先/保守线程数 rank。
- 如果 12p 仍有慢 rank，再看慢是否落在新的 die 内某个固定位置，从而判断是 die 级共享资源竞争，还是某些具体 NUMA 资产/内存放置问题。

### Phase 1-B v28 分析：thread timing 显示 rank4 首个慢块是整组线程变慢，不是单 worker 拖尾

用户拉取 `v28.log` 后，确认本轮参数为：

```text
np=16 threads=35 cpus_per_rank=36
pin_workers=1 pin_cpu_offset=1 thread_timing=1
numa_duplication=1 use_numa_assets=1 dup_copy_libs=0 dup_patchelf=0
```

启动路径继续健康：所有 rank 都进入 `post_mpi_init`，launcher 使用 executable-only NUMA duplication，且 rank 内 worker 绑核避开每个 rank affinity 的首核。例如 rank4 使用 `153-187`，rank12 使用 `457-491`。

结构化解析结果：

```text
rank  done  wall_ms  block_chain_ms  avg_block_ms  avg_attn_ms  avg_ffn_ms  first19_avg_ms
0     30    72039    66109           2203          1082         1050        2237
1     30    70448    64347           2145          1039         1031        2115
2     30    72087    66131           2204          1134          994        2216
3     30    70609    64417           2147          1044         1035        2121
4     19    NA       NA              3281          1336         1874        3281
5     30    70220    64230           2141          1011         1062        2107
6     30    70085    64114           2137          1128          936        2076
7     30    70270    64285           2143          1074          993        2076
8     30*   75189    68871           2295          1062*        1144*       2287*
9     30    75394    69009           2300          1035         1194        2296
10    30    75219    68944           2298          1165         1045        2289
11    30    75337    68938           2298          1054         1164        2297
12    30    92316    85071           2835          1273         1458        3133
13    30    74512    67838           2261          1013         1177        2281
14    30    65588    60600           2020          1009          938        2030
15    30    71903    65266           2175           991         1109        2202
```

`rank8 block17` 的日志行与 rank10 输出发生 interleave，缺少完整 `elapsed_ms/block_ms` 字段；上表中带 `*` 的 rank8 统计结合 `block_timing_summary` 修正，attention/FFN 均值仍来自可解析的 29 个 block，主要用于观察量级。

和 `v27` 对比：

```text
rank4: v27 done=16 avg=3813.8ms -> v28 done=19 avg=3281.3ms，仍未跑完整
rank5: v27 wall=92761.6ms，block28/29 attention 巨型 outlier -> v28 wall=70219.6ms，恢复正常
rank12: v27 wall=92446.7ms avg=2857.1ms -> v28 wall=92316.2ms avg=2835.3ms，基本不变
```

rank4 的慢块集中在前半段：

```text
rank4 block1  block=5170.1ms attn=2290.6ms ffn=2800.4ms
rank4 block4  block=6034.6ms attn=1536.5ms ffn=4431.5ms
rank4 block6  block=5994.4ms attn=1871.4ms ffn=4055.8ms
rank4 block8  block=4251.7ms attn=1437.1ms ffn=2751.5ms
rank4 block9  block=4161.5ms attn=1094.3ms ffn=2992.2ms
rank4 block11 block=4093.1ms attn=1122.3ms ffn=2898.7ms
```

rank4 在 `elapsed=79160.8ms` 进入 `block19` 后，日志末尾没有后续 `block_done`。因此本轮不能得到 rank4 的完整 wall time；只能确定它前 19 个 block 已经明显慢于正常 rank。

rank12 的形态不同：前 18 个 block 基本稳定在 `3.0-3.3s`，之后逐步恢复到 `2.2-2.6s`：

```text
rank12 block0-17: 多数 block=3050-3250ms
rank12 block18:   2843.8ms
rank12 block19:   2666.6ms
rank12 block22-29:约 2179-2260ms
```

新增 thread timing 的关键证据：

```text
rank=4 block=1 block_ms=5170.1
worst_work_items=1250 worst_tid=19 worst_cpu=172
worst_max_ms=4506.196 worst_min_ms=4133.944 worst_mean_ms=4321.874
worst_max_over_mean=1.043
```

`work_items=1250` 对应 `kTokens / m_block = 80000 / 64` 的大 GEMM 行块调度。这个慢块里最慢线程只比线程均值慢约 `4.3%`，说明 rank4 的首个超慢 block 不是一个 worker 或一个 CPU 独自拖尾，而是整个 rank 的计算线程组都慢。

后续累计统计显示另一次最坏 gap：

```text
rank=4 block=4..11
worst_work_items=560 worst_tid=20 worst_cpu=173
worst_max_ms=1467.827 worst_min_ms=269.026 worst_mean_ms=825.485
worst_max_over_mean=1.778
```

`work_items=560` 来自 `team.size() * 16 = 35 * 16` 的 chunked elementwise 路径，可能对应 FFN 内部 SiLU gate 或 hidden add 这类大数组逐元素操作。这里确实存在更明显的线程负载/耗时不均衡，但当前输出是 ThreadTeam 启动以来的累计最坏调用；block4 之后反复出现同一个 `worst_call=93`，不能直接解释每一个后续慢块。

当前判断：

- `pin_cpu_offset=1` 已经排除“每个 rank 第一个 CPU 有噪声”作为主要原因。
- rank4 的首个慢块是整组线程都慢，排除“单个 bad worker CPU”作为主要原因。
- rank12 慢但单 block 峰值低于当前 `3500ms` 诊断阈值，所以没有触发 `thread_timing_after_slow_block`；后续需要降低阈值或支持按 block 输出增量 thread timing。
- 现象更像 NUMA id / die / 内存放置 / 频率或带宽状态导致的 rank 级慢，而不是 Nova 某个具体算子在某个 rank 走错代码路径。

下一轮优先实验：

```bash
FUXI_NOVA_MPI_NP=16 \
FUXI_NOVA_THREADS=35 \
FUXI_NOVA_CPUS_PER_RANK=36 \
FUXI_NOVA_PIN_CPU_OFFSET=1 \
FUXI_NOVA_THREAD_TIMING=1 \
FUXI_NOVA_RANK_NUMA_OFFSET=1 \
FUXI_NOVA_LOG_NAME=v29-16p-rank-numa-offset1.log \
./scripts/run_one_step_mpi.sh
```

判定标准：

- 如果慢继续出现在 NUMA4/NUMA12 对应的新 rank 上，说明问题跟随 NUMA id，应该转向 NUMA4/NUMA12 的硬件/系统资源状态、内存带宽、频率和 page placement 检查。
- 如果慢继续出现在 rank4/rank12，说明问题跟随 MPI rank id 或 runtime 行为，需要继续查 MPI rank 角色、launcher 环境和进程启动顺序。

建议的诊断增强：

- 给 `ThreadTeam` 增加“当前 block 增量 thread timing”，避免累计最坏调用反复遮蔽后续 block 的真实最慢调用。
- 给慢块阈值增加环境变量，例如 `FUXI_NOVA_THREAD_TIMING_SLOW_BLOCK_MS=2500`，这样 rank12 这种稳定 3.1s 的慢 rank 也能触发诊断。
- 保留一个按 NUMA 分组的 4p/8p 运行模式，例如 `RANK_NUMA_OFFSET=4` 只跑 NUMA4-7，用于判断问题是否只在 16p 全节点并发时出现。

### Phase 1-B v27 分析：35 线程避开首核无效，加入 ThreadTeam per-thread 诊断

用户拉取 `v27.log` 后，确认实验参数已按预期生效：

```text
np=16 threads=35 cpus_per_rank=36
pin_workers=1 pin_cpu_offset=1
rank=4 worker_pin_map=offset=1;0->153,...,34->187
rank=12 worker_pin_map=offset=1;0->457,...,34->491
```

也就是说 rank4 已经避开了 CPU152，rank12 已经避开了 CPU456。但问题没有解决，甚至 rank4 的前 16 个 block 平均进一步变慢：

```text
v26c rank4: 19 blocks, avg_block=3373.9ms
v27  rank4: 16 blocks, avg_block=3813.8ms
```

`v27` 关键 rank 汇总：

```text
rank  done  wall_ms  block_chain_ms  avg_block_ms
0     30    73660    67798           2259.7
1     30    70548    64658           2155.0
2     30    69108    62946           2097.9
3     30    69178    63005           2099.9
4     16    NA       NA              3813.8
5     29    92762    86866           2922.5
6     30    68692    62718           2090.2
7     30    68571    62583           2085.8
8     29    74908    68667           2290.9
9     30    74930    68661           2285.2
10    30    74934    68586           2285.9
11    30    74881    68574           2285.5
12    29    92447    86161           2857.1
13    30    72992    66446           2214.4
14    30    69680    64482           2149.1
15    30    68492    63533           2117.5
```

慢块：

```text
rank5 block28 block=11666.7ms attn=10969.0ms ffn=643.1ms
rank5 block29 block= 7170.8ms attn= 6459.9ms ffn=647.3ms
rank4 block6  block= 6023.8ms attn= 2349.0ms ffn=3602.2ms
rank4 block2  block= 5067.0ms attn= 1940.7ms ffn=3064.7ms
rank4 block1  block= 4533.0ms attn= 2231.5ms ffn=2227.2ms
rank12 多数前半 block 稳定在 3.0-3.3s
```

判断更新：

- “每个 rank affinity 的第一个 CPU 有噪声”不是主要解释；避开首核后 rank4/rank12 仍慢。
- 问题更像 NUMA/die 级资源状态、某些 worker/tid 被拖慢，或内存/带宽/频率状态在特定 NUMA 组上异常。
- rank5 的 `block28/29` 是 attention 巨型 outlier，和 v26c 的 rank5 `block28` FFN outlier 不同，说明 outlier 不完全绑定某个算子，而可能是某个线程或系统状态在某段时间异常。

本次加入 ThreadTeam 级 per-thread 计时诊断：

- 新增环境变量：

```bash
FUXI_NOVA_THREAD_TIMING=1
```

- 默认关闭，不影响常规性能。
- 开启后，`ThreadTeam` 会聚合每次 `run_indexed()` 中每个 tid 的耗时，最终输出：

```text
rank=X thread_timing calls=... worst_call=... worst_tid=... worst_cpu=...
top_total_tid=tid(cpu):total=...:max=...:slowest=...
```

- 如果某个 block 超过 `3500ms`，并且 `--progress 1`，会立即输出：

```text
rank=X thread_timing_after_slow_block block=... block_ms=... thread_timing ...
```

这样即使用户中途停止运行，rank4 的慢块之后也能看到是哪个 tid/cpu 成为最慢线程。

下一轮建议：

```bash
FUXI_NOVA_MPI_NP=16 \
FUXI_NOVA_THREADS=35 \
FUXI_NOVA_CPUS_PER_RANK=36 \
FUXI_NOVA_PIN_CPU_OFFSET=1 \
FUXI_NOVA_THREAD_TIMING=1 \
FUXI_NOVA_LOG_NAME=v28-16p-thread-timing.log \
./scripts/run_one_step_mpi.sh
```

判读：

- 如果 rank4 的 `worst_tid/worst_cpu` 或 `top_total_tid` 固定集中在一两个 CPU，说明是 worker 级 straggler，可继续做避开具体 CPU 或动态任务切分。
- 如果 rank4/rank12 的所有 tid 都整体变慢，说明是 NUMA/die 级资源状态，下一步应做 `FUXI_NOVA_RANK_NUMA_OFFSET=1`、die 分组运行、以及每 NUMA 内存带宽/GEMM microbench 对照。

### Phase 1-B v26c 分析：启动问题解决，16p straggler 仍指向 rank/NUMA 内 CPU 噪声

用户拉取 `v26c.log` 后，确认上一轮 executable-only NUMA duplication 已经解决启动问题：

```text
copy_libs=0 dependency_count=0 patchelf=<disabled>
[fuxi-nova-numa] ... chdir_assets=0
rank_env=... progress=pre_mpi_init
rank=... size=16 progress=post_mpi_init
```

这说明：

- `MPI_Init_thread()` 已经能在 duplicated executable + per-NUMA asset root 模式下正常完成。
- `patchelf`、复制 MPI/system 动态库、launcher `cd` 到 asset 目录这三类启动风险已经基本排除。
- 后续问题重新回到 16p 运行时 straggler。

解析 `v26c.log` 的 block 级结果：

```text
rank  done  wall_ms  block_chain_ms  first19_avg_ms
0     30    73528    67632           2299
1     30    70181    64066           2133
2     30    70163    64042           2144
3     30    70325    64203           2141
4     19    NA       NA              3374
5     30    82294    76438           2241
6     30    69634    63495           2090
7     30    69430    63183           2083
8     30    76555    70304           2361
9     30    76883    70604           2364
10    30    76858    70579           2360
11    30    76726    70462           2358
12    30    95819    89945           3336
13    30    80992    74150           2568
14    30    76634    71285           2457
15    30    69081    63545           2109
```

几个关键现象：

- rank4 从 block0 开始就明显偏慢，不是“其它 rank 完成后才变慢”的 post-barrier 干扰形态。它前 19 个 block 平均 `3374ms`，而正常 rank 多在 `2100-2350ms`。
- rank12 也稳定偏慢，完整 30 层 wall 达到 `95.8s`，前 19 个 block 平均 `3336ms`。
- rank5 有一个单点 FFN outlier：

```text
rank5 block28 block=10186.7ms attn=966.5ms ffn=9163.0ms
```

- rank4 的慢既出现在 attention，也出现在 FFN，例如：

```text
rank4 block1 block=4804.1ms attn=2295.0ms ffn=2431.0ms
rank4 block2 block=4799.2ms attn=1868.9ms ffn=2869.7ms
rank4 block4 block=4276.1ms attn=1200.4ms ffn=3019.8ms
rank4 block17 block=3819.6ms attn=2436.7ms ffn=1306.3ms
```

判断：

- NUMA duplication 启动问题已经解决，但 16p straggler 没有消失，所以它不主要来自共享 executable、动态库 patch 或共享 asset 路径。
- rank4/rank12 的慢是“跨算子、跨 block 的系统性慢”，不是某个特定 kernel 的单一 bug。attention 和 FFN 都慢，说明更像 rank 内某个 worker CPU 被干扰、降频、迁移成本或系统线程/中断占用，而不是某一段代码只在 rank4 走错路径。
- 当前 `ThreadTeam` 会把 `threads=36` 精确绑满 rankfile 给出的 36 个 CPU。这样没有给 MPI runtime、系统线程、中断或其它噪声留下空闲 CPU；如果某个 NUMA 的首核承担额外系统负载，那么每个 stage 都会等待该 tid 完成，长尾会被放大到整个 block。

本次新增诊断/规避选项：

- `ThreadTeam` 新增 `FUXI_NOVA_PIN_CPU_OFFSET`。
- 默认仍为 `0`，保持旧行为。
- 若设置：

```bash
FUXI_NOVA_THREADS=35
FUXI_NOVA_CPUS_PER_RANK=36
FUXI_NOVA_PIN_CPU_OFFSET=1
```

则每个 rank 的计算线程使用 affinity 内第 2 到第 36 个 CPU，保留第 1 个 CPU 给系统/MPI 噪声。例如 rank4 会使用 `153-187`，避开 `152`。`worker_pin_map` 会输出 `offset=1;0->153,...` 便于确认。

下一轮建议优先跑：

```bash
FUXI_NOVA_MPI_NP=16 \
FUXI_NOVA_THREADS=35 \
FUXI_NOVA_CPUS_PER_RANK=36 \
FUXI_NOVA_PIN_CPU_OFFSET=1 \
FUXI_NOVA_LOG_NAME=v27-16p-35t-offset1.log \
./scripts/run_one_step_mpi.sh
```

判定：

- 如果 rank4/rank12 显著恢复，说明问题大概率来自每个 rank affinity 首核上的系统/MPI 噪声；后续生产可以固定保留 1 个 spare CPU，或进一步寻找具体噪声源。
- 如果 rank4 仍慢，再跑 `FUXI_NOVA_PIN_CPU_OFFSET=2` 或 `FUXI_NOVA_RANK_NUMA_OFFSET=1`。前者判断是否是某个具体 CPU，后者判断慢是否跟随 NUMA id 而不是 rank id。

### Phase 1-B v26b 修正：进一步排除 `MPI_Init` 前后的 launcher/CWD/动态库因素

用户拉取 `v26b.log` 后，日志显示上一轮保守 duplication 已经生效：

```text
dup_patchelf=0 dup_include_mpi_libs=0 dup_include_system_libs=0
dependency_count=9 patchelf=<disabled> include_mpi_libs=0 include_system_libs=0
```

launcher 的 CPU affinity 解析也已经正常，例如：

```text
[fuxi-nova-numa] rank=4 numa=4 cpu_affinity=152-187 ...
```

但仍然没有看到 `fuxi_nova_one_step` 进入应用后的输出，MPI 继续报告某个进程非零退出。这说明问题已经不是 `patchelf` 改写 NEEDED，也不是中文 `taskset` 输出污染，而更可能出在以下两类：

- launcher `exec` 后，应用在 `MPI_Init_thread()` 内失败或被 MPI runtime abort。当前程序第一条应用输出在 `MPI_Init_thread()` 之后，所以旧日志无法区分“动态加载失败”和“MPI 初始化失败”。
- Nova launcher 为了使用 per-NUMA assets，在 `exec` 前 `cd` 到了 `numa_assets/numa_<id>`。FuxiCpp launcher 没有这样做；如果 HMPI/OpenMPI 初始化依赖启动时工作目录或相对插件路径，这会让 Nova 与 FuxiCpp 的启动语义不一致。

本次修正：

- `scripts/fuxi-nova-numa-launch.sh`：
  - 默认不再 `cd` 到 per-NUMA asset 目录，而是保持工作目录在项目根目录。
  - 启用 assets duplication 时导出 `FUXI_NOVA_RANK_ASSET_DIR=<numa asset dir>`。
  - 保留 `FUXI_NOVA_NUMA_CHDIR_ASSETS=1` 作为旧行为回退。
- `src/app/fuxi_nova_one_step.cpp`：
  - 应用启动并完成 `MPI_Init_thread()` 后，把 `data/`、`model_buffers/`、`weights/weights_f32` 等相对路径重定位到 `FUXI_NOVA_RANK_ASSET_DIR`。
  - 新增 `FUXI_NOVA_MPI_INIT_DEBUG=1` 诊断输出，打印 `pre_mpi_init` 和 `post_mpi_init`。若只看到前者，说明失败在 `MPI_Init_thread()`；若两者都看不到，说明失败在动态加载或 exec 阶段。
- `scripts/duplicate_numa_binary.sh`：
  - 新增 `FUXI_NOVA_DUP_COPY_LIBS`，默认 `0`。
  - 默认只复制 executable，不复制任何动态库，并清理旧的 per-NUMA `lib/` 目录，避免上一轮复制留下的 `LD_LIBRARY_PATH` 污染。
  - 如果后续确实需要复制非 MPI/system 库，可显式设置 `FUXI_NOVA_DUP_COPY_LIBS=1`。
- `scripts/run_one_step_mpi.sh`：
  - 默认 `FUXI_NOVA_MPI_INIT_DEBUG=1`。
  - 默认 `FUXI_NOVA_NUMA_CHDIR_ASSETS=0`。
  - 编译后 duplication 默认 executable-only。

下一轮推荐：

```bash
FUXI_NOVA_MPI_NP=16 \
FUXI_NOVA_LOG_NAME=v26c-16p-numadup-exeonly.log \
./scripts/run_one_step_mpi.sh
```

判读方式：

- 若日志出现 `pre_mpi_init` 但没有 `post_mpi_init`，说明问题集中在 HMPI/OpenMPI 初始化与 launcher/exec 环境的交互。
- 若出现 `post_mpi_init` 且进入 `progress=start`，说明启动问题解决，后续再看 16p 性能是否仍有 rank4/rank5 straggler。
- 若仍然没有 `pre_mpi_init`，下一步应开启 `FUXI_NOVA_NUMA_LAUNCH_DEBUG=1` 看 duplicated executable 的 `ldd`，并尝试 `FUXI_NOVA_ENABLE_NUMA_DUPLICATION=0` 与 `FUXI_NOVA_USE_NUMA_ASSETS=0` 分离定位。

### Phase 1-B v26 修正：NUMA duplication 运行前 preflight 与 MPI/系统库排除

用户拉取 `v26-16p.log` 后，日志显示：

- 编译和 `duplicate_numa_binary.sh` 成功。
- launcher 已经为 rank0-rank13 打印了 NUMA 选择，例如 rank4 正确选择 `numa_4`。
- 但没有看到 `fuxi_nova_one_step` 进入 `main()` 后的配置输出，MPI 只报告“1 process returned a non-zero exit code”。

这说明错误发生在 launcher `exec` duplicated binary 之后、应用 `main()` 输出之前。最可疑的不是模型代码，而是：

- 某些 NUMA 的 asset/binary 副本缺失，但旧脚本只在 mpirun 前检查了 `numa_0`。
- binary duplication 复制并 patchelf 了 MPI/HMPI 或 glibc 系统库，导致 rank 在 `MPI_Init_thread()` 前后失败。FuxiCpp 的 duplication 对它自己的链接环境可用，但 Nova 这里使用 HMPI + 新 app，默认复制/patch MPI runtime 风险更高。

修正：

- `scripts/run_one_step_mpi.sh`：
  - mpirun 前按实际 `NP` 和 `RANK_NUMA_OFFSET` 检查所有参与 rank 的 `numa_<id>/fuxi_nova_one_step`。
  - 如果启用 `FUXI_NOVA_USE_NUMA_ASSETS=1`，也检查所有参与 rank 的 asset 目录。
  - 新增 `FUXI_NOVA_NUMA_LAUNCH_DEBUG=1`，用于在 launcher `exec` 前打印 `ldd`。
- `scripts/fuxi-nova-numa-launch.sh`：
  - 优先从 `/proc/self/status` 读取 `Cpus_allowed_list`，避免 `taskset` 的中文 locale 输出污染 affinity 字符串。
- `scripts/duplicate_numa_binary.sh`：
  - 默认 `FUXI_NOVA_DUP_PATCHELF=0`，不再主动改 NEEDED 项。
  - 默认 `FUXI_NOVA_DUP_INCLUDE_MPI_LIBS=0`，不复制/patch `libmpi/libopen-rte/libopen-pal/libhwloc/libpmix/libucx/libucc` 等 MPI runtime 相关库。
  - 默认 `FUXI_NOVA_DUP_INCLUDE_SYSTEM_LIBS=0`，不复制/patch `libc/libm/libpthread/libdl/librt/ld-linux` 等 glibc/system runtime。
  - 如果后续确实需要完全复刻 FuxiCpp 的“所有依赖本地化”，可以显式设置：

```bash
FUXI_NOVA_DUP_PATCHELF=1
FUXI_NOVA_DUP_INCLUDE_MPI_LIBS=1
FUXI_NOVA_DUP_INCLUDE_SYSTEM_LIBS=1
```

推荐下一轮先使用更保守的 duplication：

```bash
FUXI_NOVA_MPI_NP=16 \
FUXI_NOVA_LOG_NAME=v26b-16p-numadup-safe.log \
./scripts/run_one_step_mpi.sh
```

如果仍然在 `main()` 前失败，打开 launcher 动态库诊断：

```bash
FUXI_NOVA_NUMA_LAUNCH_DEBUG=1 \
FUXI_NOVA_MPI_NP=1 \
FUXI_NOVA_LOG_NAME=v26b-1p-launch-debug.log \
./scripts/run_one_step_mpi.sh
```

### Phase 1-B v26：引入 FuxiCpp 风格 NUMA duplication 运行框架

用户拉取 `v25` 后，现象更新：

- 4p 已经明显改善，说明 `ThreadTeam` 主线程参与计算、消除 `36 worker + 1 main` 过量订阅是有效的。
- 16p 仍然不稳定，固定表现为 rank4/rank5 所在 die 组异常。
- 1p 默认脚本 `run_one_step.sh` 确认不是 MPI 构建，它使用 `FUXI_NOVA_ENABLE_MPI=OFF`。如果要测试“1p 但走 MPI binary”，应使用 `FUXI_NOVA_MPI_NP=1 ./scripts/run_one_step_mpi.sh`。
- `v25-1p-mainparticipates.log` 中前 10 个 block 变慢、后面恢复，说明 `ThreadTeam` 语义修正后还存在冷启动/主线程参与计算带来的局部调度变化，需要继续观察；但这不影响继续排查 16p 固定 rank/die 异常。

对比 FuxiCpp 后，本次引入 NUMA duplication 运行框架：

- 新增 `scripts/duplicate_numa_binary.sh`：
  - 输入一个 executable。
  - 使用 `ldd` 收集传递依赖。
  - 为每个 NUMA 创建 `numa_<id>/`。
  - 复制 executable 到 `numa_<id>/`。
  - 复制依赖库到 `numa_<id>/lib/`。
  - 如果有 `patchelf`，则把 executable 和依赖库的 NEEDED 项替换为本地 `lib/` 下的副本。
  - 默认 `FUXI_NOVA_DUP_MODE=copy`，也支持 `hardlink`/`symlink` 作为快速诊断模式，但真正隔离应使用 copy。
- 新增 `scripts/duplicate_numa_assets.sh`：
  - 默认复制 `data weights weights_f32 model_buffers` 到 `build-one-step-mpi/numa_assets/numa_<id>/`。
  - 支持 `FUXI_NOVA_DUP_INCLUDE_DUMP=1` 额外复制 `dump/stage10_c`。
  - 支持 `copy/hardlink/symlink` 三种模式。
  - 默认不删除旧文件；如果需要同步删除，设置 `FUXI_NOVA_DUP_DELETE=1`。
- 新增 `scripts/fuxi-nova-numa-launch.sh`：
  - rank 启动后读取当前 CPU affinity。
  - 用 `min_cpu / FUXI_NOVA_CPU_STRIDE` 推导 NUMA id，默认 stride=38。
  - 选择 `FUXI_NOVA_NUMA_BINARY_ROOT/numa_<id>/fuxi_nova_one_step`。
  - 如启用 `FUXI_NOVA_USE_NUMA_ASSETS=1`，进入 `FUXI_NOVA_NUMA_ASSET_ROOT/numa_<id>/` 后再执行程序，使相对路径 `data/`、`weights/`、`weights_f32/`、`model_buffers/` 自动指向该 NUMA 的资产副本。
  - 设置 `LD_LIBRARY_PATH=<numa binary lib>:$LD_LIBRARY_PATH`，作为无 patchelf 时的 fallback。
- `scripts/compile.sh`：
  - 新增 `FUXI_NOVA_ENABLE_NUMA_DUPLICATION=1`。
  - 编译目标完成后自动调用 `duplicate_numa_binary.sh`。
- `scripts/run_one_step_mpi.sh`：
  - 默认 `FUXI_NOVA_ENABLE_NUMA_DUPLICATION=1`。
  - 默认 `FUXI_NOVA_USE_NUMA_ASSETS=1`。
  - 默认 binary root 为 `<build-dir>/noshared_libraries`。
  - 默认 asset root 为 `<build-dir>/numa_assets`。
  - 如果设置 `FUXI_NOVA_PREPARE_NUMA_ASSETS=1`，运行前自动调用资产 duplication；否则要求用户先显式运行资产 duplication 脚本。
  - MPI 启动时不再直接执行 `fuxi_nova_one_step`，而是执行 `fuxi-nova-numa-launch.sh`。

推荐目标机流程：

```bash
# 资产复制一般只需要做一次。真实隔离建议 copy，不建议 hardlink/symlink。
FUXI_NOVA_DUP_MODE=copy \
FUXI_NOVA_NUMA_ASSET_ROOT=/root/shy/fuxi_nova/build-one-step-mpi/numa_assets \
./scripts/duplicate_numa_assets.sh
```

```bash
# 编译并自动复制 executable + shared libs，然后使用 NUMA launcher 启动。
FUXI_NOVA_MPI_NP=16 \
FUXI_NOVA_LOG_NAME=v26-16p-numadup.log \
./scripts/run_one_step_mpi.sh
```

如果只想先测 binary/lib duplication，不使用资产副本：

```bash
FUXI_NOVA_USE_NUMA_ASSETS=0 \
FUXI_NOVA_MPI_NP=16 \
FUXI_NOVA_LOG_NAME=v26-16p-binonly.log \
./scripts/run_one_step_mpi.sh
```

判定目标：如果 NUMA duplication 后 rank4/rank5 不再固定落后，说明异常与共享 executable/shared-library/asset page 或动态运行库全局状态相关；如果仍然固定 rank4/rank5，则下一步应更细地检查 die1 对应 NUMA 的硬件状态、页分配位置、HBM/DDR first-touch 和 worker 级 per-thread timing。

### Phase 1-B v25：ThreadTeam 改为主线程参与计算，对齐 FuxiCpp/OpenMP 线程语义

对比 FuxiCpp `scripts-shy/run-bf16.sh` 和历史 16p 日志后，发现 Nova 和 FuxiCpp 的线程语义有一个关键差异：

- FuxiCpp 使用 `OMP_NUM_THREADS=36`，OpenMP team 的总线程数是 36，主线程也参与计算。
- Nova 之前 `--threads 36` 表示创建 36 个 persistent worker，主线程只负责等待 `cv_done_`。因此每个 rank 实际是 36 个计算 worker + 1 个主线程，共 37 个线程竞争 rankfile 给出的 36 个 CPU。

这会在 36 核 cpuset 上形成过量订阅。主线程虽然多数时间在等待，但它仍会被调度到某个 worker CPU 上，尤其 MPI 多进程同时运行时，可能周期性抢占某个 worker，进而被 `ThreadTeam::run_indexed()` 的“等待所有 worker”放大成整个 GEMM/FFN/Attention stage 的长尾。`v24` 中 4p rank0 的后几个 block 主要慢在 FFN，形态上符合“某个 worker 被严重拖慢，整个 stage 等它”的特征。

代码调整：

- `ThreadTeam` 的 `threads` 语义改为“参与计算的总线程数”：
  - 调用 `run_indexed()` 的主线程作为 `tid=0` 执行第一段 work。
  - 构造函数只创建 `tid=1..threads-1` 的 persistent worker。
  - `threads=36` 时总执行线程数就是 36，不再是 37。
- worker 绑核逻辑同步调整：
  - `tid=0` 的主线程也会被固定到当前 affinity mask 内的第一个 CPU。
  - `tid=1..threads-1` 分别固定到后续 CPU。
  - `worker_pin_map` 中的 `0->cpu` 现在表示主线程计算线程，不再表示额外 worker。
- `scripts/run_one_step_mpi.sh` 补齐 FuxiCpp 运行环境中的 OpenMP 变量：

```text
OMP_PROC_BIND=close
OMP_PLACES=cores
OMP_DYNAMIC=false
OMP_MAX_ACTIVE_LEVELS=1
OMP_SCHEDULE=static
```

虽然 Nova 热路径使用内部 `ThreadTeam` 而不是 OpenMP，这些变量仍有助于保持 MPI/运行库/KML 相关环境和 FuxiCpp 一致，避免被隐式库线程策略干扰。

FuxiCpp 对照日志：

- `logs/stage17b/9km-16p-rankfile-bf16.log` 的全局统计显示 16p 步调较一致：

```text
Run time avg=59483.7ms, std=780.5ms, min=57361.2ms, max=60331.6ms, max/min=1.052
Swin Block avg=1713.2ms, max=2227.0ms, max/avg=1.30
MLP avg=431.8ms, max=567.0ms, max/avg=1.31
Attention avg=1025.5ms, max=1431.0ms, max/avg=1.40
```

- 相比之下，Nova `v24-4p-passive.log` 中 rank0 在 block26-29 的 FFN 达到 9.7-10.3s，已经不是正常的 16p 抖动范围。

下一轮建议：

```bash
FUXI_NOVA_MPI_NP=4 \
FUXI_NOVA_LOG_NAME=v25-4p-main-participates.log \
./scripts/run_one_step_mpi.sh

FUXI_NOVA_MPI_NP=16 \
FUXI_NOVA_LOG_NAME=v25-16p-main-participates.log \
./scripts/run_one_step_mpi.sh
```

如果这一步显著改善，则说明主要问题是 Nova 自建线程池和 OpenMP 线程语义不一致导致的 rank 内过量订阅。如果仍然固定 rank0/rank4 异常，下一步再引入 FuxiCpp 式 NUMA duplication launcher，让每个 rank 使用独立的 binary/shared-library 副本。

### Phase 1-B v24：post-iteration MPI passive wait，降低快 rank 等待对慢 rank 的干扰

`v23` 开启 `ThreadTeam` worker 绑核后，1p 恢复正常，但 4p/16p 仍出现“快 rank 完成后，慢 rank 后续 block 突然极慢”的现象。日志显示：

- 4p 中 rank2/rank3/rank1 在约 71-74s 完成后进入 post barrier，rank0 后续 block22-27 的 FFN 从约 1s 级变为 7.7-10.3s。
- 16p 中 rank6/rank7 等先完成后，rank4/rank5 出现极端 outlier：rank4 block17 FFN 约 29.4s，rank5 block28 attention 约 22.9s。

判断：这不像 `run_one_step()` 内部显式通信导致，因为 hot path 没有 rank 间通信；更像快 rank 在 `MPI_Barrier` 中 aggressive polling，污染同一 die/NUMA 组内仍在计算的慢 rank。由于机器是 16 NUMA 分布在 4 个 die 上，快 rank 等待时的忙等会消耗 CPU、cache/coherence fabric、功耗/频率预算和可能的共享内存路径。

代码调整：

- `src/app/fuxi_nova_one_step.cpp`：
  - `MpiSession` 新增 `post_iteration_barrier()`。
  - pre-iteration barrier 仍使用普通 `MPI_Barrier`，用于同步起跑。
  - post-iteration barrier 在 `FUXI_NOVA_MPI_PASSIVE_WAIT=1` 时改为：

```text
MPI_Ibarrier
while not done:
  MPI_Test
  sleep(FUXI_NOVA_MPI_POLL_US)
```

  - 默认 sleep 间隔由 `FUXI_NOVA_MPI_POLL_US` 控制，默认 1000us。若设为 0，则使用 `std::this_thread::yield()`。
  - `print_config()` 输出 `mpi_passive_wait` 和 `mpi_poll_us`，方便确认日志对应的是新路径。
- `scripts/run_one_step_mpi.sh`：
  - 默认 `FUXI_NOVA_MPI_PASSIVE_WAIT=1`。
  - 默认 `FUXI_NOVA_MPI_POLL_US=1000`。
  - 通过 `mpirun -x` 把两个环境变量传给每个 rank。

下一轮建议：

```bash
FUXI_NOVA_MPI_NP=4 \
FUXI_NOVA_LOG_NAME=v24-4p-passive.log \
./scripts/run_one_step_mpi.sh

FUXI_NOVA_MPI_NP=16 \
FUXI_NOVA_LOG_NAME=v24-16p-passive.log \
./scripts/run_one_step_mpi.sh
```

如果要做 active wait 对照：

```bash
FUXI_NOVA_MPI_PASSIVE_WAIT=0 \
FUXI_NOVA_MPI_NP=4 \
FUXI_NOVA_LOG_NAME=v24-4p-active.log \
./scripts/run_one_step_mpi.sh
```

判定标准：如果 passive wait 后，慢 rank 在其它 rank 进入 `before_post_barrier` 后不再出现 10-30s 级 block outlier，则可以确认上一轮长尾主要是 MPI active wait 对热计算 rank 的测量干扰，而不是模型热路径本身失控。

### Phase 1-B v23：ThreadTeam worker 级 CPU 绑核

针对 `v22` 中“慢 rank 不固定、attention/FFN 都可能出现长尾”的现象，生产路径加入 `ThreadTeam` worker 级 CPU 绑核：

- 新增环境变量 `FUXI_NOVA_PIN_WORKERS`，默认开启。设为 `0/false/off/no` 可恢复旧行为。
- `ThreadTeam` 构造时读取当前进程的 Linux affinity mask，并在该 mask 内按 `tid -> cpu` 固定每个 persistent worker。rankfile/numactl 仍负责把 rank 放到正确 NUMA；线程池只在已分配给该 rank 的 CPU 集合内做更细粒度绑定。
- `fuxi_nova_one_step` 在 `--print-affinity 1` 时输出 `worker_pin_map`，用于确认每个 rank 的 worker 是否落在预期 CPU 上。
- `scripts/run_one_step.sh` 和 `scripts/run_one_step_mpi.sh` 默认导出 `FUXI_NOVA_PIN_WORKERS=1`；MPI 脚本通过 `mpirun -x FUXI_NOVA_PIN_WORKERS` 传递到每个 rank。

设计判断：

- 当前 `run_one_step()` hot path 没有 rank 间通信，straggler 更像 rank 内 worker 迁移、抢占或 SME 状态切换被放大。worker 级绑核是最低成本、最应该优先排除的变量。
- 如果仍有长尾，下一步应继续补充 FFN/Attention 子阶段计时和 per-worker min/max 计时，判断是单 worker 被拖慢，还是某个 kernel/内存阶段整体变慢。
- 36 worker 绑定到 36 个 CPU 时，main/MPI runtime 仍会和某个 worker 共享 CPU。后续 MPI 测试建议同时比较 `FUXI_NOVA_THREADS=36` 与 `FUXI_NOVA_THREADS=35 FUXI_NOVA_CPUS_PER_RANK=36`。

### Phase 1-B v22 分析：16p straggler 是 rank/线程组级异常，不是固定 rank0 或显式 MPI 通信

用户拉取 `v22-1p-clean-cpu38-73.log` 和 `v22-16p.log` 后，现象进一步变化：16p 中不再是 rank0 最慢，而是 rank4 极慢，rank5 也出现一个很大的单 block FFN outlier；其他 rank 基本正常完成。已将 `v22-16p.log` 解析为结构化 CSV 和 SVG 图：

```text
analysis/phase1_b_v22_16p/v22_16p_blocks.csv
analysis/phase1_b_v22_16p/v22_16p_rank_summary.csv
analysis/phase1_b_v22_16p/v22_16p_block_heatmap.svg
analysis/phase1_b_v22_16p/v22_16p_timeline.svg
```

关键解析结果：

```text
rank 00 done=30 avg_block=2412.5ms block_sum=72.4s wall=78.2s
rank 01 done=30 avg_block=2244.0ms block_sum=67.3s wall=73.2s
rank 02 done=30 avg_block=2201.7ms block_sum=66.1s wall=72.1s
rank 03 done=30 avg_block=2205.4ms block_sum=66.2s wall=72.2s
rank 04 done=21 avg_block=9606.7ms block_sum=201.7s unfinished
rank 05 done=30 avg_block=3370.2ms block_sum=101.1s wall=107.0s
rank 06 done=30 avg_block=2194.7ms block_sum=65.8s wall=71.9s
rank 07 done=30 avg_block=2255.7ms block_sum=67.7s wall=73.6s
rank 08 done=30 avg_block=2374.2ms block_sum=71.2s wall=77.4s
rank 09 done=30 avg_block=2386.3ms block_sum=71.6s wall=77.8s
rank 10 done=30 avg_block=2383.3ms block_sum=71.5s wall=77.7s
rank 11 done=30 avg_block=2382.1ms block_sum=71.5s wall=77.7s
rank 12 done=30 avg_block=2457.5ms block_sum=73.7s wall=79.7s
rank 13 done=30 avg_block=2396.1ms block_sum=71.9s wall=78.0s
rank 14 done=30 avg_block=2254.3ms block_sum=67.6s wall=73.9s
rank 15 done=30 avg_block=2334.3ms block_sum=70.0s wall=76.3s
```

最大 outlier：

```text
rank 04 block 20: block=135.68s, attn=30.27s, ffn=105.35s
rank 05 block 28: block= 29.18s, attn= 0.83s, ffn= 28.30s
```

判断：

- 当前 `run_one_step()` 内没有 rank 间数据通信。显式 MPI 通信只有 iteration 前后的 `MPI_Barrier` 和最后的 `MPI_Reduce`，所以 rank1/rank4/rank5 的计算阶段差异不是 MPI send/recv 或 collective 在 hot path 内造成的。
- 16p 中大多数 rank 的 block chain 在 66-74s，说明当前实现可以稳定跑完；异常不是全局代码路径坏掉。
- 慢进程不再固定为 rank0，说明前几轮“rank0 慢”更像某个线程组/NUMA/调度状态偶然成为 straggler，而不是 rank0 代码分支。
- rank4 block20 同时出现 attention 和 FFN 极慢，rank5 block28 则几乎纯 FFN 极慢。这更像本 rank 内某些 worker 线程被长时间抢占、迁移、降频或进入异常调度状态。由于 `ThreadTeam::run_indexed()` 每个 stage 都等待所有 worker 完成，一个 worker straggler 会放大成整个 block/stage straggler。
- FFN 物化 `w1_gate/w3_out` 两个 `[80000,4096]` bf16 中间张量确实会放大 DDR 带宽压力，但它不能单独解释 outlier：rank1/rank2/rank6 等也使用同样 FFN 结构，却正常完成。

下一步建议：

- 给 `ThreadTeam` worker 做显式 per-thread CPU pinning，而不仅仅依赖进程级 affinity/rankfile。SME 线程迁移和抢占的代价很高，且当前 `ThreadTeam` 是 36 个 worker 加 1 个 main thread，在 36 核 cpuset 内存在调度余量不足的问题。
- 补充 FFN 分段输出：`w1_ms/w3_ms/gate_ms/w2_ms`，以及 Attention 分段输出：`projection/rope/qk/softmax/pv/wo`。当前 block outlier 已经定位到 SwinBlock 内，但还需要判断 FFN outlier 是 GEMM 还是 gate/中间张量内存读写。
- 长期优化上，FFN 应改为 row-block fused，避免常驻两个 655MB 中间张量：

```text
for row_block:
  X_block @ W1
  X_block @ W3
  gate_block = silu(W1) * W3
  gate_block @ W2
```

这不一定解决随机 straggler，但会降低 DDR 压力，提高 16p 下正常 rank 的稳定性。

### Phase 1-B v19 分析：rank0 问题跟随 rank id，补充 decoder 内部 stage 级进度

用户拉取 `v19.log`、`v19-2p.log` 和 `v19-2p-offset1.log` 后，现象进一步收敛：

- 1p 仍停在 `run_one_step_begin` 之后被中断，说明上一版 progress 只能定位到进入 hot path，不能判断卡在 patch、block chain 还是 deconv。
- 2p 默认 rankfile 下：

```text
rank0 affinity=0-35
rank1 affinity=38-73
rank1 run_one_step_done elapsed_ms≈73570
rank0 未到 run_one_step_done，rank1 在 post barrier 等 rank0，并触发 UCX peer timeout
```

- 2p `FUXI_NOVA_RANK_NUMA_OFFSET=1` 下：

```text
rank0 affinity=38-73
rank1 affinity=76-111
rank1 run_one_step_done elapsed_ms≈57524
rank0 仍未到 run_one_step_done
```

判断：

- 慢/卡不跟随 NUMA0 或 CPU0-35。rank0 被移到 NUMA1/CPU38-73 后仍然异常，因此“NUMA0 系统噪声”不是主解释。
- 静态资产阶段仍然健康，rank0/rank1 都在约 4.6s 前完成 workspace 和 model bind。问题仍发生在 `run_one_step()` 内部。
- 由于 rank1 在 post barrier 前就已经完成计算，但旧代码把 iteration timing 和 block summary 放在 post barrier 后输出，导致 rank1 的有用诊断被 rank0 卡住。该输出位置需要前移。
- 当前最需要的是 decoder 内部 stage 级 progress：`timestep -> block adaln -> patch embed -> const embed -> h0 add -> token/window layout -> 30 block -> final adaln -> upper/lower deconv`，以及每个 Swin block begin/done。只有这样才能判断 rank0 是卡在第一个大 GEMM、某个 block，还是 deconv。

代码调整：

- `include/fuxi_nova/model_sme.h` / `src/model/sme_model.cpp`：
  - 新增 `DecoderOneStepProgressCallback`。
  - `DecoderOneStepSmeRuntime` 增加 `decoder_progress_callback`。
  - `run_decoder_one_step_dida_direct()` 在每个大 stage begin/done 调用 callback，并在 done 时带上 stage 耗时。
- `src/app/fuxi_nova_one_step.cpp`：
  - `--progress 1` 时绑定 decoder stage callback 和 Swin block callback。
  - 新增输出示例：

```text
rank=0 progress=decoder_patch_embed_begin elapsed_ms=...
rank=0 progress=decoder_patch_embed_done elapsed_ms=... stage_ms=...
rank=0 progress=block_begin block=0 shifted=0 elapsed_ms=...
rank=0 progress=block_done  block=0 shifted=0 elapsed_ms=... block_ms=... attn_ms=... ffn_ms=...
```

  - iteration timing、block summary、block detail 改为在 post barrier 前输出。这样即使 rank0 卡住，rank1 已完成的诊断也会先写入日志。
- `scripts/run_one_step.sh`：
  - 默认 `FUXI_NOVA_PRINT_AFFINITY=1`。
- `scripts/run_one_step_mpi.sh`：
  - 新增 `FUXI_NOVA_CPUS_PER_RANK`，把 rankfile CPU span 和 worker 线程数解耦。可测试“绑定 36 个 CPU，但只开 35 个 worker”，给 rank0 主线程或 MPI 内部线程留调度余量。

下一轮建议按诊断优先级运行：

```bash
# 1p 先关 correctness，只看 hot path 是否完成，以及卡在哪个内部 stage。
FUXI_NOVA_CHECK=0 \
FUXI_NOVA_LOG_NAME=v20-1p-nocheck.log \
./scripts/run_one_step.sh
```

```bash
# MPI rank0/rank1 内部 stage 对照。默认 check=0，progress=1。
FUXI_NOVA_MPI_NP=2 \
FUXI_NOVA_LOG_NAME=v20-mpi-2p.log \
./scripts/run_one_step_mpi.sh
```

```bash
# 给每 rank 绑定 36 个 CPU，但只开 35 个 worker，排查 rank0 主线程/MPI 内部线程抢占问题。
FUXI_NOVA_MPI_NP=2 \
FUXI_NOVA_THREADS=35 \
FUXI_NOVA_CPUS_PER_RANK=36 \
FUXI_NOVA_LOG_NAME=v20-mpi-2p-35t.log \
./scripts/run_one_step_mpi.sh
```

如果 `v20-1p-nocheck` 能完成，而 `FUXI_NOVA_CHECK=1` 卡在 `final_reference_check_begin` 后，说明 1p 问题只是 reference 读盘太慢；如果它仍卡在某个 decoder stage 或 block，则继续沿着该 stage 定位。

### Phase 1-B v18 分析：MPI 默认关闭 correctness，并加入 block timing summary

用户拉取 `v18-2p.log` 后观察到：2p 下 rank1 一步推理约 70s，rank0 极慢，接近 295s；同时 1p 在输出 load assets 后长时间无新输出，容易误判为卡死。

日志结论：

- 2p 静态阶段并不异常。两个 rank 都在约 1.46s 完成 input/forcing 读取，约 4.33s 完成资产加载/packing，约 5.03s 完成 workspace 和 model bind。
- 真正差异发生在 `run_one_step` 内：

```text
rank1 wall_ms      68561.170500
rank1 block_chain  65294.435726

rank0 wall_ms     294914.653630
rank0 block_chain 291692.077730
```

- rank0 的最终 correctness 对拍又额外消耗约 52s，但它发生在 `run_one_step` 之后，不能解释 rank0 block chain 本身的 291s。
- 因此当前现象不像“资产没有 duplication”直接导致。Nova 当前每个 MPI rank 都独立读取并持有自己的权重、packed 权重和 workspace；资产加载时间也证明 rank0/rank1 静态装配基本一致。更可能的方向是 rank0 所在 CPU/NUMA、MPI runtime 进程/通信进度、rankfile 绑定策略或 NUMA0 系统干扰导致计算阶段被严重拖慢。
- 1p “load assets 后卡住”的主要原因是旧脚本默认 `progress=0`，在约 40-70s 计算和约 50s 最终 reference 对拍期间没有中间输出。该路径未必真的死锁。

代码调整：

- `scripts/run_one_step_mpi.sh`：
  - 默认 `FUXI_NOVA_CHECK=0`。后续 MPI/16p 性能测试默认不做最终 correctness，最终正确性只用 1p 脚本验证。
  - 默认 `FUXI_NOVA_BLOCK_SUMMARY=1`，每个 rank 输出 30 个 block 的轻量汇总。
  - 新增 `FUXI_NOVA_RANK_NUMA_OFFSET`，可把 `rank i -> NUMA (i+offset)%16`，用于判断慢速是否绑定在 NUMA0/CPU0-35 上。
  - 默认 `FUXI_NOVA_PRINT_AFFINITY=1`，打印每个 rank 的实际 Linux CPU affinity，验证 rankfile 是否真的生效。
- `scripts/run_one_step.sh`：
  - 默认 `FUXI_NOVA_PROGRESS=1`，避免单进程在长计算/长 reference check 阶段看起来没有进展。
- `src/app/fuxi_nova_one_step.cpp`：
  - 新增 `--block-summary 0|1`，输出每个 rank 的偶数/奇数 block 平均耗时、最慢 block、最慢 attention block、最慢 FFN block。
  - 新增 `--block-detail 0|1`，必要时输出每个 block 的 `total/attn/ffn/norm/residual` 计时。
  - 新增 `--print-affinity 0|1`，Linux 下输出 `sched_getaffinity` 结果。

下一轮建议：

```bash
# 1p correctness，默认开启 progress 和最终 Stage10-C 对拍
FUXI_NOVA_LOG_NAME=v19.log ./scripts/run_one_step.sh

# 2p/16p performance，默认不做 correctness，但输出 block timing summary
FUXI_NOVA_MPI_NP=2  FUXI_NOVA_LOG_NAME=v19-mpi-2p.log  ./scripts/run_one_step_mpi.sh
FUXI_NOVA_MPI_NP=16 FUXI_NOVA_LOG_NAME=v19-mpi-16p.log ./scripts/run_one_step_mpi.sh
```

如果 rank0 仍显著慢，优先做两个定位实验：

```bash
# 避开 NUMA0/CPU0-35，看慢 rank 是否跟着 rank id 走，还是跟着 CPU/NUMA 走。
FUXI_NOVA_MPI_NP=2 \
FUXI_NOVA_RANK_NUMA_OFFSET=1 \
FUXI_NOVA_LOG_NAME=v19-mpi-2p-shifted.log \
./scripts/run_one_step_mpi.sh

# 输出每个 block 的详细计时，判断是所有 block 均匀变慢还是个别 block 异常。
FUXI_NOVA_MPI_NP=2 \
FUXI_NOVA_BLOCK_DETAIL=1 \
FUXI_NOVA_LOG_NAME=v19-mpi-2p-detail.log \
./scripts/run_one_step_mpi.sh
```

后续若确认慢的是 CPU0-35/NUMA0，而不是 rank0 逻辑本身，可以把 16p 默认 rankfile 改为避开系统干扰核，或显式把 mpirun/orted 等 runtime 进程放到非计算核上。

### Phase 1-B v17 分析：补充最终正确性校验与 MPI 启动诊断

用户拉取 `logs_nova/phase1-b/v17.log` 和 `logs_nova/phase1-b/v17-mpi.log` 后，确认单进程生产入口可以跑通，但缺少最终 correctness 输出；16 进程 MPI 版本在输出 `loading and packing weights for 16 rank(s)` 后出现 UCX receive timeout，未进入每 rank iteration 输出。

日志判断：

- `v17.log` 中 1p 路径完成完整单步推理，`wall_ms≈46296ms`，`block_chain_ms≈44290ms`，`nonfinite_dida_output=0`，checksum 有输出；但没有和 Stage10-C oracle 做最终对拍，因此只能证明没有 NaN/Inf，不能证明最终 DIDA70 数值仍与 Stage10-C 一致。
- `v17-mpi.log` 中 rank0 已进入权重加载/packing 阶段，随后 MPI/UCX 报多个 peer receive timeout。由于旧入口没有 per-rank 进度日志，无法区分是某些 rank 卡在权重加载/packing、workspace 大内存分配，还是已经到达首个 `MPI_Barrier` 后等待落后 rank。
- 当前 MPI 实现仍是“每 rank 独立读取 input/model buffer/全部权重、独立 pack 全部权重、独立分配完整 workspace”。这对 16p 会造成 I/O 风暴和每 NUMA 多 GB 常驻内存压力，是优先怀疑点；但需要先用 rank 进度日志确认卡点。

代码变更：

- `src/app/fuxi_nova_one_step.cpp` 新增最终 DIDA70 对拍：
  - 新增 `--reference-output PATH`，默认建议使用用户保留的只读 Stage10-C dump：

```text
dump/stage10_c/nova_dida_output_f32_DidaNCHW_1x70x1801x3600.bin
```

  - 新增 `--check-reference 0|1`，只做最终输出检查，不做任何中间结果检查。
  - 新增 `--check-all-ranks 0|1`。MPI 默认只让 rank0 读取 1.8GB reference 并对拍，避免 16 个 rank 同时读大文件；所有 rank 仍输出自己的 `nonfinite_dida_output` 和 checksum。
  - 对拍采用流式读取 reference，不额外常驻一份完整 reference tensor，降低 rank0 峰值内存。
  - 输出 `final_output_check` 和 `dida_output_vs_stage10`，包含 `max_abs/mean_abs/rmse/ref_std/rmse/ref_std/max_rel/mean_rel/nonfinite/bad_abs` 等最终统计。
- `src/app/fuxi_nova_one_step.cpp` 新增 `--progress 0|1`：
  - 在 input/forcing 读取、model buffer 读取、embed/timestep/block/deconv 权重加载与 pack、线程池创建、workspace 分配、model bind、iteration barrier 前后、run_one_step 前后输出 per-rank 阶段日志。
  - 该日志用于下一轮判断 16p 卡在静态资产装配、workspace 分配还是 MPI barrier。
- `scripts/run_one_step.sh`：
  - 默认 `FUXI_NOVA_CHECK=1`，执行 1p 时自动对 Stage10-C dump 做最终 correctness。
  - 新增 `FUXI_NOVA_REFERENCE_OUTPUT`、`FUXI_NOVA_CHECK_ALL_RANKS`、`FUXI_NOVA_PROGRESS`。
- `scripts/run_one_step_mpi.sh`：
  - 默认 `FUXI_NOVA_CHECK=1`，rank0 最终对拍。
  - 默认 `FUXI_NOVA_PROGRESS=1`，便于定位 16p 卡点。
  - 新增 `FUXI_NOVA_MPI_EXTRA_ARGS`，用于目标机快速尝试 OpenMPI/UCX 参数，例如切换单节点 shared-memory transport，而不需要改脚本。

下一轮目标机建议：

```bash
FUXI_NOVA_LOG_NAME=v18.log ./scripts/run_one_step.sh

FUXI_NOVA_MPI_NP=2  FUXI_NOVA_LOG_NAME=v18-mpi-2p.log  ./scripts/run_one_step_mpi.sh
FUXI_NOVA_MPI_NP=4  FUXI_NOVA_LOG_NAME=v18-mpi-4p.log  ./scripts/run_one_step_mpi.sh
FUXI_NOVA_MPI_NP=16 FUXI_NOVA_LOG_NAME=v18-mpi-16p.log ./scripts/run_one_step_mpi.sh
```

如果 16p 仍在 barrier/UCX timeout，可再尝试：

```bash
FUXI_NOVA_MPI_EXTRA_ARGS="--mca pml ob1 --mca btl self,vader" \
FUXI_NOVA_MPI_NP=16 \
FUXI_NOVA_LOG_NAME=v18-mpi-ob1.log \
./scripts/run_one_step_mpi.sh
```

注意该 transport 参数依赖目标机 OpenMPI/HMPI 构建是否支持 `vader`；若不支持，应根据报错改用目标机支持的 shared-memory BTL/UCX 配置。

## 2026-05-19

### 实现 Phase 1-B 第十八块：新增独立生产入口 `fuxi_nova_one_step` 并接入 MPI 骨架

用户在目标机验证第十七块后确认 `run_one_step()` 路径 correctness 正常。本次开始脱离过长的 `bench/sme_attention_full_flow_bench.cpp`，新增独立程序主入口 `fuxi_nova_one_step`，用于生产化单步推理和后续 MPI/16p 测试。

关键设计：

- 新入口不再使用 Stage10-C bench 作为主程序；bench 文件仍保留为历史实验和对拍工具。
- `fuxi_nova_one_step` 只保留生产运行需要的逻辑：
  - 读取 DIDA70 input、forcing、`model_buffers`。
  - 读取并 pack 当前 SME runtime 需要的权重。
  - 构造 `DecoderOneStepSmeRuntime`。
  - 绑定到 `FuxiNovaModel`。
  - 调用 `model.run_one_step()`。
  - 输出每个 rank 的 wall time、nonfinite 统计和 sparse checksum。
  - 可选 dump 最终 DIDA70 f32 输出。
- 不再包含 PyTorch dump correctness、Stage9/Stage10 中间 dump 对拍、长 profiling 输出等 bench-only 逻辑。
- MPI 采用编译选项控制：

```text
FUXI_NOVA_ENABLE_MPI=OFF  -> 普通单进程入口
FUXI_NOVA_ENABLE_MPI=ON   -> MPI_Init_thread / rank / size / barrier / Reduce
```

- MPI 语义先做最小可用版本：每个 rank 运行同一份单步推理，使用 barrier 对齐 measured iteration，rank0 汇总 `rank_min/rank_avg/rank_max`。这符合当前目标：先跑 1p/16p 性能对比，后续再考虑 rank 间不同输入、rollout 文件管理和 forcing 更新。

代码变更：

- 新增 `src/app/fuxi_nova_one_step.cpp`：
  - 新的生产主入口。
  - 支持参数：

```text
--dida-input PATH
--forcing PATH
--buffer-root PATH
--weight-root PATH
--output PATH
--repeat N
--warmup N
--threads N
--m-block N
--hour X
--doy X
--step X
--update-forcing 0|1
```

  - 目前 `--update-forcing 1` 仍会被 runtime 拒绝，因为 DIDA-direct runtime 还不能从 DIDA70 输出更新 `forcing.tcw`。
- `CMakeLists.txt`：
  - 新增 `FUXI_NOVA_BUILD_APP`，默认 `ON`。
  - 新增 `FUXI_NOVA_ENABLE_MPI`，默认 `OFF`。
  - 新增 target `fuxi_nova_one_step`。
  - `FUXI_NOVA_ENABLE_MPI=ON` 时链接 `MPI::MPI_CXX`。
- `scripts/compile.sh`：
  - 默认 target 改为 `fuxi_nova_one_step`。
  - 新增 `FUXI_NOVA_BUILD_APP`、`FUXI_NOVA_BUILD_BENCH`、`FUXI_NOVA_ENABLE_MPI`。
  - 保留显式 bench target 编译能力，旧的 stage 脚本不受影响。
- 新增 `scripts/run_one_step.sh`：
  - 单进程运行新入口。
  - 默认使用 `numactl --physcpubind=0-35 --localalloc`。
- 新增 `scripts/run_one_step_mpi.sh`：
  - 使用 `FUXI_NOVA_USE_MPI_CXX=1` 和 `FUXI_NOVA_ENABLE_MPI=ON` 编译。
  - 生成 `scripts/rankfile-nova`。
  - rankfile 使用 920F 固定布局：`rank i -> slot 38*i .. 38*i+35`。
  - 使用 `mpirun --mca rmaps_rank_file_physical true --rankfile ... -np N` 启动。
- `.gitignore`：
  - 忽略运行脚本生成的 `scripts/rankfile-nova`。

运行方式：

单进程：

```bash
cd /root/shy/fuxi_nova
source /root/shy/fuxi_cpp/scripts-shy/kp.sourceme  # 如果你的目标机仍用这个环境入口
FUXI_NOVA_BUILD_DIR=build-one-step \
FUXI_NOVA_LOG_NAME=v1.log \
./scripts/run_one_step.sh
```

16 进程 MPI：

```bash
cd /root/shy/fuxi_nova
source /root/shy/fuxi_cpp/scripts-shy/kp.sourceme
FUXI_NOVA_BUILD_DIR=build-one-step-mpi \
FUXI_NOVA_MPI_NP=16 \
FUXI_NOVA_LOG_NAME=16p-v1.log \
./scripts/run_one_step_mpi.sh
```

如果只想编译：

```bash
FUXI_NOVA_BUILD_APP=ON \
FUXI_NOVA_BUILD_BENCH=OFF \
FUXI_NOVA_ENABLE_MPI=OFF \
./scripts/compile.sh fuxi_nova_one_step

FUXI_NOVA_BUILD_APP=ON \
FUXI_NOVA_BUILD_BENCH=OFF \
FUXI_NOVA_ENABLE_MPI=ON \
FUXI_NOVA_USE_MPI_CXX=1 \
./scripts/compile.sh fuxi_nova_one_step
```

本地验证：

```text
git diff --check
c++ -std=c++17 -Wall -Wextra -Wpedantic -DFUXI_NOVA_ENABLE_SME=0 -DFUXI_NOVA_ENABLE_MPI=0 -DFUXI_NOVA_ENABLE_FAST_SILU=0 -DFUXI_NOVA_ENABLE_NUMA=0 -Iinclude -c src/app/fuxi_nova_one_step.cpp -o /private/tmp/fuxi_nova_one_step_check.o
c++ -std=c++17 -Wall -Wextra -Wpedantic -DFUXI_NOVA_ENABLE_SME=1 -DFUXI_NOVA_ENABLE_MPI=0 -DFUXI_NOVA_ENABLE_FAST_SILU=0 -DFUXI_NOVA_ENABLE_NUMA=0 -Iinclude -c src/app/fuxi_nova_one_step.cpp -o /private/tmp/fuxi_nova_one_step_sme_check.o
cmake -S . -B build-one-step-local -DFUXI_NOVA_BUILD_APP=ON -DFUXI_NOVA_BUILD_BENCH=OFF -DFUXI_NOVA_BUILD_SMOKE=OFF -DFUXI_NOVA_ENABLE_SME=OFF -DFUXI_NOVA_ENABLE_MPI=OFF -DFUXI_NOVA_ENABLE_SVE=OFF
cmake --build build-one-step-local --target fuxi_nova_one_step -j 8
./build-one-step-local/fuxi_nova_one_step --help
./build-one-step-local/fuxi_nova_one_step
```

结果：本地 `SME=OFF/MPI=OFF` 构建和入口检查通过；`SME=1` 语法编译通过。MPI 需要目标机上的 HPCKit/HMPI 环境验证。

### 实现 Phase 1-B 第十七块：Stage10-C 端到端热路径接入 `FuxiNovaModel::run_one_step()`

在前面几个小阶段中，patch/const embed、Attention pipeline、单个 SwinBlock、30 层 SwinBlock chain、final AdaLN 和 DIDA-direct deconv 都已经迁入生产层。本次不再继续在 bench 中手工串接默认 scalar 路径，而是把 Stage10-C 的完整一步推理热路径接入 `FuxiNovaModel::run_one_step()`。

关键设计：

- `FuxiNovaModel` 增加通用 runtime executor 绑定点：

```text
FuxiNovaModel::bind_runtime(runtime, executor)
FuxiNovaModel::run_one_step(...) -> executor(runtime, options, input, forcing, timestamp, output)
```

- `run_one_step()` 仍只负责固定生产语义：校验 DIDA70 input/output、校验 mutable forcing、按 `RunOptions` 调用已绑定 runtime。它不负责权重加载、权重 pack 和大工作区分配。
- SME 侧新增 `DecoderOneStepSmeWeights`、`DecoderOneStepSmeWorkspace`、`DecoderOneStepSmeRuntime` 和 `DecoderOneStepSmeTimings`，用非持有指针视图描述完整一步推理所需的权重、常量、工作区和线程 scratch。
- 新增生产入口 `run_decoder_one_step_dida_direct()`，内部按固定顺序执行：

```text
timestep_embed
  -> block_adaln_modulation
  -> dida_direct_patch_embed
  -> const_embed
  -> h0_plus_const
  -> token_to_window
  -> run_swin_block_chain_window_major()
  -> window_to_token
  -> final_adaln_residual
  -> upper/lower DIDA-direct deconv
```

- 新增 `bind_decoder_one_step_sme_runtime()`，bench 或未来 app 只需要完成资产装配，然后把 runtime 绑定到 `FuxiNovaModel`，即可通过 `run_one_step()` 执行完整单步推理。
- 当前 DIDA-direct 输出只包含 DIDA70，不物化完整 Fuxi85，因此还不能从输出中安全更新 `forcing.tcw`。Stage10-C bench 明确设置 `RunOptions::update_forcing_after_run=false`；如果未来多步 rollout 需要 forcing 更新，应接入 Fuxi85-output runtime 或额外导出 forcing 所需通道。

代码变更：

- `include/fuxi_nova/model.h` / `src/model/fuxi_nova_model.cpp`：
  - 增加 `RunOneStepExecutor`。
  - 增加 `FuxiNovaModel::bind_runtime()`。
  - `run_one_step()` 从 validate-only skeleton 变成真正调用已绑定生产 runtime。
- `include/fuxi_nova/model_sme.h` / `src/model/sme_model.cpp`：
  - 增加完整 one-step SME runtime、workspace、weights、timings 结构。
  - 增加 `run_decoder_one_step_dida_direct()`。
  - 增加 `bind_decoder_one_step_sme_runtime()`。
- `bench/sme_attention_full_flow_bench.cpp`：
  - Stage10-C 默认 `post=scalar` 路径改为构造 production runtime，绑定到 `FuxiNovaModel`，然后调用 `production_model.run_one_step()`。
  - Stage10-C 的 `post=sve` fallback 保留旧 bench 手工串接路径，因为 SVE RoPE 仍是专项实验路径，没有纳入当前生产 one-step。
  - 原有 Stage10-C timing 字段和 correctness 输出保持兼容，便于继续和 v14/v16 日志比较。

设计意义：

- 这是从“大 bench 修补”过渡到生产模型接口的关键一步：完整 decoder core 已经可以由 `FuxiNovaModel::run_one_step()` 驱动，而不是由 bench 直接串接各个算子。
- 权重加载和静态 pack 仍留在 bench 资产层，生产 hot path 只看非持有指针视图。这符合后续计划：资产管理、HBM 分配、MPI rank 生命周期和模型执行可以继续分层。
- `DecoderOneStepSmeWorkspace` 显式列出全部大 buffer，后续做 HBM placement、buffer 复用、预取或内存池化时，可以直接以这个 workspace 为基础，而不需要从 bench 局部变量里反推生命周期。

本地验证：

```text
git diff --check
c++ -std=c++17 -Wall -Wextra -Wpedantic -Iinclude -c src/model/fuxi_nova_model.cpp -o /private/tmp/fuxi_nova_model_check.o
c++ -std=c++17 -Wall -Wextra -Wpedantic -Iinclude -c src/model/sme_model.cpp -o /private/tmp/fuxi_nova_sme_model_check.o
c++ -std=c++17 -Wall -Wextra -Wpedantic -DFUXI_NOVA_ENABLE_SME=1 -DFUXI_NOVA_ENABLE_SVE=0 -DFUXI_NOVA_USE_OPENMP=0 -DFUXI_NOVA_ENABLE_FAST_SILU=0 -DFUXI_NOVA_ENABLE_NUMA=0 -Iinclude -c bench/sme_attention_full_flow_bench.cpp -o /private/tmp/fuxi_nova_decoder_bench_sme_check.o
cmake --build build-phase1-local --target fuxi_nova_phase1_smoke fuxi_nova_smoke -j 8
cmake --build build-phase1-bench-local --target decoder_full_flow_bench -j 8
./build-phase1-local/fuxi_nova_phase1_smoke
./build-phase1-bench-local/decoder_full_flow_bench stage10c
```

结果：本地 `SME=OFF` smoke 和 bench 入口检查通过；`SME=1` 语法编译检查通过。目标机下一轮应重点比较 Stage10-C 默认 `post=scalar` 的最终 checksum、`stage10c_dida_output_vs_py`、`stage10c_dida_direct_full_wall` 和 v14/v16 的 30-block timing 是否保持一致。

### 实现 Phase 1-B 第十六块：30 层 SwinBlock chain 迁入生产接口并取消 hidden ping-pong

在第十五块中，单个 SwinBlock 已经进入生产 `model_sme`。本次继续把 30 层 Swin 主干的循环也迁入生产接口，并按新的设计取消层间 hidden ping-pong：30 层主干使用一个 canonical WindowMajor hidden buffer 原地更新。

关键判断：

- 单个 `run_swin_block_window_major()` 的数据依赖允许 `input == output`：
  - `input` 先被 `norm1` 读取，生成 `norm1_out`。
  - `input` 再在 `residual1` 中读取，生成 `after_attention`。
  - 最终 `output` 只在 `residual2` 写回，此时原始 `input` 已不再需要。
- 因此 30 层之间不需要 `ping/pong` 两份 hidden buffer。block 内仍保留必要 workspace，例如 `norm1_out`、shifted attention input、attention output、`after_attention`、`norm2_out`、FFN intermediate。
- 这一步主要减少常驻 hidden 内存和简化 HBM/production workspace 管理；性能收益不会特别大，因为旧 ping-pong 主要是指针切换，不是额外全量拷贝。

代码变更：

- `include/fuxi_nova/model_sme.h`：
  - 新增 `SwinBlockParameterView`，以指针视图描述每层 block 的 modulation、norm 权重、attention packed 权重和 FFN packed 权重。
  - 新增 `SwinBlockProgressCallback`，允许 bench 在 production chain 内部仍保留 `run_block_begin/run_block_done` 风格日志，但 production 接口本身不直接依赖 `std::cout`。
  - 新增 `SwinBlockChainSmeTimings` 和 `SwinBlockChainSmeArgs`。
  - 新增生产接口 `run_swin_block_chain_window_major()`。
- `src/model/sme_model.cpp`：
  - 新增 chain 参数校验。
  - 新增 `run_swin_block_chain_window_major()`，内部循环调用 `run_swin_block_window_major()`：

```text
hidden_in_out = canonical WindowMajor hidden
for block in 0..29:
    run_swin_block_window_major(
        input  = hidden_in_out,
        output = hidden_in_out,
        shifted = block % 2 == 1,
        weights = blocks[block],
        shared_workspace = workspace
    )
```

  - `per_block_timings` 可选输出每层 timing，便于 bench 继续打印与历史日志一致的 block summary。
- `bench/sme_attention_full_flow_bench.cpp`：
  - 新增 `print_swin_block_chain_progress()`，作为 production chain 的可选 progress callback。
  - Stage10-A 默认 `post=scalar` 路径改为调用 `run_swin_block_chain_window_major()`。
  - Stage10-C 默认 `post=scalar` 路径改为调用 `run_swin_block_chain_window_major()`。
  - Stage10-A/C 默认 scalar 路径均取消层间 `ping/pong`，改为 `block_hidden` 单 buffer 原地更新。
  - `post=sve` fallback 仍保留旧循环和 fallback ping-pong，因为 SVE RoPE 仍是专项实验路径，暂不纳入生产 chain。

设计意义：

- Swin 主干现在已经成为生产层接口，上层不再需要知道 30 个 block 如何循环、如何判定奇偶 shift、如何复用 block workspace。
- 这为后续 `FuxiNovaModel::run_one_step()` 提供了更干净的阶段边界：

```text
patch/const embed
  -> token_to_window
  -> run_swin_block_chain_window_major()
  -> window_to_token
  -> final AdaLN
  -> deconv
```

- 单 hidden buffer 让后续 HBM 策略更直接：如果 hidden 常驻 HBM，只需要管理一份主 hidden，而不是 `ping/pong` 两份。

本地验证：

```text
git diff --check
c++ -std=c++17 -Wall -Wextra -Wpedantic -Iinclude -c src/model/sme_model.cpp -o /private/tmp/fuxi_nova_sme_model_check.o
c++ -std=c++17 -Wall -Wextra -Wpedantic -DFUXI_NOVA_ENABLE_SME=1 -DFUXI_NOVA_ENABLE_SVE=0 -DFUXI_NOVA_USE_OPENMP=0 -DFUXI_NOVA_ENABLE_FAST_SILU=0 -DFUXI_NOVA_ENABLE_NUMA=0 -Iinclude -c bench/sme_attention_full_flow_bench.cpp -o /private/tmp/fuxi_nova_decoder_bench_sme_check.o
cmake --build build-phase1-local --target fuxi_nova_phase1_smoke fuxi_nova_smoke -j 8
cmake --build build-phase1-bench-local --target decoder_full_flow_bench -j 8
./build-phase1-local/fuxi_nova_phase1_smoke
./build-phase1-bench-local/decoder_full_flow_bench stage10c
```

结果：本地 `SME=OFF` 构建和 smoke 通过；bench 的 `FUXI_NOVA_ENABLE_SME=1` 语法编译检查通过。目标机下一轮重点验证 Stage10-C 的 `stage10c_30block_chain_wall`、per-block `wall/attn/ffn` 和最终 DIDA correctness 是否与 v14 保持一致。

### 实现 Phase 1-B 第十五块：完整 SwinBlock 迁入 `model_sme`

用户拉取 `logs_nova/phase1-b/v14.log` 后，确认完整 scalar Attention pipeline 迁入生产层后又慢了一点，但幅度仍可接受。本次继续抽取完整 SwinBlock，把 `norm/shift/attention/FFN/residual` 的 block 级 orchestration 从 bench 下沉到生产 `model_sme`。

v14 结果摘要：

```text
stage10c_iter_full_wall        46056.744686 ms
stage10c_30block_chain_wall    44090.098272 ms
stage10c_even_avg_wall          1465.640846 ms
stage10c_odd_avg_wall           1473.315897 ms
stage10c_even_avg_attn           777.858494 ms
stage10c_odd_avg_attn            770.436853 ms
stage10c_even_avg_ffn            631.534060 ms
stage10c_odd_avg_ffn             633.678805 ms
nonfinite_stage10c_dida_output=0
stage10c_dida_output_vs_py rmse/ref_std=0.013388%
```

判断：

- 相比 v13，`stage10c_iter_full_wall` 从约 45.79s 增至约 46.06s，`30block_chain` 从约 43.83s 增至约 44.09s，慢了约 0.26s。
- attention 平均值仍在 770 到 778ms 区间，FFN 平均约 632ms；没有出现某个子段异常劣化。
- 最终 checksum、nonfinite 和 DIDA 输出误差与 v13 一致，说明第十四块迁移没有改变数值路径。
- 当前阶段仍优先生产化抽取，后续在生产接口稳定后再集中处理这些接口边界和编译布局导致的小退化。

代码变更：

- `include/fuxi_nova/model_sme.h`：
  - 新增 `SwinBlockSmeTimings`，记录单个 block 内 `norm1`、shift、attention pipeline、unshift、residual1、`norm2`、FFN、residual2 和总时间。
  - 新增 `SwinBlockWorkspaceView`，描述 block 级 workspace：`norm1_out`、`shifted_attention_input`、`fused_qkv`、`packed_qkv`、attention 输出、`after_attention`、`norm2_out`、FFN 中间结果等。
  - 新增 `SwinBlockSmeArgs`，描述 block 输入输出、AdaLN modulation 的 `scale/gate`、norm/attention/FFN 权重、RoPE 常量、mask、workspace、shift 标记和 m_block。
  - 新增生产接口 `run_swin_block_window_major()`。
- `src/model/sme_model.cpp`：
  - 新增 SwinBlock 参数和 workspace 校验。
  - 新增 `run_swin_block_window_major()`，输入/输出均为 canonical WindowMajor hidden，内部执行：

```text
canonical WindowMajor input
  -> RMSNorm + scale1
  -> optional shifted WindowMajor
  -> run_attention_pipeline_window_major()
  -> optional unshift to canonical WindowMajor
  -> gate1 residual
  -> RMSNorm + scale2
  -> run_ffn_token_flow()
  -> gate2 residual
  -> canonical WindowMajor output
```

- `bench/sme_attention_full_flow_bench.cpp`：
  - `run_sme_block_flow_window_major()` 的默认 `post=scalar` 路径改为构造 `SwinBlockSmeArgs` 和 `SwinBlockWorkspaceView`，调用生产 `run_swin_block_window_major()`。
  - `post=sve` 路径仍保留旧的 bench orchestration，因为 SVE RoPE 当前仍是专项实验路径。
  - bench 原有 `BlockTimings` 和日志字段保持不变，仅做 production timing 到 bench timing 的映射。

设计意义：

- 现在 Stage10-C 默认路径中的单个 SwinBlock 已经形成生产接口，上层无需知道 block 内部如何串联 norm、shift、attention、FFN 和 residual。
- 这一步是从“大 bench 修补”走向生产模型代码的关键边界：下一步可以把 30 层 chain 从 Stage10-C 循环中抽出，形成生产 `run_swin_block_chain_window_major()` 或直接纳入 `FuxiNovaModel::run_one_step()` 的内部阶段。
- 接口仍显式传入 workspace，这是有意设计：后续做 HBM 静态分配、动态预取或 ping-pong buffer 复用时，可以在模型级 workspace 管理层统一决定每块 scratch 放 DDR 还是 HBM。

本地验证：

```text
git diff --check
c++ -std=c++17 -Wall -Wextra -Wpedantic -Iinclude -c src/model/sme_model.cpp -o /private/tmp/fuxi_nova_sme_model_check.o
c++ -std=c++17 -Wall -Wextra -Wpedantic -DFUXI_NOVA_ENABLE_SME=1 -DFUXI_NOVA_ENABLE_SVE=0 -DFUXI_NOVA_USE_OPENMP=0 -DFUXI_NOVA_ENABLE_FAST_SILU=0 -DFUXI_NOVA_ENABLE_NUMA=0 -Iinclude -c bench/sme_attention_full_flow_bench.cpp -o /private/tmp/fuxi_nova_decoder_bench_sme_check.o
cmake --build build-phase1-local --target fuxi_nova_phase1_smoke fuxi_nova_smoke -j 8
cmake --build build-phase1-bench-local --target decoder_full_flow_bench -j 8
./build-phase1-local/fuxi_nova_phase1_smoke
./build-phase1-bench-local/decoder_full_flow_bench stage10c
```

结果：本地 `SME=OFF` 构建和 smoke 通过；bench 的 `FUXI_NOVA_ENABLE_SME=1` 语法编译检查通过。目标机下一轮重点验证 block 级字段是否与 v14 对齐：`norm1/token_to_windows/attention/windows_to_token/residual/norm2/ffn/residual2`，以及最终 DIDA correctness。

### 实现 Phase 1-B 第十四块：完整 scalar Attention pipeline 迁入 `model_sme`

用户拉取 `logs_nova/phase1-b/v13.log` 后，确认第十三块迁移后的 attention 稳定轻微变慢，但 correctness 仍然健康。本次继续按 Phase 1 方向抽取生产接口，把默认 scalar RoPE 路径下的完整 Attention pipeline 从 bench orchestration 迁入 `model_sme`。

v13 结果摘要：

```text
stage10c_iter_full_wall        45792.841338 ms
stage10c_30block_chain_wall    43829.683277 ms
stage10c_even_avg_attn           776.007662 ms
stage10c_odd_avg_attn            776.652459 ms
nonfinite_stage10c_dida_output=0
stage10c_dida_output_vs_py rmse/ref_std=0.013388%
```

判断：

- attention 的确比前一轮稳定慢了一点，但偶数/奇数块 average attention 基本一致，说明没有重新出现 odd mask 或线程负载的大问题。
- `nonfinite=0` 且最终 DIDA 输出 `rmse/ref_std=0.013388%`，正确性仍在健康范围内。
- 这类轻微退化暂时不作为阻塞项。当前优先级仍是把可运行的 Stage10-C 全流程从 bench 大文件抽取到生产代码，后续再做专门的性能回收。

代码变更：

- `include/fuxi_nova/model_sme.h`：
  - 新增 `AttentionWoSmeTimings`，记录 `O packed -> Wo input` 和 WO projection 的分段时间。
  - 新增 `AttentionPipelineSmeTimings`，记录 `QKV projection -> RoPE+pack -> attention core -> WO` 的完整 pipeline timing。
  - 新增 `AttentionPipelineScratchView`，把每个 worker 的 RoPE scratch 和 attention core scratch 组合成生产接口使用的 scratch view。
  - 新增 `AttentionPipelineSmeArgs`，描述完整 WindowMajor attention pipeline 的输入、权重、输出、RoPE 常量、mask、窗口数和 m_block。
  - 新增生产接口 `run_attention_pipeline_window_major()`。
- `src/model/sme_model.cpp`：
  - 新增完整 attention pipeline 参数校验和 scratch 校验。
  - 新增 `run_attention_pipeline_window_major()`，内部执行：

```text
WindowMajor hidden
  -> QKV SME GEMM
  -> scalar RoPE + Q/K/V packed layout
  -> run_attention_core()
  -> O packed 转 WO input
  -> WO SME GEMM
```

  - 保留 `projection_pack_only_ms` 作为诊断计时；它不属于生产热路径，但用于继续和已有 bench 日志字段对齐。
- `src/model/attention_ops.cpp`：
  - 修正 `direct_rope_pack_from_fused_scalar()` 的校验顺序：多线程入口应验证 `scratch_by_thread`，再用 worker scratch 校验基础参数；否则生产 pipeline 传入空占位 scratch 会被错误拒绝。
- `bench/sme_attention_full_flow_bench.cpp`：
  - `post=scalar` 的 `run_sme_full_flow()` 改为构造 `AttentionPipelineSmeArgs` 和 `AttentionPipelineScratchView`，调用生产 `fuxi_nova::model::sme::run_attention_pipeline_window_major()`。
  - `post=sve` 仍保留原 bench 路径，避免破坏之前用于专项测试的 SVE RoPE 实验。
  - bench 日志字段保持不变，只做 production timing 到 bench timing 的映射。

设计意义：

- 到这一块为止，Stage10-C 默认路径中的 Attention 主体已经不再由 bench 自己组织，而是进入生产 `model_sme` 边界。
- 生产层现在已经具备一个接近最终模型调用形态的 Attention API：上层只需要传入 WindowMajor hidden、packed 权重、scratch 和常量，即可得到 WO output。
- 下一步应抽取完整 SwinBlock：把 `norm1 -> optional shift -> attention pipeline -> unshift -> residual1 -> norm2 -> FFN -> residual2` 组合成生产 `run_swin_block_window_major()`，这样 30 层 chain 就可以从 bench 主循环继续下沉。

本地验证：

```text
git diff --check
c++ -std=c++17 -Wall -Wextra -Wpedantic -Iinclude -c src/model/sme_model.cpp -o /private/tmp/fuxi_nova_sme_model_check.o
c++ -std=c++17 -Wall -Wextra -Wpedantic -DFUXI_NOVA_ENABLE_SME=1 -DFUXI_NOVA_ENABLE_SVE=0 -DFUXI_NOVA_USE_OPENMP=0 -DFUXI_NOVA_ENABLE_FAST_SILU=0 -DFUXI_NOVA_ENABLE_NUMA=0 -Iinclude -c bench/sme_attention_full_flow_bench.cpp -o /private/tmp/fuxi_nova_decoder_bench_sme_check.o
cmake --build build-phase1-local --target fuxi_nova_phase1_smoke fuxi_nova_smoke -j 8
cmake --build build-phase1-bench-local --target decoder_full_flow_bench -j 8
./build-phase1-local/fuxi_nova_phase1_smoke
./build-phase1-bench-local/decoder_full_flow_bench stage10c
```

结果：本地 `SME=OFF` 构建和 smoke 通过；bench 的 `FUXI_NOVA_ENABLE_SME=1` 语法编译检查通过。目标机下一轮重点看 `projection_ms/rope_pack/attention_wall/wo_projection` 是否与 v13 基本一致，以及最终 DIDA correctness 是否保持健康。

### 实现 Phase 1-B 第十三块：QK/softmax/PV attention core 迁入 `model_sme`

目标机验证第十二块后 correctness 正常。本次继续迁移 attention pipeline 的核心 SME 段，把每个 `(window, head)` slice 的 `QK -> softmax -> PV` 从 bench 私有实现迁入生产 `model_sme`。

代码变更：

- `include/fuxi_nova/model_sme.h`：
  - 新增 `SoftmaxDiagStats`，承载 softmax 诊断统计。
  - 新增 `AttentionCoreScratchView`，描述每个 worker 的 attention scratch：`q_packed`、`kt_rowmajor`、`kt_packed`、`v_packed`、`s`、`p`、`p_packed`、`softmax_scratch`。
  - 新增 `AttentionCoreSmeArgs`，描述 packed Q/K/V、packed O、shifted last-row mask 和窗口数。
  - 新增 `AttentionCoreSmeTimings` 和生产接口 `run_attention_core()`。
- `src/model/sme_model.cpp`：
  - 新增 attention core 参数校验与 scratch 校验。
  - 新增私有 `pack_a_2way()` / `pack_b_2way()`，用于 Q、K^T、P、V 的 SME packed 输入构造。
  - 新增 production softmax 实现，包括 nomask 和 shifted last-row structural-mask 两条路径。
  - 新增 production slice pipeline：

```text
packed Q/K/V
  -> prepare Q packed / K^T packed / V packed
  -> SME QK GEMM
  -> valid-token softmax
  -> P pack
  -> SME PV GEMM
  -> packed O
```

  - 新增 `run_attention_core()`，按 worker round-robin 分配 `windows * heads` 个 slice，并输出与 bench 原有格式对齐的 timing/diag。
- `bench/sme_attention_full_flow_bench.cpp`：
  - 删除 bench 本地 `prepare_attention_slice_inputs()` 和 `run_attention_slice_sme()`。
  - `run_attention_core_sme()` 改为构造 `AttentionCoreSmeArgs` 和 `AttentionCoreScratchView`，调用生产 `fuxi_nova::model::sme::run_attention_core()`。
  - bench 原有 `AttentionTimings` 和日志格式保持不变，仅做 production timing 到 bench timing 的映射。

设计意义：

- 到这一块为止，attention pipeline 的核心 `QK/softmax/PV` 已经进入生产层。bench 侧不再直接组织 per-slice SME attention 计算。
- attention 中剩余仍在 bench 组合的主要部分是：QKV projection、RoPE+pack、attention core、O->Wo input、Wo projection 的 pipeline 级 orchestration。下一步可以把这整段组合为生产 `run_attention_pipeline_window_major()`。
- softmax 仍保留当前已验证的 double-exp/reference 语义和 structural-mask 优化，不引入新的 fast exp 或 flash attention 变化。

关于目标机 44s 轻微变慢的判断：

- 当前迁移会增加生产接口参数校验、scratch 表校验，以及跨翻译单元调用边界。
- 更重要的是，迁入 `model_sme` 后编译器不一定能像 bench 单文件那样做常量传播和内联，可能导致固定 shape 热循环少量退化。
- 函数调用本身不应贡献秒级开销，目标机运行状态和指令布局/cache 行为变化也可能参与。现阶段可接受，后续生产稳定后可以用固定 shape 专门化或 runtime-check 开关回收。

本地验证：

```text
git diff --check
c++ -std=c++17 -Wall -Wextra -Wpedantic -Iinclude -c src/model/sme_model.cpp -o /private/tmp/fuxi_nova_sme_model_check.o
cmake --build build-phase1-local --target fuxi_nova_phase1_smoke fuxi_nova_smoke -j 8
cmake --build build-phase1-bench-local --target decoder_full_flow_bench -j 8
./build-phase1-local/fuxi_nova_phase1_smoke
./build-phase1-bench-local/decoder_full_flow_bench stage10c
```

结果：本地 `SME=OFF` 构建通过；`sme_model.cpp` 可在普通编译选项下独立编译；Stage10-C 仍能进入并在 SME disabled 边界退出。目标机需要重点验证 `attention_qk/softmax/p_pack/pv/wall/masked_slices` 与最终 correctness。

### 实现 Phase 1-B 第十二块：attention 非 SME ops 迁入生产代码

继续拆分 attention pipeline。考虑到完整 attention core 还包含 QK/softmax/PV 的 SME 计算和较多 profiling 统计，本次先迁移不依赖 SME intrinsic 的 attention ops，覆盖 Stage10-C 默认 `post=scalar` 会使用的 RoPE+pack 路径，以及 O packed 到 Wo input 的 layout。

代码变更：

- 新增 `include/fuxi_nova/attention_ops.h` 和 `src/model/attention_ops.cpp`：
  - 新增 `attention_fused_index()`、`attention_packed_index()`、`attention_rope_scratch_index()`，统一 attention 内部索引语义。
  - 新增 `PackedQkvView`、`RopePackScratchView`、`RopePackArgs`。
  - 新增 `direct_rope_pack_from_fused_scalar_range()` 和 `direct_rope_pack_from_fused_scalar()`，对应 Stage10-C 默认 scalar RoPE+pack 路径。
  - 新增 `build_shifted_last_row_mask()`、`is_last_latitude_window()`、`count_masked_windows()`、`count_nonzero_values()`。
  - 新增 `OutputPackedToWoInputArgs` 和 `output_packed_to_wo_input_bf16()`，对应 attention 输出到 Wo GEMM 输入的 layout 整理。
- `bench/sme_attention_full_flow_bench.cpp`：
  - bench 本地 `fused_index()`、`packed_index()`、`scratch_index()` 改为转调生产 attention index helper。
  - scalar `direct_rope_pack_from_fused_tiled()` 改为转调生产 `direct_rope_pack_from_fused_scalar_range()`。
  - `build_shifted_last_row_mask()`、`count_nonzero_mask()`、`is_last_latitude_window()`、`count_masked_windows()` 改为转调生产接口。
  - `run_output_packed_to_wo_input()` 改为转调生产 `output_packed_to_wo_input_bf16()`。
  - SVE RoPE bench 路径暂时保留在 bench 内；当前 Stage10-C 默认 `post=scalar` 不走这条路径。
- `CMakeLists.txt`：
  - 将 `src/model/attention_ops.cpp` 加入 `fuxi_nova_core`。

设计意义：

- attention pipeline 中的 layout/packing/mask 语义开始从 bench 迁入生产层。后续迁移 QK/softmax/PV SME core 时，可以复用同一套索引、mask 和 O-layout 实现。
- 本次没有把 SVE RoPE 或 SME attention core 一次性搬走，避免同时改变太多路径；目标机验证失败时更容易定位。
- 生产 `attention_ops` 不依赖 `-march=sme`，仍符合 SME 编译隔离原则。

本地验证：

```text
git diff --check
c++ -std=c++17 -Wall -Wextra -Wpedantic -Iinclude -c src/model/attention_ops.cpp -o /private/tmp/fuxi_nova_attention_ops_check.o
cmake --build build-phase1-local --target fuxi_nova_phase1_smoke fuxi_nova_smoke -j 8
cmake --build build-phase1-bench-local --target decoder_full_flow_bench -j 8
./build-phase1-local/fuxi_nova_phase1_smoke
./build-phase1-bench-local/decoder_full_flow_bench stage10c
```

结果：本地 `SME=OFF` 构建通过；Stage10-C 仍能进入并在 SME disabled 边界退出。目标机需要重点验证 `rope_pack`、`wo_input_layout`、奇数块 mask 统计和最终 correctness。

### 实现 Phase 1-B 第十一块：SwinBlock FFN SME 子路径迁入 `model_sme`

目标机确认 Stage10-C correctness 正常后，继续抽取 30-block chain。由于 attention 路径还包含 RoPE、softmax、mask 和多类 scratch，本次先迁移更独立的 FFN 子路径。

代码变更：

- `include/fuxi_nova/model_sme.h`：
  - 新增 `FfnSmeArgs` 和 `FfnSmeTimings`。
  - 新增生产接口 `run_ffn_token_flow()`，表示：

```text
input -> W1 SME GEMM
input -> W3 SME GEMM
W1 = SiLU(W1) * W3
W1 -> W2 SME GEMM -> output
```

- `src/model/sme_model.cpp`：
  - 新增 `validate_ffn_args()`。
  - 新增 `run_ffn_token_flow()` 实现，内部复用 `model_sme` 的 `gemm_4za_scratch_packed_b_range()` 边界。
  - FFN gate 阶段调用生产 `run_silu_gate_inplace_bf16()`，因此 fast-silu ablation 继续由 `fuxi_nova_core` 统一控制。
- `bench/sme_attention_full_flow_bench.cpp`：
  - `run_sme_ffn_token_flow()` 不再直接调用 `fuxi_nova::kernels::sme::gemm_4za_scratch_packed_b_range()`。
  - bench wrapper 改为构造 `fuxi_nova::model::sme::FfnSmeArgs` 并调用生产 `run_ffn_token_flow()`，然后把生产 timing 映射回 bench 原有 `FfnTimings`，保持日志格式不变。

设计意义：

- SwinBlock 的 FFN 已经从 bench 私有实现迁入 `model_sme`。这一步之后，block chain 中“norm/residual/layout/FFN”大部分都已经有生产归属。
- `model_sme` 仍然只暴露普通 C++ 指针接口，不把 SME intrinsic 暴露给 bench 或未来 `run_one_step()`。
- 后续抽取完整 `run_swin_block_window_major()` 时，FFN 不需要再从大 bench 复制，attention pipeline 会成为剩余最大块。

本地验证：

```text
git diff --check
c++ -std=c++17 -Wall -Wextra -Wpedantic -Iinclude -c src/model/sme_model.cpp -o /private/tmp/fuxi_nova_sme_model_check.o
c++ -std=c++17 -Wall -Wextra -Wpedantic -Iinclude -c src/model/block_ops.cpp -o /private/tmp/fuxi_nova_block_ops_check.o
cmake --build build-phase1-local --target fuxi_nova_phase1_smoke fuxi_nova_smoke -j 8
cmake --build build-phase1-bench-local --target decoder_full_flow_bench -j 8
./build-phase1-local/fuxi_nova_phase1_smoke
./build-phase1-bench-local/decoder_full_flow_bench stage10c
```

结果：本地 `SME=OFF` 构建通过；`sme_model.cpp` 可在普通编译选项下独立编译；Stage10-C 仍能进入并在 SME disabled 边界退出。目标机需要重点验证 `ffn_w1/ffn_w3/ffn_gate/ffn_w2/ffn_total` timing 与迁移前一致。

### 修复 Phase 1-B 第八块后 Stage10-A/C 动态 AdaLN 输出 buffer 未分配问题

目标机运行 Stage10-C 时报错：

```text
BlockAdalnModulationArgs contains null block buffer
```

原因：

- bench 侧在 Stage10-A/C 中构造 `adaln_modulation_ptrs` 时，直接保存了 `block_assets.modulation.data()`。
- 此时 `block_assets.modulation` 还是空 vector，`.data()` 返回空指针。
- 迁入生产 `generate_block_adaln_modulations_bf16()` 后新增了参数校验，因此这个原来隐含的 buffer 生命周期问题被显式暴露。

修复：

- 在 Stage10-A 和 Stage10-C 构造 `adaln_modulation_ptrs` 前，先对每个 block 执行：

```cpp
block_assets.modulation.resize(4 * kHidden);
```

- 然后再把 `block_assets.modulation.data()` 传给生产 `BlockAdalnModulationArgs`。

本地验证：

```text
git diff --check
cmake --build build-phase1-bench-local --target decoder_full_flow_bench -j 8
./build-phase1-bench-local/decoder_full_flow_bench stage10c
```

结果：本地 `SME=OFF` bench 构建通过；Stage10-C 仍能进入并在 SME disabled 边界退出。目标机需要重新同步并重跑 Stage10-C。

### 实现 Phase 1-B 第十块：SwinBlock 普通逐元素/归一化算子迁入生产代码

继续缩小 Stage10-C 大 bench 中的私有实现。本次抽取 SwinBlock 内部不依赖 SME 的普通 C++ 算子，包括 AdaLN RMSNorm 分支、残差门控和 FFN SwiGLU 门控。

代码变更：

- 新增 `include/fuxi_nova/block_ops.h` 和 `src/model/block_ops.cpp`：
  - 新增 `RmsNormScaleArgs` 和 `run_rmsnorm_scale_bf16()`。
  - 新增 `ResidualGateArgs` 和 `run_residual_gate_bf16()`。
  - 新增 `run_silu_gate_inplace_bf16()`，用于 FFN 中 `w1 = silu(w1) * w3` 的原位门控。
- `bench/sme_attention_full_flow_bench.cpp`：
  - `run_rmsnorm_scale()` 改为调用生产 `fuxi_nova::run_rmsnorm_scale_bf16()`。
  - `run_residual_gate()` 改为调用生产 `fuxi_nova::run_residual_gate_bf16()`。
  - `run_silu_gate_inplace()` 改为调用生产 `fuxi_nova::run_silu_gate_inplace_bf16()`。
  - bench 仍保留计时 wrapper 和 block 编排逻辑。
- `CMakeLists.txt`：
  - 将 `src/model/block_ops.cpp` 加入 `fuxi_nova_core`。

设计意义：

- 当前 SwinBlock chain 中，非 SME 的数值语义已经进一步集中到 `src/model`。后续抽取 block chain 时，生产 block 实现可以复用这些基础算子，而不是从 bench 复制普通 C++ 循环。
- `run_silu_gate_inplace_bf16()` 继续使用 `silu_selected()`，因此 fast-silu ablation 仍然是全工程统一开关，不会出现 bench 和生产路径 SiLU 不一致的问题。
- 这一步仍然不改变 attention/FFN GEMM 的 SME 边界，保持风险可控。

本地验证：

```text
git diff --check
c++ -std=c++17 -Wall -Wextra -Wpedantic -Iinclude -c src/model/block_ops.cpp -o /private/tmp/fuxi_nova_block_ops_check.o
cmake --build build-phase1-local --target fuxi_nova_phase1_smoke fuxi_nova_smoke -j 8
cmake --build build-phase1-bench-local --target decoder_full_flow_bench -j 8
./build-phase1-local/fuxi_nova_phase1_smoke
./build-phase1-bench-local/decoder_full_flow_bench stage10c
```

结果：本地 `SME=OFF` 构建通过；Phase1 smoke 正常；Stage10-C 仍能进入并在 SME disabled 边界退出。目标机需要观察 `norm1/norm2/residual1/residual2/ffn_gate` 相关计时是否与迁移前一致。

### 实现 Phase 1-B 第九块：WindowMajor layout adapter 迁入生产代码

继续把 Stage10-C 大 bench 中的全流程热路径拆到生产代码。本次优先抽取不依赖 SME 的 layout 操作，包括 `TokenMajor <-> WindowMajor` 转换和奇数 SwinBlock 使用的 `WindowMajor <-> ShiftedWindowMajor` 转换。

代码变更：

- 新增 `include/fuxi_nova/layout_ops.h` 和 `src/model/layout_ops.cpp`：
  - 新增 `hidden_token_major_to_window_major_bytes()` 和 `hidden_window_major_to_token_major_bytes()`，用于 full-flow skeleton 中 block chain 前后的 layout 边界。
  - 新增 BF16/F32 typed wrapper，生产代码可以直接表达 hidden tensor 的元素类型。
  - 新增 `hidden_window_major_to_shifted_window_major_bf16()` 和 `hidden_shifted_window_major_to_window_major_bf16()`，用于奇数 SwinBlock 的 cyclic shift/unshift。
  - 新增 `hidden_window_major_row_from_hw()`，统一 HW 坐标到 WindowMajor row 的索引语义。
- `bench/sme_attention_full_flow_bench.cpp`：
  - 删除 bench 本地 `window_major_row_from_hw()` 实现。
  - `run_token_major_to_window_major_adapter()`、`run_window_major_to_token_major_adapter()`、`run_window_major_to_shifted_window_major()`、`run_shifted_window_major_to_window_major()` 改为调用生产 `layout_ops`。
  - bench 的输出格式和计时项保持不变，因此 Stage7/8/10 日志可以继续横向比较。
- `CMakeLists.txt`：
  - 将 `src/model/layout_ops.cpp` 加入 `fuxi_nova_core`。

设计意义：

- `TokenMajor -> WindowMajor -> 30 SwinBlocks -> TokenMajor` 是当前 full-flow skeleton 的明确边界。本次迁移后，这个边界已经不再由 bench 私有实现定义，而是由生产 `src/model` 定义。
- layout 操作保持在普通 C++ 编译单元中，不依赖 SME intrinsic，符合“只有 SME kernel 源文件使用 `-march=sme`”的隔离原则。
- 这一步为后续抽取 `SwinBlock chain` 降低了风险：后续 block 生产接口可以直接假设输入输出都是 canonical WindowMajor，只在奇数块内部调用 shifted layout adapter。

本地验证：

```text
git diff --check
cmake --build build-phase1-local --target fuxi_nova_phase1_smoke fuxi_nova_smoke -j 8
cmake --build build-phase1-bench-local --target decoder_full_flow_bench -j 8
./build-phase1-local/fuxi_nova_phase1_smoke
./build-phase1-local/fuxi_nova_smoke
./build-phase1-bench-local/decoder_full_flow_bench stage10c
c++ -std=c++17 -Wall -Wextra -Wpedantic -Iinclude -c src/model/layout_ops.cpp -o /private/tmp/fuxi_nova_layout_ops_check.o
```

结果：本地 `SME=OFF` 构建通过；Phase1 smoke 仍输出完整 full-flow stage order；Stage10-C 仍能进入并在 SME disabled 边界退出。目标机需要用 Stage10-C 或 Stage7-A2 验证 `initial_token_to_window`、`final_window_to_token`、奇数块 `wm_shift_permutation/wm_unshift_permutation` 与迁移前保持一致。

### 实现 Phase 1-B 第八块：timestep/AdaLN/final AdaLN 迁入生产代码，并固定 full-flow skeleton

继续从 Stage10-C 大 bench 向生产代码抽取。本次把 timestep embed、block AdaLN modulation 和 final AdaLN+h0 residual 迁入 `src/model`，并在 `FuxiNovaModel` 层显式定义单步推理 full-flow stage 顺序。

代码变更：

- 新增 `include/fuxi_nova/conditioning.h` 和 `src/model/conditioning.cpp`：
  - 新增 `TimestepEmbedLayerWeights`、`TimestepEmbedWeights`、`TimestepEmbedWorkspace`。
  - 新增生产 `generate_timestep_embed()`，对应 Stage10-A/C 中的动态 timestep/hour/doy embed 生成。
  - 新增 `compute_silu_embed()` 和 `compute_adaln_modulation_bf16()`。
  - 新增 `BlockAdalnModulationArgs` 和 `generate_block_adaln_modulations_bf16()`，一次生成 30 个 block 的 AdaLN modulation。
  - 新增 `FinalAdalnResidualArgs` 和 `run_final_adaln_residual_bf16()`，完整执行 final AdaLN + h0 residual。
- `bench/sme_attention_full_flow_bench.cpp`：
  - timestep embed wrapper 改为调用生产 `fuxi_nova::generate_timestep_embed()`。
  - block AdaLN 生成改为调用生产 `fuxi_nova::generate_block_adaln_modulations_bf16()`。
  - final AdaLN wrapper 改为调用生产 `fuxi_nova::run_final_adaln_residual_bf16()`。
  - bench 仍保留权重加载、计时输出和 correctness/dump driver。
- `include/fuxi_nova/model.h` 和 `src/model/fuxi_nova_model.cpp`：
  - 新增 `FullFlowStage`、`full_flow_stage_order()` 和 `full_flow_stage_name()`。
  - 固定生产单步推理 skeleton 顺序：

```text
timestep_embed
block_adaln_modulation
dida_direct_patch_embed
const_embed
h0_plus_const
token_to_window
swin_blocks
window_to_token
final_adaln_residual
dida_direct_deconv
forcing_update
```

- `src/app/fuxi_nova_phase1_smoke.cpp`：
  - smoke 输出 `full_flow_stage_order=...`，用于显式确认生产 skeleton。
- `CMakeLists.txt`：
  - 将 `src/model/conditioning.cpp` 加入 `fuxi_nova_core`。

设计意义：

- Stage10-C 外围路径继续收敛到生产代码：目前已经迁入生产 stage 的部分包括 input patch/const embed、timestep/AdaLN/final AdaLN、output deconv，以及基础 thread team。
- `run_one_step()` 仍不伪装执行完整模型，因为 30 个 SwinBlock chain、权重/工作区装配和正式 runtime 还没有全部从 bench 迁出；但 full-flow skeleton 已经在 model 层固定，后续生产串接不会再依赖口头约定。
- timestep MLP 内部 SiLU 继续使用 reference SiLU，保持与 PyTorch dump 对齐；FFN/其他路径的 fast-silu ablation 仍由 `silu_selected()` 控制。

本地验证：

```text
git diff --check
cmake --build build-phase1-local --target fuxi_nova_phase1_smoke fuxi_nova_smoke -j 8
cmake --build build-phase1-bench-local --target decoder_full_flow_bench -j 8
./build-phase1-local/fuxi_nova_phase1_smoke
./build-phase1-local/fuxi_nova_smoke
./build-phase1-bench-local/decoder_full_flow_bench stage10c
c++ -std=c++17 -Wall -Wextra -Wpedantic -Iinclude -c src/model/conditioning.cpp -o /private/tmp/fuxi_nova_conditioning_check.o
```

结果：本地 `SME=OFF` 构建通过；Phase1 smoke 输出完整 full-flow stage order；Stage10-C 仍能正常进入并在 SME disabled 边界退出。目标机需要重点验证 `stage10c_timestep_embed`、`stage10c_block_adaln_modulation`、`stage10c_final_*` 的耗时和最终 correctness 是否保持不变。

### 实现 Phase 1-B 第七块：完整 deconv stage 迁入生产代码

本次不再拆小步，直接把 Stage10-A/Stage10-C 使用的完整 deconv 路径迁入生产代码。生产侧现在覆盖：

```text
完整 Fuxi85 deconv:
hidden -> SME GEMM -> scatter/col2im -> Fuxi85 OutputNCHW

Stage10-C DIDA-direct deconv:
hidden -> SME GEMM(selected channels) -> scatter/col2im -> unnormalize -> DIDA70
```

代码变更：

- `include/fuxi_nova/static_config.h`：
  - 新增 deconv 固定常量：`kUpperChannels=65`、`kLowerChannels=20`、`kDeconvKernel=12`、`kDeconvPad=1`、`kDeconvStride=9`。
- 新增 `include/fuxi_nova/deconv.h` 和 `src/model/deconv.cpp`：
  - 新增 `DeconvHeadScatterArgs`、`scatter_deconv_head_range()`、`scatter_deconv_head()`。
  - 新增 `DeconvDidaScatterArgs`、`scatter_deconv_subset_to_dida_range()`、`scatter_deconv_subset_to_dida()`。
  - DIDA-direct scatter 内部完成 Fuxi85 mean/std unnormalize，并对 DIDA q 通道应用 `0.001` 输出缩放，因此不需要物化完整 Fuxi85 output。
- `include/fuxi_nova/model_sme.h` 和 `src/model/sme_model.cpp`：
  - 新增 `DeconvSmeTimings`、`DeconvHeadSmeArgs`、`DeconvDidaSmeArgs`。
  - 新增 `run_deconv_head_to_fuxi()`，完整执行普通 deconv head 的 `SME GEMM + scatter/col2im`。
  - 新增 `run_deconv_subset_to_dida()`，完整执行 Stage10-C DIDA-direct selected deconv 的 `SME GEMM + scatter/unnormalize`。
- `bench/sme_attention_full_flow_bench.cpp`：
  - 删除 bench 本地 `scatter_deconv_head()` 和 `scatter_deconv_subset_to_dida()` 实现。
  - `run_stage10_deconv_head()` 改为调用生产 `fuxi_nova::model::sme::run_deconv_head_to_fuxi()`。
  - `run_stage10c_deconv_subset_to_dida()` 改为调用生产 `fuxi_nova::model::sme::run_deconv_subset_to_dida()`。
- `CMakeLists.txt`：
  - 将 `src/model/deconv.cpp` 加入 `fuxi_nova_core`。

设计意义：

- 到这一块为止，Stage10-C 外围的输入 patch/const embed 和输出 deconv 都已经有生产 stage。bench 中剩余的大块主要是 timestep/AdaLN、30 block chain、最终 AdaLN 和 correctness/dump/profile glue。
- DIDA-direct deconv 是 Stage10-C 去掉 Fuxi85 输出大张量的关键之一。现在这部分语义已经从 bench 迁入 `src/model`，后续正式生产 full-flow 可以直接复用，不需要重新实现输出侧通道选择、unnormalize 和 DIDA q 缩放。
- scatter/col2im 没有放进 `model_sme.cpp`，而是放进普通 `deconv.cpp`，因为它本身不依赖 SME；`model_sme` 只负责把 SME GEMM 与 scatter stage 组合起来。

本地验证：

```text
git diff --check
cmake --build build-phase1-local --target fuxi_nova_phase1_smoke fuxi_nova_smoke -j 8
cmake --build build-phase1-bench-local --target decoder_full_flow_bench -j 8
./build-phase1-local/fuxi_nova_phase1_smoke
./build-phase1-local/fuxi_nova_smoke
./build-phase1-bench-local/decoder_full_flow_bench stage10c
c++ -std=c++17 -Wall -Wextra -Wpedantic -Iinclude -c src/model/sme_model.cpp -o /private/tmp/fuxi_nova_sme_model_check.o
```

结果：本地 `SME=OFF` 构建通过；Stage10-C 仍能正常进入并在 SME disabled 边界退出；`sme_model.cpp` 可按普通 C++ 编译成 object。目标机需要重点验证 `stage10a_deconv_*`、`stage10c_deconv_*` 的耗时和最终 correctness 是否保持不变。

### 实现 Phase 1-B 第六块：通用 NCHW conv/const embed stage 迁入生产代码

继续加速从 Stage10-C 大 bench 向生产代码抽取。本次把通用 `NCHW f32 -> patch im2col -> SME GEMM -> bias -> LayerNorm` 路径迁入生产 `patch_embed/model_sme`，覆盖 Stage10-A 的 patch/const embed 和 Stage10-C 的 const embed 路径。

代码变更：

- `include/fuxi_nova/patch_embed.h` 和 `src/model/patch_embed.cpp`：
  - 新增 `patch_im2col_raw_k_for_channels()` 和 `validate_patch_im2col_shape_for_channels()`。
  - 新增 `build_patch_im2col_from_nchw_bf16_range()` 和单线程便利入口 `build_patch_im2col_from_nchw_bf16()`。
  - 该路径不携带 DIDA/forcing/reset 语义，只做普通连续 NCHW f32 输入的 patch im2col。
- `include/fuxi_nova/model_sme.h` 和 `src/model/sme_model.cpp`：
  - 新增 `ConvEmbedSmeArgs`。
  - 新增 `run_conv_embed_from_nchw()`，生产侧完整执行：`NCHW f32 -> im2col -> SME GEMM -> BF16 bias -> LayerNorm`。
  - 继续复用 `PatchEmbedSmeTimings` 的四段计时字段，使 bench 输出格式不变。
- `bench/sme_attention_full_flow_bench.cpp`：
  - 删除 bench 本地 `build_patch_im2col_bf16()`。
  - `run_stage10_conv_embed()` 改为调用生产 `fuxi_nova::model::sme::run_conv_embed_from_nchw()`。

设计意义：

- Stage10-C 的输入侧现在形成两个生产 stage：
  - DIDA-direct patch embed：`run_patch_embed_from_dida_direct()`。
  - 通用 NCHW conv/const embed：`run_conv_embed_from_nchw()`。
- bench 中 Stage10 的 patch/const embed 不再各自维护 im2col/GEMM/bias/LN 细节，bench 更接近 profile driver，而不是实际生产实现本体。
- 这一步为后续抽取 deconv stage、block chain stage 打基础：生产代码已经有通用 im2col producer、persistent `ThreadTeam` 和 `model_sme` GEMM stage 边界。

本地验证：

```text
git diff --check
cmake --build build-phase1-local --target fuxi_nova_phase1_smoke fuxi_nova_smoke -j 8
cmake --build build-phase1-bench-local --target decoder_full_flow_bench -j 8
./build-phase1-local/fuxi_nova_phase1_smoke
./build-phase1-local/fuxi_nova_smoke
./build-phase1-bench-local/decoder_full_flow_bench stage10c
c++ -std=c++17 -Wall -Wextra -Wpedantic -Iinclude -c src/model/sme_model.cpp -o /private/tmp/fuxi_nova_sme_model_check.o
```

结果：本地 `SME=OFF` 构建通过；Stage10-C 仍能正常进入并在 SME disabled 边界退出；`sme_model.cpp` 可按普通 C++ 编译成 object。

### 实现 Phase 1-B 第五块：生产 ThreadTeam 与 Stage10-C patch stage 接入

本次做了一步更完整的生产化抽取：把 Stage10-C bench 中已验证的 persistent worker 调度器迁入 `fuxi_nova_core`，并让 Stage10-C 的 DIDA-direct patch embed 路径直接调用生产 `model_sme` stage。

代码变更：

- 新增 `include/fuxi_nova/thread_team.h` 和 `src/thread_team.cpp`：
  - 定义生产侧 `fuxi_nova::ThreadTeam`。
  - 调度语义沿用 Stage10-C bench 已验证的 persistent worker：构造时创建固定线程，每次 `run()`/`run_indexed()` 只广播任务，避免算子内部反复创建线程。
  - `run(work_items, fn)` 按连续 `[begin,end)` 区间切分；`run_indexed(work_items, fn)` 额外传入 `tid`，用于选择每线程 scratch。
- `CMakeLists.txt`：
  - 将 `src/thread_team.cpp` 加入 `fuxi_nova_core`。
  - `fuxi_nova_core` 现在公开链接 `Threads::Threads`，因为生产 core 已经包含 `std::thread` 实现。
- `bench/sme_attention_full_flow_bench.cpp`：
  - 移除本地 `ThreadTeam` 类定义，改为 `using ThreadTeam = fuxi_nova::ThreadTeam`。
  - 移除 Stage10-C bench 内部遗留的 DIDA-direct patch im2col helper，避免 bench 和 production 继续维护两套输入语义。
  - `run_stage10c_direct_patch_embed()` 改为调用生产 `fuxi_nova::model::sme::run_patch_embed_from_dida_direct()`。
- `include/fuxi_nova/model_sme.h` 和 `src/model/sme_model.cpp`：
  - 新增 `PatchEmbedSmeTimings`，保留 `im2col/gemm/bias/layernorm` 四段计时。
  - 新增完整 stage 入口 `run_patch_embed_from_dida_direct()`，接收生产 `ThreadTeam` 和每线程 scratch table。

设计意义：

- 现在 Stage10-C patch 路径已经不是“bench 自己拼 helper”，而是通过生产 stage 完成：`DIDA70/forcing -> patch im2col -> SME GEMM -> bias -> LayerNorm`。
- 这一步同时解决了生产代码缺少 persistent worker 的问题。后续把 attention、FFN、deconv 等模块从 bench 提取到 `src/model` 时，可以复用同一个 `ThreadTeam` 接口，而不是每个模块重复实现线程池。
- patch stage 仍保留细分计时，所以目标机验证时仍可和旧 Stage10-C log 对齐，观察是否存在性能回退。

本地验证：

```text
git diff --check
cmake --build build-phase1-local --target fuxi_nova_phase1_smoke fuxi_nova_smoke -j 8
cmake --build build-phase1-bench-local --target decoder_full_flow_bench -j 8
./build-phase1-local/fuxi_nova_phase1_smoke
./build-phase1-local/fuxi_nova_smoke
./build-phase1-bench-local/decoder_full_flow_bench stage10c
c++ -std=c++17 -Wall -Wextra -Wpedantic -Iinclude -c src/model/sme_model.cpp -o /private/tmp/fuxi_nova_sme_model_check.o
```

结果：本地 `SME=OFF` 构建通过；Stage10-C 仍能正常进入并在 SME disabled 边界退出；`sme_model.cpp` 仍可按普通 C++ 编译成 object。目标机需用 `FUXI_NOVA_ENABLE_SME=ON` 验证新生产 patch stage 的数值和性能。

### 实现 Phase 1-B 第四块：新增生产侧 `model_sme` 边界

继续把 Stage10-C bench 中已经验证的 SME 路径向生产代码迁移。本次没有把 SME intrinsic 直接放入 `fuxi_nova_core`，而是新增单独的生产 SME model 层，形成三层边界：

```text
fuxi_nova_core       普通 C++ 语义层，不依赖 SME
fuxi_nova_model_sme  生产 model 的 SME 调用边界，不含 intrinsic
fuxi_nova_sme_kernels  真正含 SME intrinsic 的 kernel 层，单独使用 -march=sme
```

代码变更：

- 新增 `include/fuxi_nova/model_sme.h`：
  - 暴露 `fuxi_nova::model::sme::gemm_4za_scratch_packed_b_range()`，作为生产侧调用 SME GEMM 的统一边界。
  - 新增 `PatchEmbedSmeArgs` 和 `run_patch_embed_from_dida_direct_range()`，描述完整 patch embed range：`DIDA70/forcing -> patch im2col -> SME GEMM -> bias -> LayerNorm`。
  - 头文件只包含普通 C++ 指针和 view 类型，不包含 SME intrinsic，也不要求调用方使用 `-march=sme`。
- 新增 `src/model/sme_model.cpp`：
  - 实现生产侧 SME GEMM range wrapper，并在进入 kernel 前做基础 shape/range/null pointer 校验。
  - 实现 DIDA-direct patch embed 的生产 range 入口；调用方仍负责线程调度。
- `CMakeLists.txt`：
  - 在 `FUXI_NOVA_ENABLE_SME=ON` 时新增静态库 `fuxi_nova_model_sme`。
  - `fuxi_nova_model_sme` 链接 `fuxi_nova_core` 和 `fuxi_nova_sme_kernels`，但自身不添加 `FUXI_NOVA_SME_MARCH`。
  - benchmark 目标在 SME 打开时链接 `fuxi_nova_model_sme`。
- `bench/sme_attention_full_flow_bench.cpp`：
  - Stage10 系列通用 `run_stage10_sme_gemm()` 改为调用 `fuxi_nova::model::sme::gemm_4za_scratch_packed_b_range()`，不再直接穿透到 kernel 层。

设计意义：

- 这是从“大 bench 成功实现”走向“生产实现”的关键边界拆分。未来完整模型中的 GEMM 不应该散落调用 `kernels::sme`，而应通过 `model::sme` 或更高层 stage API 进入 SME backend。
- 该设计保留了之前解决过的编译/性能经验：`-march=sme` 仍只限制在真正含 intrinsic 的 `fuxi_nova_sme_kernels` 源文件；普通生产逻辑不受 SME 编译选项污染。
- `run_patch_embed_from_dida_direct_range()` 目前先作为生产 stage API 提供，bench 仍保留分段计时路径。后续将 Stage10-C 提取为规范生产代码时，可以直接复用该 range stage。

本地验证：

```text
git diff --check
cmake --build build-phase1-local --target fuxi_nova_phase1_smoke fuxi_nova_smoke -j 8
cmake --build build-phase1-bench-local --target decoder_full_flow_bench -j 8
./build-phase1-local/fuxi_nova_phase1_smoke
./build-phase1-local/fuxi_nova_smoke
./build-phase1-bench-local/decoder_full_flow_bench stage10c
c++ -std=c++17 -Wall -Wextra -Wpedantic -Iinclude -c src/model/sme_model.cpp -o /private/tmp/fuxi_nova_sme_model_check.o
```

结果：本地 `SME=OFF` 构建通过；Stage10-C 仍能正常进入并在 SME disabled 边界退出；`sme_model.cpp` 可用普通 C++ 编译成 object，说明 `model_sme` 层没有直接引入 SME intrinsic 编译要求。目标机仍需用 `FUXI_NOVA_ENABLE_SME=ON` 验证完整链接和运行。

### 实现 Phase 1-B 第三块：Stage10-C patch epilogue 迁入生产代码

继续推进 Stage10-C hot path 的生产化抽取：在第二块已经迁出 DIDA-direct patch im2col 的基础上，本次把 patch GEMM 后面的 BF16 bias add 和 LayerNorm 后处理从 bench 迁到 `src/model`。

代码变更：

- `include/fuxi_nova/patch_embed.h`：
  - 新增 `add_bias_bf16_range()`，处理 `[row_begin, row_end)` 行范围内的 BF16 bias add。
  - 新增 `layernorm_bf16_range()`，处理 `[row_begin, row_end)` 行范围内的 BF16 LayerNorm。
- `src/model/patch_embed.cpp`：
  - 实现上述两个 range API，并加入基础 shape/range/null pointer 校验。
  - LayerNorm 继续保留当前 Stage10-C 与 FuxiCpp 手写实现一致的方差口径：分母使用 `cols - 1`，避免重新引入 `sqrt(1536/1535)` 级别的系统性偏差。
- `bench/sme_attention_full_flow_bench.cpp`：
  - 原 `add_bias_bf16()` 和 `layernorm_bf16()` timing wrapper 保留，但内部改为调用生产 range API。
  - bench 仍负责 `ThreadTeam` 分发和计时；生产函数不创建线程。

设计意义：

- 当前 patch embed 已经形成较清晰的生产边界：`DIDA70/forcing -> patch im2col -> SME GEMM -> bias -> LayerNorm` 中，除 SME GEMM 调度外，其余输入 producer 与 epilogue 语义已经由 `src/model` 维护。
- SME GEMM 暂时不迁入普通 `fuxi_nova_core`，因为 SME intrinsic/编译选项必须隔离在 SME kernel 源文件和专用库中，避免再次出现 `-march=sme` 污染普通 C++ 源文件导致的编译器/运行时性能问题。

本地验证：

```text
git diff --check
cmake --build build-phase1-local --target fuxi_nova_phase1_smoke fuxi_nova_smoke -j 8
./build-phase1-local/fuxi_nova_phase1_smoke
./build-phase1-local/fuxi_nova_smoke
cmake --build build-phase1-bench-local --target decoder_full_flow_bench -j 8
./build-phase1-bench-local/decoder_full_flow_bench stage10c
```

结果：本地 `SME=OFF` 构建通过；Phase1 smoke 和 Stage1 smoke 通过；Stage10-C bench 能正常进入并在 SME disabled 边界退出。

### 实现 Phase 1-B 第二块：Stage10-C DIDA-direct patch im2col 迁入生产代码

继续推进 Phase 1-B：把 Stage10-C 输入侧 patch im2col producer 从 `bench/sme_attention_full_flow_bench.cpp` 迁到 `src/model`，使 bench 开始调用生产 patch producer，而不是在 bench 内部维护一份独立逻辑。

代码变更：

- `include/fuxi_nova/dtype.h`：
  - 新增 `f32_to_bf16()` 和 `bf16_to_f32()`，采用与原 bench 一致的 round-to-nearest-even BF16 转换逻辑。
- 新增 `include/fuxi_nova/patch_embed.h` 和 `src/model/patch_embed.cpp`：
  - 定义 `PatchIm2ColShape`、`patch_im2col_raw_k()`、`validate_patch_im2col_shape()`。
  - 实现 `build_patch_im2col_from_dida_direct_bf16_range()`，由调用方负责并行调度 token range。
  - 实现单线程便利入口 `build_patch_im2col_from_dida_direct_bf16()`，主要用于后续小规模 smoke/reference。
- `bench/sme_attention_full_flow_bench.cpp`：
  - 保留原 `build_patch_im2col_from_dida_direct_bf16()` timing wrapper 和 `ThreadTeam` 调度。
  - wrapper 内部改为调用生产 `fuxi_nova::build_patch_im2col_from_dida_direct_bf16_range()`。
  - 这样 Stage10-C 目标机性能路径仍使用原 persistent worker 分发 token range，但 im2col 语义已经由生产代码提供。
- `CMakeLists.txt`：
  - 将 `src/model/patch_embed.cpp` 加入 `fuxi_nova_core`。

设计意义：

- 这是 Phase1-B 中第一段真正从 Stage10-C bench 迁出的 hot-path producer。当前没有触碰 SME GEMM、LayerNorm、30-block chain，因此风险集中在 patch im2col 语义。
- range API 是刻意设计的：生产 runtime 后续可以接自己的 `ThreadTeam`，bench 也能继续使用已有 `ThreadTeam`，避免每次 im2col 临时创建线程造成性能扰动。
- 生产 `patch_embed` 直接使用 `ChannelMapping` 和 `ModelBufferViews`，因此 `DIDA70/forcing -> normalized/reset Fuxi85 patch row` 的语义现在已经由 `src/model` 统一维护。

本地验证：

```text
cmake --build build-phase1-local --target fuxi_nova_phase1_smoke fuxi_nova_smoke -j 8
./build-phase1-local/fuxi_nova_phase1_smoke
cmake --build build-phase1-bench-local --target decoder_full_flow_bench -j 8
./build-phase1-bench-local/decoder_full_flow_bench stage10c
git diff --check
```

结果：Phase1 smoke 通过；`decoder_full_flow_bench stage10c` 在本地 `SME=OFF` 下仍能正常进入 Stage10-C 并在 SME disabled 边界退出。

### 实现 Phase 1-B 第一块：生产化 Fuxi/DIDA 通道映射与 DIDA-direct 输入语义

本次推进 Phase 1-B 的第一块：先把 Stage10-C 中最容易散落魔法数的通道映射和 DIDA/forcing 输入语义抽到生产代码中，暂不一次性搬迁 30-block SME 热路径。

代码变更：

- 新增 `include/fuxi_nova/channel_mapping.h` 和 `src/model/channel_mapping.cpp`：
  - 集中定义当前 PyTorch/FuxiCpp/FuxiNova 共用的 Fuxi85 逻辑通道顺序。
  - 明确 `Fuxi85[68]=sst`、`Fuxi85[83]=tcw`、`Fuxi85[84]=tp`、`Fuxi85[69]=ws10m`、`Fuxi85[71]=u10m`、`Fuxi85[72]=v10m`。
  - 集中维护 `Fuxi85 -> DIDA70` 和 `DIDA70 -> Fuxi85` 映射表。
  - 提供 `is_fuxi_q_channel()`、`is_dida_q_channel()`、`is_fuxi_zero_channel()`、`fuxi_channel_name()`、`dida_channel_name()`。
- 新增 `include/fuxi_nova/dida_io.h` 和 `src/model/dida_io.cpp`：
  - 定义 `ModelBufferViews`，承载 `mean85/std85/channel_mask85`。
  - 实现 `dida_direct_normalized_reset_value()`，对应 bench 中的 `stage10c_normalized_reset_input_value()`，但不依赖 bench 的 `ThreadTeam` 或 `std::vector`。
  - 实现 `materialize_reset_fuxi85_for_debug()`，用于 Phase1-B 对拍和调试。生产热路径长期仍应避免物化完整 Fuxi85 大张量。
- `src/model/fuxi_nova_model.cpp`：
  - `update_forcing_from_fuxi85_output()` 改为使用 `ChannelMapping::kFuxiSst/kFuxiTcw`，不再硬编码 `68/83`。
- `bench/sme_attention_full_flow_bench.cpp`：
  - Stage10-B/C 的通道常量和映射表改为复用生产 `ChannelMapping`，避免 bench 与 production mapping 漂移。
- `src/app/fuxi_nova_phase1_smoke.cpp`：
  - smoke 输出 `fuxi_sst_channel=68 name=sst` 和 `fuxi_tcw_channel=83 name=tcw`，用于显式确认通道顺序。

语义说明：

- `68/83` 对应的是当前原始 Fuxi85 逻辑通道顺序，也就是 checkpoint 中 patch/deconv 权重仍然采用的通道顺序；它们不是 DIDA70 顺序。
- Stage10-C 虽然不物化完整 Fuxi85 输入/输出，但输入 patch im2col 和输出 selected deconv 仍按 Fuxi85 逻辑顺序解释权重，因此这套 mapping 仍是当前生产路径的一部分。
- 如果后续做离线权重通道重排并彻底消除 Fuxi85 顺序，这些常量应只保留在权重转换脚本和 manifest 中，热路径改为新的直接通道契约。

本地验证：

```text
cmake --build build-phase1-local --target fuxi_nova_phase1_smoke fuxi_nova_smoke -j 8
./build-phase1-local/fuxi_nova_phase1_smoke
cmake -S . -B build-phase1-bench-local -DFUXI_NOVA_BUILD_SMOKE=OFF -DFUXI_NOVA_BUILD_BENCH=ON -DFUXI_NOVA_ENABLE_SME=OFF -DFUXI_NOVA_ENABLE_SVE=OFF
cmake --build build-phase1-bench-local --target decoder_full_flow_bench -j 8
./build-phase1-bench-local/decoder_full_flow_bench stage10c
git diff --check
```

结果：Phase1 smoke 通过，`decoder_full_flow_bench stage10c` 在本地 `SME=OFF` 下能正常进入 Stage10-C 并在 SME disabled 边界退出，说明 bench 引用生产 mapping 后仍可编译。

### 实现 Phase 1-A 生产骨架：可变 ForcingState 和只读 Stage10-C oracle 契约

新增 Phase 1-A 生产代码骨架，用于从 Stage10-C 大型 bench 逐步迁移到规范 `src/model` 实现，而不是把 bench 文件直接硬搬到生产目录。

代码变更：

- 新增 `include/fuxi_nova/model.h`：
  - 定义 `F32NchwView` / `ConstF32NchwView`，作为固定 9km NCHW f32 tensor 的非 owning view。
  - 定义 `ForcingState`，明确 forcing 是可变状态，不是 `const` 输入。
  - 定义 `Timestamp`、`ModelAssets`、`RunOptions`、`RunSummary` 和 `FuxiNovaModel` 生产接口。
  - `RunOptions` 默认记录只读 Stage10-C oracle 路径：`dump/stage10_c/nova_dida_output_f32_DidaNCHW_1x70x1801x3600.bin`。
- 新增 `src/model/fuxi_nova_model.cpp`：
  - 实现生产接口的 shape validation、初始化检查和 Phase 1 `validate_only` 路径。
  - 实现 `update_forcing_from_fuxi85_output()`，按 FuxiCpp/Python 语义只在 `rollout_tcw=true` 时用 `Fuxi85::tcw` 覆盖 forcing state；`sst` 默认不覆盖。
  - 暂不通过 `include bench` 或 `system()` 伪装生产路径。Stage10-C 热路径后续应按 stage 函数逐步迁入 `src/model`。
- 新增 `src/app/fuxi_nova_phase1_smoke.cpp`：
  - 提供 `fuxi_nova_phase1_smoke`，用于验证生产接口、mutable forcing 契约和 oracle 路径配置能编译运行。
- `CMakeLists.txt`：
  - 将 `src/model/fuxi_nova_model.cpp` 加入 `fuxi_nova_core`。
  - 新增 smoke target `fuxi_nova_phase1_smoke`。

关键语义修正：

- 复查 FuxiCpp/Python forcing 逻辑后确认：`forcing_var={sst,tcw}`，`rollout={false,true}`。每步 `generate_input()` 都会把当前 forcing 的 `sst/tcw` 写入 Fuxi85 输入；`degenerate_output()` 后只会用模型输出的 `tcw` 更新 forcing，供下一步推理使用。
- 因此生产接口中 `forcing` 不能是 `const`。Stage10-C 当前只输出 DIDA70，不包含 Fuxi85 `tcw`，所以它足够作为单步 DIDA70 correctness oracle，但未来多步 rollout 生产路径必须额外保留或计算 `Fuxi85::tcw`。
- 目标机保留的 `dump/stage10_c/nova_dida_output_f32_DidaNCHW_1x70x1801x3600.bin` 后续应作为只读 oracle 使用，生产测试默认不得覆盖 `dump/stage10_c` 下的该基准文件。

### 修正生产架构文档中的 forcing、oracle 与 Phase 1 拆分设计

更新 `docs/09_production_architecture_plan.md`：

- `FuxiNovaModel::run_one_step()` 示例接口改为接收 `ForcingState& forcing`。
- 补充 forcing rollout 语义：`sst` 默认不随模型输出更新，`tcw` 会被每一步输出覆盖并传递到下一步。
- 补充 Stage10-C DIDA70 输出的边界：单步 correctness 足够，但多步 production 需要额外处理 `Fuxi85::tcw`。
- 补充目标机 Stage10-C dump 文件作为只读 oracle 的约定，避免后续生产对拍误覆盖基准 dump。
- 将 Phase 1 拆成 Phase 1-A 和 Phase 1-B：1-A 建立生产接口和 smoke target；1-B 再把 Stage10-C 热路径按 stage 函数迁入 `src/model`。

### 新增 Stage10-C 后的阶段总结与生产架构设计文档

新增 `docs/09_production_architecture_plan.md`，用于在 Stage10-C DIDA-direct 全流程 correctness 闭环之后，整理 FuxiNova 相比 FuxiCpp 的实现亮点，并规划从 bench 实现提取规范生产代码的路线。

文档主要结论：

- FuxiNova 当前最重要的价值是全局数据流重构：以 `HiddenWindowMajor [128,625,1536]` 作为 block 内 canonical layout，去掉 FuxiCpp 中由 oneDNN/module 边界引入的大量隐式 reorder/copy。
- Stage10-C 已经验证 DIDA-direct full flow：不再物化 Fuxi85 输入/输出大张量，直接从 DIDA70/forcing 进入 patch embed，并从 selected deconv channels 直接生成 DIDA70 输出。
- Stage10-C 目标机结果 `stage10c_dida_direct_full_wall=41675.039ms`，最终 DIDA70 输出 `rmse/ref_std=0.013389%`，无 NaN/Inf。该结果已超过 FuxiCpp Stage1 的 `45.137s`，但仍慢于 FuxiCpp Stage17A/B 的约 `38.1s/38.3s`。
- 当前差距主要不在 attention。Nova attention 约 `700ms/block`，与 FuxiCpp Stage17 接近；Nova FFN 约 `567~593ms/block`，明显慢于 FuxiCpp Stage17 1p MLP 的约 `254~255ms/block`。后续优化应优先看 FFN、HBM workspace、packing 和 memory traffic。
- 生产实现建议分层为 runtime、model、weights、kernels、app，不再把全部逻辑堆在单个 bench 文件里；Stage10-C bench 应保留为 regression oracle。
- MPI 应作为 runtime 层能力接入，参考 FuxiCpp `scripts-shy/run-bf16.sh` 的 rankfile 和 `src/main.cpp` 的 barrier/NUMA detection。生产版应支持 `FUXI_NOVA_ENABLE_MPI=OFF/ON`，并保持非 MPI 1p 路径可用。
- HBM 设计采用 static slot + lifetime alias 起步，预留 `PrefetchEngine`。KUPL `kupl_memcpy_async`/queue/event 只作为后续 backend；在 microbench 证明 SDMA async copy/compute overlap 之前，不把动态 HBM 预取作为默认优化。

设计意义：

- 该文档把“实现已经闭环”之后的工作重心从继续扩展 bench，转到生产代码提取、MPI/HBM runtime 设计和真实瓶颈优化。
- 明确短期路线是 correctness-preserving extraction，长期路线是基于 1p/16p production profiler 做 FFN/HBM/packing/producer-consumer fusion，而不是继续孤立优化 attention microbench。

## 2026-05-18

### 实现 Stage 10-C：移除 Fuxi85 输入/输出大张量的 DIDA-direct full flow

新增 Stage 10-C，用于把 Stage10-A decoder core 与 Stage10-B outer wrapper 合并成单步端到端路径，同时去掉显式 `DIDA70 -> Fuxi85 -> DIDA70` 的两次全量通道转换。

Stage 10-C 数据流：

```text
raw DIDA70 [1,70,1801,3600] + forcing [2,1801,3600]
  -> direct normalized/reset patch im2col
  -> patch/const embed
  -> dynamic timestep embed + 30 block AdaLN modulation
  -> 30 Swin blocks
  -> final AdaLN + h0
  -> selected deconv channels
  -> direct DIDA70 unnormalize/q-scale output
```

关键决策：

- 输入侧不再物化 `[85,1801,3600]` Fuxi input buffer。Stage10-C 在 patch im2col 时按 Fuxi channel index 即时生成值，保留原始语义：DIDA 通道重排、q `*1e3`、forcing `sst/tcw`、`ws10m` 派生、`tp log1p/clamp`、normalize、channel mask、zeroid reset。
- 输出侧不再物化完整 `[85,1801,3600]` `pred_output`。upper deconv 只生成 Fuxi channel `0..64`，lower deconv 只生成 local channel `{0,1,2,6,7}`，直接 scatter/unnormalize 到 DIDA70。
- 去掉 `output[68]=sst` 写回。当前单步最终输出是 DIDA70，不包含 `sst`；进入模型的 `sst` 仍来自 forcing。未来若单次调用内做多步 rollout，需要单独设计下一步 `sst` 来源。
- 当前没有做离线权重重排，仍使用原始 Fuxi85 顺序的 patch/deconv 权重。这样 Stage10-C 首先验证“消除大张量 glue”本身的语义；权重重排可以作为 production 清理项。
- Stage10-C 增加 DIDA channel coverage 运行时检查，确保 selected upper/lower deconv 通道恰好覆盖 70 个 DIDA 输出通道且无重复。

通道差异记录：

```text
DIDA70:
  0-4     u10m,v10m,t2m,msl,d2m
  5-17    z50,z100,z150,z200,z250,z300,z400,z500,z600,z700,z850,z925,z1000
  18-30   q50,q100,q150,q200,q250,q300,q400,q500,q600,q700,q850,q925,q1000
  31-43   u50,u100,u150,u200,u250,u300,u400,u500,u600,u700,u850,u925,u1000
  44-56   v50,v100,v150,v200,v250,v300,v400,v500,v600,v700,v850,v925,v1000
  57-69   t50,t100,t150,t200,t250,t300,t400,t500,t600,t700,t850,t925,t1000

Fuxi85:
  0-12    z50,z100,z150,z200,z250,z300,z400,z500,z600,z700,z850,z925,z1000
  13-25   t50,t100,t150,t200,t250,t300,t400,t500,t600,t700,t850,t925,t1000
  26-38   u50,u100,u150,u200,u250,u300,u400,u500,u600,u700,u850,u925,u1000
  39-51   v50,v100,v150,v200,v250,v300,v400,v500,v600,v700,v850,v925,v1000
  52-64   q50,q100,q150,q200,q250,q300,q400,q500,q600,q700,q850,q925,q1000
  65-84   msl,t2m,d2m,sst,ws10m,ws100m,u10m,v10m,u100m,v100m,lcc,mcc,hcc,tcc,ssr,ssrd,fdir,ttr,tcw,tp
```

Fuxi85 额外 15 个通道来源：

```text
sst     forcing_data[0]
ws10m   sqrt(u10m^2 + v10m^2)
ws100m  zeroid -> 0
u100m   zeroid -> 0
v100m   zeroid -> 0
lcc     zeroid -> 0
mcc     zeroid -> 0
hcc     zeroid -> 0
tcc     zeroid -> 0
ssr     zeroid -> 0
ssrd    zeroid -> 0
fdir    zeroid -> 0
ttr     zeroid -> 0
tcw     forcing_data[1]
tp      zeroid -> 0，保留 log/exp 规则作为原始语义兼容
```

代码变更：

- `bench/sme_attention_full_flow_bench.cpp`：
  - 新增 `stage10c` / `stage10-c` / `dida_direct_full` mode。
  - 新增 DIDA-direct patch im2col、deconv subset packing、selected deconv scatter/unnormalize 到 DIDA70 的实现。
  - 新增 `stage10c_*` timing 和 `stage10c_dynamic_embed/h0/h_start/final_h/dida_output_vs_py` 正确性检查。
- `scripts/run_stage10c.sh`：
  - 新增目标机 Stage10-C 运行入口。
- `tools/upload_stage10_c_assets.sh`：
  - 新增 Stage10-C 资产检查/上传入口。默认只打印所需远端路径，避免重复上传大文件；设置 `FUXI_NOVA_UPLOAD_REUSED_ASSETS=1` 时复用 Stage10-B/Stage10-A 上传逻辑。
- `docs/08_benchmark_guide.md`：
  - 新增 Stage10-C 的数据流、通道映射、运行方式和判读规则。

验证：

- 本地 `SME=OFF` 构建通过：`cmake --build build-stage10-local --target decoder_full_flow_bench -j 8`。
- 本地强制 `FUXI_NOVA_ENABLE_SME=1` 语法编译通过，用于覆盖本机无法真正运行的 SME 分支。
- 本地 `SME=OFF` smoke 通过：`./build-stage10-local/decoder_full_flow_bench stage10c` 能进入 Stage10-C mode 并在 SME disabled 边界正常退出。

### 分析 Stage 10-C v1：DIDA-direct 全流程正确性闭环

已读取 `logs_nova/stage10-c/v1.log`。Stage10-C 在目标机上完成 DIDA-direct full flow：

```text
stage10c_patch_direct_embed_total   1310.426 ms
stage10c_const_embed_total            42.431 ms
stage10c_timestep_embed_total          3.745 ms
stage10c_block_adaln_modulation_total 21.554 ms
stage10c_30block_chain_wall        39806.204 ms
stage10c_final_adaln_residual_total   25.233 ms
stage10c_deconv_dida_total           447.858 ms
stage10c_dida_direct_full_wall     41675.039 ms
nonfinite h_start/final_h/dida_output = 0/0/0
```

正确性：

```text
stage10c_dynamic_embed_vs_py  rmse/ref_std=0.000049%
stage10c_h0_vs_py             rmse/ref_std=0.323119%
stage10c_h_start_vs_py        rmse/ref_std=0.350523%
stage10c_final_h_vs_py        rmse/ref_std=2.099361%
stage10c_dida_output_vs_py    rmse/ref_std=0.013389%
```

结论：

- Stage10-C 判定健康。最终 DIDA70 输出没有 NaN/Inf，`rmse/ref_std=0.013389%`，说明去掉显式 Fuxi85 输入/输出大张量后，端到端输出仍与 PyTorch reference 对齐。
- Stage10-C full wall `41.675s`，略快于 Stage10-A decoder core `42.115s`。主要收益来自输出侧只算 DIDA70 所需 deconv 通道，deconv 从 Stage10-A 的 `478.206ms` 降到 Stage10-C 的 `447.858ms`，同时 Stage10-B 的 `709.519ms` outer wrapper 不再作为独立大张量 glue 出现。
- 与 FuxiCpp 当前较好 1p 结果相比，Stage10-C 仍慢于 Stage17A/B 的约 `38.1s/38.3s`，但已经明显优于 FuxiCpp Stage1 的 `45.137s`，并接近 Stage14v3c 的 `39.771s`。差距主要在 SwinBlock 内部：Nova 的 attention 约 `700ms/block` 与 FuxiCpp 接近，但 Nova FFN 约 `567-593ms/block`，明显慢于 FuxiCpp HBM/fast路径的约 `253-260ms/block`。

代码补充：

- `bench/sme_attention_full_flow_bench.cpp`：
  - Stage10-C 新增可选最终 DIDA70 dump。命令行第 20 个参数为 dump path，`none/off/0` 表示关闭。
  - dump 格式为 `float32 DidaNCHW [1,70,1801,3600]`，同时写出 `.meta.json`；dump 写文件不计入 hot wall。
- `scripts/run_stage10c.sh`：
  - 新增 `FUXI_NOVA_DUMP_DIDA_OUTPUT`，默认 `none`。可设置为 `.bin` 路径用于画热力图。
- `docs/08_benchmark_guide.md`：
  - 补充 Stage10-C DIDA output dump 用法和文件格式。

### 调整 Stage 10-A：timestep embed 进入工程路径

根据新的工程边界要求，Stage 10-A 不再把 `embed [1,1536]` 视为只能从 PyTorch dump 读取的固定输入。默认路径改为在 Nova C++ 中动态生成：

```text
hour/doy/step scalar
  -> sincos_embedding(frequency=32)
  -> TimestepEmbed MLP: Linear(32,1536) + SiLU + Linear(1536,1536)
  -> embed = step_embed + hour_embed + doy_embed
  -> 生成 30 个 block AdaLN modulation
```

关键决策：

- `embed_source=dynamic` 成为 Stage10-A 默认路径；`embed_source=dump` 仅作为旧 dump 对拍/诊断 fallback。
- `hour/doy/step` 作为运行参数传入，默认对应当前测试输入时间 `2024-09-12 00:00`：`hour=0`、`doy=256/365`、`step=0`。
- `TimestepEmbed` 使用 f32 权重和 reference SiLU，以对齐 PyTorch `model.float()` 路径。
- 由于 `embed` 动态变化，30 个 block 的 AdaLN modulation 也必须算作每步推理的一部分。Stage10-A 现在把 `stage10a_timestep_embed_total` 和 `stage10a_block_adaln_modulation_total` 纳入 hot iteration wall，不再把 block modulation 当作完全静态预处理。

代码变更：

- `tools/export_attn_weights.py`：
  - `--include embed` 现在同时导出 `step_embed/hour_embed/doy_embed` 的 `mlp.0/mlp.2` 权重和 bias。
- `bench/sme_attention_full_flow_bench.cpp`：
  - 新增 C++ 版 `sincos_embedding`、`TimestepEmbed` MLP 和 `embed` 求和逻辑。
  - Stage10-A 新增参数：`embed_source hour doy step`。
  - 正确性检查新增 `stage10a_dynamic_embed_vs_py`，用于对比 C++ 动态 embed 与 PyTorch dumped embed。
  - block AdaLN modulation 改为每个 measured/warmup iteration 内生成，并计入 `stage10a_decoder_core_full_wall`。
  - Stage10-B 新增 `sst_mode=fix|skip`，用于验证单步 DIDA70 输出不依赖 `sst` 写回。
- `scripts/run_stage10a.sh`：
  - 新增 `FUXI_NOVA_EMBED_SOURCE`、`FUXI_NOVA_HOUR`、`FUXI_NOVA_DOY`、`FUXI_NOVA_STEP`。
- `tools/upload_stage10_a_assets.sh`：
  - 补充动态 timestep 权重上传说明和上传逻辑。

后续 Stage 10-C 语义说明：

- 如果下一版把 Fuxi85 中间通道 layout 消掉，`sst` 输出写回可以去掉。当前 DIDA70 输出不包含 `sst`，且 `Forcing.rollout` 中 `sst` 不回写，所以单步推理的最终 DIDA 输出不依赖 `output[68]=sst`。
- 需要保留的原则是：进入模型前的 `sst` 仍必须来自 forcing/static input，不能让模型预测值污染下一步输入。
- 若未来实现单次调用内多步 rollout，则必须重新设计 `sst` 的跨步输入来源；不能简单删除所有语义上的 sst 保护。

### 实现 Stage 10-B：原始 70/85 channel 外层包装 bench

新增 Stage 10-B，用于验证 Python 原始外层包装语义：

```text
DIDA raw input [1,70,1801,3600] + forcing [2,1801,3600]
  -> generate_input: DIDA70 -> Fuxi85, q*1e3, forcing(sst/tcw), ws10m=sqrt(u10m^2+v10m^2)
  -> normalize: tp log1p/clamp, (x-mean)/std
  -> reset_input: channel_mask 清零 + zeroid 清零
  -> compare Stage9-A decoder_input_reset

Stage9-B pred_output [1,85,1801,3600]
  -> sst fix: output[68] = decoder_input_reset[68]
  -> unnormalize: output*std+mean, tp expm1
  -> degenerate_output: Fuxi85 -> DIDA70, q/1e3
  -> compare Stage10-B PyTorch final DIDA output
```

边界说明：

- Stage 10-B 是 outer-wrapper bench，不重复运行 42s 的 decoder core。
- decoder core 的正确性和性能由 Stage 10-A 覆盖；Stage 10-B 通过 Stage9-A/Stage9-B 边界 dump 把外层输入/输出逻辑单独测清楚。
- 这为后续 Stage 10-C 的“静态通道重排消除 70/85 全量拷贝”提供原始语义基准。

代码变更：

- `bench/sme_attention_full_flow_bench.cpp`：
  - 新增 `stage10b` / `stage10-b` / `outer_wrapper` mode。
  - 内置 Fuxi 85 与 DIDA 70 的原始通道映射、q 通道缩放、forcing 写入、ws10m 派生、tp log/exp、zeroid reset 和 sst fix。
  - 输出 `stage10b_generate_input_70_to_85`、`stage10b_normalize`、`stage10b_reset_input`、`stage10b_pred_output_boundary_copy`、`stage10b_sst_fix`、`stage10b_unnormalize`、`stage10b_degenerate_output_85_to_70` 等分段计时。
- `fuxi_py/model.py` / `fuxi_py/main.py`：
  - 新增 `FUXI_NOVA_DUMP=stage10b` selector。
  - 只 dump 最终 `700_dida_output_f32_DidaNCHW_1x70x1801x3600.bin`，不 dump 每层中间结果。
- `tools/export_model_buffers.py`：
  - 将 `mean/std/const/channel_mask.nc` 导出为 Stage10-B C++ 可直接读取的二进制。
  - `channel_mask` 使用 `uint8` 保存，避免 f32 化成约 2.2GB。
- `scripts/generate_stage10b_py_dump.sh`：
  - 本地生成 Stage10-B 最小 PyTorch reference dump。
- `scripts/run_stage10b.sh`：
  - 目标机运行 Stage10-B outer wrapper bench。
- `tools/upload_stage10_b_assets.sh`：
  - 上传 Stage10-B 最小资产。默认对大静态资产和 final dump 使用 `rsync --ignore-existing`，避免重复上传。

### 分析 Stage 10-A v1：decoder core 端到端链路健康

已读取 `logs_nova/stage10-a/v1.log`。关键结果：

```text
stage10a_patch_embed_total          1225.363 ms
stage10a_const_embed_total            41.974 ms
stage10a_h0_plus_const                 7.917 ms
stage10a_initial_token_to_window       4.445 ms
stage10a_30block_chain_wall        40327.536 ms
stage10a_final_window_to_token         4.177 ms
stage10a_final_adaln_residual_total   24.841 ms
stage10a_deconv_total                478.206 ms
stage10a_decoder_core_full_wall    42115.468 ms
nonfinite h_start/final_h/pred_output = 0/0/0
```

正确性：

```text
stage10a_h0_vs_py                         rmse/ref_std = 0.323119%
stage10a_h_start_vs_py                    rmse/ref_std = 0.350523%
stage10a_final_h_vs_py                    rmse/ref_std = 2.101458%
stage10a_pred_output_workspace_f32_vs_py  rmse/ref_std = 1.086520%
stage10a_pred_output_bf16_vs_py           rmse/ref_std = 1.100002%
```

判断：

- Stage 10-A 判定健康。没有 NaN/Inf，`pred_output_bf16` 对 PyTorch 的 `rmse/ref_std≈1.10%` 与此前 30-block 误差累计经验一致。
- 主要耗时仍是 30-block backbone，约 `40.33s / 42.12s = 95.8%`。
- patch embed 约 `1.23s`，deconv 约 `0.48s`，外层 wrapper 即使是全量拷贝，也预计不是当前 1p 主瓶颈。
- Stage 10-B 的目标不是再次证明 decoder core，而是量化 70/85 channel glue、normalize/reset、sst fix、unnormalize、DIDA restore 的开销，并为后续静态重排版做 correctness baseline。

### 实现 Stage 10-A：decoder core full-flow bench

新增 Stage 10-A，用于把此前已经分别验证的 Stage 9-A、Stage 8-D、Stage 9-B 串成 decoder core 端到端链路。

Stage 10-A 数据流：

```text
normalized/reset decoder input [1,1,85,1801,3600]
const [1,6,1801,3600]
  -> GEMM-based patch_embed + const_embed
  -> h_start [80000,1536] TokenMajor
  -> TokenMajor -> WindowMajor
  -> 30-block Nova WindowMajor Swin backbone
  -> WindowMajor -> TokenMajor
  -> final AdaLN + h0 residual
  -> split upper/lower GEMM-based SmoothDeconv
  -> pred_output [1,85,1801,3600]
```

边界说明：

- Stage 10-A 只覆盖 decoder core。
- 不覆盖外层 70/85 channel glue、forcing 拼接、sst 修正、unnormalize、restore output 和文件格式转换。
- 这些外层逐元素/拷贝逻辑留到 Stage 10-B。

代码变更：

- `bench/sme_attention_full_flow_bench.cpp`：
  - 新增 `stage10a` / `stage10-a` / `decoder_full` mode。
  - 合入 Stage 9-A 的 GEMM-based patch/const embed helper。
  - 合入 Stage 9-B 的 split upper/lower deconv helper。
  - 复用 Stage 8-D 的 WindowMajor 30-block backbone、Nova AdaLN modulation 和 final AdaLN residual 逻辑。
  - 输出端到端 timing、block0/block1/block29 profiling、h0/h_start/final_h/pred_output correctness。
- `CMakeLists.txt`：
  - 新增 `decoder_full_flow_bench` target，源码仍指向 `bench/sme_attention_full_flow_bench.cpp`。
- `scripts/run_stage10a.sh`：
  - 新增目标机一键编译运行脚本。
- `tools/upload_stage10_a_assets.sh`：
  - 新增 Stage 10-A 资产入口。默认不上传，只打印所需远端路径；设置 `FUXI_NOVA_UPLOAD_REUSED_ASSETS=1` 时调用 Stage9-A、Stage9-B、Stage8-D 上传脚本。
- `docs/08_benchmark_guide.md`：
  - 新增 Stage 10-A 的资产复用、运行方式、输出指标和判读规则。

资产策略：

- Stage 10-A 默认复用现有资产，不重新生成 `.bin`：
  - `dump/stage9_a/py_ref/latest` 提供 input/const/h0/h_start。
  - `dump/stage9_b/py_ref/latest` 提供 final_h/pred_output reference。
  - `dump/stage8_d/py_ref/latest` 提供 `embed`，用于生成 block AdaLN 和 final AdaLN modulation。
  - `weights/` 和 `weights_f32/` 提供已有权重。
- 前提是这些 dump 来自同一 checkpoint、同一输入和同一时间条件。若后续出现 reference 不一致，再生成一体化 `stage10a` dump。

本地验证：

```text
bash -n scripts/run_stage10a.sh tools/upload_stage10_a_assets.sh
git diff --check -- bench/sme_attention_full_flow_bench.cpp CMakeLists.txt scripts/run_stage10a.sh tools/upload_stage10_a_assets.sh
cmake -S fuxi_nova -B fuxi_nova/build-stage10-local -DFUXI_NOVA_BUILD_BENCH=ON -DFUXI_NOVA_ENABLE_SME=OFF
cmake --build fuxi_nova/build-stage10-local --target decoder_full_flow_bench
./build-stage10-local/decoder_full_flow_bench stage10a dump/missing_a dump/missing_b dump/missing_e . 1 0 1 64 scalar check
```

本地 `SME=OFF` smoke 已验证 `stage10a` 会在加载大资产前退出；真实性能和正确性需要目标机 `FUXI_NOVA_ENABLE_SME=ON` 运行。

### 分析 Stage 9-C v1：fused deconv 正确但性能退化，暂不采用

已读取 `logs_nova/stage9-b/v1.log` 和 `logs_nova/stage9-c/v1.log`。

关键结果：

```text
Stage 9-B split upper/lower:
  upper_gemm      = 305.980 ms
  lower_gemm      =  89.634 ms
  gemm_total      = 395.614 ms
  scatter_total   = 139.709 ms
  total           = 535.323 ms
  checksum        = 18685.971583
  rmse/ref_std    = 0.190997% workspace f32, 0.255542% bf16 output

Stage 9-C fused:
  fused_gemm      = 495.215 ms
  fused_scatter   = 144.539 ms
  total           = 639.754 ms
  checksum        = 18685.971583
  rmse/ref_std    = 0.190997% workspace f32, 0.255542% bf16 output
```

判断：

- Stage 9-C 与 Stage 9-B checksum 和误差完全一致，说明 upper/lower 权重按 output channel 拼接的语义正确。
- Stage 9-C 比 Stage 9-B 慢约 `104.4ms`，主要来自 GEMM：`495.2ms` vs `395.6ms`。
- scatter/col2im 基本持平：`144.5ms` vs `139.7ms`，不是主要退化来源。
- 当前 SME GEMM kernel 的 B 访问模式是 `b_packed[kk * n + 2*j]`。当 `n` 从 `9360/2880` 合并成 `12240` 后，K 循环内访问 B 的 stride 变大，可能恶化 cache/TLB/prefetch 行为；这抵消了“少 pack 一次 A”的收益。

结论：

- 当前生产路径先保留 Stage 9-B upper/lower split。
- 但 `65+20` 这个切分只是模型变量分组，不是合理的性能分块。后续如果优化 deconv GEMM，应做 N-block sweep，例如按 output channel 或 `out_channel*kernel_area` 切成更规则的块，寻找 B stride、A repack、调度开销之间的平衡。
- 更长期的方向是改 SME GEMM 的 B packing/layout，让 kernel 以较小 `n_block` stride 访问 B，同时在一次 A pack 后处理多个 N-block；这比直接把 upper/lower 粗暴拼成一个大 N 更合理。

### 实现 Stage 9-C：upper/lower SmoothDeconv fused GEMM

新增 Stage 9-C，用于验证 pred deconv head 的 upper/lower 两个 SmoothDeconv 是否应该合并为一次 GEMM。

设计：

```text
Stage 9-B:
  final_h x W_upper -> [80000,65*12*12] -> scatter channels [0,65)
  final_h x W_lower -> [80000,20*12*12] -> scatter channels [65,85)

Stage 9-C:
  W_fused = concat(W_upper,W_lower,out_channel)
  b_fused = concat(b_upper,b_lower)
  final_h x W_fused -> [80000,85*12*12] -> one scatter over channels [0,85)
```

代码变更：

- `bench/conv_deconv_flow_bench.cpp`：
  - 新增 `stage9c` / `stage9-c` / `deconv-fused` mode。
  - 新增 `pack_fused_deconv_weight_for_sme()`，在 Nova 端动态把已有 upper/lower 权重按 output channel 拼成 fused packed-B。
  - 新增 `fuse_deconv_bias()`，bias 按 `[upper, lower]` 拼接。
  - Stage 9-C 默认复用 `dump/stage9_b/py_ref/latest`。
- `scripts/run_stage9c.sh`：
  - 新增 Stage 9-C 运行脚本，默认日志目录 `logs_nova/stage9-c`。
- `tools/upload_stage9_c_assets.sh`：
  - 新增显式上传入口，实际委托给 `upload_stage9_b_assets.sh`，因为 Stage 9-C 和 Stage 9-B 资产完全相同。
- `docs/08_benchmark_guide.md`：
  - 新增 Stage 9-C 的实现说明、预期收益和运行命令。

关键判断：

- Stage 9-C 不改变数学语义，因为 upper/lower channel 之间没有交叉累加。
- 预期收益不是减少 FLOPs，而是减少一次 `final_h` A-side scratch packing、一次 GEMM 调度和一次同步。
- 如果 deconv 总耗时主要由 scatter 和大 output DDR 写入决定，Stage 9-C 对总时间的收益会小于 GEMM 部分收益。
- 当前先动态融合权重，不新增静态权重资产；如果目标机结果证明收益稳定，后续可导出 fused packed-B 权重，减少 init/static pack 时间。

目标机推荐运行：

```text
tools/upload_stage9_c_assets.sh
scripts/run_stage9c.sh
```

### 实现 Stage 9-A/9-B：GEMM-based conv/deconv bench

新增 Stage 9 bench，用于把 Transformer 前后的 patch/const embed 和 pred deconv head 接入 Nova 的 SME GEMM 路径。

代码变更：

- `bench/conv_deconv_flow_bench.cpp`：
  - 新增 `stage9a` 模式，读取 PyTorch dump 的 normalized/reset decoder input、const、h0、h_start，执行 GEMM-based patch embed 与 const embed。
  - 新增 `stage9b` 模式，读取 final_h 和 pred output reference，执行 upper/lower SmoothDeconv GEMM + col2im scatter。
  - 两个模式都复用 `fuxi_nova::kernels::sme::gemm_4za_scratch_packed_b_range`，因此目标机需要 `FUXI_NOVA_ENABLE_SME=ON`。
- `CMakeLists.txt`：
  - 新增 `conv_deconv_flow_bench` target。
- `fuxi_py/model.py`：
  - `FUXI_NOVA_DUMP=stage9a` 导出 Stage 9-A 最小 dump。
  - `FUXI_NOVA_DUMP=stage9b` 导出 Stage 9-B 最小 dump。
- `tools/export_attn_weights.py`：
  - 新增 `--include embed deconv`，用于导出 patch embed、const embed 和 pred deconv 权重。
- `scripts/run_stage9a.sh` / `scripts/run_stage9b.sh`：
  - 新增目标机一键编译运行脚本。
- `tools/upload_stage9_a_assets.sh` / `tools/upload_stage9_b_assets.sh`：
  - 新增最小资产上传脚本；dump 每次刷新，权重默认 `rsync --ignore-existing`。
- `docs/08_benchmark_guide.md`：
  - 新增 Stage 9-A/9-B 的 dump、权重导出、上传、运行方法和伪代码。

Stage 9-A 实现口径：

```text
input_reset [1,1,85,1801,3600]
  -> im2col [80000,6885], K pad to 6886
  -> SME GEMM x patch_weight [6886,1536]
  -> bias bf16
  -> LayerNorm with unbiased variance
  -> h0 [80000,1536]

const [1,6,1801,3600]
  -> im2col [80000,486]
  -> SME GEMM x const_weight [486,1536]
  -> bias bf16
  -> LayerNorm with unbiased variance
  -> const_embed [80000,1536]

h_start = bf16(h0 + const_embed)
```

Stage 9-B 实现口径：

```text
final_h [80000,1536]
  -> upper GEMM [80000,65*12*12]
  -> lower GEMM [80000,20*12*12]
  -> scatter:
       oh = ih*9 - 1 + kh
       ow = iw*9 - 1 + kw
       keep only 0 <= oh < 1801 and 0 <= ow < 3600
  -> pred_output [85,1801,3600]
```

关键边界决策：

- Patch Conv2d 严格对齐 PyTorch/FuxiCpp 的 `kernel=9,stride=9,padding=0`。`H=1801` 时最后一行不参与 patch embed，这是原模型语义。
- SmoothDeconv 严格对齐 PyTorch `ConvTranspose2d(kernel=12,stride=9,padding=1,output_padding=1)` 后再 crop 到 `1801x3600`。Nova scatter 直接写最终尺寸，避免物化 `1802x3602`。
- LayerNorm 继续使用此前踩坑后确认的 unbiased variance，即除以 `hidden-1`，与 PyTorch `torch.var` 默认行为一致。

本地验证：

```text
python3 -m py_compile fuxi_py/model.py fuxi_nova/tools/export_attn_weights.py
bash -n scripts/run_stage9a.sh scripts/run_stage9b.sh tools/upload_stage9_a_assets.sh tools/upload_stage9_b_assets.sh
cmake -S fuxi_nova -B fuxi_nova/build-stage9-local -DFUXI_NOVA_BUILD_BENCH=ON -DFUXI_NOVA_ENABLE_SME=OFF
cmake --build fuxi_nova/build-stage9-local --target conv_deconv_flow_bench
```

本地 `SME=OFF` smoke 已验证 `stage9a/stage9b` 会在加载大资产前退出；真实性能和正确性仍需要在目标机 `FUXI_NOVA_ENABLE_SME=ON` 下运行。

目标机推荐运行：

```text
tools/upload_stage9_a_assets.sh
scripts/run_stage9a.sh

tools/upload_stage9_b_assets.sh
scripts/run_stage9b.sh
```

### 分析 Stage 8-D v1：完整 Transformer hidden 闭环正确性通过，误差为正常链式累计

已读取 `logs_nova/stage8-d/v1.log`。Stage 8-D 完成如下闭环：

```text
block0 TokenMajor dump
  -> WindowMajor 30-block Nova backbone
  -> WindowMajor-to-TokenMajor
  -> final AdaLN + h0 residual
  -> final_h vs PyTorch final_h
```

关键结果：

```text
stage7a_30block_chain_wall        = 40713.066 ms
stage8d_window_to_token_final     =     4.236 ms
stage8d_final_adaln_residual_total=    37.813 ms
stage8d_backbone_plus_final_wall  = 40755.115 ms

stage8d_final_h_vs_py:
  rmse/ref_std = 1.559305%
  mean_abs     = 0.006964
  rmse         = 0.013114
  p99_abs      = 0.048989
  max_abs      = 2.206306
  nonfinite    = 0
```

判断：

- Stage 8-D 没有 NaN/Inf，完整 hidden 闭环数值稳定。
- final_h 误差相比单 block / 两 block 明显放大，但符合 30 层 bf16/SME 链式累计预期。
- Stage 8-C1 已验证“PyTorch block29 output + final AdaLN + h0”单独路径的 bf16 误差只有 `rmse/ref_std=0.065114%`，因此 Stage 8-D 的 `1.559305%` 主要来自 30-block backbone 的累计误差，而不是 final AdaLN 语义错误。
- Stage 8-B/Stage 7 的 block29 输出误差约 `rmse/ref_std=0.941%`，经过 final LayerNorm/AdaLN 后变成 final_h 的 `1.559%`，属于可解释的误差传播。
- `max_rel` 和大比例 `bad_rel` 不适合作为主判断依据，因为 final_h reference 中存在大量接近 0 的元素；应优先看 `rmse/ref_std`、`mean_abs`、`p99_abs` 和 `nonfinite`。

性能结论：

- 30-block backbone 是绝对主耗时，约 `40.7s`。
- final layout adapter + final AdaLN 总计约 `42ms`，相对于 backbone 基本可以忽略。
- Stage 8-D 说明当前 Nova Transformer hidden 主干已经可以作为后续接入卷积/反卷积的基础实现。

### 优化 Stage 8-C1/8-D 资产上传脚本

优化 `tools/upload_stage8_c1_assets.sh` 和 `tools/upload_stage8_d_assets.sh`，减少目标机 SSH 连接延迟对资产上传的影响。

关键变化：

- 不再对每个文件分别执行 `ssh mkdir` 和 `rsync`。
- 每次上传只执行一次远端 `mkdir -p`。
- dump 文件使用一次 `rsync --files-from` 批量上传，仍然每次刷新。
- 权重文件使用一次 `rsync --files-from` 批量上传。
- 权重默认加 `--ignore-existing`，远端已存在的权重不会重复上传。
- 新增 `FUXI_NOVA_FORCE_WEIGHT_UPLOAD=1`，用于本地重新导出权重后强制刷新远端权重。

设计意义：

- 日常重新生成 Stage 8-C1/8-D dump 时，只需要上传变动的边界 dump，不会反复传输完整 block 权重。
- 在目标机连接响应很慢时，脚本耗时主要由真实数据传输决定，而不是由大量短连接握手决定。

### 实现 Stage 8-D：30-block WindowMajor backbone 接入 final AdaLN + h0 residual

新增 Stage 8-D，用于把 Stage 8-B 的 30-block WindowMajor backbone 与 Stage 8-C1 的 final AdaLN residual 接成完整 Transformer hidden 闭环。

Stage 8-D 数据流：

```text
PyTorch block0 input [80000,1536] TokenMajor
  -> offline TokenMajor -> WindowMajor adapter
Nova WindowMajor block0..block29 with Nova-generated block AdaLN
  -> WindowMajor -> TokenMajor final boundary conversion
  -> final AdaLN + h0 residual
  -> final_h [80000,1536] TokenMajor
  -> compare PyTorch final_h
```

关键决策：

- Stage 8-D 使用最小 dump，不再读取 30 个 block 的逐层 output reference。
- 正确性主指标变成 `stage8d_final_h_vs_py`。
- `stage7a_block_summary` 在 Stage 8-D 中仍输出每块 wall/attention/ffn/softmax profiling，但误差字段为 `NA`。
- Stage 8-D 强制 `modulation_source=nova_adaln`，因为最小 dump 不包含每层 PyTorch modulation reference。
- final AdaLN 采用 FuxiCpp-like bf16 production 口径：
  - LayerNorm mean/variance 使用 fp32/double 统计；
  - norm 输出写回 bf16；
  - final affine 写回 bf16；
  - `+ h0` residual 继续写回 bf16。

Python dump 变更：

- `fuxi_py/model.py`：
  - `NovaDumpManager.wants_final()` 支持 `stage8d` / `stage8-d`。
  - 新增 `wants_stage8d()`。
  - `FUXI_NOVA_DUMP=stage8d` 只额外导出 block0 input，不触发全量 block dump。

Stage 8-D 最小 dump 集合：

```text
020_embed_f32_Embed_1x1536.bin
030_h0_f32_HiddenTokenMajor_80000x1536.bin
200_block00_block_input_f32_BlockTokenMajor_80000x1536.bin
500_final_h_f32_HiddenTokenMajor_80000x1536.bin
```

Benchmark 变更：

- `bench/sme_attention_full_flow_bench.cpp`：
  - 新增 `stage8d` / `stage8-d` mode。
  - 新增 `WindowMajor -> TokenMajor` adapter。
  - 新增 final AdaLN bf16 production 函数：

```text
compute_final_modulation_bf16()
run_final_adaln_residual_bf16()
```

  - 输出新增：

```text
stage8d_window_to_token_final
stage8d_final_silu_embed
stage8d_final_modulation
stage8d_final_layernorm_affine_residual
stage8d_final_adaln_residual_total
stage8d_backbone_plus_final_wall
stage8d_final_h_vs_py
```

新增脚本：

```text
scripts/run_stage8d.sh
tools/upload_stage8_d_assets.sh
```

`upload_stage8_d_assets.sh` 默认只上传 Stage 8-D 最小资产：

- dump：block0 input、embed、h0、final_h、manifest 和对应 meta。
- weights：30 个 block 的 attention/FFN/norm/AdaLN bf16 权重，以及 final AdaLN bf16 权重。
- 不上传 per-block output reference。

默认运行：

```bash
cd ~/shy/fuxi_nova
source kp.sourceme
scripts/run_stage8d.sh
```

等价命令：

```bash
scripts/compile.sh block_dump_flow_bench
numactl --physcpubind=0-35 --localalloc \
  ./build-stage5-block/block_dump_flow_bench \
  stage8d dump/stage8_d/py_ref/latest . 1 0 36 64 scalar check nova
```

本地验证：

```text
PYTHONPYCACHEPREFIX=/private/tmp/fuxi_pycache python3 -m py_compile fuxi_py/model.py
bash -n fuxi_nova/scripts/run_stage8d.sh fuxi_nova/tools/upload_stage8_d_assets.sh
c++ -std=c++17 ... -fsyntax-only fuxi_nova/bench/sme_attention_full_flow_bench.cpp
cmake -S fuxi_nova -B fuxi_nova/build-stage8d-local ...
cmake --build fuxi_nova/build-stage8d-local --target block_dump_flow_bench -j 8
git -C fuxi_nova diff --check
```

验证结果：

- Python dump 语法检查通过。
- shell 语法检查通过。
- 本地非 SME C++ 语法检查通过。
- 本地非 SME `block_dump_flow_bench` 构建通过。
- `diff --check` 通过。

### 规划 Stage 9：conv/deconv 第一版采用 GEMM-based 路径

Stage 9 要把 Transformer 前后的 patch embed、const embed 和 final deconv 接入 Nova。

建议第一版采用 GEMM-based conv/deconv，而不是 default/direct conv。

原因：

- FuxiCpp 当前 `Conv2d` 已经是 im2col + GEMM，`SmoothDeconv` 是 GEMM + col2im/scatter。Nova 先沿用这个语义路径，正确性风险最低。
- GEMM-based 路径可以复用已有 SME GEMM、packing、bf16 权重导出和 profiling 体系。
- patch/deconv 每次推理只发生一次，优先级低于 30 个 block 内反复执行的 attention/FFN。
- direct/default conv 如果从头写，deconv 的 scatter/crop/overlap accumulate 边界更容易出错，而且短期论文价值不如完成全模型闭环。

推荐拆分：

- Stage 9-A：patch embed + const embed bench。

```text
input [1,85,1801,3600]
  -> GEMM-based Conv2d kernel=9 stride=9
  -> LayerNorm
  -> h0 [80000,1536] TokenMajor

const [1,6,1801,3600]
  -> GEMM-based Conv2d kernel=9 stride=9
  -> const_embed [80000,1536] TokenMajor
  -> h_start = h0 + const_embed
```

- Stage 9-B：deconv head bench。

```text
final_h [80000,1536] TokenMajor
  -> TokenMajor -> NCHW [1,1536,200,400]
  -> upper/lower GEMM-based deconv
  -> concat/crop [1,85,1801,3600]
```

长期优化：

- patch embed 后续可以做 fused im2col/SME-A tile，避免完整物化 im2col。
- deconv 后续可以让 kernel 直接消费 `HiddenWindowMajor`，减少最终 layout conversion。
- 但第一版 full path 应允许一次 `WindowMajor -> TokenMajor/NCHW` 边界转换，因为它只发生一次。

### 分析 Stage 8-C v1：final AdaLN 正确性健康，FuxiCpp 生产路径是混合精度而非纯 bf16

已读取 `logs_nova/stage8-c/v1.log`。Stage 8-C1 验证通过。

关键结果：

```text
stage8c1_final_adaln_residual_bf16 = 20.835217 ms
stage8c1_final_adaln_residual_f32_once = 44.161664 ms

stage8c1_final_h_bf16_vs_py:
  rmse/ref_std = 0.065114%
  max_abs      = 0.018024
  mean_abs     = 0.000162
  nonfinite    = 0

stage8c1_final_h_f32_vs_py:
  rmse/ref_std = 0.000126%
  max_abs      = 0.000037
  mean_abs     = 0.000000
  nonfinite    = 0

stage8c1_final_mod_bf16_vs_f32:
  rmse/ref_std = 0.030128%
```

判定：

- bf16 production-like 路径已经健康；`rmse/ref_std=0.065%` 小于前面 30-block 链式输出的累计误差量级，不是当前主要数值风险。
- f32 路径几乎贴合 PyTorch，说明 final AdaLN 权重方向、LayerNorm `K-1` 方差、`h0` residual 语义都正确。
- bf16 与 f32 的主要差异来自 final AdaLN modulation 和最终输出写回的 bf16 量化。

FuxiCpp 对应实现结论：

- FuxiCpp 常用 `precision=bf16` 时，`Transformer` 把 `dtype_` 传给 `norm_layer_ = new AdaLN(...)`，因此 final AdaLN 的外部 tensor 和 `scale/shift` buffer 都是 bf16。
- 但 FuxiCpp 的 `LayerNorm` 在 bf16 模式下会先把输入 reorder 到 f32，在 f32 buffer 中计算 mean/variance/norm，再 reorder 回 bf16。
- 随后的 AdaLN affine `out * (scale + 1) + shift` 和 `h += h0` 在 bf16 storage 上执行，内部读出为 float 计算，但每个元素写回 bf16。
- 因此 FuxiCpp 是“fp32 LayerNorm 内核 + bf16 边界/affine/residual”，不是纯 bf16，也不是全程 f32。

后续策略：

- Nova full backbone 第一版建议保留当前 bf16 final AdaLN 路径，原因是它更接近 FuxiCpp 生产口径，且 Stage 8-C1 的数值误差已经很小。
- 可以保留 f32 final AdaLN 作为 ablation/调试开关，但不建议把它作为默认生产路径，除非后续全模型最终输出误差显示 final AdaLN 是主要误差来源。
- 如果使用 f32 final AdaLN，当前 Stage 8-C1 单次耗时约 `44.16ms`，比 bf16 多约 `23.33ms`。相对 30-block 当前约 `40s` 的 backbone wall time，这个成本很小；相对未来 1p 目标几十秒也仍可接受。

### 新增 Stage 8-C1 最小资产上传脚本，避免重复上传全量 block dump

新增：

```text
tools/upload_stage8_c1_assets.sh
```

目的：

- Stage 8-C1 只验证 final AdaLN + h0 residual，不需要 30 个 block 的逐层输入/输出。
- 之前 `upload_stage7_a_assets.sh` 和 `upload_stage8_a_assets.sh` 会同步整个 dump 目录和完整权重目录，适合 30-block chain 对拍，但对 C1 来说上传量过大。
- 新脚本只上传 C1 必需文件，避免反复传输大体积 per-block dump。

最小 dump 集合：

```text
dump/stage8_c/py_ref/latest[/rank000]/manifest.json
020_embed_f32_Embed_1x1536.bin
030_h0_f32_HiddenTokenMajor_80000x1536.bin
492_block29_block_output_f32_BlockTokenMajor_80000x1536.bin
500_final_h_f32_HiddenTokenMajor_80000x1536.bin
对应 *.meta.json，如果存在
```

最小权重集合：

```text
weights/decoder_norm_layer_scale_shift_1_weight.bin
weights/decoder_norm_layer_scale_shift_1_bias.bin
weights_f32/decoder_norm_layer_scale_shift_1_weight.bin
weights_f32/decoder_norm_layer_scale_shift_1_bias.bin
```

默认用法：

```bash
cd fuxi_nova
tools/upload_stage8_c1_assets.sh
```

可选环境变量：

- `FUXI_NOVA_DUMP_SRC`：覆盖本地 dump 源目录，默认 `dump/stage8_c/py_ref/latest`。
- `FUXI_NOVA_UPLOAD_F32_WEIGHTS=0`：只上传 bf16 权重，不上传 f32 final AdaLN 权重。
- `FUXI_NOVA_UPLOAD_WEIGHT_MANIFEST=0`：跳过 `weights_export_manifest.json`。

### 实现 Stage 8-C1：final AdaLN + h0 residual 独立 TokenMajor bench

根据当前 layout 边界决策，Stage 8-C1 不运行 30 个 Swin block，只验证 Transformer 末尾：

```text
block29_output [80000,1536] TokenMajor
embed          [1,1536]
h0             [80000,1536] TokenMajor
  -> final AdaLN
  -> + h0 residual
  -> final_h [80000,1536] TokenMajor
```

关键设计决策：

- Stage 8-C1 全程使用 TokenMajor。
- WindowMajor 到 TokenMajor 的转换放在 0 block 前和 29 block 后，也就是 Stage 8-C2/full backbone 边界；C1 不把 layout 转换混入 final AdaLN 语义验证。
- 这样做符合当前生产策略：卷积/反卷积天然更接近 TokenMajor，`h0` 和 `const_embed` 也保持 TokenMajor 更直接。
- 后续可以研究卷积/反卷积权重重排，直接生产/消费 WindowMajor；但这属于后续 layout/fusion 优化，不阻塞当前正确性闭环。

LayerNorm 语义：

- 已参考 FuxiCpp 当前 `LayerNorm` 手写实现。
- PyTorch `x.var(dim)` 在该模型中对应 unbiased/correction=1。
- Nova Stage 8-C1 的 final LayerNorm 方差按 `sum((x-mean)^2) / (K-1)` 计算，即 `K=1536` 时除以 `1535`。
- 这避免复现早期 FuxiCpp 使用 oneDNN layer normalization 原语时出现的 `sqrt(1536/1535)` 系统偏差。

PyTorch dump 变更：

- `fuxi_py/model.py`：
  - 新增 `NovaDumpManager.wants_final()`。
  - `FUXI_NOVA_DUMP=stage8c1` 会导出：

```text
020_embed_f32_Embed_1x1536.bin
030_h0_f32_HiddenTokenMajor_80000x1536.bin
492_block29_block_output_f32_BlockTokenMajor_80000x1536.bin
500_final_h_f32_HiddenTokenMajor_80000x1536.bin
```

权重导出变更：

- `tools/export_attn_weights.py`：
  - `--include` 新增 `final`。
  - 导出最终 `decoder.norm_layer.scale_shift.1.{weight,bias}`：

```text
weights/decoder_norm_layer_scale_shift_1_weight.bin
weights/decoder_norm_layer_scale_shift_1_bias.bin
weights_f32/decoder_norm_layer_scale_shift_1_weight.bin
weights_f32/decoder_norm_layer_scale_shift_1_bias.bin
```

Benchmark 变更：

- `bench/adaln_flow_bench.cpp`：
  - 新增 `stage8c1` / `stage8-c1` mode。
  - 读取 `embed`、`h0`、PyTorch `block29_output` 和 `final_h` reference。
  - 同时计算：
    - bf16 final AdaLN path：用于估计生产权重量化误差；
    - f32 final AdaLN path：用于验证 LayerNorm、权重方向和 residual 语义。
  - 输出：

```text
stage8c1_final_adaln_residual_bf16
stage8c1_final_adaln_residual_f32_once
stage8c1_final_h_bf16_vs_py
stage8c1_final_h_f32_vs_py
stage8c1_bf16_vs_f32
stage8c1_final_mod_bf16_vs_f32
```

- 新增 `scripts/run_stage8c1.sh`：
  - 默认 `build-stage8-adaln`。
  - 默认关闭 SME/SVE/KBLAS，只构建 portable `adaln_flow_bench`。
  - 默认运行：

```bash
./build-stage8-adaln/adaln_flow_bench \
  stage8c1 dump/stage8_c/py_ref/latest . 10 2 36 check
```

文档：

- `docs/08_benchmark_guide.md` 新增 Stage 8-C1 章节，记录 dump、权重导出、运行方式和判读标准。

### 实现 Stage 8-B 复现实验脚本：固定同一构建内的 Nova/Py modulation A/B

根据 Stage 8-B v2 的结论，后续性能比较不能再依赖跨阶段历史日志。新增：

```text
scripts/run_stage8b_repro.sh
```

脚本目的：

- 在目标机同一次会话中先统一构建一次 `block_dump_flow_bench`。
- 连续运行多轮 `stage8b modulation=nova` 与 `stage8b modulation=py`。
- 自动记录 git 状态、构建参数、NUMA 绑定、系统信息、每轮日志和 summary。
- 用于判断当前性能差异来自代码路径，还是来自旧构建/目标机运行状态。

默认行为：

```text
build_dir = build-stage5-block
dump_root = dump/stage7_a/py_ref/latest
runs      = 3
check     = perf
order     = run1_nova, run1_py, run2_nova, run2_py, run3_nova, run3_py
log_dir   = ../logs_nova/stage8-b/repro_<timestamp>
```

输出文件：

```text
summary.txt
build.log
run1_nova.log
run1_py.log
...
```

`summary.txt` 抽取字段：

```text
stage7a_30block_chain_wall
stage7a_even/odd_avg_wall
stage7a_even/odd_avg_softmax
stage7a_slowest/fastest_block
checksum_stage7a_block29_output
```

文档同步更新：

- `docs/08_benchmark_guide.md` 的 Stage 8-B 章节新增复现实验脚本用法、默认参数和判读规则。

设计意义：

- 以后论文中的性能对比应优先来自该类“同一构建、同一脚本、连续 A/B、多轮统计”的结果。
- 旧日志仍可用于阶段追踪，但不能单独作为严格优化收益证据。

### 分析 Stage 8-B v2：同一当前构建下 Nova/Py modulation 都稳定约 40s，Stage 7-A2 的 58s 应视为异常慢状态或旧构建结果

已读取 `logs_nova/stage8-b/v2.log`。该日志在同一次目标机会话中连续运行了两组 A/B：

```bash
FUXI_NOVA_MODE=stage8b FUXI_NOVA_MODULATION=nova FUXI_NOVA_CHECK=perf scripts/run_stage7a.sh
FUXI_NOVA_MODE=stage8b FUXI_NOVA_MODULATION=py   FUXI_NOVA_CHECK=perf scripts/run_stage7a.sh
```

两组都使用：

```text
build_dir=build-stage5-block
dump_root=dump/stage7_a/py_ref/latest
threads=36
m_block=64
post=scalar
build: SVE=OFF SME=ON SME_OPENMP_WORKER=OFF
numactl --physcpubind=0-35 --localalloc
```

结果：

```text
Stage 8-B v2, modulation=nova:
  stage7a_30block_chain_wall = 39929.885 ms
  even_avg_wall              = 1350.466 ms
  odd_avg_wall               = 1311.513 ms
  even_avg_attn              =  714.463 ms
  odd_avg_attn               =  687.197 ms
  even_avg_ffn               =  597.844 ms
  odd_avg_ffn                =  579.347 ms
  even_avg_softmax           =  447.002 ms
  odd_avg_softmax            =  424.042 ms
  slowest_block              = block0, 1412.087 ms
  checksum_block29           = 2041.803509

Stage 8-B v2, modulation=py:
  stage7a_30block_chain_wall = 40033.154 ms
  even_avg_wall              = 1360.069 ms
  odd_avg_wall               = 1308.792 ms
  even_avg_attn              =  712.511 ms
  odd_avg_attn               =  684.632 ms
  even_avg_ffn               =  610.144 ms
  odd_avg_ffn                =  578.734 ms
  even_avg_softmax           =  447.515 ms
  odd_avg_softmax            =  424.465 ms
  slowest_block              = block12, 1394.614 ms
  checksum_block29           = 2045.869812
```

判断：

- `nova` 与 `py` 的 hot wall 只差约 `103ms / 40s = 0.26%`，可视为同一性能水平。
- 两者的 softmax 时间几乎完全一致，均稳定在：
  - even blocks: `~447ms/block`
  - odd blocks: `~424ms/block`
- `modulation=py` 的最终 checksum `2045.869812` 与 Stage 7-A2 历史日志一致，说明当前 A/B 的 PyTorch modulation 路径确实在复现 Stage 7-A2 的数值路径；但性能从历史 `58s` 变成当前 `40s`。
- 因此，Stage 7-A2 v2 的 `58s` 不应继续作为当前 Nova block-chain 的稳定基线。它更可能是以下二者之一：
  - 当时的旧构建/旧源码状态触发了 scalar softmax 慢路径；
  - 当时目标机运行状态导致 `std::exp(double)`/scalar softmax 异常慢。

对实验可复现性的影响：

- 正确性结论不受影响；checksum 和误差统计仍然稳定。
- 性能结论需要按“同一源码、同一构建、同一运行协议、同一目标机状态”重测，不能把跨阶段历史日志直接当作严格横向对比。
- 后续论文或阶段总结应把 `40s` 作为当前 Stage 8-B/当前构建下的稳定 30-block hot wall；`58s` 只作为“历史异常慢 softmax 状态”或“旧构建阶段结果”记录，不应作为优化收益来源。

建议的后续复现实验协议：

```text
1. 每个关键性能点至少 repeat=3 或连续跑 3 次，记录 min/median/max。
2. 每次性能对比必须在同一次构建后连续运行 A/B，避免跨天、跨源码状态比较。
3. 日志必须记录 git commit/diff 状态、CMake options、compiler path、numactl 绑定、线程数、CPU/NUMA 绑定。
4. 对 softmax 相关实验，应同时记录 softmax_avg_ms、softmax_imbalance、softmax_arg_min/max/ltXX_pct。
5. 如果再次出现 58s 类慢状态，优先复跑当前 stage8b py/nova A/B，判断是机器状态问题还是代码状态问题。
```

### 分析 Stage 8-B v1：Nova AdaLN 正确性通过，但 41s vs Stage 7-A2 58s 的性能提升主要来自 softmax 状态变化，不能直接归因于 AdaLN

已读取 `logs_nova/stage8-b/v1.log`。运行命令：

```bash
numactl --physcpubind=0-35 --localalloc \
  /root/shy/fuxi_nova/build-stage5-block/block_dump_flow_bench \
  stage8b dump/stage8_a/py_ref/latest . 1 0 36 64 scalar check nova
```

正确性：

- `stage8b_adaln_check` 与 Stage 8-A 一致：

```text
block00 rmse/ref_std = 0.042150%, nonfinite=0
block01 rmse/ref_std = 0.011516%, nonfinite=0
block29 rmse/ref_std = 0.025123%, nonfinite=0
```

- 30-block 输出正确性健康：

```text
stage7a_block00_vs_py rmse/ref_std = 0.292555%
stage7a_block01_vs_py rmse/ref_std = 0.378648%
stage7a_block29_vs_py rmse/ref_std = 0.941577%
nonfinite_final_block_output = 0
```

性能结果：

```text
Stage 8-B:
  stage7a_30block_chain_wall = 41016.475 ms
  stage7a_sum_block_wall     = 41016.225 ms
  even_avg_wall              = 1388.827 ms
  odd_avg_wall               = 1345.588 ms
  even_avg_attn              =  730.263 ms
  odd_avg_attn               =  700.382 ms
  even_avg_ffn               =  614.919 ms
  odd_avg_ffn                =  594.806 ms
  even_avg_softmax           =  447.089 ms
  odd_avg_softmax            =  424.053 ms
  slowest_block              = block14, 1449.418 ms
```

与 Stage 7-A2 v2 perf 段对比：

```text
Stage 7-A2 v2 perf:
  chain wall       = 58358.561 ms
  avg wall         = 1945.279 ms/block
  avg attention    = 1281.977 ms/block
  avg FFN          =  622.619 ms/block
  avg softmax      =  995.052 ms/block

Stage 8-B v1:
  chain wall       = 41016.475 ms
  avg wall         = 1367.207 ms/block
  avg attention    =  715.322 ms/block
  avg FFN          =  604.863 ms/block
  avg softmax      =  435.571 ms/block
```

判断：

- Stage 8-B 的提升几乎全部来自 attention softmax：
  - `FFN` 基本不变，仍约 `0.60~0.62s/block`。
  - QKV/Wo 等 SME GEMM 没有出现同等比例加速。
  - `softmax_avg_ms` 从约 `995ms/block` 降到约 `436ms/block`。
- Stage 7-A2 v2 中 `check` 段和 `perf` 段都存在慢块，说明慢块不是中间 correctness check 或保存中间输出直接造成的：

```text
Stage 7-A2 v2 check:
  chain wall       = 58968.619 ms
  avg softmax      =   993.794 ms/block
  slowest block    = block17, 2826.765 ms

Stage 7-A2 v2 perf:
  chain wall       = 58358.561 ms
  avg softmax      =   995.052 ms/block
  slowest block    = block16, 2558.184 ms

Stage 8-B v1 check:
  chain wall       = 41016.475 ms
  avg softmax      =   435.571 ms/block
  slowest block    = block14, 1449.418 ms
```

- 按 per-block summary 统计，Stage 7-A2 v2 两段共 60 个 block 记录中有 `24/60` 个 `wall_ms > 2000ms`、`35/60` 个 `softmax_avg_ms > 900ms`；Stage 8-B v1 的 30 个 block 中两者都是 `0/30`。
- 这不能用 AdaLN precompute 的 `10ms` 解释，也不能直接解释为“Nova AdaLN 让每层更快”。
- softmax sampled argument 分布和 Stage 7-A2 基本一致。例如 Stage 7-A2 v2 到 Stage 8-B：

```text
block16:
  softmax_arg_min: -376.750 -> -376.875
  lt20_pct:         33.899% -> 33.901%
  softmax_ms:     1596.855 -> 448.323

block22:
  softmax_arg_min:  -84.375 -> -85.625
  lt20_pct:          2.061% -> 2.059%
  softmax_ms:     1475.777 -> 448.809

block28:
  softmax_arg_min:  -50.500 -> -50.625
  lt20_pct:          0.186% -> 0.186%
  softmax_ms:     1453.174 -> 449.864
```

因此，当前更合理的解释是：

1. Stage 8-B 运行时 scalar softmax/`std::exp(double)` 的执行状态发生了变化，导致 softmax 回到约 `420~450ms/block` 的稳定低耗时区间。
2. 这种变化不像是由 AdaLN 数值分布直接导致，因为 softmax argument 采样统计几乎没变。
3. 更可能的来源包括：
   - 重新编译后代码布局/libm 调用路径/运行时状态变化；
   - CPU/系统运行状态变化；
   - FPCR/浮点异常/denormal 相关状态变化；
   - Stage 7-A2 历史日志中 softmax scalar exp 处于异常慢状态。

后续必须做的复验：

```bash
# 同一 build、同一 dump、同一机器状态下，先跑 Nova AdaLN
FUXI_NOVA_MODE=stage8b \
FUXI_NOVA_MODULATION=nova \
FUXI_NOVA_CHECK=perf \
FUXI_NOVA_LOG_DIR=../logs_nova/stage8-b \
FUXI_NOVA_LOG_NAME=ab_nova_perf.log \
scripts/run_stage7a.sh

# 同一 build、同一 dump、同一机器状态下，回退 PyTorch modulation dump
FUXI_NOVA_MODE=stage8b \
FUXI_NOVA_MODULATION=py \
FUXI_NOVA_CHECK=perf \
FUXI_NOVA_LOG_DIR=../logs_nova/stage8-b \
FUXI_NOVA_LOG_NAME=ab_py_perf.log \
scripts/run_stage7a.sh
```

判定标准：

- 如果 `nova` 和 `py` 都约 `41s`，说明 Stage 8-B 的性能变化不是 AdaLN 来源变化，而是当前构建/运行状态下 softmax 变快了。
- 如果 `nova≈41s`、`py≈58s`，才说明 Nova bf16 AdaLN modulation 改变了后续数据分布并影响 softmax 性能；这种情况下需要补更完整的 softmax histogram，而不能只看当前 stride 采样。
- 如果两者随机波动，则需要进一步记录 FPCR、CPU 频率和重复运行统计。

### 实现 Stage 8-B：30-block chain 接入 Nova 端 AdaLN modulation

Stage 8-A 结果已拉取并判定健康：

```text
stage8a_adaln_all_blocks      = 10.033298 ms
stage8a_silu_embed_once       = 0.296235 ms
stage8a_adaln_linear_30blocks = 9.737022 ms
stage8a_adaln_GFLOP/s         = 56.435187

worst bf16:
  block0 rmse/ref_std = 0.042150%
  max_abs             = 0.043678
  p99_abs             = 0.007160
  nonfinite           = 0

worst f32:
  block18 rmse/ref_std = 0.000065%
  max_abs              = 0.000008
  nonfinite            = 0
```

判断：

- f32 权重路径几乎完全对齐 PyTorch，说明 checkpoint key、权重方向、bias、SiLU 语义和 `embed` dump 都正确。
- bf16 路径误差很小，符合权重量化误差预期。
- 30 层 AdaLN modulation 生成约 `10ms`，相比 Stage 7-A2 的 30-block 热路径约 `58s` 可以忽略；它应作为 offline/static 或轻量前置成本，而不是主优化对象。

代码变更：

- `bench/sme_attention_full_flow_bench.cpp`：
  - 新增 `stage8b` / `stage8-b` mode，复用 Stage 7-A2 的 30-block WindowMajor ping-pong hidden 链路。
  - 新增 `ModulationSource`：
    - `py_dump`：保持 Stage 7-A/7-A2 行为，从 `blockXX_block_modulation` dump 读取。
    - `nova_adaln`：读取 `embed` 和每层 `adaln.1.weight/bias`，由 Nova 生成 `modulation[30][4][1536]`。
  - `stage8b` 默认 `modulation_source=nova_adaln`。
  - 新增 `compute_silu_embed()` 和 `compute_adaln_modulation_bf16()`，实现和 Stage 8-A 相同的 portable AdaLN GEMV 逻辑。
  - AdaLN 生成发生在资产加载阶段，输出：

```text
stage8b_adaln_check block=00/01/29
static_stage8b_generate_adaln_modulation
stage8b_adaln_worst_vs_py
```

  - `static_stage8b_generate_adaln_modulation` 不计入 `stage7a_30block_chain_wall`。
  - `stage8b` 仍输出原有 `stage7a_block_summary`、`stage7a_30block_chain_wall` 和 block0/1/29 详细 correctness，便于和 Stage 7-A2 横向比较。

- `scripts/run_stage7a.sh`：
  - 新增 `FUXI_NOVA_MODULATION`，可选 `py|dump|nova|adaln`。
  - 如果未设置，则由 mode 决定：`stage7a2` 默认 PyTorch dump，`stage8b` 默认 Nova AdaLN。

- 新增 `scripts/run_stage8b.sh`：
  - 默认：

```bash
FUXI_NOVA_MODE=stage8b
FUXI_NOVA_MODULATION=nova
FUXI_NOVA_DUMP_ROOT=dump/stage8_a/py_ref/latest
FUXI_NOVA_LOG_DIR=../logs_nova/stage8-b
```

- `docs/08_benchmark_guide.md`：
  - 新增 Stage 8-B 章节，记录 dump 生成、权重导出、运行方式、参数和日志字段解释。

推荐目标机运行：

```bash
cd ~/shy/fuxi_nova
source kp.sourceme
scripts/run_stage8b.sh
```

设计意义：

- Stage 8-B 是从“block 主体依赖 PyTorch modulation dump”到“Nova 自主生成 block 控制参数”的生产化步骤。
- 它保留 Stage 7-A2 的 30-block correctness/perf 口径，可以直接观察 AdaLN bf16 权重量化误差是否在 30 层中明显放大。
- 如果 Stage 8-B 输出误差与 Stage 7-A2 接近，后续生产路径可以不再 dump/读取 per-block modulation。

### 实现 Stage 8-A：Nova 端 AdaLN modulation 生成和对拍 bench

Stage 7-A/7-A2 已经验证 30 个 Swin block 可以连续运行，但仍然从 PyTorch dump 读取每层 `scale1/gate1/scale2/gate2` modulation。Stage 8-A 开始移除这个生产依赖，新增独立 AdaLN bench：

```text
PyTorch dump embed [1,1536]
  -> Nova SiLU(embed)
  -> block0..block29:
       adaln.1 Linear: 1536 -> 6144
       rows = scale1/gate1/scale2/gate2
  -> compare with PyTorch blockXX_block_modulation dump
```

代码变更：

- `fuxi_py/model.py`：
  - `NovaDumpManager` 新增 `wants_block_adaln()`。
  - `FUXI_NOVA_DUMP=embed,adaln` 会导出：
    - `020_embed_f32_Embed_1x1536.bin`
    - `blockXX_block_modulation_f32_BlockModulation_4x1536.bin`
  - 这样 Stage 8-A 不需要 dump 全量 block input/output。

- `tools/export_attn_weights.py`：
  - `--include block` 现在除了 `norm1/norm2`，还导出每层：
    - `decoder_layers_X_adaln_1_weight.bin`
    - `decoder_layers_X_adaln_1_weight.bin.transposed`
    - `decoder_layers_X_adaln_1_bias.bin`
  - 原始权重方向保持 PyTorch Linear 的 `[6144,1536]`，供 Stage 8-A portable bench 直接使用。
  - transposed 版本预留给后续统一 GEMM/SME 路径。

- 新增 `bench/adaln_flow_bench.cpp`：
  - portable bench，不依赖 SME/SVE/KBLAS。
  - 读取 `embed`、30 层 bf16 AdaLN 权重和可选 f32 权重。
  - Nova 侧只计算一次 `SiLU(embed)`，再复用给 30 层 Linear。
  - 输出：
    - `stage8a_adaln_all_blocks`
    - `stage8a_silu_embed_once`
    - `stage8a_adaln_linear_30blocks`
    - `stage8a_adaln_GFLOP/s`
    - 每层 `stage8a_block_summary`
    - `stage8a_worst_bf16_vs_py`
    - 可选 `stage8a_worst_f32_vs_py`

- `CMakeLists.txt`：
  - 新增 `adaln_flow_bench` target。
  - 使用 `configure_fuxi_nova_portable_bench()`，避免为 AdaLN bench 编译 SME。

- 新增脚本：
  - `scripts/run_stage8a.sh`
    - 默认 `FUXI_NOVA_BUILD_DIR=build-stage8-adaln`
    - 默认 `FUXI_NOVA_ENABLE_SME=OFF scripts/compile.sh adaln_flow_bench`
    - 默认运行：

```bash
./build-stage8-adaln/adaln_flow_bench \
  stage8a dump/stage8_a/py_ref/latest . 20 3 36 check
```

  - `tools/upload_stage8_a_assets.sh`
    - 上传 `dump/stage8_a/py_ref/latest/`、`weights/`、`weights_f32/` 和 `weights_export_manifest.json`。

- `docs/08_benchmark_guide.md`：
  - 新增 Stage 8-A 章节，记录 dump 生成、权重导出、上传、目标机运行方式和日志字段解释。

设计意义：

- Stage 8-A 是从“依赖 PyTorch block modulation dump”走向“Nova 自主生成 block 参数”的第一步。
- AdaLN 计算量很小，但它是每个 block 的控制参数来源；先把它单独验证，可以避免后续接入 patch/deconv/full backbone 时混入难定位的调制误差。
- `SiLU(embed)` 被 30 个 block 共享，Nova 端只算一次是合法的语义优化：PyTorch 每个 block 内部重复执行 `SiLU(embed)`，但输入 `embed` 相同。

### 实现 Stage 7-A2：production-style 30-block ping-pong hidden bench

根据 Stage 7-A v1 的分析，新增 Stage 7-A2。它与 Stage 7-A 使用同一条 30-block WindowMajor Swin backbone 计算语义，但把内存口径改成更接近生产实现：

```text
Stage 7-A:
  保存 30 份 block output
  约 7031 MiB bf16 output history
  适合一次性跑完后统一生成 correctness curve

Stage 7-A2:
  只保留两个 hidden ping-pong buffer
  约 469 MiB bf16 hidden history
  每个 block 跑完可立即对拍并释放 PyTorch reference
  更接近最终 src/ 生产执行口径
```

代码变更：

- `bench/sme_attention_full_flow_bench.cpp`：
  - `main()` 新增 `stage7a2` / `stage7-a2` mode。
  - `run_window_major_30block_chain_dump_mode()` 新增 `production_mode`。
  - Stage 7-A2 热路径只使用 `ping/pong` 两个 hidden buffer，不再分配 `block_outputs[30]`。
  - Stage 7-A2 支持 `check` 和 `perf`：
    - `check`：每个 block 结束后立刻读取对应 PyTorch block output、转换到 WindowMajor、对拍、释放 reference。
    - `perf` / `perf_only` / `nocheck`：完全跳过 reference I/O，只输出热路径性能。
  - Stage 7-A2 的 `stage7a_30block_chain_wall` 只累计 30 个 block 的 hot compute wall，不包含 streaming correctness I/O。
  - `stage7a_block_summary` 增加 compact softmax diagnostics：
    - `softmax_imbalance`
    - `softmax_arg_sampled`
    - `softmax_arg_min/max`
    - `softmax_lt20/40/80/100/700_pct`

- `scripts/run_stage7a.sh`：
  - 默认 `FUXI_NOVA_MODE=stage7a2`。
  - 新增 `FUXI_NOVA_CHECK=check|perf`。
  - 默认运行：

```bash
./build-stage5-block/block_dump_flow_bench \
  stage7a2 dump/stage7_a/py_ref/latest . 1 0 36 64 scalar check
```

推荐目标机运行：

```bash
cd ~/shy/fuxi_nova
source kp.sourceme
scripts/run_stage7a.sh
```

只测 hot path：

```bash
FUXI_NOVA_CHECK=perf FUXI_NOVA_LOG_NAME=perf.log scripts/run_stage7a.sh
```

设计意义：

- Stage 7-A2 是当前最接近生产的 30-block Swin backbone baseline。
- 它能排除 Stage 7-A 中 7GiB output history 对 NUMA/cache/TLB 的污染。
- 它保留每层误差曲线能力，但 correctness I/O 不计入 hot wall。
- 它仍然不引入 HBM，HBM 留到生产路径上线后作为独立 ablation。

关于 bench 代码长度：

- 当前 `bench/sme_attention_full_flow_bench.cpp` 很长，是因为它同时承担了阶段验证、dump 对拍、分段计时、softmax 诊断、correctness 统计和多种历史 mode 的职责。
- 这是 bench 阶段有意接受的复杂度：便于快速迭代和保持单文件可编译、可上传、可复现实验。
- 后续生产 `src/` 不应照搬这种结构。生产代码应拆成：
  - `kernels/`：SME GEMM、attention QK/PV、SVE/softmax kernel。
  - `ops/`：RMSNorm、RoPE、Attention、FFN、residual/gate。
  - `pipeline/`：30-block Swin backbone 的固定 shape 数据流。
  - `runtime/`：thread team、memory arena、DDR/HBM policy、weight registry。
  - `validation/` 或 `bench/`：dump I/O、统计、日志、对拍。
- 生产热路径函数应只接受已分配好的 tensor/view 和 packed weight，不做文件 I/O、不打印日志、不持有历史 experiment mode。

### 分析 Stage 7-A v1：30-block 正确性通过，57.8s 热路径主要瓶颈在 attention softmax，不应优先寄希望于 HBM

已读取 `logs_nova/stage7-a/v1.log`。运行命令：

```bash
numactl --physcpubind=0-35 --localalloc \
  /root/shy/fuxi_nova/build-stage5-block/block_dump_flow_bench \
  stage7a dump/stage7_a/py_ref/latest . 1 0 36 64 scalar
```

正确性结论：

- 30 个 block 输出均 `nonfinite=0`。
- 误差曲线整体健康，`rmse/ref_std` 从 block0 的 `0.291%` 增长到中后段约 `1%~1.7%`，最终 block29 为 `0.942%`。
- 这符合此前 FuxiCpp 经验：多层 bf16/SME 串联后相对误差会上升，但没有 NaN，也没有明显发散。

关键性能结果：

```text
stage7a_30block_chain_wall = 57842.361 ms
stage7a_sum_block_wall     = 57837.725 ms

30-block sum:
  attention = 37846.684 ms, 65.4%
  FFN       = 18774.567 ms, 32.5%
  other     =  1216.474 ms,  2.1%
  softmax   = 29275.072 ms, 50.6% of total wall

even avg:
  wall    = 1940.888 ms
  attn    = 1267.237 ms
  ffn     =  637.452 ms
  softmax =  983.693 ms

odd avg:
  wall    = 1914.961 ms
  attn    = 1255.875 ms
  ffn     =  614.186 ms
  softmax =  967.979 ms

slowest:
  block17 = 3028.462 ms
  block28 = 2946.418 ms
  block26 = 2453.711 ms
  block12 = 2429.532 ms
```

与 Stage 6 对比：

```text
block0:
  Stage6-B v4 block0 wall = 1361.496 ms
  Stage6-C v1 block0 wall = 1376.914 ms
  Stage7-A v1 block0 wall = 1417.491 ms
```

block0 基本对齐，说明 Stage 7-A 框架本身没有引入巨大的固定开销。

```text
block1:
  Stage6-B v4 standalone block1 wall = 1512.021 ms
  Stage6-C v1 chained block1 wall    = 1856.520 ms
  Stage7-A v1 chained block1 wall    = 2146.627 ms
```

block1 在 chained 路径中明显更慢，主要来自 attention softmax：

```text
Stage6-C block1:
  attn_softmax_thread_avg = 888.892 ms

Stage7-A block1:
  attn_softmax_thread_avg = 1076.673 ms
```

判断：

1. “有些 block 比单独运行慢”是真实现象，但不能简单归因于串联框架或 HBM 缺失。
2. block0 与 Stage 6 接近，说明基本 pipeline、WindowMajor layout、SME GEMM 和 FFN 没有整体退化。
3. 后续 block 的 wall time 大幅波动主要跟 attention softmax 相关，而不是 FFN：
   - FFN 多数稳定在 `~580~680ms`。
   - slow blocks 的 `attn_ms/softmax_avg_ms` 明显放大。
4. softmax 时间与 logits 分布强相关：
   - block0 的 `softmax_exp_arg_diag` 中 `lt-700=98.996%`，大量 exp 下溢或极小，softmax 反而约 `416ms`。
   - block29 的 `min=-38.125`、`lt-700=0%`，大量 exp 处在正常值区间，softmax 约 `1228ms`。
   - block17/block28 没有完整 diag，但从 `softmax_avg_ms=2150/1989ms` 看，很可能也属于更昂贵的 exp 分布或系统抖动。

关于 HBM：

1. HBM 可能改善一部分 memory-bound workspace，但不是当前 `57.8s` 的第一解释。
2. 当前最大瓶颈是 scalar `std::exp(double)` softmax，约占总 wall 的 `50.6%`。HBM 对标量 exp 本身不会有直接加速。
3. Stage 4-B 的 Nova FFN HBM ablation 已显示，当前 SME FFN 并不是简单的 “W1/W3 intermediate 放 HBM 就明显更快”；最好的 `hbm_output` 也只是小幅改善。
4. HBM 对 16p 仍然有价值，因为 DDR per die 会被 4 个 NUMA 共享，而 HBM 是每 NUMA 独享。但应作为受控 ablation，而不是直接打开默认路径。
5. Stage 7-A 当前为了画 30 层误差曲线保存 30 份 block output，约 `7031MiB` bf16 history。这不是最终生产路径。生产路径应只保留上一层/下一层两个 hidden buffer ping-pong，并流式统计 correctness。

下一步建议：

1. 先做 Stage 7-A2 production-mode：
   - 不保存 30 份 block output；
   - hidden 只做 ping-pong；
   - 每个 block 跑完立即读取对应 PyTorch reference、计算误差、释放 reference；
   - 可选关闭 correctness，只输出热路径性能。
   这样得到更接近真实生产的 1p baseline，并排除 7GiB output history 对 NUMA/缓存/TLB 的影响。
2. 给 Stage 7-A2 增加所有 block 的 compact softmax diag：
   - `softmax_thread_imbalance`
   - sampled min/max
   - `lt-20/lt-40/lt-80/lt-100/lt-700`
   这样可以解释 block17/block28 为什么极慢。
3. 再做 Stage 7-B HBM workspace ablation：
   - 只把 active workspace 放入 HBM，不放 30-block output history；
   - 候选包括 `w1_gate/w3_out`、attention scratch、QKV packed/fused workspace、block ping-pong hidden；
   - 控制总 HBM 占用低于 4GB。
4. 真正想接近或超过 FuxiCpp，主线仍应放在 softmax/attention：
   - SVE/vectorized exp 或可控近似 exp；
   - Flash/online attention，减少 `S/P` 物化和 `P` pack；
   - 按 per-block logits 分布做 exp skip/clamp 策略评估。

### 增强 Stage 7-A 运行可观测性，避免长时间无输出被误判为卡死

用户在目标机手动运行：

```bash
numactl --physcpubind=0-35 --localalloc \
  /root/shy/fuxi_nova/build-stage5-block/block_dump_flow_bench \
  stage7a dump/stage7_a/py_ref/latest . 1 0 36 64 scalar
```

后观察到程序长时间没有新输出。代码检查后判断，Stage 7-A 原实现存在两个可观测性问题：

1. 30 个 block 的权重读取和 `pack_b_2way` 是一次性串行完成，期间没有 per-block 进度打印。
2. 30-block hot chain 是 `run_chain_once()` 内部循环，只有全部 30 个 block 跑完后才进入 correctness 和最终打印；如果每块约 `1.3~1.8s`，仅 hot chain 就可能 `40~60s` 没有中间输出。

本轮只增强日志，不改变计算路径：

- Stage 7-A 入口启用 `std::cout << std::unitbuf`，保证每次输出立即 flush。
- 资产加载新增：
  - `stage7a_progress load_assets_begin block=XX`
  - `stage7a_progress load_assets_done block=XX elapsed_ms=...`
- 30-block 执行新增：
  - `stage7a_progress run_block_begin block=XX shifted=yes/no`
  - `stage7a_progress run_block_done block=XX wall_ms=... attn_ms=... ffn_ms=...`
- correctness 阶段新增：
  - `stage7a_progress check_block_begin block=XX`
  - `stage7a_progress check_block_done block=XX elapsed_ms=... rmse/ref_std=... nonfinite=...`
- banner 新增 `stage7a_memory_note`，明确当前为了误差曲线保存 30 份 block output，约 `7031MiB` bf16 output history。

解释：

- 如果后续仍在某一行 `stage7a_progress load_assets_begin block=XX` 后卡住，优先查对应权重文件读取/文件系统/pack。
- 如果卡在 `run_block_begin block=XX` 后，说明进入了该 block 的热路径，应继续根据该 block 是奇数还是偶数判断 attention softmax 或 FFN。
- 如果卡在 correctness 阶段，优先查 PyTorch block output dump 文件是否完整，以及读取 30 份 f32 reference 是否造成内存压力。
- 当前实现为方便画全层误差曲线，会同时保存 30 份 block output。若目标机单 NUMA DDR 压力过大，下一步应把 correctness 改为流式：每个 block 跑完立即读取对应 reference、计算误差并释放历史输出，只保留上一块 output。

### 实现 Stage 7-A：30-block WindowMajor Swin backbone 链式 benchmark

新增 Stage 7-A，用于把 Stage 6-C 的双块串联扩展到完整 30 个 Swin block：

```text
PyTorch block0 TokenMajor input dump
  -> offline TokenMajor -> WindowMajor adapter
Nova WindowMajor block0
  -> Nova WindowMajor block1
  -> ...
  -> Nova WindowMajor block29
  -> 每个 block output 与 PyTorch blockXX output 转 WindowMajor 后对拍
```

代码变更：

- `bench/sme_attention_full_flow_bench.cpp` 新增 `stage7a` mode。
- 新增 `kSwinBlocks=30` 常量。
- 新增 `run_window_major_30block_chain_dump_mode()`：
  - 一次性加载 30 个 block 的 modulation、norm、attention 和 FFN 权重；
  - 对每个 block 静态执行 `pack_b_2way`；
  - 热路径只在 WindowMajor canonical layout 中传递 hidden；
  - block0 input 从 PyTorch TokenMajor dump 离线转换为 WindowMajor；
  - block1..block29 的输入直接来自上一个 Nova block 的输出；
  - block output reference 只用于每层结束后的 correctness 曲线统计。
- 新增 `scripts/run_stage7a.sh`，默认运行：

```bash
./build-stage5-block/block_dump_flow_bench \
  stage7a dump/stage7_a/py_ref/latest . 1 0 36 64 scalar
```

- 新增 `tools/upload_stage7_a_assets.sh`，上传：
  - `dump/stage7_a/py_ref/latest/`
  - `weights/`
  - `weights_f32/`
  - `weights_export_manifest.json`
- `docs/08_benchmark_guide.md` 新增 Stage 7-A 的 dump 生成、权重导出、上传、运行和日志解释说明。

日志输出策略：

- 对 block0、block1、block29 打印完整 profiling。
- 对 block0..block29 每层打印一行 `stage7a_block_summary`，包含：
  - `wall_ms`
  - `attn_ms`
  - `ffn_ms`
  - `softmax_avg_ms`
  - `rmse/ref_std`
  - `mean_abs`
  - `rmse`
  - `p99_abs`
  - `max_abs`
  - `nonfinite`
- 打印 30-block 聚合统计：
  - `stage7a_30block_chain_wall`
  - `stage7a_sum_block_wall`
  - even/odd block 平均 wall/attention/FFN/softmax
  - slowest/fastest block
  - final block nonfinite 和 checksum

设计意义：

- Stage 7-A 是第一个接近完整 Swin backbone 的 Nova 链式验证点。
- 它可以直接生成论文需要的“层数增加导致误差增长”的曲线数据。
- 它仍然把 AdaLN/modulation 作为 PyTorch dump 输入，避免在 30-block 链式正确性尚未确认前引入新的误差来源。
- 它不启用 HBM，后续可以把 HBM 作为 full backbone ablation 追加。

本地验证：

- 已做非目标机层面的 `fsyntax-only` 检查。
- 已用本地 non-SME 配置构建 `block_dump_flow_bench`。
- 已验证 `scripts/run_stage7a.sh` 的 shell 语法和 missing-dump 失败路径。
- 未在本地执行 SME/HBM 性能测试，目标机仍需运行 `scripts/run_stage7a.sh` 获取真实日志。

### 分析 Stage 6-B v4：round-robin 后统计有效，奇数块仍有更高 softmax 不均衡但总体明显改善

已读取 `logs_nova/stage6-b/v4.log`。本轮确认 Stage 6-B 诊断字段有效：

```text
block0:
  attn_softmax_thread_avg        416.273 ms
  attn_softmax_thread_min        406.686 ms
  attn_softmax_thread_max        428.823 ms
  attn_softmax_thread_imbalance  1.030148x
  attn_masked_slices             0

block1:
  attn_softmax_thread_avg        529.286 ms
  attn_softmax_thread_min        499.122 ms
  attn_softmax_thread_max        593.306 ms
  attn_softmax_thread_imbalance  1.120955x
  attn_masked_slices             384
```

结论：

1. 用户判断正确：奇数块确实比偶数块有更严重的 softmax 线程负载不均衡。round-robin 后 block0 约 `1.03x`，block1 仍约 `1.12x`。
2. 但相比 Stage 6-B v2，round-robin + 诊断修复后的性能已经明显改善：

```text
block0:
  v2 attn_softmax_thread_avg = 416.207 ms
  v4 attn_softmax_thread_avg = 416.273 ms
  v2 block_total_wall        = 1353.093 ms
  v4 block_total_wall        = 1361.496 ms

block1:
  v2 attn_softmax_thread_avg = 816.350 ms
  v4 attn_softmax_thread_avg = 529.286 ms
  v2 block_total_wall        = 1868.600 ms
  v4 block_total_wall        = 1512.021 ms
```

3. block1 的 `attn_masked_slices=384` 符合预期，即 `16` 个最后纬度行 windows 乘 `24` 个 heads。
4. `softmax_exp_arg_diag` 显示 block0 与 block1 的 logits/softmax 分布差异很大：

```text
block0:
  sampled = 14745600
  min     = -18677760
  lt-700  = 98.996%

block1:
  sampled = 13826304
  min     = -5776
  lt-700  = 11.057%
  masked_skipped = 224640000
```

解释：

- block0 的大量 `x-row_max` 极小，很多 exp 理论上会下溢到 0。block1 的分布反而没有这么极端，但其 masked softmax 有额外的结构化跳过和分区路径。
- 因为当前 softmax 仍是标量 `std::exp(double)`，性能不只取决于 mask 数量，也取决于 exp argument 分布、编译器/libm 对不同范围的处理、以及线程间 slice 分布。
- Stage 6-B v4 说明“线程负载不均衡”确实存在，但已经不是唯一瓶颈。block1 softmax 仍比 block0 慢约 `113ms`，其中一部分来自 `1.12x` 的 worker imbalance，另一部分来自 shifted/masked softmax 本身的不同执行路径和数值分布。

后续建议：

1. 不继续在当前阶段深挖 masked GEMM。Stage 6-B 已把 block1 从 v2 的 `1868.6ms` 拉到 `1512.0ms`，收益已经足够明确。
2. 如果还要继续优化 attention softmax，优先级应是：
   - 进一步减少 structural masked softmax 的分支/填零开销；
   - 做 SVE/近似 exp softmax；
   - 或在 Flash Attention 版本中从 tile 级跳过 masked 区域。
3. 当前更适合转向多 block 串联与真实 AdaLN/modulation 生成，把 Stage 6-C 的两块串联扩展到更接近完整 Swin backbone 的路径。

### 分析 Stage 6-B v2 / Stage 6-C v1：串联正确性健康，6-B 诊断聚合口径修复

已读取：

```text
logs_nova/stage6-b/v2.log
logs_nova/stage6-c/v1.log
```

Stage 6-B v2 结论：

1. 正确性仍健康，block0 与 block1 的 `wm_block_output_vs_py` 没有 nonfinite。
2. block1 仍比 block0 慢，主要仍在 attention softmax：

```text
block0:
  attn_softmax_thread_avg = 416.207 ms
  attn_core_wall          = 502.550 ms
  block_total_wall        = 1353.093 ms

block1:
  attn_softmax_thread_avg = 816.350 ms
  attn_core_wall          = 983.716 ms
  block_total_wall        = 1868.600 ms
```

3. 本轮日志中的负载均衡/exp 分布诊断无效：

```text
attn_softmax_thread_min = 0
attn_softmax_thread_max = 0
attn_masked_slices      = 0
softmax_exp_arg_diag    sampled=0
```

这与语义矛盾，因为奇数块理论上应有 `16 * 24 = 384` 个 masked window-head slices。原因是 `run_sme_block_flow_window_major()` 内部用 `accumulate_pipeline()` 聚合每轮 timing，而之前 `accumulate_pipeline()` 没有把 `softmax_thread_min/max`、`masked_slices` 和 `softmax_diag` 从 `PipelineTimings` 传到 `BlockTimings`，导致最终打印值全为默认值。

已修复：

- `run_sme_full_flow()` 现在会把 `run_attention_core_sme()` 返回的诊断字段写入 `PipelineTimings`：
  - `softmax_thread_min_ms`
  - `softmax_thread_max_ms`
  - `masked_slices`
  - `softmax_diag`
- `accumulate_pipeline()` 现在会聚合：
  - `softmax_thread_min_ms`
  - `softmax_thread_max_ms`
  - `masked_slices`
  - `softmax_diag`
- `scale_pipeline()` 现在会缩放：
  - `softmax_thread_min_ms`
  - `softmax_thread_max_ms`
  - `masked_slices`
- Stage 6-B banner 明确输出：

```text
softmax_impl=nomask_fast_path+shifted_last_row_skip_masked_cols; attention_schedule=round_robin
```

- softmax 诊断采样改成只在采样行进入诊断分支，普通行继续使用无诊断 tight loop。这样避免 v2 中“每个元素都做采样判断”的额外开销污染 softmax 性能。

因此需要重跑 Stage 6-B，建议日志命名为：

```bash
FUXI_NOVA_LOG_NAME=v3.log scripts/run_stage6b.sh
```

Stage 6-C v1 结论：

Stage 6-C 串联路径成功。它不读取 PyTorch block1 input，而是直接使用 Nova block0 输出作为 Nova block1 输入。

正确性：

```text
chain_block0_vs_py:
  rmse/ref_std = 0.291194%
  mean_abs     = 0.001351
  rmse         = 0.004067
  p99_abs      = 0.017801
  nonfinite    = 0

chain_block1_vs_py:
  rmse/ref_std = 0.378509%
  mean_abs     = 0.002428
  rmse         = 0.006547
  p99_abs      = 0.027919
  nonfinite    = 0
```

相对于单独 block1 的 `rmse/ref_std≈0.320475%`，串联 block1 上升到 `0.378509%`，有正常的误差累计，但没有明显失控。这与用户此前在 FuxiCpp 中观察到“30 个 Swin block 后相对误差上升 1 到 2 个数量级”的经验一致：两块串联只出现温和误差放大，可以接受。

性能：

```text
stage6c_block0_nonshifted:
  attn_total       = 699.449 ms
  ffn_total        = 642.881 ms
  block_total_wall = 1376.914 ms

stage6c_block1_shifted_chained:
  attn_total       = 1229.389 ms
  ffn_total        = 583.199 ms
  block_total_wall = 1856.520 ms

stage6c_chain_total_wall = 3233.445 ms
stage6c_sum_block_wall   = 3233.435 ms
```

判断：

1. `stage6c_chain_total_wall` 与 `stage6c_sum_block_wall` 几乎完全一致，说明串联 wrapper 本身没有额外开销。
2. Stage 6-C 可以作为后续 30-block Swin backbone 的直接雏形：数据已经能在 WindowMajor canonical layout 中跨 block 传递。
3. 下一步如果继续推进生产路径，应优先把 block 串联从 2 blocks 扩展到更多 blocks，并逐步替换 PyTorch dump modulation/AdaLN 来源。

### 实现 Stage 6-B 诊断增强与 Stage 6-C 双块串联 bench

本轮在 Stage 6-B 基础上同步加入两类诊断和一个新的串联测试。

Stage 6-B 调度与诊断增强：

1. `run_attention_core_sme()` 的 task 分配从连续 range 改为 round-robin：

```text
old:
  worker i handles contiguous task range
  odd block last-row masked windows are concentrated in tail workers

new:
  worker i handles task i, i+threads, i+2*threads, ...
  masked window-head slices are spread across workers
```

2. `AttentionTimings` 新增：

```text
softmax_thread_min_ms
softmax_thread_max_ms
masked_slices
softmax_diag
```

3. 日志新增：

```text
attn_softmax_thread_min
attn_softmax_thread_max
attn_softmax_thread_imbalance
attn_masked_slices
softmax_exp_arg_diag sampled/min/max/lt-20/lt-40/lt-80/lt-100/lt-700/masked_skipped
```

4. `softmax_exp_arg_diag` 采用采样统计，默认每 16 行、每 16 列采一个点，避免把诊断本身变成新的主要开销。

Stage 6-C 新增：

```text
PyTorch block0 input dump
  -> offline TokenMajor -> WindowMajor adapter
Nova WindowMajor block0
  -> Nova WindowMajor block1
  -> compare block0 output vs PyTorch block0 output
  -> compare block1 output vs PyTorch block1 output
```

关键语义：

- Stage 6-C 不读取 PyTorch block1 input 作为热路径输入。
- block1 的输入直接来自 Nova block0 的 bf16 输出。
- 这用于验证相邻 block 串联时，bf16/SME 数值误差是否会明显放大，并给 30-block backbone 的 production-like wall time 做更可靠估计。

新增命令：

```bash
cd ~/shy/fuxi_nova
source kp.sourceme
scripts/run_stage6b.sh
scripts/run_stage6c.sh
```

Stage 6-C 等价手动命令：

```bash
scripts/compile.sh block_dump_flow_bench

numactl --physcpubind=0-35 --localalloc \
  ./build-stage5-block/block_dump_flow_bench \
  stage6c dump/stage5_block/py_ref/latest . 3 1 36 64 scalar
```

预期读取方式：

- Stage 6-B 重点看 block1 的 `attn_softmax_thread_avg` 是否下降，以及 `attn_softmax_thread_imbalance` 是否接近 1。
- 如果 round-robin 后 block1 softmax 仍显著慢于 block0，说明主要原因不是 tail worker 不均衡，而更可能是 logits 分布或 scalar exp 路径。
- Stage 6-C 重点看：
  - `chain_block0_vs_py`
  - `chain_block1_vs_py`
  - `stage6c_chain_total_wall`
  - block0/block1 各自 attention 与 FFN 分项。

本地验证：

```text
c++ -std=c++17 ... -DFUXI_NOVA_ENABLE_SME=1 -fsyntax-only fuxi_nova/bench/sme_attention_full_flow_bench.cpp
cmake --build fuxi_nova/build-stage5-local --target block_dump_flow_bench -j 8
bash -n fuxi_nova/scripts/run_stage6a.sh fuxi_nova/scripts/run_stage6b.sh fuxi_nova/scripts/run_stage6c.sh
FUXI_NOVA_SKIP_BUILD=1 FUXI_NOVA_BUILD_DIR=build-stage5-local FUXI_NOVA_BLOCKS=1 \
  FUXI_NOVA_LOG_DIR=/private/tmp/fuxi_nova_stage6b_test \
  FUXI_NOVA_LOG_NAME=smoke3.log \
  fuxi_nova/scripts/run_stage6b.sh
FUXI_NOVA_SKIP_BUILD=1 FUXI_NOVA_BUILD_DIR=build-stage5-local \
  FUXI_NOVA_LOG_DIR=/private/tmp/fuxi_nova_stage6c_test \
  FUXI_NOVA_LOG_NAME=smoke.log \
  fuxi_nova/scripts/run_stage6c.sh
git -C fuxi_nova diff --check
```

验证结果：

- C++ 语法检查通过。
- 本地非 SME `block_dump_flow_bench` 编译通过。
- Stage 6-B 和 Stage 6-C smoke 都能正确打印新 banner，并在 `SME=OFF` 下加载大 dump 前提前退出。
- shell 语法检查与 `diff --check` 通过。

### 分析 Stage 6-B v1：跳过 masked softmax 有效但不是主瓶颈，QK/PV 中跳过 mask 的收益上限有限

已读取 `logs_nova/stage6-b/v1.log`，并与 `logs_nova/stage6-a/v1.log` 对比。

Stage 6-B 正确性仍健康：

```text
block0:
  wm_block_output_vs_py rmse/ref_std = 0.291194%
  nonfinite = 0

block1:
  wm_block_output_vs_py rmse/ref_std = 0.320475%
  nonfinite = 0
```

Stage 6-B 相比 Stage 6-A：

```text
block0:
  attn_softmax_thread_avg 420.254 -> 435.204 ms
  attn_core_wall          514.264 -> 527.642 ms
  block_total_wall       1387.840 -> 1385.533 ms

block1:
  attn_softmax_thread_avg 756.143 -> 682.188 ms
  attn_core_wall          871.275 -> 813.758 ms
  attn_total             1062.373 -> 1008.778 ms
  block_total_wall       1793.480 -> 1692.479 ms
```

判断：

1. Stage 6-B 的 structural mask softmax 有效果：block1 softmax 降低约 `74ms`，attention core 降低约 `58ms`，block 总时间降低约 `101ms`。
2. 但提升没有把 block1 拉近 block0。Stage 6-B 中 block1 的 `attn_softmax_thread_avg=682ms`，仍比 block0 的 `435ms` 高约 `247ms`。
3. 这说明 `exp(-100)` / dense mask 读写只是部分问题。剩余差异更可能来自：
   - block1 经过前一块输出后 logits 分布更宽，softmax 内自然产生更多很小的 `exp(x-row_max)`，仍可能触发较慢的 exp/subnormal 路径；
   - `run_attention_core_sme()` 按连续 task range 静态分配，最后一行 masked windows 位于最后 384 个 window-head task，可能集中到最后几个 worker；
   - 当前 softmax 仍是 `std::exp(double)` + 标量 bf16 转换，整体本来就是 attention core 的主瓶颈。

关于“能否在矩阵乘中不计算被 mask 掉的 S/P 值”：

1. 如果只是在当前 dense SME GEMM micro-kernel 内对单个输出元素加 predicate，基本不值得。当前 `gemm_4za_packed(640,640,64)` 会按固定 tile 计算完整 dense S；对局部元素做谓词通常不能减少 `svmopa` 外积指令数量，只会增加边界判断、predicate 构造和 store 复杂度。
2. 但从 mask 结构上看，被 mask 的元素不是随机稀疏，而是两个大矩形：

```text
upper rows 0..324  mask cols 325..624
lower rows 325..624 mask cols 0..324
```

因此理论上存在 tile/block 级跳过的空间：把最后一行 masked windows 拆成两个独立 attention group，分别计算 `325x325` 与 `300x300` 的 QK/PV，跨组块直接为 0。
3. 这个 block-sparse/分组 attention 的工程代价较高，因为 `325/300` 都不是当前 SME kernel 友好的对齐尺寸，需要额外 padding、tail 或专门 kernel；而且 masked windows 只占 `16/128 = 12.5%`。
4. 即使最后一行 windows 内能完美跳过约一半 QK/PV，摊到整个 block 的 QK/PV 计算也只有约 `6.25%` 的理论节省。考虑 padding 和当前真正瓶颈在 scalar softmax，总体收益大概率有限。

后续建议：

1. 不建议立刻在 dense SME GEMM 内做元素级 predicate mask。它复杂度高，收益不稳，论文叙述也容易变成底层细节而非主线优化。
2. 如果要研究“计算阶段跳过 mask”，更合理的实验是单独做一个 `masked_last_row_grouped_attention` microbench：只对最后一行 windows 使用两组 dense attention，对比当前 dense masked attention。它能回答 block-sparse 思路的收益上限，但不应阻塞全模型投产。
3. 短期更值得做的是 softmax 诊断与调度诊断：
   - 统计 block0/block1 的 exp argument 分布，例如 `< -80`、`< -100`、`< -700` 的比例。
   - 打印 attention worker 的 per-thread softmax time，确认是否存在最后几个 worker 明显更慢。
   - 若存在调度不均，改 `run_attention_core_sme()` 的 task 分配为 round-robin 或按 window/head 交错。

### 实现 Stage 6-B：固定结构 masked softmax 跳过被 mask 元素

根据 Stage 6-A v1 的分析，奇数块主要慢在 masked softmax。Stage 6-B 在不改变 dump、权重、WindowMajor block 数据流和 HBM/Fast-SiLU 设置的前提下，只替换 softmax mask 实现。

原 Stage 6-A masked softmax：

```text
for every row, col:
  value = exp(logit * scale + dense_mask[row,col] - row_max)
```

问题是被 mask 的元素加 `-100` 后仍会计算 `exp(-100)`、写 `float scratch`、参与后续读写和 bf16 转换，容易产生 FP32 subnormal 中间值。

Stage 6-B 新实现：

```text
softmax_valid_bf16_nomask()
  无 mask 路径，不读 mask，不保留 mask 分支。

softmax_valid_bf16_shifted_last_row_mask()
  利用 shifted odd block mask 的固定结构：
    local row 0..12  只 attend local col row 0..12
    local row 13..24 只 attend local col row 13..24
  被 mask 的 columns 直接写 bf16 zero，不计算 exp(-100)。
```

代码变更：

- `bench/sme_attention_full_flow_bench.cpp`：
  - 新增 `softmax_valid_bf16_nomask()`。
  - 新增 `softmax_valid_bf16_shifted_last_row_mask()`。
  - `softmax_valid_bf16()` 变成 dispatch：`mask == nullptr` 走无 mask 专用路径，否则走 shifted-last-row 专用路径。
  - 新增 `stage6b` mode alias，banner 输出 `softmax_impl=nomask_fast_path+shifted_last_row_skip_masked_cols`。
- `scripts/run_stage6a.sh`：
  - 新增 `FUXI_NOVA_MODE` 和 `FUXI_NOVA_RUN_LABEL` 覆盖项。
- `scripts/run_stage6b.sh`：
  - 新增 Stage 6-B 默认运行脚本，默认使用 `stage6b` mode，日志写入 `../logs_nova/stage6-b/v1.log`。

推荐目标机运行：

```bash
cd ~/shy/fuxi_nova
source kp.sourceme
scripts/run_stage6b.sh
```

等价手动命令：

```bash
scripts/compile.sh block_dump_flow_bench

numactl --physcpubind=0-35 --localalloc \
  ./build-stage5-block/block_dump_flow_bench \
  stage6b dump/stage5_block/py_ref/latest . 0 3 1 36 64 scalar

numactl --physcpubind=0-35 --localalloc \
  ./build-stage5-block/block_dump_flow_bench \
  stage6b dump/stage5_block/py_ref/latest . 1 3 1 36 64 scalar
```

预期观察：

1. `wm_block_output_vs_py` 应与 Stage 6-A 基本一致，因为 `exp(-100)` 在 bf16 概率输出下等价于 0 或极小值。
2. block1 的 `attn_softmax_thread_avg` 应明显下降。如果仍显著慢于 block0，下一步应检查 `run_attention_core_sme()` 的静态连续 task 分配，因为最后一行 masked windows 会集中在最后几个 worker 上。
3. 该实现思路可迁移到后续 Flash Attention：不要物化 dense mask，也不要对 masked tile 做 exp，而是在 tile/column range 层面直接跳过。

本地验证：

```text
c++ -std=c++17 ... -DFUXI_NOVA_ENABLE_SME=1 -fsyntax-only fuxi_nova/bench/sme_attention_full_flow_bench.cpp
cmake --build fuxi_nova/build-stage5-local --target block_dump_flow_bench -j 8
bash -n fuxi_nova/scripts/run_stage6a.sh fuxi_nova/scripts/run_stage6b.sh
FUXI_NOVA_SKIP_BUILD=1 FUXI_NOVA_BUILD_DIR=build-stage5-local FUXI_NOVA_BLOCKS=1 \
  FUXI_NOVA_LOG_DIR=/private/tmp/fuxi_nova_stage6b_test \
  FUXI_NOVA_LOG_NAME=smoke.log \
  fuxi_nova/scripts/run_stage6b.sh
git -C fuxi_nova diff --check
```

验证结果：

- C++ 语法检查通过。
- 本地非 SME `block_dump_flow_bench` 编译通过。
- Stage 6-B smoke 能正确打印 `Stage6-B` banner，并在 `SME=OFF` 下加载大 dump 前提前退出。
- shell 语法检查与 `diff --check` 通过。

### 分析 Stage 6-A v1：WindowMajor 正确性通过，奇数块瓶颈集中在 masked softmax

已读取 `logs_nova/stage6-a/v1.log`。Stage 6-A 的正确性与 Stage 5-A 完全一致，说明 WindowMajor canonical block path 的语义成立：

```text
block0:
  wm_block_output_vs_py rmse/ref_std = 0.291194%
  nonfinite = 0

block1:
  wm_block_output_vs_py rmse/ref_std = 0.313574%
  nonfinite = 0
```

性能与 Stage 5-A 基本同一量级，但 Stage 6-A 口径更接近生产路径：PyTorch dump 的 TokenMajor/WindowMajor 适配只离线打印，不计入 `block_total_wall`。

Stage 6-A v1 关键分项：

```text
wm_block0_nonshifted:
  attn_core_wall          514.264 ms
  attn_softmax_thread_avg 420.254 ms
  attn_total              697.430 ms
  block_total_wall       1387.840 ms

wm_block1_shifted:
  wm_shift_permutation      4.719 ms
  attn_core_wall          871.275 ms
  attn_softmax_thread_avg 756.143 ms
  attn_total             1062.373 ms
  wm_unshift_permutation    4.336 ms
  block_total_wall       1793.480 ms
```

判断：

1. 奇数块比偶数块慢主要不是 WindowMajor shift/unshift。两次 permutation 合计约 `9.1ms`，不足以解释约 `405.6ms` 的 block 差异。
2. 主要差异集中在 attention core，尤其是 `attn_softmax_thread_avg`：block1 比 block0 多约 `335.9ms`。
3. 当前 mask 确实包含在 softmax 内。代码路径是 `softmax_valid_bf16(logits, mask, probs, scratch)`，对 masked window 逐元素执行：

```text
row_max = max(logit * scale + mask)
value   = exp(logit * scale + mask - row_max)
scratch[col] = float(value)
dst[col] = bf16(scratch[col] / row_sum)
```

4. 当前实现没有跳过被 mask 的元素，而是给它们加 `-100.0f` 后照常计算 `exp()`、写 scratch、参与归一化循环和 bf16 转换。
5. 奇数块只有最后一行 latitude windows 需要 mask：`16 / 128 = 12.5%` window，`384 / 3072 = 12.5%` window-head slices。每个 masked slice 的有效 mask 非零项为 `195000 / 390625 ≈ 49.9%`。理论上，如果 mask 只是一次额外加法和读 mask，不应让全 block softmax 从 `420ms` 增长到 `756ms`。
6. 更可能的放大因素是 `-100` mask 产生大量极小概率：`exp(-100) ≈ 3.7e-44`，写入 `float scratch` 后属于 FP32 subnormal 范围。masked slice 中约一半元素会走这种路径，随后还会被读出、转 double、归一化、再转 bf16。目标机如果没有对 FP32 subnormal 做高效 flush-to-zero，这部分开销会非常大。

后续优化方向：

1. 把 softmax 拆成 `nomask` 和 `shifted_last_row_mask` 两个专门实现，避免在无 mask 路径内保留 mask 分支。
2. 对 `shifted_last_row_mask` 不再使用通用 mask 矩阵，而是利用已知结构：local latitude token 按 `0..324` 和 `325..624` 分成两组，row 只对同组 col 做 max/sum/exp，跨组 col 直接写 `0`。
3. 这等价于把 mask 当成 `-inf`。在当前 bf16 输出下，与 `-100` 的差异应为 0 或极小，因为 `exp(-100)` 低于 bf16 可表达范围，最终概率会被舍入为 0。
4. 下一步建议先做 Stage 6-B：specialized masked softmax。目标是让 block1 的 `attn_softmax_thread_avg` 接近 block0，至少消除大部分 `+335ms` 差异。

## 2026-05-17

### 实现 Stage 6-A：WindowMajor canonical SwinBlock bench

在 Stage 5-A 完整 `SwinBlock.forward` 对拍通过后，新增 Stage 6-A，用于把 block 热路径从 PyTorch 对拍边界的 TokenMajor 调整为 Nova 生产路径更合理的 WindowMajor canonical layout。

Stage 6-A 数据流：

```text
PyTorch TokenMajor block_input dump
  -> offline TokenMajor -> WindowMajor adapter, not counted
WindowMajor block_input [128,625,1536]
  -> RMSNorm/scale1
  -> optional WindowMajor shift, odd blocks only
  -> SME Attention + Wo
  -> optional WindowMajor unshift, odd blocks only
  -> gate1 residual
  -> RMSNorm/scale2
  -> SME FFN
  -> gate2 residual
  -> WindowMajor block_output
  -> compare PyTorch block_output converted to WindowMajor
```

关键决策：

1. 继续复用 Stage 5-A 的 PyTorch dump 和权重，不重新定义 dump 资产。
2. `TokenMajor -> WindowMajor` 只在加载 dump 后离线执行，日志输出 `offline_token_to_window_input_bf16/input_f32/ref_f32`，不计入 `block_total_wall`。
3. 偶数块热路径不再包含 TokenMajor/WindowMajor 往返。
4. 奇数块 shift 不经过 TokenMajor，而是直接在 WindowMajor 内做 permutation：
   - pre-attention gather 等价于 PyTorch `torch.roll(x, shifts=(-12,-12))` 后 window partition。
   - post-attention scatter 等价于 PyTorch reverse roll `torch.roll(..., shifts=(12,12))`。
5. HBM 和 Fast-SiLU 继续关闭。Stage 6-A 先回答 canonical layout 对 block 热路径口径的影响，不把 memory-tier policy 和 elementwise 近似混进同一个实验。

代码变更：

- `bench/sme_attention_full_flow_bench.cpp` 新增 `window_block` / `wm_block` / `stage6a` mode。
- 新增 `run_token_major_to_window_major_adapter<T>()`，用于 dump 输入和 reference 输出的离线 layout 适配。
- 新增 `run_window_major_to_shifted_window_major()` 和 `run_shifted_window_major_to_window_major()`，用于奇数块的 WindowMajor shift/unshift。
- 新增 `run_sme_block_flow_window_major()`，复用已有 SME Attention+Wo 与 SME FFN 路径，但 block 内保持 WindowMajor。
- 新增 `print_window_major_block_variant()`，单独打印 `wm_shift_permutation`、`wm_unshift_permutation`、Attention、FFN 和 residual 分项。
- 新增 `scripts/run_stage6a.sh`，默认编译 `block_dump_flow_bench`，依次运行 block0/block1，并将日志写到 `../logs_nova/stage6-a/v1.log`。

推荐目标机运行：

```bash
cd ~/shy/fuxi_nova
source kp.sourceme
scripts/run_stage6a.sh
```

等价手动命令：

```bash
scripts/compile.sh block_dump_flow_bench

numactl --physcpubind=0-35 --localalloc \
  ./build-stage5-block/block_dump_flow_bench \
  window_block dump/stage5_block/py_ref/latest . 0 3 1 36 64 scalar

numactl --physcpubind=0-35 --localalloc \
  ./build-stage5-block/block_dump_flow_bench \
  window_block dump/stage5_block/py_ref/latest . 1 3 1 36 64 scalar
```

本地验证：

```text
c++ -std=c++17 ... -fsyntax-only fuxi_nova/bench/sme_attention_full_flow_bench.cpp
cmake --build fuxi_nova/build-stage5-local --target block_dump_flow_bench -j 8
./fuxi_nova/build-stage5-local/block_dump_flow_bench window_block dump/missing . 0 1 0 1 64 scalar
./fuxi_nova/build-stage5-local/block_dump_flow_bench window_block dump/missing . 1 1 0 1 64 scalar
bash -n fuxi_nova/scripts/run_stage6a.sh
git -C fuxi_nova diff --check
```

验证结果：

- C++ 语法检查通过。
- 本地非 SME `block_dump_flow_bench` 编译通过。
- block0/block1 的 Stage 6-A mode 在 `SME=OFF` 本地构建下能正确打印 banner，并在加载大 dump 前提前退出。
- 新增运行脚本 shell 语法检查通过。

### 新增 Nova 目标机编译脚本

新增 `scripts/compile.sh`，用于替代旧 `fuxi_cpp/scripts-shy/compile.sh` 的 Nova 编译入口。

设计目标：

1. 默认服务当前 1p Nova bench 开发，不引入旧 fuxi_cpp 中的 NUMA duplication。
2. 显式构建 bench target，避免 `FUXI_NOVA_BUILD_BENCH=OFF` 导致 `gmake: no rule to make target ...`。
3. 默认选择 HPCKit g++，并在 CMake 配置前检查编译器是否接受 `-march=armv9-a+sme`，避免 CMake cache 或 MPI wrapper 静默选到不支持 SME 的系统编译器。
4. 保留后续 16p/MPI 入口，但默认不启用。未来如果需要 MPI wrapper，可用 `FUXI_NOVA_USE_MPI_CXX=1` 显式切换。

默认配置：

```text
build dir     = build-stage5-block
target        = block_dump_flow_bench
SME           = ON
SVE           = OFF
KBLAS         = OFF
NUMA/HBM      = OFF
FAST_SILU     = OFF
OpenMP bench  = OFF
SME OpenMP kernels = OFF
```

常用命令：

```bash
source kp.sourceme
scripts/compile.sh

scripts/compile.sh attention_dump_flow_bench
scripts/compile.sh block_dump_flow_bench ffn_dump_flow_bench
FUXI_NOVA_TARGETS=all scripts/compile.sh
```

重要环境变量：

```text
FUXI_NOVA_BUILD_DIR
FUXI_NOVA_TARGETS
FUXI_NOVA_CXX_COMPILER
FUXI_NOVA_USE_MPI_CXX
FUXI_NOVA_ENABLE_SME
FUXI_NOVA_ENABLE_SVE
FUXI_NOVA_ENABLE_KBLAS
FUXI_NOVA_ENABLE_NUMA
FUXI_NOVA_ENABLE_FAST_SILU
FUXI_NOVA_CLEAN
FUXI_NOVA_CMAKE_EXTRA_ARGS
```

本地验证：

```text
bash -n fuxi_nova/scripts/compile.sh
FUXI_NOVA_ENABLE_SME=OFF FUXI_NOVA_BUILD_DIR=build-compile-script-local fuxi_nova/scripts/compile.sh block_dump_flow_bench
```

验证结果：

- shell 语法检查通过。
- 本地非 SME `block_dump_flow_bench` 编译通过。

### 分析 Stage 5-A v1：SwinBlock dump bench 正确性通过，reorder 计入口径需区分

已读取 `logs_nova/stage5-a/v1.log`。本轮验证 block0 与 block1 的完整 `SwinBlock.forward` 边界：

```text
block_input
  -> RMSNorm/scale1
  -> TokenMajor -> WindowMajor, odd block includes cyclic shift
  -> SME Attention + Wo
  -> WindowMajor -> TokenMajor, odd block includes reverse shift
  -> gate1 residual
  -> RMSNorm/scale2
  -> SME FFN
  -> gate2 residual
  -> compare block_output
```

正确性结果：

```text
block0_nonshifted:
  block_output_vs_py rmse/ref_std = 0.291194%
  mean_abs = 0.001351
  rmse     = 0.004067
  p99_abs  = 0.017801
  nonfinite = 0

block1_shifted:
  block_output_vs_py rmse/ref_std = 0.313574%
  mean_abs = 0.001975
  rmse     = 0.005424
  p99_abs  = 0.022566
  nonfinite = 0
```

性能分项：

```text
block0_nonshifted:
  norm1_rms_scale          9.180 ms
  token_to_windows_shift   4.585 ms
  attn_total             701.580 ms
  windows_to_token_unshift 4.300 ms
  residual1_gate           5.531 ms
  norm2_rms_scale          9.102 ms
  ffn_total              676.384 ms
  residual2_gate           5.415 ms
  block_total_wall      1421.428 ms

block1_shifted:
  norm1_rms_scale          9.290 ms
  token_to_windows_shift   4.523 ms
  attn_total            1149.804 ms
  windows_to_token_unshift 4.281 ms
  residual1_gate           5.523 ms
  norm2_rms_scale          9.225 ms
  ffn_total              685.997 ms
  residual2_gate           5.488 ms
  block_total_wall      1879.729 ms
```

结论：

1. Stage 5-A 的 block-level 正确性健康。block0/block1 都没有 nonfinite，`rmse/ref_std` 约 `0.29%~0.31%`，符合当前 bf16/SME 路径预期。
2. 当前 `block_total_wall` 明确包含 `TokenMajor -> WindowMajor` 和 `WindowMajor -> TokenMajor` 两次转换。对应日志项是：
   - `token_to_windows_shift`
   - `windows_to_token_unshift`
3. 这两项在当前对拍 bench 中主要是为了适配 PyTorch dump 的 block 边界。PyTorch 的 `SwinBlock.forward` 输入/输出是 token-major `[80000,1536]`，而 Nova Attention 内部需要 window-major `[128,625,1536]`。
4. 如果后续 Nova canonical hidden layout 设为 window-major，那么偶数 block 的 `token_to_windows_shift` 不应作为最终生产热路径的一部分；它只是 Stage 5-A 为了从 PyTorch token-major dump 进入 Nova attention layout 做的对拍适配。
5. 奇数 block 仍然需要 shift 语义，但不一定要做完整 token-major 中间态。最终生产路径应实现为 `window-major -> shifted-window-major` 的 permutation，或者在 attention window gather 阶段直接按 shifted 坐标读取。这样可以避免 `WindowMajor -> TokenMajor -> WindowMajor` 的往返。
6. 当前两次 layout 转换约 `8.8ms/block`，相对 block 总耗时占比不大，但 30 个 block 累积约 `260ms` 量级；更重要的是它代表一种应避免扩散的 layout 边界。如果全模型都坚持 window-major canonical，可以降低未来模块间 reorder 风险。

阶段性决策：

1. Stage 5-A 继续作为 correctness bench 保留 token-major dump 边界，不修改。
2. 后续 production path 应把 hidden canonical layout 定为 window-major，并把 Stage 5-A 中的 token/window 转换标注为 dump adapter，不纳入最终生产路径口径。
3. 下一步如果继续推进 block-level production，应新增一个 window-major block bench：输入先离线/一次性从 PyTorch dump 转成 window-major，block 内部保持 window-major；偶数块不做 token reorder，奇数块只做 shifted window permutation。

### 实现 Stage 5-A：SwinBlock production dump bench

新增一个完整 `SwinBlock.forward` 级别的 production dump bench，用于把 Stage 3.6 Attention 和 Stage 4-A/4-B FFN 串到同一个 block 边界中验证：

```text
block_input [80000,1536]
  -> RMSNorm(norm1) * (1 + scale1)
  -> cyclic shift + window_partition
  -> SME QKV/RoPE/Attention/Wo
  -> window_reverse + reverse cyclic shift
  -> x + gate1 * attention
  -> RMSNorm(norm2) * (1 + scale2)
  -> SME SwiGLU_FFN
  -> x + gate2 * ffn
  -> compare block_output [80000,1536]
```

修改 `fuxi_py/model.py`：

- 新增 `NovaDumpManager.wants_block_full(block_index)`。
- 支持 selector：
  - `block`
  - `block0.block`
  - `block00.block`
- 在 `SwinBlock.forward` 边界 dump：
  - `200+10*block`: `blockXX_block_input_f32_BlockTokenMajor_80000x1536.bin`
  - `201+10*block`: `blockXX_block_modulation_f32_BlockModulation_4x1536.bin`
  - `202+10*block`: `blockXX_block_output_f32_BlockTokenMajor_80000x1536.bin`
- modulation dump 的 4 行顺序固定为：
  - `scale1`
  - `gate1`
  - `scale2`
  - `gate2`

修改 `tools/export_attn_weights.py`：

- `--include` 新增 `block`。
- `--include block` 导出：
  - `decoder_layers_${block}_norm1_weight.bin`
  - `decoder_layers_${block}_norm2_weight.bin`
- 推荐 Stage 5-A 使用：

```bash
python3 tools/export_attn_weights.py \
  --ckpt ../fuxi_py/model/fuxi.pt \
  --out-root . \
  --blocks 0 1 \
  --include attn ffn block \
  --dtype both
```

修改 `bench/sme_attention_full_flow_bench.cpp`：

- 新增 `block_dump` / `block` mode。
- 新增 CMake target：

```text
block_dump_flow_bench
```

运行方式：

```bash
./build-stage5-block/block_dump_flow_bench \
  block dump/stage5_block/py_ref/latest . 0 3 1 36 64 scalar
```

Stage 5-A shift 语义：

- 偶数 block：不 shift，不使用 mask。
- 奇数 block：先执行等价于 PyTorch `torch.roll(x, shifts=(-12,-12), dims=(H,W))` 的 cyclic shift，再做 window partition。
- 奇数 block attention mask 只作用于最后一行 latitude windows；longitude 方向自然回绕，不做列方向窗口 mask。
- attention 输出后先 window reverse，再执行反向 cyclic shift，等价于 PyTorch `torch.roll(..., shifts=(12,12), dims=(H,W))`。

当前 Stage 5-A 有意保留的边界：

- AdaLN 本身暂不在 C++ 中计算，`scale1/gate1/scale2/gate2` 从 PyTorch dump 读取。这可以先隔离验证 block 数据流、shift、attention、FFN、residual。
- HBM 暂不启用，避免把 correctness/debug 和 memory-tier policy 混在一起。
- Fast-SiLU 默认关闭，沿用 Stage 4-B 结论。

新增上传脚本：

- `tools/upload_stage5_block_assets.sh`

本地验证：

```text
cmake -S fuxi_nova -B fuxi_nova/build-stage5-local ...
cmake --build fuxi_nova/build-stage5-local --target block_dump_flow_bench
PYTHONPYCACHEPREFIX=/private/tmp/fuxi_nova_pycache python3 -m py_compile ...
./fuxi_nova/build-stage5-local/block_dump_flow_bench block dump/missing . 0 1 0 1 64 scalar
```

结果：

- 本地非 SME 编译通过。
- Python dump/export 脚本语法检查通过。
- 非 SME smoke run 能正确打印 Stage 5-A banner 并在 SME=OFF 时提前退出。

### 分析 Stage 4-B v1：FFN HBM / Fast-SiLU ablation 收益有限

已读取 `logs_nova/stage4-b/v1.log`。本轮只覆盖 block0，构建配置为：

```text
SME=ON
NUMA=ON
threads=36
m_block=64
repeat=3
warmup=1
numactl --physcpubind=0-35 --localalloc
```

reference SiLU + 不同 memory policy 的结果：

```text
policy       w1 ms    w3 ms    gate ms  w2 ms    total ms  vs ddr
ddr          165.600  156.170  156.527  252.750  731.049   baseline
hbm_w1       149.623  147.227  158.117  244.862  699.831   -4.27%
hbm_w3       149.407  149.321  154.146  262.249  715.124   -2.18%
hbm_w1w3     167.172  164.490  153.451  250.722  735.837   +0.65%
hbm_output   147.232  147.063  153.556  232.021  679.874   -7.00%
hbm_all      162.361  151.817  153.553  233.154  700.887   -4.13%
```

fast-SiLU 结果：

```text
policy       silu_impl    gate ms  total ms  vs reference ddr
ddr          fast_poly5   216.422  751.700   +2.82%
hbm_w1w3     fast_poly5   217.404  736.880   +0.80%
```

正确性结论：

```text
reference_exp:
  ffn_output_vs_py rmse/ref_std = 0.283117%
  nonfinite = 0

fast_poly5:
  ffn_output_vs_py rmse/ref_std = 0.283118%
  nonfinite = 0
```

分析结论：

1. Stage 4-B 的正确性仍然健康，HBM 与 fast-SiLU 都没有引入 NaN 或明显误差放大。
2. 原位 gate 主要降低内存占用，不应期待明显降低热路径时间。它把独立 `gated` buffer 替换成复用 `W1` output，但 gate 阶段的主要访问量仍然是读 `W1`、读 `W3`、写 gated，W2 阶段也仍然需要读 gated。
3. `hbm_output` 是本轮最好的单项策略，主要收益体现在 `w2_projection` 从 `252.750ms` 降到 `232.021ms`。这说明 W2 的 output store 有一定带宽/写回压力，放到 HBM 可以缓解一部分。
4. 之前预期最有价值的 `hbm_w1w3` 本轮没有收益，反而 `+0.65%`。这说明当前 FFN 不是简单的 “W1/W3 intermediate 放 HBM 就会更快” 的模型：W1/W3 projection 写 HBM、gate 读写 HBM、W2 读 HBM 的收益和代价基本抵消。
5. `silu_gate` 在 DDR/HBM 策略下基本稳定在 `153ms~158ms`，说明当前 gate 更像是标量转换/exp/乘法开销主导，而不是单纯内存带宽主导。按 327,680,000 个 bf16 元素估算，gate 至少读写约 `1.875GiB`，`154ms` 仅对应约 `12GiB/s` 量级有效带宽，远低于机器可用 DDR/HBM 带宽，因此 HBM 很难直接加速当前 gate。
6. 当前 `fast_poly5` 不适合作为优化路径。它虽然保持了几乎相同的 FFN 输出误差，但 gate 从约 `156ms` 退化到约 `216ms`。原因大概率是 `floor/ldexp`、分支和标量多项式计算破坏了编译器向量化，实际指令开销高于系统 `std::exp(float)` 路径。

阶段性决策：

1. 保留 `FUXI_NOVA_ENABLE_NUMA` 和 runtime memory policy，因为 HBM 对 `output` 仍有可测的小幅收益，并且后续完整 block/full model ablation 需要这个开关。
2. 不把 `hbm_w1w3` 作为默认策略。当前最值得继续观察的是 `hbm_output` 和 `hbm_all`，但它们会影响 block 边界 layout/tier，需要在 block-level bench 中再判断。
3. 暂时不启用 `FUXI_NOVA_ENABLE_FAST_SILU`。后续如果继续优化 SiLU，应改为真正的 SVE/vector SiLU，或把 gate 与 W2 输入 packing/SME A-side packing 融合，而不是继续优化当前标量 `fast_poly5`。
4. 下一步更应该做 block-level dump bench，把 AdaLN、RMSNorm、Attention、FFN、residual 合成一个 SwinBlock 边界验证。单独 FFN ablation 已经说明 micro-level HBM 策略不足以决定最终全流程策略。

### 实现 Stage 4-B：FFN HBM / Fast-SiLU ablation

根据目标机固定 NUMA 布局：

```text
numa_domain = i
DDR node    = i
HBM node    = 16 + i
CPU range   = 38*i .. 38*i+37
```

Stage 4-B 在 Stage 4-A production dump FFN bench 上加入低风险 ablation，并确保相关编译选项可以迁移到后续完整 `src/` 路径：

```text
1. 原位 gate:
   W1 output buffer 直接被 SiLU(W1)*W3 覆盖为 gated。
   这是默认语义路径，不做编译选项。

2. HBM intermediate:
   通过 FUXI_NOVA_ENABLE_NUMA 编译选项开启 libnuma-backed allocation。
   运行时用 memory policy 选择哪些 FFN intermediate 放入 HBM。

3. Fast SiLU:
   通过 FUXI_NOVA_ENABLE_FAST_SILU 编译选项选择 reference_exp 或 fast_poly5 SiLU。
```

新增可复用组件：

- `include/fuxi_nova/runtime_allocator.h`
- `src/runtime_allocator.cpp`
- `include/fuxi_nova/activation.h`

`runtime_allocator` 提供：

```text
RuntimeMemoryTier::DDR
RuntimeMemoryTier::HBM
RuntimeBuffer<T>
allocate_runtime_bytes(...)
runtime_numa_enabled()
```

当 `FUXI_NOVA_ENABLE_NUMA=ON` 时，HBM allocation 使用 `numa_alloc_onnode(bytes, hbm_node)`；释放使用 `numa_free(ptr, bytes)`。当 `FUXI_NOVA_ENABLE_NUMA=OFF` 时，如果运行时请求 HBM，bench 会直接报错，不会静默回退 DDR。

`activation.h` 提供：

```text
silu_reference(x)  // std::exp stable path
silu_fast(x)       // range-reduced polynomial-exp approximation
silu_selected(x)   // controlled by FUXI_NOVA_ENABLE_FAST_SILU
```

CMake 新增选项：

```text
FUXI_NOVA_ENABLE_NUMA      默认 OFF
FUXI_NOVA_ENABLE_FAST_SILU 默认 OFF
```

`fuxi_nova_core` 会 public 传播：

```text
FUXI_NOVA_ENABLE_NUMA=0/1
FUXI_NOVA_ENABLE_FAST_SILU=0/1
```

这保证后续完整模型 `src` 可以复用同一套 allocator 和 activation 选择，而不是仅在 bench 内做临时宏。

`ffn_dump_flow_bench` 行为更新：

- banner 更新为 `Stage4-B production dump FFN HBM/SiLU ablation bench`。
- gate 改为默认原位执行：`W1` 输出 buffer 在 gate 阶段覆盖为 `gated`，W2 直接读取 `W1-as-gated`。
- 因为原位 gate 会覆盖 W1，`w1_proj_vs_f32_ref` 会在 timed run 后额外重算一次 W1 用于 sampled correctness，并打印 `w1_recompute_for_check`。这一步不计入 hot total。
- 输出新增：
  - `memory=...`
  - `numa_domain=...`
  - `ddr_node=...`
  - `hbm_node=...`
  - `build: SME=... NUMA=... FAST_SILU=... silu_impl=...`
  - `buffer_tiers: w1_gate=... w3=... output=... gate_alias=inplace_w1`

新增运行参数：

```text
ffn_dump_flow_bench dump \
  [dump_root] [weight_root] [block] [repeat] [warmup] [threads] [m_block] \
  [gate=scalar] \
  [memory=ddr|hbm_w1|hbm_w3|hbm_w1w3|hbm_output|hbm_all] \
  [numa_domain=0]
```

推荐 baseline 编译：

```bash
cmake -S . -B build-stage4b \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SVE=OFF \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF \
  -DFUXI_NOVA_ENABLE_NUMA=OFF \
  -DFUXI_NOVA_ENABLE_FAST_SILU=OFF
cmake --build build-stage4b --target ffn_dump_flow_bench -j $(nproc)
```

推荐 HBM 编译：

```bash
cmake -S . -B build-stage4b-hbm \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SVE=OFF \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF \
  -DFUXI_NOVA_ENABLE_NUMA=ON \
  -DFUXI_NOVA_ENABLE_FAST_SILU=OFF
cmake --build build-stage4b-hbm --target ffn_dump_flow_bench -j $(nproc)
```

推荐 fast-SiLU 编译：

```bash
cmake -S . -B build-stage4b-hbm-fast \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SVE=OFF \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF \
  -DFUXI_NOVA_ENABLE_NUMA=ON \
  -DFUXI_NOVA_ENABLE_FAST_SILU=ON
cmake --build build-stage4b-hbm-fast --target ffn_dump_flow_bench -j $(nproc)
```

推荐 domain0 sweep：

```bash
for policy in ddr hbm_w1 hbm_w3 hbm_w1w3 hbm_output hbm_all; do
  numactl --physcpubind=0-35 --localalloc \
    ./build-stage4b-hbm/ffn_dump_flow_bench \
    dump dump/stage4_a/py_ref/latest . 0 3 1 36 64 scalar ${policy} 0
done
```

预期最有价值的策略是 `hbm_w1w3`：

- `W1-as-gated` 放 HBM，使 gate 的 W1 read/write 和 W2 的 gated read 走 HBM。
- `W3` 放 HBM，使 gate 的 W3 read 走 HBM。
- `output` 仍保留 DDR，更接近后续 block boundary。

本地验证：

```text
cmake -S fuxi_nova -B fuxi_nova/build-stage4b-local ... -DFUXI_NOVA_ENABLE_NUMA=OFF -DFUXI_NOVA_ENABLE_FAST_SILU=OFF
cmake --build fuxi_nova/build-stage4b-local --target ffn_dump_flow_bench -j 8
./fuxi_nova/build-stage4b-local/ffn_dump_flow_bench dump

cmake -S fuxi_nova -B fuxi_nova/build-stage4b-fast-local ... -DFUXI_NOVA_ENABLE_NUMA=OFF -DFUXI_NOVA_ENABLE_FAST_SILU=ON
cmake --build fuxi_nova/build-stage4b-fast-local --target ffn_dump_flow_bench -j 8
./fuxi_nova/build-stage4b-fast-local/ffn_dump_flow_bench dump

c++ -std=c++17 -DFUXI_NOVA_ENABLE_SME=1 -DFUXI_NOVA_ENABLE_NUMA=0 -DFUXI_NOVA_ENABLE_FAST_SILU=1 -Ifuxi_nova/include -fsyntax-only fuxi_nova/bench/ffn_dump_flow_bench.cpp
```

验证结果：

- 本地非 SME baseline build 通过。
- 本地非 SME fast-SiLU build 通过，banner 正确打印 `FAST_SILU=ON silu_impl=fast_poly5`。
- SME=ON 语法检查通过。
- HBM/libnuma 路径需要目标机验证。

### 分析 Stage 4-A v1：production dump SwiGLU FFN 对拍通过

已读取 `logs_nova/stage4-a/v1.log`。本轮对 block0/block1 的真实 PyTorch FFN dump 执行：

```text
ffn_input [80000,1536]
  -> SME W1 projection [80000,4096]
  -> SME W3 projection [80000,4096]
  -> scalar SiLU(W1) * W3
  -> SME W2 projection [80000,1536]
  -> compare PyTorch ffn_output [80000,1536]
```

block0 correctness：

```text
input_quant_f32_bf16:
  rmse/ref_std = 0.165757%
  nonfinite    = 0

w1_proj_vs_f32_ref:
  rmse/ref_std = 0.216130%
  p99_abs      = 0.001664
  nonfinite    = 0

w3_proj_vs_f32_ref:
  rmse/ref_std = 0.188117%
  p99_abs      = 0.001635
  nonfinite    = 0

ffn_output_vs_py:
  rmse/ref_std = 0.283117%
  mean_abs     = 0.000303
  rmse         = 0.001010
  p99_abs      = 0.003386
  bad_abs>5e-2 = 1173 / 122880000
  bad_abs>1e-1 = 0 / 122880000
  nonfinite    = 0
```

block0 performance：

```text
w1_projection 163.157729 ms, 6.169692 TF/s
w3_projection 155.289358 ms, 6.482305 TF/s
silu_gate     154.323295 ms, 2123.334648 Melem/s
w2_projection 255.164498 ms, 3.945035 TF/s
full_total    727.936650 ms, 4.148574 TF/s
```

block1 correctness：

```text
input_quant_f32_bf16:
  rmse/ref_std = 0.164036%
  nonfinite    = 0

w1_proj_vs_f32_ref:
  rmse/ref_std = 0.210121%
  p99_abs      = 0.003775
  nonfinite    = 0

w3_proj_vs_f32_ref:
  rmse/ref_std = 0.190136%
  p99_abs      = 0.004408
  nonfinite    = 0

ffn_output_vs_py:
  rmse/ref_std = 0.275035%
  mean_abs     = 0.000389
  rmse         = 0.000697
  p99_abs      = 0.002769
  bad_abs>5e-2 = 0 / 122880000
  bad_abs>1e-1 = 0 / 122880000
  nonfinite    = 0
```

block1 performance：

```text
w1_projection 147.407370 ms, 6.828919 TF/s
w3_projection 144.732443 ms, 6.955130 TF/s
silu_gate     154.384542 ms, 2122.492285 Melem/s
w2_projection 273.473990 ms, 3.680909 TF/s
full_total    720.000415 ms, 4.194302 TF/s
```

结论：

- Stage 4-A correctness 可以判定通过。W1/W3 sampled projection vs f32 reference 的 `rmse/ref_std` 约 `0.19%~0.22%`，说明 FFN 权重导出、转置、SME GEMM 语义和输入 layout 对齐。
- 最终 `ffn_output_vs_py` 的 `rmse/ref_std` 只有 `0.28%` 左右，绝对误差很小，且 `nonfinite=0`。这个误差低于 Stage 3.6-A Attention+Wo，对 BF16 Nova vs FP32 PyTorch 来说非常健康。
- `max_rel/p99_rel` 仍会被 reference 近零元素放大，不作为主判据。FFN 输出判断继续以 `rmse/ref_std`、`p99_abs`、`bad_abs`、`nonfinite` 为主。
- 性能上 block0/block1 全流程都约 `720ms`。W1/W3 每个约 `145~163ms`，W2 约 `255~273ms`，scalar SiLU gate 稳定约 `154ms`。当前 FFN v0 的主要可优化点是：
  - W2 GEMM 明显比 W1/W3 慢，虽然 FLOPs 相同，可能与 `K=4096,N=1536` 的 kernel/cache 行为、A-side gated intermediate 访存、或 packed-B 访问形态有关。
  - scalar SiLU gate 占全流程约 `21%`，后续可做 SVE/Fast-SiLU gate 版本。
  - v0 同时物化 `W1/W3/gated` 三个 625MiB 中间 buffer，内存写读量高；下一步 HBM/alias ablation 很有价值。

工作重心判断：

- Attention 和 FFN 两个最大重复子模块都已经通过 production dump correctness，可以进入 block-level glue 的前置准备。
- 短期建议先做 Stage 4-B：FFN HBM/alias/SVE gate ablation。目标不是重新设计 streaming FFN，而是在不改变语义的前提下量化三个低风险优化：
  - `gated` 直接覆盖 `W1`，减少一个 625MiB buffer。
  - `W1/W3` 或 `W1-as-gated/W3` 放入 HBM，观察 1p 和后续 16p 变化。
  - scalar SiLU gate 替换为 SVE/Fast-SiLU gate，对比精度和时间。
- Stage 4-B 后再进入 minimal block dump bench，会更清楚 block 中 FFN 部分应该采用哪种内存策略。

### 实现 Stage 4-A：production dump SwiGLU FFN 对拍

根据 Stage 3.6-A 的结论，Attention 子模块 correctness 已经足够健康，下一步转向 FFN。Stage 4-A 的目标不是写孤立 FFN microbench，而是沿用 production dump 对拍方式验证真实 `SwiGLU_FFN.forward()`：

```text
ffn_input [80000,1536]
  -> SME W1 projection [80000,4096]
  -> SME W3 projection [80000,4096]
  -> scalar SiLU(W1) * W3
  -> SME W2 projection [80000,1536]
  -> compare PyTorch ffn_output [80000,1536]
```

边界定义：

- 只验证 `SwiGLU_FFN.forward()` 本体。
- 不包含 `RMSNorm + scale2`。
- 不包含 `gate2 * x_mlp + residual`。
- 不启用 HBM，不做 streaming FFN，不做 W1/W3/gated buffer alias。
- dump 使用 PyTorch block 内 flat token-major `[80000,1536]` 顺序；对 FFN GEMM correctness 不影响，后续 block-level bench 再处理 token-major/window-major 边界。

PyTorch dump 侧变更：

- `fuxi_py/model.py` 的 `NovaDumpManager` 新增 `wants_block_ffn()`。
- 新增 selector：`ffn`、`block0.ffn`、`block00.ffn` 等。
- `SwinBlock.forward()` 在 `self.mlp(x_mod)` 前 dump：

```text
102_block00_ffn_input_f32_FfnTokenMajor_80000x1536.bin
112_block01_ffn_input_f32_FfnTokenMajor_80000x1536.bin
```

- `SwinBlock.forward()` 在 `self.mlp(x_mod)` 后、`gate2/residual` 前 dump：

```text
103_block00_ffn_output_f32_FfnTokenMajor_80000x1536.bin
113_block01_ffn_output_f32_FfnTokenMajor_80000x1536.bin
```

权重导出变更：

- `tools/export_attn_weights.py` 保留 legacy 默认行为 `--include attn`。
- 新增 `--include ffn` / `--include attn ffn` / `--include all`。
- 新增导出 `decoder.layers.{block}.mlp.w1/w2/w3.weight`，文件名为：

```text
weights/decoder_layers_0_mlp_w1_weight.bin
weights/decoder_layers_0_mlp_w1_weight.bin.transposed
weights/decoder_layers_0_mlp_w2_weight.bin
weights/decoder_layers_0_mlp_w2_weight.bin.transposed
weights/decoder_layers_0_mlp_w3_weight.bin
weights/decoder_layers_0_mlp_w3_weight.bin.transposed
```

- `--dtype both` 会同时写 `weights/` bf16 和 `weights_f32/` f32。`weights_f32/` 用于 bench 内 sampled projection vs f32 reference。

Nova bench 侧变更：

- 新增 `bench/ffn_dump_flow_bench.cpp`。
- 新增 CMake target `ffn_dump_flow_bench`。
- 第一版实现使用现有 `fuxi_nova::kernels::sme::gemm_4za_scratch_packed_b_range()`：
  - W1: `M=80000, K=1536, N=4096`
  - W3: `M=80000, K=1536, N=4096`
  - W2: `M=80000, K=4096, N=1536`
- W1/W3/W2 的 B-side 权重在 bench 启动时做 `pack_b_2way`，打印为 `static_ffn_weight_pack_b_2way`，不计入 hot total。
- SiLU gate 暂时使用 scalar 多线程稳定 exp 公式，便于 correctness；这不是最终 SVE/Fast-SiLU 性能版本。
- 输出指标包括：
  - `input_quant_f32_bf16`
  - `w1_projection` / `w3_projection` / `w2_projection` 和对应 TF/s
  - `silu_gate` 和 Melem/s
  - `full_total` 和 FFN 总 TF/s
  - `w1_proj_vs_f32_ref` / `w3_proj_vs_f32_ref`，当 `weights_f32/` 存在时启用
  - `ffn_output_vs_py`
  - `nonfinite` 和 sparse checksum

新增上传脚本：

```text
tools/upload_stage4_a_assets.sh
```

默认上传：

```text
dump/stage4_a/py_ref/latest/
weights/
weights_f32/
weights_export_manifest.json
```

推荐生成 dump：

```bash
cd fuxi_py
mkdir -p ../fuxi_nova/dump/stage4_a/py_ref/latest
FUXI_NOVA_DUMP_ROOT=../fuxi_nova/dump/stage4_a/py_ref/latest \
FUXI_NOVA_DUMP=block0.ffn,block1.ffn \
python3 main.py
```

推荐导出权重：

```bash
cd fuxi_nova
python3 tools/export_attn_weights.py \
  --ckpt ../fuxi_py/model/fuxi.pt \
  --out-root . \
  --blocks 0 1 \
  --include ffn \
  --dtype both
```

推荐目标机运行：

```bash
cmake -S . -B build-stage4a \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SVE=OFF \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF
cmake --build build-stage4a --target ffn_dump_flow_bench -j $(nproc)

numactl --physcpubind=0-35 --localalloc \
  ./build-stage4a/ffn_dump_flow_bench \
  dump dump/stage4_a/py_ref/latest . 0 3 1 36 64 scalar
```

本地验证：

```text
PYTHONPYCACHEPREFIX=/private/tmp/fuxi_pycache python3 -m py_compile fuxi_py/model.py fuxi_nova/tools/export_attn_weights.py
bash -n fuxi_nova/tools/upload_stage4_a_assets.sh
cmake -S fuxi_nova -B fuxi_nova/build-stage4a-local -DCMAKE_BUILD_TYPE=Release -DFUXI_NOVA_BUILD_BENCH=ON -DFUXI_NOVA_BUILD_SMOKE=OFF -DFUXI_NOVA_ENABLE_SME=OFF -DFUXI_NOVA_ENABLE_SVE=OFF -DFUXI_NOVA_ENABLE_KBLAS=OFF
cmake --build fuxi_nova/build-stage4a-local --target ffn_dump_flow_bench -j 8
./fuxi_nova/build-stage4a-local/ffn_dump_flow_bench dump
```

验证结果：

- Python 语法检查通过。第一次未设置 `PYTHONPYCACHEPREFIX` 时失败原因是 macOS Python 试图写用户缓存目录，不是代码语法错误。
- shell 语法检查通过。
- 本地非 SME CMake configure/build 通过。
- 本地 `SME=OFF` 运行会打印 bench 参数和 size summary 后正常退出，提示需要在目标机用 `FUXI_NOVA_ENABLE_SME=ON` 构建。

### 分析 Stage 3.6-A v2：production dump attention+Wo 对拍通过

已读取 `logs_nova/stage3-6/v2.log`。本轮使用 PyTorch 全模型运行导出的 `x_windows`/`attn_windows` dump，并在 Nova 中执行：

```text
x_windows [128,625,1536]
  -> SME QKV projection
  -> RoPE + Q/K/V attention pack
  -> SME QK
  -> softmax/mask
  -> SME PV
  -> concat heads
  -> SME Wo
  -> compare PyTorch self.attn.forward output
```

验证边界仍限定为 `self.attn.forward()`，不包含外层 `torch.roll`、`window_reverse` 或 residual/gate。block0 使用 no-mask，block1 使用 shifted last-row latitude mask。

block0 结果：

```text
input_quant_f32_bf16:
  rmse/ref_std = 0.165734%
  nonfinite    = 0

freqs_cos/sin_cpp_py:
  rmse/ref_std = 0.000002%
  nonfinite    = 0

qkv_proj_vs_f32_ref:
  rmse/ref_std = 0.196382%
  p99_abs      = 5.610718
  ref_std      = 643.797119
  nonfinite    = 0

attn_output_vs_py:
  rmse/ref_std = 0.766494%
  mean_abs     = 0.004951
  rmse         = 0.008220
  p99_abs      = 0.031523
  bad_abs>5e-2 = 316088 / 122880000
  bad_abs>1e-1 = 23409 / 122880000
  nonfinite    = 0
```

block0 性能：

```text
projection              121.015470 ms, 9.357994 TF/s
direct_rope_pack         12.403921 ms
attention_wall          497.324564 ms
wo_projection            43.085035 ms, 8.761449 TF/s
full_total_with_wo_wall 677.950975 ms
```

block1 结果：

```text
input_quant_f32_bf16:
  rmse/ref_std = 0.167362%
  nonfinite    = 0

freqs_cos/sin_cpp_py:
  rmse/ref_std = 0.000002%
  nonfinite    = 0

qkv_proj_vs_f32_ref:
  rmse/ref_std = 0.186359%
  p99_abs      = 0.089725
  ref_std      = 9.937045
  nonfinite    = 0

attn_output_vs_py:
  rmse/ref_std = 1.143113%
  mean_abs     = 0.001966
  rmse         = 0.003339
  p99_abs      = 0.012638
  bad_abs>5e-2 = 5556 / 122880000
  bad_abs>1e-1 = 292 / 122880000
  nonfinite    = 0
```

block1 性能：

```text
projection               183.255451 ms, 6.179691 TF/s
direct_rope_pack          14.901575 ms
attention_wall          1600.588143 ms
wo_projection            103.232087 ms, 3.656686 TF/s
full_total_with_wo_wall 1906.625099 ms
```

结论：

- Stage 3.6-A correctness 可以判定通过。`qkv_proj_vs_f32_ref` 的 `rmse/ref_std` 约 `0.19%`，说明 QKV 权重读取、转置、Q/K/V 排列和 SME projection 语义基本正确。
- RoPE 频率与 PyTorch dump 对齐到 `~2e-6%` 量级，说明当前 Nova 内部生成频率常量可继续使用，不需要把 `freqs_cos/sin` 作为生产输入。
- 最终 `attn_output_vs_py` 的 `rmse/ref_std` 分别为 `0.766%` 和 `1.143%`，且绝对误差很小、无 NaN/Inf。考虑 Nova 主路径使用 bf16 输入/权重/SME 累加再输出，而 PyTorch reference 是 f32 路径，这个误差水平是健康的。
- `max_rel` 和 `p99_rel` 仍然很大，但主要来自 reference 接近 0 的位置，不能作为主要判断标准。后续应继续以 `rmse/ref_std`、`p99_abs`、`bad_abs` 和 `nonfinite` 为主。
- block0 性能健康，`attention+Wo` 全流程约 `678ms`。block1 性能明显异常，`attention_wall` 约 `1601ms`，主要由 `attention_softmax_thread_avg=1188ms` 拉高，同时 `wo_projection` 也从 `43ms` 退化到 `103ms`。由于 block1 只有最后一行窗口启用 mask，mask 本身不应造成 3 倍级别退化，后续需要用重复运行、block1 forced-nomask、block0 forced-mask 等诊断拆分“数据分布/调度抖动/softmax 分支/频率状态”的影响。

工作重心判断：

- correctness 已足够支撑进入下一阶段，不应再停留在 synthetic attention microbench。
- 下一步应把当前 attention+Wo path 接入 block-level dump bench，继续验证 attention 外围的 norm/gate/residual/MLP 数据流。
- 性能优化可以并行记录，但短期只做必要诊断；真正的大优化方向仍是后续 FlashAttention/online softmax、producer-direct packed layout、以及减少 full QKV/P/O 中间物化。

### 修复 SME-only sampled correctness 编译错误

目标机 `FUXI_NOVA_ENABLE_SME=ON`、`FUXI_NOVA_ENABLE_KBLAS=OFF` 编译 `qkv_projection_flow_bench` 时出现：

```text
error: 'sme_shape_supported' was not declared in this scope
```

原因是 `sme_shape_supported()` 原先只在 `FUXI_NOVA_ENABLE_SME && FUXI_NOVA_ENABLE_KBLAS` 条件下编译；新增的 SME-only sampled correctness 在 `KBLAS=OFF` 时也会调用它。

修复：

- 将 `sme_shape_supported()` 的条件编译范围改为 `FUXI_NOVA_ENABLE_SME`。
- KBLAS 对拍路径仍继续受 `FUXI_NOVA_ENABLE_KBLAS` 控制。

### 分析 Stage 3.4-B m_block sweep，并加入 SME-only sampled correctness

已读取 `logs_nova/stage3-4/B-mblock-sweep.log`。本轮在 SME-only 干净构建下比较 `m_block=64/128/320`：

```text
m_block=64:
  projection_pack_only   5.986379 ms
  projection_kernel_est 117.994654 ms
  projection            123.981033 ms
  projection_TF/s         9.134156
  direct_rope_pack       13.255583 ms
  total                 137.238430 ms

m_block=128:
  projection_pack_only   5.679325 ms
  projection_kernel_est 128.786968 ms
  projection            134.466293 ms
  projection_TF/s         8.421903
  direct_rope_pack       13.989447 ms
  total                 148.457150 ms

m_block=320:
  projection_pack_only   6.754330 ms
  projection_kernel_est 118.935454 ms
  projection            125.689784 ms
  projection_TF/s         9.009977
  direct_rope_pack       12.782184 ms
  total                 138.473238 ms
```

结论：

- `m_block=64` 仍是当前默认选择。它的 projection 和 total 都是三组里最优，虽然相对 `320` 的优势不大。
- `m_block=128` 明显退化，`projection_kernel_est` 增加约 `10.8ms`，说明增大 A block 并没有改善当前 kernel 的 reuse/调度，反而可能增加 L2/调度压力。
- `m_block=320` 接近 `64`，但 `projection_pack_only` 更高，且 block scratch 规模超过单核 768KiB L2，不适合作为默认策略。

代码调整：

- `qkv_projection_flow_bench` 增加 SME-only sampled correctness。`check` 模式下，SME path 会额外运行一次 QKV projection，并从 fused QKV 中抽样 row/col，用 scalar bf16 reference 逐点对比。
- sampled check 不依赖 KBLAS，因此可以在 `KBLAS=OFF` 的干净 SME build 中验证 QKV projection 数值，不再为了 correctness 把 OpenMP/KBLAS runtime 带入 benchmark。
- 抽样覆盖 evenly spaced rows/cols，并显式覆盖 Q/K/V 边界、head_dim 边界、首尾 row/col。输出仍复用 `max_abs/max_rel/p50/p90/p99/bad>1%/bad>5%/nonfinite` 格式。

建议目标机 correctness 命令：

```bash
numactl --physcpubind=0-35 --localalloc \
  ./build/qkv_projection_flow_bench 1 0 64 sme 36 check 64 scalar
```

注意：

- `windows` 必须让 `M=windows*625` 能被 `m_block` 整除。`windows=64` 和 `128` 对 `m_block=64` 可用，`windows=2` 不可用。
- sampled correctness 不是最终 dump 对拍。它的作用是先证明 SME QKV projection 本身与 scalar bf16 reference 在抽样点上数值可接受；后续接入 `fuxi_cpp/fuxi_py` hidden dump 后，还需要做端到端 tensor dump 对拍。

工作重心调整：

- 当前 SME QKV projection 性能已经足够作为第一版主线，不应继续把主要时间投入微调单点性能。
- 下一阶段应尽快实现 pure SME-based Attention full flow：`QKV projection -> RoPE/attention pack -> per window-head attention core -> output layout`，并预留 dump input/output 对拍接口。
- 细致优化，例如 producer-direct packed、RoPE 融合到 GEMM store、FlashAttention/online softmax，可以放到 full flow 跑通并能和 `fuxi_cpp/fuxi_py` 对拍之后再做。

### 分析 Stage 3.4-B v6：SME QKV projection 路径恢复到可用性能

已读取 `logs_nova/stage3-4/B-v6.log`。本轮使用 SME-only 干净构建：

```text
command:
  numactl --physcpubind=0-35 --localalloc \
    ./build/qkv_projection_flow_bench 5 1 128 sme 36 nocheck 64 scalar

build:
  SVE=ON KBLAS=OFF SME=ON SME_OPENMP_WORKER=OFF

shape:
  M=80000 K=1536 N=4608
  hidden=234.375 MiB
  fused_qkv=703.125 MiB
  packed_qkv=720.000 MiB
```

结果：

```text
SME runtime_available=yes svcntw=16 bf16_lanes=32
static_weight_pack_b_2way=3.954 ms (offline/static; not counted)

projection_pack_only   5.505698 ms
projection_kernel_est 118.164106 ms
projection            123.669804 ms
projection_TF/s         9.157143
direct_rope_pack       12.737029 ms
total                 136.408977 ms
packed_qkv_write_approx_GB/s=59.274005
fused_qkv_nonfinite=0
```

结论：

- 构建污染问题已经被解决到可用状态。`KBLAS=OFF`、`SME_OPENMP_WORKER=OFF` 下，`direct_rope_pack` 从此前受 OpenMP/KBLAS runtime 污染时的 `~165ms` 回到 `12.74ms`。
- SME projection 恢复到历史 B-v3 正常水平。B-v3 曾有 `projection=122.08ms / 9.28TF/s`，本轮为 `123.67ms / 9.16TF/s`，差异很小。
- `projection_pack_only=5.51ms` 已经是合理量级，说明 A scratch pack 不再是主要瓶颈。当前 QKV projection 的主成本是 `projection_kernel_est=118.16ms`。
- 按此前单核 4-ZA 学习核约 `440GF/s` 估算，36 核上限约 `15.84TF/s`。本轮 `projection_TF/s=9.16`，约为该上限的 `57.8%`；若只看 `projection_kernel_est`，约 `9.58TF/s`，利用率约 `60.5%`。
- 这个利用率对当前路径已经很健康：单核 microbench 是更理想的小 GEMM/L2 场景，而当前 QKV projection 包含 `80000x1536x4608` 大 GEMM、A scratch pack、703MiB fused output 写回、线程调度和内存流量。

当前瓶颈结构：

```text
projection     123.67ms 约占 total 90.7%
direct_rope_pack 12.74ms 约占 total 9.3%
pack_only        5.51ms 约占 projection 4.5%
```

因此短期不应再把主要精力放在 `direct_rope_pack` 微调上。更有价值的方向是：

- 保留当前 SME QKV path 作为 Stage 3.4-D 稳定 baseline。
- 增加轻量 correctness 抽样验证，例如抽少量 row/col 的 scalar reference，而不是只看 `fused_qkv_nonfinite=0`。
- 对 `m_block` 做小范围 sweep，例如 `64/128/256`，确认当前 `64` 是否仍是最佳。
- 中期做 producer-direct layout：减少 `fused_qkv [80000,4608]` 的完整写回和后续读取，把 `QKV projection -> RoPE -> attention pack` 的后处理逐步前移。

### 禁用默认 OpenMP SME worker，改用外部持久线程池调度

新的目标机结果：

```text
编译器 wrapper: mpicc 与 g++ 行为一致
新 SME kernel 独立构建后，OPENMP_BENCH/SME OpenMP 仍会让 layout 约 165ms
不启用 OpenMP worker 时，layout 可回到约 12ms
```

结论更新：

- 问题不来自 mpicc/g++ 差异。MPI 编译器 wrapper 当前不是主变量。
- `-march=armv9-a+sme` 已经被限制在 `fuxi_nova_sme_kernels` 内部，但只要把 OpenMP/libgomp runtime 带入同一个 executable，非 SME 的 `layout` 路径仍会显著退化。
- 因此 FuxiNova 主线不应依赖 OpenMP worker。16p 需求由 MPI 负责进程级并行；每进程 36 线程应优先使用 FuxiNova 自己的持久线程池调度 SME kernel，避免 OpenMP runtime 污染 benchmark 和后续完整模型。

代码调整：

- `FUXI_NOVA_ENABLE_OPENMP_BENCH` 默认改为 `OFF`，并降级为兼容旧命令的 deprecated option；它不再启用 SME OpenMP kernel。
- 新增显式诊断选项 `FUXI_NOVA_ENABLE_SME_OPENMP_KERNELS`，默认 `OFF`。只有主动打开该选项时，`fuxi_nova_sme_kernels` 才会链接 `OpenMP::OpenMP_CXX` 并设置 `FUXI_NOVA_SME_USE_OPENMP=1`。
- SME kernel 新增 range API：
  - `gemm_4za_scratch_packed_b_range(...)`
  - `pack_a_2way_scratch_range(...)`
- `qkv_projection_flow_bench` 的 SME projection path 改为使用现有 `ThreadTeam::run_indexed()` 调用上述 range API。也就是说，SME 多线程调度现在由 benchmark 的持久线程池完成，而不是在 SME kernel 内部创建 OpenMP region。

设计意义：

- 这更接近后续完整模型的执行方式：MPI 做 16p，单进程内部用固定 36 线程 worker 执行各 stage，而不是在每个 GEMM 内启动 OpenMP runtime。
- `fuxi_nova::kernels::sme` 仍然是所有 GEMM 的统一入口，但 worker policy 不再绑定 OpenMP。后续完整模型可以复用同一个线程池执行 QKV、Wo、FFN 等 GEMM。
- `FUXI_NOVA_ENABLE_SME_OPENMP_KERNELS=ON` 只保留为对照实验，用于证明 OpenMP runtime/link 状态对非 OpenMP layout 路径的影响，不作为主线性能数据来源。

目标机建议验证：

```bash
cmake -S . -B build-sme-boundary \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SVE=ON \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF

cmake --build build-sme-boundary --target qkv_projection_flow_bench -j $(nproc)

numactl --physcpubind=0-35 --localalloc \
  ./build-sme-boundary/qkv_projection_flow_bench 20 3 128 layout 36 nocheck 64 scalar
```

预期：

- build 行中的 `SME_OPENMP_WORKER` 应为 `OFF`。
- `layout` 应保持 `~12ms`，不应回到 `~165ms`。
- 若再显式打开 `-DFUXI_NOVA_ENABLE_SME_OPENMP_KERNELS=ON`，则可以作为 OpenMP 污染对照，不作为主线。

### 建立 SME kernel 独立构建边界

新的目标机对照确认：

```text
SME=ON, KBLAS=OFF, OPENMP_BENCH=ON : layout direct_rope_pack 约 170ms
SME=ON, KBLAS=OFF, OPENMP_BENCH=OFF: layout direct_rope_pack 回到约 12ms
layout isolation target                  : 约 12ms
```

结论：

- `mode=layout` 源码控制流没有调用 SME GEMM，但旧 CMake 会在 `FUXI_NOVA_ENABLE_SME=ON` 时把 `bench/sme_tail_padding_sme.cpp`、`-march=armv9-a+sme` 和 OpenMP worker 配置加到整个 benchmark target。
- 这会让普通 pipeline 源文件也被 SME/OpenMP 编译环境污染；因此 `layout` 分支的性能不再只代表 layout kernel 本身。
- 该问题是构建边界问题，不是 `direct_rope_pack_from_fused_tiled()` 算法本身必然慢。

代码调整：

- 新增公开 SME kernel 接口 `include/fuxi_nova/kernels/sme_kernel.h`。
- 新增独立实现 `src/kernels/sme/sme_kernel.cpp`，命名空间为 `fuxi_nova::kernels::sme`。
- CMake 新增静态库 `fuxi_nova_sme_kernels`。只有这个库的实现源文件使用 `FUXI_NOVA_SME_MARCH=armv9-a+sme`。
- OpenMP worker 现在由 `FUXI_NOVA_SME_USE_OPENMP` 控制，并只在 `fuxi_nova_sme_kernels` 内部生效；普通 benchmark 源文件不再直接链接/编译 OpenMP worker 代码。
- `qkv_projection_flow_bench`、`sme_tail_padding_bench`、`sme_attention_slice_bench` 已改为调用 `fuxi_nova::kernels::sme::*` 接口。
- 删除 benchmark 私有的 `bench/sme_tail_padding_sme.h/.cpp`，避免在每个 benchmark 里维护私有 SME kernel。
- KBLAS path 不再把 `-march=armv9-a+sme` 加到整个 benchmark target；若 caller 需要 bf16/SVE intrinsic，只使用 `FUXI_NOVA_SVE_MARCH`。

设计意义：

- 后续完整模型中所有 GEMM 都应通过 `fuxi_nova::kernels::sme` 下的特定 kernel 接口调用，而不是在各个 stage/bench 中散落手写 SME。
- SME intrinsic、ZA、streaming mode、OpenMP worker 和 `-march=armv9-a+sme` 被限制在 kernel 实现内部。普通模型代码只看到 `std::uint16_t*` bf16 bit pattern 和 shape/config。
- 这使 FuxiNova 更接近真实实现路径：模型数据流负责 layout/lifetime/backend 选择，SME kernel 库负责具体 ISA 实现。

本地验证：

```text
cmake -S . -B build-sme-boundary-local \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SVE=OFF \
  -DFUXI_NOVA_ENABLE_SME=OFF \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF

cmake --build build-sme-boundary-local \
  --target qkv_projection_flow_bench qkv_projection_layout_isolation_bench sme_tail_padding_bench sme_attention_slice_bench -j 8
```

验证结果：

- `qkv_projection_flow_bench 1 0 1 layout 1 check 64 scalar`：Q/K/V self-check 全 0 mismatch。
- `sme_tail_padding_bench 1 0`：SME=OFF portable reference 路径正常运行。
- `sme_attention_slice_bench 1 0 0 both`：SME=OFF portable reference 路径正常运行。
- SME=ON 路径需要目标机验证，重点是确认 `OPENMP_BENCH=ON` 后普通 `layout` 仍保持 `~12ms`，而不是回到 `~170ms`。

### 修正 Stage 3.4-B layout/KBLAS/SME 构建隔离问题

根据新的目标机对照：

```text
KBLAS=OFF, SME=OFF: layout direct_rope_pack 约 5ms
KBLAS=ON,  SME=OFF: layout direct_rope_pack 约 163ms
KBLAS=OFF, SME=ON : 目标机出现 OpenMP 符号链接错误
```

结论更新：

- `mode=layout` 在源码控制流上仍然只执行 `run_postprocess()` 和 `direct_rope_pack_from_fused_tiled()`，不会调用 KBLAS GEMM 或 SME GEMM。
- 但此前普通 `qkv_projection_flow_bench` 不是一个纯 layout target。只要 `FUXI_NOVA_ENABLE_KBLAS=ON`，CMake 就会把 KBLAS、OpenMP、HPCKit HMPI 相关库和 `-march=${FUXI_NOVA_SME_MARCH}` 加到整个 executable 上，即使运行参数是 `mode=layout`。
- 因此 `KBLAS=ON` 时 layout 退化到 `~163ms`，应优先解释为 binary runtime / link state / compile option 污染，而不是 layout 源码路径本身突然变慢。
- `SME=ON, KBLAS=OFF` 的链接错误来自 CMake 漏链 OpenMP：`FUXI_NOVA_USE_OPENMP=1` 时 `sme_tail_padding_sme.cpp` 会调用 `omp_get_thread_num()` 等函数，但此前只在 KBLAS path 显式链接 `OpenMP::OpenMP_CXX`。

代码调整：

- `FUXI_NOVA_ENABLE_SME=ON`、`FUXI_NOVA_ENABLE_OPENMP_BENCH=ON` 且 CMake 找到 OpenMP 时，SME bench target 现在会显式链接 `OpenMP::OpenMP_CXX`，修复 SME-only OpenMP worker 链接问题。
- CMake configure 阶段新增 `FuxiNova SME OpenMP worker: ON` 状态输出；如果找不到 OpenMP，会明确 warning 并回退 `std::thread` worker。
- 新增 target `qkv_projection_layout_isolation_bench`。它使用同一份 `bench/qkv_projection_flow_bench.cpp` 源码，但强制 `FUXI_NOVA_ENABLE_KBLAS=OFF`、`FUXI_NOVA_ENABLE_SME=OFF`、`FUXI_NOVA_USE_OPENMP=OFF`，用于在同一个 build 目录中隔离验证 layout 分支是否被 KBLAS/SME/OpenMP 链接状态污染。

建议目标机验证：

```bash
cmake --build build-qkv --target qkv_projection_layout_isolation_bench -j $(nproc)
cmake --build build-qkv --target qkv_projection_flow_bench -j $(nproc)

numactl --physcpubind=0-35 --localalloc \
  ./build-qkv/qkv_projection_layout_isolation_bench 20 3 128 layout 36 nocheck 64 both

numactl --physcpubind=0-35 --localalloc \
  ./build-qkv/qkv_projection_flow_bench 20 3 128 layout 36 nocheck 64 both
```

判断标准：

- 如果 isolation target 是 `~5ms`，普通 KBLAS=ON target 是 `~163ms`，说明 layout 源码不是主因，下一步应排查 KBLAS/OpenMP/HMPI 链接库是否引入线程/内存/符号 interposition 或编译 flag 影响。
- 如果二者都变慢，则问题回到运行环境、NUMA policy、当前机器状态或 layout 代码本身。
- 如果二者都恢复到 `~5ms`，则此前主要是旧 build cache 或 stale executable。

### 分析 B-sve-rope：SVE post 有效但 KBLAS/SME build 下仍有运行态异常

已读取 `logs_nova/stage3-4/B-sve-rope.log`。本轮目标是验证 Stage 3.4-C 的 `post=scalar|sve|both` 是否能把 direct postprocess 接到带 QKV projection 的 bench 中，并观察 KBLAS/SME projection 路径。

正确性：

```text
layout check, windows=64, post=both:
  scalar post self-check: Q/K/V bit_mismatch=0, nonfinite=0
  sve post self-check:    Q/K/V bit_mismatch=0, nonfinite=0

SVE direct post vs scalar direct post:
  Q max_abs=0.000488, max_rel=0.781250%, bit_mismatch=1143 / 62914560, nonfinite=0
  K max_abs=0.000488, max_rel=0.775194%, bit_mismatch=1082 / 62914560, nonfinite=0
  V max_abs=0.000000, bit_mismatch=0, nonfinite=0
```

解释：

- SVE direct post 自身是确定的，self-check 全 0。
- SVE vs scalar 的 mismatch 比例约 `0.0018%`，`max_abs=0.000488`，无 nonfinite，仍属于可接受的 bf16 舍入差异。

SVE/KBLAS/SME OFF 的 layout-only 构建：

```text
build: SVE=ON KBLAS=OFF SME=OFF
preferred=16, windows=128:
  scalar post direct_rope_pack  7.494675 ms, 100.735 GB/s
  sve post direct_rope_pack     7.317393 ms, 103.175 GB/s
```

结论：

- `direct_rope_pack_from_fused_tiled_sve()` 正确并有小幅收益，约 `2.4%`。
- 在不链接/启用 KBLAS/SME 的构建里，Stage 3.4-C 后处理已经回到合理量级，不再是 `160ms`。

KBLAS/SME ON 的 projection 构建：

```text
build: SVE=ON KBLAS=ON SME=ON SME_OPENMP_WORKER=OFF

KBLAS path:
  projection            49.121295 ms
  projection_TF/s       23.054402
  direct_rope_pack     162.376900 ms
  total                211.500566 ms

SME path:
  projection_pack_only  190.448513 ms
  projection_kernel_est 3719.443441 ms
  projection            3909.891954 ms
  projection_TF/s       0.289640
  direct_rope_pack      163.694126 ms
  total                 4073.588742 ms
```

阶段性结论：

- KBLAS projection 本身正常：`49.1ms / 23.05TF/s` 与此前 B-v3 的 `49.05ms / 23.09TF/s` 一致。
- SME projection 严重异常：同样 shape 下此前 B-v3 曾达到 `projection=122.08ms / 9.28TF/s`，本轮退化到 `3909.89ms / 0.29TF/s`，约慢 `32x`。
- 更关键的是 `projection_pack_only` 也从 B-v3 的 `~5.30ms` 退化到 `190.45ms`。A scratch packing 只是内存重排，不应因为 GEMM shape 本身变慢 `36x`。这说明当前 SME 路径首先是 worker/build/runtime 配置异常，而不是 `80000x1536x4608` 这个 GEMM shape 天然不适合 SME。
- KBLAS/SME ON 构建下 `direct_rope_pack` 仍然约 `162~164ms`，而 SVE/KBLAS/SME OFF 的 layout-only 构建是 `7.3ms`。这说明后处理慢点也与构建/链接/运行时状态强相关，不能直接归因于 SVE postprocess kernel。
- 本轮 build 行显示 `SME_OPENMP_WORKER=OFF`。在继续讨论 SME GEMM 算法优劣前，应先恢复或固定 Stage 15/B-v3 中较好的 worker 条件，至少确保 `projection_pack_only` 回到 `~5ms` 量级。

关于 GEMM 分块策略：

- 面向全流程所有 GEMM 的 SME kernel 不能只靠当前 `m_block=64` 一种策略。后续需要引入可调 blocking policy，例如 `MC/NC/KC`、`m_block`、`n_tile`、是否预 pack B panel、线程并行维度等。
- 但当前 `0.29TF/s` 的问题不是“缺少可选分块粒度”能直接解释的。当前同 shape 已经由 KBLAS 跑到 `23TF/s`，历史 SME wrapper 也跑到 `9TF/s`，因此第一优先级是恢复 SME worker/packing 路径，而不是马上重写全套 blocking。

关于全流程窗口化：

- 将 QKV projection 改成 128 个 `640x1536 x 1536x4608` 小 GEMM 可以缩短 Q/K/V 中间态生命周期，并更容易把 `QKV -> RoPE -> Attention -> Wo` 做成 window-local pipeline。
- 但它不一定更快。QKV projection 的 `N=4608` 不能按 head 拆成很多 `N=64` 小 GEMM，否则会重复读取 hidden 并显著降低 GEMM 效率；128 个 window 也不是 36 线程的理想整除，虽然 dynamic schedule 能缓解负载不均衡。
- 单个 window hidden 约 `640*1536*2=1.875MiB`，大于每核 `768KiB L2`，并不能完全驻留私有 L2；QKV weight 约 `13.5MiB`，若 36 核同时做不同 window，会对 weight 读取和 cache/shared bandwidth 造成压力。
- 因此全流程窗口化更像是 memory-lifetime/layout-fusion 策略，不应假定它会自动提升 QKV GEMM 性能。

下一步建议：

1. 先做构建/运行态隔离：同一个 KBLAS/SME ON build 下跑 `layout 36 nocheck 64 both`，确认只启用 KBLAS/SME 编译/链接是否就能把 postprocess 从 `7ms` 拉到 `160ms`。
2. 重新 clean configure，并强制确认 `SME_OPENMP_WORKER=ON`，再跑 SME projection。若 `projection_pack_only` 仍是 `190ms`，优先修 worker/线程调度/first-touch，而不是调 GEMM blocking。
3. 在 SME pack-only 恢复到 `~5ms` 后，再做 `m_block` sweep，例如 `64/128/256`，并把 `projection_pack_only`、`projection_kernel_est` 分开看。
4. 中期设计一个统一 SME GEMM policy：大 GEMM 走 `M/N/K` blocked fused GEMM；window-local pipeline 只作为 memory-lifetime ablation，不作为默认 QKV GEMM 路径。

### 分析 A-sve-rope 并接入 Stage 3.4-C direct SVE postprocess

已读取 `logs_nova/stage3-4/A-sve-rope.log`。该日志使用 `FUXI_NOVA_ENABLE_SVE=ON`、`FUXI_NOVA_ENABLE_SME=OFF`、`FUXI_NOVA_ENABLE_KBLAS=OFF` 的 `qkv_flow_bench` 构建，重点验证 Stage 3.4-A 的 SVE RoPE 路径。

小规模 correctness：

```text
windows=2, threads=2
SVE RoPE vs scalar RoPE on compact Q/K:
  Q max_abs=0.000488, max_rel=0.775194%, mismatched_bits=24, nonfinite=0
  K max_abs=0.000488, max_rel=0.775194%, mismatched_bits=23, nonfinite=0
  V max_abs=0.000000, mismatched_bits=0, nonfinite=0
```

解释：

- Q/K 只有极少量 bit mismatch。以 `windows=2` 计算，单个 Q 或 K compact tensor 有 `2*625*24*64=1,920,000` 个 bf16 元素，`24` 个 mismatch 约为 `0.00125%`。
- `max_abs=0.000488` 是 bf16 量级的小误差，且没有 nonfinite。当前可认为 SVE RoPE 数值语义可接受。
- 这些 bit mismatch 更可能来自 fp32 运算的指令选择/舍入路径差异，而不是算法错误。

full-window 结果摘要：

```text
localalloc, windows=128, threads=36:
  explicit scalar total       23.260963 ms
    rope                       7.450625 ms
  explicit_sve total          23.402559 ms
    rope_sve                   7.452422 ms
  fused_rope_pack_qk total    18.583576 ms
  pack_only_parallel          13.051632 ms, 114.335 GB/s
  rope_only scalar             7.658282 ms, 128.363 GB/s
  rope_only_sve                7.786539 ms, 126.249 GB/s

preferred=16, windows=128, threads=36:
  explicit scalar total        9.711452 ms
    rope                       4.057599 ms
  explicit_sve total           8.871361 ms
    rope_sve                   3.400486 ms
  fused_rope_pack_qk total     9.894222 ms
  pack_only_parallel           5.437630 ms, 274.431 GB/s
  rope_only scalar             3.569273 ms, 275.417 GB/s
  rope_only_sve                3.710014 ms, 264.969 GB/s
```

阶段性结论：

- 内存带宽利用率健康。HBM preferred 下 pack-only 达到 `256~274GB/s`，与 `memory_bandwidth_bench` 的 `~305GB/s` 同量级；localalloc 下 pack-only 达到 `95~114GB/s`，与 DDR/local 诊断同量级。
- RoPE 的 derived bandwidth 也已经很高。HBM preferred 下 `rope_only` 达到 `~265~275GB/s`，说明当前 RoPE 更接近 memory-bandwidth-bound 或 load/store dominated，而不是单纯标量计算瓶颈。
- SVE compact in-place RoPE 在 standalone `rope_only` 中没有明显胜出：HBM 下 scalar `3.569ms`，SVE `3.710ms`。因此不能简单说“手写 SVE RoPE kernel 本身稳定 2x 加速”。
- 但完整 `explicit_sve` 在 HBM 下确实更快：`9.711ms -> 8.871ms`，总收益约 `0.84ms / 8.7%`；其中 RoPE 分段从 `4.058ms` 到 `3.400ms`，收益约 `16.2%`。这说明在 full pipeline 的 cache/allocator/运行顺序下，SVE path 对 Stage 3.4-A 有实际收益。
- localalloc 下 SVE 没有收益，主要因为整体受 DDR/local 读写流量限制，且 `explicit_sve` 的 pack 单项没有改善。

接入决策：

- 下一步应把 SVE RoPE 思路接入 `qkv_projection_flow_bench`，但不能直接复用 Stage 3.4-A 的 compact in-place 函数。
- Stage 3.4-B 的后处理路径是 `fused QKV row-major -> per-thread tile scratch -> packed Q/K/V`，RoPE 嵌在 `direct_rope_pack_from_fused_tiled()` 的 inner loop 内。
- 因此新增 Stage 3.4-C postprocess ablation：在 `qkv_projection_flow_bench` 里增加 `post=scalar|sve|both`，比较 scalar direct RoPE+pack 与 SVE direct RoPE+pack。

代码变更：

- `bench/qkv_projection_flow_bench.cpp` 新增 `FUXI_NOVA_ENABLE_SVE` guard 和 `<arm_sve.h>` include。
- 新增 `PostprocessKernel::{Scalar,Sve}`。
- 保留原 `direct_rope_pack_from_fused_tiled()`，新增 `direct_rope_pack_from_fused_tiled_sve()`。
- SVE direct postprocess 在读取 fused Q/K 的每个 contiguous head row 时，把 `[real,imag]` bf16 pair 作为一个 `u32` lane 做向量化 RoPE，直接写入 per-thread scratch，再由原有 tile copy 写到 packed Q/K/V。
- `qkv_projection_flow_bench` 命令行追加第 9 个参数：

```text
post:
  scalar
  sve
  both
```

目标机建议运行：

```bash
# 只测 synthetic fused QKV 后处理，直接比较 scalar/SVE post
numactl --physcpubind=0-35 --preferred=16 \
  ./build/qkv_projection_flow_bench 20 3 128 layout 36 nocheck 64 both

# 小规模 scalar/SVE direct post correctness
numactl --physcpubind=0-35 --preferred=16 \
  ./build/qkv_projection_flow_bench 1 0 64 layout 36 check 64 both

# KBLAS/SME projection 后接 SVE post
numactl --physcpubind=0-35 --preferred=16 \
  ./build/qkv_projection_flow_bench 10 2 128 kblas 36 nocheck 64 sve

numactl --physcpubind=0-35 --preferred=16 \
  ./build/qkv_projection_flow_bench 5 1 128 sme 36 nocheck 64 sve
```

预期判据：

- 如果 `layout_only_synthetic_fused_qkv_sve_post` 明显快于 `scalar_post`，则应把 SVE direct post 作为后续 Stage 3.4-B/C 默认后处理。
- 如果二者差异很小，说明 Stage 3.4-B 的主要瓶颈仍是 scratch/packed 写路径或 fused QKV 读写流量，下一步应转向 producer-direct packed output，而不是继续微调 RoPE inner loop。
- 如果 SVE direct post correctness 出现与 Stage 3.4-A 类似的极少量 bit mismatch 且无 nonfinite，可以接受；若出现大规模 mismatch，需要优先检查 fused row 中 Q/K offset、endianness、pair 对齐和 SVE bf16 写回逻辑。

### Stage 3.4-A：加入 SVE RoPE benchmark 路径

基于 Stage 3.4 诊断结论，已把下一步优化落在 compact Q/K 上的 RoPE 向量化，而不是继续优化当前 `fused_rope_pack_qk`。原因是当前日志显示 pack-only 已恢复到合理带宽，但 RoPE 对 HBM 不敏感，仍占 HBM explicit path 的主要额外时间。

代码变更：

- `CMakeLists.txt` 新增 `FUXI_NOVA_ENABLE_SVE` 和 `FUXI_NOVA_SVE_MARCH`。默认不开启，避免本机或非 Arm 目标误编译 SVE intrinsic。
- `bench/qkv_flow_bench.cpp` 新增 `rope_sve` 和 `explicit_sve` mode，并在 `all` mode 中于 `FUXI_NOVA_ENABLE_SVE=ON` 时额外运行 SVE 版本。
- `print_build_config()` 现在会打印 `FUXI_NOVA_ENABLE_SVE`，后续日志可直接确认是否真的启用了 SVE 路径。
- `docs/08_benchmark_guide.md` 补充了 SVE RoPE 的编译、运行和输出解释。

SVE RoPE 实现逻辑：

```text
compact Q/K row: [real0, imag0, real1, imag1, ...] as bf16
one complex pair: 32-bit word = low16(real bf16) | high16(imag bf16)

SVE u32 load pair_bits
  real_f32 = reinterpret((pair_bits & 0x0000ffff) << 16)
  imag_f32 = reinterpret( pair_bits & 0xffff0000)
  real' = real * cos - imag * sin
  imag' = real * sin + imag * cos
  bf16 pair writeback uses the same round-to-nearest-even bias as scalar f32_to_bf16()
```

这个写法的设计意义：

- 不依赖 `svcvt_bf16_f32` / `svcvtnt_bf16_f32` 等 bf16 conversion intrinsic，降低目标编译器兼容风险。
- 复用现有 compact layout，不引入新的 producer layout 假设，因此可以单独测量“只优化 RoPE 指令效率”的收益。
- bf16 写回使用与 scalar helper 相同的整数舍入规则，理论上应尽量接近 bitwise 对齐；如果目标机出现少量 bit mismatch，应优先检查是否来自 fp32 乘加融合或编译器浮点 contraction。

本机验证：

```text
build: FUXI_NOVA_ENABLE_SVE=OFF, FUXI_NOVA_ENABLE_SME=OFF, FUXI_NOVA_ENABLE_KBLAS=OFF
cmake --build build-rope-local --target qkv_flow_bench -j 8
./build-rope-local/qkv_flow_bench 1 0 1 both 1 check

Correctness: fused RoPE+pack vs explicit RoPE then pack
  Q/K/V max_abs=0, mismatched_bits=0, nonfinite=0

./build-rope-local/qkv_flow_bench 1 0 1 rope_sve 1 check
  -> 正确报错：需要 -DFUXI_NOVA_ENABLE_SVE=ON 重建
```

目标机待验证：

```bash
cmake -S . -B build-rope-sve \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SVE=ON \
  -DFUXI_NOVA_ENABLE_SME=OFF \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF
cmake --build build-rope-sve --target qkv_flow_bench -j $(nproc)

./build-rope-sve/qkv_flow_bench 3 1 2 rope_sve 2 check
./build-rope-sve/qkv_flow_bench 3 1 2 explicit_sve 2 check

numactl --physcpubind=0-35 --localalloc \
  ./build-rope-sve/qkv_flow_bench 50 5 128 all 36 nocheck

numactl --physcpubind=0-35 --preferred=16 \
  ./build-rope-sve/qkv_flow_bench 50 5 128 all 36 nocheck
```

预期判据：

- 首先看 `Correctness: SVE RoPE vs scalar RoPE on compact Q/K`。理想情况是 Q/K `mismatched_bits=0`；若非 0，但 `max_abs` 在 bf16 一个量级以内且无 `nonfinite`，再判断是否可接受。
- 核心性能项是 `rope_only_compact_inplace_sve` vs `rope_only_compact_inplace`。Stage 3.4 诊断中 HBM preferred 的 scalar RoPE 约 `7.6~8.1ms`，localalloc 约 `8.4~9.7ms`；SVE 若能接近 2x，HBM explicit path 预计可从 `~13.2ms` 降到 `~9~10ms`。
- 若 SVE RoPE 不明显变快，下一步不应继续微调 pack，而应检查目标编译器是否真的生成 SVE、线程划分是否足够、以及 scalar path 是否已被编译器自动向量化。

### 分析 Stage 3.4 诊断日志：内存带宽与 pack-only 已恢复正常

已读取 `logs_nova/stage3-4/diag.log`。本轮日志使用当前 `qkv_flow_bench` 的新增诊断 mode，并同时跑了 `memory_bandwidth_bench` 作为同一运行环境下的基准。

构建信息：

```text
CMAKE_BUILD_TYPE=Release
CXX_COMPILER_ID=GNU
CXX_COMPILER_VERSION=12.3.1
FUXI_NOVA_ENABLE_SME=OFF
FUXI_NOVA_ENABLE_KBLAS=OFF
FUXI_NOVA_USE_OPENMP=OFF
compiler_optimize_macro=ON
fast_math_macro=OFF
```

内存基准：

```text
localalloc:
  memory_bench qkv_pack3_bf16_layout 12.532949 ms, 119.067 GB/s

preferred=16:
  memory_bench qkv_pack3_bf16_layout  4.823464 ms, 309.374 GB/s
```

`qkv_flow_bench diagnostics` 结果：

```text
localalloc:
  pack_only_vector_serial_first_touch   15.440896 ms,  96.643 GB/s
  pack_only_parallel_first_touch        13.077533 ms, 114.108 GB/s
  rope_only_compact_inplace              9.708435 ms

preferred=16:
  pack_only_vector_serial_first_touch    5.714486 ms, 261.135 GB/s
  pack_only_parallel_first_touch         5.414394 ms, 275.609 GB/s
  rope_only_compact_inplace              8.112622 ms
```

`qkv_flow_bench all` 结果：

```text
localalloc:
  explicit_rope_then_pack 24.621346 ms
    rope_compact_inplace  8.436422 ms
    pack_q/k/v            5.612152 / 5.416288 / 5.156438 ms

  fused_rope_pack_qk      44.409817 ms
    rope_pack_qk         39.233026 ms
    pack_v                5.176747 ms

preferred=16:
  explicit_rope_then_pack 13.221989 ms
    rope_compact_inplace  7.611008 ms
    pack_q/k/v            1.911717 / 1.858135 / 1.841085 ms

  fused_rope_pack_qk      28.330070 ms
    rope_pack_qk         26.462459 ms
    pack_v                1.867567 ms
```

阶段性结论：

- 内存带宽没有问题。`memory_bandwidth_bench` 的 DDR/local pack-only 约 `119GB/s`，HBM preferred pack-only 约 `309GB/s`。
- `qkv_flow_bench` 的 pack-only 也基本正常。`pack_only_parallel_first_touch` 在 localalloc 下 `114GB/s`，在 HBM preferred 下 `276GB/s`，与独立 memory bench 同量级。
- 因此此前 Stage 3.4 v5 中 `155~190ms` 和 `4~5GB/s` 的结果不应再作为当前有效基准。那更像是旧 build/runtime 条件、构建选项或运行状态异常。当前 Release、SME/KBLAS OFF 的构建已经恢复到合理区间。
- 当前 explicit path 没有隐藏异常：`explicit_rope_then_pack ≈ rope_only + pack_only`。localalloc 下 `8.56 + 15.63 ≈ 24.19ms`，实测 explicit `24.62ms`；HBM 下 `7.85 + 5.68 ≈ 13.53ms`，实测 explicit `13.22ms`。
- HBM 对 pack 很有效：pack-only 从 `~12.85~15.63ms` 降到 `~5.55~5.68ms`。但 HBM 对 RoPE 改善小，`rope_only` 只从 `~8.56~9.71ms` 降到 `~7.85~8.11ms`，说明 RoPE 更偏计算/转换/指令效率，不是纯带宽瓶颈。
- `fused_rope_pack_qk` 明显不推荐。HBM 下 explicit 是 `13.22ms`，fused 是 `28.33ms`；localalloc 下 explicit 是 `24.62ms`，fused 是 `44.41ms`。慢点集中在 `rope_pack_qk`，原因仍是当前 fused loop order 为了 packed 目标连续写，导致 compact 源端按 head 读取时跨 token stride 为 `heads * head_dim = 1536 bf16 = 3072B`，破坏源端局部性。
- 旧 `A.log` 的 `explicit=9.012771ms` 仍然没有完全复现。当前 HBM preferred explicit 为 `13.221989ms`，差距主要来自 RoPE：旧日志 `rope_compact_inplace=3.218156ms`，当前为 `7.611008ms`；pack 单项则已经接近或略快于旧日志。这说明下一步若继续追旧 `9ms`，应重点查 RoPE 编译/向量化/fast-math/历史 build 差异，而不是 pack 或内存带宽。

后续建议：

- Stage 3.4-A 当前有效基准应更新为：DDR/local explicit 约 `24.6ms`，HBM preferred explicit 约 `13.2ms`；pack-only DDR/local 约 `13ms`，HBM 约 `5.5ms`。
- 不再继续优化当前 `fused_rope_pack_qk` 方向，除非改成 token-major 源连续读取并接受目标跨步写，或者引入更小 tile/scratch 重新平衡读写局部性。
- 短期更值得做的是优化 RoPE：例如把 bf16/f32 转换和旋转写成 SVE 向量化 kernel，或者在 QKV projection producer 端直接以更合适的 layout 输出并融合 RoPE。
- 如果关注 16p，HBM 对 pack/layout 类流量很有价值，因为 DDR 每 die `180GB/s` 会被 4 个 NUMA 共享，而 HBM 是每 NUMA 独享约 `283GB/s`。但 RoPE 对 HBM 不敏感，16p 下仍需要靠向量化或融合降低指令成本。

### 为 `qkv_flow_bench` 增加 Stage 3.4 诊断 mode

为 `bench/qkv_flow_bench.cpp` 增加以下诊断能力：

```text
pack_only
pack_only_parallel_first_touch
rope_only
diagnostics
all
```

原有 mode 保持兼容：

```text
explicit
fused
both
```

新增输出：

- 每次启动自动打印 `build_config`，包括 `CMAKE_BUILD_TYPE`、编译器 ID/版本、`FUXI_NOVA_ENABLE_SVE/SME/KBLAS`、`FUXI_NOVA_USE_OPENMP`、`std::thread::hardware_concurrency`、优化宏和 fast-math 宏。
- `pack_only_vector_serial_first_touch`：复用原 `std::vector` 数据路径，只做 Q/K/V compact-to-packed，不做 RoPE。该路径会因为 `vector::resize()` 在主线程清零而主线程 first-touch 页面。
- `pack_only_parallel_first_touch`：使用 `posix_memalign` raw buffer，compact 输入由 worker 线程并行 first-touch，再测相同 Q/K/V pack-only。该路径用于对齐 `memory_bandwidth_bench` 的触页方式。
- `rope_only_compact_inplace`：只测 compact Q/K 上的 RoPE 标量 bf16/f32 转换和写回，不做 pack。

同时为 bench target 增加编译期 metadata 宏：

```text
FUXI_NOVA_CMAKE_BUILD_TYPE
FUXI_NOVA_CXX_COMPILER_ID
FUXI_NOVA_CXX_COMPILER_VERSION
```

推荐目标机运行：

```text
cmake -S . -B build-qkvdiag \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SME=OFF \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF

cmake --build build-qkvdiag --target qkv_flow_bench memory_bandwidth_bench -j $(nproc)

numactl --physcpubind=0-35 --localalloc \
  ./build-qkvdiag/memory_bandwidth_bench 512 36 10 2 128

numactl --physcpubind=0-35 --localalloc \
  ./build-qkvdiag/qkv_flow_bench 50 5 128 diagnostics 36 nocheck

numactl --physcpubind=0-35 --preferred=16 \
  ./build-qkvdiag/memory_bandwidth_bench 512 36 10 2 128

numactl --physcpubind=0-35 --preferred=16 \
  ./build-qkvdiag/qkv_flow_bench 50 5 128 diagnostics 36 nocheck
```

分析标准：

- 如果 `pack_only_parallel_first_touch` 接近 `memory_bandwidth_bench` 的 `qkv_pack3_bf16_layout`，说明原 Stage 3.4 异常主要不是 pack loop 本身，而更可能来自 RoPE 或原 `std::vector` 页面触达/构建差异。
- 如果 `pack_only_vector_serial_first_touch` 慢、但 `pack_only_parallel_first_touch` 快，说明 first-touch 或 `std::vector::resize()` 造成的页面放置/预触页差异是核心变量。
- 如果两个 pack-only 都快，但 `rope_only` 慢，说明 Stage 3.4 的主要异常在 RoPE 标量计算、bf16/f32 转换或编译器向量化失败。
- 如果 pack-only 和 rope-only 都快，而 `explicit/fused` 仍慢，应继续查分段计时方式、重复运行中数据状态、barrier 开销或不同 build/runtime 条件。

已本地验证：

```text
cmake -S . -B build-qkv-diag -DCMAKE_BUILD_TYPE=Release -DFUXI_NOVA_BUILD_BENCH=ON -DFUXI_NOVA_BUILD_SMOKE=OFF -DFUXI_NOVA_ENABLE_SME=OFF -DFUXI_NOVA_ENABLE_KBLAS=OFF
cmake --build build-qkv-diag --target qkv_flow_bench -j 4
./build-qkv-diag/qkv_flow_bench 2 1 2 diagnostics 2 nocheck
```

本地 smoke test 通过；目标机性能结论待日志拉取。

### 新增 benchmark 使用指南并分析 memory_bench 结果

新增 `docs/08_benchmark_guide.md`，统一记录当前所有 benchmark target 的目的、参数、推荐编译方式、推荐运行方式和解释边界：

```text
memory_bandwidth_bench
sme_tail_padding_bench
sme_attention_slice_bench
qkv_flow_bench
qkv_projection_flow_bench
```

同时在 `docs/03_execution_plan_v0.md` 的 Stage 0 文档清单中加入 `08_benchmark_guide.md`。

已读取 `logs_nova/stage3-4/memory_bench.log`。结果摘要：

```text
DDR/local 类 policy:
  copy_a_to_b            121~123 GB/s
  scale_a_to_b           122~123 GB/s
  triad_b_c_to_a         124~131 GB/s
  read_sum_a             137~152 GB/s
  qkv_pack3_bf16_layout  117~119 GB/s, 约 12.5~12.7 ms

--physcpubind=0-35 --preferred=16:
  copy_a_to_b            325.726 GB/s
  scale_a_to_b           333.244 GB/s
  triad_b_c_to_a         309.713 GB/s
  read_sum_a             166.874 GB/s
  qkv_pack3_bf16_layout  305.237 GB/s, 约 4.889 ms
```

结合目标机官方带宽数据：

- 16 个 NUMA 分为 4 个 die，每个 die 的 DDR 带宽约 `180GB/s`。因此 1p 测到 `120~150GB/s` 属于正常；但 16p 并行时同一个 die 上 4 个进程会共享 `180GB/s` DDR，DDR memory-bound 段会明显降速。
- 每个 NUMA 独享 HBM 带宽约 `283GB/s`。`--preferred=16` 下 copy/triad/layout-copy 达到 `300GB/s` 量级，与官方 HBM 带宽同量级，说明 HBM policy 生效且带宽正常。
- `read_sum_a` 在 HBM 下相对较低，不应单独用于否定 HBM；该 kernel 有 reduction 依赖，copy/triad/layout-copy 更接近 QKV 后处理访存模式。

对 Stage 3.4 的修正判断：

- 内存系统本身正常。Stage 3.4-A/B 当前 `4~5GB/s` 的异常不能再优先归因于 NUMA、DDR/HBM 带宽或目标机环境。
- `memory_bandwidth_bench` 证明 full-window QKV pack-only 在 DDR 下可达 `~12.5ms`，在 HBM 下可达 `~4.9ms`；而 Stage 3.4 v5 的 QKV flow 后处理仍在 `155~190ms`。差距应回到具体 benchmark 代码路径排查。
- 继续查 Stage 3.4 时，应使用新加入的 `pack_only`、`pack_only_parallel_first_touch`、`rope_only` 和 build/NUMA 信息输出，用同一 build 目录、同一 `numactl` policy 与 `memory_bandwidth_bench` 对照。

### 新增独立内存带宽 benchmark：`memory_bandwidth_bench`

新增 `bench/memory_bandwidth_bench.cpp`，并在 `CMakeLists.txt` 中加入独立 target：

```text
memory_bandwidth_bench
```

这个 target 使用 portable bench 配置，只链接 `fuxi_nova_core` 和线程库，不链接 SME/KBLAS。这样做的目的是把目标机的基础内存带宽、NUMA 绑定、DDR/HBM policy 与 SME/KBLAS/GEMM/link runtime 隔离开，避免把 Stage 3.4-A/B 中的 layout 后处理异常误判为 RoPE、pack 或 SME wrapper 的问题。

benchmark 包含两组测试：

```text
STREAM-like bandwidth:
  fill_write_a
  copy_a_to_b
  scale_a_to_b
  triad_b_c_to_a
  read_sum_a

QKV bf16 layout-copy bandwidth:
  qkv_pack3_bf16_layout
```

其中 `qkv_pack3_bf16_layout` 模拟 Stage 3.4-A 的 pack-only 访存模式：

```text
compact [window, token, head, dim]
  -> packed [window, head, token, dim]
```

它不做 RoPE、不做 GEMM、不依赖 SME/KBLAS，只测这个 layout copy 本身在当前绑核和内存策略下能跑到多少带宽。

建议目标机运行方式：

```text
cmake -S . -B build \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SME=OFF \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF

cmake --build build --target memory_bandwidth_bench -j $(nproc)

./build/memory_bandwidth_bench 512 36 10 2 128

numactl --physcpubind=0-35 --localalloc \
  ./build/memory_bandwidth_bench 512 36 10 2 128

numactl --physcpubind=0-35 --membind=0 \
  ./build/memory_bandwidth_bench 512 36 10 2 128

numactl --physcpubind=0-35 --preferred=16 \
  ./build/memory_bandwidth_bench 512 36 10 2 128
```

参数含义：

```text
argv[1] stream_mib_per_array，默认 512
argv[2] threads，默认 hardware_concurrency
argv[3] repeat，默认 10
argv[4] warmup，默认 2
argv[5] layout_windows，默认 128；设为 0 可跳过 QKV layout-copy 测试
```

分析标准：

- 如果 STREAM-like `copy/triad/read` 在 36 线程下也只有个位数 GB/s，说明当前运行环境、绑核或 memory policy 本身异常，Stage 3.4 的 layout 结果不能继续按 kernel 代码问题解释。
- 如果 STREAM-like 带宽正常，但 `qkv_pack3_bf16_layout` 只有 `4~5GB/s`，说明瓶颈更接近当前 QKV layout copy 的跨步读/连续写模式，下一步应对 loop order、分块、源/目标 layout 和 producer-direct-packed 做变体对照。
- 如果 `qkv_pack3_bf16_layout` 能接近 Stage 3.4-A 旧日志的高带宽，而 Stage 3.4-A/B 仍然很慢，则问题更可能来自当前 RoPE/pack 代码路径、编译选项或 benchmark 构建差异。

本地验证：

```text
cmake -S . -B build-memory-bench -DFUXI_NOVA_BUILD_BENCH=ON -DFUXI_NOVA_BUILD_SMOKE=OFF -DFUXI_NOVA_ENABLE_SME=OFF -DFUXI_NOVA_ENABLE_KBLAS=OFF
cmake --build build-memory-bench --target memory_bandwidth_bench -j 4
./build-memory-bench/memory_bandwidth_bench 16 4 2 1 2
```

本地小规模 smoke test 通过；目标机性能结果需要后续拉取日志再分析。

### 分析 Stage 3.4-B v5：旧 9ms layout 结果不可复现

已读取 `logs_nova/stage3-4/B-v5.log`。本轮对 Stage 3.4-A `qkv_flow_bench` 做了完整 NUMA 对照，目的是确认旧日志 `A.log` 中 `explicit_rope_then_pack=9.012771ms` 是否还能在当前 build/runtime 下复现。

结果摘要：

```text
qkv_flow_bench, windows=128, threads=36, repeat=50

no numactl:
  explicit_rope_then_pack total 158.745579 ms
  fused_rope_pack_qk total      187.588179 ms

--physcpubind=0-35 --localalloc:
  explicit_rope_then_pack total 158.547065 ms
  fused_rope_pack_qk total      187.667966 ms

--physcpubind=0-35 --membind=0:
  explicit_rope_then_pack total 158.680754 ms
  fused_rope_pack_qk total      187.596984 ms

--physcpubind=0-35 --preferred=16:
  explicit_rope_then_pack total 155.617738 ms
  fused_rope_pack_qk total      192.290458 ms
```

与旧 A.log 对比：

```text
old A.log:
  explicit_rope_then_pack total 9.012771 ms
  fused_rope_pack_qk total      9.281929 ms

current v5:
  explicit_rope_then_pack total 155~159 ms
  fused_rope_pack_qk total      187~192 ms
```

结论：

- 旧 `9ms` 结果在当前 build/runtime 下不可复现。v5 中即使不加 `numactl`，Stage 3.4-A 也稳定在 `158.7ms`。
- 因此 v4 中 `--preferred=16` 不是唯一解释；当前目标机状态、构建选项、编译器/OpenMP/KBLAS 链接、CPU 频率或运行环境已经和旧 A.log 不一致。
- 当前应暂停用旧 `9ms` 作为判断 Stage 3.4-B 后处理是否失败的绝对基准。更合理的当前基准是 v5 中同 build/runtime 的 Stage 3.4-A：`explicit≈156~159ms`、`fused≈188~192ms`。
- 在当前基准下，Stage 3.4-B layout mode `direct_rope_pack≈166~170ms` 与 Stage 3.4-A explicit path `≈156~159ms` 接近，只比 explicit 慢约 `5%~9%`。这说明 B 的当前 tiled scratch 后处理并没有比当前 A 基准灾难性更差。
- 但是整体 layout bandwidth 只有约 `4~5GB/s`，仍然异常低。这个问题现在不是 B 特有，而是 Stage 3.4-A/B 共有的 layout/memory benchmark 环境问题。

关于 `rope_pack_qk` 的访存解释：

- `explicit_rope_then_pack` 不是把 RoPE 和 reorder 合为一步。它先在 compact layout `[window, token, head, dim]` 上对 Q/K 原地做 RoPE，然后分别把 Q/K/V pack 到 attention layout `[window, head, token, dim]`。
- `fused_rope_pack_qk` 才是把 RoPE 和 Q/K pack 合为一步。当前 loop order 是 `window -> head -> token -> dim`，对 packed 目标写入连续，但对 compact 源读取会在 token 维度产生 `heads * head_dim = 1536 bf16 = 3072B` stride。
- 因此 `fused_rope_pack_qk` 理论上确实可能因为源端跨步读取而比 explicit 更慢。v5 中 fused 比 explicit 慢约 `29~36ms`，符合这个方向的解释。
- 但这不能解释旧 `9ms` 不可复现，因为 v5 中 explicit path 本身也已经从 `9ms` 退化到 `156~159ms`。

下一步建议：

- 先固定 benchmark 环境，而不是继续改后处理代码。建议记录并对照：`CMAKE_CXX_COMPILER`、`CMAKE_BUILD_TYPE`、`FUXI_NOVA_ENABLE_SME/KBLAS/OPENMP_BENCH`、实际 link line、`numactl -H`、`lscpu -e=CPU,NODE,SOCKET,CORE`、运行时 CPU 频率和是否有其他进程。
- 为了避免把 CPU 频率/内存带宽退化误判为 layout 问题，建议增加一个独立 `memory_bandwidth_bench`，测 36 线程下本 NUMA 内的 memset/copy/triad 带宽。只要这个 bench 也只有个位数 GB/s，就说明当前环境不适合继续解释 layout 细节。
- 关于 numactl：为了降低吞吐率抖动而绑核是合理的，但应使用与目标 NUMA 的本地 memory policy 配对。`--physcpubind=0-35` 是否对应 `--membind=0` 或 `--preferred=16` 必须由 `numactl -H`/`lscpu -e` 确认，不能假设。

### 分析 Stage 3.4-B v4 NUMA 对照结果

已读取 `logs_nova/stage3-4/B-v4.log`。本轮主要验证上一轮怀疑的 NUMA/memory policy 问题。

关键结果：

```text
Stage 3.4-A, qkv_flow_bench, 同样使用 --physcpubind=0-35 --preferred=16:
  explicit_rope_then_pack:
    rope_compact_inplace  97.696955 ms
    pack_q                19.111454 ms
    pack_k                19.710841 ms
    pack_v                19.406711 ms
    total                155.926005 ms
    approx packed write bandwidth 4.841878 GB/s

  fused_rope_pack_qk:
    rope_pack_qk         172.715940 ms
    pack_v                19.145452 ms
    total                191.861434 ms
    approx packed write bandwidth 3.935000 GB/s
```

```text
Stage 3.4-B layout mode, windows=128, threads=36:
  no numactl:        direct_rope_pack 169.772770 ms, 4.446972 GB/s
  --localalloc:      direct_rope_pack 166.324217 ms, 4.539175 GB/s
  --membind=0:       direct_rope_pack 168.779954 ms, 4.473130 GB/s
  --preferred=16:    direct_rope_pack 169.913745 ms, 4.443282 GB/s
```

阶段性判断：

- 原始 Stage 3.4-A 日志中的 `explicit_rope_then_pack=9.012771ms` 与 B-v3/B-v4 的 `direct_rope_pack≈166ms` 不是同一运行条件下的公平对比。B-v4 证明：只要用 `--physcpubind=0-35 --preferred=16`，Stage 3.4-A 也会退化到 `155.9ms`。
- 因此上一轮 “B 比 A 慢 18x” 的第一解释应修正为：很大一部分差距来自目标机当前 NUMA/memory policy、运行环境或 build/runtime 条件，而不是 B 的 fused layout 本身必然慢 18x。
- 但是 Stage 3.4-B 的 layout mode 在 `no numactl`、`--localalloc`、`--membind=0`、`--preferred=16` 下都稳定在 `166~170ms`，说明目前还没有找到能让 B layout 回到 9ms 量级的 placement。
- `--localalloc` 和 `--membind=0` 没有明显改善，说明问题不只是 `preferred=16` 远端访存这么简单。可能还包括：当前目标机负载/频率状态、当前 build 与原始 Stage 3.4-A build 不一致、CPU 0-35 并非理想 NUMA 内核集合，或 memory tier/first-touch 行为与预期不符。
- Stage 3.4-A 在同样 bad policy 下的 `pack_q/k/v≈19ms`，而 B layout 的 whole `direct_rope_pack≈166ms`，两者已经在同一数量级。当前不能再用旧 A 的 `9ms` 作为直接优化目标，必须先复现或解释旧 A 的运行条件。

下一步建议：

1. 先补跑 Stage 3.4-A 的完整 NUMA 对照，确认旧 `9ms` 是否仍可复现：

```text
./build/qkv_flow_bench 50 5 128 both 36 nocheck
numactl --physcpubind=0-35 --localalloc ./build/qkv_flow_bench 50 5 128 both 36 nocheck
numactl --physcpubind=0-35 --membind=0 ./build/qkv_flow_bench 50 5 128 both 36 nocheck
numactl --physcpubind=0-35 --preferred=16 ./build/qkv_flow_bench 50 5 128 both 36 nocheck
```

2. 如果 Stage 3.4-A 的 `9ms` 在当前 build/环境下无法复现，应先把 target run condition 固定下来，例如 CPU list、NUMA node、DDR/HBM policy、当前 build options、是否链接 KBLAS/OpenMP、是否有其他进程干扰。否则继续比较 A/B layout 没有意义。

3. 如果 Stage 3.4-A 在某个明确 policy 下可以回到 `9ms`，再用同一 policy 跑 Stage 3.4-B layout mode。如果 B 仍是 `166ms`，再判断 `direct_rope_pack_from_fused_tiled()` 的 scratch 方案失败。

4. 如果确认是 B 的后处理代码问题，下一步不要继续微调当前 scratch 方案，而应给 `qkv_projection_flow_bench` 增加 postprocess variants：

```text
post=tiled_scratch       # 当前 v3/v4 路径
post=token_direct        # v2 token-major direct write baseline
post=split_stageA        # 先 split fused QKV 到 compact Q/K/V，再复用 Stage 3.4-A explicit rope+pack
```

这样可以直接回答：慢点来自 fused QKV 源 layout，还是来自当前 scratch 写法。

### 分析 Stage 3.4-B v3 目标机结果

已读取 `logs_nova/stage3-4/B-v3.log`。该日志包含四组命令，均使用：

```text
numactl --physcpubind=0-35 --preferred=16
```

结果摘要：

```text
check, windows=64, repeat=1:
  KBLAS projection       69.314669 ms
  KBLAS direct_rope_pack 83.839417 ms
  SME projection_pack_only  3.640580 ms
  SME projection_kernel_est 58.394211 ms
  SME projection           62.034791 ms
  SME direct_rope_pack     95.839508 ms
```

```text
layout, windows=128, repeat=20:
  direct_rope_pack 166.264997 ms
  approx packed write bandwidth 4.540792 GB/s

kblas, windows=128, repeat=10:
  projection       49.051665 ms, 23.087128 TF/s
  direct_rope_pack 164.141064 ms
  total            213.194872 ms

sme, windows=128, repeat=5:
  projection_pack_only  5.297320 ms
  projection_kernel_est 116.778995 ms
  projection            122.076314 ms, 9.276673 TF/s
  direct_rope_pack      165.403029 ms
  total                 287.480973 ms
```

正确性：

```text
direct postprocess self-check:
  Q/K/V max_abs=0, bit_mismatch=0, nonfinite=0

SME vs KBLAS after direct RoPE+pack:
  Q max_abs=0.005859 p50=0.666667% p90=1.898734% p99=15.675676% bad>1%=17928740 bad>5%=2009849 nonfinite=0
  K max_abs=0.003906 p50=0.666667% p90=1.960784% p99=16.267942% bad>1%=18230847 bad>5%=2092160 nonfinite=0
  V max_abs=0.003906 p50=0.636943% p90=1.666667% p99=13.548388% bad>1%=15997552 bad>5%=1730950 nonfinite=0
```

阶段性结论：

- HPCKit/KBLAS/OpenMP 链接问题已经解除，bench 能完整运行。
- SME projection 已从 v2 的 `3907.7ms` 降到 v3 的 `122.1ms`，说明上一轮 OpenMP/worker 对齐修复了主要异常。
- SME 的 `projection_pack_only=5.30ms` 已经接近旧 Stage 15 fused QKV scratch-pack 中的 `pack-only≈5.12ms`，所以 A scratch pack 不再是主要问题。
- SME 的慢点现在集中在 `projection_kernel_est=116.8ms`。旧 Stage 15 fused QKV scratch-pack hot 为 `84.422ms`，其中 approximate kernel 约 `79.3ms`；v3 kernel 仍明显偏慢。
- KBLAS projection `49.05ms` 很强，SME projection `122.08ms` 约为 KBLAS 的 `2.49x`。这说明当前 FuxiNova wrapper 虽然摆脱秒级错误，但还没有复现 Stage 15 的 SME GEMM 水平。
- `direct_rope_pack` 从 v2 的 `194ms` 降到 v3 的 `164~166ms`，只改善约 `15%`，仍远慢于 Stage 3.4-A 的 `9.01ms`。tile scratch 方案没有解决 postprocess 主问题。
- Stage 3.4-A 的 `explicit_rope_then_pack` 写带宽估算约 `83.8GB/s`，而 v3 `direct_rope_pack` 只有约 `4.5GB/s`。这个 `18x` 差距不能只用“多读一个 fused QKV buffer”解释。
- v3 correctness 没有 nonfinite，max_abs 也很小；但相对误差 p99 较高，主要仍可能来自 near-zero reference。后续建议增加 abs-error percentile 或 RMSE，避免只看相对误差。

当前最可疑点：

- 所有 B-v3 命令都使用 `--physcpubind=0-35 --preferred=16`。如果 CPU 0-35 与 memory node 16 不是同一个近端 NUMA/HBM pair，那么 `direct_rope_pack` 这类纯 bandwidth kernel 会被远端访存严重放大。KBLAS projection 是 compute-heavy，受影响相对小，因此不能用 KBLAS 正常来排除 NUMA 问题。
- 即使 NUMA 绑定是有意使用 CPU0 对应 HBM16，也应做对照，因为当前 `direct_rope_pack` 的有效带宽太低。
- `direct_rope_pack_from_fused_tiled()` 当前为了连续写 packed，引入了 per-thread scratch 和二次 memcpy。它把最终写变连续，但也增加了 scratch 写读，并且在 scratch 内形成多路 head stride。实测说明这条路线不是有效优化方向。

下一步建议先做隔离实验，不急着写 3.4-C：

```text
# 1. 用同样 numactl 跑 Stage 3.4-A，判断 9ms 是否在相同 NUMA policy 下还能保持
numactl --physcpubind=0-35 --preferred=16 \
  ./build/qkv_flow_bench 50 5 128 both 36 nocheck

# 2. 对 B-v3 layout mode 做 NUMA 对照
./build/qkv_projection_flow_bench 20 3 128 layout 36 nocheck 64
numactl --physcpubind=0-35 --localalloc \
  ./build/qkv_projection_flow_bench 20 3 128 layout 36 nocheck 64
numactl --physcpubind=0-35 --membind=<cpu0-local-ddr-node> \
  ./build/qkv_projection_flow_bench 20 3 128 layout 36 nocheck 64
numactl --physcpubind=0-35 --preferred=<cpu0-local-hbm-node> \
  ./build/qkv_projection_flow_bench 20 3 128 layout 36 nocheck 64
```

判断标准：

- 如果 Stage 3.4-A 在同样 `--preferred=16` 下也从 `9ms` 退化到百毫秒级，优先修 NUMA/HBM placement。
- 如果 Stage 3.4-A 仍是 `9ms`，而 B layout 仍是 `160ms`，说明问题在 `direct_rope_pack_from_fused_tiled()` 的循环和 scratch 方案，应回退 scratch，改成更接近 Stage 3.4-A 的 staged explicit 路径，或者直接进入 producer-direct packed output 设计。
- SME projection 的下一步应先复现 Stage 15 编译/运行条件，包括 OpenMP worker 是否启用。为此 `qkv_projection_flow_bench` 后续会在 build 行输出 `SME_OPENMP_WORKER=ON/OFF`。

### 修复 Stage 3.4-B 目标机 HPCKit/KBLAS 链接依赖

目标机启用 KBLAS/SME bench 时出现链接错误：

```text
libmpi.so: undefined reference to opal_hwloc201_hwloc_*
libkblas.so: undefined reference to omp_get_supported_active_levels@OMP_5.0.1
```

判断：

- 这不是 FuxiNova 代码显式调用 MPI，也不是 `qkv_projection_flow_bench` 的逻辑问题。
- `omp_get_supported_active_levels@OMP_5.0.1` 来自 OpenMP runtime。`libkblas.so` 本身依赖 OpenMP，因此只要 `FUXI_NOVA_ENABLE_KBLAS=ON` 就必须链接 `OpenMP::OpenMP_CXX`，不能只在 SME OpenMP worker 打开时链接。
- `opal_hwloc201_hwloc_*` 来自 HPCKit HMPI/OpenMPI 的间接依赖链。目标机链接器已经把 `/root/HPCKit/25.2.0/hmpi/gcc/release/hmpi/lib/libmpi.so` 拉进来，但没有解析到其 `open-pal/open-rte/hwloc` 依赖，属于 HPCKit 库链路解析问题。

CMake 修复：

- `FUXI_NOVA_ENABLE_KBLAS=ON` 时改为 `find_package(OpenMP REQUIRED)`。
- KBLAS target 现在显式链接 `OpenMP::OpenMP_CXX`，用于满足 `libkblas.so` 的 OpenMP 符号。
- 新增 `FUXI_NOVA_HPCKIT_ROOT` 和 `FUXI_NOVA_HMPI_ROOT` cache path，默认指向 `/root/HPCKit/25.2.0` 和 `/root/HPCKit/25.2.0/hmpi/gcc/release/hmpi`。
- KBLAS target 增加 `-Wl,-rpath-link,<kblas-lib-dir>` 和 `-Wl,-rpath-link,<hmpi-lib-dir>`，帮助 linker 解析 shared library 的间接依赖。
- 如果目标机存在 `libmpi`、`libopen-rte`、`libopen-pal`、`libhwloc`，CMake 会把它们作为可选依赖链接到 KBLAS bench target 后面，避免 HMPI 依赖链未展开导致 undefined reference。

如果目标机仍报 MPI/hwloc 链接错误，下一步应检查实际 link line 是否使用了 MPI compiler wrapper 或环境变量注入了 MPI：

```text
cmake --build build --target qkv_projection_flow_bench --verbose
```

若 link line 中出现不期望的 `mpicxx`/`mpiCC`，应改用 HPCKit GCC 编译器重新配置干净 build 目录，例如：

```text
rm -rf build
CXX=/root/HPCKit/25.2.0/compiler/gcc/bin/g++ cmake -S . -B build ...
```

补充修复：

目标机后续仍报：

```text
libkblas.so: undefined reference to omp_get_supported_active_levels@OMP_5.0.1
```

这说明 `OpenMP::OpenMP_CXX` 仍没有把 KBLAS 需要的、带 `OMP_5.0.1` 符号版本的 OpenMP runtime 链进去，或者 CMake 找到的 OpenMP runtime 与 HPCKit KBLAS 编译时使用的 runtime 不一致。

因此 CMake 进一步改为：

- 新增 `FUXI_NOVA_GCC_ROOT`，默认 `/root/HPCKit/25.2.0/compiler/gcc`。
- `FUXI_NOVA_ENABLE_KBLAS=ON` 时显式在 `${FUXI_NOVA_GCC_ROOT}/lib64`、`${FUXI_NOVA_GCC_ROOT}/lib` 和 `${FUXI_NOVA_GCC_ROOT}/lib/gcc/aarch64-linux-gnu/12.3.1` 下查找 `libgomp.so`。
- 如果找到 HPCKit `libgomp.so`，则把它显式追加到 KBLAS bench target 的 link libraries 中，并增加对应 `-Wl,-rpath-link,<gomp-lib-dir>`。
- `OpenMP::OpenMP_CXX` 仍保留，用于 OpenMP compile/link flags；显式 `libgomp.so` 用于保证 `libkblas.so` 的 `OMP_5.0.1` 符号由匹配 runtime 提供。

如果仍失败，应在目标机检查：

```text
readelf -Ws /root/HPCKit/25.2.0/compiler/gcc/lib64/libgomp.so | grep omp_get_supported_active_levels
cmake --build build --target qkv_projection_flow_bench --verbose
```

预期 link line 中应在 `libkblas.so` 之后出现 HPCKit 的 `libgomp.so` 路径。

## 2026-05-16

### 分析 Stage 3.4-B v2 并改进后处理与 SME worker 对齐

已读取目标机 Stage 3.4-B v2 结果：

```text
log: logs_nova/stage3-4/B-v2-nocheck.log
windows=128, threads=36, repeat=5, mode=both

KBLAS:
  projection        47.419965 ms, 23.881546 TF/s
  direct_rope_pack 194.234981 ms
  total            241.657424 ms

SME:
  projection       3907.689568 ms, 0.289803 TF/s
  direct_rope_pack  191.894929 ms
  total            4099.585930 ms
```

正确性日志：

```text
log: logs_nova/stage3-4/B-v2-check.log
windows=64, threads=36, repeat=1, mode=both

SME vs KBLAS after direct RoPE+pack:
  Q max_abs=0.005859 max_rel=50186.957031% mismatched_bits=51626793 nonfinite=0
  K max_abs=0.003906 max_rel=48817.574219% mismatched_bits=51520117 nonfinite=0
  V max_abs=0.003906 max_rel=52890.062500% mismatched_bits=52201679 nonfinite=0
```

阶段性判断：

- KBLAS fused QKV projection 已从 v1 的 `140.6ms` 改善到 `47.4ms`，这说明上一轮 fused-row 读取修复是有效的，且 KBLAS projection 本身已经处于合理区间。
- `direct_rope_pack` 从 `469ms` 降到 `194ms`，但仍明显不对。它的近似 packed QKV 写带宽只有约 `3.9GB/s`，而 Stage 3.4-A 同等 full-window layout flow 约 `9ms`。这说明 v2 已经修复 fused QKV row-major 大步长读取，但 packed Q/K/V 写入仍是多路大步长交错写，破坏 cache/write-combine。
- v2 的 correctness 不应直接解释为“SME 结果坏掉”。`max_abs=0.0039~0.0059` 很小，`nonfinite=0`；巨大 `max_rel` 主要来自 reference 接近 0，`mismatched_bits` 对 KBLAS vs SME 这种不同累加顺序没有判别价值。应改用 Stage 15 同口径：`max_abs`、相对误差 p50/p90/p99、`bad>1%`、`bad>5%`、`nonfinite`。
- SME projection 仍只有 `0.29TF/s`，不能代表 SME kernel 潜力。Stage 15 已在同类 fused QKV shape 上得到 scratch-pack SME hot `84.422ms`，只比 fused KBLAS 慢 `5.80%`。当前 v2 更可能是临时 `std::thread` wrapper / worker 结构没有复现 Stage 15 的 OpenMP scratch-pack 路径。

本轮修复：

- `qkv_projection_flow_bench.cpp` 的 `direct_rope_pack` 改为 tile scratch 后处理。每线程使用 `post_scratch/thread=288KiB`，`post_tile_tokens=32`，先按 token 连续读取 fused QKV row 并把 RoPE 后的 Q/K/V 写入 L2 scratch，再按 head/token 顺序连续 memcpy 到最终 `QPacked/KPacked/VPacked`。
- 这个版本的目标是把 v2 中 72 路交错大步长写变成按 head 的连续 packed-layout store，同时保持 fused QKV 的 row-contiguous read。
- `CheckStats` 改为输出 `max_abs`、`max_rel`、`p50/p90/p99`、`bad>1%`、`bad>5%`、`bit_mismatch`、`nonfinite` 和 `compared`。后续判断以 percentile 和 bad-count 为主，不再用 bit mismatch 作为主要正确性指标。
- `sme_tail_padding_sme.cpp` 新增可选 OpenMP worker 路径。`FUXI_NOVA_ENABLE_SME=ON` 且 `FUXI_NOVA_ENABLE_OPENMP_BENCH=ON` 时，CMake 会尝试链接 `OpenMP::OpenMP_CXX`，SME scratch-pack wrapper 优先使用 OpenMP `num_threads(threads)` 调度；找不到 OpenMP 时回退现有 `std::thread`。
- `qkv_projection_flow_bench` 的 SME 输出新增 `projection_pack_only` 和 `projection_kernel_est`。`projection_pack_only` 单独测 A scratch pack，`projection_kernel_est = projection - projection_pack_only` 只用于近似判断 kernel/worker 是否异常。

本地默认路径验证：

```text
cmake --build build --target qkv_projection_flow_bench -j 4
./build/qkv_projection_flow_bench 2 1 2 layout 2 check 64

direct postprocess self-check:
  Q/K/V max_abs=0, bit_mismatch=0, nonfinite=0
```

下一轮目标机建议运行：

```text
cmake -S . -B build \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_ENABLE_KBLAS=ON \
  -DFUXI_NOVA_ENABLE_OPENMP_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF
cmake --build build --target qkv_projection_flow_bench -j $(nproc)

# 先只测后处理，判断 tile scratch 是否把 direct_rope_pack 拉回合理量级
numactl -C <one-numa-core-list> -m <numa-id> \
  ./build/qkv_projection_flow_bench 20 3 128 layout 36 nocheck 64

# 再测 KBLAS pipeline
numactl -C <one-numa-core-list> -m <numa-id> \
  ./build/qkv_projection_flow_bench 10 2 128 kblas 36 nocheck 64

# 最后测 SME pipeline，并重点看 projection_pack_only/projection_kernel_est
numactl -C <one-numa-core-list> -m <numa-id> \
  ./build/qkv_projection_flow_bench 5 1 128 sme 36 nocheck 64

# 正确性仍用 windows=64 或 128，因为 M=windows*625 必须整除 m_block=64
numactl -C <one-numa-core-list> -m <numa-id> \
  ./build/qkv_projection_flow_bench 1 0 64 both 36 check 64
```

下一步判断标准：

- 如果 `layout` mode 的 `direct_rope_pack` 仍远高于 Stage 3.4-A 的 `9ms`，优先继续优化后处理线程划分/NUMA/写路径，而不是推进 producer-direct-pack。
- 如果 `direct_rope_pack` 明显下降，但 SME projection 仍是秒级，说明问题集中在 SME wrapper/streaming worker，需要把 Stage 15 的 scratch-pack worker 进一步逐行对齐，或暂时把 fused KBLAS 作为 QKV baseline 继续推进 attention core。
- 如果 SME projection 回到 `80~100ms` 量级，Stage 3.4-B 才能进入下一步 3.4-C：研究 SME output store / ZA readout 直接写 packed Q/K/V，并考虑 RoPE 融合。

### 分析并修复 Stage 3.4-B SME 异常慢的两个实现问题

已读取目标机 Stage 3.4-B 结果：

```text
log: logs_nova/stage3-4/B-nocheck.log
windows=128, threads=36, repeat=10, mode=both

KBLAS:
  projection        140.577362 ms, 8.055793 TF/s
  direct_rope_pack  469.572025 ms
  total             610.153354 ms

SME:
  projection       6325.018927 ms, 0.179045 TF/s
  direct_rope_pack  475.114927 ms
  total            6800.136985 ms
```

这个结果有两个异常：

- `direct_rope_pack` 在 KBLAS 和 SME 后都约 `470ms`，但 Stage 3.4-A 同等数据量的 layout flow 只有约 `9ms`。
- SME projection 只有 `0.179 TF/s`，与 Stage 15 中 SME scratch-pack 接近 KBLAS 的历史结论完全不一致。

根因分析：

- `qkv_projection_flow_bench.cpp` 的 `direct_rope_pack_from_fused()` 原先按 `head -> token` 遍历 fused QKV。由于 fused QKV 是 row-major `[M,4608]`，这会让同一个 head 的相邻 token 读取间隔 `4608 bf16 = 9KiB`，基本变成大 stride 扫描，破坏 cache/TLB 和预取，所以后处理从 9ms 级膨胀到 470ms。
- `sme_tail_padding_sme.cpp` 的 `sme_gemm_scratch_worker_4za()` 是 `__arm_streaming` 函数，但每个 `m_block` 内调用普通非 streaming helper `pack_a_block_2way_row_contiguous()` 做 A scratch-pack。这个写法可能在目标工具链上触发大量 streaming-mode ABI/状态切换，导致 SME projection 被严重拖慢。

修复：

- 将 `direct_rope_pack_from_fused()` 改为 `token -> head` 遍历，使 fused QKV 读取保持在同一 row 内连续访问；packed Q/K/V 写入仍按目标 layout 写。
- 将 A scratch-pack 内联到 `sme_gemm_scratch_worker_4za()` 内部，避免 streaming worker 每个 block 调非 streaming helper。

本地默认路径验证：

```text
cmake --build build --target qkv_projection_flow_bench -j 4
./build/qkv_projection_flow_bench 2 1 1 layout 1 check 64

direct_rope_pack: 约 0.26 ms/window
Q/K/V self-check: mismatched_bits=0, nonfinite=0
```

补充：此前建议的 `windows=8` check 命令是错误的。因为 `M=windows*625`，当前 `m_block=64` 时 SME 要求 `M % 64 == 0`；`windows=8` 得到 `M=5000`，不能进入 SME 路径。可用于 SME check 的窗口数应为 `64` 或 `128`。

下一轮目标机建议拆分运行，先确认修复效果：

```text
# 只测后处理，确认 direct_rope_pack 不再是 470ms
numactl -C <one-numa-core-list> -m <numa-id> \
  ./build/qkv_projection_flow_bench 20 3 128 layout 36 nocheck 64

# KBLAS + 修复后的后处理
numactl -C <one-numa-core-list> -m <numa-id> \
  ./build/qkv_projection_flow_bench 10 2 128 kblas 36 nocheck 64

# SME projection + 修复后的后处理
numactl -C <one-numa-core-list> -m <numa-id> \
  ./build/qkv_projection_flow_bench 5 1 128 sme 36 nocheck 64
```

如果 SME projection 仍然显著慢于 KBLAS，下一步应把 `qkv_projection_flow_bench` 的 SME projection wrapper 改成复用 Stage 15 `linear_gemm_bench.cpp` 中已验证的 OpenMP scratch-pack worker 结构，而不是当前临时 `std::thread` wrapper。

### 修复 Stage 3.4-B 目标机编译错误

目标机同时启用 `FUXI_NOVA_ENABLE_KBLAS=ON` 和 `FUXI_NOVA_ENABLE_SME=ON` 时，`qkv_projection_flow_bench.cpp` 中的 `run_kblas_vs_sme_check()` 会被编译。该函数调用 `print_check_line()`，但 `print_check_line()` 的定义位于其后，导致编译错误：

```text
error: 'print_check_line' was not declared in this scope
```

修复：

- 在 `run_kblas_vs_sme_check()` 前为 `print_check_line(const char*, const CheckStats&)` 添加前置声明。
- 本地默认路径 `FUXI_NOVA_ENABLE_KBLAS=OFF`、`FUXI_NOVA_ENABLE_SME=OFF` 已重新构建 `qkv_projection_flow_bench` 通过。

### 实现 Stage 3.4-B QKV projection flow benchmark

已读取 Stage 3.4-A 目标机结果：

```text
log: logs_nova/stage3-4/A.log
windows=128, threads=36, repeat=50

explicit_rope_then_pack total = 9.012771 ms
  rope_compact_inplace 3.218156 ms
  pack_q               1.891926 ms
  pack_k               2.062237 ms
  pack_v               1.840407 ms

fused_rope_pack_qk total = 9.281929 ms
  rope_pack_qk         7.430234 ms
  pack_v               1.851652 ms
```

结论：

- full-window QKV layout flow 大约是 `9ms` 量级。
- 简单的 `RoPE while pack` 没有比 explicit 路径更快，说明“已有 compact Q/K/V 之后再融合 RoPE+pack”不是主要收益点。
- 后续更有价值的方向是让 QKV producer 直接输出 downstream layout，避免 compact Q/K/V 中间 buffer 的生成和再读取。

新增 `bench/qkv_projection_flow_bench.cpp` 和 CMake target `qkv_projection_flow_bench`。

Stage 3.4-B pipeline：

```text
Hidden [windows*625,1536]
  -> fused QKV projection [windows*625,4608]
  -> direct RoPE + attention-pack Q/K/V [windows,24,640,64]
```

支持 mode：

- `layout`：只从 synthetic fused QKV 测 `direct_rope_pack`，不计 GEMM。
- `kblas`：需要 `FUXI_NOVA_ENABLE_KBLAS=ON`，调用 fused KBLAS QKV GEMM。
- `sme`：需要 `FUXI_NOVA_ENABLE_SME=ON`，调用当前学习版 4-ZA SME scratch-pack fused QKV GEMM。
- `both`：同时输出 KBLAS 与 SME 路径；若同时启用 KBLAS/SME 且 `check`，会对拍两者经过 direct RoPE+pack 后的 Q/K/V packed 输出。

CMake 更新：

- 新增 `FUXI_NOVA_ENABLE_KBLAS`，默认 `OFF`。
- 新增 `FUXI_NOVA_KML_ROOT`，默认 `/root/HPCKit/25.2.0/kml/gcc`。
- `FUXI_NOVA_ENABLE_KBLAS=ON` 时查找 `kblas.h` 和 `libkblas`，并为 bench target 添加 `BGEMM`、KML include/lib。

SME helper 更新：

- `bench/sme_tail_padding_sme.h/.cpp` 新增 `sme_gemm_4za_scratch_packed_b_workspace`。
- 该 wrapper 接收 row-major A 和 already-packed B，内部按 `m_block` 做 A scratch-pack 后立即 GEMM。
- B-side weight pack 视为 static/offline pack，不计入 hot total。

本地验证：

```text
cmake -S . -B build \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_ENABLE_SME=OFF \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF
cmake --build build --target qkv_projection_flow_bench -j 4

./build/qkv_projection_flow_bench 2 1 1 layout 1 check 64
direct postprocess self-check: Q/K/V mismatched_bits=0, nonfinite=0

./build/qkv_projection_flow_bench 1 0 1 both 1 nocheck 64
正确提示 KBLAS build=OFF、SME build=OFF
```

目标机建议：

```text
cmake -S . -B build \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_ENABLE_KBLAS=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF
cmake --build build --target qkv_projection_flow_bench -j $(nproc)

numactl -C <one-numa-core-list> -m <numa-id> \
  ./build/qkv_projection_flow_bench 10 2 128 both 36 nocheck 64

numactl -C <one-numa-core-list> -m <numa-id> \
  ./build/qkv_projection_flow_bench 1 0 64 both 36 check 64
```

阶段性边界：

- 3.4-B 还没有让 SME GEMM 直接写 `QPacked/KPacked/VPacked`。
- 当前路径是 `SME/KBLAS fused QKV -> fused row-major QKV -> direct RoPE+pack`。
- 如果 3.4-B 结果显示 projection 明显主导，下一步优先继续优化 fused QKV GEMM；如果 `direct_rope_pack` 仍占比高，再做 3.4-C：在 SME output store/ZA readout 阶段直接写 packed Q/K/V，并研究 RoPE 融合。

### 实现 Stage 3.4-A QKV layout flow benchmark

新增 `bench/qkv_flow_bench.cpp` 和 CMake target `qkv_flow_bench`。

本阶段先不把 QKV projection GEMM 混入计时，只测试 GEMM 输出之后的 layout flow：

```text
compact Q/K/V [windows,625,24,64]
  -> RoPE
  -> attention packed Q/K/V [windows,24,640,64]
```

设计原因：

- 旧框架的 `Acquire QKV` 瓶颈既包含 GEMM，也包含 RoPE、split、transpose/reorder 和 pack。
- 如果一开始把 GEMM、RoPE、pack 全部混在一起，无法判断 producer-direct-pack 是否值得做。
- Stage 3.4-A 先单独量化 `RoPE + compact->attention-pack`，为后续 fused SME QKV projection 直接写 attention layout 提供依据。

bench variant：

- `explicit_rope_then_pack`：compact Q/K 原地 RoPE，然后 Q/K/V 分别 pack 到 `[windows,24,640,64]`。
- `fused_rope_pack_qk`：读取 compact Q/K，执行 RoPE，并直接写 packed Q/K；V 只做 compact 到 packed copy。

其他实现点：

- RoPE 语义对齐 PyTorch/旧 C++：`rope_scale=6.25`，head_dim 内 `[real,imag]` 交替旋转。
- padding token `[625:640]` 清零，不参与后续 softmax。
- 新增轻量 `ThreadTeam`，用固定 worker 线程按 window 分片执行，避免把每个阶段反复创建 `std::thread` 的开销误计为 layout 成本。
- 支持 `check/nocheck`。全窗口性能测试建议用 `nocheck`，小窗口 smoke 用 `check` 做 bitwise 对拍。

运行建议：

```text
cmake -S . -B build \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_ENABLE_SME=OFF
cmake --build build --target qkv_flow_bench -j $(nproc)

# 小窗口正确性 smoke
./build/qkv_flow_bench 3 1 2 both 2 check

# 目标机 NUMA 内全窗口 production-like layout flow
./build/qkv_flow_bench 50 5 128 both 36 nocheck
```

本地验证：

```text
./build/qkv_flow_bench 2 1 1 both 1 check
Q/K/V fused vs explicit: mismatched_bits=0, nonfinite=0

./build/qkv_flow_bench 2 1 2 both 2 check
Q/K/V fused vs explicit: mismatched_bits=0, nonfinite=0
```

阶段性解释：

- Stage 3.4-A 不是最终 QKV benchmark，因为它没有计入 `Hidden x Wqkv` GEMM。
- 它的论文价值在于拆出并证明 layout fusion 的独立收益空间：`RoPE while pack` 是 producer-direct-pack 的前置形态。
- 下一步应做 Stage 3.4-B：接入 fused QKV projection，比较 KBLAS fused QKV、当前 SME scratch-pack QKV，以及“SME 计算后直接写 packed Q/K/V”的路径。

### 补充 Stage 3.2 withmask 波动结论并暂缓 Stage 3.3

已读取 `logs_nova/stage3-2/sme_attention_slice_bench_withmask.log` 和 `sme_attention_slice_bench_withmask_2.log`。

两次 `withmask` 运行都保持 correctness 正常、无 nonfinite，但 masked variant 的 QK 单项性能出现很大波动：

```text
sme_attention_slice_bench_withmask.log:
  shifted_edge_mask_odd qk_sme=0.196187 ms, qk_eff_GF/s=254.859
  hot_total=6.285926 ms

sme_attention_slice_bench_withmask_2.log:
  shifted_edge_mask_odd qk_sme=0.511350 ms, qk_eff_GF/s=97.780
  hot_total=7.117111 ms
```

分析结论：

- mask 只参与 `S * 0.125 + mask` 后的 softmax，不改变 QK GEMM 输入、packed layout 或 SME kernel。
- 因此 QK 在 masked variant 中从 `0.196ms` 到 `0.511ms` 的变化不应解释为 mask 逻辑导致 kernel 变慢。
- 更可能的原因是目标机运行态波动：调频、抢占、core migration、SME streaming state、cache/L2 状态，或小计时窗口被其他事件污染。
- Stage 3.2 后续评价应继续以 `hot_total`、softmax 占比和 correctness 为主，不追逐单次 `qk_sme` GFLOP/s。

Stage 3.3 暂时搁置：

- 用户尚未确认目标平台 DDR/HBM 是否能用用户态方式做异步 DMA/prefetch。
- 在 prefetch 表达方式和 copy/compute overlap 机制明确前，动态 HBM scheduler 不进入第一版主线。
- 第一版继续采用 DDR-first，HBM 保留为后续 ablation。

### Stage 3.1 接入可选 SME kernel benchmark

在 `sme_tail_padding_bench` 中接入目标机可选 SME 路径：

- `CMakeLists.txt` 新增 `FUXI_NOVA_ENABLE_SME` 开关，默认 `OFF`，避免本地构建依赖 `<arm_sme.h>`。
- 新增 `bench/sme_tail_padding_sme.h` 和 `bench/sme_tail_padding_sme.cpp`，将工作区 `sme_test.cpp` 中的 4-ZA bf16 GEMM 学习核改造成可变 `M/N/K` 的 packed GEMM kernel。
- `bench/sme_tail_padding_bench.cpp` 现在会先运行 portable reference，再在 `FUXI_NOVA_ENABLE_SME=ON` 且运行时 `__arm_has_sme()` 可用时运行 SME kernel-only benchmark。
- bench 输出 runtime `svcntw`、bf16 lanes、shape skip 原因、kernel-only ms、effective/physical GFLOP/s 和 bf16 reference 对拍误差。
- 当前 SME kernel 只支持 `K%2==0`、`M%(4*svcntw)==0`、`N%svcntw==0` 的 shape；`625` compact case 会 skip，`640` padded case 是本阶段重点。

目标机运行建议：

```text
cmake -S . -B build \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF
cmake --build build --target sme_tail_padding_bench -j $(nproc)
./build/sme_tail_padding_bench 100 5
```

本地已验证默认 `FUXI_NOVA_ENABLE_SME=OFF` 路径可以配置、编译并运行 `sme_tail_padding_bench`。SME=ON 路径需要目标机验证。

补充修复：

- 修正 `sme_tail_padding_bench.cpp` 中 SME wrapper 调用的命名空间限定，显式调用 `fuxi_nova::bench::sme_gemm_4za_packed`。

目标机 Stage 3.1 初测结果已拉取到 `logs_nova/stage3-1/sme_tail_padding_bench.log`：

```text
svcntw=16, bf16_lanes=32, sme_repeat=3

attention_qk_padded_640:   0.166 ms, 301.246 effective GF/s, max_rel=0.685%, nonfinite=0
attention_pv_padded_640:   0.146 ms, 342.520 effective GF/s, max_rel=0.781%, nonfinite=0
canonical_rows_padded_640: 0.204 ms, 401.548 effective GF/s, max_rel=0.781%, nonfinite=0
```

compact `625` case 按预期被 skip：QK/canonical row 是 `M` 不满足 `4*svcntw` 对齐，PV 是 `K=625` 不满足 2-way bf16 外积的偶数 K 约束。

结论：

- attention consumer layout 继续采用 `625 -> 640` padding。
- 短期不实现通用 625 tail SME kernel。
- 下一步应该 benchmark `SME QK -> valid-token softmax -> SME PV` 的 production-like attention slice，并单独计时 pack/direct-pack 成本。

100 轮复测已更新到同一日志，结果基本一致：

```text
svcntw=16, bf16_lanes=32, sme_repeat=100

attention_qk_padded_640:   0.167 ms, 299.339 effective GF/s, max_rel=0.685%, nonfinite=0
attention_pv_padded_640:   0.146 ms, 341.564 effective GF/s, max_rel=0.781%, nonfinite=0
canonical_rows_padded_640: 0.202 ms, 406.249 effective GF/s, max_rel=0.781%, nonfinite=0
```

Stage 3.1 判定通过。

### 实现 Stage 3.2 SME attention slice benchmark

新增 `bench/sme_attention_slice_bench.cpp` 和 CMake target `sme_attention_slice_bench`。

该 benchmark 用 production-like 单个 window-head attention slice 验证 Stage 3.1 的 QK/PV kernel-only 结果能否组成完整 attention core：

```text
Q/KT/V input pack
SME QK
valid-token softmax
P pack
SME PV
```

固定 shape：

```text
valid_tokens=625
padded_tokens=640
head_dim=64
Q  [640,64]
KT [64,640]
V  [640,64]
S/P [640,640]
O  [640,64]
```

bench 拆分输出：

- `input_pack_only`：Q/KT/V 的 2-way pack 成本，长期应由 QKV producer-direct-pack 消除。
- `qk_sme`：SME QK kernel time。
- `softmax_valid`：只处理 `625x625` valid token 的 softmax。
- `p_pack`：PV 前把 row-major P pack 成 SME A-side layout 的成本。
- `pv_sme`：SME PV kernel time。
- `hot_total`：不含 input pack 的 attention core hot path。
- `cold_total_est`：`hot_total + input_pack_only`，用于估计当前没有 producer-direct-pack 时的成本。

目标机运行建议：

```text
cmake -S . -B build \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF
cmake --build build --target sme_attention_slice_bench -j $(nproc)
./build/sme_attention_slice_bench 100 5 1
```

本地已验证默认 `FUXI_NOVA_ENABLE_SME=OFF` 路径可以配置、编译并运行 reference 路径。目标机 SME=ON 路径待验证。

目标机 Stage 3.2 结果已拉取到 `logs_nova/stage3-2/`。

`3 3 1` 配置：

```text
input_pack_only 0.032873 ms
qk_sme          0.189077 ms, 264.442 effective GF/s
softmax_valid   4.859312 ms
p_pack          0.328931 ms
pv_sme          0.218764 ms, 228.557 effective GF/s
hot_total       5.596128 ms
cold_total_est  5.629002 ms
S/P/O nonfinite=0
```

`100 10 1` 配置：

```text
input_pack_only 0.025506 ms
qk_sme          0.278541 ms, 179.507 effective GF/s
softmax_valid   4.967085 ms
p_pack          0.355639 ms
pv_sme          0.214412 ms, 233.195 effective GF/s
hot_total       5.815760 ms
cold_total_est  5.841267 ms
S/P/O nonfinite=0
```

结论：

- Stage 3.2 判定通过。
- `qk_sme` 单项 GFLOP/s 对 repeat 和运行状态敏感，`100 10 1` 下观测到 `180~230 GF/s` 区间波动可以接受。
- 由于 QK 绝对时间约 `0.2ms`，小的调频、抢占、cache/L2 状态或 core migration 都会被 GFLOP/s 指标放大。
- 更可靠的评价指标是 `hot_total` 和瓶颈占比。当前 `softmax_valid` 约占 hot path 的 `85%~87%`，`p_pack` 约 `6%`，QK/PV GEMM 已经不是 Stage 3.2 主瓶颈。
- 下一步 attention core 优化应优先考虑 softmax/online tiled attention 和减少 `S/P [640,640]` 物化，而不是继续追逐 QK/PV 的单项 GFLOP/s。

补充更新：

- `sme_attention_slice_bench` 明确输出 `scale=0.125`，即 softmax 输入已经执行 `S * (1/sqrt(64)) = S / 8`。
- softmax 路径新增 optional shifted-window mask，计算逻辑为 `S * 0.125 + mask` 后再做 valid-token softmax。
- 新增 `argv[4]` mode：`nomask`、`mask`、`both`，默认 `both`。
- `nomask_even` 用于偶数层 attention；`shifted_last_row_mask_odd` 用于奇数层 shifted-window 最后一行窗口。
- mask value 为 `-100.0`，当前按照 PyTorch/C++ 现有逻辑按高度方向 split：`split = 25 * (25 - 12) = 325`，前 13 行 token 与后 12 行 token 互相屏蔽。
- 单个 masked edge window 的非零 mask 项为 `195000 / 409600`。
- 该 benchmark 仍不是 FlashAttention，而是完整物化 `S/P [640,640]` 的基础 attention core；padding token 不参与 softmax，仍只对前 `625` 个 valid token 做 softmax。

进一步澄清 shifted mask 和 HBM 策略：

- mask variant 改名为 `shifted_last_row_mask_odd`，避免误解为所有 edge window 都 mask。
- 完整 window grid 为 `8 x 16`；奇数层只有最后一行纬度窗口需要 mask，前 7 行窗口不 mask。
- 经度方向自然回绕，因此不做列方向屏蔽。
- 单个 masked last-row window 中仍是前 13 行 token 与后 12 行 token 互相屏蔽，非零 mask 项 `195000 / 409600`。
- FuxiNova 第一版默认采用 DDR-first memory policy，不启用 HBM。
- HBM 保留为后续 ablation 开关，因为不做 FlashAttention 时，完整物化 `S/P [640,640]` 的基础 attention core 会造成较大 workspace 压力，默认路径不应该假设 HBM 可承载这些中间结果。
- `MemoryTier::HBM` 和 `HbmLease` API 保留，但 `make_stage1_default_memory_plan()` 默认 policy 改为 `MemoryPlacementPolicy::DdrOnly`；显式 `HbmAblation` 才把 hot buffers 标记为 HBM candidate。

### 新增 FuxiNova 第一版设计文档

新增 `docs/00_project_goals.md`、`docs/01_model_dataflow.md`、`docs/02_layout_and_memory_principles.md`、`docs/03_execution_plan_v0.md`、`docs/04_reference_and_validation.md`。

核心结论：

- FuxiNova 是 fixed-shape 9km 单步推理实现，不是通用 runtime。
- 优化路径不再以 `dnnl::memory` 作为核心 tensor 表示。
- 热路径使用 raw pointer、显式 layout、显式 DDR/HBM tier。
- KBLAS 保留为 fallback/reference，不拥有 tensor layout。
- 第一阶段优先实现 QKV flow slice。

### 文档中文化

将第一版英文设计文档整体改为中文，保留 C++ 类型名、layout 名、backend 名、环境变量和文件名。

### 收敛第一批设计问题

根据新的设计讨论，更新执行计划和 layout 原则：

- 优化路径不需要完整支持 f32 activation execution；f32 主要用于权重源数据、reference、dump/compare 和少量权重处理。
- 需要 pack 的权重尽量静态 pack，并要求有体系化脚本和文档记录“基础权重 -> packed 权重”的生成关系。
- 第一版 QKV flow benchmark 优先使用真实 hidden dump；synthetic input 只作为 smoke test。
- Block 内长期 canonical hidden layout 采用 `HiddenWindowMajor`。
- 动态 HBM prefetch/overlap 暂不进入第一版实现，只保留 API 和后续 microbench 入口。
- Dump 规范采用 FuxiNova 自定义 rank-aware 目录，不沿用旧 C++ 硬编码路径。

### 新增优化数据流图设计

新增 `docs/05_optimized_dataflow_graph.md`，以数据流图形式描述单步 fixed-shape 推理的主要 tensor、shape、规模、建议 layout 和建议 DDR/HBM tier。

核心结论：

- PyTorch 中的 `[200,400,1536]`、`[80000,1536]`、`[128,625,1536]` 不应该都物化成不同 buffer；FuxiNova 优化路径应以 `HiddenWindowMajor [128,625,1536]` 作为 block 主物理 layout。
- `depths=[5,5,5,5,5,5]` 对优化实现没有必要，直接写死 `kBlocks=30`。
- `batch=1`、`steps=1`、`n_predict_step=1` 都可以进入 static config。
- Runtime init 可以显著轻量化：权重转换和 packing 尽可能离线静态完成，runtime init 主要负责加载 packed 权重、校验版本、分配静态 memory plan 和设置 NUMA/HBM/thread 环境。

### 新增 SVG 图形版数据流

新增 `docs/06_dataflow_diagrams.md` 和 `docs/diagrams/` 下三张 SVG：

- `fuxi_nova_overview.svg`：全模型单步推理主数据流。
- `swin_block_flow.svg`：单个 SwinBlock 内部热路径。
- `hbm_workspace_lifetime.svg`：HBM workspace 生命周期和 alias 关系。

这些 SVG 用于替代纯文字伪图，方便直接查看 shape、size、layout、tier 和关键融合点。

### 明确 packing 分层策略

更新 `02_layout_and_memory_principles.md`、`05_optimized_dataflow_graph.md` 和 `06_dataflow_diagrams.md`，明确区分三类 layout：

- `HiddenWindowMajor` 这类 canonical layout，用作跨 stage/block boundary 的稳定物理布局。
- `QPackedAttention/KPackedAttention/VPackedAttention` 这类 consumer packed layout，可以作为 attention stage 的输入契约。
- `SmeA2Way/SmeB2Way`、VL interleave、tile padding 这类 kernel micro packing，不进入全局主数据流。

QKV 路线调整为两阶段：

- v0 correctness：`QKV GEMM -> RoPE -> explicit pack_qkv_attention`，显式计时 pack 成本。
- v1 optimized：QKV producer 直接写 `QPackedAttention/KPackedAttention/VPackedAttention`，减少 Q/K/V 中间写读。

### 实现 Stage 1 基础设施骨架

新增最小可编译 C++ 工程骨架：

- `CMakeLists.txt`：构建 `fuxi_nova_core` 和可选 smoke executable。
- `include/fuxi_nova/static_config.h`：集中定义 9km fixed-shape 常量，例如 `batch=1`、`kBlocks=30`、`Hidden=1536`、`Windows=128`。
- `include/fuxi_nova/dtype.h`：定义 `DType` 和 dtype 字节数/string helper。
- `include/fuxi_nova/layout.h`：定义 `MemoryTier`、`Layout`、`BufferId`、`TensorView`。
- `include/fuxi_nova/kernel_backend.h`：定义 `Reference/KBLAS/SME` backend switch。
- `include/fuxi_nova/memory_plan.h` 和 `src/memory_plan.cpp`：实现静态 memory plan 接口、buffer metadata、DDR/HBM tier 记录和 aligned allocation。
- `include/fuxi_nova/debug_dump.h` 和 `src/debug_dump.cpp`：实现 rank-aware binary dump 和 `.meta.txt` sidecar。
- `src/main.cpp`：Stage 1 smoke executable，只分配小 buffer 并验证 dump path。

本阶段不引入 oneDNN，也不引入目标机 SME/KBLAS 依赖。当前 HBM tier 只是接口和 metadata，实际分配先用普通 aligned allocation，后续可替换为目标平台 HBM allocator。

本地验证：

```text
cmake -S . -B build -DFUXI_NOVA_BUILD_SMOKE=ON
cmake --build build --target fuxi_nova_smoke -j 4
./build/fuxi_nova_smoke
```

smoke 输出确认：

```text
FuxiNova Stage1 smoke ok
kBlocks=30
hidden bytes bf16=245760000
memory total bytes=4197376
memory HBM bytes=0
qkv backend=Reference
dump="dump/rank000/000_stage1_embed_bf16_Vector_1536_opt.bin"
```

### 实现 Stage 2 权重资产骨架

新增权重加载和 packed metadata 基础设施：

- `include/fuxi_nova/weight_store.h` 和 `src/weight_store.cpp`：定义 `WeightCatalog`、`WeightStore`、`PackedWeightManifest`。
- `src/weight_smoke.cpp`：验证默认 9km catalog、核心权重 shape 和 packed manifest 输出。
- `docs/07_weight_assets_and_packing.md`：记录 canonical 权重目录、packed 权重目录、manifest 字段和第一批 packed 目标。

设计决策：

- 不批量修改现有 `.bin` 权重文件名。
- FuxiNova 不直接 include 旧 `model_weights_config.hpp`，避免把 oneDNN 依赖带进新实现。
- canonical bf16 权重仍按 `weights/<filename>` 查找，f32 权重按 `weights_f32/<filename>` 查找。
- GEMM 优先使用旧项目已有的 `.weight.transposed` 文件作为 canonical source。
- packed 权重生成新文件，例如 `decoder_layers_0_attn_qkv_weight.smeb2way.pack`，通过 manifest 记录 source 权重和 consumer kernel。
- 当前只实现 metadata 和 loader 骨架，真实 SME pack 顺序留到后续 kernel 协议明确后实现。

本地验证：

```text
cmake -S . -B build -DFUXI_NOVA_BUILD_SMOKE=ON
cmake --build build --target fuxi_nova_weight_smoke -j 4
./build/fuxi_nova_weight_smoke
```

smoke 输出确认：

```text
FuxiNova Stage2 weight smoke ok
catalog weights=601
q0 file=decoder_layers_0_attn_wq_weight.bin.transposed bytes=4718592
w1 transposed file=decoder_layers_0_mlp_w1_weight.bin.transposed bytes=12582912
upper deconv file=decoder_pred_layer_upper_head_deconv_weight.bin bytes=28753920
packed specs=120
blocks=30
```

### 实现 Stage 3.1 tail/padding bench

新增 `bench/sme_tail_padding_bench.cpp` 和 CMake target `sme_tail_padding_bench`。

同时更新 static/layout 决策：

- `StaticConfig::kWindowTokens = 625`，表示真实 window token 数。
- `StaticConfig::kWindowTokensPadded = 640`，只用于 attention packed layout。
- Canonical `HiddenWindowMajor` 保持 `[128,625,1536]` compact。
- `QPackedAttention/KPackedAttention/VPackedAttention/OPackedAttention` 使用 `[128,24,640,64]` padded physical shape，valid token 数仍为 625。

本地 portable bench 运行方式：

```text
cmake -S . -B build -DFUXI_NOVA_BUILD_BENCH=ON
cmake --build build --target sme_tail_padding_bench -j 4
./build/sme_tail_padding_bench 1
```

本机输出中的关键结论：

```text
attention_qk_padded_640 flop_overhead=4.858%
attention_pv_padded_640 flop_overhead=4.858%
canonical_rows_padded_640  flop_overhead=2.400%
```

该结果只用于验证 shape/padding policy。最终 SME tail/padding 性能仍必须在目标机上测量。

### 实现 Stage 3.5-A attention full-flow bench

新增 `bench/sme_attention_full_flow_bench.cpp` 和 CMake target `sme_attention_full_flow_bench`。

本阶段目标是尽快形成一条可对拍、可投产的 pure SME-based Attention 主线，而不是继续微调单个 microbench。当前 pipeline 为：

```text
Hidden [windows*625,1536]
  -> SME fused QKV projection [windows*625,4608]
  -> direct RoPE + attention-pack Q/K/V [windows,24,640,64]
  -> SME QK -> softmax -> SME PV
  -> O packed [windows,24,640,64]
```

实现决策：

- 不接 Wo projection，Stage 3.5-A 只覆盖 attention core 主体。
- 不做 FlashAttention，仍完整物化每个 window-head 的 `S/P [640,640]`。
- 不启用 HBM，继续保持 DDR-first，HBM 留作后续 ablation。
- 复用 Stage 3.4-B 的 `m_block=64` SME QKV projection 路径和 direct RoPE+pack 路径。
- 复用 Stage 3.2 的 attention 语义：`S / 8 + optional mask` 后只对前 `625` 个 valid token 做 softmax。
- mask 语义保持不变：偶数层不 mask；奇数层只对最后一行纬度 window 加 shifted-window mask，经度方向自然回绕。
- 每个 window-head 内仍显式做 `Q/KT/V/P` 的 SME micro-pack。这是 v0 可运行路径，长期应由 producer-direct-packed 和 online/FlashAttention 消除。

计时口径：

- `projection` 是当前真实 QKV projection hot path，包含 scratch A pack。
- `projection_pack_only_diag` 和 `projection_kernel_est_diag` 只是延续 Stage 3.4-B 的诊断口径，不计入 `full_total_wall`。
- `attention_*_thread_avg` 是 worker 活跃时间按线程数平均，不应与 `attention_wall` 严格相加。
- `attention_wall` 和 `full_total_wall` 是判断并行端到端性能的主指标。

correctness：

- `check` 模式会做 sampled SME fused QKV vs scalar bf16 reference。
- `check` 模式还会抽样若干 `(window, head)`，用 portable bf16 reference 对比 attention 输出 `O [640,64]`。
- 当前 correctness 仍基于 synthetic hidden/weight；下一步应接真实 hidden dump 和真实 packed weight。

文档更新：

- `docs/08_benchmark_guide.md` 已加入 `sme_attention_full_flow_bench` 的参数、编译方式、推荐运行命令和输出解释。

本地验证：

```text
cmake -S . -B build-stage35-local -DCMAKE_BUILD_TYPE=Release -DFUXI_NOVA_BUILD_BENCH=ON -DFUXI_NOVA_BUILD_SMOKE=OFF -DFUXI_NOVA_ENABLE_SVE=OFF -DFUXI_NOVA_ENABLE_SME=OFF -DFUXI_NOVA_ENABLE_KBLAS=OFF
cmake --build build-stage35-local --target sme_attention_full_flow_bench -j 8
./build-stage35-local/sme_attention_full_flow_bench 1 0 64 2 nocheck 64 scalar nomask
```

结果确认：

```text
build: SVE=OFF SME=OFF SME_OPENMP_WORKER=OFF
SME build=OFF. Reconfigure with -DFUXI_NOVA_ENABLE_SME=ON on the target machine.
This target intentionally has no scalar full-flow mode because Stage 3.5-A is validating the SME production path.
```

目标机建议运行：

```bash
cmake -S . -B build-attn \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SVE=ON \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF
cmake --build build-attn --target sme_attention_full_flow_bench -j $(nproc)

numactl --physcpubind=0-35 --localalloc \
  ./build-attn/sme_attention_full_flow_bench 3 1 128 36 nocheck 64 sve both

numactl --physcpubind=0-35 --localalloc \
  ./build-attn/sme_attention_full_flow_bench 1 0 64 36 check 64 scalar both
```

### Stage 3.5-A2 correctness 增强

根据 `logs_nova/stage3-5/A-v1.log` 的结果，Stage 3.5-A 性能和基础 correctness 都较健康：

```text
128 windows, post=sve, nocheck:
  nomask_even full_total_wall              675.030071 ms
  shifted_last_row_mask_odd full_total_wall 702.020031 ms

64 windows, post=scalar, check:
  QKV max_abs=0.000122 max_rel=0.507614% bit_mismatch=3 / 7140
  sampled O slices max_rel < 1%, nonfinite=0
```

但 A-v1 的 correctness 仍有两个盲区：

- attention O reference 从已经生成好的 packed Q/K/V 出发，不能独立验证 `fused QKV -> RoPE -> packed Q/K/V` 的语义。
- `windows=64` 不覆盖最后一行纬度 window，所以 `shifted_last_row_mask_odd` 的 `masked_windows=0`，实际没有验证 mask 路径。

本次在 `sme_attention_full_flow_bench` 的 `check` 模式中新增 Stage 3.5-A2 检查：

- `sampled direct RoPE+attention-pack vs scalar fused-QKV reference`：抽样多个 window、token、head，并对全部 `head_dim=64` 维度比较 `Q_rope_pack`、`K_rope_pack`、`V_pack`。
- padding check：抽样 padding token，检查 `Q_padding`、`K_padding`、`V_padding` 是否全为 0。
- `O_packed[...]`：保留原有口径，从 packed Q/K/V 出发做 portable bf16 attention reference，用于隔离验证 QK/softmax/PV core。
- `O_fused[...]`：新增语义 reference，从 fused QKV 出发，用 scalar RoPE 生成 Q/K/V，再做 portable bf16 attention reference，用于覆盖 RoPE/pack 语义。
- attention coverage 输出：打印 `masked_slices` 和 `masked_windows_available`。若 `windows=64` 导致没有覆盖最后一行纬度窗口，会显式输出 warning。

推荐 A2 目标机运行：

```bash
numactl --physcpubind=0-35 --localalloc \
  ./build-attn/sme_attention_full_flow_bench 1 0 128 36 check 64 scalar both
```

解释：

- `windows=128` 是为了覆盖 window `112..127` 的最后一行纬度窗口，从而真正验证 shifted mask。
- `post=scalar` 作为 correctness 路径更容易解释；若要同时验证 SVE RoPE 后处理，可另跑 `post=sve`。
- A2 仍然使用 synthetic hidden/weight。下一阶段接真实 hidden dump 后，还需要做 dump-level correctness。

本地验证：

```text
cmake --build build-stage35-local --target sme_attention_full_flow_bench -j 8
./build-stage35-local/sme_attention_full_flow_bench 1 0 64 2 nocheck 64 scalar nomask
```

结果确认本地 `SME=OFF` 路径仍可编译并正常退出。

### 分析 Stage 3.5-A2 结果并实现 Stage 3.5-B Wo projection

`logs_nova/stage3-5/A-v2.log` 显示 A2 correctness 覆盖后仍然健康。

性能摘要：

```text
post=scalar, windows=128, check:
  nomask_even full_total_wall              673.443004 ms
  shifted_last_row_mask_odd full_total_wall 720.226554 ms

post=sve, windows=128, check:
  nomask_even full_total_wall              682.061576 ms
  shifted_last_row_mask_odd full_total_wall 700.846496 ms
```

correctness 摘要：

```text
QKV:
  compared=7140, bit_mismatch=3, nonfinite=0

RoPE/pack:
  rope_pack_sample_coverage windows=6 tokens=7 heads=4 dims=all includes_last_row_window=yes
  Q_rope_pack/K_rope_pack/V_pack bit_mismatch=0
  Q_padding/K_padding/V_padding bit_mismatch=0

Attention:
  nomask_even masked_slices=0
  shifted_last_row_mask_odd masked_slices=3, masked_windows_available=16
  O_packed 和 O_fused 的误差一致，max_rel < 1%，nonfinite=0
```

结论：

- A2 已经补上 A-v1 的主要盲区：RoPE/pack 语义独立通过，padding 清零通过，last-row shifted mask 也被覆盖。
- `O_packed` 与 `O_fused` 的结果一致，说明 attention core correctness 不再只依赖“共享 packed Q/K/V”这一弱口径。
- 该结果仍然是 synthetic hidden/weight 下的 correctness。接真实 dump 后仍需要做 dump-level 对拍。

新增 Stage 3.5-B：

- `sme_attention_full_flow_bench` 增加第 9 个参数 `wo`，默认 `nowo`，因此旧 Stage 3.5-A 命令保持兼容。
- `wo=wo` 时，pipeline 变为：

```text
Hidden -> SME QKV -> RoPE/pack -> SME QK -> softmax -> SME PV -> O packed
  -> concat heads [windows*625,1536]
  -> SME Wo projection [windows*625,1536]
```

实现细节：

- `O packed [window,head,token,dim]` 先显式重排为 `Wo input [window*625+token, head*64+dim]`。
- Wo projection 复用现有 `gemm_4za_scratch_packed_b_range`，shape 为 `M x 1536` 乘 `1536 x 1536`。
- Wo 权重仍使用 synthetic bf16，并做 offline/static `pack_b_2way`，不计入 hot path。
- 输出新增 `wo_input_layout`、`wo_projection`、`wo_total`、`pre_wo_total_wall_est`、`full_total_with_wo_wall` 和 `wo_projection_TF/s`。
- correctness 新增 `Wo_input` layout sampled check 和 `Wo_proj` sampled scalar dot-product check。

推荐 Stage 3.5-B 目标机运行：

```bash
# 性能
numactl --physcpubind=0-35 --localalloc \
  ./build/sme_attention_full_flow_bench 3 1 128 36 nocheck 64 sve both wo

# correctness
numactl --physcpubind=0-35 --localalloc \
  ./build/sme_attention_full_flow_bench 1 0 128 36 check 64 scalar both wo
```

当前边界：

- 这仍不是最终生产 layout。Wo 前的 `O packed -> concat heads` 是显式 reorder，长期应让 PV 或 attention epilogue 直接生成 Wo 所需的 row-major/packed layout。
- Wo projection 当前和 QKV projection 一样使用 scratch-pack A 的通用 SME GEMM 路径，先用于投产和对拍，不在本阶段继续做 kernel 特化。
- 还没有接真实 `wo` 权重和 dump。下一步应从 synthetic correctness 转到真实 dump correctness。

本地验证：

```text
cmake --build build-stage35-local --target sme_attention_full_flow_bench -j 8
./build-stage35-local/sme_attention_full_flow_bench 1 0 64 2 nocheck 64 scalar nomask wo
```

结果确认本地 `SME=OFF` 路径仍可编译并正常退出，且命令行能识别 `wo=on`。

新增 Stage 3.6-A 准备：PyTorch production attention dump

- 在 `fuxi_py/model.py` 增加环境变量控制的 `NovaDumpManager`，默认关闭；只有设置 `FUXI_NOVA_DUMP_ROOT` 时才写出 FuxiNova production dump。
- `SwinBlock` 新增 `block_index`，在构造 30 个 block 时写入层号。
- dump 点放在 `SwinBlock.swin_attention()` 内部的 `self.attn.forward()` 边界：

```text
x_windows = window_partition(shifted_x, window_size).view(-1,625,1536)
  -> dump blockXX_attn_input
self.attn(x_windows, freqs_cos, freqs_sin, mask)
  -> dump blockXX_attn_output
```

- 该 dump 明确对齐 Nova 当前已经实现的 attention core 语义：QKV projection、RoPE、QK、softmax/mask、PV、Wo。不覆盖外层 `torch.roll`、`window_reverse`、inverse roll。
- dump dtype 统一为 `f32`，匹配当前 Python `model.float()` reference 语义；后续 Nova dump bench 读取后自行做 bf16 量化输入和误差统计。
- 支持 selector：`block0.attn`、`block1.attn`、`attn`、`freqs`、`all`。默认 selector 为 `block0.attn,block1.attn`。
- 可选 `freqs` dump 会写出 `freqs_cos/freqs_sin [80000,32]`，用于诊断 C++ 与 PyTorch RoPE 常量生成是否一致；生产 bench 默认仍应由 Nova 自行生成 freqs。
- `fuxi_py/main.py` 增加路径覆盖环境变量：`FUXI_CKPT_PATH`、`FUXI_INPUT_BIN`、`FUXI_FORCING_DIR`、`FUXI_FORCING_TIME`；未设置时保持原默认路径。
- `fuxi_nova/tools/export_attn_weights.py` 新增 PyTorch checkpoint attention 权重导出工具，可从 `.pt` 中导出 block0/block1 的 `wq/wk/wv/wo` 到 Nova 约定目录：

```text
weights/decoder_layers_0_attn_wq_weight.bin
weights/decoder_layers_0_attn_wq_weight.bin.transposed
...
```

其中 `.bin` 是 PyTorch `Linear.weight [out,in]` 原始顺序，`.bin.transposed` 是 Nova GEMM 使用的 `[in,out]` row-major 顺序。默认导出 bf16；可用 `--dtype both` 同时导出 `weights_f32/` 诊断文件。
- 为本地生成 PyTorch dump，`fuxi_py/main.py` 的默认路径改为当前工作区内：

```text
fuxi_py/model/fuxi.pt
fuxi_py/model/{mean,std,const,channel_mask}.nc
fuxi_py/data/fp32_input.bin
fuxi_py/data/fp32_forcing.bin
```

仍保留 `FUXI_CKPT_PATH`、`FUXI_INPUT_BIN`、`FUXI_FORCING_DIR`、`FUXI_FORCING_TIME` 覆盖。
- 新增 `fuxi_nova/tools/upload_stage3_6_assets.sh`，用于从本地同步 Stage 3.6 dump 和可选权重到目标机默认路径 `920F:~/shy/fuxi_nova/...`。
- 为节省本地磁盘空间，`fuxi_py/model.py` 的 legacy `Outputer.output_to_file()` 改为 no-op；`print_stats()` 只打印统计，不再写 `../test_output/*.bin`。后续 Python dump 只由 `FUXI_NOVA_DUMP_ROOT/FUXI_NOVA_DUMP` 控制。
- `sme_attention_full_flow_bench.cpp` 新增 Stage 3.6-A `dump` 模式，并在 CMake 中新增 `attention_dump_flow_bench` target。该模式读取 PyTorch `x_windows/attn_windows` f32 dump 和真实 block attention 权重，复用 Stage 3.5-B SME pipeline 做端到端对拍。

Stage 3.6-A bench 参数：

```text
attention_dump_flow_bench dump \
  [dump_root=dump/stage3_6/py_ref/latest/rank000] \
  [weight_root=.] \
  [block=0] \
  [repeat=3] \
  [warmup=1] \
  [threads=36] \
  [m_block=64] \
  [post=sve|scalar]
```

输出新增：

```text
input_quant_f32_bf16  PyTorch f32 x_windows dump 量化到 bf16 的误差
freqs_cos/sin_cpp_py  可选 RoPE freqs dump 与 C++ 生成结果的误差
attn_output_vs_py     Nova bf16/SME self.attn output vs PyTorch f32 attn_windows dump
```

本地验证：

```text
python3 -m py_compile fuxi_py/model.py fuxi_py/main.py fuxi_py/inference.py fuxi_nova/tools/export_attn_weights.py
cmake -S fuxi_nova -B fuxi_nova/build-stage36-local -DFUXI_NOVA_BUILD_BENCH=ON -DFUXI_NOVA_ENABLE_SME=OFF -DFUXI_NOVA_ENABLE_SVE=OFF
cmake --build fuxi_nova/build-stage36-local --target attention_dump_flow_bench -j 8
./fuxi_nova/build-stage36-local/attention_dump_flow_bench dump
```

本地 `SME=OFF` smoke 会在加载 dump 前退出，确认 target、参数入口和非 SME 编译路径正常。

Stage 3.6-A v1 初步分析：

```text
block0:
  input_quant_f32_bf16:
    mean_abs=0.010977, rmse=0.069115, p99_abs=0.340179
    max_rel=0.390625%, p99_rel=0.346470%, nonfinite=0
  freqs_cos/sin_cpp_py:
    max_abs=0, max_rel≈0.000012%, nonfinite=0
  attn_output_vs_py:
    max_abs=0.824091, mean_abs=0.004951, rmse=0.008220, p99_abs=0.031523
    p50_rel=2.020865%, p90_rel=20.973635%, p99_rel=216.976410%
    nonfinite=0
```

判断：

- `freqs` 完全对齐，说明 RoPE 常量生成不是误差来源。
- `nonfinite=0`，且性能路径正常，说明当前没有 NaN/Inf 或明显执行失败。
- 相对误差很大不能直接判定语义错误，因为 PyTorch reference 输出存在大量接近 0 的元素；近零元素会把相对误差放大。
- block0 reference 输出本地统计显示 `std≈1.072`、`p99_abs≈5.539`；因此 `mean_abs≈0.00495` 和 `p99_abs≈0.0315` 更像是 bf16 input/weight/GEMM/softmax 与 PyTorch f32 SDPA 之间的数值差异，而不是完全错位。
- 但仍需补充更清晰的 v2 诊断，特别是 QKV projection 是否对齐 f32 reference。

Stage 3.6-A v2 诊断改动：

- `FloatCheckStats` 增加 `ref_mean/ref_std/rmse/ref_std`，让输出误差能按 reference 尺度归一化。
- 增加 `bad_abs>5e-2` 和 `bad_abs>1e-1`，避免只看过严的 `bad_abs>1e-2`。
- 若存在 `weights_f32/`，dump bench 会输出 sampled `qkv_proj_vs_f32_ref`，用 Python f32 dump input 和 f32 transposed QKV 权重计算 sampled reference，用于排查权重顺序、QKV 拼接顺序和 projection 语义。

推荐 Python 生成 dump 命令：

```bash
cd fuxi_py
mkdir -p ../fuxi_nova/dump/stage3_6/py_ref/latest
FUXI_NOVA_DUMP_ROOT=../fuxi_nova/dump/stage3_6/py_ref/latest \
FUXI_NOVA_DUMP=block0.attn,block1.attn,freqs \
python3 main.py
```

预期输出：

```text
../fuxi_nova/dump/stage3_6/py_ref/latest/rank000/
  manifest.json
  010_freqs_cos_f32_RopeFreqs_80000x32.bin
  011_freqs_sin_f32_RopeFreqs_80000x32.bin
  100_block00_attn_input_f32_AttnWindows_128x625x1536.bin
  101_block00_attn_output_f32_AttnWindows_128x625x1536.bin
  110_block01_attn_input_f32_AttnWindows_128x625x1536.bin
  111_block01_attn_output_f32_AttnWindows_128x625x1536.bin
```
