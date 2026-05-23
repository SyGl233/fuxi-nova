# FuxiNova 阶段性优化总结

本文总结截至 `Phase6C-D` 的主要优化手段、实测效果和阶段性结论。主性能曲线采用当前较稳定的 `8p NUMA8-15` 口径；早期 `12p/16p` 因 `NUMA0/Die1` 相关异常较多，不作为连续优化曲线的主依据，只作为机器稳定性诊断。

![FuxiNova optimization progression](figures/phase_summary_progression.svg)

## 1. 当前阶段性结果

当前最佳主路径为：

```text
8p NUMA8-15
HBM workspace = 1
FFN weight staging = 1
Attention weight staging = 1
FlashAttention = 1
Flash KV cache = 1
Attention softmax = sve_fexpa_exp2
Patch GEMM K-blocking = 1, K_TILE = 1536
FFN fused = 1, K_TILE = 1024
Fused FFN compile strategy = 4za_alt + poly5
```

最终结果：

| 指标 | 1p | 8p avg | 8p min-max |
| --- | ---: | ---: | ---: |
| one-step wall | `22.732s` | `25.154s` | `24.505-25.411s` |
| block chain | `21.622s` | `23.411s` | `22.783-23.596s` |
| Attention/block | `376.774ms` | `390.657ms` | `385.925-396.716ms` |
| FFN/block | `283.932ms` | `321.261ms` | `293.682-331.767ms` |
| Patch Embed | `572.121ms` | `1039.479ms` | `1033.046-1047.012ms` |
| 正确性 | `rmse/ref_std=0.008941%` | `nonfinite=0` | all ranks checksum equal |

与稳定 8p 主线起点 `Phase2D materialized rerun = 66.576s` 相比，当前 `25.154s` 约为 `2.65x` 加速，wall time 下降约 `62.2%`。

与较成熟但还未做后续 softmax/FFN fused 的 `Phase4C K1536 = 41.661s` 相比，当前 `25.154s` 仍有 `1.66x` 加速。

## 2. 主路径渐进变化

| 阶段 | 代表优化 | 8p wall avg | Attention/block | FFN/block | 主要效果 |
| --- | --- | ---: | ---: | ---: | --- |
| Phase2D materialized | HBM workspace + tiled FFN 后的物化 Attention 对照 | `66.576s` | `932.6ms` | `1036.5ms` | 作为稳定 8p 起点，Attention 与 FFN 都很重。 |
| Phase2D B3 | FlashAttention + KV packed tile cache | `59.621s` | `774.3ms` | `964.6ms` | 减少 `S/P` 大矩阵物化的活跃工作集，8p wall 约 `1.12x`。 |
| Phase3C | FFN packed weights 同步搬入 HBM | `45.515s` | `759.2ms` | `505.6ms` | 最大单项收益之一，FFN 权重读取从 DDR 转向 HBM，FFN 约减半。 |
| Phase4C | Patch Embed GEMM K-blocking, `K_TILE=1536` | `41.661s` | `757.3ms` | `512.7ms` | Patch GEMM 从 `4480.8ms` 降到 `428.1ms/rank`，修复超大 K 退化。 |
| Phase5B fixed | SVE polynomial softmax 接入生产 | `32.585s` | `457.8ms` | `508.9ms` | Attention softmax 从约 `505ms/block` 降到约 `207ms/block`。 |
| Phase5C | Arm FEXPA softmax + Attention weight staging | `30.877s` | `379.9ms` | `528.5ms` | FEXPA 降低 exp 成本，attention 权重 staging 降低 QKV/Wo 投影。 |
| Phase6A | FFN gate SVE/FEXPA SiLU | `27.592s` | `387.4ms` | `407.9ms` | gate 从约 `169ms/block` 降到 `16.9ms/block`，精度保持健康。 |
| Phase6C-D | `4za_alt + poly5` fused FFN | `25.154s` | `390.7ms` | `321.3ms` | 消除大中间物化和普通 W2 A-pack，FFN 再降约 `1.27x`。 |

这条曲线说明优化收益不是来自单一 trick，而是逐步把瓶颈从“物化大张量和 DDR 权重读取”推向“Attention softmax 与手写 FFN kernel 内部”。

## 3. 有效优化手段

### 数据流与生产化

| 手段 | 效果 | 结论 |
| --- | --- | --- |
| 重新实现生产 one-step 入口 | 从大 bench 逐步抽出 `patch/const embed -> 30 SwinBlock -> final AdaLN -> DIDA-direct deconv`。 | 解决“bench 修补”不可维护的问题，为后续 MPI、HBM、profile 开关提供统一入口。 |
| 全程使用更直接的数据流 | 舍弃旧版大量 oneDNN memory/reorder 和 Fuxi85 中间输出，输出直接为 DIDA70。 | 降低冗余内存访问，形成论文中“面向推理的静态数据流重构”主线。 |
| WindowMajor 作为 block 内 canonical layout | 只在 block chain 前后做 TokenMajor/WindowMajor 转换。 | 使 Attention 和 shift window 逻辑更直接，避免每层重复大 layout 转换。 |
| 生产路径最终对拍 Stage10-C dump | 当前最佳 1p `rmse/ref_std=0.008941%`，无 NaN/Inf。 | 证明优化没有破坏最终输出语义。 |

### HBM 与内存复用

| 手段 | 效果 | 结论 |
| --- | --- | --- |
| FFN tiled 中间内存 | `w1_gate + w3_out` 从 `1250.0MiB` 降到 `288.0MiB`。 | 性能收益不明显，但它是 HBM workspace 能成立的前置条件。 |
| HBM workspace 静态 slot 复用 | 当前最佳路径逻辑 workspace `8777.221MiB`，物理 capacity `3878.915MiB`，其中 HBM capacity `3392.000MiB`。 | 证明单 NUMA 4GiB HBM 可以容纳热 workspace，但必须做生命周期 alias。 |
| H0/H1/H2 hidden slot 放入 HBM | Phase2B v2 相比 Phase2A 1p 约 `7.6%`，8p NUMA8-15 子集约 `14.9%`。 | HBM 对 block 内频繁读写 hidden 临时槽有效。 |
| FFN packed weight HBM staging | Phase3C 稳定样本 `63.064s -> 45.515s`，FFN `1083.9ms -> 505.6ms/block`。 | 这是最强的内存层级优化之一，说明 FFN GEMM 权重读取受 DDR 带宽影响很大。 |
| Attention packed weight HBM staging | QKV projection `~125ms -> ~85ms/block`，Wo projection `~50ms -> ~30ms/block`。 | 子段明确有效，但端到端收益小于 FFN staging；仍适合作为当前最佳栈的一部分。 |

### Attention

| 手段 | 效果 | 结论 |
| --- | --- | --- |
| FlashAttention v0/B1/B3 | Materialized 8p `66.576s` 到 B3 `59.621s`，Attention `932.6ms -> 774.3ms/block`。 | 当前 640-token window 下 FlashAttention 方向成立，尤其适合 8p 内存压力场景。 |
| Flash softmax 直接写 P-packed | P-pack 分项消除，但部分成本转移到 softmax 写入。 | 正确但收益有限，可作为数据流整理，不是主要加速点。 |
| KV packed tile cache | 避免每个 Q tile 重复 pack K/V，B3 为当前 Flash 主线。 | 保守有效；比 QKV 预打包更稳。 |
| SVE polynomial softmax | 8p `41.661s -> 32.585s`，Attention `757.3ms -> 457.8ms/block`。 | 证明 Attention core 主瓶颈确实是 online softmax/exp，而不是 QK/PV SME GEMM。 |
| Arm FEXPA softmax | 在 SVE softmax 基础上继续降低 exp 成本，Phase5C 8p 到 `30.877s`。 | 精度健康，适合作为默认 fast exp 实现。 |

### Patch Embed 与 Deconv

| 手段 | 效果 | 结论 |
| --- | --- | --- |
| Patch Embed detail | 发现慢项在 Patch GEMM：8p `4577.1ms`，而不是 LayerNorm/bias。 | 诊断明确指出通用 SME GEMM 的 full-K A-pack 不适合 `K=6886`。 |
| Patch GEMM K-blocking | 8p Patch GEMM `4480.8ms -> 428.1ms`，Patch total `5081.4ms -> 1029.4ms`。 | 结构性有效，`K_TILE=1536` 作为默认值合理。 |
| DIDA-direct deconv | 反卷积/预测层在 Nova 中约 `0.44-0.53s`，明显低于旧 FuxiCpp pred layer `~1.31s`。 | 输出侧是当前 Nova 的优势段，不是主要瓶颈。 |

### FFN

| 手段 | 效果 | 结论 |
| --- | --- | --- |
| FFN tile rows sweep | `tile_rows=384/512/768` 在同一档，`256/1024` 不理想。 | tile 粒度影响局部性，但不是大收益主线。 |
| SVE/FEXPA SiLU gate | Phase6A 8p FFN `528.5ms -> 407.9ms/block`，gate `169.3ms -> 16.9ms/block`。 | 精度保持型 fast SiLU 成立；fast-rational 更快但误差更大。 |
| Fused FFN `4za_alt + poly5` | Phase6C-D 8p FFN `407.9ms -> 321.3ms/block`，1p FFN 到 `283.9ms/block`。 | 当前最重要的 FFN kernel 级优化，证明高度融合比 helper 拼接更有效。 |
| `poly5` streaming-safe gate | microbench 中 `4za_alt + poly5` 比 fast-rational 精度好得多，且比 `2za_pair` 快。 | 因 `svexpa_f32` 不能在 SME streaming mode 调用，`poly5` 是 fused FFN 的合理折中。 |

### MPI 与运行稳定性

| 手段 | 效果 | 结论 |
| --- | --- | --- |
| worker CPU 绑核与主线程参与计算 | 解决 1p 异常慢和部分 MPI 调度不稳定问题。 | 生产性能测试必须显式绑核，不能依赖默认调度。 |
| 默认 1p NUMA8、8p NUMA8-15 | 避开 `NUMA0/HBM16`、Die1 等不稳定路径。 | 当前论文主图建议使用稳定 8p；16p 可作为机器状态诊断或补充实验。 |
| 4p/8p die sweep | 4p 到 8p per-rank 差距约 `2.8%`。 | 在健康 NUMA 上，当前实现的多进程扩展性已经较好。 |

## 4. 做过但暂不作为主线的实验

| 实验 | 观察 | 结论 |
| --- | --- | --- |
| Flash QKV 预打包 B2 | 尝试让 RoPE 直接输出 Flash tile-packed Q/K/V，但出现严重退化。 | 生产者直接输出 packed layout 不是无条件成立；跨步写和 store-combine 压力会抵消 pack 节省。 |
| W2 gate-pack fusion | 正确性健康，gate 分项下降，但 wall 只改善不到 `1%`。 | 当前实现增加了 per-m_block W2 kernel 入口次数，抵消了 A-pack 节省。 |
| CPU worker 异步 prefetch | 能 overlap，`wait_ms` 很小，但 `submit_ms`/调度干扰较大，wall 不优于 syncstage。 | CPU memcpy worker 不适合作默认；真正异步预取应转向 KUPL/DMA。 |
| FFN W2-only row blocking | 最好约 `3%` 级别，且结果接近机器波动。 | 可作为 tile locality ablation，不是大收益方向。 |
| `2za_pair` fused FFN | 减少 W1 临时写入，但额外 W1/W3 B 权重流量更大，性能差于 `4za_alt`。 | 暂不采用，保留为设计对照。 |
| fast-rational SiLU | 速度最快，但最终误差约放大 `6.4x`。 | 可作为激进近似 ablation，不适合作默认精度口径。 |
| Deconv upper/lower 拼接 | checksum 一致，但 GEMM 更慢。 | 当前保持 upper/lower 分开，后续若优化需重新做分块而不是简单拼接。 |

## 5. 当前瓶颈判断

当前最佳 8p：

```text
wall avg              = 25.154s
block chain avg       = 23.411s
Attention/block avg   = 390.657ms
FFN/block avg         = 321.261ms
Patch Embed once      = 1039.479ms
```

判断：

- Block chain 仍占绝大多数时间，后续优化应继续围绕 30 个 SwinBlock。
- Attention 已重新成为 block 内最大项，尤其 softmax/P-packed 写入仍是 Attention core 的主要成本。
- FFN 已经从最初的 `~1s/block` 降到 `~321ms/block`，但仍有优化空间；下一步不应只看 SiLU，而应看 fused worker 内部的 W2 accumulation、A-pack layout 和权重流。
- Patch Embed 经过 K-blocking 后已经从 `5s` 级别降到 `~1s`，后续如果继续做，应考虑 im2col 与 A-pack fusion，而不是继续微调 GEMM K tile。
- HBM/权重 staging 已证明有效，下一步若研究预取，应优先上 DMA/KUPL，而不是 CPU worker。

## 6. 论文叙述建议

可以把目前工作整理成四条主线：

| 主线 | 可写的核心论点 |
| --- | --- |
| 静态数据流重构 | 抛弃原先模块化类封装和频繁 reorder，固定单步推理常量、WindowMajor layout 和 DIDA-direct 输出，减少冗余数据搬运。 |
| 面向层级内存的 workspace 管理 | 通过 FFN tiled、lifetime alias、HBM slot、weight staging，把逻辑上 8GiB 以上的热 workspace 压进单 NUMA 4GiB HBM。 |
| 面向 L2 的 Attention 与 Patch blocking | FlashAttention 减少 `S/P` 大矩阵活跃集；Patch GEMM K-blocking 修复超大 K A-pack 超 L2 的问题。 |
| 手写 SME/SVE kernel 融合 | 使用纯 SME/SVE 实现主要 GEMM、softmax、SiLU 和 fused FFN，最终避免 KBLAS/oneDNN 黑盒依赖，同时形成可解释的 kernel-level 优化。 |

当前最适合作为阶段性成果的主图就是本文的性能演进图：它能说明每一类优化都解决了当时暴露出来的瓶颈，并且最终从 `66.576s` 稳定推进到 `25.154s`。

