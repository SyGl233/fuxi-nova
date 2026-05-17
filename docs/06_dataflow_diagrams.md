# FuxiNova 数据流图

本文档提供图形版数据流，用于快速查看 FuxiNova 的目标物理执行路径。更详细的文字说明见 `05_optimized_dataflow_graph.md`。

这些图不是 PyTorch module graph 的复刻，而是面向 fixed-shape 单步推理的优化数据流图。图中的 shape、size、layout 和 tier 都按 FuxiNova 的目标实现表达。

## 1. 全模型主数据流

![FuxiNova 单步 9km 推理主数据流](diagrams/fuxi_nova_overview.svg)

这张图表达全模型从 `ExternalInput70` 到 `Output70` 的主路径。

关键点：

- `PatchEmbed` 目标是直接写 `HiddenWindowMajor`，不先物化 `[1536,200,400]`、`[200,400,1536]` 或 `[80000,1536]`。
- 30 个 SwinBlock 的输入输出都保持 `HiddenWindowMajor [128,625,1536]`。
- `Input85Norm` 在 v0 可以物化以便对拍，但最终优化路径应尽量 stream 到 patch。
- `H0Skip`、`Embed`、`ConstEmbed` 是侧路输入，不应该破坏主 hidden layout。

## 2. 单个 SwinBlock 数据流

![单个 SwinBlock 优化数据流](diagrams/swin_block_flow.svg)

这张图表达一个 block 内的热路径。该路径重复 30 次，所以每个 234.4 MiB 级别中间结果是否物化都会被放大。

关键点：

- `RMSNorm + scale` 应尽量融合到 QKV/FFN 的 A-side packing。
- 图中 `Q/K/V` 直接写 packed attention layout 是 v1 优化目标；v0 可以先走 `QKV GEMM -> RoPE -> explicit pack_qkv_attention`。
- `S/P [128,24,625,625]` 的 f32 完整物化大小约 4577.6 MiB，不能作为物理 tensor。
- `WO` 和 `W2` 应尽量融合 gate/residual，直接写回 `HiddenWindowMajor`。

Packing 分层：

- `HiddenWindowMajor` 是 block boundary canonical layout。
- `QPackedAttention/KPackedAttention/VPackedAttention` 是 attention consumer packed layout，可以作为 stage 边界，并使用 `[128,24,640,64]` padded token 维度。
- `SmeA2Way/SmeB2Way`、VL interleave、tile padding 属于 kernel micro packing，不在全局主图中展开。

## 3. HBM Workspace 生命周期

![HBM workspace 生命周期](diagrams/hbm_workspace_lifetime.svg)

这张图表达 HBM ablation slot 的生命周期和 alias 关系。FuxiNova 第一版默认 DDR-first；图中的 HBM 是后续 ablation 版本的 placement 参考。

关键点：

- `HiddenPing` 和 `HiddenPong` 是跨 block 常驻 activation，默认 DDR，HBM ablation 可放入 HBM。
- `AttentionQ/K/V/O` 只在 attention 阶段需要。
- `FfnW1/FfnW3` 只在 FFN 阶段需要。
- Attention workspace 和 FFN workspace 生命周期不重叠，HBM ablation 版本应该通过静态 memory plan alias 复用。

## 文件列表

| 图 | 文件 |
|---|---|
| 全模型主数据流 | `docs/diagrams/fuxi_nova_overview.svg` |
| 单个 SwinBlock 数据流 | `docs/diagrams/swin_block_flow.svg` |
| HBM workspace 生命周期 | `docs/diagrams/hbm_workspace_lifetime.svg` |
