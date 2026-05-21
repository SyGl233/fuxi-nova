# Phase1-B 当前物化张量数据流

本目录记录当前 `fuxi_nova_one_step` 生产路径的内存物化情况，用于决定 HBM ablation 前是否要先做中间张量压缩。

主图：

- `current_one_step_materialized_tensors.svg`

配套表格：

- `workspace_sizes.csv`

## 尺寸结论

当前 `OneStepWorkspace` 约 `9930.9 MiB / 9.70 GiB`，不包含 `dida_input/dida_output/forcing` 这些外部 f32 运行输入输出，也不包含权重资产。按逻辑分组：

- Embedding/入口阶段加 `block_hidden`：`2999.9 MiB / 2.93 GiB`
- Attention 逻辑中间：`3069.4 MiB / 3.00 GiB`，其中 `fused_qkv` 是 `703.1 MiB`，packed Q/K/V/O 合计 `960.0 MiB`
- FFN 逻辑中间：`1718.8 MiB / 1.68 GiB`，其中 `w1_gate + w3_out` 合计 `1250.0 MiB / 1.22 GiB`
- Final/deconv：`2006.8 MiB / 1.96 GiB`，其中 `upper_deconv_gemm` 是 `1428.2 MiB / 1.39 GiB`
- Per-thread scratch：`136.1 MiB`

单 NUMA HBM 只有 4 GiB，因此当前 9.70 GiB 级别的 workspace 不能整体搬进 HBM。更合理的路线是先减少物化和做 lifetime alias，再把剩余热点 slot 放到 HBM。

## 优化判断

P0 是 FFN 分块/融合。当前 `w1_gate` 与 `w3_out` 都是 `[80000,4096] bf16`，两个 buffer 合计 1.25 GiB，且生命周期只在 FFN 内部。把 W1/W3/gate/W2 改成按 token block 或 channel block 流式执行，可以显著降低常驻 workspace，也更适合 HBM tile。

P1 是 Attention 的 QKV 直出 packed layout。当前先完整物化 `fused_qkv [80000,4608]`，再 RoPE+pack 到 Q/K/V。后续应让 Q/K/V projection 直接写入 window/head packed layout，或者按 window/tile 生成、RoPE、计算 attention，避免 `fused_qkv` 常驻。

P2 是 deconv tiled GEMM + scatter。`upper_deconv_gemm` 是当前最大的单个中间 buffer，约 1.39 GiB。按 token row block 或 selected-channel block 做 GEMM 后立即 scatter，可以把这部分降到 tile 级别。

P3 是静态 workspace pool。当前实现是每个逻辑 tensor 一个 `std::vector`，但 patch im2col、Attention、FFN、deconv 的生命周期不重叠。生产版 HBM memory plan 应该用静态 slot alias，而不是按逻辑 tensor 一一分配。

## 数据来源

- `src/app/fuxi_nova_one_step.cpp` 的 `OneStepWorkspace`
- `src/model/sme_model.cpp` 的 `run_decoder_one_step_dida_direct`
- `include/fuxi_nova/static_config.h`
- `logs_nova/phase1-b/v33-1p-baseline.log`
- `logs_nova/phase1-b/v33-12p-baseline.log`
