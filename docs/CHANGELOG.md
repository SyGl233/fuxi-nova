# FuxiNova 更新日志

本文档记录 FuxiNova 新实现的设计、文档和代码变更。后续每次修改 FuxiNova 的设计假设、数据流、layout、memory plan、kernel 行为、benchmark 或验证标准，都应该在这里追加记录。

## 记录规则

- 按时间倒序记录。
- 每条记录写清楚修改范围、关键决策和影响。
- 文档变更、代码变更、benchmark 结果和验证结论都可以记录。
- 用户在仓库中的无关操作不需要记录，例如删除 `README.md`。
- 如果某次变更会影响论文叙述，应在记录中明确写出它的设计意义。

## 2026-05-16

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
memory HBM bytes=4194304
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
