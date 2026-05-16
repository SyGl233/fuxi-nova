# 执行计划 V0

本文档定义 FuxiNova 的第一版实现路径。计划故意分阶段推进：每一步都应该能先和 PyTorch 或现有 C++ 实现对拍，再替换模型的下一部分。

## 构建策略

FuxiNova 应该是一个独立实现，而不是在 `fuxi_cpp` 内继续叠 patch。

建议的顶层结构：

```text
fuxi_nova/
  docs/
  include/
    static_config.h
    dtype.h
    layout.h
    memory_plan.h
    weight_pack.h
    debug_dump.h
    kernel_backend.h
  src/
    main.cpp
    memory_plan.cpp
    weight_load.cpp
    weight_pack.cpp
    debug_dump.cpp
    stages_preprocess.cpp
    stages_patch.cpp
    stages_swin.cpp
    stages_attention.cpp
    stages_ffn.cpp
    stages_output.cpp
    kernels_ref.cpp
    kernels_sme_gemm.cpp
    kernels_sve_elementwise.cpp
  bench/
    sme_tail_bench.cpp
    hbm_copy_overlap_bench.cpp
    qkv_flow_bench.cpp
```

具体结构后续可以调整，但职责分离应该保留：

- `include/`：契约和固定常量。
- `src/stages_*`：固定 shape 的执行阶段。
- `src/kernels_*`：低层计算 kernel。
- `bench/`：针对性 microbenchmark。
- `docs/`：设计和验证文档。

## Stage 0：文档和契约

当前里程碑：

- `00_project_goals.md`
- `01_model_dataflow.md`
- `02_layout_and_memory_principles.md`
- `03_execution_plan_v0.md`
- `04_reference_and_validation.md`
- `05_optimized_dataflow_graph.md`
- `06_dataflow_diagrams.md`
- `07_weight_assets_and_packing.md`
- `CHANGELOG.md`

这个阶段应该在大量写代码前，先冻结第一版设计假设。

## Stage 1：基础设施骨架

实现最小非模型基础设施：

```text
static_config.h
dtype.h
layout.h
memory_plan.h/.cpp
debug_dump.h/.cpp
kernel_backend.h
```

要求：

- 优化 memory path 不依赖 oneDNN。
- 9km 固定常量集中定义。
- 从 DDR/HBM tier 分配 raw pointer。
- 使用 `BufferId` 命名 buffer。
- binary dump 支持，并在文件名或 sidecar text 中显式记录 dtype/layout metadata。
- 定义 `Reference`、`KBLAS` 和 `SME` backend switch。

这个阶段应该可以在不实现完整模型的情况下编译。

当前实现状态：

- 已完成 `include/fuxi_nova/static_config.h`、`dtype.h`、`layout.h`、`memory_plan.h`、`debug_dump.h`、`kernel_backend.h`。
- 已完成 `src/memory_plan.cpp` 和 `src/debug_dump.cpp`。
- 已添加 `CMakeLists.txt` 和 `src/main.cpp` smoke executable。
- 本地 smoke 编译和运行通过；该验证只覆盖通用 C++ 基础设施，不涉及目标机 SME/KBLAS kernel。
- 当前 `MemoryTier::HBM` 只作为接口和 metadata 记录，实际分配暂时使用普通 aligned allocation。后续接入目标平台 HBM allocator 时不应改变上层 stage 接口。

## Stage 2：权重加载和 packing

实现从现有 `fuxi_cpp` 二进制权重加载。

初始要求：

- 加载现有权重数据；优化推理路径不要求支持完整 f32 activation execution，但部分权重源数据或中间权重处理可以保留 f32。
- 为固定 GEMM shape 尽可能预先静态 pack SME B-side 权重。
- packed weights 存放在 hot forward 外部。
- 保留 canonical weight path，便于正确性对比。
- 建立体系化的静态 pack 脚本和文档，明确记录每个基础权重如何生成对应 packed 权重。

第一批目标 packed weights：

```text
QKV fused candidate: [1536, 4608]
WO:                  [1536, 1536]
FFN W1/W3:            [1536, 4096]
FFN W2:               [4096, 1536]
```

v0 不应该把 weights 放进 HBM，除非单独 A/B 证明有效。HBM 容量初期应该优先保留给 activation/workspace。

权重 packing 文档至少应该包含：

```text
source weight name/path
source dtype and logical shape
source layout
pack script name and arguments
packed weight name/path
packed dtype and physical layout
consumer kernel
validation command or checksum
```

当前实现状态：

- 已新增 `include/fuxi_nova/weight_store.h` 和 `src/weight_store.cpp`。
- `WeightCatalog` 定义 FuxiNova 自有的 lightweight 权重 catalog，不依赖 oneDNN，也不直接 include 旧 `model_weights_config.hpp`。
- `WeightStore` 保持旧目录约定：bf16 从 `weights/` 读取，f32 从 `weights_f32/` 读取，不批量修改现有 `.bin` 文件名。
- `PackedWeightManifest` 定义 packed 权重 metadata，第一版覆盖每个 block 的 fused QKV、WO、W1/W3、W2。
- 已新增 `docs/07_weight_assets_and_packing.md` 记录权重资产和 packing 策略。
- 当前只实现 metadata 和 loader 骨架；真实 SME B-side pack 顺序和 `tools/pack_weights.py` 留到后续 kernel 协议明确后实现。

## Stage 3：完整集成前的 microbenchmark

在替换全模型 stage 之前，先实现以下 microbenchmark。

### 3.1 SME tail / padding benchmark

目的：

- 判断什么时候需要写 masked tail kernel。
- 判断什么时候 padding 更快、更简单。
- 量化非对齐 `M/N/K` 的开销。

测试样例：

```text
M/N/K aligned to VL and K%2
M=625 or padded 640 attention-like cases
conv/deconv-related shapes if lowered to GEMM
small tails for boundary blocks
```

预期决策：

- Swin 热路径维度大多对齐友好。
- Attention 中 `625 -> 640` padding 很可能可以接受。
- 在真实热 shape 需要之前，不应该过早实现通用 tail。

### 3.2 HBM copy / overlap benchmark

目的：

- 测量 DDR->HBM 和 HBM->DDR copy 带宽。
- 判断 copy 是否能与 SME/KBLAS compute 重叠。
- 判断动态 prefetch 是否值得实现。

测试样例：

```text
copy chunk sizes: 4MiB, 16MiB, 64MiB, 256MiB
compute-only GEMM
copy-only
copy + compute concurrently
1p and 16p if practical
```

在这个 benchmark 证明 overlap 真实存在之前，不应该声称实现了动态 HBM scheduler。

当前决策是：动态 HBM prefetch/overlap 只作为后续能力预留，不进入第一版主线实现。第一版只需要保留 API 形状和静态分配策略。

### 3.3 QKV flow benchmark

目的：

- 直接针对当前 `Acquire QKV` 瓶颈。
- 比较三个独立 Q/K/V GEMM、fused KBLAS QKV 和 fused SME scratch-pack。
- 统计 output layout 成本，而不只看 GEMM 时间。

候选路径：

```text
Path A: 3x KBLAS -> row-major Q/K/V -> RoPE -> reorder/pack
Path B: fused KBLAS [1536->4608] -> split -> RoPE -> reorder/pack
Path C: fused SME scratch-pack -> direct Q/K/V attention layout
```

输入数据优先使用真实 hidden dump，而不是只使用 synthetic deterministic input。Synthetic input 可以保留为 smoke test，但不能替代 production-like hidden dump benchmark。如果需要，先从旧 C++ 或 PyTorch 路径导出 block input hidden dump。

关键输出不只是 GEMM TFLOPs。benchmark 必须报告：

- input packing time。
- GEMM time。
- RoPE time。
- split/reorder/pack time。
- 到 attention-ready Q/K/V 为止的 total time。

## Stage 4：第一个 production slice

第一个 production slice 应该是：

```text
HiddenWindowMajor canonical
  -> block RMSNorm/modulation reference or optimized elementwise
  -> fused QKV projection
  -> RoPE
  -> attention-ready Q/K/V layout
```

原因：

- 它攻击已测量的 16p 瓶颈 `Acquire QKV`。
- Stage 15 已经说明 SME scratch-pack 在 fused QKV 上接近 KBLAS。
- 论文价值比较高：SME GEMM 的意义不只是替换黑盒 GEMM，而是能直接写出下游 layout。

这个 slice 初期可以停在 attention core 之前，只对比 Q/K/V 输出与 PyTorch/C++ dump。

## Stage 5：Attention core 集成

Q/K/V layout 验证之后：

```text
QPackedAttention / KPackedAttention / VPackedAttention
  -> online attention tile core
  -> O layout suitable for WO
```

初始 backend 选择：

- 保留已知正确且更快的 double-exp softmax 行为。
- 如果有用，保留 KBLAS attention core fallback。
- 只有在不会重新引入 `pack P` 或额外 layout traffic 时，才测试 SME QK/PV。

之前日志说明，单纯用 SME 替换 QK/PV 不够。集成必须减少或避免 layout traffic。

## Stage 6：FFN 集成

初始 FFN 实现可以复用已经证明有效的 HBM intermediate 策略：

```text
W1/W3 GEMM -> HBM intermediates -> fast SiLU -> W2
```

未来 FFN 方向：

```text
streaming FFN:
  for f_tile:
    W1/W3 tile
    SiLU gate
    W2 partial accumulate
```

不要直接复用旧的 `FUXI_OPT_TILED_FFN` 设计。它已经测出较慢。如果实现 FFN streaming，应该围绕 SME/HBM/fixed shape 从头设计。

## Stage 7：完整 Swin Block

当 attention 和 FFN slice 都验证之后：

```text
RMSNorm + AdaLN modulation
Attention slice
residual/gate
RMSNorm + AdaLN modulation
FFN slice
residual/gate
```

验证顺序：

- 一个 block。
- 两个 block，其中一个 shifted attention、一个 unshifted attention。
- 全部 30 个 block。

Shifted attention path 必须尽早测试，因为它是 layout 风险点。

## Stage 8：Patch 和输出阶段

Patch embed 和 deconv 每次推理只发生一次，所以不应该在重复 Swin block 路径之前优先优化，除非 profiling 表明它们阻塞端到端执行。

推荐顺序：

1. 先实现正确的 reference 或简单 optimized patch embed。
2. 实现正确的 final deconv。
3. 只有 profiling 证明它们重要时，再进一步优化。

Final deconv 输出必须正确裁剪到 `[1,85,1801,3600]`，再形成外部 degenerated output。

## 运行模式

FuxiNova 至少应该支持：

| Mode | 用途 |
|---|---|
| `debug_ref` | 简单/reference kernel，最大量 dump |
| `debug_mixed` | 选定 slice 使用 SME，其余 fallback，开启 dump |
| `bench_slice` | microbenchmark 单个 dataflow slice |
| `optimized` | 无 oneDNN、无 debug dump、SME/HBM 路径 |

由于模型是 fixed-shape，compile-time flag 是可接受的。

## 需要保留对比的当前最佳 baseline

根据已有优化历史，当前最佳 `fuxi_cpp` baseline 是：

```text
FUXI_OPT_FAST_SILU=ON
FUXI_OPT_SOFTMAX_EXP_DOUBLE=ON
FUXI_HBM_COMPRESSED_COMBO=ON
FUXI_OPT_TILED_FFN=OFF
```

FuxiNova 应该和这个版本比较，而不是和最原始的未优化 C++ baseline 比较。

## 已确认决策和剩余实现问题

已确认决策：

1. 优化路径不需要支持完整 f32 activation execution；部分权重源数据和权重处理可以保留 f32。
2. 需要 pack 的权重尽量静态 pack，并建立体系化脚本和文档，说明每个基础权重如何生成对应 packed 权重。
3. 第一版 QKV flow benchmark 优先使用真实 hidden dump；synthetic input 只作为 smoke test。
4. Block 内长期 canonical hidden layout 优先采用 `HiddenWindowMajor`。
5. 动态 HBM prefetch/overlap 第一版暂不实现，只保留接口和后续 microbench 入口。
6. Dump 规范采用 `04_reference_and_validation.md` 中定义的新 FuxiNova 规范，不沿用旧 C++ 的硬编码路径。

剩余实现问题：

1. 第一批权重 loader 具体从现有 f32 权重、bf16 权重，还是新 packed weight directory 起步，需要看当前可用权重文件组织。
2. 真实 hidden dump 的导出点需要固定：至少应覆盖 block0 input、block0 normalized/modulated input、QKV 前输入。
3. `HiddenWindowMajor` 下 shifted-window 的 index mapping 需要先实现 reference 版本，再优化到 fused producer。
4. 目标平台是否支持真实 async DDR<->HBM transfer 仍需后续确认，但它不阻塞当前静态 HBM 版本。
5. Packed weight 的版本管理、checksum 和失效重建规则需要在实现脚本时确定。
