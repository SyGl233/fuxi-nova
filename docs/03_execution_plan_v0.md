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
- `08_benchmark_guide.md`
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

当前实现状态：

- 已新增 `bench/sme_tail_padding_bench.cpp` 和 CMake target `sme_tail_padding_bench`。
- 当前版本包含 portable reference benchmark 和可选 target SME kernel benchmark。
- 默认 `FUXI_NOVA_ENABLE_SME=OFF`，本地构建不依赖 `<arm_sme.h>`，只验证 shape/padding policy 和输出格式。
- 目标机可用 `FUXI_NOVA_ENABLE_SME=ON` 编译 `bench/sme_tail_padding_sme.cpp`，运行基于 `sme_test.cpp` 学习原型改造的 4-ZA bf16 GEMM kernel。
- `StaticConfig` 已区分 `kWindowTokens=625` 和 `kWindowTokensPadded=640`。
- Canonical `HiddenWindowMajor` 继续保持 `[128,625,1536]`。
- Attention packed layout 使用 padded token 维度 `[128,24,640,64]`，并保留 `valid_token_count=625` 语义。

本地运行方式：

```text
cmake -S . -B build -DFUXI_NOVA_BUILD_BENCH=ON
cmake --build build --target sme_tail_padding_bench -j 4
./build/sme_tail_padding_bench 1
```

目标机 SME 运行方式：

```text
cmake -S . -B build \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF
cmake --build build --target sme_tail_padding_bench -j $(nproc)
./build/sme_tail_padding_bench 100 5
```

参数含义：

```text
argv[1] = SME timed repeat，默认 3
argv[2] = SME warmup repeat，默认 3
argv[3] = portable reference timed repeat，默认：SME build ON 时为 1，OFF 时等于 argv[1]
```

本机 portable 结果显示，attention QK/PV 从 `625` pad 到 `640` 的物理 FLOP overhead 约 `4.858%`，而把 QKV/FFN 类 row-major GEMM 的 canonical row 也 pad 到 `640` 会产生 `2.4%` dummy row overhead。因此当前策略是：只在 attention consumer packed layout padding，不在 block canonical layout padding。

当前 SME kernel 能力边界：

- 直接沿用 `sme_test.cpp` 中已经理解过的 4-ZA 外积结构。
- 输入要求提前 pack 成 2-way bf16 layout：A 每两个 K 元素按列方向交错，B 每两个 K row 按输出列交错。
- `K` 必须为偶数。
- `M` 必须是 `4*svcntw()` 的倍数。
- `N` 必须是 `svcntw()` 的倍数。
- 因此 `625` compact case 会明确 skip；`640` padded attention case 应该可以在目标机上运行。
- 这个 kernel 先只测 kernel-only 时间，不把 A/B pack 时间混入 SME 行。pack 成本后续应在 producer-direct-pack 或 static weight pack 的 benchmark 中单独计时。

目标机 Stage 3.1 初测结果：

```text
log: logs_nova/stage3-1/sme_tail_padding_bench.log
svcntw=16, bf16_lanes=32, sme_repeat=100

attention_qk_compact_625:   SME skip, M 不是 4*svcntw 的倍数
attention_qk_padded_640:    SME kernel-only 0.167 ms, 299.339 effective GF/s, max_rel 0.685%, nonfinite=0
attention_pv_compact_625:   SME skip, K=625 不是偶数
attention_pv_padded_640:    SME kernel-only 0.146 ms, 341.564 effective GF/s, max_rel 0.781%, nonfinite=0
canonical_rows_compact_625: SME skip, M 不是 4*svcntw 的倍数
canonical_rows_padded_640:  SME kernel-only 0.202 ms, 406.249 effective GF/s, max_rel 0.781%, nonfinite=0
```

阶段性结论：

- `625 -> 640` padding 在当前 SME 学习核下是正确路线，不只是工程简化；它同时绕开了 QK 的 M/N tail 和 PV 的 odd-K tail。
- attention QK/PV padded 物理 FLOP overhead 约 `4.858%`，明显低于实现和维护 625 tail kernel 的短期成本。
- `sme_repeat=100` 复测与初测基本一致，Stage 3.1 判定通过。
- `canonical_rows_padded_640` 只是用于说明 dummy row overhead，不代表应该 pad 全局 canonical hidden。完整 linear GEMM 可以把 `[128,625,1536]` flatten 成 `M=80000`，而 `80000` 本身是 `64` 的倍数，不需要为 QKV/FFN 主 GEMM pad 每个 window。

### 3.2 SME attention slice benchmark

目的：

- 把 Stage 3.1 的 QK/PV kernel-only 结果放回一个 production-like attention slice。
- 单独计时 `SME QK`、valid-token softmax、`P pack`、`SME PV` 和 hot total。
- 判断当前 SME attention core 的瓶颈是否已经从 GEMM 转移到 softmax / P layout traffic。

已新增 target：

```text
sme_attention_slice_bench
```

当前模拟 shape：

```text
Q:  [640,64]      row-major, valid rows=625
KT: [64,640]      row-major, valid cols=625
V:  [640,64]      row-major, valid rows=625
S:  [640,640]     row-major
P:  [640,640]     row-major, only [0:625,0:625] valid
O:  [640,64]      row-major
```

pipeline：

```text
Q/KT/V input pack       # 单独计时，未来应由 QKV producer-direct-pack 消除
SME QK                 # QPacked x KTPacked -> S
scale + optional mask + valid-token softmax
                       # S * (1/8) + optional shifted-window mask
                       # 只对 625x625 做 softmax，padding token 保持 0
P pack                 # 当前 PV SME kernel 要求 A-side 2-way pack
SME PV                 # PPacked x VPacked -> O
```

mask 语义：

- `nomask_even`：偶数层窗口 attention，不加 shifted-window mask。
- `shifted_last_row_mask_odd`：奇数层 shifted-window attention 的最后一行窗口 mask，mask value 为 `-100.0`。
- 完整 window grid 是 `8 x 16`。只有最后一行纬度窗口需要 mask；前 7 行窗口不需要 mask。
- 经度方向自然回绕，因此不做列方向屏蔽。
- 当前 PyTorch/C++ 逻辑按高度方向 split：`split = 25 * (25 - 12) = 325`，前 13 行 token 与后 12 行 token 互相屏蔽。
- 单个 masked last-row window 中，非零 mask 项为 `2 * 325 * 300 = 195000`。
- 该 bench 是单 window-head microbench，mask variant 代表奇数层最后一行窗口；完整 odd layer 内只有 `1/8` 的窗口具有该非零 mask，其余窗口等价于 `nomask_even`。

目标机运行方式：

```text
cmake -S . -B build \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF
cmake --build build --target sme_attention_slice_bench -j $(nproc)
./build/sme_attention_slice_bench 100 5 1 both
```

参数含义：

```text
argv[1] = SME timed repeat，默认 100
argv[2] = SME warmup repeat，默认 5
argv[3] = portable reference timed repeat，默认 1
argv[4] = mode: nomask | mask | both，默认 both
```

输出重点：

```text
input_pack_only
qk_sme
softmax_valid
p_pack
pv_sme
hot_total
cold_total_est
S/P/O correctness vs portable bf16 reference
```

当前设计解释：

- `input_pack_only` 不应该算进长期 hot path，因为最终 QKV projection + RoPE 应该直接写 `QPacked/KPacked/VPacked`。
- `p_pack` 暂时算进 hot path，因为当前 PV SME kernel 需要 packed A-side `P`；如果它成为主要瓶颈，后续才研究 vertical ZA readout、softmax 直接写 packed P，或者重写 PV kernel 的 A-side layout。
- softmax 使用 double `std::exp` 语义，与旧项目 Stage14v3-C 的稳定路径对齐。
- attention scale 已经纳入 softmax，固定为 `1/sqrt(64)=1/8=0.125`。

目标机 Stage 3.2 结果：

```text
log: logs_nova/stage3-2/sme_attention_slice_bench_3_3_1.log
repeat=3, warmup=3

input_pack_only 0.032873 ms
qk_sme          0.189077 ms, 264.442 effective GF/s
softmax_valid   4.859312 ms
p_pack          0.328931 ms
pv_sme          0.218764 ms, 228.557 effective GF/s
hot_total       5.596128 ms
cold_total_est  5.629002 ms
S/P/O nonfinite=0
```

```text
log: logs_nova/stage3-2/sme_attention_slice_bench_100_10_1.log
repeat=100, warmup=10

input_pack_only 0.025506 ms
qk_sme          0.278541 ms, 179.507 effective GF/s
softmax_valid   4.967085 ms
p_pack          0.355639 ms
pv_sme          0.214412 ms, 233.195 effective GF/s
hot_total       5.815760 ms
cold_total_est  5.841267 ms
S/P/O nonfinite=0
```

Stage 3.2 判定通过，但需要注意：

- `qk_sme` 单项 GFLOP/s 对 repeat、调频、抢占、cache 状态和可能的 core migration 比较敏感；`100 10 1` 下观测到 QK GFLOP/s 在约 `180~230` 之间波动是可以接受的。
- 这类波动在 QK 绝对时间只有约 `0.2ms` 时会被 GFLOP/s 放大；例如 `0.09ms` 绝对差异就会造成很大的 GFLOP/s 变化。
- `withmask` 两次复测进一步放大了这个现象：`logs_nova/stage3-2/sme_attention_slice_bench_withmask.log` 中 masked variant 的 `qk_sme=0.196187ms`、`qk_eff_GF/s=254.859`，而 `sme_attention_slice_bench_withmask_2.log` 中同一 variant 变为 `qk_sme=0.511350ms`、`qk_eff_GF/s=97.780`。
- mask 只在 softmax 前加到 logits，理论上不改变 QK GEMM 输入和 kernel 行为；因此 masked run 中 QK 单项大幅波动更可能来自目标机运行态、频率、抢占、core migration、SME streaming state 或计时窗口污染，而不是 mask 语义错误。
- `hot_total` 更稳定，也更接近 production-like attention core 的真实评价指标。当前两组结果的 `hot_total` 只从 `5.596ms` 到 `5.816ms`，差异约 `3.9%`。
- 当前瓶颈非常明确：`softmax_valid` 占 hot path 约 `85%~87%`，`p_pack` 约 `6%`，QK/PV GEMM 已经不是 Stage 3.2 的主瓶颈。

后续判断：

- 短期不继续优化 QK/PV 这个学习版 SME GEMM。
- 如果继续做 attention core，优先研究 softmax 向量化/近似或 online tiled attention，减少完整 `S/P [640,640]` 物化。
- `p_pack` 目前不是最大瓶颈，但它是 layout 设计上的关键冗余；如果 softmax 降下来，下一步应研究 softmax 直接写 packed P 或重写 PV 接受更自然的 P layout。

### 3.3 HBM copy / overlap benchmark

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

补充决策：Stage 3.3 暂时搁置。原因是目标平台 DDR/HBM 是否支持用户态可控异步 DMA、如何表达 prefetch、以及 copy/compute overlap 的正确写法尚未确认；在这些问题明确前，先推进不依赖 HBM 的 QKV/attention 主线。

### 3.4 QKV flow benchmark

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

当前实现状态：

- 已新增 `bench/qkv_flow_bench.cpp` 和 CMake target `qkv_flow_bench`。
- Stage 3.4-A 先不计 QKV projection GEMM，只测试 GEMM 之后的 `compact Q/K/V -> RoPE -> attention packed Q/K/V` layout flow。
- compact layout 为 `[windows,625,24,64]`，attention packed layout 为 `[windows,24,640,64]`，padding token `[625:640]` 清零。
- RoPE 语义对齐 PyTorch/旧 C++：`rope_scale=6.25`，实部/虚部按 head_dim 内 `[r,i,r,i,...]` 交替。
- bench 对比两个 variant：

```text
explicit_rope_then_pack:
  compact Q/K 原地 RoPE
  compact Q/K/V 分别 pack 到 attention layout

fused_rope_pack_qk:
  读取 compact Q/K，执行 RoPE，并直接写 attention packed Q/K
  V 只执行 compact -> packed copy
```

运行方式：

```text
cmake -S . -B build \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_ENABLE_SME=OFF
cmake --build build --target qkv_flow_bench -j $(nproc)
./build/qkv_flow_bench 50 5 128 both 36 nocheck
```

参数含义：

```text
argv[1] = timed repeat，默认 20
argv[2] = warmup repeat，默认 3
argv[3] = windows，默认 8，最大 128
argv[4] = mode: explicit | fused | both，默认 both
argv[5] = worker threads，默认 1，最大等于 windows
argv[6] = correctness: check | nocheck，默认 check
```

使用建议：

- 小窗口 correctness smoke 使用 `check`，例如 `./build/qkv_flow_bench 3 1 2 both 2 check`。
- 全窗口性能测试使用 `nocheck`，避免 correctness 对拍额外分配 explicit/fused packed buffer 导致内存峰值接近 3GB。
- Stage 3.4-A 的结论只回答 layout flow 是否值得融合，不回答 QKV GEMM 本身是否已经优化到位。QKV projection GEMM、SME scratch-pack、静态 packed weight 和 producer-direct-pack 应作为 Stage 3.4-B 或 Stage 4 slice 继续接入。

目标机 Stage 3.4-A 结果：

```text
log: logs_nova/stage3-4/A.log
repeat=50, warmup=5, windows=128, threads=36, correctness=nocheck

explicit_rope_then_pack:
  rope_compact_inplace  3.218156 ms
  pack_q                1.891926 ms
  pack_k                2.062237 ms
  pack_v                1.840407 ms
  total                 9.012771 ms

fused_rope_pack_qk:
  rope_pack_qk          7.430234 ms
  pack_v                1.851652 ms
  total                 9.281929 ms
```

Stage 3.4-A 结论：

- full-window、36 线程下，从 compact Q/K/V 到 attention packed Q/K/V 的后处理成本约 `9ms`。
- `fused_rope_pack_qk` 没有比 explicit 路径更快，说明当前简单“边 RoPE 边 pack”并不会自动获得收益；它减少了一次 compact Q/K 写回，但也改变了循环顺序和访存局部性。
- 这个结果不否定 producer-direct-pack。真正有价值的融合点不是“已有 compact Q/K 后再 fused pack”，而是让 QKV projection 或 ZA readout 直接写下游 layout，避免 compact Q/K/V 这组中间 buffer 的生产和消费。

Stage 3.4-B 当前实现：

- 已新增 `bench/qkv_projection_flow_bench.cpp` 和 CMake target `qkv_projection_flow_bench`。
- pipeline 扩展为：

```text
Hidden [windows*625,1536]
  -> fused QKV projection [windows*625,4608]
  -> direct RoPE + attention-pack Q/K/V [windows,24,640,64]
```

- 支持 `layout`、`kblas`、`sme`、`both` 四种 mode。
- `layout` mode 不计 GEMM，只从 synthetic fused QKV 测 `direct_rope_pack`，用于和 Stage 3.4-A 对齐。
- `kblas` mode 需要 `FUXI_NOVA_ENABLE_KBLAS=ON`，调用 fused KBLAS QKV GEMM。
- `sme` mode 需要 `FUXI_NOVA_ENABLE_SME=ON`，调用当前学习版 4-ZA SME scratch-pack fused QKV GEMM；B-side weight 先 pack 成 2-way layout，作为离线/static pack，不计入 hot total。
- 若同时启用 KBLAS 和 SME，且传入 `check`，bench 可对拍 `SME fused QKV -> direct pack` 与 `KBLAS fused QKV -> direct pack` 的 Q/K/V packed 输出。

本地 smoke：

```text
cmake -S . -B build \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_ENABLE_SME=OFF \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF
cmake --build build --target qkv_projection_flow_bench -j 4
./build/qkv_projection_flow_bench 2 1 1 layout 1 check 64
```

目标机建议运行：

```text
cmake -S . -B build \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_ENABLE_KBLAS=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF
cmake --build build --target qkv_projection_flow_bench -j $(nproc)

# full-window 性能
numactl -C <one-numa-core-list> -m <numa-id> \
  ./build/qkv_projection_flow_bench 10 2 128 both 36 nocheck 64

# 对齐窗口正确性。注意 M=windows*625，当前 m_block=64，所以 windows 必须是 64 的倍数；可用 64 或 128。
numactl -C <one-numa-core-list> -m <numa-id> \
  ./build/qkv_projection_flow_bench 1 0 64 both 36 check 64
```

参数含义：

```text
argv[1] = timed repeat，默认 5
argv[2] = warmup repeat，默认 1
argv[3] = windows，默认 128
argv[4] = mode: layout | kblas | sme | both，默认 layout
argv[5] = worker threads，默认 1
argv[6] = correctness: check | nocheck，默认 nocheck
argv[7] = SME scratch m_block，默认 64
```

Stage 3.4-B 的边界：

- 当前 SME 路径还不是最终 producer-direct-packed QKV。它先输出 fused row-major QKV，再执行 `direct_rope_pack`。
- 真正的 3.4-C 可以研究在 SME ZA readout 或 GEMM output store 阶段直接写 packed Q/K/V，并融合 RoPE；但这需要改写 output store 逻辑，复杂度明显高于 3.4-B。

目标机 Stage 3.4-B v2 结果：

```text
log: logs_nova/stage3-4/B-v2-nocheck.log
windows=128, threads=36, repeat=5

KBLAS:
  projection        47.419965 ms, 23.881546 TF/s
  direct_rope_pack 194.234981 ms
  total            241.657424 ms

SME:
  projection       3907.689568 ms, 0.289803 TF/s
  direct_rope_pack  191.894929 ms
  total            4099.585930 ms
```

```text
log: logs_nova/stage3-4/B-v2-check.log
windows=64, threads=36, repeat=1

SME vs KBLAS after direct RoPE+pack:
  Q max_abs=0.005859, nonfinite=0
  K max_abs=0.003906, nonfinite=0
  V max_abs=0.003906, nonfinite=0
```

v2 结论：

- KBLAS projection 已经合理，上一轮修复 fused row-major 读取顺序有效。
- `direct_rope_pack` 仍然不合理，约 `194ms` 只对应约 `3.9GB/s` 近似 packed 写带宽。根因更可能从“fused 读取大步长”转移到“packed Q/K/V 多路交错大步长写”。
- `mismatched_bits` 和 near-zero `max_rel` 不适合作为 SME vs KBLAS 正确性主指标；`max_abs` 很小且 `nonfinite=0`，下一版改用 Stage 15 式 percentile 误差统计。
- SME projection 仍远慢于 Stage 15 已验证结果，说明当前 benchmark wrapper 仍未对齐 Stage 15 的 OpenMP scratch-pack worker 结构。

v3 实现方向：

- `direct_rope_pack` 改为 tile scratch 后处理：每线程 scratch `3 * heads * 32 tokens * head_dim * bf16 = 288KiB`，适配 768KiB 私有 L2；先 row-contiguous 读 fused QKV 并写 scratch，再 head-major 连续写 packed Q/K/V。
- correctness 输出增加 p50/p90/p99、`bad>1%`、`bad>5%`，不再用 bit mismatch 做主要判断。
- CMake 增加 `FUXI_NOVA_ENABLE_OPENMP_BENCH`，SME wrapper 在目标机优先使用 OpenMP worker 调度，向 Stage 15 对齐。
- SME timing 增加 `projection_pack_only` 与 `projection_kernel_est`，用于判断慢点在 A scratch pack 还是 kernel/worker。

v3 目标机运行建议：

```text
cmake -S . -B build \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_ENABLE_KBLAS=ON \
  -DFUXI_NOVA_ENABLE_OPENMP_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF
cmake --build build --target qkv_projection_flow_bench -j $(nproc)

numactl -C <one-numa-core-list> -m <numa-id> \
  ./build/qkv_projection_flow_bench 20 3 128 layout 36 nocheck 64

numactl -C <one-numa-core-list> -m <numa-id> \
  ./build/qkv_projection_flow_bench 10 2 128 kblas 36 nocheck 64

numactl -C <one-numa-core-list> -m <numa-id> \
  ./build/qkv_projection_flow_bench 5 1 128 sme 36 nocheck 64

numactl -C <one-numa-core-list> -m <numa-id> \
  ./build/qkv_projection_flow_bench 1 0 64 both 36 check 64
```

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
