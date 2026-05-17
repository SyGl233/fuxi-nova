# Benchmark 使用指南

本文档说明 FuxiNova 当前所有 benchmark target 的目的、参数、推荐编译方式和结果解释边界。原则是：每个 bench 只回答一个相对窄的问题，不把 kernel、layout、NUMA、HBM、KBLAS/SME 链接状态混在一起解释。

## 推荐编译入口

目标机上推荐先加载环境，再使用 Nova 自带编译脚本：

```bash
source kp.sourceme
scripts/compile.sh
```

默认行为：

```text
build dir = build-stage5-block
target    = block_dump_flow_bench
SME       = ON
SVE       = OFF
KBLAS     = OFF
NUMA/HBM  = OFF
FAST_SILU = OFF
```

这个脚本会显式打开 `FUXI_NOVA_BUILD_BENCH=ON`，并在 CMake 前检查选中的 C++ 编译器是否支持 `-march=armv9-a+sme`。这可以避免两个常见问题：

```text
1. CMake 选到系统 g++ 或错误 MPI wrapper，导致 unknown value 'armv9-a+sme'。
2. bench target 没生成，导致 gmake: no rule to make target 'block_dump_flow_bench'。
```

常用编译命令：

```bash
scripts/compile.sh block_dump_flow_bench
scripts/compile.sh attention_dump_flow_bench
scripts/compile.sh ffn_dump_flow_bench
scripts/compile.sh block_dump_flow_bench ffn_dump_flow_bench
FUXI_NOVA_TARGETS=all scripts/compile.sh
```

如果自动检测到的编译器不对，可以显式指定：

```bash
FUXI_NOVA_CXX_COMPILER=/root/HPCKit/25.2.0/compiler/gcc/bin/g++ \
scripts/compile.sh
```

未来如果要做 MPI/16p 构建，应先确认 `mpicxx` 支持 SME march，再显式启用：

```bash
mpicxx -march=armv9-a+sme -x c++ -E - < /dev/null >/dev/null
FUXI_NOVA_USE_MPI_CXX=1 scripts/compile.sh
```

脚本不做旧 fuxi_cpp 中的 NUMA duplication。当前 Nova 1p bench 不需要该步骤；后续 16p 如果需要共享库隔离，应作为单独阶段重新设计。

## 总览

当前 `bench/` 下有 10 个可执行 benchmark：

```text
memory_bandwidth_bench          # 纯内存/NUMA/HBM 诊断
sme_tail_padding_bench          # Stage 3.1: SME tail/padding 策略
sme_attention_slice_bench       # Stage 3.2: 单 window-head attention core
qkv_flow_bench                  # Stage 3.4-A: post-GEMM Q/K/V layout flow
qkv_projection_flow_bench       # Stage 3.4-B: Hidden -> fused QKV -> attention-ready Q/K/V
sme_attention_full_flow_bench   # Stage 3.5-A: SME QKV -> RoPE/pack -> QK/softmax/PV attention core
attention_dump_flow_bench       # Stage 3.6-A: production dump Attention+Wo 对拍
ffn_dump_flow_bench             # Stage 4-A: production dump SwiGLU FFN 对拍
block_dump_flow_bench           # Stage 5-A: production dump SwinBlock 对拍
qkv_projection_layout_isolation_bench # Stage 3.4-B 诊断：同源码但隔离 KBLAS/SME/OpenMP 链接
```

SME kernel 现在由独立库 `fuxi_nova_sme_kernels` 维护。公开接口在 `include/fuxi_nova/kernels/sme_kernel.h`，实现位于 `src/kernels/sme/sme_kernel.cpp`。benchmark 只调用 `fuxi_nova::kernels::sme` 命名空间下的接口，不再在 `bench/` 内维护 SME kernel 源码。

SME 构建边界：

- 只有 `fuxi_nova_sme_kernels` 的实现源文件使用 `FUXI_NOVA_SME_MARCH`，当前默认 `armv9-a+sme`。
- 默认不链接 OpenMP worker。`FUXI_NOVA_ENABLE_SME_OPENMP_KERNELS=ON` 只作为显式诊断开关使用，因为目标机测试显示 libgomp/OpenMP runtime 会把非 SME layout 路径从 `~12ms` 污染到 `~165ms`。
- `qkv_projection_flow_bench.cpp`、`qkv_flow_bench.cpp` 等普通 pipeline/bench 源文件不因为 `FUXI_NOVA_ENABLE_SME=ON` 而被 `-march=armv9-a+sme` 重新编译。
- 这个边界用于避免 `mode=layout` 这类非 SME 路径被 SME/OpenMP 构建环境污染，保证 layout 与 GEMM backend 的实验变量可解释。

## 通用 CMake 选项

```text
FUXI_NOVA_BUILD_BENCH       默认 OFF，开启所有 bench target 的生成
FUXI_NOVA_BUILD_SMOKE       默认 ON，是否构建 smoke executable
FUXI_NOVA_ENABLE_SME        默认 OFF，开启 Arm SME benchmark kernel
FUXI_NOVA_ENABLE_SVE        默认 OFF，开启 Arm SVE benchmark kernel
FUXI_NOVA_ENABLE_KBLAS      默认 OFF，开启 KBLAS benchmark path
FUXI_NOVA_ENABLE_NUMA       默认 OFF，开启 libnuma-backed DDR/HBM allocation hook
FUXI_NOVA_ENABLE_FAST_SILU  默认 OFF，FFN gate 等 elementwise 路径使用 fast polynomial-exp SiLU
FUXI_NOVA_ENABLE_OPENMP_BENCH 默认 OFF，兼容旧命令；不再启用 SME OpenMP worker
FUXI_NOVA_ENABLE_SME_OPENMP_KERNELS 默认 OFF，实验性开启 SME kernel OpenMP worker，可能污染非 OpenMP 路径计时
FUXI_NOVA_SME_MARCH         默认 armv9-a+sme
FUXI_NOVA_SVE_MARCH         默认 armv8.6-a+sve+bf16
FUXI_NOVA_HPCKIT_ROOT       默认 /root/HPCKit/25.2.0
FUXI_NOVA_KML_ROOT          默认 /root/HPCKit/25.2.0/kml/gcc
FUXI_NOVA_GCC_ROOT          默认 /root/HPCKit/25.2.0/compiler/gcc
FUXI_NOVA_HMPI_ROOT         默认 /root/HPCKit/25.2.0/hmpi/gcc/release/hmpi
```

推荐固定加上：

```text
-DCMAKE_BUILD_TYPE=Release
-DFUXI_NOVA_BUILD_BENCH=ON
-DFUXI_NOVA_BUILD_SMOKE=OFF
```

本地机器通常不支持目标机 SME/KBLAS，推荐：

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SVE=OFF \
  -DFUXI_NOVA_ENABLE_SME=OFF \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF
```

目标机只跑 SME bench 时推荐：

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF
```

目标机跑 KBLAS 与 SME 对照时推荐：

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_ENABLE_KBLAS=ON
```

只构建某个 target：

```bash
cmake --build build --target memory_bandwidth_bench -j $(nproc)
cmake --build build --target sme_tail_padding_bench -j $(nproc)
cmake --build build --target sme_attention_slice_bench -j $(nproc)
cmake --build build --target qkv_flow_bench -j $(nproc)
cmake --build build --target qkv_projection_flow_bench -j $(nproc)
cmake --build build --target sme_attention_full_flow_bench -j $(nproc)
cmake --build build --target qkv_projection_layout_isolation_bench -j $(nproc)
```

## NUMA 运行规范

当前目标机每个节点有 16 个 NUMA，对应理想 16 进程并行；每个 NUMA 下有 36 核。建议所有 1p microbench 都固定在一个 NUMA 的 36 个核内运行，例如：

```bash
numactl --physcpubind=0-35 --localalloc ./build/<bench> ...
numactl --physcpubind=0-35 --membind=0 ./build/<bench> ...
numactl --physcpubind=0-35 --preferred=16 ./build/<bench> ...
```

实际 CPU list、DDR node、HBM node 的对应关系必须由目标机确认：

```bash
numactl -H
lscpu -e=CPU,NODE,SOCKET,CORE
```

不要只看单次小 kernel 的 GFLOP/s。对于 QK/PV 这类 `0.1~0.5ms` 的小计时窗口，调频、抢占、core migration、SME streaming state 和 cache 状态都会被 GFLOP/s 放大。更稳定的指标是 hot total、分段时间占比和同一运行条件下的相对变化。

## memory_bandwidth_bench

目的：

- 测目标机当前绑核和 memory policy 下的基础内存带宽。
- 区分 DDR、HBM、远端 NUMA 或错误绑核导致的带宽变化。
- 给 Stage 3.4 中 QKV layout-copy 的异常提供独立参照。

该 target 是 portable bench，只链接 `fuxi_nova_core` 和线程库，不链接 SME/KBLAS。即使全局打开 SME/KBLAS，也建议为它单独用 `FUXI_NOVA_ENABLE_SME=OFF`、`FUXI_NOVA_ENABLE_KBLAS=OFF` 配置，避免诊断被外部库链接状态污染。

编译：

```bash
cmake -S . -B build-memory \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SME=OFF \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF
cmake --build build-memory --target memory_bandwidth_bench -j $(nproc)
```

参数：

```text
./build-memory/memory_bandwidth_bench \
  [stream_mib_per_array=512] \
  [threads=hardware_concurrency] \
  [repeat=10] \
  [warmup=2] \
  [layout_windows=128]
```

推荐运行：

```bash
./build-memory/memory_bandwidth_bench 512 36 10 2 128

numactl --physcpubind=0-35 --localalloc \
  ./build-memory/memory_bandwidth_bench 512 36 10 2 128

numactl --physcpubind=0-35 --membind=0 \
  ./build-memory/memory_bandwidth_bench 512 36 10 2 128

numactl --physcpubind=0-35 --preferred=16 \
  ./build-memory/memory_bandwidth_bench 512 36 10 2 128
```

输出解释：

```text
fill_write_a            单数组写
copy_a_to_b             一读一写
scale_a_to_b            一读一写加轻量计算
triad_b_c_to_a          两读一写
read_sum_a              单数组读加 reduction
qkv_pack3_bf16_layout   3 组 compact Q/K/V -> packed Q/K/V
```

`qkv_pack3_bf16_layout` 模拟：

```text
compact [window, token, head, dim]
  -> packed [window, head, token, dim]
```

它不做 RoPE、不做 GEMM、不依赖 SME/KBLAS。它回答的是：在当前 NUMA/HBM 策略下，类似 Stage 3.4-A 的 pack-only 访存模式本身能跑到多少带宽。

已拉取的 `logs_nova/stage3-4/memory_bench.log` 结果摘要：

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

结合官方带宽数据：

- 16 个 NUMA 分为 4 个 die，每个 die 的 DDR 带宽约 `180GB/s`。因此 1p 测到 `120~150GB/s` 是合理的，但 16p 并行时同一个 die 上 4 个进程会共享这 `180GB/s`，DDR memory-bound 段的 per-process 带宽上限会显著下降。
- 每个 NUMA 独享 HBM 带宽约 `283GB/s`。`preferred=16` 下 copy/triad/layout-copy 测到 `300GB/s` 量级，与官方 HBM 带宽同量级；差异可能来自 GB/GiB 口径、cache/预取、读写字节估算和 benchmark kernel 类型。
- `read_sum_a` 在 HBM 下只有 `166.874GB/s`，不应单独用于否定 HBM 带宽；这个 kernel 有 reduction 依赖和标量累加形态，copy/triad/layout-copy 更接近当前 QKV 后处理的访存模式。

对 Stage 3.4 的影响：

- 内存系统本身是正常的。Stage 3.4-A/B 当前 `4~5GB/s` 的异常不能再优先归因于目标机带宽、NUMA policy 或 HBM 不可用。
- 在同一机器上，`memory_bandwidth_bench` 的 pack-only DDR 能达到 `~118GB/s`，HBM 能达到 `~305GB/s`；而 Stage 3.4 v5 中 QKV flow 的后处理仍在 `155~190ms` 区间。因此问题更可能在具体 benchmark 代码路径、RoPE 计算、buffer first-touch、编译配置或线程调度方式。
- 下一步如果继续查 Stage 3.4，应该增加对照：在 `qkv_flow_bench` 内加入 pack-only variant、并行 first-touch variant，以及打印构建选项和 NUMA placement，而不是继续泛泛讨论内存带宽。

## sme_tail_padding_bench

目的：

- 判断 `625` 这种非对齐 token 数是否需要专门写 tail kernel。
- 判断把 attention token 维度从 `625` padding 到 `640` 的代价是否可接受。
- 验证学习版 4-ZA SME GEMM kernel 的 shape 约束。

编译：

```bash
cmake -S . -B build-sme \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF
cmake --build build-sme --target sme_tail_padding_bench -j $(nproc)
```

参数：

```text
./build-sme/sme_tail_padding_bench \
  [sme_repeat=3] \
  [sme_warmup=3] \
  [reference_repeat=SME_ON?1:sme_repeat]
```

推荐运行：

```bash
numactl --physcpubind=0-35 --localalloc \
  ./build-sme/sme_tail_padding_bench 100 5 1
```

输出重点：

```text
attention_qk_compact_625
attention_qk_padded_640
attention_pv_compact_625
attention_pv_padded_640
canonical_rows_compact_625
canonical_rows_padded_640
```

解释边界：

- 这是 kernel-only 学习 bench，不代表完整 attention 时间。
- `625` compact case 被 skip 是预期行为：QK 的 `M` 不满足 `4*svcntw`，PV 的 `K=625` 不是偶数。
- 当前结论是：attention consumer layout 使用 `625 -> 640` padding；canonical hidden 仍保持 compact `[128,625,1536]`，因为 flatten 后 QKV/FFN 主 GEMM 的 `M=80000` 本身对齐。

## sme_attention_slice_bench

目的：

- 把 Stage 3.1 的 QK/PV SME kernel 放回一个 production-like 单 window-head attention core。
- 分离 `QK`、softmax、`P pack`、`PV` 的时间。
- 验证 mask 语义：偶数层不加 mask，奇数层只有最后一行纬度窗口加 shifted-window mask。

编译：

```bash
cmake -S . -B build-sme \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF
cmake --build build-sme --target sme_attention_slice_bench -j $(nproc)
```

参数：

```text
./build-sme/sme_attention_slice_bench \
  [sme_repeat=100] \
  [sme_warmup=5] \
  [reference_repeat=1] \
  [mode=both]

mode:
  nomask
  mask
  both
```

推荐运行：

```bash
numactl --physcpubind=0-35 --localalloc \
  ./build-sme/sme_attention_slice_bench 100 5 1 both
```

输出重点：

```text
input_pack_only     Q/KT/V input pack，长期应由 QKV producer-direct-pack 消除
qk_sme              SME QK kernel
softmax_valid       S * 0.125 + optional mask + valid-token softmax
p_pack              当前 PV 前的 P A-side pack
pv_sme              SME PV kernel
hot_total           不含 input_pack_only 的 attention hot path
cold_total_est      hot_total + input_pack_only
```

解释边界：

- 这是单 window-head bench，不是完整 128 windows x 24 heads 的 layer 计时。
- 当前不是 FlashAttention，仍完整物化 `S/P [640,640]`。
- `softmax_valid` 当前是主要瓶颈；Stage 3.2 日志中约占 hot path `85%~87%`。
- `input_pack_only` 不应算作长期 hot path，因为最终目标是 QKV projection + RoPE 直接输出 `QPacked/KPacked/VPacked`。

## qkv_flow_bench

目的：

- Stage 3.4-A：只测 QKV GEMM 之后的后处理。
- 比较 compact Q/K/V 已经存在时，`先 RoPE 再 pack` 与 `RoPE while pack` 的差异。
- 为 producer-direct-packed QKV 判断收益空间。

该 bench 不计 QKV projection GEMM。

编译：

```bash
cmake -S . -B build-layout \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SME=OFF \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF
cmake --build build-layout --target qkv_flow_bench -j $(nproc)
```

编译 SVE RoPE 版本：

```bash
cmake -S . -B build-rope-sve \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SVE=ON \
  -DFUXI_NOVA_ENABLE_SME=OFF \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF
cmake --build build-rope-sve --target qkv_flow_bench -j $(nproc)
```

如果目标机编译器默认架构不接受当前默认值，可以显式调整：

```bash
-DFUXI_NOVA_SVE_MARCH=armv9-a+sve
```

参数：

```text
./build-layout/qkv_flow_bench \
  [repeat=20] \
  [warmup=3] \
  [windows=8] \
  [mode=both] \
  [threads=1] \
  [correctness=check]

mode:
  explicit
  fused
  both
  pack_only
  pack_only_parallel_first_touch
  rope_only
  rope_sve
  explicit_sve
  diagnostics
  all

correctness:
  check    # layout self-check；SME path 会额外做 sampled scalar QKV projection check
  nocheck
```

推荐运行：

```bash
# 小规模正确性
./build-layout/qkv_flow_bench 3 1 2 both 2 check

# full-window performance
numactl --physcpubind=0-35 --localalloc \
  ./build-layout/qkv_flow_bench 50 5 128 both 36 nocheck

numactl --physcpubind=0-35 --preferred=16 \
  ./build-layout/qkv_flow_bench 50 5 128 both 36 nocheck

# Stage 3.4 诊断：pack-only + raw parallel first-touch + rope-only
numactl --physcpubind=0-35 --localalloc \
  ./build-layout/qkv_flow_bench 50 5 128 diagnostics 36 nocheck

numactl --physcpubind=0-35 --preferred=16 \
  ./build-layout/qkv_flow_bench 50 5 128 diagnostics 36 nocheck

# SVE RoPE：小规模正确性
./build-rope-sve/qkv_flow_bench 3 1 2 rope_sve 2 check
./build-rope-sve/qkv_flow_bench 3 1 2 explicit_sve 2 check

# SVE RoPE：full-window performance
numactl --physcpubind=0-35 --localalloc \
  ./build-rope-sve/qkv_flow_bench 50 5 128 all 36 nocheck

numactl --physcpubind=0-35 --preferred=16 \
  ./build-rope-sve/qkv_flow_bench 50 5 128 all 36 nocheck
```

输出重点：

```text
explicit_rope_then_pack:
  rope_compact_inplace
  pack_q
  pack_k
  pack_v
  total

fused_rope_pack_qk:
  rope_pack_qk
  pack_v
  total

pack_only_vector_serial_first_touch:
  pack_q
  pack_k
  pack_v
  total
  qkv_read_write_approx_GB/s

pack_only_parallel_first_touch:
  parallel_first_touch_init
  pack_q
  pack_k
  pack_v
  total
  qkv_read_write_approx_GB/s

rope_only_compact_inplace:
  rope_compact_inplace
  total
  qk_read_write_approx_GB/s

explicit_rope_sve_then_pack:
  rope_compact_inplace_sve
  pack_q
  pack_k
  pack_v
  total

rope_only_compact_inplace_sve:
  rope_compact_inplace_sve
  total
  qk_read_write_approx_GB/s
```

解释边界：

- `fused_rope_pack_qk` 当前是“已有 compact Q/K 后边 RoPE 边写 packed”，不是最理想的 producer-direct-packed。
- 如果 `fused_rope_pack_qk` 不快，不代表 producer-direct-packed 无价值；真正有价值的是让 QKV projection 或 SME ZA readout 直接写下游 attention layout，避免 compact Q/K/V 中间 buffer。
- 当前 Stage 3.4-A 的旧 `9ms` 和新 `155~190ms` 结果存在不可复现差异。结合 memory bandwidth bench，现已在这个 target 内加入 pack-only、parallel first-touch、rope-only 和构建信息打印来定位差异。
- `build_config` 会在每次 `qkv_flow_bench` 启动时自动打印，包括 `CMAKE_BUILD_TYPE`、编译器、`FUXI_NOVA_ENABLE_SVE/SME/KBLAS`、`FUXI_NOVA_USE_OPENMP`、`std::thread::hardware_concurrency`、优化宏和 fast-math 宏。
- `pack_only_vector_serial_first_touch` 使用原始 `std::vector` 路径；`resize()` 会在主线程清零并 first-touch 页面。这与生产 C++ 常见写法更接近，但与 `memory_bandwidth_bench` 不完全一致。
- `pack_only_parallel_first_touch` 使用 `posix_memalign` raw buffer，compact 输入由 worker 线程并行 first-touch。这个路径更接近 `memory_bandwidth_bench` 的内存触页方式，用来判断 Stage 3.4 慢点是否来自 vector 初始化和页面放置。
- `rope_only_compact_inplace` 只测 compact Q/K 上的 RoPE 标量 bf16/f32 转换和写回，不包含 pack。若 `pack_only` 正常而 `explicit_rope_then_pack` 仍很慢，应优先看这个项。
- `rope_sve` 只测 compact Q/K 上的 SVE RoPE。其核心假设是 canonical compact row 中 `[real, imag]` 两个 bf16 正好组成一个 32-bit word，低 16 位为 real，高 16 位为 imag；kernel 用 SVE u32 load、位移和 round-to-nearest-even 的整数逻辑完成 bf16/f32 转换，再做 fp32 旋转并写回。
- `explicit_sve` 是 `SVE RoPE + 原 pack_q/k/v`，用于直接判断 RoPE 向量化对 Stage 3.4-A explicit pipeline 的收益。它不改变 pack layout，也不代表 producer-direct-packed。
- `all` 在 `FUXI_NOVA_ENABLE_SVE=OFF` 时只跑原 scalar/diagnostic 版本；在 `FUXI_NOVA_ENABLE_SVE=ON` 时额外跑 `explicit_rope_sve_then_pack` 和 `rope_only_compact_inplace_sve`。

## qkv_projection_flow_bench

目的：

- Stage 3.4-B：把 QKV projection GEMM 和后处理放到同一个 pipeline 里。
- 比较 KBLAS fused QKV、SME scratch fused QKV 和 direct RoPE+pack 后处理。
- 为后续“QKV producer 直接输出 attention layout”提供基准。

pipeline：

```text
Hidden [windows*625,1536]
  -> fused QKV projection [windows*625,4608]
  -> direct RoPE + attention-pack Q/K/V [windows,24,640,64]
```

编译 KBLAS+SME 对照：

```bash
cmake -S . -B build-qkv \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SVE=ON \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_ENABLE_KBLAS=ON
cmake --build build-qkv --target qkv_projection_flow_bench -j $(nproc)
cmake --build build-qkv --target qkv_projection_layout_isolation_bench -j $(nproc)
```

`qkv_projection_layout_isolation_bench` 使用同一个 `bench/qkv_projection_flow_bench.cpp` 源文件，但 CMake 强制设置：

```text
FUXI_NOVA_ENABLE_KBLAS=OFF
FUXI_NOVA_ENABLE_SME=OFF
FUXI_NOVA_USE_OPENMP=OFF
```

它只用于 `mode=layout` 的构建/链接隔离诊断。若 isolation target 是 `~5ms`，而普通 `qkv_projection_flow_bench` 在 `KBLAS=ON` 时是 `~160ms`，说明问题来自 KBLAS/OpenMP/HMPI/编译选项等 binary runtime 状态，而不是 layout 分支本身的源码逻辑。

参数：

```text
./build-qkv/qkv_projection_flow_bench \
  [repeat=5] \
  [warmup=1] \
  [windows=128] \
  [mode=layout] \
  [threads=1] \
  [correctness=nocheck] \
  [m_block=64] \
  [post=scalar]

mode:
  layout    # 只测 synthetic fused QKV -> direct RoPE+pack
  kblas     # KBLAS fused QKV -> direct RoPE+pack
  sme       # SME scratch fused QKV -> direct RoPE+pack
  both

correctness:
  check
  nocheck

post:
  scalar    # 原 direct_rope_pack_from_fused_tiled
  sve       # SVE direct RoPE+pack；需要 FUXI_NOVA_ENABLE_SVE=ON
  both      # 依次跑 scalar 和 SVE，用于后处理 ablation
```

推荐运行：

```bash
# layout 隔离对照：同一份 qkv_projection_flow_bench.cpp 源码，但 target 强制不链接 KBLAS/SME/OpenMP
numactl --physcpubind=0-35 --localalloc \
  ./build-qkv/qkv_projection_layout_isolation_bench 20 3 128 layout 36 nocheck 64 both

# 只测后处理
numactl --physcpubind=0-35 --localalloc \
  ./build-qkv/qkv_projection_flow_bench 20 3 128 layout 36 nocheck 64 both

# KBLAS + 后处理
numactl --physcpubind=0-35 --localalloc \
  ./build-qkv/qkv_projection_flow_bench 10 2 128 kblas 36 nocheck 64 sve

# SME + 后处理
numactl --physcpubind=0-35 --localalloc \
  ./build-qkv/qkv_projection_flow_bench 5 1 128 sme 36 nocheck 64 sve

# SME sampled correctness。windows 必须让 M=windows*625 能被 m_block 整除；64/128 可用，2 不可用。
numactl --physcpubind=0-35 --localalloc \
  ./build-qkv/qkv_projection_flow_bench 1 0 64 sme 36 check 64 scalar

# KBLAS+SME 小规模对拍；需要 FUXI_NOVA_ENABLE_KBLAS=ON，但 KBLAS/OpenMP runtime 可能污染 postprocess timing。
numactl --physcpubind=0-35 --localalloc \
  ./build-qkv/qkv_projection_flow_bench 1 0 64 both 36 check 64 both
```

输出重点：

```text
projection
projection_pack_only
projection_kernel_est
direct_rope_pack
total
fused_qkv_nonfinite
SME sampled scalar QKV projection check
SME vs KBLAS Q/K/V packed check
layout_only_synthetic_fused_qkv_scalar_post / _sve_post
kblas_fused_qkv_then_direct_pack_scalar_post / _sve_post
sme_scratch_fused_qkv_then_direct_pack_scalar_post / _sve_post
```

解释边界：

- `static_weight_pack_b_2way` 是离线/static pack，不计入 hot total。
- `m_block=64` 是当前 QKV projection 默认值。Stage 3.4-B m_block sweep 显示 `64` 优于 `128`，并略优于 `320`。
- 当前 SME 路径仍是学习版 scratch-pack GEMM，不是最终 producer-direct-packed kernel。
- 当前 `direct_rope_pack` 通过 per-thread scratch 把 fused QKV row-major 源转换成 attention packed Q/K/V；它不是最终形态。
- `post=sve` 不是复用 Stage 3.4-A 的 compact in-place SVE RoPE，而是在 `fused QKV row-major -> scratch -> packed Q/K/V` direct postprocess 内部直接向量化每个 head row 的 RoPE。
- 如果 `direct_rope_pack` 显著慢于 `qkv_flow_bench` 或 `memory_bandwidth_bench` 的 pack-only，应先做 layout/postprocess variant，不应直接归因于 SME GEMM。

## sme_attention_full_flow_bench

目的：

- Stage 3.5-A：把已验证的 QKV projection 路径和 attention core 路径串成一个 production-like 全流程。
- Stage 3.5-B：在 A 路径之后追加 `O packed -> concat heads -> Wo projection`。
- 验证 `Hidden -> fused QKV -> RoPE/pack -> QK -> softmax -> PV -> optional Wo` 的基础功能和分段性能。
- 为后续接真实 hidden dump、producer-direct-packed 和 FlashAttention ablation 提供第一条可运行主线。

pipeline：

```text
Hidden [windows*625,1536]
  -> SME fused QKV projection [windows*625,4608]
  -> direct RoPE + attention-pack Q/K/V [windows,24,640,64]
  -> for each window-head:
       SME QK: Q [640,64] x K^T [64,640] -> S [640,640]
       softmax: S / 8 + optional shifted-last-row mask, only valid 625 tokens
       SME PV: P [640,640] x V [640,64] -> O [640,64]
  -> O packed [windows,24,640,64]
  -> optional concat heads [windows*625,1536]
  -> optional SME Wo [windows*625,1536]
```

编译：

```bash
cmake -S . -B build-attn \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SVE=ON \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF
cmake --build build-attn --target sme_attention_full_flow_bench -j $(nproc)
```

参数：

```text
./build-attn/sme_attention_full_flow_bench \
  [repeat=3] \
  [warmup=1] \
  [windows=128] \
  [threads=36] \
  [correctness=nocheck] \
  [m_block=64] \
  [post=scalar] \
  [mask_mode=both] \
  [wo=nowo]

correctness:
  check
  nocheck

post:
  scalar    # 标量 direct RoPE+pack
  sve       # SVE direct RoPE+pack；需要 FUXI_NOVA_ENABLE_SVE=ON

mask_mode:
  nomask    # 偶数层语义，所有 window 不加 mask
  odd/mask  # 奇数层语义，只对最后一行纬度 window 加 shifted-window mask
  both

wo:
  nowo/attn # Stage 3.5-A，停在 O packed
  wo        # Stage 3.5-B，追加 O packed -> concat heads -> SME Wo
```

推荐运行：

```bash
# 主要性能路径，完整 128 windows x 24 heads
numactl --physcpubind=0-35 --localalloc \
  ./build-attn/sme_attention_full_flow_bench 3 1 128 36 nocheck 64 sve both

# Stage 3.5-B：追加 Wo projection
numactl --physcpubind=0-35 --localalloc \
  ./build-attn/sme_attention_full_flow_bench 3 1 128 36 nocheck 64 sve both wo

# Stage 3.5-A2 correctness 路径。推荐 windows=128，才能覆盖最后一行纬度 window 的 shifted mask。
numactl --physcpubind=0-35 --localalloc \
  ./build-attn/sme_attention_full_flow_bench 1 0 128 36 check 64 scalar both

# Stage 3.5-B correctness：同时验证 Wo input layout 和 Wo projection
numactl --physcpubind=0-35 --localalloc \
  ./build-attn/sme_attention_full_flow_bench 1 0 128 36 check 64 scalar both wo
```

输出重点：

```text
projection                       SME fused QKV projection，包含当前 scratch A pack
projection_pack_only_diag        单独诊断 A pack 成本，不计入 full_total_wall
projection_kernel_est_diag       projection - projection_pack_only_diag，仅作估算
direct_rope_pack                 fused QKV -> Q/K/V attention packed layout
attention_input_pack_thread_avg  每个 window-head 内 Q/KT/V SME micro-pack 的每线程平均活跃时间
attention_qk_thread_avg          QK 的每线程平均活跃时间
attention_softmax_thread_avg     softmax 的每线程平均活跃时间
attention_p_pack_thread_avg      PV 前 P A-side pack 的每线程平均活跃时间
attention_pv_thread_avg          PV 的每线程平均活跃时间
attention_worker_thread_avg_total 以上 window-head 内分段的每线程平均总活跃时间
attention_wall                   attention core 并行墙钟时间
wo_input_layout                  O packed -> [windows*625,1536] concat-head layout，只有 wo=on 时输出
wo_projection                    SME Wo projection，只有 wo=on 时输出
wo_total                         wo_input_layout + wo_projection，只有 wo=on 时输出
pre_wo_total_wall_est            QKV projection + RoPE/pack + attention core 的估算墙钟时间，只有 wo=on 时输出
full_total_wall                  QKV projection + RoPE/pack + attention core 的墙钟时间，只有 wo=off 时输出
full_total_with_wo_wall          QKV projection + RoPE/pack + attention core + Wo 的墙钟时间，只有 wo=on 时输出
nonfinite                        fused QKV、packed Q/K/V、O 的 NaN/Inf 检查
sampled QKV correctness          sampled fused QKV vs scalar dot-product reference
sampled RoPE/pack correctness    sampled fused QKV -> scalar RoPE/pack vs packed Q/K/V，并检查 padding 清零
sampled O packed-reference       O vs portable bf16 attention reference starting from packed Q/K/V
sampled O fused-reference        O vs portable bf16 semantic reference starting from fused QKV + scalar RoPE
sampled Wo correctness           Wo input concat layout 和 Wo projection sampled scalar check，只有 wo=on 时输出
```

解释边界：

- `wo=nowo` 是 Stage 3.5-A attention-only 路径；`wo=wo` 是 Stage 3.5-B attention+Wo 路径。
- 当前仍没有接真实 dump 输入。
- 当前不是 FlashAttention，仍完整物化每个 slice 的 `S/P [640,640]`，并在每个 window-head 内显式做 `Q/KT/V/P` 的 SME micro-pack。
- 当前 Wo 前需要显式做 `O packed [window,head,token,dim] -> [windows*625,1536]` 的 concat-head layout。长期应让 PV 或 attention epilogue 直接产生 Wo 所需 layout，避免这次额外 reorder。
- `attention_*_thread_avg` 是 worker 活跃时间按线程数平均后的指标，不应与 `attention_wall` 严格相加。判断端到端性能时，A 路径看 `attention_wall/full_total_wall`，B 路径看 `full_total_with_wo_wall`。
- `projection_pack_only_diag` 和 `projection_kernel_est_diag` 只用于延续 Stage 3.4-B 的分解口径。真实 hot path 当前仍以 `projection` 和 `full_total_wall` 为准。
- Stage 3.5-A2 后，`check` 模式会显式提示 `masked_slices` 和 `masked_windows_available`。如果用 `windows=64`，不会覆盖最后一行纬度窗口，`shifted_last_row_mask_odd` 实际不会验证 mask；要验证 mask 必须用 `windows=128`。
- 长期优化方向是让 QKV projection + RoPE 直接产出 attention consumer layout，进一步消除 `attention_input_pack_thread_avg`；再用 online/FlashAttention 消除 `S/P` 物化和 `p_pack`。

## Stage 3.6-A：Production Dump Attention+Wo 对拍

目标：用 Python 全流程生成的真实 `self.attn.forward()` 边界 dump，对拍 Nova SME attention+Wo。该 bench 不验证外层 `torch.roll/window_reverse/inverse roll`，只验证：

```text
x_windows [128,625,1536]
  -> SME QKV projection
  -> RoPE + attention pack
  -> SME QK
  -> softmax/mask
  -> SME PV
  -> O packed -> concat heads
  -> SME Wo
  -> attn_windows [128,625,1536]
```

### 1. 本地生成 PyTorch dump

把输入资产放在：

```text
fuxi_py/model/fuxi.pt
fuxi_py/model/{mean,std,const,channel_mask}.nc
fuxi_py/data/fp32_input.bin
fuxi_py/data/fp32_forcing.bin
```

运行：

```bash
cd fuxi_py
mkdir -p ../fuxi_nova/dump/stage3_6/py_ref/latest
FUXI_NOVA_DUMP_ROOT=../fuxi_nova/dump/stage3_6/py_ref/latest \
FUXI_NOVA_DUMP=block0.attn,block1.attn,freqs \
python3 main.py
```

注意：Stage 3.6 后，`print_stats()` 只打印统计，不再写 legacy `../test_output/*.bin`。磁盘输出只由 `FUXI_NOVA_DUMP_ROOT/FUXI_NOVA_DUMP` 控制。

### 2. 从同一 checkpoint 导出 attention 权重

必须使用生成 dump 的同一个 `fuxi.pt`：

```bash
cd fuxi_nova
python3 tools/export_attn_weights.py \
  --ckpt ../fuxi_py/model/fuxi.pt \
  --out-root . \
  --blocks 0 1 \
  --dtype bf16
```

bench 消费 `.bin.transposed`：

```text
weights/decoder_layers_0_attn_wq_weight.bin.transposed
weights/decoder_layers_0_attn_wk_weight.bin.transposed
weights/decoder_layers_0_attn_wv_weight.bin.transposed
weights/decoder_layers_0_attn_wo_weight.bin.transposed
```

### 3. 上传到目标机

```bash
cd fuxi_nova
tools/upload_stage3_6_assets.sh
```

默认上传到：

```text
920F:~/shy/fuxi_nova/dump/stage3_6/py_ref/latest/
920F:~/shy/fuxi_nova/weights/
```

### 4. 目标机编译和运行

编译：

```bash
cd ~/shy/fuxi_nova
cmake -S . -B build-stage36 \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SVE=ON \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF
cmake --build build-stage36 --target attention_dump_flow_bench -j $(nproc)
```

运行 block0 no-mask：

```bash
numactl --physcpubind=0-35 --localalloc \
  ./build-stage36/attention_dump_flow_bench \
  dump dump/stage3_6/py_ref/latest . 0 3 1 36 64 sve
```

运行 block1 shifted-last-row mask：

```bash
numactl --physcpubind=0-35 --localalloc \
  ./build-stage36/attention_dump_flow_bench \
  dump dump/stage3_6/py_ref/latest . 1 3 1 36 64 sve
```

参数顺序：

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

`dump_root` 可以指向 `latest` 或 `latest/rank000`；bench 会自动识别 `rank000/manifest.json`。

输出重点：

```text
input_quant_f32_bf16  PyTorch f32 input dump 量化到 bf16 的误差
freqs_cos/sin_cpp_py  可选 freqs dump 与 C++ 生成 RoPE 常量的误差
qkv_proj_vs_f32_ref    如果存在 weights_f32/，sampled 检查 QKV projection vs f32 reference
projection            真实 block attention QKV projection
direct_rope_pack      真实 fused QKV -> packed Q/K/V
attention_wall        QK + softmax + PV
wo_projection         真实 block Wo projection
attn_output_vs_py     Nova bf16/SME output vs PyTorch f32 attn_windows dump
```

解释边界：

- block0 对应 Python `self.attn(x_windows, mask=None)`。
- block1 的 `x_windows` 已经包含 Python 外层 `torch.roll(-12,-12)` 和 `window_partition` 的结果；bench 只应用 shifted-last-row mask，不验证 shift index mapping。
- `attn_output_vs_py` 不应期待 bitwise 一致。PyTorch reference 是 f32 Linear + SDPA，Nova 是 bf16 input/weight + SME GEMM + bf16 softmax/PV/Wo。重点看 `nonfinite=0`、`p99_abs/p99_rel`、`bad_rel>5%` 是否可接受。
- 近零 reference 会显著放大相对误差，因此 Stage 3.6-A v2 输出增加 `ref_std` 和 `rmse/ref_std`。判断是否错位时优先同时看 `mean_abs/rmse/p99_abs`、`rmse/ref_std`、`bad_abs>0.05/0.1`，不要只看 `max_rel/p99_rel`。

## Stage 4-A：Production Dump SwiGLU FFN 对拍

目标：用 Python 全流程生成的真实 `SwiGLU_FFN.forward()` 边界 dump，对拍 Nova SME FFN。该 bench 不验证 `RMSNorm + scale2`，也不验证 `gate2 * x_mlp + residual`，只验证：

```text
ffn_input [80000,1536]
  -> SME W1 projection [80000,4096]
  -> SME W3 projection [80000,4096]
  -> scalar SiLU(W1) * W3
  -> SME W2 projection [80000,1536]
  -> ffn_output [80000,1536]
```

Stage 4-A 的 dump 使用 PyTorch block 内的 flat token-major 顺序，而不是 FuxiNova 长期 canonical 的 window-major 顺序。对 FFN GEMM correctness 这不影响，因为 FFN 对 token 行独立；后续 block-level bench 再处理 token-major/window-major 边界。

### 1. 本地生成 PyTorch dump

把输入资产放在：

```text
fuxi_py/model/fuxi.pt
fuxi_py/model/{mean,std,const,channel_mask}.nc
fuxi_py/data/fp32_input.bin
fuxi_py/data/fp32_forcing.bin
```

运行：

```bash
cd fuxi_py
mkdir -p ../fuxi_nova/dump/stage4_a/py_ref/latest
FUXI_NOVA_DUMP_ROOT=../fuxi_nova/dump/stage4_a/py_ref/latest \
FUXI_NOVA_DUMP=block0.ffn,block1.ffn \
python3 main.py
```

预期文件：

```text
fuxi_nova/dump/stage4_a/py_ref/latest/rank000/
  manifest.json
  102_block00_ffn_input_f32_FfnTokenMajor_80000x1536.bin
  103_block00_ffn_output_f32_FfnTokenMajor_80000x1536.bin
  112_block01_ffn_input_f32_FfnTokenMajor_80000x1536.bin
  113_block01_ffn_output_f32_FfnTokenMajor_80000x1536.bin
```

如果同时需要重新生成 attention dump，可以组合 selector：

```bash
FUXI_NOVA_DUMP=block0.attn,block1.attn,block0.ffn,block1.ffn,freqs
```

### 2. 从同一 checkpoint 导出 FFN 权重

必须使用生成 dump 的同一个 `fuxi.pt`：

```bash
cd fuxi_nova
python3 tools/export_attn_weights.py \
  --ckpt ../fuxi_py/model/fuxi.pt \
  --out-root . \
  --blocks 0 1 \
  --include ffn \
  --dtype both
```

如果希望同时保留 attention 权重：

```bash
python3 tools/export_attn_weights.py \
  --ckpt ../fuxi_py/model/fuxi.pt \
  --out-root . \
  --blocks 0 1 \
  --include attn ffn \
  --dtype both
```

bench 消费 `.bin.transposed`：

```text
weights/decoder_layers_0_mlp_w1_weight.bin.transposed
weights/decoder_layers_0_mlp_w2_weight.bin.transposed
weights/decoder_layers_0_mlp_w3_weight.bin.transposed
```

`weights_f32/` 是可选的。如果存在，bench 会额外输出 sampled W1/W3 projection vs f32 reference；如果不存在，最终 `ffn_output_vs_py` 仍然可用。

### 3. 上传到目标机

```bash
cd fuxi_nova
tools/upload_stage4_a_assets.sh
```

默认上传到：

```text
920F:~/shy/fuxi_nova/dump/stage4_a/py_ref/latest/
920F:~/shy/fuxi_nova/weights/
920F:~/shy/fuxi_nova/weights_f32/
```

### 4. 目标机编译和运行

编译：

```bash
cd ~/shy/fuxi_nova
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

运行 block0：

```bash
numactl --physcpubind=0-35 --localalloc \
  ./build-stage4b/ffn_dump_flow_bench \
  dump dump/stage4_a/py_ref/latest . 0 3 1 36 64 scalar ddr 0
```

运行 block1：

```bash
numactl --physcpubind=0-35 --localalloc \
  ./build-stage4b/ffn_dump_flow_bench \
  dump dump/stage4_a/py_ref/latest . 1 3 1 36 64 scalar ddr 0
```

参数顺序：

```text
ffn_dump_flow_bench dump \
  [dump_root=dump/stage4_a/py_ref/latest/rank000] \
  [weight_root=.] \
  [block=0] \
  [repeat=3] \
  [warmup=1] \
  [threads=36] \
  [m_block=64] \
  [gate=scalar] \
  [memory=ddr|hbm_w1|hbm_w3|hbm_w1w3|hbm_output|hbm_all] \
  [numa_domain=0]
```

目标机 NUMA/HBM 约定：

```text
numa_domain = i
DDR node    = i
HBM node    = 16 + i
CPU range   = 38*i .. 38*i+37
```

实际运行时如果只允许 36 核，建议继续使用该 domain 的前 36 个核，例如 domain0 用 `--physcpubind=0-35`。domain1 则对应 `--physcpubind=38-73`，以此类推。

输出重点：

```text
input_quant_f32_bf16  PyTorch f32 FFN input dump 量化到 bf16 的误差
w1_projection         真实 W1 GEMM hot path
w3_projection         真实 W3 GEMM hot path
silu_gate             scalar 多线程 SiLU + multiply
w2_projection         真实 W2 GEMM hot path
full_total            W1 + W3 + gate + W2
w1/w3_proj_vs_f32_ref 如果存在 weights_f32/，sampled 检查 projection
ffn_output_vs_py      Nova bf16/SME output vs PyTorch f32 SwiGLU_FFN output dump
```

解释边界：

- `static_ffn_weight_pack_b_2way` 是离线/静态 pack 口径，不计入 hot total。
- Stage 4-B 后，FFN gate 默认原位执行：`W1` 输出 buffer 被覆盖为 `gated`，W2 直接读取 `W1-as-gated`。这是默认安全路径，不再作为编译选项。
- 因为原位 gate 会覆盖 W1，`w1_proj_vs_f32_ref` 会在 timed run 后额外重算一次 W1 用于 sampled correctness；该 `w1_recompute_for_check` 不计入 hot total。
- `FUXI_NOVA_ENABLE_FAST_SILU=OFF` 时，gate 使用 reference `std::exp` SiLU；`ON` 时，gate 使用 polynomial-exp fast SiLU。输出中的 `silu_impl=` 会明确打印实际实现。
- 如果 `ffn_output_vs_py` 相对误差偏大，应优先看 `rmse/ref_std`、`p99_abs`、`bad_abs` 和 `nonfinite`；近零 reference 同样会放大相对误差。

### 5. Stage 4-B HBM / Fast-SiLU ablation

Stage 4-B 的目标是在不改变 FFN 语义的前提下评估两个低风险优化：

```text
1. HBM intermediate:
   W1-as-gated 和/或 W3 放到 HBM NUMA node

2. Fast SiLU:
   由 FUXI_NOVA_ENABLE_FAST_SILU 编译选项控制
```

HBM 版本需要编译：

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

Fast-SiLU 版本需要单独编译：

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

推荐先在 domain0 上跑最小矩阵：

```bash
for policy in ddr hbm_w1 hbm_w3 hbm_w1w3 hbm_output hbm_all; do
  numactl --physcpubind=0-35 --localalloc \
    ./build-stage4b-hbm/ffn_dump_flow_bench \
    dump dump/stage4_a/py_ref/latest . 0 3 1 36 64 scalar ${policy} 0
done
```

Fast-SiLU 对照只需要比较最重要的两组：

```bash
for policy in ddr hbm_w1w3; do
  numactl --physcpubind=0-35 --localalloc \
    ./build-stage4b-hbm-fast/ffn_dump_flow_bench \
    dump dump/stage4_a/py_ref/latest . 0 3 1 36 64 scalar ${policy} 0
done
```

解释：

- `ddr` 是原位 gate 后的 DDR baseline，不等同于 Stage 4-A v1，因为 Stage 4-A v1 仍物化独立 `gated` buffer。
- `hbm_w1w3` 是最推荐的候选策略：`W1-as-gated` 和 `W3` 都在 HBM，W2 输出仍留在 DDR，最接近后续 block boundary 设计。
- `hbm_output` / `hbm_all` 只用于诊断。完整模型里 block output 是否放 HBM 应由全局 memory plan 决定，不建议仅根据 FFN slice 决定。
- 如果编译时 `FUXI_NOVA_ENABLE_NUMA=OFF`，但运行时选择 `hbm_*`，bench 会直接报错，不会静默回退 DDR。

### 6. Stage 5-A SwinBlock dump bench

Stage 5-A 验证一个完整 `SwinBlock.forward` 的 Nova 实现边界：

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

PyTorch dump：

```bash
cd ../fuxi_py
mkdir -p ../fuxi_nova/dump/stage5_block/py_ref/latest
FUXI_NOVA_DUMP_ROOT=../fuxi_nova/dump/stage5_block/py_ref/latest \
FUXI_NOVA_DUMP=block0.block,block1.block \
python3 main.py
```

需要导出的权重包括 attention、FFN 和 block-level RMSNorm：

```bash
cd ../fuxi_nova
python3 tools/export_attn_weights.py \
  --ckpt ../fuxi_py/model/fuxi.pt \
  --out-root . \
  --blocks 0 1 \
  --include attn ffn block \
  --dtype both
```

上传到目标机：

```bash
cd ../fuxi_nova
tools/upload_stage5_block_assets.sh
```

目标机编译：

```bash
cmake -S . -B build-stage5-block \
  -DCMAKE_BUILD_TYPE=Release \
  -DFUXI_NOVA_BUILD_BENCH=ON \
  -DFUXI_NOVA_BUILD_SMOKE=OFF \
  -DFUXI_NOVA_ENABLE_SVE=OFF \
  -DFUXI_NOVA_ENABLE_SME=ON \
  -DFUXI_NOVA_ENABLE_KBLAS=OFF \
  -DFUXI_NOVA_ENABLE_NUMA=OFF \
  -DFUXI_NOVA_ENABLE_FAST_SILU=OFF
cmake --build build-stage5-block --target block_dump_flow_bench -j $(nproc)
```

运行 block0 和 block1：

```bash
numactl --physcpubind=0-35 --localalloc \
  ./build-stage5-block/block_dump_flow_bench \
  block dump/stage5_block/py_ref/latest . 0 3 1 36 64 scalar

numactl --physcpubind=0-35 --localalloc \
  ./build-stage5-block/block_dump_flow_bench \
  block dump/stage5_block/py_ref/latest . 1 3 1 36 64 scalar
```

参数：

```text
block_dump_flow_bench block \
  [dump_root] [weight_root] [block] [repeat] [warmup] [threads] [m_block] [post]

post = scalar|sve
```

解释：

- 偶数 block 不做 shift，不使用 attention mask。
- 奇数 block 执行 `torch.roll(x, shifts=(-12,-12))` 对齐 PyTorch 的 shifted window，再做 window partition。
- 奇数 block 的 attention mask 只作用于最后一行 window，即纬度方向边界；经度方向自然回绕，不做列方向窗口屏蔽。
- attention 输出后先 `window_reverse`，再执行反向 `torch.roll(..., shifts=(12,12))`，然后才做 `x + gate1 * attention`。
- C++ bench 不从 PyTorch dump 读取 `freqs_cos/freqs_sin`，而是按 Nova 常量生成；之前 Stage 3.6 已验证 C++ 频率和 PyTorch dump 对齐。
- modulation 的 `scale1/gate1/scale2/gate2` 直接从 PyTorch dump 读取，当前先避免把 AdaLN 也纳入误差来源。后续 full block 稳定后，再把 AdaLN 权重和 embed 接进 C++。

## 当前带宽结论对后续优化的影响

`memory_bench.log` 说明 1p 下 DDR/HBM 带宽都是正常的，因此当前 Stage 3.4 的主线判断应更新：

- `qkv_pack3_bf16_layout` 在 DDR 下约 `12.5ms`，在 HBM 下约 `4.9ms`，说明纯 layout copy 可以很快。
- Stage 3.4-A/B 当前 `155~190ms` 的异常不是内存硬件带宽上限造成的。
- 更可能的原因包括：QKV flow 内 buffer 初始化/first-touch 与 memory bench 不一致、RoPE 标量 bf16/f32 转换成本、postprocess scratch 额外读写、线程调度/barrier 方式、以及不同 build 目录或 CMake 选项导致的代码生成差异。
- 当前 `qkv_flow_bench` 已加入 `pack_only`、`pack_only_parallel_first_touch`、`rope_only` 和自动 `build_config` 输出。后续应使用同一 build 目录和同一 `numactl` policy 与 `memory_bandwidth_bench` 对照。

对 16p 的影响：

- DDR per die 约 `180GB/s`，每个 die 有 4 个 NUMA。16p 时每个 die 上 4 个进程会共享 DDR 带宽，DDR memory-bound 段的 per-process 有效带宽可能从 1p 的 `120GB/s` 级别下降到几十 GB/s。
- HBM 是每 NUMA 独享约 `283GB/s`，在 16p 下更有价值，尤其适合放 activation/workspace 的高频读写段。
- 但每 NUMA HBM 只有 `4GB`，不适合把所有完整 `S/P [640,640]`、QKV 中间态和长期权重都粗暴放进去。第一版应继续把 HBM 作为 ablation 和 hot workspace 策略，而不是默认全局内存层。
