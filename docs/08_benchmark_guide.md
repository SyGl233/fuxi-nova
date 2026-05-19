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

当前 `bench/` 下有 11 个可执行 benchmark：

```text
memory_bandwidth_bench          # 纯内存/NUMA/HBM 诊断
sme_tail_padding_bench          # Stage 3.1: SME tail/padding 策略
sme_attention_slice_bench       # Stage 3.2: 单 window-head attention core
qkv_flow_bench                  # Stage 3.4-A: post-GEMM Q/K/V layout flow
qkv_projection_flow_bench       # Stage 3.4-B: Hidden -> fused QKV -> attention-ready Q/K/V
sme_attention_full_flow_bench   # Stage 3.5-A: SME QKV -> RoPE/pack -> QK/softmax/PV attention core
attention_dump_flow_bench       # Stage 3.6-A: production dump Attention+Wo 对拍
ffn_dump_flow_bench             # Stage 4-A: production dump SwiGLU FFN 对拍
block_dump_flow_bench           # Stage 5-A/6-A/7-A: production dump SwinBlock/30-block chain 对拍
adaln_flow_bench                # Stage 8-A/8-C1: AdaLN modulation 与 final AdaLN residual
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

### 7. Stage 6-A WindowMajor canonical SwinBlock bench

Stage 6-A 继续使用 Stage 5-A 的 PyTorch block dump 和真实权重，但把 bench 边界改成更接近 Nova 生产路径的 WindowMajor canonical layout：

```text
PyTorch TokenMajor dump
  -> offline adapter, not counted
WindowMajor block_input [128,625,1536]
  -> RMSNorm(norm1) * (1 + scale1)
  -> optional WindowMajor cyclic shift, odd blocks only
  -> SME QKV/RoPE/Attention/Wo
  -> optional WindowMajor unshift, odd blocks only
  -> x + gate1 * attention
  -> RMSNorm(norm2) * (1 + scale2)
  -> SME SwiGLU_FFN
  -> x + gate2 * ffn
  -> WindowMajor block_output
  -> compare PyTorch block_output converted to WindowMajor
```

设计目的：

- Stage 5-A 是 correctness bench，输入/输出边界对齐 PyTorch 的 TokenMajor `[80000,1536]`。
- Stage 6-A 是 production-layout bench，热路径不再包含偶数块的 TokenMajor/WindowMajor 往返。
- 奇数块仍需 shift 语义，但实现为 WindowMajor 内部的 `wm_shift_permutation` 和 `wm_unshift_permutation`，不经过 TokenMajor 中间态。
- PyTorch dump 输入和参考输出的 `TokenMajor -> WindowMajor` 转换只在加载后离线执行，日志中以 `offline_token_to_window_*` 打印，不计入 `block_total_wall`。

目标机推荐运行脚本：

```bash
cd ~/shy/fuxi_nova
source kp.sourceme
scripts/run_stage6a.sh
```

脚本默认行为：

```text
build dir = build-stage5-block
target    = block_dump_flow_bench
mode      = window_block
dump root = dump/stage5_block/py_ref/latest
blocks    = 0 1
repeat    = 3
warmup    = 1
threads   = 36
m_block   = 64
post      = scalar
binding   = numactl --physcpubind=0-35 --localalloc
log       = ../logs_nova/stage6-a/v1.log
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

参数：

```text
block_dump_flow_bench window_block \
  [dump_root] [weight_root] [block] [repeat] [warmup] [threads] [m_block] [post]

alias: wm_block, stage6a
post = scalar|sve
```

运行脚本可用环境变量覆盖：

```bash
FUXI_NOVA_REPEAT=5 \
FUXI_NOVA_BLOCKS="0" \
FUXI_NOVA_LOG_NAME=block0.log \
scripts/run_stage6a.sh
```

解释：

- `wm_shift_permutation` 对齐 PyTorch 奇数块的 `torch.roll(x, shifts=(-12,-12))` 后再 window partition 的结果。
- `wm_unshift_permutation` 对齐 attention 后的 reverse roll，即 `torch.roll(..., shifts=(12,12))`。
- 奇数块 attention mask 仍只作用于最后一行 latitude windows；longitude 方向自然回绕。
- Stage 6-A 仍不启用 HBM 和 Fast-SiLU，避免把 canonical layout 判断与 memory-tier/elementwise ablation 混在一起。

### 8. Stage 6-B specialized masked softmax bench

Stage 6-B 使用与 Stage 6-A 相同的 WindowMajor block 路径、dump、权重和参数，只替换 shifted odd block 的 masked softmax 实现。

Stage 6-A 的 masked softmax 是通用 additive mask：

```text
softmax(logit * scale + dense_mask)
```

其中被 mask 的位置加 `-100` 后仍然会执行 `exp()`。Stage 6-B 改成固定结构 mask：

```text
odd block last latitude window row:
  local row 0..12  只 attend local col row 0..12
  local row 13..24 只 attend local col row 13..24
  masked columns 直接写 0，不计算 exp(-100)
```

目标：

- 避免 `exp(-100)` 产生大量 FP32 subnormal 中间值。
- 避免 dense mask 读和 per-element mask branch。
- 把 attention core task 从连续 range 改为 round-robin 分配，避免最后一行 masked windows 集中到尾部 worker。
- 为后续 Flash Attention 的“直接跳过 masked column/block”路径做前置验证。

目标机推荐运行：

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

默认日志：

```text
../logs_nova/stage6-b/v1.log
```

解释：

- 正确性仍看 `wm_block_output_vs_py`，预期与 Stage 6-A 基本一致。
- 性能重点比较 block1 的 `attn_softmax_thread_avg`、`attn_core_wall` 和 `block_total_wall`。
- 新增诊断字段：
  - `attn_softmax_thread_min/max/imbalance`：用于判断 worker softmax 是否尾部不均衡。
  - `attn_masked_slices`：当前 block 中实际走 masked softmax 的 window-head slice 数。
  - `softmax_exp_arg_diag`：采样统计 `exp(x-row_max)` 的 argument 分布，包括 `<-20/<-40/<-80/<-100/<-700` 的比例。
- 如果 block1 的 softmax 仍明显慢于 block0，且 worker imbalance 不高，说明问题更可能来自 logits 分布或 scalar exp 本身，而不是简单调度不均。

### 9. Stage 6-C two-block chained WindowMajor bench

Stage 6-C 把 block0 和 block1 串起来运行：

```text
PyTorch block0 input dump
  -> offline TokenMajor -> WindowMajor adapter, not counted
Nova WindowMajor block0
  -> Nova WindowMajor block1
  -> compare block0 output vs PyTorch block0 output converted to WindowMajor
  -> compare block1 output vs PyTorch block1 output converted to WindowMajor
```

设计目的：

- 验证 Nova block0 的输出能直接作为 Nova block1 的输入，不再依赖 PyTorch block1 input dump。
- 观察单块 bf16/SME 数值误差在相邻 block 间是否明显放大。
- 统计两个 block 串联后的 production-like wall time，作为后续 30-block backbone 的估算基础。

目标机推荐运行：

```bash
cd ~/shy/fuxi_nova
source kp.sourceme
scripts/run_stage6c.sh
```

等价手动命令：

```bash
scripts/compile.sh block_dump_flow_bench

numactl --physcpubind=0-35 --localalloc \
  ./build-stage5-block/block_dump_flow_bench \
  stage6c dump/stage5_block/py_ref/latest . 3 1 36 64 scalar
```

参数：

```text
block_dump_flow_bench stage6c \
  [dump_root] [weight_root] [repeat] [warmup] [threads] [m_block] [post]

post = scalar|sve
```

默认日志：

```text
../logs_nova/stage6-c/v1.log
```

解释：

- Stage 6-C 只从 PyTorch 读取 block0 input、block0 output reference、block1 output reference 和两个 block 的 modulation。
- block1 的 hot input 是 Nova block0 output，不是 PyTorch block1 input dump。
- 输出中 `stage6c_chain_total_wall` 是 block0+block1 串联的平均 wall time；`stage6c_sum_block_wall` 是两个单 block timing 的加和，二者差值反映串联 wrapper 的额外开销。
- 正确性重点看 `chain_block0_vs_py` 和 `chain_block1_vs_py`。如果 `chain_block1_vs_py` 明显劣化，说明误差跨 block 放大，需要补中间诊断。

### 10. Stage 7-A 30-block WindowMajor chain bench

Stage 7-A 把 Stage 6-C 的两块串联扩展成完整 30 个 Swin block 的 WindowMajor 链式执行。Stage 7-A2 是同语义的 production-style 口径：hidden 只保留两个 ping-pong buffer，不保存 30 份 block output history。

```text
PyTorch block0 input dump
  -> offline TokenMajor -> WindowMajor adapter, not counted
Nova WindowMajor block0
  -> Nova WindowMajor block1
  -> ...
  -> Nova WindowMajor block29
  -> compare every Nova block output with PyTorch blockXX output converted to WindowMajor
```

设计目的：

- 验证 Nova bf16/SME block 输出能连续传递 30 层，不依赖 PyTorch 中间 block input。
- 输出每一层的误差统计，用于画 `block index -> rmse/ref_std` 或 `p99_abs` 的误差增长曲线。
- 只对 block0、block1、block29 输出完整 profiling；中间 block 只输出 compact wall time 和误差，避免日志过长。
- 继续使用 PyTorch dump 的 modulation，暂不把 AdaLN/embed 纳入误差来源。
- 不启用 HBM；HBM 后续作为 full backbone ablation 开关接入。
- Stage 7-A2 支持 `check` 和 `perf`。`check` 会每个 block 跑完立即读取对应 PyTorch reference、对拍并释放 reference；`perf` 完全跳过 reference I/O，只输出热路径性能。

本地生成 PyTorch dump：

```bash
cd ../fuxi_py
mkdir -p ../fuxi_nova/dump/stage7_a/py_ref/latest
FUXI_NOVA_DUMP_ROOT=../fuxi_nova/dump/stage7_a/py_ref/latest \
FUXI_NOVA_DUMP=block \
python3 main.py
```

`FUXI_NOVA_DUMP=block` 会导出 30 个 block 的边界 dump。bench 需要至少包含：

```text
rank000/*_block00_block_input_f32_BlockTokenMajor_80000x1536.bin
rank000/*_blockXX_block_modulation_f32_BlockModulation_4x1536.bin
rank000/*_blockXX_block_output_f32_BlockTokenMajor_80000x1536.bin
```

导出 30 层 attention、FFN 和 norm 权重：

```bash
cd ../fuxi_nova
python3 tools/export_attn_weights.py \
  --ckpt ../fuxi_py/model/fuxi.pt \
  --out-root . \
  --blocks 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 \
  --include attn ffn block \
  --dtype both
```

上传到目标机：

```bash
cd ../fuxi_nova
tools/upload_stage7_a_assets.sh
```

目标机推荐运行：

```bash
cd ~/shy/fuxi_nova
source kp.sourceme
scripts/run_stage7a.sh
```

等价手动命令：

```bash
scripts/compile.sh block_dump_flow_bench

numactl --physcpubind=0-35 --localalloc \
  ./build-stage5-block/block_dump_flow_bench \
  stage7a2 dump/stage7_a/py_ref/latest . 1 0 36 64 scalar check
```

参数：

```text
block_dump_flow_bench stage7a|stage7a2 \
  [dump_root] [weight_root] [repeat] [warmup] [threads] [m_block] [post] [check]

post = scalar|sve
check = check|perf
```

运行脚本默认行为：

```text
build dir = build-stage5-block
target    = block_dump_flow_bench
mode      = stage7a2
dump root = dump/stage7_a/py_ref/latest
repeat    = 1
warmup    = 0
threads   = 36
m_block   = 64
post      = scalar
check     = check
binding   = numactl --physcpubind=0-35 --localalloc
log       = ../logs_nova/stage7-a/v1.log
```

如果只测 production hot path，不做 reference I/O：

```bash
FUXI_NOVA_CHECK=perf FUXI_NOVA_LOG_NAME=perf.log scripts/run_stage7a.sh
```

输出重点：

```text
stage7a_block00_nonshifted      block0 完整 profiling
stage7a_block01_shifted         block1 完整 profiling
stage7a_block29_shifted         block29 完整 profiling
stage7a_block_summary block=XX  每个 block 的 compact wall/attn/ffn/softmax/error
stage7a_30block_chain_wall      30-block 链式平均 wall time
stage7a_sum_block_wall          30 个 block wall time 加和
stage7a_even/odd_avg_*          偶数/奇数 block 平均性能
stage7a_slowest/fastest_block   最慢/最快 block
stage7a_block00/01/29_vs_py     关键 block 详细正确性
```

解释：

- `stage7a_block_summary` 是画误差增长曲线的主数据源。建议优先看 `rmse/ref_std`、`mean_abs`、`p99_abs`、`nonfinite`，不要只看近零 reference 会放大的 `max_rel`。
- 奇数 block 会执行 WindowMajor shift/unshift 和 shifted-last-row mask；偶数 block 不 shift、不加 mask。
- `stage7a_30block_chain_wall` 是外层链式执行 wall time；`stage7a_sum_block_wall` 是内部每个 block timing 加和，二者差值反映 wrapper 开销和计时粒度误差。
- Stage 7-A 会加载并 pack 30 个 block 的权重。`static_30block_weight_pack_b_2way` 是离线/static 成本，不计入 hot path。
- 当前实现为方便 per-block correctness，会保存 30 个 block 输出。单个 `[80000,1536] bf16` hidden 约 `234MiB`，30 个输出约 `7GiB`；目标机 1p DDR 应可容纳，但如果后续加 HBM 或更多中间缓存，需要改成流式比较。
- Stage 7-A2 不保存 30 份输出，热路径只保留两个 `[80000,1536] bf16` hidden ping-pong buffer，约 `469MiB`。这是后续生产 `src/` 实现应采用的口径。
- `stage7a_block_summary` 还会输出 compact softmax diagnostics，例如 `softmax_imbalance`、`softmax_arg_min/max`、`softmax_lt20/40/80/100/700_pct`，用于解释不同 block 的 softmax 时间波动。

## 当前带宽结论对后续优化的影响

### 11. Stage 8-A AdaLN modulation generation bench

Stage 8-A 把此前由 PyTorch dump 直接提供的 block modulation，替换成 Nova 自己从 `embed` 和每层 `adaln.1` 权重生成：

```text
PyTorch forward_input dump embed [1,1536]
  -> Nova SiLU(embed)
  -> for block0..block29:
       Linear(1536 -> 6144)
       output rows = scale1, gate1, scale2, gate2
  -> compare each block modulation against PyTorch dump
```

设计目的：

- 移除 Stage 7-A/7-A2 对 PyTorch per-block modulation dump 的生产依赖。
- 验证 `decoder.layers.X.adaln.1.weight/bias` 的导出格式、权重方向和 SiLU 语义。
- 先不引入 SME。AdaLN 只有每层一次 `[1,1536] x [1536,6144]`，总计算量远小于 30-block attention/FFN 主体；本阶段重点是正确性和数据流闭环。
- Nova 会把 `SiLU(embed)` 计算一次并复用给 30 个 block。PyTorch 每个 block 的 `nn.Sequential(SiLU, Linear)` 语义等价，因为所有 block 共享同一个 `embed` 输入，但不共享 Linear 权重。

本地生成 PyTorch dump：

```bash
cd ../fuxi_py
mkdir -p ../fuxi_nova/dump/stage8_a/py_ref/latest
FUXI_NOVA_DUMP_ROOT=../fuxi_nova/dump/stage8_a/py_ref/latest \
FUXI_NOVA_DUMP=embed,adaln \
python3 main.py
```

bench 需要至少包含：

```text
rank000/020_embed_f32_Embed_1x1536.bin
rank000/*_blockXX_block_modulation_f32_BlockModulation_4x1536.bin
```

导出 30 层 AdaLN 权重：

```bash
cd ../fuxi_nova
python3 tools/export_attn_weights.py \
  --ckpt ../fuxi_py/model/fuxi.pt \
  --out-root . \
  --blocks 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 \
  --include block \
  --dtype both
```

说明：

- `--include block` 现在导出 `norm1/norm2`，也导出每层 `adaln.1.weight`、`adaln.1.weight.transposed` 和 `adaln.1.bias`。
- Stage 8-A 使用原始方向 `adaln_1_weight.bin`，即 PyTorch Linear 权重 `[6144,1536]`。
- `.transposed` 预留给后续 SME/统一 GEMM 路径，不是当前 portable bench 的热路径输入。

上传到目标机：

```bash
cd ../fuxi_nova
tools/upload_stage8_a_assets.sh
```

目标机推荐运行：

```bash
cd ~/shy/fuxi_nova
source kp.sourceme
scripts/run_stage8a.sh
```

等价手动命令：

```bash
FUXI_NOVA_ENABLE_SME=OFF scripts/compile.sh adaln_flow_bench

numactl --physcpubind=0-35 --localalloc \
  ./build-stage8-adaln/adaln_flow_bench \
  stage8a dump/stage8_a/py_ref/latest . 20 3 36 check
```

参数：

```text
adaln_flow_bench stage8a \
  [dump_root] [weight_root] [repeat] [warmup] [threads] [check]

check = check|perf
```

输出重点：

```text
stage8a_adaln_all_blocks       30 层 AdaLN modulation 平均 wall time
stage8a_silu_embed_once        单次 SiLU(embed) 时间
stage8a_adaln_linear_30blocks  30 个 Linear 的时间
stage8a_adaln_GFLOP/s          只按 Linear 计算的吞吐
stage8a_block_summary          每层 modulation vs PyTorch 的 compact correctness
stage8a_worst_bf16_vs_py       bf16 权重路径最差层详细误差
stage8a_worst_f32_vs_py        如果 weights_f32 存在，f32 权重路径最差层详细误差
```

解释：

- 如果 `f32_rmse/ref_std` 接近 0，而 `bf16_rmse/ref_std` 有小幅误差，说明权重方向和 SiLU 语义正确，差异主要来自 bf16 权重量化。
- 如果 f32 路径也明显错误，优先检查 checkpoint key、权重方向、bias 是否导出，以及 dump 的 `embed` 是否来自同一次 Python forward。
- Stage 8-A 成功后，Stage 7-A2 可以改为运行前加载 AdaLN 权重并在 C++ 内生成 `modulation[30]`，从而不再读取 `blockXX_block_modulation` dump。

### 12. Stage 8-B 30-block chain with Nova AdaLN modulation

Stage 8-B 复用 Stage 7-A2 的 30-block WindowMajor ping-pong hidden 链路，但把每层 modulation 的来源从 PyTorch dump 改为 Nova 端生成：

```text
PyTorch dump:
  block0 input
  blockXX output reference
  embed
  blockXX modulation reference only for diagnostics

Nova:
  read embed
  read decoder.layers.X.adaln.1.weight/bias
  compute modulation[30][4][1536]
  run 30 Swin blocks with generated modulation
```

设计目的：

- 验证 Stage 8-A 的 AdaLN 生成能安全接入完整 30-block 链式执行。
- 移除 block hot path 对 `blockXX_block_modulation` dump 的依赖；modulation reference 只用于 `stage8b_adaln_check` 诊断。
- 保持 Stage 7-A2 的 correctness/perf 口径不变，方便比较“PyTorch modulation dump”和“Nova AdaLN modulation”对 30-block 输出误差的影响。
- AdaLN 生成计入 `static_stage8b_generate_adaln_modulation`，属于 offline/static 成本，不计入 `stage7a_30block_chain_wall`。

PyTorch dump 推荐一次性生成：

```bash
cd ../fuxi_py
mkdir -p ../fuxi_nova/dump/stage8_a/py_ref/latest
FUXI_NOVA_DUMP_ROOT=../fuxi_nova/dump/stage8_a/py_ref/latest \
FUXI_NOVA_DUMP=embed,block \
python3 main.py
```

如果已经有 Stage 7-A 的 block dump 和 Stage 8-A 的 embed/adaln dump，二者来自同一次 Python forward 时也可以复用；否则建议重新用 `embed,block` 一次性生成，避免 reference 不一致。

权重导出：

```bash
cd ../fuxi_nova
python3 tools/export_attn_weights.py \
  --ckpt ../fuxi_py/model/fuxi.pt \
  --out-root . \
  --blocks 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 \
  --include attn ffn block \
  --dtype both
```

目标机推荐运行：

```bash
cd ~/shy/fuxi_nova
source kp.sourceme
scripts/run_stage8b.sh
```

等价手动命令：

```bash
scripts/compile.sh block_dump_flow_bench

numactl --physcpubind=0-35 --localalloc \
  ./build-stage5-block/block_dump_flow_bench \
  stage8b dump/stage8_a/py_ref/latest . 1 0 36 64 scalar check nova
```

也可以通过 Stage 7-A 脚本直接切换：

```bash
FUXI_NOVA_MODE=stage8b \
FUXI_NOVA_DUMP_ROOT=dump/stage8_a/py_ref/latest \
FUXI_NOVA_MODULATION=nova \
FUXI_NOVA_LOG_DIR=../logs_nova/stage8-b \
scripts/run_stage7a.sh
```

性能复现实验推荐使用 A/B 脚本，而不是跨 stage 日志直接比较：

```bash
cd ~/shy/fuxi_nova
source kp.sourceme
scripts/run_stage8b_repro.sh
```

默认行为：

```text
build once: scripts/compile.sh block_dump_flow_bench
runs:       3
order:      run1 nova -> run1 py -> run2 nova -> run2 py -> run3 nova -> run3 py
check:      perf
dump_root:  dump/stage7_a/py_ref/latest
log_dir:    ../logs_nova/stage8-b/repro_<timestamp>
```

可选参数：

```bash
FUXI_NOVA_REPRO_RUNS=5 \
FUXI_NOVA_DUMP_ROOT=dump/stage8_a/py_ref/latest \
scripts/run_stage8b_repro.sh
```

该脚本会生成：

```text
summary.txt
build.log
run1_nova.log
run1_py.log
...
```

`summary.txt` 会记录 git 状态、CMake/运行参数、NUMA 绑定、系统信息，并抽取每次运行的：

```text
stage7a_30block_chain_wall
stage7a_even/odd_avg_wall
stage7a_even/odd_avg_softmax
stage7a_slowest/fastest_block
checksum_stage7a_block29_output
```

判读规则：

- 若 `nova` 和 `py` 在同一脚本内都稳定约 `40s`，说明当前构建下 Stage 8-B 性能稳定，不能把旧 `58s` 当作 AdaLN 带来的优化空间。
- 若 `nova` 与 `py` 显著分离，才说明 modulation 来源影响了 30-block 性能或数值路径，需要进一步查 `softmax_arg_*` 分布。
- 若同一 modulation 多轮之间波动很大，优先怀疑目标机运行状态、CPU 频率、后台负载或 scalar `std::exp(double)` 状态，而不是代码优化本身。

参数：

```text
block_dump_flow_bench stage8b \
  [dump_root] [weight_root] [repeat] [warmup] [threads] [m_block] [post] [check] [modulation]

modulation = nova|adaln|py|dump
```

输出重点：

```text
modulation_source=nova_adaln
stage8b_adaln_check block=00/01/29
static_stage8b_generate_adaln_modulation
stage8b_adaln_worst_vs_py
stage7a_block_summary block=XX
stage7a_30block_chain_wall
stage7a_block29_vs_py
```

解释：

- `stage8b_adaln_check` 只检查生成出来的 modulation，不代表完整 block 输出。
- 完整输出正确性仍看 `stage7a_block_summary` 和 `stage7a_block29_vs_py`。
- 如果 Stage 8-B 相比 Stage 7-A2 误差几乎不变，说明 AdaLN bf16 权重量化误差不会显著放大到 30-block 输出。
- 如果误差明显上升，先用 `FUXI_NOVA_MODULATION=py` 在同一个 dump/weight 目录下跑一次，隔离是 AdaLN 生成误差还是其他输入/权重差异。

`memory_bench.log` 说明 1p 下 DDR/HBM 带宽都是正常的，因此当前 Stage 3.4 的主线判断应更新：

- `qkv_pack3_bf16_layout` 在 DDR 下约 `12.5ms`，在 HBM 下约 `4.9ms`，说明纯 layout copy 可以很快。
- Stage 3.4-A/B 当前 `155~190ms` 的异常不是内存硬件带宽上限造成的。
- 更可能的原因包括：QKV flow 内 buffer 初始化/first-touch 与 memory bench 不一致、RoPE 标量 bf16/f32 转换成本、postprocess scratch 额外读写、线程调度/barrier 方式、以及不同 build 目录或 CMake 选项导致的代码生成差异。
- 当前 `qkv_flow_bench` 已加入 `pack_only`、`pack_only_parallel_first_touch`、`rope_only` 和自动 `build_config` 输出。后续应使用同一 build 目录和同一 `numactl` policy 与 `memory_bandwidth_bench` 对照。

对 16p 的影响：

- DDR per die 约 `180GB/s`，每个 die 有 4 个 NUMA。16p 时每个 die 上 4 个进程会共享 DDR 带宽，DDR memory-bound 段的 per-process 有效带宽可能从 1p 的 `120GB/s` 级别下降到几十 GB/s。
- HBM 是每 NUMA 独享约 `283GB/s`，在 16p 下更有价值，尤其适合放 activation/workspace 的高频读写段。
- 但每 NUMA HBM 只有 `4GB`，不适合把所有完整 `S/P [640,640]`、QKV 中间态和长期权重都粗暴放进去。第一版应继续把 HBM 作为 ablation 和 hot workspace 策略，而不是默认全局内存层。

### 13. Stage 8-C1 final AdaLN + h0 residual

Stage 8-C1 是 Stage 8-B 后的轻量独立验证，不运行 30 个 Swin block，只验证 Transformer 末尾：

```text
block29_output [80000,1536] TokenMajor
embed          [1,1536]
h0             [80000,1536] TokenMajor
  -> final AdaLN:
       SiLU(embed)
       Linear 1536 -> 3072
       split scale/shift
       LayerNorm(block29_output) with PyTorch unbiased variance, divide by 1535
       normalized * (1 + scale) + shift
  -> add h0
  -> final_h [80000,1536] TokenMajor
```

layout 边界：

- Stage 8-C1 全程使用 TokenMajor。这和 PyTorch `Transformer.forward` 末尾一致，也符合当前策略：卷积/反卷积天然输出/输入 TokenMajor，`h0` 和 `const_embed` 也先保留 TokenMajor。
- WindowMajor 到 TokenMajor 的转换放在 Stage 8-C2 或 full backbone 边界处理，不放入 C1。
- 后续可以研究通过卷积/反卷积权重重排直接生产/消费 WindowMajor，但这不是当前阶段目标。

PyTorch dump：

```bash
cd ../fuxi_py
mkdir -p ../fuxi_nova/dump/stage8_c/py_ref/latest
FUXI_NOVA_DUMP_ROOT=../fuxi_nova/dump/stage8_c/py_ref/latest \
FUXI_NOVA_DUMP=stage8c1 \
python3 main.py
```

该 selector 会输出：

```text
020_embed_f32_Embed_1x1536.bin
030_h0_f32_HiddenTokenMajor_80000x1536.bin
492_block29_block_output_f32_BlockTokenMajor_80000x1536.bin
500_final_h_f32_HiddenTokenMajor_80000x1536.bin
```

权重导出需要包含 `final`：

```bash
cd ../fuxi_nova
python3 tools/export_attn_weights.py \
  --ckpt ../fuxi_py/model/fuxi.pt \
  --out-root . \
  --blocks 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 \
  --include attn ffn block final \
  --dtype both
```

新增 final AdaLN 权重文件：

```text
weights/decoder_norm_layer_scale_shift_1_weight.bin
weights/decoder_norm_layer_scale_shift_1_bias.bin
weights_f32/decoder_norm_layer_scale_shift_1_weight.bin
weights_f32/decoder_norm_layer_scale_shift_1_bias.bin
```

最小上传：

```bash
cd ../fuxi_nova
tools/upload_stage8_c1_assets.sh
```

重复运行该脚本时，dump 文件会刷新上传；权重文件默认使用 `rsync --ignore-existing`，远端已存在的权重不会重新上传。如果本地重新导出了权重，需要强制覆盖远端权重：

```bash
FUXI_NOVA_FORCE_WEIGHT_UPLOAD=1 tools/upload_stage8_c1_assets.sh
```

该脚本只上传 Stage 8-C1 需要的最小资产：

```text
dump/stage8_c/py_ref/latest[/rank000]/manifest.json
020_embed_f32_Embed_1x1536.bin
030_h0_f32_HiddenTokenMajor_80000x1536.bin
492_block29_block_output_f32_BlockTokenMajor_80000x1536.bin
500_final_h_f32_HiddenTokenMajor_80000x1536.bin
对应 *.meta.json，如果存在
weights/decoder_norm_layer_scale_shift_1_{weight,bias}.bin
weights_f32/decoder_norm_layer_scale_shift_1_{weight,bias}.bin
```

不要用 `tools/upload_stage7_a_assets.sh` 或 `tools/upload_stage8_a_assets.sh` 上传 C1 数据；那两个脚本是全量同步，会反复上传每个 block 的输入/输出。只有需要 30-block chain 逐层对拍时才应该使用全量脚本。

目标机运行：

```bash
cd ~/shy/fuxi_nova
source kp.sourceme
scripts/run_stage8c1.sh
```

等价命令：

```bash
FUXI_NOVA_ENABLE_SME=OFF scripts/compile.sh adaln_flow_bench
numactl --physcpubind=0-35 --localalloc \
  ./build-stage8-adaln/adaln_flow_bench \
  stage8c1 dump/stage8_c/py_ref/latest . 10 2 36 check
```

输出重点：

```text
stage8c1_final_adaln_residual_bf16
stage8c1_final_h_bf16_vs_py
stage8c1_final_h_f32_vs_py
stage8c1_bf16_vs_f32
stage8c1_final_mod_bf16_vs_f32
```

判读：

- `stage8c1_final_h_f32_vs_py` 应接近 0；若不接近，优先查 LayerNorm 方差除数、final AdaLN 权重方向、h0 dump 是否正确。
- `stage8c1_final_h_bf16_vs_py` 反映生产 bf16 权重量化误差。
- C1 通过后，Stage 8-C2 应把 Stage 8-B 的 WindowMajor block29 output 转回 TokenMajor，再接同一 final AdaLN residual。

### 14. Stage 8-D 30-block chain + final AdaLN + h0 residual

Stage 8-D 把 Stage 8-B 的 30-block WindowMajor backbone 和 Stage 8-C1 的 final AdaLN residual 接成一个完整 Transformer hidden 闭环：

```text
PyTorch block0 input [80000,1536] TokenMajor
  -> offline TokenMajor -> WindowMajor adapter, not counted
Nova WindowMajor block0..block29 with Nova-generated block AdaLN
  -> WindowMajor -> TokenMajor final boundary conversion
  -> final AdaLN:
       SiLU(embed)
       Linear 1536 -> 3072
       LayerNorm(block29_output) with K-1 variance
       affine
  -> + h0 residual
  -> final_h [80000,1536] TokenMajor
  -> compare PyTorch final_h
```

精度口径：

- Stage 8-D 默认使用 FuxiCpp-like bf16 production 口径。
- final LayerNorm 使用 fp32/double 统计 mean/variance，但 norm 输出写回 bf16。
- final AdaLN affine 和 `+ h0` residual 都按 bf16 storage 写回，贴近 FuxiCpp `precision=bf16` 行为。
- Stage 8-C1 中的 f32 final AdaLN 仍作为调试/ablation 参考，不是 Stage 8-D 默认路径。

PyTorch 最小 dump：

```bash
cd ../fuxi_py
mkdir -p ../fuxi_nova/dump/stage8_d/py_ref/latest
FUXI_NOVA_DUMP_ROOT=../fuxi_nova/dump/stage8_d/py_ref/latest \
FUXI_NOVA_DUMP=stage8d \
python3 main.py
```

该 selector 只输出 Stage 8-D 必要边界，不导出 30 个 block 的逐层输出：

```text
020_embed_f32_Embed_1x1536.bin
030_h0_f32_HiddenTokenMajor_80000x1536.bin
200_block00_block_input_f32_BlockTokenMajor_80000x1536.bin
500_final_h_f32_HiddenTokenMajor_80000x1536.bin
```

权重导出：

```bash
cd ../fuxi_nova
python3 tools/export_attn_weights.py \
  --ckpt ../fuxi_py/model/fuxi.pt \
  --out-root . \
  --blocks 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 \
  --include attn ffn block final \
  --dtype both
```

最小上传：

```bash
cd ../fuxi_nova
tools/upload_stage8_d_assets.sh
```

重复运行该脚本时，dump 文件会刷新上传；权重文件默认使用 `rsync --ignore-existing`，远端已存在的权重不会重新上传。因此日常更新 dump 时不会反复传 30 个 block 的全部权重。

默认只上传 bf16 热路径权重。如果需要同步 f32 权重用于后续诊断：

```bash
FUXI_NOVA_UPLOAD_F32_WEIGHTS=1 tools/upload_stage8_d_assets.sh
```

如果本地重新导出了权重，需要强制覆盖远端权重：

```bash
FUXI_NOVA_FORCE_WEIGHT_UPLOAD=1 tools/upload_stage8_d_assets.sh
```

目标机运行：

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

输出重点：

```text
stage7a_30block_chain_wall
stage8d_window_to_token_final
stage8d_final_silu_embed
stage8d_final_modulation
stage8d_final_layernorm_affine_residual
stage8d_final_adaln_residual_total
stage8d_backbone_plus_final_wall
stage8d_final_h_vs_py
```

判读：

- `stage8d_final_h_vs_py` 是 Stage 8-D 的主正确性指标。
- Stage 8-D 不读取 per-block reference，因此 `stage7a_block_summary` 中的误差字段在该模式下为 `NA`。
- 如果 final_h 误差相对 Stage 8-B block29 输出明显增大，优先区分两个来源：`WindowMajor -> TokenMajor` 边界转换是否正确，final AdaLN strict-bf16 口径是否过于接近 FuxiCpp 而偏离 PyTorch。

### 15. Stage 9 conv/deconv GEMM-based bench

Stage 9 目标是把 Transformer 前后的 patch embed、const embed、final deconv 接入 Nova。第一版使用与 FuxiCpp 一致的 GEMM-based conv/deconv，而不是先做 default/direct conv。

#### 15.1 Python dump 与权重导出

Stage 9-A dump 只需要 patch/const embed 的输入和 reference 输出：

```bash
cd fuxi_py
mkdir -p ../fuxi_nova/dump/stage9_a/py_ref/latest
FUXI_NOVA_DUMP_ROOT=../fuxi_nova/dump/stage9_a/py_ref/latest \
FUXI_NOVA_DUMP=stage9a \
python3 main.py
```

Stage 9-B dump 只需要 final hidden 和 pred layer 输出 reference：

```bash
cd fuxi_py
mkdir -p ../fuxi_nova/dump/stage9_b/py_ref/latest
FUXI_NOVA_DUMP_ROOT=../fuxi_nova/dump/stage9_b/py_ref/latest \
FUXI_NOVA_DUMP=stage9b \
python3 main.py
```

当前 Python dump selector 只控制写出的文件，不会提前终止模型 forward；因此 Stage 9-A/9-B 都会跑完整 PyTorch 流程。默认输入路径仍由 `fuxi_py/main.py` 控制：

```text
fuxi_py/model/fuxi.pt
fuxi_py/model/{mean,std,const,channel_mask}.nc
fuxi_py/data/fp32_input.bin
fuxi_py/data/fp32_forcing.bin
```

对应权重导出：

```bash
cd fuxi_nova
python3 tools/export_attn_weights.py \
  --ckpt ../fuxi_py/model/fuxi.pt \
  --out-root . \
  --blocks 0 \
  --include embed deconv \
  --dtype both
```

其中 Stage 9-A 使用 bf16 Conv2d 权重/偏置和 f32 LayerNorm weight；Stage 9-B 使用 bf16 SmoothDeconv 权重/偏置。

#### 15.2 Stage 9-A patch/const embed

```text
input_reset [1,1,85,1801,3600]
const       [1,6,1801,3600]

patch_im2col[token, ic, kh, kw] = input_reset[ic, token_h*9+kh, token_w*9+kw]
patch_im2col shape = [80000, 85*9*9] = [80000,6885]
patch_im2col K pad to 6886 for SME bf16 2-way accumulation

h0_gemm = patch_im2col[80000,6886] x W_patch_packed[6886,1536]
h0_mid  = bf16(h0_gemm + bias_patch)
h0      = LayerNorm_unbiased_var(h0_mid, norm_weight_patch)

const_im2col shape = [80000, 6*9*9] = [80000,486]
const_embed  = LayerNorm_unbiased_var(SME_GEMM(const_im2col, W_const) + bias_const)
h_start      = bf16(h0 + const_embed)
```

边界语义：

- Patch Conv2d 是 PyTorch/FuxiCpp 的 `kernel=9,stride=9,padding=0`。
- `H=1801` 时输出高为 `floor((1801-9)/9)+1=200`，最后一行原始纬度像素不会被 patch embed 覆盖；这是原模型语义，不是 Nova 的额外裁剪。
- 输出直接是 TokenMajor `[80000,1536]`，符合 Stage 8-D hidden 主干入口。

目标机运行：

```bash
cd ~/shy/fuxi_nova
scripts/run_stage9a.sh
```

等价裸命令：

```bash
numactl --physcpubind=0-35 --localalloc \
  ./build-stage9-conv/conv_deconv_flow_bench \
  stage9a dump/stage9_a/py_ref/latest . 1 0 36 64
```

上传最小资产：

```bash
cd fuxi_nova
tools/upload_stage9_a_assets.sh
```

#### 15.3 Stage 9-B deconv head

```text
final_h [80000,1536] TokenMajor

upper_cols = SME_GEMM(final_h, W_upper) -> [80000,65*12*12]
lower_cols = SME_GEMM(final_h, W_lower) -> [80000,20*12*12]

for token=(ih,iw), channel=oc, kernel=(kh,kw):
    oh = ih * 9 - 1 + kh
    ow = iw * 9 - 1 + kw
    if 0 <= oh < 1801 and 0 <= ow < 3600:
        output[channel_offset + oc, oh, ow] += cols[token, oc, kh, kw]

每个输出 channel scatter 前先填充对应 deconv bias。
upper 输出 channel [0,65)，lower 输出 channel [65,85)。
```

边界语义：

- SmoothDeconv 对齐 PyTorch `ConvTranspose2d(kernel=12,stride=9,padding=1,output_padding=1)`。
- PyTorch 原始输出尺寸为 `1802x3602`，随后在 `SmoothDeconv.forward(input_size=1801x3600)` 中裁剪到 `:1801,:3600`。
- Nova scatter 通过 `oh/ow` bounds 直接落到最终 `1801x3600`，等价于先生成大输出再 crop，但避免物化 `1802x3602`。
- deconv 权重使用 PyTorch ConvTranspose2d 原始 shape `[in_channels,out_channels,12,12]`，pack 成 SME GEMM 需要的 `[1536, out_channels*12*12]` 逻辑列。

目标机运行：

```bash
cd ~/shy/fuxi_nova
scripts/run_stage9b.sh
```

等价裸命令：

```bash
numactl --physcpubind=0-35 --localalloc \
  ./build-stage9-conv/conv_deconv_flow_bench \
  stage9b dump/stage9_b/py_ref/latest . 1 0 36 64
```

上传最小资产：

```bash
cd fuxi_nova
tools/upload_stage9_b_assets.sh
```

#### 15.4 Stage 9-C fused deconv head

Stage 9-C 验证把 Stage 9-B 的 upper/lower SmoothDeconv 合并为一次 GEMM 是否更合理。它复用 Stage 9-B dump 和现有 upper/lower 权重文件，不需要重新生成 Python dump 或新增权重资产。

逻辑等价关系：

```text
W_upper [1536,65,12,12]
W_lower [1536,20,12,12]
b_upper [65]
b_lower [20]

W_fused = concat(W_upper, W_lower, dim=out_channel) -> [1536,85,12,12]
b_fused = concat(b_upper, b_lower)                  -> [85]

final_h [80000,1536] x W_fused_packed [1536,85*12*12]
  -> fused_cols [80000,85*12*12]
  -> same col2im scatter as Stage 9-B
```

这样不会改变数学语义，因为 upper/lower channel 之间没有交叉累加。预期收益来自：

- 同一个 `final_h` tile 只需要被 SME scratch-pack 一次，而不是 upper/lower 各 pack 一次。
- GEMM 调度从两次 kernel 调用变成一次，减少调度和同步开销。
- scatter 仍然需要写完整 `[85,1801,3600]`，因此如果 Stage 9-B 主要受 scatter/DDR 写入限制，Stage 9-C 总收益会被压低。

目标机运行：

```bash
cd ~/shy/fuxi_nova
scripts/run_stage9c.sh
```

等价裸命令：

```bash
numactl --physcpubind=0-35 --localalloc \
  ./build-stage9-conv/conv_deconv_flow_bench \
  stage9c dump/stage9_b/py_ref/latest . 1 0 36 64
```

上传最小资产：

```bash
cd fuxi_nova
tools/upload_stage9_c_assets.sh
```

`upload_stage9_c_assets.sh` 只是显式 wrapper，实际调用 `upload_stage9_b_assets.sh`，因为两者资产完全相同。

#### 15.5 第一版 GEMM-based 的边界和后续方向

- 这与 FuxiCpp 当前实现一致：Conv2d 是 im2col + GEMM，SmoothDeconv 是 GEMM + col2im/scatter。
- GEMM-based 路径更容易复用已有 SME GEMM、packing、bf16 权重导出和性能统计体系。
- patch/deconv 每次推理只发生一次，不应在 full path 正确性闭环之前投入大量时间写复杂 direct conv。
- default/direct conv 对论文主线价值较低，且 direct deconv 的边界 scatter/crop 更容易出错。
- Stage 9-A 当前物化完整 im2col，后续可做 fused im2col+SME A packing，避免 `[80000,6886]` 的大中间矩阵。
- Stage 9-B 当前物化 upper/lower GEMM columns，后续可做 GEMM tile 后立即 scatter，减少 `upper_gemm/lower_gemm` 的大 workspace。
- output 很大，deconv 的 workspace 和最终输出更可能受 DDR 带宽影响；HBM 不适合长期放完整 output，但可作为 deconv workspace ablation。

### 16. Stage 10-A decoder core full-flow bench

Stage 10-A 第一次把 decoder core 的已验证模块串成端到端生产式链路：

```text
normalized/reset decoder input [1,1,85,1801,3600]
const [1,6,1801,3600]
  -> Stage9-A GEMM-based patch_embed + const_embed
  -> Nova dynamic timestep embed: hour/doy/step -> embed [1,1536]
  -> Nova block AdaLN modulation generation
  -> h_start [80000,1536] TokenMajor
  -> TokenMajor -> WindowMajor
  -> Stage8-D 30-block Nova WindowMajor Swin backbone
  -> WindowMajor -> TokenMajor
  -> final AdaLN + h0 residual
  -> Stage9-B split upper/lower GEMM-based SmoothDeconv
  -> pred_output [1,85,1801,3600]
```

边界：

- Stage 10-A 是 decoder core，不包含外层 70/85 channel glue、forcing 拼接、sst 修正、unnormalize、restore output 或文件格式转换。
- Stage 10-B 再接这些外层逐元素/拷贝逻辑。
- Stage 10-A 仍是 bench 大文件实现，目的是快速验证端到端正确性、误差传播和分段耗时；成功后再抽 production 架构。

#### 16.1 资产复用

Stage 10-A 默认不要求重新生成 `.bin`，复用已有资产：

```text
dump/stage9_a/py_ref/latest:
  001_decoder_input_reset_f32_InputNTCHW_1x1x85x1801x3600.bin
  002_const_f32_ConstNCHW_1x6x1801x3600.bin
  030_h0_f32_HiddenTokenMajor_80000x1536.bin
  040_h_start_f32_HiddenTokenMajor_80000x1536.bin

dump/stage9_b/py_ref/latest:
  500_final_h_f32_HiddenTokenMajor_80000x1536.bin
  600_pred_output_f32_OutputNCHW_1x85x1801x3600.bin

dump/stage8_d/py_ref/latest:
  020_embed_f32_Embed_1x1536.bin  # dynamic embed correctness reference or dump fallback

weights/ and weights_f32/:
  patch/const embed weights
  step/hour/doy TimestepEmbed weights
  block attention/FFN/AdaLN/final AdaLN weights
  upper/lower deconv weights
```

注意：这些 dump 必须来自同一个 checkpoint 和同一份输入/时间条件。Stage 10-A 默认不再消费 PyTorch `embed` 作为生产输入，而是在 C++ 中从 `hour/doy/step` 动态生成；PyTorch `embed` dump 只用于 `stage10a_dynamic_embed_vs_py` 检查或 `FUXI_NOVA_EMBED_SOURCE=dump` fallback。

若本地或目标机缺少 timestep embed 权重，重新导出：

```bash
cd fuxi_nova
python3 tools/export_attn_weights.py \
  --ckpt ../fuxi_py/model/fuxi.pt \
  --out-root . \
  --blocks $(seq 0 29) \
  --dtype both \
  --include embed
```

#### 16.2 运行方式

目标机运行：

```bash
cd ~/shy/fuxi_nova
scripts/run_stage10a.sh
```

等价裸命令：

```bash
numactl --physcpubind=0-35 --localalloc \
  ./build-stage10-decoder/decoder_full_flow_bench \
  stage10a \
  dump/stage9_a/py_ref/latest \
  dump/stage9_b/py_ref/latest \
  dump/stage8_d/py_ref/latest \
  . 1 0 36 64 scalar check dynamic 0.0 0.7013698630136986 0.0
```

如果目标机已有 Stage9-A、Stage9-B、Stage8-D 和权重资产，不需要上传。显式检查/上传入口：

```bash
tools/upload_stage10_a_assets.sh
```

该脚本默认只打印所需远端路径，不上传。若目标机缺少复用资产，可设置：

```bash
FUXI_NOVA_UPLOAD_REUSED_ASSETS=1 tools/upload_stage10_a_assets.sh
```

若目标机只缺动态 timestep 权重，可只上传这一小组权重：

```bash
FUXI_NOVA_UPLOAD_TIMESTEP_WEIGHTS=1 tools/upload_stage10_a_assets.sh
```

#### 16.3 主要输出

Stage 10-A 输出下列关键 timing：

```text
stage10a_patch_embed_total
stage10a_const_embed_total
stage10a_timestep_embed_total
stage10a_block_adaln_modulation_total
stage10a_h0_plus_const
stage10a_initial_token_to_window
stage10a_30block_chain_wall
stage10a_final_window_to_token
stage10a_final_adaln_residual_total
stage10a_deconv_upper_total
stage10a_deconv_lower_total
stage10a_deconv_total
stage10a_decoder_core_full_wall
```

正确性检查：

```text
stage10a_h0_vs_py
stage10a_h_start_vs_py
stage10a_dynamic_embed_vs_py
stage10a_final_h_vs_py
stage10a_pred_output_workspace_f32_vs_py
stage10a_pred_output_bf16_vs_py
```

判读：

- `h0/h_start` 对齐说明 Stage9-A conv embed 接入无误。
- `stage10a_dynamic_embed_vs_py` 对齐说明 Nova 的 `hour/doy/step -> TimestepEmbed` 动态路径正确。
- `final_h` 对齐说明 Stage10-A 的 h_start、WindowMajor backbone、final AdaLN 与 Stage8-D/Stage9-B reference 一致。
- `pred_output` 对齐说明 deconv 接入后端到端 decoder core 闭环健康。
- 如果 `h_start` 正确但 `final_h` 错，优先检查 timestep 参数、TimestepEmbed 权重、block AdaLN 权重和 dump 是否来自同一组输入/时间条件。
- 如果 `final_h` 正确但 `pred_output` 错，优先检查 deconv 权重布局、upper/lower channel offset 和 crop 边界。

#### 16.4 Stage 10-B original outer wrapper

Stage 10-B 验证原始 Python 外层包装语义，不重复运行 decoder core：

```text
DIDA raw input [1,70,1801,3600] + forcing [2,1801,3600]
  -> generate_input: DIDA70 -> Fuxi85, q*1e3, forcing(sst/tcw), ws10m
  -> normalize/reset_input
  -> compare Stage9-A decoder_input_reset

Stage9-B pred_output [1,85,1801,3600]
  -> sst fix
  -> unnormalize
  -> degenerate_output: Fuxi85 -> DIDA70, q/1e3
  -> compare Stage10-B PyTorch final DIDA output
```

设计边界：

- Stage 10-B 是 outer-wrapper bench。decoder core 的性能与精度由 Stage 10-A 覆盖。
- 这样拆分能避免每次只研究通道包装时重复跑 42s decoder core。
- Stage 10-C 若做静态通道重排消拷贝，应以 Stage 10-B 作为原始语义 baseline。

先在本地生成 PyTorch final DIDA reference：

```bash
cd fuxi_nova
scripts/generate_stage10b_py_dump.sh
```

该脚本默认使用：

```text
../fuxi_py/data/fp32_input.bin
../fuxi_py/data/fp32_forcing.bin
../fuxi_py/model/fuxi.pt
```

并写出：

```text
dump/stage10_b/py_ref/latest/rank000/700_dida_output_f32_DidaNCHW_1x70x1801x3600.bin
```

导出/上传最小资产：

```bash
cd fuxi_nova
tools/upload_stage10_b_assets.sh
```

该脚本会：

- 调用 `tools/export_model_buffers.py`，从 `../fuxi_py/model/{mean,std,const,channel_mask}.nc` 导出 `model_buffers/`。
- 上传 `data/fp32_input.bin`、`data/fp32_forcing.bin`、`model_buffers/` 和 Stage10-B final dump。
- 默认使用 `rsync --ignore-existing` 避免反复上传大文件。如果 checkpoint/input 变了，设置 `FUXI_NOVA_FORCE_STATIC_UPLOAD=1` 或 `FUXI_NOVA_FORCE_DUMP_UPLOAD=1`。
- 默认不上传 Stage9-A/Stage9-B 复用资产；若目标机缺少，设置 `FUXI_NOVA_UPLOAD_STAGE9=1`。

目标机运行：

```bash
cd ~/shy/fuxi_nova
scripts/run_stage10b.sh
```

等价裸命令：

```bash
numactl --physcpubind=0-35 --localalloc \
  ./build-stage10-decoder/decoder_full_flow_bench \
  stage10b \
  data/fp32_input.bin \
  data/fp32_forcing.bin \
  model_buffers \
  dump/stage9_a/py_ref/latest \
  dump/stage9_b/py_ref/latest \
  dump/stage10_b/py_ref/latest \
  1 0 36 check fix
```

设置 `FUXI_NOVA_SST_MODE=skip` 可跳过 `output[68]=sst` 写回，用于验证后续去掉 Fuxi85 输出通道时的 no-SST-writeback 路径。

主要输出：

```text
stage10b_generate_input_70_to_85
stage10b_normalize
stage10b_reset_input
stage10b_input_wrapper_total
stage10b_pred_output_boundary_copy
stage10b_sst_fix
stage10b_unnormalize
stage10b_degenerate_output_85_to_70
stage10b_output_wrapper_total
stage10b_outer_wrapper_wall
```

正确性：

```text
stage10b_decoder_input_reset_vs_stage9a_py
stage10b_dida_output_vs_py
```

判读：

- `decoder_input_reset_vs_stage9a_py` 对齐，说明 `generate_input + normalize + reset_input` 语义正确。
- `dida_output_vs_py` 对齐，说明 `sst fix + unnormalize + degenerate_output` 语义正确。
- 如果输入 wrapper 正确但最终 DIDA 错，优先检查 `sst` 修正 index、`q` 通道 `/1e3` 和 Stage9-B/Stage10-B dump 是否来自同一次 PyTorch 运行。
- 当前单步 DIDA70 输出不包含 `sst`，因此 `FUXI_NOVA_SST_MODE=skip` 理论上应与 `fix` 得到相同 DIDA 输出。这个模式只适用于当前单步包装验证；如果未来单次调用内做多步 rollout，需要重新定义下一步输入的 `sst` 来源。

`stage10b_pred_output_boundary_copy` 是 Stage 10-B bench 的边界计时项：它把 Stage9-B 的 `pred_output` reference 拷贝到可修改 workspace，再执行 `sst fix -> unnormalize -> degenerate_output`。它不是最终 Stage10-A/C 生产路径中的真实算子，而是为了让 Stage10-B 的 wrapper wall time 能和各子项对齐，避免隐藏一次大张量拷贝。

#### 16.5 Stage 10-C DIDA-direct full flow

Stage 10-C 把 Stage10-A decoder core 和 Stage10-B 外层输入/输出语义合成一条单步端到端路径，同时移除显式 Fuxi85 输入/输出大张量：

```text
raw DIDA70 [1,70,1801,3600] + forcing [2,1801,3600]
  -> direct normalized/reset patch im2col
     按 Fuxi85 逻辑通道即时读取 DIDA/forcing/ws10m/zeroid/mask
     但不物化 [85,1801,3600] input buffer
  -> patch_embed + const_embed
  -> dynamic timestep embed + 30 block AdaLN modulation
  -> TokenMajor -> WindowMajor
  -> 30 Swin blocks
  -> WindowMajor -> TokenMajor
  -> final AdaLN + h0 residual
  -> selected upper/lower deconv channels
  -> direct DIDA70 unnormalize/q-scale output
```

关键语义：

- 输入侧仍使用原始 Fuxi85 channel 顺序的 patch weights，但不再先做 `DIDA70 -> Fuxi85` 全量拷贝。每个 patch im2col 元素按 Fuxi channel index 即时生成：DIDA 通道读取、q `*1e3`、forcing 写入 `sst/tcw`、`ws10m=sqrt(u10m^2+v10m^2)`、`tp log1p/clamp`、normalize、channel mask、zeroid reset。
- 输出侧不再生成完整 Fuxi85 `pred_output`。upper deconv 只生成 Fuxi channel `0..64`，lower deconv 只生成 local channel `{0,1,2,6,7}`，分别覆盖 DIDA70 的全部通道。
- 输出侧不做 `output[68]=sst`。当前单步最终输出是 DIDA70，没有 `sst` channel；`sst` 只需要在进入模型时来自 forcing。若未来单次调用内做多步 rollout，需要重新定义下一步输入的 `sst` 来源。
- Stage10-C 仍保留原始 conv/deconv weights，不做离线权重重排。这是为了先验证消除大张量 layout glue 的语义；后续 production 可以把权重重排静态化。

通道覆盖：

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

Fuxi85 比 DIDA70 多出的 15 个逻辑通道：

```text
sst     forcing_data[0]
ws10m   sqrt(u10m^2 + v10m^2)
ws100m  reset_input zeroid -> 0
u100m   reset_input zeroid -> 0
v100m   reset_input zeroid -> 0
lcc     reset_input zeroid -> 0
mcc     reset_input zeroid -> 0
hcc     reset_input zeroid -> 0
tcc     reset_input zeroid -> 0
ssr     reset_input zeroid -> 0
ssrd    reset_input zeroid -> 0
fdir    reset_input zeroid -> 0
ttr     reset_input zeroid -> 0
tcw     forcing_data[1]
tp      reset_input zeroid -> 0，仍保留 log/exp 规则用于原始语义兼容
```

运行：

```bash
cd ~/shy/fuxi_nova
scripts/run_stage10c.sh
```

等价裸命令：

```bash
numactl --physcpubind=0-35 --localalloc \
  ./build-stage10-decoder/decoder_full_flow_bench \
  stage10c \
  data/fp32_input.bin \
  data/fp32_forcing.bin \
  model_buffers \
  dump/stage9_a/py_ref/latest \
  dump/stage9_b/py_ref/latest \
  dump/stage10_b/py_ref/latest \
  dump/stage8_d/py_ref/latest \
  . 1 0 36 64 scalar check \
  0.0 0.7013698630136986 0.0 none
```

资产入口：

```bash
tools/upload_stage10_c_assets.sh
```

该脚本默认只打印 Stage10-C 所需远端资产，避免重复上传大文件。若目标机缺少复用资产：

```bash
FUXI_NOVA_UPLOAD_REUSED_ASSETS=1 tools/upload_stage10_c_assets.sh
```

主要输出：

```text
stage10c_patch_direct_embed_total
stage10c_const_embed_total
stage10c_timestep_embed_total
stage10c_block_adaln_modulation_total
stage10c_30block_chain_wall
stage10c_final_adaln_residual_total
stage10c_deconv_upper_dida_total
stage10c_deconv_lower_dida_total
stage10c_deconv_dida_total
stage10c_dida_direct_full_wall
```

若需要把最终 DIDA70 输出用于热力图，设置：

```bash
FUXI_NOVA_DUMP_DIDA_OUTPUT=dump/stage10_c/nova_dida_output_f32_DidaNCHW_1x70x1801x3600.bin \
scripts/run_stage10c.sh
```

输出文件格式：

```text
dtype  = float32
layout = DidaNCHW
shape  = [1,70,1801,3600]
order  = channel-major contiguous: (((n * 70 + c) * 1801 + h) * 3600 + w)
```

同时会写出同名 `.meta.json`。dump 写文件不计入 `stage10c_dida_direct_full_wall`；文件约 1.69GiB，建议只在需要画图时打开。

正确性：

```text
stage10c_dynamic_embed_vs_py
stage10c_h0_vs_py
stage10c_h_start_vs_py
stage10c_final_h_vs_py
stage10c_dida_output_vs_py
```

判读：

- `h0/h_start` 对齐说明 DIDA-direct 输入侧 patch im2col 与原始 `generate_input + normalize + reset_input + patch_embed` 语义一致。
- `final_h` 对齐说明 30 block backbone 和 final AdaLN 没被输入侧改动破坏。
- `dida_output` 对齐说明 selected deconv + direct unnormalize + q `/1e3` 能替代原始 `pred_output[85] -> sst fix -> unnormalize -> degenerate_output`。
- 如果 `h0` 错，优先检查 DIDA/Fuxi channel 映射、q `*1e3`、forcing 顺序、`ws10m` 派生、mask 和 zeroid。
- 如果 `final_h` 正确但 `dida_output` 错，优先检查 lower selected channel `{0,1,2,6,7}` 到 DIDA `{3,2,4,0,1}` 的映射，以及 q 通道 `/1e3`。
