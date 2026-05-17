# FuxiNova 更新日志

本文档记录 FuxiNova 新实现的设计、文档和代码变更。后续每次修改 FuxiNova 的设计假设、数据流、layout、memory plan、kernel 行为、benchmark 或验证标准，都应该在这里追加记录。

## 记录规则

- 按时间倒序记录。
- 每条记录写清楚修改范围、关键决策和影响。
- 文档变更、代码变更、benchmark 结果和验证结论都可以记录。
- 用户在仓库中的无关操作不需要记录，例如删除 `README.md`。
- 如果某次变更会影响论文叙述，应在记录中明确写出它的设计意义。

## 2026-05-17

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
