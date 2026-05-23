# Phase 6C：Blocked FFN 原型

## 背景

当前 FFN 主路径是 M-only tiling：

```text
X[M,1536] -> W1/W3 GEMM -> Gate[M,4096] -> W2 GEMM -> Y[M,1536]
```

Phase 6A 后 `sve_fexpa` 已经把 gate 本身压到较低耗时，新的问题是 FFN 中间 `Gate[M,4096]` 和 W2 GEMM 的活跃集仍然偏大。Phase 6C 研究二维分块：

```text
Y = sum_j (silu(X @ W1_j) * (X @ W3_j)) @ W2_j
```

其中 `j` 是 FFN hidden 维度的 block。

## 关于 FP32 Accumulation

W2 的 K 维被拆开后，不能把每个 partial GEMM 先写成 BF16 再相加。正确口径必须是：

```text
C_accum_fp32 += Gate_j @ W2_j
Y_bf16 = bf16(C_accum_fp32)
```

这件事可以在 SME/SVE 层完成：SME 的 `svmopa_za32_bf16_m` 本来就把 BF16 外积累加到 FP32 ZA；从 ZA 读出时保留 `svfloat32_t`，再用 SVE `svld1_f32/svadd_f32_m/svst1_f32` 累加到 `float* C_accum`。Nova 之前 Patch GEMM K-blocking 已经使用过这个模式。

Phase 6C-A 新增的 SME kernel 边界：

```text
gemm_4za_scratch_packed_b_strided_range()
gemm_4za_scratch_packed_b_accum_f32_range()
```

第一个用于从完整 packed B 中按列切出 W1/W3 的 FFN-hidden block；第二个用于 W2 partial GEMM 累加到 FP32 C accumulator。

这里需要区分两个概念：

- W2 的 partial result 必须 FP32 累加，这一部分可以完全用 SME/SVE 完成，不需要 BF16 partial output。
- W2 的输入 `Gate = silu(W1) * W3` 如果仍然使用 BF16 SME MOPA，则最终仍要转换成 BF16 操作数。可以优化的是不再把 Gate 先写成普通 row-major 再做 A-pack，而是在读出 W1/W3 的 ZA 结果后，用 SVE 算 gate，并直接写到 W2 需要的 A-pack layout。

换句话说，`C_accum` 可以保持 FP32；但 `Gate @ W2` 这一步若要继续使用 BF16 外积吞吐，Gate 仍是 BF16 输入。除非改成 FP32/SVE GEMM，但那会显著降低主 GEMM 吞吐，不适合作为当前主线。

## 关于直接读 ZA 和避免 A-pack

SME 支持从 ZA 横向或纵向读出。两种读法适合的目标不同：

- W2 partial GEMM 的 C 输出是 `M x 1536` row-major，横向读 ZA 后直接 `svadd` 到连续的 `C_accum[row, col:col+VL]` 最自然。
- W1/W3 的输出如果要直接变成 W2 的 A-pack，纵向读出更有价值：可以读出同一个 FFN hidden 列在多个 token row 上的值，和 W3 对应列做 SVE gate，然后直接写入 W2 A-pack 的“按 K pair、按 M row”布局。

理想的数据流是：

```text
W1 ZA column + W3 ZA column
        |
        v
SVE: gate_col = silu(w1_col) * w3_col
        |
        v
直接写入 W2 A-pack scratch
        |
        v
SME: A-pack(gate_tile) @ W2_tile -> FP32 C_accum
```

这样可以省掉：

- W1/W3 普通 row-major tile 的长期物化。
- Gate 普通 row-major tile 的长期物化。
- W2 前从 row-major Gate 到 A-pack 的额外 pass。

但这需要一个专用 fused FFN worker，不能只靠当前通用 GEMM helper 拼出来。

## 关于 2ZA 算 W1、2ZA 算 W3

理论上可以把当前“4 个 ZA 都服务于同一个 GEMM”的策略改成：

```text
ZA0/ZA1 -> W1 的两个 row groups
ZA2/ZA3 -> W3 的两个 row groups
```

这样 W1/W3 可以共享同一份 A 读取和 A scratch packing，在同一个 K reduction loop 内分别加载 W1/W3 权重并累加到不同 ZA。它的潜在收益是减少 A 侧重复读取、减少函数调用边界，并让后续 gate 直接在同一个 streaming worker 内发生。

但它不是简单的 2 倍加速：

- W1 和 W3 的 B 权重不同，B 侧读取仍然是两份。
- 每次只给 W1/W3 各两个 row groups，而不是 4 个 ZA 都算同一个输出，kernel 内的 row blocking 和寄存器利用需要重新平衡。
- W2 不能和 W1/W3 同时在同一批 ZA 中“无缝并行”，因为 W2 依赖 `silu(W1) * W3`，必须等 W1/W3 reduction 完成、读出并计算 gate 后，才能进入 W2 partial GEMM。

所以它更准确的定位是“W1/W3 fused projection + gate-to-W2-pack fused”，不是“W1/W3/W2 三个 GEMM 完全同时并行”。

## 关于“完美融合核”

更理想的最终形态不是 Phase 6C-A 当前实现，而是一个更大的 FFN kernel：

```text
for M block:
    pack X once
    zero C_accum
    for FFN hidden block:
        W1_j and W3_j
        read ZA as FP32
        SVE SiLU/gate
        directly produce W2 A-pack or feed W2
        C_accum += W2 partial
    store bf16 Y
```

这个方向理论上可以进一步减少：

- W1/W3 输出普通 row-major 中间张量。
- Gate 普通 row-major 中间张量。
- W2 前 A-pack。
- 反复进入/退出 streaming mode。

但它需要专门的 SME/SVE fused kernel，不适合直接在生产路径里一次完成。因此 Phase 6C-A 先用现有 kernel 边界做诊断原型。

如果 Phase 6C-A 的数值健康，但性能不理想，不能直接否定 fused FFN。当前原型仍然有 `W1 slice GEMM -> W3 slice GEMM -> scalar gate -> W2 partial GEMM` 的多次 helper 调用；真正的目标应是每个线程进入一次 streaming worker，在 worker 内完成完整 M block 和 FFN hidden block 循环。

## 当前 Phase 6C-A 原型口径

`ffn_dump_flow_bench` 新增第 12 个可选参数：

```text
blocked_k_tile
```

当 `blocked_k_tile=0` 时只运行原 baseline FFN。

当 `blocked_k_tile>0` 时，额外运行 blocked FFN：

```text
for each M block:
    C_accum[M_block,1536] = 0
    for k0 in 0..4096 step blocked_k_tile:
        G1 = X[M_block,1536] @ W1[:,k0:k0+blocked_k_tile]
        G3 = X[M_block,1536] @ W3[:,k0:k0+blocked_k_tile]
        Gate = silu(G1) * G3
        C_accum += Gate @ W2[k0:k0+blocked_k_tile,:]
    Y = bf16(C_accum)
```

注意：当前原型仍然会对每个 K block 调用多次 SME helper，因此它会包含反复 streaming transition 和函数边界开销。它的主要作用是验证：

- blocked FFN 的数值是否健康。
- `blocked_k_tile=256/512/1024` 的趋势。
- 如果原型已经明显接近 baseline，则值得继续做 fused streaming FFN kernel。
- 如果原型显著退化，需要判断退化是算法活跃集问题，还是 helper 调用开销问题。

## 运行方式

默认 sweep：

```bash
FUXI_NOVA_PHASE6C_LOG_DIR=../logs_nova/phase6-c \
FUXI_NOVA_DUMP_ROOT=dump/stage4_a/py_ref/latest \
FUXI_NOVA_WEIGHT_ROOT=. \
FUXI_NOVA_CPU_BIND=304-339 \
./scripts/run_phase6c_ffn_blocked.sh
```

脚本默认使用 `FUXI_NOVA_ENABLE_NUMA=ON` 编译。原因是 Phase 6C 默认在 `numa_domain=8` 上运行，即使 `memory=ddr` 也会请求显式 DDR NUMA allocation；如果 binary 是 `NUMA=OFF` 构建，会报：

```text
explicit DDR NUMA allocation requested but FUXI_NOVA_ENABLE_NUMA=OFF
```

如果之前设置过 `FUXI_NOVA_SKIP_BUILD=1`，或者复用了旧 build 目录，需要重新编译一次。

默认生成：

```text
logs_nova/phase6-c/blocked-k256.log
logs_nova/phase6-c/blocked-k512.log
logs_nova/phase6-c/blocked-k1024.log
```

如果只跑一个 K block：

```bash
FUXI_NOVA_PHASE6C_K_TILES=512 \
./scripts/run_phase6c_ffn_blocked.sh
```

如果目标机 dump 路径不同：

```bash
FUXI_NOVA_DUMP_ROOT=dump/stage4_a/py_ref/latest \
FUXI_NOVA_WEIGHT_ROOT=. \
./scripts/run_phase6c_ffn_blocked.sh
```

## 判断口径

优先看：

```text
blocked_full_total
blocked_w1_projection
blocked_w3_projection
blocked_silu_gate
blocked_w2_accum_fp32
blocked_ffn_vs_py rmse/ref_std
```

解释方式：

- 如果 blocked 正确性明显差，优先检查 FP32 accumulation 和 W2 packed slice 偏移。
- 如果 blocked 正确但很慢，优先怀疑 repeated SME helper call 和 streaming transition，不要立即否定融合思路。
- 如果 `blocked_k_tile=512/1024` 接近 baseline，下一步应做真正的 fused streaming FFN worker。
- 如果 `blocked_k_tile=256` 慢而 `1024` 快，说明 kernel 调用次数是主要问题。

## 当前结果

目标机日志：

```text
logs_nova/phase6-c/blocked-k256.log
logs_nova/phase6-c/blocked-k512.log
logs_nova/phase6-c/blocked-k1024.log
docs/figures/phase6c_blocked_ffn_k_tile.svg
```

运行口径：

```text
block=0
repeat=1
threads=36
m_block=64
memory=ddr
numa_domain=8
FAST_SILU=OFF
silu_impl=reference_exp
```

结果汇总：

| blocked_k_tile | baseline total | blocked total | speedup | blocked W1 | blocked W3 | blocked gate | blocked W2 FP32 accum | blocked TF/s | rmse/ref_std | nonfinite |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `256` | `690.086ms` | `729.935ms` | `0.95x` | `224.393ms` | `217.152ms` | `130.440ms` | `160.205ms` | `4.137` | `0.283106%` | `0` |
| `512` | `759.533ms` | `634.761ms` | `1.20x` | `191.401ms` | `190.083ms` | `137.169ms` | `138.653ms` | `4.758` | `0.283104%` | `0` |
| `1024` | `718.272ms` | `564.587ms` | `1.27x` | `148.370ms` | `160.066ms` | `150.362ms` | `119.401ms` | `5.349` | `0.283108%` | `0` |

正确性判断：

- 三个 `blocked_k_tile` 的 `blocked_ffn_vs_py` 与原 baseline `ffn_output_vs_py` 几乎一致，`rmse/ref_std` 都约为 `0.2831%`。
- `blocked_output nonfinite=0`，说明 FP32 partial accumulation 和 W2 packed slice 偏移没有暴露数值错误。
- `checksum_blocked_FFN` 与 `checksum_FFN` 有约 `3.96e-4` 的差异，符合不同 partial accumulation 顺序导致的微小舍入差异。

性能判断：

- `blocked_k_tile=1024` 当前最好，同日志内比 baseline 快 `1.27x`。
- `blocked_k_tile=256` 反而慢，说明过小 K block 会被 repeated SME helper calls、A scratch packing 和函数边界开销吞掉收益。
- blocked 路径的最大收益来自 `W2`：`k1024` 下 W2 从 baseline 约 `245.6ms` 降到 `119.4ms`。这说明“Gate 分块后直接做 W2 partial accumulation”在当前原型里已经有明显信号。
- 当前仍然是诊断口径，不是生产主路径：gate 还是 `reference_exp` 标量实现，memory 是 DDR，没有接入生产中的 `sve_fexpa`、HBM staging 和 full model 运行环境。

内存判断：

- 原 baseline 需要物化 `ffn_w1=625MiB`、`ffn_w3=625MiB`，gate 复用 `w1`，大约是 `1.25GiB` 级 FFN 中间活跃张量。
- blocked 原型只需要每线程 `w1_tile+w3_tile+c_accum` scratch。`k1024` 时是 `256KiB + 384KiB = 640KiB/thread`，36 线程约 `22.5MiB`。
- 这对后续 HBM 复用和论文叙述都很有价值：即使最终性能收益需要 fused kernel 才能完全兑现，中间张量物化规模已经从 GiB 级降到几十 MiB 级。

下一步建议：

1. 保留 `blocked_k_tile=1024` 作为 Phase6C-A 的最佳原型点。
2. 不继续在当前 helper 拼装原型上做小修，因为 `k256` 的退化已经说明 helper 调用次数会主导结果。
3. 下一步应做 Phase6C-B：专用 fused streaming FFN worker，在一个 streaming 区域内完成 `W1/W3 slice -> streaming-safe SVE gate -> W2 A-pack scratch -> W2 FP32 accumulation`。

## Phase 6C-B：fused4za worker 初版

已新增 `fused4za` 诊断路径。它不是 `2ZA W1 + 2ZA W3`，而是更保守的 4ZA 交替版本：

```text
for each thread-owned M block:
    enter one streaming worker
    pack X block once
    C_accum[M_BLOCK,1536] = 0

    for k0 in FFN hidden blocks:
        W1_tile = X @ W1[:, k0:k0+K_TILE]
        store W1_tile as FP32 col-major temp

        W3_tile = X @ W3[:, k0:k0+K_TILE]
        read W3 ZA vertically
        load W1 FP32 col-major vertically
        gate = silu_fast_rational(W1) * W3
        write gate directly into W2 A-pack scratch

        C_accum += gate_A_pack @ W2[k0:k0+K_TILE, :]

    output = bf16(C_accum)
```

这个版本的设计意图：

- 先保留现有 4ZA GEMM 的 B 侧复用，降低正确性风险。
- 用一个 `__arm_streaming __arm_new("za")` worker 包住完整 thread range，避免 Phase6C-A 中每个 K block 多次进入 SME helper。
- W1 不再落成 BF16 row-major，而是 FP32 column-major 小 tile；W3 读出后直接用 streaming-safe SVE fast-rational SiLU 做 gate。
- Gate 不再落成 row-major，而是直接写 W2 的 A-pack scratch。
- 这里没有使用 FEXPA：目标编译器明确禁止在 SME streaming mode 中调用 `svexpa_f32`，因此 fused worker 先使用与生产 `sve_fast_rational` ablation 同语义的截断 rational SiLU。生产非 streaming gate 仍可继续使用 `sve_fexpa`。

新增接口：

```text
ffn_fused4za_gate_a_pack_range()
```

`ffn_dump_flow_bench` 新增第 13 个可选参数：

```text
fused_mode = none|fused4za
```

脚本 `scripts/run_phase6c_ffn_blocked.sh` 默认设置：

```text
FUXI_NOVA_PHASE6C_FUSED_MODE=fused4za
```

如果只想跑 Phase6C-A helper 原型，可以显式关闭：

```bash
FUXI_NOVA_PHASE6C_FUSED_MODE=none \
./scripts/run_phase6c_ffn_blocked.sh
```

目标机下一轮需要重点看：

- `fused4za_ffn_vs_py` 是否仍然健康。
- `fused4za_full_total` 是否优于 Phase6C-A 的 `blocked_full_total`。
- 如果 correctness 健康但性能不如 `blocked_k1024`，优先怀疑 W1 FP32 col-major temp 写入、fast-rational gate 成本，或 W2 A-pack 写入 layout。
- 如果 correctness 健康且性能更好，下一步再做 `2ZA W1 + 2ZA W3` 版本，对比共享 A 读取是否继续带来收益。

## Phase 6C-B 目标机结果

目标机日志：

```text
logs_nova/phase6-c-fused4za/blocked-k256.log
logs_nova/phase6-c-fused4za/blocked-k512.log
logs_nova/phase6-c-fused4za/blocked-k1024.log
docs/figures/phase6c_blocked_ffn_k_tile.svg
```

运行口径：

```text
block=0
repeat=1
threads=36
m_block=64
memory=ddr
numa_domain=8
FAST_SILU=OFF
fused_mode=fused4za
```

结果汇总：

| k_tile | baseline total | blocked total | fused4za total | blocked speedup | fused speedup | fused vs blocked | fused TF/s | fused rmse/ref_std | fused nonfinite |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `256` | `727.902ms` | `753.894ms` | `508.923ms` | `0.97x` | `1.43x` | `1.48x` | `5.934` | `2.213845%` | `0` |
| `512` | `716.447ms` | `623.682ms` | `447.128ms` | `1.15x` | `1.60x` | `1.39x` | `6.754` | `2.213847%` | `0` |
| `1024` | `697.821ms` | `607.981ms` | `439.345ms` | `1.15x` | `1.59x` | `1.38x` | `6.874` | `2.213844%` | `0` |

性能判断：

- `fused4za` 三个 K tile 都明显快于原 baseline；`k512/k1024` 的最佳区间比较接近，`k1024` 绝对耗时最低，为 `439.345ms`。
- `k1024` 相比同日志 baseline `697.821ms` 是 `1.59x`，相比 Phase6C-A blocked `607.981ms` 是 `1.38x`。
- `fused4za` 的收益证明“一个 streaming worker 内完成 W1/W3/gate/W2 partial”的方向是对的。它减少了 Phase6C-A 中 repeated helper calls，也避免了 Gate row-major 物化和 W2 前普通 A-pack pass。
- `k256` 在 Phase6C-A helper 原型中退化，但 fused4za 下仍然比 baseline 快，说明此前小 K 的主要问题确实是 repeated helper 边界和 packing 开销，而不是 hidden-K blocking 本身错误。

正确性判断：

- `fused4za_output nonfinite=0`，说明 ZA 纵向读出、gate-to-A-pack layout、W2 FP32 accumulation 的组合没有出现 NaN/Inf 或明显 layout 错误。
- 但 `fused4za_ffn_vs_py rmse/ref_std=2.2138%`，明显大于 baseline/blocked 的 `0.2831%`。这不是 SME accumulation 或 A-pack 的错误，而是当前 fused worker 使用 `sve_fast_rational` 近似 SiLU，不再是 `reference_exp/sve_fexpa` 精度口径。
- 因此 Phase6C-B 目前应定位为“高性能 approximate-SiLU fused FFN ablation”，不能直接替代默认高精度生产路径。

内存判断：

- `k1024` fused scratch 为 `w1_colmajor=256KiB/thread`、`gate_a_packed=128KiB/thread`、`c_accum=384KiB/thread`，合计 `768KiB/thread`，36 线程约 `27MiB`。
- 这仍远小于 baseline 中 `ffn_w1=625MiB`、`ffn_w3=625MiB`、`gated=625MiB` 的 GiB 级中间物化。

下一步建议：

1. 保留 `k_tile=1024` 作为 fused4za 默认点；如果只追求当前日志里的绝对速度，`k1024` 最好。
2. 不建议把当前 fused4za 直接设为默认生产 FFN，因为误差已进入 fast-rational 近似口径。它适合作为论文中的“高性能近似 FFN 融合”ablation。
3. 下一步值得做 `2ZA W1 + 2ZA W3`。目标不是再做一次小修，而是验证共享 A 读取、取消 W1 FP32 col-major temp 是否能在保持同样 fast-rational 误差口径下继续降低 fused worker 时间。

## Phase 6C-C：四组合 fused FFN ablation

本轮把 fused FFN 的两个关键选择都做成编译期选项：

```text
FUXI_NOVA_FUSED_FFN_ZA=4za_alt|2za_pair
FUXI_NOVA_FUSED_FFN_GATE=fast_rational|poly5
```

形成四个组合：

| ZA strategy | Gate impl | 目的 |
| --- | --- | --- |
| `4za_alt` | `fast_rational` | Phase6C-B 已验证的高性能近似路径，作为性能基线。 |
| `4za_alt` | `poly5` | 保留 4ZA 交替结构，只替换为更接近 exp-SiLU 的 streaming-safe gate。 |
| `2za_pair` | `fast_rational` | 两个 ZA 算 W1、两个 ZA 算 W3，共享 A 读取并取消 W1 FP32 col-major temp。 |
| `2za_pair` | `poly5` | 同时验证 2ZA pair 结构和更高精度 streaming-safe gate。 |

### `poly5` 的实现方式

`poly5` 不能用 `svexpa_f32`，因为目标编译器不允许在 SME streaming mode 中调用 FEXPA。因此当前实现使用完全 streaming-safe 的 SVE arithmetic：

```text
scaled = x / ln(2)
n      = round(scaled)
r      = x - n * ln(2)

exp(x) ~= 2^n * (1 + r + r^2/2! + r^3/3! + r^4/4! + r^5/5!)
```

多项式使用 Horner 形式，并用 SVE FMA 表达：

```text
p = 1 + r * (1 + r * (1/2 + r * (1/6 + r * (1/24 + r * 1/120))))
```

代码中使用 `svmla_f32_x(pg, coeff, r, tail)` 表达 `coeff + r * tail`。这个形式比显式 `svmul + svadd` 更利于目标编译器生成 fused multiply-add，同时仍然可以放在 `__arm_streaming` worker 内。

SiLU 使用稳定分支：

```text
x >= 0: silu(x) = x / (1 + exp(-x))
x <  0: silu(x) = x * exp(x) / (1 + exp(x))
```

### `2za_pair` 的实现方式

`4za_alt` 的结构是：

```text
4ZA compute W1 tile -> store W1 FP32 col-major temp
4ZA compute W3 tile -> read W3 ZA vertically
load W1 temp -> gate -> W2 A-pack
```

`2za_pair` 的结构改成：

```text
for each 2 row-groups:
    ZA0/ZA1 accumulate W1
    ZA2/ZA3 accumulate W3
    read W1/W3 vertically
    gate -> W2 A-pack
```

它的主要变化：

- A 侧读取在 W1/W3 之间共享。
- 不再写入和读回 `w1_colmajor` FP32 临时区。
- B 侧权重读取从“W1 pass + W3 pass”变为同一 reduction loop 内同时读 W1/W3，因此 B 侧访问会更重；这正是需要目标机实测的权衡。

### 运行方式

默认跑四个组合，`k_tile=1024`：

```bash
cd /root/shy/fuxi_nova

FUXI_NOVA_PHASE6C_LOG_DIR=../logs_nova/phase6-c-fused-ablation \
FUXI_NOVA_DUMP_ROOT=dump/stage4_a/py_ref/latest \
FUXI_NOVA_WEIGHT_ROOT=. \
FUXI_NOVA_CPU_BIND=304-339 \
./scripts/run_phase6c_fused_ablation.sh
```

如果想同时扫 K tile：

```bash
FUXI_NOVA_PHASE6C_K_TILES="512 1024" \
./scripts/run_phase6c_fused_ablation.sh
```

每个组合都会重新编译 SME kernel，因为 gate 和 ZA 策略是编译期选项。日志命名形如：

```text
blocked-k1024-4za_alt-fast_rational.log
blocked-k1024-4za_alt-poly5.log
blocked-k1024-2za_pair-fast_rational.log
blocked-k1024-2za_pair-poly5.log
```

### 目标机结果

本轮结果已拉取：

```text
logs_nova/phase6-c-fused-ablation/blocked-k1024-4za_alt-fast_rational.log
logs_nova/phase6-c-fused-ablation/blocked-k1024-4za_alt-poly5.log
logs_nova/phase6-c-fused-ablation/blocked-k1024-2za_pair-fast_rational.log
logs_nova/phase6-c-fused-ablation/blocked-k1024-2za_pair-poly5.log
docs/figures/phase6c_blocked_ffn_k_tile.svg
```

结果汇总：

| ZA strategy | Gate impl | baseline total | blocked total | fused total | fused speedup | fused vs blocked | fused TF/s | fused rmse/ref_std | nonfinite | W1 temp/thread |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4za_alt` | `fast_rational` | `747.521ms` | `585.118ms` | `484.424ms` | `1.54x` | `1.21x` | `6.234` | `2.213844%` | `0` | `256KiB` |
| `4za_alt` | `poly5` | `718.305ms` | `620.742ms` | `450.392ms` | `1.59x` | `1.38x` | `6.705` | `0.241939%` | `0` | `256KiB` |
| `2za_pair` | `fast_rational` | `760.672ms` | `621.246ms` | `557.993ms` | `1.36x` | `1.11x` | `5.412` | `2.213844%` | `0` | `0KiB` |
| `2za_pair` | `poly5` | `708.229ms` | `582.002ms` | `592.335ms` | `1.20x` | `0.98x` | `5.098` | `0.241939%` | `0` | `0KiB` |

关键结论：

- 当前最佳组合是 `4za_alt + poly5`：`450.392ms`，比同日志 baseline 快 `1.59x`，比 blocked helper 快 `1.38x`。
- `poly5` 明显修复了 fast-rational 的误差问题：`rmse/ref_std` 从 `2.213844%` 降到 `0.241939%`，且 `nonfinite=0`。
- `poly5` fused 结果甚至略好于普通 baseline 的 `0.283117%`。合理解释是 fused worker 从 ZA 读出的 W1/W3 是 FP32 accumulator，先在 FP32 上完成 SiLU/gate，再转成 BF16 W2 A-pack；普通 baseline 则先把 W1/W3 GEMM 输出物化成 BF16，再做 gate。
- `2za_pair` 没有带来性能收益。虽然它取消了 `w1_colmajor` FP32 temp，但它对每个 2-row-group 都要同时读取 W1/W3 两套 B 侧权重；相比 `4za_alt`，它减少的是 A scratch 读取，而 A scratch 本来较小且更容易在 cache 中命中，新增的 B 侧权重读取更贵。
- `2za_pair + poly5` 已经慢到不如 blocked helper，说明“共享 A 读取、取消 W1 temp”不是当前瓶颈方向。

阶段判断：

- Phase6C-C 应选择 `4za_alt + poly5` 作为后续生产化候选。
- `fast_rational` 可以保留为近似 SiLU ablation，但不建议作为默认路线，因为误差为 `2.21%` 量级。
- `2za_pair` 暂时搁置；除非后续能把 W1/W3 权重读取也融合成更友好的 layout，否则继续优化它的价值不高。
- 下一步更合理的是把 `4za_alt + poly5` 接入生产 FFN 路径，再在 1p/8p full-flow 上验证总耗时和最终 DIDA 输出误差。

## 生产 one-step 接入

Phase6C-D 已把 `4za_alt + poly5` fused FFN 接入 `fuxi_nova_one_step`。生产入口新增两个运行期选项：

```text
--ffn-fused 0|1
--ffn-fused-k-tile N
```

但 fused worker 的 gate 和 ZA 策略仍是编译期选项：

```text
FUXI_NOVA_FUSED_FFN_ZA=4za_alt
FUXI_NOVA_FUSED_FFN_GATE=poly5
```

因此每次切换 `fast_rational/poly5` 或 `4za_alt/2za_pair` 都需要重新配置/编译 SME kernel。`scripts/run_one_step.sh` 和 `scripts/run_one_step_mpi.sh` 已经做了这个传递：当 `FUXI_NOVA_FFN_FUSED=1` 且用户没有显式指定 gate 时，默认使用 `poly5`；ZA 默认 `4za_alt`。

### 1p 隔离验证命令

如果只想验证 fused FFN 本身是否正确，可以使用最小开关。这个命令不会启用 HBM/FlashAttention/Patch K-blocking，它的意义是隔离 fused FFN：

```bash
cd /root/shy/fuxi_nova

FUXI_NOVA_LOG_DIR=../logs_nova/phase6-c-production-isolated \
FUXI_NOVA_LOG_NAME=fused4za-poly5-1p.log \
FUXI_NOVA_CPU_BIND=304-339 \
FUXI_NOVA_FFN_FUSED=1 \
FUXI_NOVA_FFN_FUSED_K_TILE=1024 \
FUXI_NOVA_FUSED_FFN_ZA=4za_alt \
FUXI_NOVA_FUSED_FFN_GATE=poly5 \
FUXI_NOVA_BLOCK_SUMMARY=1 \
FUXI_NOVA_CHECK=1 \
./scripts/run_one_step.sh
```

日志中应能看到：

```text
ffn_fused=1
ffn_fused_k_tile=1024
fused_ffn_compile_gate=poly5
fused_ffn_compile_za=4za_alt
```

注意：fused worker 目前作为一个整体计时，`ffn_avg_ms` 有效，但 W1/W3/gate/W2 分项预计为 `0`。这不是统计错误，而是当前 fused worker 没有在 streaming region 内继续插入细粒度计时。

### 1p 当前最佳组合生产命令

如果目标是和 Phase5/Phase6 之前的最佳 full-flow 路径比较，应同时开启 HBM workspace、FFN 权重 staging、FlashAttention、Flash KV cache、SVE FEXPA softmax 和 Patch K-blocking：

```bash
cd /root/shy/fuxi_nova

FUXI_NOVA_LOG_DIR=../logs_nova/phase6-c-production \
FUXI_NOVA_LOG_NAME=fused4za-poly5-hbm-best-1p.log \
FUXI_NOVA_CPU_BIND=304-339 \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_FFN_WEIGHT_STAGE=1 \
FUXI_NOVA_ATTENTION_WEIGHT_STAGE=1 \
FUXI_NOVA_FLASH_ATTENTION=1 \
FUXI_NOVA_FLASH_KV_CACHE=1 \
FUXI_NOVA_ATTENTION_SOFTMAX_IMPL=sve_fexpa_exp2 \
FUXI_NOVA_PATCH_GEMM_KBLOCKED=1 \
FUXI_NOVA_PATCH_GEMM_K_TILE=1536 \
FUXI_NOVA_FFN_FUSED=1 \
FUXI_NOVA_FFN_FUSED_K_TILE=1024 \
FUXI_NOVA_FUSED_FFN_ZA=4za_alt \
FUXI_NOVA_FUSED_FFN_GATE=poly5 \
FUXI_NOVA_BLOCK_SUMMARY=1 \
FUXI_NOVA_PATCH_EMBED_DETAIL=1 \
FUXI_NOVA_CHECK=1 \
./scripts/run_one_step.sh
```

这个日志中应额外看到：

```text
hbm_workspace=1
numa_allocator_enabled=1
ffn_weight_stage=1
attention_weight_stage=1
flash_attention=1
flash_kv_cache=1
attention_softmax_impl=sve_fexpa_exp2
patch_gemm_kblocked=1
```

### 8p 当前最佳组合生产命令

8p 建议使用 NUMA8-15，关闭多 rank reference 校验：

```bash
cd /root/shy/fuxi_nova

FUXI_NOVA_LOG_DIR=../logs_nova/phase6-c-production \
FUXI_NOVA_LOG_NAME=fused4za-poly5-hbm-best-8p.log \
FUXI_NOVA_NP=8 \
FUXI_NOVA_NUMA_LIST=8,9,10,11,12,13,14,15 \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_FFN_WEIGHT_STAGE=1 \
FUXI_NOVA_ATTENTION_WEIGHT_STAGE=1 \
FUXI_NOVA_FLASH_ATTENTION=1 \
FUXI_NOVA_FLASH_KV_CACHE=1 \
FUXI_NOVA_ATTENTION_SOFTMAX_IMPL=sve_fexpa_exp2 \
FUXI_NOVA_PATCH_GEMM_KBLOCKED=1 \
FUXI_NOVA_PATCH_GEMM_K_TILE=1536 \
FUXI_NOVA_FFN_FUSED=1 \
FUXI_NOVA_FFN_FUSED_K_TILE=1024 \
FUXI_NOVA_FUSED_FFN_ZA=4za_alt \
FUXI_NOVA_FUSED_FFN_GATE=poly5 \
FUXI_NOVA_BLOCK_SUMMARY=1 \
FUXI_NOVA_CHECK=0 \
./scripts/run_one_step_mpi.sh
```

如果要和当前非 fused 生产路径对照，可以使用相同命令，只改回：

```bash
FUXI_NOVA_FFN_FUSED=0
FUXI_NOVA_FFN_TILED=1
FUXI_NOVA_FFN_TILE_ROWS=512
```

### `hbm-best` 生产结果

结果已拉取：

```text
logs_nova/phase6-c-production/fused4za-poly5-hbm-best-1p.log
logs_nova/phase6-c-production/fused4za-poly5-hbm-best-8p.log
docs/figures/phase6c_production_fullflow.svg
```

![Phase6C-D production full-flow result](figures/phase6c_production_fullflow.svg)

配置确认：

```text
hbm_workspace=1
ffn_weight_stage=1
attention_weight_stage=1
flash_attention=1
flash_kv_cache=1
attention_softmax_impl=sve_fexpa_exp2
patch_gemm_kblocked=1
patch_gemm_k_tile=1536
ffn_fused=1
fused_ffn_compile_gate=poly5
fused_ffn_compile_za=4za_alt
```

HBM workspace accounting：

```text
logical_bytes      = 9203583520  = 8777.221 MiB
capacity_bytes     = 4067337248  = 3878.915 MiB
ddr_logical_bytes  = 510567456
hbm_logical_bytes  = 8693016064
hbm_capacity_bytes = 3556769792 = 3392.000 MiB
```

这说明当前 HBM 复用计划实际生效：逻辑上大约 `8.09GiB` 的热 workspace 被复用压进约 `3.31GiB` HBM capacity 内。

结果汇总：

| 路径 | wall | block chain | Attention/block | FFN/block | Patch embed | 正确性 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase6C-D `hbm-best` 1p | `22.732s` | `21.622s` | `376.774ms` | `283.932ms` | `572.121ms` | `rmse/ref_std=0.008941%` |
| Phase6C-D `hbm-best` 8p avg | `25.154s` | `23.411s` | `390.657ms` | `321.261ms` | `1039.479ms` | `nonfinite=0` |
| Phase6C-D `hbm-best` 8p min-max | `24.505-25.411s` | `22.783-23.596s` | `385.925-396.716ms` | `293.682-331.767ms` | `1033.046-1047.012ms` | all ranks checksum equal |

对比之前关键路径：

| 对比对象 | wall | Attention/block | FFN/block | 结论 |
| --- | ---: | ---: | ---: | --- |
| Phase5C FEXPA 1p | `29.160s` | `407.445ms` | `468.466ms` | Phase6C-D 1p 快 `1.28x`，FFN 快 `1.65x`。 |
| Phase5C FEXPA + attention stage 8p avg | `30.877s` | `379.868ms` | `528.498ms` | Phase6C-D 8p 快 `1.23x`，FFN 快 `1.65x`。 |
| Phase6A SVE-FEXPA FFN 8p avg | `27.592s` | `387.440ms` | `407.936ms` | Phase6C-D 8p 继续快 `1.10x`，FFN 快 `1.27x`。 |

判断：

- `4za_alt + poly5` 接入生产后是明确有效的。它不是只在 microbench 中有效，而是在完整 one-step 中把 FFN 从 Phase6A 的 `407.936ms/block` 进一步压到 `321.261ms/block`。
- 1p 的收益更大，FFN/block 从 Phase5C 的 `468.466ms` 到 `283.932ms`，说明 fused worker 减少中间 BF16 物化和普通 A-pack pass 的收益在单进程下非常直接。
- 8p 下 FFN/block 为 `321.261ms`，慢于 1p 的 `283.932ms`，但 rank 间 wall 只差约 `4%`，说明当前 NUMA8-15 路径已经比较稳定。
- Attention/block 相比 Phase5C attention-stage 8p 略慢，`379.868ms -> 390.657ms`。这不是 fused FFN 的问题，更可能来自机器波动或 block 链路整体资源竞争；Attention core 本身仍在 `~250ms/block` 的健康区间。
- 1p 最终 DIDA 输出对 Stage10-C reference 的 `rmse/ref_std=0.008941%`，与之前 FEXPA 路径同量级；`nonfinite=0`，可以认为 full-flow 正确性健康。
