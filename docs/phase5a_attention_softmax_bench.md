# Phase 5A：Attention Online Softmax Microbench

Phase 5A 的目标是把当前 FlashAttention 路径中最重的 softmax 环节单独拿出来测清楚。这个阶段不修改生产路径，只新增一个可独立运行的 microbench，用于判断后续是否值得做 SVE softmax、fast exp、减少 `P` tile 写入或调整 mask 分支。

## 1. 为什么先测 Softmax

当前稳定主路径中，Attention 仍然是最大瓶颈之一。Phase 4A/4D 的 detail 数据显示：

```text
8p NUMA8-15:
  Attention 约 760ms/block
  Attention core 约 560ms/block
  softmax_thread_avg 约 500ms/block
```

30 个 block 合计后，softmax 相关成本约为 `15s/step` 量级。因此，即使 softmax 只优化 20%，理论上也可能带来约 `3s/step` 的收益。这比继续微调 QK/PV 小 GEMM 更可能影响端到端时间。

## 2. Benchmark 形状

Phase 5A 使用与生产 FlashAttention 一致的固定尺寸：

| 项 | 值 | 说明 |
| --- | ---: | --- |
| `windows` | 128 | 每个 block 的 window 数 |
| `heads` | 24 | 每个 window 的 head 数 |
| `slices` | 3072 | `128 * 24`，即一个 block 的全部 `(window, head)` |
| `valid_tokens` | 625 | 真实 window token |
| `padded_tokens` | 640 | padding 后 token |
| `tile` | 128 | 当前 FlashAttention 的 Q/K/V tile |
| `q_tiles * kv_tiles` | `5 * 5` | 每个 slice 的 tile 循环 |
| `head_dim` | 64 | Attention scale 为 `1/8` |

bench 只模拟 QK 之后的 softmax 部分，不调用 SME GEMM。输入 `S_tile[128,128]` 由确定性伪随机函数生成，并存为 BF16 raw score；softmax 中再乘以 `1/8`，与生产代码一致。

## 3. 当前模拟的生产代码

生产 FlashAttention softmax 的核心逻辑是：

```text
for slice in windows * heads:
  for qb in 0..640 step 128:
    row_max[128] = -inf
    row_sum[128] = 0
    o_acc[128,64] = 0

    for kb in 0..640 step 128:
      zero P_packed[128,128]
      for row in valid rows:
        find valid col range
        tile_max = max(S_tile[row, valid_cols] / 8)
        new_max = max(old_max, tile_max)
        alpha = exp(old_max - new_max)
        o_acc[row, :] *= alpha
        P_tile[row, valid_cols] = exp(S_tile / 8 - new_max)
        row_sum = old_sum * alpha + sum(P_tile[row, :])
```

Phase 5A 默认把以下部分都纳入 `full` 模式计时：

```text
P tile 清零
online max/sum
exp
packed P 写入
O accumulator 的 alpha 缩放
```

注意：PV GEMM 和最终 `O / row_sum` 归一化不在 Phase 5A softmax 计时中，因为生产 detail 里它们分别属于 `pv_gemm/pv_accumulate/finalize`。

## 4. Mask Case

bench 提供三个 case：

| case | 含义 | 用途 |
| --- | --- | --- |
| `nomask` | 所有 slice 只跳过 padding token，列范围 `[0,625)` | 偶数 block 主路径 |
| `masked` | 所有 slice 都使用 shifted latitude split mask | 压力测试 mask 分支 |
| `odd_mix` | 只有最后一行 latitude windows 加 mask | 奇数 block 生产形态 |

`odd_mix` 与生产奇数 block 一致：

```text
last latitude windows = 16
masked slices = 16 * 24 = 384
unmasked slices = 2688
```

shifted mask 逻辑：

```text
split_row   = 25 - 25/2 = 13
split_token = 13 * 25 = 325

row < 325:  valid columns = [0, 325)
row >=325:  valid columns = [325, 625)
```

因此单个 masked slice 的有效 softmax 元素数为：

```text
325 * 325 + 300 * 300 = 195625
```

普通 slice 的有效元素数为：

```text
625 * 625 = 390625
```

## 5. Impl 和 Mode

默认比较三个指数实现：

| impl | 含义 |
| --- | --- |
| `prod_double` | 当前生产风格：`std::exp(double)`，局部累加用 double，tile 状态落回 float |
| `float_expf` | 使用 float `std::exp`，局部累加用 float |
| `poly_exp5` | `ln2` range reduction + 5 阶 Taylor polynomial + bit-scale `2^n` |
| `poly_exp7` | `ln2` range reduction + 7 阶 Taylor polynomial + bit-scale `2^n` |
| `sve_poly_exp5` | SVE 向量化 `poly_exp5`，需要 `FUXI_NOVA_ENABLE_SVE=ON` |
| `sve_poly_exp7` | SVE 向量化 `poly_exp7`，需要 `FUXI_NOVA_ENABLE_SVE=ON` |
| `sve_fexpa_exp2` | Arm FEXPA `svexpa()` + 2 阶残差多项式，需要 `FUXI_NOVA_ENABLE_SVE=ON` 且目标 CPU/编译器支持 FEXPA |
| `fast_exp_bits` | Schraudolph 风格 bit approximation，用于观察速度/误差上限，不建议直接进入生产 |

默认比较五个计时模式：

| mode | 含义 |
| --- | --- |
| `full` | 完整生产形态 |
| `no_zero` | 跳过 `P_packed` 清零 |
| `no_write` | 跳过 `P_packed` 写入 |
| `no_acc_scale` | 跳过 `O accumulator` 的 alpha 缩放 |
| `math_only` | 只保留 max/sum/exp 主数学逻辑 |

这些 mode 的意义是拆分 softmax 的成本来源。如果 `full` 与 `math_only` 差距很小，说明主要瓶颈是 exp/reduction；如果 `no_write` 明显更快，说明 packed P 写入或后续“写 P 再 PV”的结构值得改。

## 6. 输出字段

每个 case/impl/mode 输出一行：

```text
phase5a_result case=odd_mix impl=prod_double mode=full
  wall_ms=...
  thread_avg_ms=...
  thread_min_ms=...
  thread_max_ms=...
  thread_max_over_avg=...
  per_slice_us=...
  active_elements=...
  active_row_tiles=...
  melem_per_s=...
  p_zero_mib=...
  p_write_mib=...
  acc_scale_rw_mib=...
  checksum=...
```

关键判断口径：

- `wall_ms` 是一个 block 的 softmax wall time microbench 估计。
- `thread_avg_ms` 更接近生产 detail 中的 `softmax_thread_avg` 统计口径。
- `thread_max_over_avg` 用于观察 mask/调度导致的负载不均衡。
- `melem_per_s` 是有效 softmax 元素吞吐，不包含 padding 和被 mask 掉的元素。
- `p_zero_mib/p_write_mib/acc_scale_rw_mib` 是按生产结构估算的数据量，帮助判断是否值得减少写流量。

正确性输出：

```text
phase5a_check case=nomask impl=float_expf ...
phase5a_check case=masked impl=fast_exp_bits ...
```

这里比较的是归一化后的 softmax probability 分布，参考为 `prod_double`。`odd_mix` 的 correctness 可由 `nomask` 和 `masked` 两个基础 case 覆盖。

## 7. 目标机运行

默认在 NUMA8 上跑 1p softmax microbench：

```bash
cd /root/shy/fuxi_nova
source /root/shy/fuxi_cpp/scripts-shy/kp.sourceme
./scripts/run_phase5a_attention_softmax_bench.sh
```

默认日志：

```text
logs_nova/phase5-a/attention_softmax_bench.log
```

只测完整生产模式、增加 repeat：

```bash
FUXI_NOVA_PHASE5A_MODES=full \
FUXI_NOVA_REPEAT=8 \
./scripts/run_phase5a_attention_softmax_bench.sh
```

只比较 double、float exp 和 polynomial exp：

```bash
FUXI_NOVA_PHASE5A_IMPLS=prod_double,float_expf,poly_exp5,poly_exp7 \
./scripts/run_phase5a_attention_softmax_bench.sh
```

测试更极端 logit 分布：

```bash
FUXI_NOVA_PHASE5A_DIST=wide \
./scripts/run_phase5a_attention_softmax_bench.sh
```

测试 FEXPA 路径：

```bash
FUXI_NOVA_PHASE5A_LOG_NAME=attention_softmax_fexpa.log \
FUXI_NOVA_PHASE5A_MODES=full,math_only \
FUXI_NOVA_PHASE5A_IMPLS=prod_double,float_expf,sve_poly_exp5,sve_poly_exp7,sve_fexpa_exp2 \
FUXI_NOVA_REPEAT=5 \
FUXI_NOVA_WARMUP=1 \
FUXI_NOVA_CPU_BIND=304-339 \
./scripts/run_phase5a_attention_softmax_bench.sh
```

`sve_fexpa_exp2` 的实现逻辑：

```text
z = x / ln2 + 196735
k = z - 196735                    # 利用 float 大数吃小数，k 被量化到 1/64
r = x - k * ln2
scale = svexpa(reinterpret_u32(z)) # 近似 2^k
exp(x) ~= scale * (1 + r * (c0 + c1*r))
```

这里 FEXPA 等价于把 `2^(j/64)` 的 lookup/指数构造交给硬件，残差 `r` 被限制到约 `[-ln2/128, ln2/128]`，所以 2 阶多项式通常已经足够覆盖 softmax 里的 BF16 输入精度需求。bench 中行内 probability 使用 FEXPA，online softmax 的标量 `alpha` 仍使用 scalar `poly_exp5`，避免为了单个标量调用 SVE 指令导致额外开销。

## 8. 后续判断

Phase 5A 结果出来后，优先看：

- `prod_double/full` 与生产 Phase4A detail 的 `softmax_thread_avg` 是否同量级；如果差距很大，说明 bench 漏掉了关键生产成本或目标机状态不同。
- `float_expf/full` 是否明显快且误差可接受；如果可接受，Phase5B 可以考虑把生产 online softmax 从 double 改成 float path。
- `no_write` 与 `full` 的差距；如果 packed P 写入明显贵，后续应研究“softmax 直接写 SME PV 所需 layout”或进一步融合 softmax/PV。
- `math_only` 与 `full` 的差距；如果几乎一样，优化重点应转向 exp 向量化/SVE，而不是减少清零和写入。
- `odd_mix` 的 `thread_max_over_avg` 是否高于 `nomask`；如果高，说明奇数 block 的 mask 仍然引入调度不均衡，后续可能需要按 masked/unmasked slice 分开调度。

## 9. 本轮结果

用户已拉取：

```text
logs_nova/phase5-a/attention_softmax_bench.log
```

配套图表：

```text
docs/figures/phase5a_attention_softmax.svg
```

`scripts/plot_perf_charts.py` 会读取 `logs_nova/phase5-a/attention_softmax*.log` 中最新的一份日志生成该图。因此追加 polynomial 实验后，不需要覆盖旧日志也可以重新画图。

运行环境：

```text
threads=36
repeat=5
warmup=1
slices=3072
cpu_bind=304-339
pin_workers=1
cases=nomask,odd_mix,masked
impls=prod_double,float_expf,fast_exp_bits
modes=full,no_zero,no_write,no_acc_scale,math_only
```

### 9.1 与生产路径对齐程度

最接近生产奇数 block 的 `odd_mix/prod_double/full`：

```text
wall_ms       = 451.403ms
thread_avg_ms = 445.965ms
per_slice_us  = 146.941us
active_elements = 1,125,120,000
melem_per_s = 2492.5
```

生产路径参考：

```text
Phase4A 1p softmax_thread_avg_ms = 499.399ms
Phase4A 8p softmax_thread_avg_ms = 约 510.5ms
Phase4D 8p NUMA8-15 softmax_thread_avg_ms = 约 504-507ms
```

判断：

- Phase5A 比生产 detail 低约 `10%-13%`，但数量级一致。
- 差距来源可能包括生产路径中的真实 QK 输出分布、scratch/cache 状态、前后 SME GEMM 对流水和缓存的扰动、计时口径差异。
- 结论是 Phase5A 足以代表当前 Attention core 的主要瓶颈：scalar online softmax 的 max/sum/exp 主循环。

### 9.2 exp 实现对比

`full` 模式下的 `thread_avg_ms`：

| case | prod_double | float_expf | fast_exp_bits |
| --- | ---: | ---: | ---: |
| `nomask` | 474.223ms | 448.270ms | 233.520ms |
| `odd_mix` | 445.965ms | 421.071ms | 219.345ms |
| `masked` | 244.295ms | 229.370ms | 119.595ms |

相对 `prod_double`：

| case | float_expf speedup | fast_exp_bits speedup |
| --- | ---: | ---: |
| `nomask` | 1.058x | 2.031x |
| `odd_mix` | 1.059x | 2.033x |
| `masked` | 1.065x | 2.043x |

判断：

- `float_expf` 的速度收益比较稳定，但只有约 `5.8%-6.5%`。
- `fast_exp_bits` 能稳定达到约 `2.0x`，说明 exp 本身确实是主导成本之一。
- 但 `fast_exp_bits` 的数值误差明显更大，不能直接进入生产主路径。

### 9.3 正确性

`float_expf` 相对 `prod_double`：

| case | max_abs | rmse | max_rel | row_sum_max_abs |
| --- | ---: | ---: | ---: | ---: |
| `nomask` | `5.215e-08` | `1.567e-09` | `1.229e-06` | `1.100e-06` |
| `masked` | `8.196e-08` | `2.301e-09` | `1.292e-06` | `1.203e-06` |

`fast_exp_bits` 相对 `prod_double`：

| case | max_abs | rmse | max_rel | row_sum_max_abs |
| --- | ---: | ---: | ---: | ---: |
| `nomask` | `1.595e-03` | `7.800e-05` | `4.317e-02` | `1.266e-06` |
| `masked` | `2.933e-03` | `1.551e-04` | `4.307e-02` | `9.645e-07` |

判断：

- `float_expf` 的 probability 分布误差非常小，作为 Phase5B 的生产实验候选是合理的。
- `fast_exp_bits` 虽然 softmax 行归一化仍正常，但单个 probability 的最大绝对误差到 `1e-3~3e-3`，最大相对误差约 `4.3%`。这会经过 `P @ V` 和 30 层 block 放大，不适合作为直接替换。

### 9.4 mode 拆分

`odd_mix/prod_double` 的 mode 结果：

| mode | thread_avg_ms | 相对 full 节省 |
| --- | ---: | ---: |
| `full` | 445.965ms | 0.000ms |
| `no_zero` | 444.791ms | 1.174ms |
| `no_write` | 390.597ms | 55.368ms |
| `no_acc_scale` | 441.439ms | 4.525ms |
| `math_only` | 384.811ms | 61.154ms |

判断：

- `P_packed` 清零几乎不是问题，只有约 `1.2ms/block`。
- `O accumulator` 的 alpha 缩放也不是主问题，只有约 `4.5ms/block`。
- `P_packed` 写入有可见成本，约 `55ms/block`，但不是最大项。
- `math_only` 仍然有 `384.8ms/block`，占 `full` 的 `86.3%`，说明主瓶颈仍然是 max/sum/exp 数学循环。

### 9.5 下一步

推荐 Phase5B 先做生产路径 `float_expf` online softmax：

- 原因一：Phase5A 显示 `float_expf` 误差极小，概率分布 max_abs 只有 `1e-7` 量级。
- 原因二：虽然 microbench 收益只有约 `6%`，但它是低风险修改，可以验证生产端到端是否有约 `0.5s-1.0s` 收益。
- 原因三：如果生产 float path 的收益与 bench 接近，后续再做 SVE exp/reduction 更有依据。

暂不建议直接做：

- `fast_exp_bits` 生产化：误差过大，除非先设计更高精度的 range-reduced polynomial exp。
- 复杂 P/PV 融合：`P_packed` 写入约 `55ms/block`，有价值但不是第一优先级；而且会牵涉 SME PV 输入 layout，工程风险更高。

## 10. Polynomial exp 追加实验

在 Phase5A bench 中追加两个 polynomial exp 实现：

```text
poly_exp5 = round(x/ln2) + 5阶Taylor(exp(r)) + bit-scale 2^n
poly_exp7 = round(x/ln2) + 7阶Taylor(exp(r)) + bit-scale 2^n
```

核心思想：

```text
x = n * ln2 + r,  r in [-ln2/2, ln2/2]
exp(x) = 2^n * exp(r)
exp(r) ≈ 1 + r + r^2/2 + r^3/6 + ...
```

实现注意点：

- softmax 中所有 `exp` 输入理论上都不大于 0，因为形式是 `score - row_max` 或 `old_max - new_max`。
- bench 仍然保留正数保护，`x >= 88.7` 返回 `inf`，`x <= -87.3` 返回 `0`。
- `2^n` 使用 float exponent bits 构造，避免 `std::ldexp` 调用。
- 这两个实现比 `fast_exp_bits` 保守得多，预期精度显著更好，但不一定比 `std::expf` 更快；具体需要目标机日志判断。

目标机重新运行：

```bash
cd /root/shy/fuxi_nova
source /root/shy/fuxi_cpp/scripts-shy/kp.sourceme
FUXI_NOVA_PHASE5A_LOG_NAME=attention_softmax_poly.log \
./scripts/run_phase5a_attention_softmax_bench.sh
```

如果只想缩短测试时间，可以只跑生产最相关的 `full` 模式：

```bash
FUXI_NOVA_PHASE5A_LOG_NAME=attention_softmax_poly_full.log \
FUXI_NOVA_PHASE5A_MODES=full \
FUXI_NOVA_REPEAT=8 \
./scripts/run_phase5a_attention_softmax_bench.sh
```

判断标准：

- 如果 `poly_exp5/poly_exp7` 的误差接近 `float_expf`，但速度明显优于 `float_expf`，则 Phase5B 可以优先试 polynomial 生产化。
- 如果 polynomial 速度与 `float_expf` 接近或更慢，则不值得复杂化生产路径，先做 `float_expf`。
- 如果 `poly_exp5` 误差明显大、`poly_exp7` 误差可接受，则可以考虑只保留 `poly_exp7` 或进一步做 minimax polynomial。

## 11. Polynomial exp 结果

用户已拉取：

```text
logs_nova/phase5-a/attention_softmax_poly.log
```

首先明确一点：当前 `poly_exp5/poly_exp7` 没有做 SIMD/SVE。它们是标量实现，每个 softmax 元素逐个执行 range reduction、多项式和 bit-scale。这个实验只验证“用手写标量 polynomial 替代 libm exp 是否有价值”，不是验证“向量化 polynomial exp”的上限。

`full` 模式下的 `thread_avg_ms`：

| case | prod_double | float_expf | poly_exp5 | poly_exp7 | fast_exp_bits |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nomask` | 471.930ms | 450.851ms | 455.817ms | 520.485ms | 236.419ms |
| `odd_mix` | 443.586ms | 423.445ms | 428.217ms | 488.635ms | 222.168ms |
| `masked` | 243.345ms | 230.156ms | 232.826ms | 265.302ms | 121.380ms |

相对 `prod_double` 的 speedup：

| case | float_expf | poly_exp5 | poly_exp7 | fast_exp_bits |
| --- | ---: | ---: | ---: | ---: |
| `nomask` | 1.047x | 1.035x | 0.907x | 1.996x |
| `odd_mix` | 1.048x | 1.036x | 0.908x | 1.997x |
| `masked` | 1.057x | 1.045x | 0.917x | 2.005x |

正确性：

| impl | case | max_abs | rmse | max_rel | row_sum_max_abs |
| --- | --- | ---: | ---: | ---: | ---: |
| `float_expf` | `nomask` | `5.215e-08` | `1.567e-09` | `1.229e-06` | `1.100e-06` |
| `float_expf` | `masked` | `8.196e-08` | `2.301e-09` | `1.292e-06` | `1.203e-06` |
| `poly_exp5` | `nomask` | `1.043e-07` | `3.282e-09` | `3.651e-06` | `1.385e-06` |
| `poly_exp5` | `masked` | `1.602e-07` | `5.824e-09` | `3.811e-06` | `1.158e-06` |
| `poly_exp7` | `nomask` | `5.215e-08` | `1.571e-09` | `1.279e-06` | `1.094e-06` |
| `poly_exp7` | `masked` | `8.196e-08` | `2.299e-09` | `1.400e-06` | `1.212e-06` |

判断：

- `poly_exp5` 精度是可接受的，但速度比 `float_expf` 慢一点。以生产相关的 `odd_mix/full` 为例，`float_expf=423.445ms`，`poly_exp5=428.217ms`。
- `poly_exp7` 精度接近 `float_expf`，但明显更慢。`odd_mix/full` 为 `488.635ms`，甚至慢于 `prod_double` 的 `443.586ms`。
- 当前标量 polynomial 不值得进入生产路径。原因是多项式虽然避免了 libm 调用，但每个元素引入了 range reduction、取整、多个乘加和 bit-scale；在没有 SIMD 的情况下，它没有击败目标机上已经较强的 `std::expf` 实现。
- `fast_exp_bits` 仍然约 `2x`，但误差仍为 `1e-3~3e-3` 量级，不适合作为直接生产路径。

下一步：

- 短期 Phase5B 仍建议做生产 `float_expf` 路径，因为它是当前“精度/速度/工程风险”最好的折中。
- 如果继续研究 polynomial exp，应直接做 SVE/SIMD 版本，而不是继续微调标量 polynomial。
- 更进一步可以考虑 SVE minimax polynomial：用更少阶数、更小最大误差，并让 range reduction、polynomial、`2^n` 构造全部向量化。这个才是 polynomial exp 真正可能超过 `std::expf` 的路径。

## 12. SVE polynomial exp 实验版本

本阶段新增两个 impl：

```text
sve_poly_exp5
sve_poly_exp7
```

实现要点：

- `score-new_max` 的 exp 主体使用 `svfloat32_t` 向量化。
- 向量路径包含 `x / ln2`、round-to-nearest、`r = x - n*ln2`、Horner polynomial、`2^n` bit-scale 和 `svaddv_f32` 求和。
- `alpha = exp(old_max-new_max)` 仍是每行每 tile 一个标量 exp，数量很少，不是本阶段重点。
- `P_packed` 写入仍是标量 scatter，因为当前 FlashAttention 的 P layout 是按 SME A-side packed layout 写入，固定行内连续列会映射成交错地址；本阶段先隔离“向量 exp 是否有效”，不同时改 P packing layout。
- `tile_max` 目前仍通过标量 bf16->f32 转换完成；这意味着该版本不是最终形态的全 SVE softmax，只是验证 SVE polynomial exp 主体是否值得继续推进。

运行方式：

```bash
cd /root/shy/fuxi_nova
source /root/shy/fuxi_cpp/scripts-shy/kp.sourceme
FUXI_NOVA_PHASE5A_LOG_NAME=attention_softmax_sve_poly.log \
FUXI_NOVA_PHASE5A_MODES=full,math_only \
FUXI_NOVA_PHASE5A_IMPLS=prod_double,float_expf,poly_exp5,poly_exp7,sve_poly_exp5,sve_poly_exp7 \
./scripts/run_phase5a_attention_softmax_bench.sh
```

脚本会在 impl 列表包含 `sve` 时自动用 `FUXI_NOVA_ENABLE_SVE=ON` 编译；如果需要显式开启，也可以设置：

```bash
FUXI_NOVA_PHASE5A_ENABLE_SVE=1
```

判断方式：

- 先看 `math_only`：如果 `sve_poly_exp5/7` 在 `math_only` 下明显快于标量 `poly_exp5/7`，说明 SVE exp 主体有效。
- 再看 `full`：如果 `math_only` 有收益但 `full` 收益小，说明剩余瓶颈转移到 P packed 写入、bf16 score 转换或 max pass。
- 如果 `sve_poly_exp5` 精度接近标量 `poly_exp5` 且速度明显快于 `float_expf`，才值得考虑生产化；否则 Phase5B 仍应优先生产化 `float_expf`。

## 13. SVE polynomial exp 结果

用户已拉取：

```text
logs_nova/phase5-a/attention_softmax_sve_poly.log
```

运行确认：

```text
sve=1
svcntw=16
threads=36
slices=3072
modes=full,math_only
```

`full` 模式下的 `thread_avg_ms`：

| case | prod_double | float_expf | poly_exp5 | poly_exp7 | sve_poly_exp5 | sve_poly_exp7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `nomask` | 473.603ms | 449.141ms | 457.990ms | 521.540ms | 164.090ms | 171.858ms |
| `odd_mix` | 444.855ms | 421.913ms | 430.217ms | 489.591ms | 154.364ms | 161.678ms |
| `masked` | 242.317ms | 229.554ms | 233.922ms | 265.574ms | 85.915ms | 89.946ms |

相对 `float_expf/full` 和 `prod_double/full` 的 speedup：

| case | sve_poly_exp5 vs float | sve_poly_exp7 vs float | sve_poly_exp5 vs double |
| --- | ---: | ---: | ---: |
| `nomask` | 2.74x | 2.61x | 2.89x |
| `odd_mix` | 2.73x | 2.61x | 2.88x |
| `masked` | 2.67x | 2.55x | 2.82x |

`math_only` 模式下，`sve_poly_exp5` 相对标量 `poly_exp5` 也有稳定收益：

| case | poly_exp5 math_only | sve_poly_exp5 math_only | speedup |
| --- | ---: | ---: | ---: |
| `nomask` | 400.502ms | 126.143ms | 3.18x |
| `odd_mix` | 376.152ms | 118.695ms | 3.17x |
| `masked` | 203.999ms | 65.805ms | 3.10x |

正确性：

| impl | case | nonfinite | max_abs | rmse | max_rel | row_sum_max_abs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `sve_poly_exp5` | `nomask` | 0 | `1.043e-07` | `2.823e-09` | `3.094e-06` | `3.328e-07` |
| `sve_poly_exp5` | `masked` | 0 | `1.602e-07` | `5.379e-09` | `3.100e-06` | `2.666e-07` |
| `sve_poly_exp7` | `nomask` | 0 | `1.118e-08` | `4.660e-10` | `8.936e-07` | `3.128e-07` |
| `sve_poly_exp7` | `masked` | 0 | `2.235e-08` | `7.175e-10` | `8.677e-07` | `3.144e-07` |

判断：

- 没有发现 softmax probability 层面的正确性问题：`nonfinite=0`，`sve_poly_exp5` 最大绝对误差仍在 `1e-7` 量级，`sve_poly_exp7` 在 `1e-8` 量级。
- `sve_poly_exp5` 已经明显优于 `float_expf` 和标量 polynomial。生产相关的 `odd_mix/full` 中，`sve_poly_exp5=154.364ms`，相比 `float_expf=421.913ms` 为 `2.73x`。
- `sve_poly_exp7` 更准但略慢。若只看 softmax probability，它的误差比 `float_expf` 还小；但这主要是当前向量求和和归一化顺序带来的观测结果，不能简单理解为数学上一定更准。
- 和之前 `fast_exp_bits` 对比，`sve_poly_exp5` 在 `odd_mix/full` 中约 `154ms`，之前 `fast_exp_bits` 约 `222ms`，而且误差从 `1e-3` 量级降到 `1e-7` 量级。因此 `sve_poly_exp5` 在这个 microbench 中已经支配 `fast_exp_bits`。
- 当前 check 只验证 synthetic score 下的 softmax probability，不等价于生产 full-flow dump 对拍。接入生产后仍需要用 Stage10-C dump 做最终输出校验。

下一步建议：

- 优先把 `sve_poly_exp5` 作为 Phase5B 生产候选接入 FlashAttention online softmax，并保留编译/运行开关。
- 接入后先跑 1p NUMA8，再跑 8p NUMA8-15，重点观察 `attention_core/softmax` 是否按 microbench 预期下降。
- 如果生产收益小于预期，再回头拆分 `tile_max`、bf16 score 转换和 `P_packed` scatter；如果生产收益接近预期，后续再考虑把 P 写入/PV 进一步融合。
