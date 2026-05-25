# Phase10A：HBM/DDR 用量统计与全参数进 HBM 可行性

## 数据来源

Phase10A 稳定脚本本次拉取的日志中：

```text
logs_nova/phase10-a/stable-1p-np1-numa8.log
logs_nova/phase10-a/stable-8p-np8-numa8-15.log
logs_nova/phase10-a/stable-16p-np16-numa0-15.log
```

运行配置正确，但 `memory_report=0`，因此没有直接输出 per-buffer memory detail。这里用两类数据对齐统计：

- `logs_nova/phase9-b/base-1p-check.log`：与当前稳定路径相同的主要开关，且开启了 `memory_report=1`。
- `src/app/fuxi_nova_one_step.cpp`：按当前 `OneStepWorkspace`、`OneStepAssets` 和输入输出 buffer 的静态 shape 复原常驻容量。

Phase10A 稳定运行结果：

| 运行 | NUMA | wall avg | rank min | rank max | correctness |
| --- | --- | ---: | ---: | ---: | --- |
| 1p | `8` | `21.547s` | `21.547s` | `21.547s` | final check 通过，`RMSE/ref_std=0.008910378%` |
| 8p | `8-15` | `24.037s` | `23.878s` | `24.315s` | rank checksum 一致 |
| 16p | `0-15` | `23.814s` | `22.788s` | `24.807s` | rank checksum 一致 |

## 当前每 rank 内存用量

当前稳定路径的 workspace 统计：

```text
workspace logical       = 8777.221 MiB
workspace physical cap  = 3878.915 MiB
DDR workspace cap       = 486.915 MiB
HBM workspace cap       = 3392.000 MiB
HBM logical tensors     = 8290.306 MiB
```

注意：

- `logical` 是所有具名 tensor 按语义大小求和。
- `physical cap` 是实际分配容量。
- HBM logical 远大于 HBM physical 是正常现象，因为多个生命周期不重叠的 tensor 被 alias 到同一组 HBM slot。

按常驻物理容量估算，当前每 rank 大致为：

| 类别 | Tier | MiB | 说明 |
| --- | --- | ---: | --- |
| DIDA input/output + forcing | DDR | `3512.1` | `input70 f32`、`output70 f32`、`forcing2 f32` |
| resident weights | DDR | `2249.0` | 30 block 的 packed attention/FFN/AdaLN 权重、patch/const/deconv/final/timestep 权重 |
| const/mask/RoPE assets | DDR | `695.1` | `const_input`、`channel_mask85`、RoPE cos/sin、shift mask 等 |
| DDR workspace | DDR | `486.9` | `h0`、`const_im2col`、attention scratch、SME scratch、fused FFN scratch |
| HBM workspace physical | HBM | `3392.0` | L0/L1/H0/H1/H2/STATE/WEIGHT slots |

合计：

```text
DDR resident estimate = 6943.0 MiB
HBM physical capacity = 3392.0 MiB
```

图：

![Phase10A memory tier usage](figures/phase10a_memory_tier_usage.svg)

## 全参数直接常驻 HBM 是否可行

结论：**在当前 memory plan 下不可行**。

原因很直接：

```text
单 NUMA HBM 容量             = 4096 MiB
当前 HBM workspace physical  = 3392 MiB
当前 HBM 剩余                = 704 MiB
全部 resident weights        = 2249 MiB
放入后 HBM 需求              = 3392 + 2249 = 5641 MiB
超出                         = 1545 MiB
```

其中最大的参数来源是 30 个 Swin block：

```text
单 block resident weights ≈ 72.041 MiB
30 blocks resident weights ≈ 2161.230 MiB
```

单 block 主要分解：

| 参数 | MiB/block |
| --- | ---: |
| QKV packed | `13.5` |
| Wo packed | `4.5` |
| W1/W3/W2 packed | `36.0` |
| AdaLN weight | `18.0` |
| norm/bias/modulation | `<0.1` |

因此，“全部参数进 HBM”的直接版本会把当前已经很紧的 HBM workspace 挤爆。

## 可行的后续策略

当前最合理的策略仍然是 **staging，而不是 full residency**：

- 保留当前 `64 MiB` HBM `WEIGHT` slot，只把当前 block 的 FFN 和 Attention packed weights 搬进 HBM。
- 如果继续研究 HBM 权重策略，优先做双缓冲或异步预取，而不是一次性把 30 block 全部放入 HBM。
- 若要让“全参数进 HBM”变得可能，必须先重构 HBM workspace，至少释放约 `1.55 GiB`。可选方向包括去掉 `patch_im2col` 物化、deconv GEMM tiled scatter、缩小或延迟 `L0` 大 slot，但这会侵入当前稳定路径，短期风险较高。

一个理论边界：

- 如果完全消除 `L0=1536 MiB` 的常驻需求，HBM 可用余量会从 `704 MiB` 增加到 `2240 MiB`。
- 全部 resident weights 是 `2249 MiB`，仍然几乎贴着 `4 GiB` 上限，没有留 allocator、alignment、临时 buffer 和安全余量。
- 所以即使做 L0 重构，“全参数常驻 HBM”也不是一个稳健方案。

建议论文叙述：

- 当前 Nova 的 HBM 设计亮点不是“把模型全塞进 HBM”，而是“通过生命周期 alias 把 `8.29 GiB` 的热 workspace logical tensors 压缩到 `3.392 GiB` HBM physical slots，并用 `64 MiB` weight staging 对热权重做按 block 搬运”。
- 这比 full-weight residency 更符合单 NUMA `4 GiB` HBM 的容量约束，也更能解释为什么 8p/16p 下 HBM 有收益。

## Staging 开销与异步预取必要性

当前稳定路径每个 block 的 staging 数据量：

```text
Attention staging = QKV packed 13.5 MiB + Wo packed 4.5 MiB = 18 MiB/block
FFN staging       = W1/W3/W2 packed = 36 MiB/block
30 blocks total   = 540 MiB attention + 1080 MiB FFN = 1620 MiB
```

当前 Phase10A 稳定日志中的实际 staging wall：

| 运行 | Attention staging | FFN staging | total staging | wall | share |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1p | `70.1ms` | `122.9ms` | `193.0ms` | `21.547s` | `0.90%` |
| 8p avg | `83.4ms` | `147.3ms` | `230.7ms` | `24.037s` | `0.96%` |
| 16p avg | `86.6ms` | `148.4ms` | `235.0ms` | `23.814s` | `0.99%` |

等价拷贝带宽估算：

| 运行 | Total staging bandwidth |
| --- | ---: |
| 1p | `8.20 GiB/s` |
| 8p avg | `6.86 GiB/s` |
| 16p avg | `6.73 GiB/s` |

之前 Phase3D 的异步 FFN prefetch 结果显示：

| 路径 | 8p wall avg | FFN stage/prefetch avg | wait avg | 结论 |
| --- | ---: | ---: | ---: | --- |
| sync stage | `45.229s` | `133.7ms` | `0ms` | 同步 staging 已经不是主瓶颈 |
| prefetch sync | `45.678s` | `146.5ms` | `~0ms` | 没有收益 |
| prefetch async | `45.494s` | `131.7ms` | `4.0ms` | wait 很小，但 end-to-end 没有稳定收益 |

判断：

- 现在 staging 总量不到 `1% wall`，即使被完美隐藏，理论收益上限也只有 `0.19-0.24s`。
- 旧异步预取没有带来 wall 收益；当时的 submit/copy 计时口径也显示它没有形成有效的端到端重叠。
- 当前源码中的 async submit 已经是 mutex + notify 的轻量形式，若重测可能比旧版健康，但收益上限依然太小。
- 因此，短期不建议把异步预取作为主优化方向。保留同步 staging 更简单、稳定、可解释。

如果后续为了论文完整性做 ablation，可以只做一个受控实验：

```text
FFN + Attention 双缓冲 staging / prefetch
HBM WEIGHT slot: 64 MiB -> 128 MiB
目标：证明 wait 接近 0，且 wall 至少稳定下降 0.15s 以上
```

若达不到这个阈值，就应维持当前同步 staging。
