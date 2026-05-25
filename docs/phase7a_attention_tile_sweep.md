# Phase 7A：FlashAttention KV Tile Sweep

## 目标

截至 Phase6C-D，当前最佳 8p 主路径中 Attention/block 已重新成为 block 内最大项：

```text
Attention/block avg = 390.657ms
FFN/block avg       = 321.261ms
```

Phase7A 不直接替换默认生产路径，而是做一个低风险 ablation：

- Q tile 继续固定为 `128`，保持 SME GEMM 的 M 维行为不变。
- KV tile 从原先固定 `128` 改为运行时可选：`64/128/256/320/640`。
- 默认值仍是 `128`，因此不开新参数时历史路径完全保持不变。
- 在 shifted odd block 的 mask 场景下，如果某个 Q/KV tile 完全没有有效列，则提前跳过这个 tile 的 QK、softmax 和 PV。

## 当前 FlashAttention Tile 数据流

单个 `(window, head)` 的 canonical Q/K/V shape：

```text
Q/K/V: [640 padded tokens, 64 head_dim]
有效 token: 625
padding token: 15
```

Phase7A 后的 tile 结构：

```text
Q tile 固定:

Q[640,64]
  |
  +-- Q0 [128,64]
  +-- Q1 [128,64]
  +-- Q2 [128,64]
  +-- Q3 [128,64]
  +-- Q4 [128,64]

KV tile 可选:

K/V[640,64]
  |
  +-- kv_tile=64  -> 10 个 KV tile
  +-- kv_tile=128 ->  5 个 KV tile，历史默认
  +-- kv_tile=256 ->  3 个 KV tile，最后一个 tail tile 为 128
  +-- kv_tile=320 ->  2 个 KV tile
  +-- kv_tile=640 ->  1 个 KV tile
```

允许值：

```text
64, 128, 256, 320, 640
```

`256` 是唯一带 tail 的配置。它的最后一个 KV tile 实际列数为 `128`，packed K/V cache 使用 `kb * head_dim` 作为紧凑偏移，因此不会超过原有 `[640,64]` scratch 容量。

实际每个 tile 的计算：

```text
for qb in 0..640 step 128:
    pack Q[qb:qb+128]
    O_acc[128,64] = 0
    row_max[128] = -inf
    row_sum[128] = 0

    for kb in 0..640 step flash_kv_tile:
        if masked and no valid columns in this Q/KV tile:
            skip QK/softmax/PV
            continue

        packed K/V tile
        S[128,tile_cols] = Q_tile @ K_tile^T
        online softmax writes P directly into A-packed layout
        O_partial[128,64] = P_tile @ V_tile
        O_acc += O_partial, with online max/sum rescale

    O = O_acc / row_sum
```

## Masked Tile Skip 的正确性

shifted odd block 只在最后一行 latitude windows 上有 mask。mask 的语义是：

```text
upper rows attend upper columns
lower rows attend lower columns
```

如果一个 `(qb, kb)` tile 满足：

```text
forall row in Q tile:
    valid_col_range(row) 与 [kb, kb+tile_cols) 没有交集
```

那么这个 tile 对所有 row 的概率贡献都是 0，提前跳过等价于原先：

```text
QK 算出一堆最终会被 mask 掉的 score
softmax 不写任何 probability
PV 被 skipped
```

因此该优化不会改变数值，只减少无效 QK 和无效 softmax 检查。它对偶数 block 没有影响，对奇数 block 中非最后纬度窗口也没有影响。

## Pack Layout 变化

历史默认 `kv_tile=128` 时：

```text
K tile raw:     [128,64]
K^T rowmajor:  [64,128]
K packed B:    pack_b_2way([64,128])

V tile raw:    [128,64]
V packed B:    pack_b_2way([128,64])

P tile:        [128,128]
P packed A:    pack_a_2way([128,128])
```

Phase7A 后只改变 KV tile 的局部列数：

```text
tile_cols = min(flash_kv_tile, 640-kb)

K tile raw:     [tile_cols,64]
K^T rowmajor:  [64,tile_cols]
K packed B:    pack_b_2way([64,tile_cols])

V tile raw:    [tile_cols,64]
V packed B:    pack_b_2way([tile_cols,64])

P tile:        [128,tile_cols]
P packed A:    pack_a_2way([128,tile_cols])
```

`qkv_flash_prepack=1` 的 B2 路径仍固定使用 `128` tile layout。为了避免把两个 layout 混在一起，Phase7A 中：

```text
--flash-qkv-prepack 1 只能搭配 --flash-kv-tile 128
```

当前最佳路径本来就使用：

```text
flash_qkv_prepack=0
flash_kv_cache=1
```

因此 Phase7A 不影响现有最佳主线的 QKV RoPE 输出布局。

## 新增运行选项

生产入口新增：

```text
--flash-kv-tile N
```

脚本环境变量：

```text
FUXI_NOVA_FLASH_KV_TILE=128
```

允许值：

```text
64 128 256 320 640
```

默认值：

```text
128
```

## 运行方法

默认运行 8p NUMA8-15 sweep：

```bash
./scripts/run_phase7a_attention_tile_sweep.sh
```

默认生成：

```text
logs_nova/phase7-a/kv64-8p.log
logs_nova/phase7-a/kv128-8p.log
logs_nova/phase7-a/kv256-8p.log
logs_nova/phase7-a/kv320-8p.log
logs_nova/phase7-a/kv640-8p.log
```

如果要加 1p 最终正确性对拍：

```bash
FUXI_NOVA_PHASE7A_RUN_1P_CHECK=1 \
FUXI_NOVA_PHASE7A_CHECK_TILES="320 640" \
./scripts/run_phase7a_attention_tile_sweep.sh
```

如果只想跑某一个 tile：

```bash
FUXI_NOVA_PHASE7A_KV_TILES="320" \
./scripts/run_phase7a_attention_tile_sweep.sh
```

## 建议分析指标

每组日志重点看：

```text
one_step_summary wall_ms
block_timing_summary attention_avg_ms
attention_core_timing_summary attn_core_wall_avg_ms
attention_core_timing_summary qk_thread_avg_ms
attention_core_timing_summary online_softmax_thread_avg_ms
attention_core_timing_summary pv_gemm_thread_avg_ms
attention_core_timing_summary flash_kv_tiles_avg
attention_core_timing_summary flash_active_pv_tiles_avg
attention_core_timing_summary flash_skipped_pv_tiles_avg
```

预期趋势：

- `kv_tile=64`：tile 数增加，QK/PV 小 GEMM 次数更多，可能增加 kernel 调用和 online softmax 循环开销。
- `kv_tile=128`：当前默认，作为对照。
- `kv_tile=320`：tile 数从 5 降到 2，可能降低 tile loop/softmax 管理开销，但每个 tile 的 P-packed 写入工作集更大。
- `kv_tile=640`：退化为每个 Q tile 对完整 KV，一次 tile 的工作集最大，可能更接近 materialized 的 cache 压力。

判断标准不是只看 Attention core wall，也要看最终 one-step wall。若最优 tile 只在 isolated core 中快，但全流程因 cache/HBM 干扰变慢，则不应接入默认路径。

## 目标机结果

日志：

```text
logs_nova/phase7-a/kv64-8p.log
logs_nova/phase7-a/kv128-8p.log
logs_nova/phase7-a/kv256-8p.log
logs_nova/phase7-a/kv320-8p.log
logs_nova/phase7-a/kv640-8p.log
```

结果图：

![Phase7A KV tile sweep](figures/phase7a_attention_kv_tile_sweep.svg)

汇总：

| KV tile | 8p wall avg | rank range | block chain | Attention/block | Core wall | Softmax thread | Online exp/write | QK thread | PV thread | FFN/block | KV tiles | active/skipped |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | `26.538s` | `26.393-26.649s` | `24.774s` | `427.110ms` | `284.561ms` | `221.382ms` | `219.866ms` | `10.630ms` | `19.124ms` | `329.753ms` | `153600` | `150144/3456` |
| 128 | `25.560s` | `25.456-25.649s` | `23.797s` | `393.668ms` | `250.538ms` | `198.893ms` | `197.524ms` | `10.757ms` | `15.229ms` | `331.026ms` | `76800` | `75264/1536` |
| 256 | `25.102s` | `25.003-25.145s` | `23.330s` | `377.409ms` | `233.564ms` | `188.281ms` | `186.952ms` | `11.036ms` | `12.907ms` | `331.633ms` | `46080` | `45312/768` |
| 320 | `24.771s` | `24.520-24.858s` | `22.978s` | `368.754ms` | `225.446ms` | `182.554ms` | `181.242ms` | `10.530ms` | `11.968ms` | `328.656ms` | `30720` | `30336/384` |
| 640 | `24.553s` | `24.412-24.690s` | `22.808s` | `365.551ms` | `222.843ms` | `176.650ms` | `175.262ms` | `12.688ms` | `11.540ms` | `325.707ms` | `15360` | `15360/0` |

所有 8p 日志都满足：

```text
nonfinite_dida_output=0
同一日志内各 rank checksum 一致
```

但本轮没有开启最终 reference dump 对拍，因此 checksum 只能证明 rank 间确定性，不能单独证明与 Stage10-C 参考输出的误差。不同 KV tile 的 checksum 不同是预期现象：online softmax 的 tile 切分改变了 max/sum rescale 和 `P@V` partial accumulation 的顺序，BF16 输入、FP32 累加和 fast exp 近似会产生小的非结合性差异。

补充 1p final reference check 日志：

```text
logs_nova/phase7-a/kv320-1p-check.log
logs_nova/phase7-a/kv640-1p-check.log
```

性能汇总：

| KV tile | 1p wall | block chain | Attention/block | Core wall | Softmax thread | QK thread | PV thread | FFN/block |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 320 | `22.187s` | `21.052s` | `350.028ms` | `218.384ms` | `177.406ms` | `10.576ms` | `12.383ms` | `289.695ms` |
| 640 | `21.970s` | `20.819s` | `343.050ms` | `211.125ms` | `170.587ms` | `11.098ms` | `11.497ms` | `288.472ms` |

最终 DIDA 输出对 Stage10-C reference dump：

| KV tile | nonfinite | checksum | max abs | mean abs | RMSE | RMSE/ref std | mean rel |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 320 | `0` | `3247748041.652612` | `882.718750` | `0.538579` | `3.667685` | `0.008931153%` | `4.764870%` |
| 640 | `0` | `3247754114.622570` | `882.718750` | `0.536205` | `3.659154` | `0.008910378%` | `4.497604%` |

解读：

- `kv_tile=320` 和 `640` 都通过最终输出对拍，没有 NaN/Inf。
- `kv_tile=640` 在 1p 下也略快：wall `22.187s -> 21.970s`，约 `0.217s`，Attention/block `350.028ms -> 343.050ms`。
- `kv_tile=640` 的最终误差也略小：`rmse/ref_std=0.008910378%`，与 Phase6C-D 最佳路径约 `0.009%` 的量级一致。
- 因此 8p 性能结论不是以错误数值换来的；`640` 可以作为当前最佳 FlashAttention KV tile。

## 结果判断

核心结论：

- `kv_tile=640` 是本轮最快配置，8p wall `24.553s`，相比默认 `128` 的 `25.560s` 快 `1.007s`，约 `3.94%`。
- Attention/block 从 `393.668ms` 降到 `365.551ms`，约 `7.14%`；Attention core wall 从 `250.538ms` 降到 `222.843ms`，约 `11.05%`。
- 收益几乎全部来自 softmax/PV tile loop 减少：softmax thread 从 `198.893ms` 降到 `176.650ms`，PV thread 从 `15.229ms` 降到 `11.540ms`。
- QK thread 反而从 `10.757ms` 升到 `12.688ms`，说明大 KV tile 的 QK GEMM 形状并非更快；只是 QK 本身占比太小，softmax/PV loop 收益更大。
- masked 空 tile skip 是正确的，但不是主要收益来源。`kv_tile=64` 虽然 skip 了 `3456` 个 tile，仍然最慢；`kv_tile=640` 完全没有 tile-level skip，却最快。

为什么 `640` 没有破坏 FlashAttention 的动机：

- 本模型 window 只有 `640` padded tokens，Q tile 仍是 `128`。
- `S/P` 的活跃 tile 是 `[128,640]`，不是完整 `[640,640]`。
- 粗略估算：`S[128,640]` 约 `160KiB`，`P[128,640]` 约 `160KiB`，K/V packed cache 共约 `160KiB`，再加 `O_acc[128,64]` 约 `32KiB`，主活跃集仍接近单核 `768KiB L2` 可容纳范围。
- 因此在 FuXi 这个固定窗口规模下，减少 tile 数比进一步拆小 KV 更重要。

建议：

- 当前 best stack 建议显式设置 `FUXI_NOVA_FLASH_KV_TILE=640`。
- C++ 和通用脚本默认值可以暂时保留 `128`，因为 `128` 是历史兼容路径；后续如果希望默认就是最佳性能路径，再单独做一次默认值切换。
- `kv_tile=320` 与 `640` 的 8p wall 只差 `0.218s`，可以作为保守备选。但当前 1p correctness 和 8p sweep 都支持优先使用 `640`。
- 不建议继续研究更小 tile。`64/128/256` 的趋势已经说明当前瓶颈不是 KV tile cache 容量，而是 online softmax 和 tile loop 的重复开销。
