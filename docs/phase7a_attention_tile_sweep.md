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
FUXI_NOVA_PHASE7A_CHECK_TILES="128 320" \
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
