# Phase 7B：FlashAttention Single-KV-Tile 专用路径

## 背景

Phase7A 的 KV tile sweep 说明：

```text
kv_tile=640 是当前最快配置
```

这意味着在 FuXi 当前窗口规模下，KV 方向继续切分并没有带来收益。更准确地说，当前最优点不是完全不做分块，而是：

```text
Q tile = 128
KV tile = 640
active S/P tile = [128, 640]
```

由于单窗口只有 `640` padded tokens，`[128,640]` 的 score/probability tile 仍然处在单核 `768KiB L2` 可以接受的工作集范围内；继续把 KV 切成 `128/256/320` 会增加 online softmax 分段、tile loop 和 PV 调用次数，收益抵不过控制开销。

## 目标

Phase7B 不再继续 sweep KV tile，而是针对 Phase7A 胜出的 `kv_tile=640` 做专用路径：

- 保留 Q 方向 `128` 分块。
- KV 方向视为 single tile。
- 删除通用 online multi-tile softmax 的跨 tile `old_max/new_max/alpha` rescale 逻辑。
- 把 no-mask 和 shifted last-row mask 两种 softmax 行路径拆开，减少内层循环中的通用判断。
- 仍然写未归一化的 `P` 到 A-packed layout，然后执行 `P@V`，最后按 `row_sum` 归一化输出，尽量保持 Phase7A 的数值行为。

## 触发条件

当前实现自动触发 single-KV fast path：

```text
use_flash_attention = true
flash_kv_tile = 640
qkv_flash_packed = false
```

当前 best stack 本来就是：

```text
FUXI_NOVA_FLASH_ATTENTION=1
FUXI_NOVA_FLASH_QKV_PREPACK=0
FUXI_NOVA_FLASH_KV_CACHE=1
FUXI_NOVA_FLASH_KV_TILE=640
```

因此 Phase7B 不需要新增运行参数。`kv_tile=64/128/256/320` 仍然走 Phase7A 的通用 multi-tile online softmax 路径。

## 数据流

通用 multi-tile 路径：

```text
for Q tile [128,64]:
    row_max = -inf
    row_sum = 0
    O_acc = 0

    for KV tile:
        S_tile = Q @ K_tile^T
        new_max = max(old_max, tile_max)
        O_acc *= exp(old_max - new_max)
        P_tile = exp(S_tile - new_max)
        row_sum = row_sum * alpha + sum(P_tile)
        O_acc += P_tile @ V_tile

    O = O_acc / row_sum
```

Phase7B single-KV path：

```text
pack K/V once per (window, head)

for Q tile [128,64]:
    S = Q @ K^T                 # [128,640]
    P = exp(S - row_max)         # 写入 A-packed layout，仍未除 row_sum
    O_partial = P @ V
    O = O_partial / row_sum
```

这个路径数学上是 single tile online softmax 的退化形式；因为只有一个 KV tile，所以不需要跨 tile rescale。

## 偶数块与奇数块路径

Attention core 内真正影响 softmax 语义的是是否需要 last-row shifted mask：

- 偶数 block：没有 shift，所有窗口走 no-mask 路径。
- 奇数 block：输入已经在 core 外完成 shift；非最后纬度窗口仍然走 no-mask 路径。
- 奇数 block 的最后一行纬度窗口：走 shifted last-row mask 路径。

因此 Phase7B 在 core slice 层拆成两条 softmax 行路径：

```text
no-mask:
    col_begin = 0
    col_end = 625

shifted-last-row-mask:
    upper rows: col_begin = 0,         col_end = split_token
    lower rows: col_begin = split_token, col_end = 625
```

这样做比复制整条 Attention pipeline 更低风险，因为 QKV projection、RoPE、WO projection、shift/unshift 仍然使用原生产路径，只有 FlashAttention core 内的 softmax/PV 组织方式改变。

## 实现范围

核心代码：

```text
src/model/sme_model.cpp
```

新增逻辑：

- `run_attention_slice_flash_single_kv_tile()`：`kv_tile=640` 专用 attention slice。
- `run_flash_softmax_rows_single_tile_nomask()`：无 mask 行 softmax。
- `run_flash_softmax_rows_single_tile_shifted_last_row()`：奇数块最后纬度窗口的 shifted mask 行 softmax。
- `run_flash_softmax_row_single_tile_*()`：分别支持 `prod_double`、`sve_poly_exp5`、`sve_poly_exp7`、`sve_fexpa_exp2`。

## 运行方法

默认运行 8p 性能和 1p 最终 correctness：

```bash
./scripts/run_phase7b_attention_single_tile.sh
```

默认输出：

```text
logs_nova/phase7-b/single-kv640-a2-8p.log
logs_nova/phase7-b/single-kv640-a2-1p-check.log
```

如果需要复现第一次 direct-finalize 实验，可以显式指定旧 tag：

```bash
FUXI_NOVA_PHASE7B_LOG_TAG=single-kv640 \
./scripts/run_phase7b_attention_single_tile.sh
```

只跑 1p correctness：

```bash
FUXI_NOVA_PHASE7B_RUN_8P=0 \
FUXI_NOVA_PHASE7B_RUN_1P_CHECK=1 \
./scripts/run_phase7b_attention_single_tile.sh
```

只跑 8p 性能：

```bash
FUXI_NOVA_PHASE7B_RUN_8P=1 \
FUXI_NOVA_PHASE7B_RUN_1P_CHECK=0 \
./scripts/run_phase7b_attention_single_tile.sh
```

## 预期观察指标

重点看：

```text
one_step wall_ms
attention_avg_ms
attention_core_wall_avg_ms
softmax_thread_avg_ms
online_softmax_thread_avg_ms
pv_accumulate_thread_avg_ms
finalize_thread_avg_ms
nonfinite_dida_output
rmse/ref_std
```

预期：

- `softmax_thread_avg_ms` 应该下降，因为删除了单 tile 下多余的 online rescale。
- `pv_accumulate_thread_avg_ms` 应该接近 `0`，因为 single tile 不需要 `O_acc += O_partial`。
- `finalize_thread_avg_ms` 仍然存在，因为当前为了贴近 Phase7A 数值路径，仍然在 `P@V` 后除以 `row_sum`。
- 最终 `rmse/ref_std` 应继续维持在约 `0.009%` 量级。

## 目标机结果

日志：

```text
logs_nova/phase7-b/single-kv640-8p.log
logs_nova/phase7-b/single-kv640-1p-check.log
```

对比基线：

```text
logs_nova/phase7-a/kv640-8p.log
logs_nova/phase7-a/kv640-1p-check.log
```

结果图：

![Phase7B single tile breakdown](figures/phase7b_single_tile_breakdown.svg)

1p final check：

| 路径 | wall | block chain | Attention/block | Core wall | Softmax thread | PV total | PV accumulate | Finalize | FFN/block | RMSE/ref std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase7A `kv640` | `21.970s` | `20.819s` | `343.050ms` | `211.125ms` | `170.587ms` | `11.497ms` | `0.626ms` | `2.285ms` | `288.472ms` | `0.008910378%` |
| Phase7B single-KV | `21.770s` | `20.642s` | `342.039ms` | `210.603ms` | `164.646ms` | `17.034ms` | `0.000ms` | `8.476ms` | `283.614ms` | `0.008910378%` |

8p rank average：

| 路径 | wall avg | rank range | block chain | Attention/block | Core wall | Softmax thread | PV total | PV accumulate | Finalize | FFN/block |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase7A `kv640` | `24.553s` | `24.412-24.690s` | `22.808s` | `365.551ms` | `222.843ms` | `176.650ms` | `11.540ms` | `0.711ms` | `2.363ms` | `325.707ms` |
| Phase7B single-KV | `24.280s` | `23.980-24.574s` | `22.587s` | `364.405ms` | `222.965ms` | `172.742ms` | `16.894ms` | `0.000ms` | `8.852ms` | `319.780ms` |

正确性：

```text
nonfinite_dida_output=0
checksum_dida_output=3247754114.622570
rmse/ref_std=0.008910378%
```

Phase7B 和 Phase7A `kv640` 的最终 checksum 与 `rmse/ref_std` 完全一致，说明 single-KV 专用路径没有引入新的数值偏差。

## 结果判断

Phase7B 的结论是混合的：

- softmax 专用化方向是有效的。1p softmax thread `170.587ms -> 164.646ms`，下降 `5.941ms/block`；8p rank average `176.650ms -> 172.742ms`，下降 `3.908ms/block`。
- `pv_accumulate_thread_avg_ms` 如预期降为 `0`，说明 single tile 路径确实去掉了 `O_acc += O_partial`。
- 但是 finalize 明显回退。1p finalize `2.285ms -> 8.476ms`；8p finalize `2.363ms -> 8.852ms`。
- 因此 Attention core wall 基本没有收益：1p `211.125ms -> 210.603ms` 只快 `0.522ms/block`；8p `222.843ms -> 222.965ms` 还略慢 `0.122ms/block`。
- 8p wall 从 `24.553s` 到 `24.280s` 的下降不能完全归因于 Attention core，因为本轮 FFN/block 也从 `325.707ms` 下降到 `319.780ms`，包含机器状态波动。

为什么 finalize 回退：

- Phase7A 通用路径即使只有一个 KV tile，也会先把 `P@V` 的 BF16 partial 转成 FP32 `flash_o_acc`，然后 finalize 只需要对 FP32 accumulator 做 `* inv_sum` 并转回 BF16。
- Phase7B single-KV 路径为了省掉 `flash_o_acc`，直接在 finalize 中读取 BF16 `o_partial`、做 `bf16_to_f32`、乘 `inv_sum`、再 `f32_to_bf16`。
- 这个直接 finalize 循环看起来少了一步，但实际是更难被编译器向量化的 scalar BF16 decode/encode 热循环；它省掉了约 `0.6-0.7ms` 的 accumulate，却额外增加了约 `6.2-6.5ms` 的 finalize。

当前判断：

- Phase7B 不能作为最终优化直接接入 best path。
- 但它证明了删除 single tile online rescale 可以降低 softmax 开销。
- 下一步应做 Phase7B-A2：保留 single-KV softmax 专用路径，但恢复 Phase7A 的 FP32 accumulator/finalize 组织，或者专门写一个 SVE finalize kernel。

建议的 A2 路线：

```text
S = Q @ K^T
P_unscaled = exp(S - row_max) -> A-packed BF16
O_partial = P_unscaled @ V
O_acc_float = bf16_to_f32(O_partial)
O = O_acc_float / row_sum
```

这样会重新引入约 `0.6-0.7ms` 的 `pv_accumulate`，但理论上可以把 finalize 从 `8.5ms` 拉回 `2.3ms` 量级。若 softmax 仍保持 Phase7B 的下降幅度，Attention core 才可能得到可见收益。

## Phase7B-A2：恢复 FP32 accumulator/finalize

第一次 Phase7B 的问题不是 softmax 专用化，而是 single-KV 路径为了省掉 `flash_o_acc`，把 finalize 变成了从 BF16 `o_partial` 直接解码、缩放、编码：

```text
O_partial_bf16 -> bf16_to_f32 -> * inv_sum -> f32_to_bf16
```

这个循环在 `128 * 64` 的小矩阵上执行很多次，标量 BF16 decode/encode 开销比预期更高。A2 做了如下修正：

```text
S = Q @ K^T
P_unscaled = exp(S - row_max) -> A-packed BF16
O_partial_bf16 = P_unscaled @ V
flash_o_acc_f32 = bf16_to_f32(O_partial_bf16)
O = flash_o_acc_f32 / row_sum
```

对应代码仍在：

```text
src/model/sme_model.cpp
```

关键差异：

- 保留 A1 的 no-mask / shifted-last-row-mask single-tile softmax 专用路径。
- `P@V` 后重新把 `o_partial` 转入 `flash_o_acc`。
- finalize 从 FP32 `flash_o_acc` 读取并乘 `inv_sum`，恢复 Phase7A 的快速 finalize 组织。
- `pv_accumulate_thread_avg_ms` 会重新出现，预期约 `0.6-0.7ms/block`。
- `finalize_thread_avg_ms` 预期从 A1 的 `8.5ms/block` 回落到接近 Phase7A 的 `2.3ms/block`。

A2 默认运行日志：

```text
logs_nova/phase7-b/single-kv640-a2-8p.log
logs_nova/phase7-b/single-kv640-a2-1p-check.log
```

运行方式不变：

```bash
./scripts/run_phase7b_attention_single_tile.sh
```

## Phase7B-A2 目标机结果

日志：

```text
logs_nova/phase7-b/single-kv640-a2-8p.log
logs_nova/phase7-b/single-kv640-a2-1p-check.log
```

结果图：

![Phase7B A2 result](figures/phase7b_a2_result.svg)

1p final check：

| 路径 | wall | block chain | Attention/block | Core wall | Softmax thread | PV total | PV accumulate | Finalize | FFN/block | RMSE/ref std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase7A `kv640` | `21.970s` | `20.819s` | `343.050ms` | `211.125ms` | `170.587ms` | `11.497ms` | `0.626ms` | `2.285ms` | `288.472ms` | `0.008910378%` |
| Phase7B A1 direct finalize | `21.770s` | `20.642s` | `342.039ms` | `210.603ms` | `164.646ms` | `17.034ms` | `0.000ms` | `8.476ms` | `283.614ms` | `0.008910378%` |
| Phase7B A2 FP32 accumulator | `21.457s` | `20.325s` | `336.340ms` | `204.852ms` | `164.171ms` | `11.271ms` | `0.450ms` | `2.292ms` | `278.876ms` | `0.008910378%` |

8p rank average：

| 路径 | wall avg | rank range | block chain | Attention/block | Core wall | Softmax thread | PV total | PV accumulate | Finalize | FFN/block |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase7A `kv640` | `24.553s` | `24.412-24.690s` | `22.808s` | `365.551ms` | `222.843ms` | `176.650ms` | `11.540ms` | `0.711ms` | `2.363ms` | `325.707ms` |
| Phase7B A1 direct finalize | `24.280s` | `23.980-24.574s` | `22.587s` | `364.405ms` | `222.965ms` | `172.742ms` | `16.894ms` | `0.000ms` | `8.852ms` | `319.780ms` |
| Phase7B A2 FP32 accumulator | `24.383s` | `24.213-24.553s` | `22.624s` | `361.063ms` | `217.906ms` | `171.702ms` | `11.042ms` | `0.541ms` | `2.444ms` | `323.588ms` |

正确性：

```text
nonfinite_dida_output=0
checksum_dida_output=3247754114.622570
rmse/ref_std=0.008910378%
```

A2 的结果符合预期：

- `finalize_thread_avg_ms` 回到 Phase7A 水平。1p `8.476ms -> 2.292ms`，8p `8.852ms -> 2.444ms`。
- softmax 专用化收益保留。相比 Phase7A，1p softmax `170.587ms -> 164.171ms`，8p `176.650ms -> 171.702ms`。
- Attention core 得到实质收益。相比 Phase7A，1p core `211.125ms -> 204.852ms`，下降 `6.273ms/block`；8p core `222.843ms -> 217.906ms`，下降 `4.938ms/block`。
- 最终输出 checksum 和 RMSE 与 Phase7A 完全一致，说明 A2 只是执行组织优化，没有引入新数值误差。

当前判断：

- Phase7B-A2 可以作为当前 best path 的 Attention core 实现。
- 它证明了 `kv_tile=640` 并不是“放弃缓存亲和性”，而是在 `Q tile=128` 的前提下，KV 方向继续切分属于 over-tiling；针对 single-KV 形态写专用 softmax/finalize 才是更合理的优化。
- 后续如果继续优化 Attention，优先级应放在 softmax 行内进一步向量化/减少 P-packed 写入，而不是继续切 KV tile。
