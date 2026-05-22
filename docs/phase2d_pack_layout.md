# Phase 2D Pack Layout 说明

本文解释当前 Attention core 中的 pack 方式，以及 Phase2D FlashAttention v0 加入 `128x128` 分块之后 layout 如何变化。

配套示意图：

```text
docs/figures/phase2d_pack_layout.svg
```

## 1. 结论

Flash v0/B1 没有引入新的 SME pack 格式。Q/K/V 仍然使用同一套 primitive：

```cpp
pack_a_2way(a, out, m, k)
pack_b_2way(b, out, k, n)
```

P tile 在 Phase2D-B1 后不再调用 `pack_a_2way(P_tile)`，而是由 online softmax 直接写入等价的 A-pack layout。Phase2D-B2 继续使用同一套 SME pack 格式，但把 Flash Q/K/V tile pack 从 attention core 前移到 RoPE 阶段，RoPE 直接生成 tile-packed Q/K/V。Phase2D-B3 回到 canonical RoPE 输出，并在 Flash core 内缓存 K/V packed tile；由于目标机反馈仍有退化风险，B3 当前只作为显式 ablation。

主要变化在于 pack 的粒度：

```text
materialized:
  每个 window-head slice 一次性 pack 完整 [640,64] Q、[64,640] K^T、[640,64] V。

flash-v0 after B1:
  每个 window-head slice 拆成 5 个 Q tile 和 5 个 K/V tile。
  Q tile: [128,64]
  K tile for QK: [64,128]
  V tile for PV: [128,64]
  P tile: online softmax 直接生成 A-packed [64,128,2]

flash-B2:
  RoPE 阶段直接输出 Q/K/V tile-packed layout。
  Attention core 直接取 tile 指针，不再重复 pack Q/K/V。

flash-B3:
  RoPE 仍输出 canonical Q/K/V。
  Flash core 每个 window-head slice 先缓存 5 个 K/V packed tile。
  Q tile 复用缓存的 K/V tile。
```

因此 Flash v0/B1 的 layout 本质不新，但 Q/K/V pack 调度更频繁。Phase2D-A 日志中 `input_pack_thread_avg` 从 materialized 的约 `10.5 ms` 增到 Flash v0 的约 `35.1 ms`，就是这个原因。Phase2D-B1 只消除 P tile 的二次 pack，不消除 K/V 重复 pack；Phase2D-B2 尝试把 Q/K/V pack 前移到 RoPE，但实测失败；Phase2D-B3 改为在 Flash core 内缓存 K/V tile。

## 2. SME 2-way pack primitive

### 2.1 `pack_a_2way`: A 矩阵按 K 维两列交错

输入 `A[m,k]` 是普通 row-major：

```text
A row-major, m=4, k=4

          k0  k1  k2  k3
row0      a00 a01 a02 a03
row1      a10 a11 a12 a13
row2      a20 a21 a22 a23
row3      a30 a31 a32 a33
```

`pack_a_2way` 输出顺序是：

```text
pair(k0,k1):
  row0: a00 a01
  row1: a10 a11
  row2: a20 a21
  row3: a30 a31

pair(k2,k3):
  row0: a02 a03
  row1: a12 a13
  row2: a22 a23
  row3: a32 a33
```

线性内存为：

```text
a00 a01  a10 a11  a20 a21  a30 a31  a02 a03  a12 a13  a22 a23  a32 a33
```

也就是说，A pack 是：

```text
out[pair, row, lane2]
```

其中 `lane2` 对应同一个 K-pair 的两个 bf16 元素。这是为了配合 SME `bf16 -> fp32` 外积的两路交替累加。

### 2.2 `pack_b_2way`: B 矩阵按 K 维两行交错

输入 `B[k,n]` 是普通 row-major：

```text
B row-major, k=4, n=4

          col0 col1 col2 col3
k0        b00  b01  b02  b03
k1        b10  b11  b12  b13
k2        b20  b21  b22  b23
k3        b30  b31  b32  b33
```

`pack_b_2way` 输出顺序是：

```text
pair(k0,k1):
  col0: b00 b10
  col1: b01 b11
  col2: b02 b12
  col3: b03 b13

pair(k2,k3):
  col0: b20 b30
  col1: b21 b31
  col2: b22 b32
  col3: b23 b33
```

线性内存为：

```text
b00 b10  b01 b11  b02 b12  b03 b13  b20 b30  b21 b31  b22 b32  b23 b33
```

也就是说，B pack 是：

```text
out[pair, col, lane2]
```

这对应“B 两行主序”。注意这里的“行”是 GEMM 的 K 维，不一定是原始张量的 token 维。

## 3. Attention 输入的 canonical layout

进入 attention core 时，`Q/K/V` 已经是：

```text
Q/K/V: [windows, heads, padded_tokens, head_dim]

当前常量：
  windows       = 128
  heads         = 24
  valid tokens  = 625
  padded tokens = 640
  head_dim      = 64
```

对某一个 `(window, head)` slice 来说：

```text
Q_slice = Q[window, head, :, :]  -> [640,64] row-major
K_slice = K[window, head, :, :]  -> [640,64] row-major
V_slice = V[window, head, :, :]  -> [640,64] row-major
```

其中行是 token，列是 head_dim。

## 4. Materialized core 的 pack 路径

Materialized core 每个 `(window, head)` slice 做一次完整 attention：

```text
Q [640,64] @ K^T [64,640] -> S [640,640]
softmax(S) -> P [640,640]
P [640,640] @ V [640,64] -> O [640,64]
```

实际 pack：

```text
Q:
  Q_slice [640,64]
    -> pack_a_2way(m=640, k=64)
    -> q_packed [k_pair=32, row=640, lane2]

K for QK:
  K_slice [640,64]
    -> transpose to kt_rowmajor [64,640]
    -> pack_b_2way(k=64, n=640)
    -> kt_packed [k_pair=32, col_token=640, lane2]

V for PV:
  V_slice [640,64]
    -> pack_b_2way(k=640, n=64)
    -> v_packed [token_pair=320, col_dim=64, lane2]

P for PV:
  P [640,640]
    -> pack_a_2way(m=640, k=640)
    -> p_packed [token_pair=320, row=640, lane2]
```

对应代码：

```text
src/model/sme_model.cpp
  prepare_attention_slice_inputs()
  run_attention_slice()
```

这个路径的特征是：

```text
优点：每个 slice 的 Q/K/V 只 pack 一次，大 GEMM 调用少。
缺点：S/P/P_packed 都是 [640,640]，每个都是 800 KiB BF16，局部 scratch 很大。
```

## 5. Flash v0 的 pack 路径

Flash v0 对每个 `(window, head)` slice 做：

```text
for qb in 0,128,256,384,512:
  pack Q_tile [128,64]
  initialize m[128], l[128], O_acc[128,64]

  for kb in 0,128,256,384,512:
    pack K_tile for QK
    pack V_tile for PV
    Q_tile @ K_tile^T -> S_tile [128,128]
    online softmax update -> P_tile A-packed [64,128,2]
    P_tile @ V_tile -> O_partial [128,64]
    accumulate O_partial into O_acc

  write O_tile [128,64]
```

实际 pack：

```text
Q tile:
  Q[qb:qb+128, :] [128,64]
    -> pack_a_2way(m=128, k=64)
    -> q_packed [k_pair=32, row=128, lane2]

K tile for QK:
  K[kb:kb+128, :] [128,64]
    -> transpose to kt_rowmajor [64,128]
    -> pack_b_2way(k=64, n=128)
    -> kt_packed [k_pair=32, col_token=128, lane2]

V tile for PV:
  V[kb:kb+128, :] [128,64]
    -> pack_b_2way(k=128, n=64)
    -> v_packed [token_pair=64, col_dim=64, lane2]

P tile for PV after B1:
  online softmax computes logical P_tile[row, col]
    -> direct write to p_packed[(col / 2), row, (col % 2)]
    -> p_packed [token_pair=64, row=128, lane2]
```

对应代码：

```text
src/model/sme_model.cpp
  pack_flash_q_tile()
  pack_flash_k_tile()
  pack_flash_v_tile()
  run_attention_slice_flash()
```

直接写 P-packed 的 offset 是：

```cpp
packed_offset = (col / 2) * 2 * Br + 2 * row + (col % 2)
```

当前 `Br=128`，所以：

```cpp
packed_offset = (col >> 1) * 256 + 2 * row + (col & 1)
```

## 6. 为什么 Flash v0 的 pack 统计变化很大

以一个 `(window, head)` slice 为单位：

```text
materialized:
  Q pack:      1 次 [640,64]
  K^T pack:    1 次 [64,640]
  V pack:      1 次 [640,64]
  P pack:      1 次 [640,640]

flash-v0 before B1:
  Q pack:      5 次 [128,64]       总元素量约等于 materialized Q pack
  K^T pack:   25 次 [64,128]       K 会被每个 Q tile 重新 pack
  V pack:     25 次 [128,64]       V 会被每个 Q tile 重新 pack
  P pack:     25 次 [128,128]      总元素量约等于 materialized P pack

flash-v0 after B1:
  Q pack:      5 次 [128,64]
  K^T pack:   25 次 [64,128]
  V pack:     25 次 [128,64]
  P pack:      0 次，softmax 直接写 A-packed layout
```

Phase2D-A 日志中看到：

```text
1p materialized -> flash-v0:
  input_pack_thread_avg: 10.482 -> 35.131 ms
  p_pack_thread_avg:     33.760 -> 19.779 ms
```

解释：

- `input_pack` 变慢是合理的，因为 K/V tile 被重复 pack 了 5 倍。
- `p_pack` 反而变快，是因为总元素量差不多，但 Flash v0 每次处理 `128x128` 小 tile，更容易留在 cache 中。
- `qk` 变快、`softmax` 变快，也说明 tile 工作集变小带来了一些 cache locality 收益。
- 1p 下这些收益被重复 K/V pack 和其他模块波动抵消；8p 下 active working set 降低更有价值，所以 Flash v0 有更明显收益。
- Phase2D-B1 后，`p_pack_thread_avg` 应接近 0；新增写入成本会被计入 `softmax_thread_avg`，因为 packed 概率是在 softmax 循环中直接生成的。

## 7. Flash B2：RoPE 直接输出 Q/K/V tile-packed

B2 不改变 FlashAttention 的数学流程，只改变 Q/K/V 的生产者 layout。

在 B1 中，RoPE 输出仍是 canonical：

```text
Q/K/V canonical:
  [window, head, token=640, dim=64]
```

然后 Flash core 内部对每个 `(qb,kb)` 做：

```text
Q_tile pack: 5 次
K_tile pack: 25 次
V_tile pack: 25 次
```

B2 改成：

```text
Q/K/V projection -> RoPE -> Flash tile-packed Q/K/V
                         -> Flash core 直接取 tile 指针
```

实现上不能为了输出连续而直接按 `dim_pair -> token` 扫描完整 `fused_qkv`。这样会让输入读取每个 token 跨 `3*hidden=4608` 个 bf16 元素，目标机实测会退化到约 `18s/block`。当前修正版采用两段式：

```text
fused_qkv token-major 连续读取
  -> per-thread 32-token Q/K/V scratch
  -> 从小 scratch 写入 Flash tile-packed Q/K/V
```

这样大张量读取仍保持局部性，跨步只发生在很小的线程 scratch 上。

但这并不等价于高效。当前 scratch 粒度是 `32 token`，而 Flash tile 是 `128 token`。对 Q/K 的 `[dim_pair, token=128, lane2]` packed layout 来说，每次从 scratch 写回只填一个 tile 的 1/4 token，线性内存上会变成：

```text
dim_pair0: write token 0..31, skip token 32..127
dim_pair1: write token 0..31, skip token 32..127
...
下一轮 token 32..63 再回头填前面留下的空洞
```

因此 B2 虽然减少了 Flash core 内的重复 K/V pack，却把代价转移成了 RoPE 阶段的非连续 packed store。目标机实测 `5~10s/block` 说明这个写入模式当前不可作为生产路径。

生产入口保留两条路径：

```text
FUXI_NOVA_FLASH_ATTENTION=1 FUXI_NOVA_FLASH_QKV_PREPACK=0 FUXI_NOVA_FLASH_KV_CACHE=0  -> Flash 原版/B1
FUXI_NOVA_FLASH_ATTENTION=1 FUXI_NOVA_FLASH_QKV_PREPACK=0 FUXI_NOVA_FLASH_KV_CACHE=1  -> Flash B3
FUXI_NOVA_FLASH_ATTENTION=1 FUXI_NOVA_FLASH_QKV_PREPACK=1                                  -> Flash B2
```

截至当前实测，B2 即使修正大步长读取后仍明显慢于 B1，因此它不是默认生产路径；继续保留主要是为了后续论文/实验中解释“生产者直接输出 packed layout 并不一定更快，必须同时满足读写局部性”。

### 7.1 Q/K packed layout

Q tile 作为 GEMM A，K tile 转置后作为 GEMM B。二者在 Flash B2 中可以用同一个 tile-packed offset，因为 pack 后都是按 head_dim pair 组织：

```text
Q/K tile logical:
  [token=128, dim=64]

Q/K packed:
  [dim_pair=32, token=128, lane2]
```

线性 offset：

```cpp
tile_base + (dim / 2) * 2 * 128 + 2 * local_token + (dim % 2)
```

对应 helper：

```cpp
attention_flash_qk_packed_index(window, head, token, dim)
```

### 7.2 V packed layout

V tile 是 PV GEMM 的 B 矩阵，K 维是 token，所以按 token pair 组织：

```text
V tile logical:
  [token=128, dim=64]

V packed:
  [token_pair=64, dim=64, lane2]
```

线性 offset：

```cpp
tile_base + (local_token / 2) * 2 * 64 + 2 * dim + (local_token % 2)
```

对应 helper：

```cpp
attention_flash_v_packed_index(window, head, token, dim)
```

### 7.3 计时解释变化

B2 后分项解释要调整：

```text
B1/B3:
  rope_pack_ms                = RoPE + canonical Q/K/V write
  input_pack_thread_avg_ms    = Flash core 内 Q/K/V tile pack

B2:
  rope_pack_ms                = RoPE + Flash Q/K/V tile pack
  input_pack_thread_avg_ms    ≈ 0
```

因此 B2 不能只看 `attn_core_input_pack_thread_avg_ms`，必须看：

```text
rope_pack_ms + attn_core_wall_ms
```

如果 `input_pack` 接近 0 但 `rope_pack` 上升很多，说明 pack 前移成功但 layout 写入局部性不足；如果二者合计下降，才是有效优化。

## 8. Phase2D-B3：Flash core 内缓存 K/V tile

B3 保留 B1 的 canonical RoPE 输出，不再让 RoPE 直接生成 Flash-packed Q/K/V。区别只发生在 Flash core 内部。

B1 的内层调度：

```text
for qb in 5 个 Q tile:
  pack Q(qb)
  for kb in 5 个 K/V tile:
    pack K(kb)
    pack V(kb)
    QK -> softmax -> PV
```

每个 `(window, head)` slice 的 pack 次数：

```text
Q: 5
K: 25
V: 25
```

B3 的调度：

```text
for kb in 5 个 K/V tile:
  pack K(kb) -> kt_packed_cache[kb]
  pack V(kb) -> v_packed_cache[kb]

for qb in 5 个 Q tile:
  pack Q(qb)
  for kb in 5 个 K/V tile:
    use kt_packed_cache[kb]
    use v_packed_cache[kb]
    QK -> softmax -> PV
```

每个 slice 的 pack 次数变为：

```text
Q: 5
K: 5
V: 5
```

缓存复用的是每线程已有的 `kt_packed` 和 `v_packed` scratch。二者原本就按完整 `640x64` 容量分配，刚好可以解释为 5 个 `128x64` packed tile：

```text
tile_elements = 128 * 64
kt_packed_cache[tile] = kt_packed + tile * tile_elements
v_packed_cache[tile]  = v_packed  + tile * tile_elements
```

这个方案的意义是：既避免 B2 的 RoPE packed-store 问题，又消除 B1 中 K/V 被每个 Q tile 重复 pack 的冗余。它不是“全链路 producer layout fusion”，而是一个更局部、更可控的 consumer-side cache。

## 9. 当前实现的一个重要限制

当前为了同一个 binary 内保留 `--flash-attention 0/1` fallback，`AttentionScratch` 仍然同时分配：

```text
materialized scratch:
  S [640,640]
  P [640,640]
  P_packed [640,640]

flash scratch:
  O_partial [128,64]
  row_max [128]
  row_sum [128]
  O_acc [128,64]
```

Flash v0 运行时只使用 `S/P/P_packed` 的前 `128x128` tile 区域，但内存分配层面还没有减少 RSS。后续如果要把 memory footprint 作为论文结果，需要做：

```text
FUXI_NOVA_ENABLE_FLASH_ATTENTION_ONLY_SCRATCH
```

或者在 workspace 中按 runtime path 分配不同 scratch。
