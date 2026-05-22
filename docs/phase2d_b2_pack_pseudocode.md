# Phase 2D-B2 Pack 伪代码

本文记录 Phase2D-B2 的核心思路和 pack 伪代码。B2 当前不是生产默认路径，只作为负向 ablation 保留。

## 目标

B1 的 FlashAttention 路径保持 Q/K/V canonical layout：

```text
Q/K/V canonical:
  [window, head, token=640, dim=64]
```

Flash core 内部每个 `(window, head)` 有 5 个 Q tile 和 5 个 K/V tile：

```text
for qb in 0,128,256,384,512:
  pack Q[qb:qb+128]
  for kb in 0,128,256,384,512:
    pack K[kb:kb+128]
    pack V[kb:kb+128]
    QK -> online softmax -> PV
```

因此每个 slice 会 pack：

```text
Q: 5 次
K: 25 次
V: 25 次
```

B2 的目标是让 RoPE 直接生成 Flash tile-packed Q/K/V，使 Flash core 不再做 Q/K/V tile pack：

```text
QKV projection -> RoPE + Flash tile pack -> Flash core 直接取 packed tile pointer
```

## Packed Layout

Q/K 都按 `pack_a_2way`/`pack_b_2way` 需要的 dim-pair major tile 存：

```text
Q/K logical tile:
  [token=128, dim=64]

Q/K packed:
  [dim_pair=32, token=128, lane2]

offset:
  tile_base
  + (dim / 2) * 2 * 128
  + 2 * local_token
  + (dim % 2)
```

V 作为 PV GEMM 的 B 矩阵，按 token-pair major 存：

```text
V logical tile:
  [token=128, dim=64]

V packed:
  [token_pair=64, dim=64, lane2]

offset:
  tile_base
  + (local_token / 2) * 2 * 64
  + 2 * dim
  + (local_token % 2)
```

全局地址：

```text
slice_base = ((window * heads + head) * padded_tokens * head_dim)
tile_base  = (token / 128) * 128 * 64
```

## 第一版伪代码：输出连续，但输入大步长读取

第一版为了让 Q/K packed 写入连续，循环顺序按 packed layout 展开：

```text
for window in windows:
  for head in heads:
    for tile in 0..4:
      token0 = tile * 128

      for dim_pair in 0..31:
        d0 = 2 * dim_pair
        d1 = d0 + 1

        for local_token in 0..127:
          token = token0 + local_token

          q_src = fused_qkv[window, token, q_offset + head, d0:d1]
          k_src = fused_qkv[window, token, k_offset + head, d0:d1]
          cos/sin = rope_freq[token, dim_pair]

          q_rot = rope(q_src, cos, sin)
          k_rot = rope(k_src, cos, sin)

          q_packed[window, head, tile, dim_pair, local_token, lane2] = q_rot
          k_packed[window, head, tile, dim_pair, local_token, lane2] = k_rot

      for token_pair in 0..63:
        for dim in 0..63:
          v0 = fused_qkv[window, token0 + 2 * token_pair + 0, v_offset + head, dim]
          v1 = fused_qkv[window, token0 + 2 * token_pair + 1, v_offset + head, dim]
          v_packed[window, head, tile, token_pair, dim, lane2] = {v0, v1}
```

问题：

```text
固定 dim_pair 后递增 token:
  fused_qkv 地址步长 = 3 * hidden = 4608 个 bf16
```

这会对完整 `fused_qkv [80000,4608]` 做大步长扫描，cache/TLB/prefetch 都很差。目标机实测约 `18s/block`，不可接受。

## 修正版伪代码：先连续读取到 32-token scratch

修正版先用 canonical RoPE 的 token-major 读取方式，把 32 个 token 读入线程 scratch：

```text
for window in windows:
  for token0 in 0,32,64,...,608:
    tile_tokens = min(32, 625 - token0)

    # 第一段：连续读 fused_qkv，写小 scratch
    for local_token in 0..tile_tokens-1:
      token = token0 + local_token
      for head in heads:
        q_src = fused_qkv[window, token, q_offset + head, 0:64]
        k_src = fused_qkv[window, token, k_offset + head, 0:64]
        v_src = fused_qkv[window, token, v_offset + head, 0:64]

        for dim_pair in 0..31:
          q_scratch[head, local_token, dim_pair] = rope(q_src, cos/sin)
          k_scratch[head, local_token, dim_pair] = rope(k_src, cos/sin)

        v_scratch[head, local_token, 0:64] = v_src

    # 第二段：从小 scratch 写入 Flash packed layout
    for head in heads:
      for dim_pair in 0..31:
        for local_token in 0..tile_tokens-1:
          token = token0 + local_token
          q_packed[window, head, token / 128, dim_pair, token % 128, lane2] =
            q_scratch[head, local_token, dim_pair]
          k_packed[window, head, token / 128, dim_pair, token % 128, lane2] =
            k_scratch[head, local_token, dim_pair]

      for local_token_pair in 0..ceil(tile_tokens/2)-1:
        for dim in 0..63:
          token = token0 + 2 * local_token_pair
          v_packed[window, head, token / 128, (token % 128) / 2, dim, lane2] =
            {v_scratch[head, 2 * local_token_pair + 0, dim],
             v_scratch[head, 2 * local_token_pair + 1, dim]}
```

修正版解决了完整 `fused_qkv` 的 4608-stride 读取问题，但没有解决 packed 输出端的问题。

当前 scratch 粒度是 32 token，而 Flash tile 是 128 token。对 Q/K packed layout：

```text
[dim_pair, token=128, lane2]
```

每次只填 tile 的 1/4 token：

```text
token0=0:
  dim_pair0: write token 0..31, skip token 32..127
  dim_pair1: write token 0..31, skip token 32..127

token0=32:
  dim_pair0: return to same cache region, write token 32..63
  dim_pair1: return to same cache region, write token 32..63
```

这会产生带空洞的 packed store 和 cacheline/RFO/store-combine 压力。目标机实测约 `5~10s/block`，比第一版好，但仍远慢于 B1。

## 当前结论

B2 说明“生产者直接输出消费者 packed layout”不是必然优化。它同时要求：

```text
生产者读输入连续
生产者写输出连续
消费者读输入连续
中间 layout 不引入大范围 sparse store
```

当前 B2 只满足了消费者读 packed tile 的需求，却破坏或弱化了生产者侧的局部性，因此不作为默认路径。

后续 B3 改为：

```text
RoPE 仍输出 canonical Q/K/V
Flash core 每个 (window, head) 先 pack/cache 5 个 K/V tile
5 个 Q tile 复用这些 K/V tile
```

这样不改变 RoPE 的连续读写，只把 K/V pack 次数从 `25+25` 降到 `5+5`。
