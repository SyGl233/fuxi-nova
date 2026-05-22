# Phase 2D：当前 640-token window 下的 Flash Attention 算法分析

本文档分析 FuxiNova 当前 Attention core 是否适合引入 Flash Attention，以及在当前固定 shape 下应该如何实现、如何预期收益、如何控制工程风险。

相关图示见：

```text
docs/figures/phase2d_flash_attention.svg
```

## 1. 当前 Attention 形状和实现口径

固定模型参数：

| 项 | 值 | 说明 |
|---|---:|---|
| `windows` | 128 | `8 * 16` 个 25x25 window |
| `heads` | 24 | `hidden=1536, head_dim=64` |
| `valid_tokens` | 625 | 每个 window 真实 token 数，`25 * 25` |
| `padded_tokens` | 640 | Attention packed layout 使用，`640 = 5 * 128` |
| `head_dim` | 64 | Attention scale 为 `1 / sqrt(64) = 1/8` |
| `slices` | 3072 | `windows * heads`，每个 slice 是一个 `[640,64]` head attention |

当前生产路径：

```text
HiddenWindowMajor [128,625,1536]
  -> QKV SME GEMM
  -> RoPE + pack
  -> Q/K/V [128,24,640,64] BF16
  -> per window-head slice:
       QK SME GEMM -> S [640,640] BF16 scratch
       valid-token softmax -> P [640,640] BF16 scratch
       pack P -> P_packed [640,640] BF16 scratch
       PV SME GEMM -> O [640,64] BF16
  -> O packed to WO input
  -> WO SME GEMM
```

注意：当前代码没有全局物化 `S/P [128,24,640,640]`，而是每个 worker 对当前 window-head slice 使用局部 scratch。也就是说，现在已经避免了全局 2.4 GiB 级别的 `S` 和 `P` 常驻张量，但单 slice scratch 仍然偏大。

当前单 slice 主要工作集：

| 对象 | Shape | 大小 |
|---|---:|---:|
| `Q/K/V/O` 单个 packed head | `[640,64] BF16` | 80 KiB each |
| `S` | `[640,640] BF16` | 800 KiB |
| `P` | `[640,640] BF16` | 800 KiB |
| `P_packed` | `[640,640] BF16` | 800 KiB |
| `q_packed + kt_rowmajor + kt_packed + v_packed` | 4 个 pack buffer | 320 KiB |
| `softmax_scratch` | `[625] F32` | 2.4 KiB |
| 合计 | 每 worker | 约 2.66 MiB |

当前每核私有 L2 是 768 KiB，因此 `S/P/P_packed` 任意一个完整矩阵都已经超过 L2。这是 Flash Attention 在当前机器上有意义的核心原因：不是为了避免全局 S/P，而是为了让单 slice 的 active working set 落回 L2 内。

## 2. Phase 2C deep-detail 对 Flash Attention 的启示

Phase 2C deep-detail 结果：

```text
1p:
  attn_total_avg       = 773.964ms / block
  attn_core_wall_avg   = 598.715ms / block
  qk_thread_avg        =  15.354ms
  softmax_thread_avg   = 509.487ms
  p_pack_thread_avg    =  33.867ms
  pv_thread_avg        =  13.229ms

8p clean:
  attn_total_avg       = 928.743ms / block
  attn_core_wall_avg   = 690.204ms / block
  qk_thread_avg        =  25.415ms
  softmax_thread_avg   = 539.644ms
  p_pack_thread_avg    =  56.750ms
  pv_thread_avg        =  31.265ms
```

这些数据说明：

- QK/PV 的 SME GEMM 不是当前 Attention 的主要瓶颈；二者在 1p 下合计约 28.6ms。
- 最大项是 softmax，1p 下约占 attention core 的 85%。
- Flash Attention 如果仍然使用 `std::exp(double)`，不会减少指数计算次数，因此不能预期仅靠 Flash 就把 Attention 优化 7-8 倍。
- Flash Attention 仍然值得做，因为它可以压缩 active working set、减少大矩阵 scratch 流量、消除或局部化 `P pack`，并为后续 online/向量化 softmax 提供更好的结构。

## 3. 当前大小下的真正 Flash Attention

推荐的真正 FlashAttention tile：

```text
Br = 128
Bc = 128
D  = 64
T  = 640 padded, 625 valid
```

理由：

- `640 = 5 * 128`，Q/K tile 正好覆盖 padded token。
- `Br/Bc=128` 与现有 `kAttnTile=128` 对齐。
- 单 tile 工作集约 193 KiB，明显小于 768 KiB L2。
- Q/K/V/O tile 都是规整 BF16 block，适合继续复用 SME GEMM。

核心在线 softmax 公式：

```text
对每个 q tile，维护每行状态：
  m_i = 当前已见 score 的最大值
  l_i = 当前已见 exp(score - m_i) 之和
  o_i = 当前未归一化输出累加，FP32 [head_dim]

对每个 k/v tile:
  s_ij = q_i · k_j / 8
  m_new = max(m_i, max_j(s_ij))
  alpha = exp(m_i - m_new)
  p_ij = exp(s_ij - m_new)
  l_new = alpha * l_i + sum_j(p_ij)
  o_new = alpha * o_i + sum_j(p_ij * v_j)

循环结束：
  output_i = o_i / l_i
```

伪代码：

```text
for slice in windows * heads:
  for qb in 0..640 step Br:
    m[Br] = -inf
    l[Br] = 0
    o_acc[Br,64] = 0

    for kb in 0..640 step Bc:
      S_tile[Br,Bc] = Q[qb:qb+Br] @ K[kb:kb+Bc]^T
      apply scale 1/8
      apply valid-token mask and shifted-window mask

      update m/l by online softmax
      P_tile[Br,Bc] = exp(S_tile - m_new)
      PartialO[Br,64] = P_tile @ V[kb:kb+Bc]
      o_acc = alpha * o_acc + PartialO

    O[qb:qb+Br,64] = o_acc / l
```

## 4. Mask 和 padding 的处理

Padding：

- token `625..639` 永远无效。
- Q row 大于等于 625 时不需要写有效输出；为了保持 packed layout，可写 0。
- K col 大于等于 625 时必须在 softmax 中跳过，相当于 `-inf`。

普通偶数块：

```text
valid columns = [0, 625)
```

奇数块 shifted last-latitude-window mask：

当前代码只对最后一行 latitude windows 加 mask，总共：

```text
last latitude windows = 16
masked slices = 16 windows * 24 heads = 384
```

mask 逻辑：

```text
split_row   = 25 - 25/2 = 13
split_token = 13 * 25 = 325

row < 325:
  valid columns = [0, 325)
row >= 325:
  valid columns = [325, 625)
```

这个 mask 对 Flash Attention 的影响：

- 非 masked slice 走普通路径。
- masked slice 仍可用同一套 online softmax，只是在每个 `S_tile` 内按 row/col 判断是否参与 `max/sum/PV`。
- `Br=128` 时，只有 `qb=256` 这个 q tile 会横跨 `split_token=325`，需要在同一个 q tile 内做 per-row mask；其它 q tile 的 row region 是统一的。
- masked slice 只占每个奇数 block 的 `384 / 3072 = 12.5%`，不应为了它牺牲普通路径性能。

## 5. 预期收益和风险

### 可以确定的收益

1. 单 slice scratch 从约 2.66 MiB 降到约 193 KiB 级别，能落入每核 768 KiB L2。
2. 不再需要完整 `S/P/P_packed [640,640]` scratch，HBM/DDR workspace 压力下降。
3. `P pack` 可被局部化到 tile 内，甚至在后续 SME f32 accumulation kernel 中完全消掉。
4. Attention core 的数据流更接近论文中成熟的 FlashAttention 叙述，适合作为明确的论文优化点和 ablation 项。

### 不能过度预期的部分

1. FlashAttention 不减少 QK/PV FLOPs。
2. FlashAttention 不减少 score 元素数量：每 block 仍有约 `128 * 24 * 625 * 625 = 1.2e9` 个 score 需要参与 softmax。
3. 如果继续使用 scalar `std::exp(double)`，softmax 仍可能是最大项。
4. `Br=Bc=128` 会把每个 slice 的 QK/PV 从 2 个大 GEMM 变成约 50 个小 GEMM 调用；如果每次都进入/退出 SME streaming mode，调用开销可能抵消一部分 cache 收益。
5. 用现有 `gemm_4za_packed` 做 `P_tile @ V_tile` 只能得到 BF16 partial output，再转 FP32 进入 online accumulation。这会比理想的 FP32 accumulation FlashAttention 多一次 BF16 舍入，正确性需要实测。

## 6. 推荐实现分层

建议把编译选项定义成：

```text
FUXI_NOVA_ENABLE_FLASH_ATTENTION=ON/OFF
```

同时保留 runtime 或 CLI 开关：

```text
--flash-attention 0/1
```

这样同一个 binary 可以保留 fallback，便于做 ablation 和 correctness bisect。如果你更希望所有优化完全由编译选项控制，也可以只做 CMake option，但调试效率会差一些。

### Phase 2D-A：真正 online FlashAttention v0

目标：

- 只替换 `run_attention_core()`。
- QKV projection、RoPE pack、O packed、WO projection 都不动。
- 使用现有 SME GEMM kernel 计算 QK tile 和 PV tile。
- 使用 FP32 `m/l/o_acc` 做 online softmax 状态。
- 输出仍为 `O_packed [128,24,640,64] BF16`，方便后续路径不变。

优点：

- 论文意义明确，是真正的 online FlashAttention。
- 对上层生产路径侵入小。
- correctness 可以直接和当前 materialized core 对拍。

风险：

- 小 GEMM 调用数量增多。
- PV partial BF16 舍入可能带来误差变化。
- 如果 softmax 仍用 scalar exp，性能提升可能低于直觉。

### Phase 2D-B：FlashAttention v1，新增 FP32 accumulation SME kernel

目标：

- 新增 SME kernel 或 SVE epilogue，使 `P_tile @ V_tile` 直接累加到 FP32 `O_acc`。
- 避免 v0 中 `PartialO BF16 -> FP32` 的中间舍入。
- 进一步考虑把 `P_tile` pack 和 PV GEMM 融合。

优点：

- 数值更接近标准 FlashAttention。
- 有机会减少 `P_tile` 写读和 pack 开销。

风险：

- 需要扩展 SME kernel 接口，工程复杂度明显高于 v0。
- 需要重新验证 SME streaming-mode 编译隔离和调用边界。

### Phase 2D-C：向量化/近似 softmax

FlashAttention v0/v1 后，如果日志仍显示 softmax 最大，再研究：

- SVE row/tile softmax。
- 更保守的 exp approximation。
- 阈值跳过，例如 `arg < -80` 时直接视为 0。

注意：之前 fast-exp 实验没有显著收益，而且 production-like 路径对数值比较敏感。因此 softmax 近似必须作为单独 ablation，不能直接混入 FlashAttention 默认路径。

## 7. 一个保守备选：row-tiled attention

如果 online FlashAttention v0 因小 GEMM 调用开销过大，可以先做一个保守 stepping stone：

```text
Br = 128
Bc = 640
```

它不是严格意义的 FlashAttention，因为不需要跨 K tile 的 online softmax；但它能：

- 把 `S/P/P_packed` 从完整 `[640,640]` 降到 `[128,640]`。
- 单 tile 工作集约 705 KiB，接近但仍有机会落入 768 KiB L2。
- 每个 slice 的 QK/PV GEMM 调用从 2 次增加到 10 次，而不是 online Flash 的约 50 次。
- softmax 语义最接近当前实现，correctness 风险低。

这个备选适合作为排查工具，但论文中不应把它称为完整 FlashAttention；可以称为 row-tiled attention 或 FlashAttention stepping stone。

## 8. 推荐下一步

推荐先实现 Phase 2D-A：

```text
FUXI_NOVA_ENABLE_FLASH_ATTENTION=ON
--flash-attention 1
```

首轮目标不是立即追求最大性能，而是建立：

1. correctness：与当前 materialized attention core 对拍，最终 DIDA checksum/ref dump 不变或误差健康。
2. profiling：新增 `flash_qk_ms / flash_online_softmax_ms / flash_pv_ms / flash_finalize_ms`。
3. ablation：同一运行口径对比 `materialized core` vs `flash core`。
4. fallback：Flash core 任何异常都可以退回当前默认 core。

如果 Phase 2D-A 结果显示：

- softmax 仍是最大项：继续 Phase 2D-C。
- 小 GEMM 调用开销明显：尝试 row-tiled attention 或把多个 tile GEMM 合入一个 streaming function。
- correctness 误差偏大：做 Phase 2D-B 的 FP32 accumulation kernel。

