# 模型数据流分析

本文档记录从 `fuxi_py/main.py`、`fuxi_py/inference.py`、`fuxi_py/model.py`、`fuxi_cpp` 和 `fuxi_intro.pptx` 中提取出的 FuXi 9km 第一版数据流。

目的不是复述 PyTorch 代码结构，而是在设计 FuxiNova 的 layout 和 kernel 之前，把真实 tensor 流动显式写清楚。

## 顶层运行逻辑

当前 Python 入口：

```text
main.py
  Fuxi_model_init()
    _load_config(RESOLUTION_CONFIG["9km"])
    get_fuxi_model(...)
    Forcing(...)

  rsv = fp32_input.bin -> [1, 70, 1801, 3600]
  Fuxi_run(model, Forcing_data, rsv, iternum=0)
```

`Fuxi_run()` 的主要流程：

```text
rsv [1,70,1801,3600] fp32
  -> generate_input(...)
  -> ipt [85,1801,3600] then unsqueeze -> [1,85,1801,3600]
  -> model(ipt, times, n_predict_step=1)
  -> opt[0]
  -> degenerate_output(...)
  -> tmp_result [1,70,1801,3600]
  -> tmp_result_0.bin
```

旧 C++ `main.cpp` 同样把 `fp32_input.bin` 作为 `70 * 1801 * 3600 * sizeof(float)` 读入，并写出最终 output buffer。因此，现有 C++ 二进制输出路径可以作为 FuxiNova 的一个重要验证参考。

## 输入通道生成

`generate_input()` 将 DIDA 通道映射到 FuXi 模型通道：

```text
DIDA input: [1,70,1801,3600]
Fuxi model input: [1,85,1801,3600]
```

关键变换：

- `DIDA_channel` 中存在的通道会复制到 `Fuxi_channel` 中对应位置。
- 通道名包含 `"q"` 的湿度变量会乘以 `1e3`。
- Forcing 变量默认是 `["sst", "tcw"]`，并会覆盖生成输入中的对应通道。
- `ws10m` 由 `sqrt(u10m^2 + v10m^2)` 生成。

FuxiNova 应该把这部分 preprocessing 标成独立阶段。它不属于 Swin 热循环，但会影响最终数值对拍。

## FUXI Wrapper 流程

`FUXI.forward()` 执行：

```text
inputs [1,85,1801,3600]
  -> normalize()
  -> test_rollout()
```

`normalize()`：

- 加载 `mean` 和 `std`。
- 对 `logid` 通道执行 `log1p` 处理，目前主要是 `tp`。
- 标准化：`(x - mean) / std`。

`test_rollout()` 在 `n_predict_step=1` 时：

```text
curr_input = normalized input clone
  -> get_condition(t=0, times)
  -> reset_input(curr_input)
  -> decoder(curr_input, conds, prev_input=curr_input[:, -1])
  -> output[:, 68] = sst
  -> unnormalize(output)
  -> result stack
```

FuxiNova v0 可以先固定为单步预测，因为这就是当前主要测量路径。

## Condition 数据流

`get_condition()` 生成：

```text
hour: [B] or [B,1]
doy:  [B] or [B,1]
step: [B] or [B,1]
const: [B,6,1801,3600] if available
```

在 `Transformer` 内部，每个时间 key 都会经过一个 `TimestepEmbed`：

```text
sincos_embedding: [B] -> [B,32]
MLP: 32 -> 1536 -> 1536
```

之后：

```text
embed = step_embed + hour_embed + doy_embed
embed: [1,1536]
```

PPT 估算每个 time embedding MLP 的参数量为：

```text
32 * 1536 + 1536 * 1536 = 2,408,448
```

这部分 FLOP 相比 30 个 Swin block 可以忽略，但数值上会影响每个 block 的 AdaLN。

## Transformer 输入流程

`Transformer.forward_input()`：

```text
input [1,85,1801,3600]
  -> CubeEmbed Conv2d(85 -> 1536, kernel=9, stride=9)
  -> middle [1,1536,200,400]
  -> flatten/rearrange [1,80000,1536]
  -> LayerNorm
  -> h0 [1,80000,1536]
```

如果存在 const：

```text
const [1,6,1801,3600]
  -> PatchEmbed Conv2d(6 -> 1536, kernel=9, stride=9)
  -> const_embed [1,80000,1536]
  -> h = h0 + const_embed
```

Python config 使用 `image_size=[1801,3600]`，而 PPT 为了 FLOP 公式整除使用 `1800x3600`。在 `kernel=stride=9` 的 Conv2d 下，token grid 仍然是 `200x400`，最终 deconv 再裁剪回原始输入大小。

## Swin Block 流程

模型共有 30 个 block：

```text
depths = [5,5,5,5,5,5]
sum(depths) = 30
```

每个 block 的输入和输出都是：

```text
x: [1,80000,1536]
embed: [1,1536]
```

PyTorch `SwinBlock.forward()`：

```text
scale1, gate1, scale2, gate2 = adaln(embed).chunk(4)

x_mod = RMSNorm(x) * (1 + scale1)
x_attn = swin_attention(x_mod, freqs_cos, freqs_sin)
x = x + gate1 * x_attn

x_mod = RMSNorm(x) * (1 + scale2)
x_mlp = SwiGLU_FFN(x_mod)
x = x + gate2 * x_mlp
```

每个 block 内部的 `adaln(embed)`：

```text
SiLU(embed)
Linear(1536 -> 6144)
chunk into scale1/gate1/scale2/gate2
```

PPT 估算：

```text
AdaLN params per block = 4d^2 = 9,437,184
AdaLN FLOPs per block  = 2BN * d * 4d = 1.5100 TF
```

## Window Attention 流程

空间 hidden 会被解释为：

```text
x [1,80000,1536]
  -> view [1,200,400,1536]
```

Window 配置：

```text
window_size = 25x25
window tokens M = 625
windows = 8 * 16 = 128
```

Block 交替使用不同 shift：

```text
block even: shift_size = 0
block odd:  shift_size = 12
```

`swin_attention()`：

```text
x [1,80000,1536]
  -> view [1,200,400,1536]
  -> optional cyclic roll by (-12,-12)
  -> window_partition
  -> x_windows [128,625,1536]
  -> FlashAttention
  -> attn_windows [128,625,1536]
  -> window_reverse [1,200,400,1536]
  -> optional inverse roll
  -> view [1,80000,1536]
```

`window_partition` / `window_reverse` 和 cyclic roll 是主要 layout 移动候选。FuxiNova 应该尽量避免把它们物化成独立的完整 hidden reorder。

## FlashAttention 的 PyTorch 流程

输入：

```text
x_windows: [128,625,1536]
```

投影：

```text
xq = wq(x) -> [128,625,1536]
xk = wk(x) -> [128,625,1536]
xv = wv(x) -> [128,625,1536]
```

由于 `max_seq_len=80000` 且 `seq_len=625`，PyTorch 会在 RoPE 前暂时把 Q/K 看成跨所有 window 的连续 token：

```text
n_seqs = 80000 / 625 = 128
xq -> [1,80000,24,64]
xk -> [1,80000,24,64]
apply_rotary_emb(xq, xk, freqs_cos, freqs_sin)
xq -> [128,625,24,64]
xk -> [128,625,24,64]
xv -> [128,625,24,64]
```

之后：

```text
xq/xk/xv transpose -> [128,24,625,64]
scaled_dot_product_attention(...)
output -> [128,625,1536]
wo(output) -> [128,625,1536]
```

PPT 对每个 block 的估算：

| 组件 | 参数量 | FLOPs |
|---|---:|---:|
| QKV projection | `3d^2 = 7,077,888` | `6BNd^2 = 1.1325 TF` |
| Window attention core (`QK^T + AV`) | `0` | `4BNMd = 0.3072 TF` |
| Attention output projection | `d^2 = 2,359,296` | `2BNd^2 = 0.3775 TF` |

之前的优化日志说明，在 double-exp softmax 和 HBM 优化之后，当前 16p 瓶颈已经不再只是 attention tile core。`Acquire QKV` 仍然是 attention 侧的重要目标。

## SwiGLU FFN 流程

`SwiGLU_FFN.forward()`：

```text
x [1,80000,1536]
w1(x) -> [1,80000,4096]
w3(x) -> [1,80000,4096]
silu(w1) * w3 -> [1,80000,4096]
w2(...) -> [1,80000,1536]
```

PPT 估算：

```text
params = 2 * 1536 * 4096 + 4096 * 1536 = 18,874,368
FLOPs  = 6BNdf = 3.0199 TF per block
```

已有优化历史：

- Fast SiLU 已经有效。
- 把 `w1_out` 和 `w3_out` 放入 HBM 带来了当前最强的端到端收益。
- Stage 17 说明 SiLU 已经不是剩余主要问题；FFN 剩余瓶颈更接近 W2/GEMM 行为。

对于 FuxiNova，FFN 未来可以考虑 streaming dataflow：

```text
W1/W3 tile -> SiLU gate tile -> W2 partial accumulation
```

这应该是一个重新围绕 SME/HBM/fixed shape 设计的新方案，而不是复用旧 Stage 3 tiled FFN 路径。

## Transformer 输出流程

30 个 block 之后：

```text
h [1,80000,1536]
  -> final AdaLN(hidden, embed)
  -> h = h + h0
  -> rearrange [1,80000,1536] -> [1,1536,200,400]
  -> DoubleDeconvHead
```

最终 `AdaLN` 与 block 内 AdaLN 不同：

```text
Linear(1536 -> 3072 = 2d)
scale, shift
norm(h) * (1 + scale) + shift
```

PPT 估算：

```text
params = 2d^2 = 4,718,592
FLOPs = 4BNd^2 = 0.7550 TF
```

`DoubleDeconvHead`：

```text
upper_head: ConvTranspose2d(1536 -> 65, kernel=12, stride=9)
lower_head: ConvTranspose2d(1536 -> 20, kernel=12, stride=9)
cat -> [1,85,1801,3600] after crop
```

PPT 估算：

| 组件 | 参数量 | FLOPs |
|---|---:|---:|
| upper deconv | `1536 * 65 * 12^2 = 14,376,960` | `2.3003 TF` |
| lower deconv | `1536 * 20 * 12^2 = 4,423,680` | `0.7078 TF` |

## 输出退化

Decoder 之后：

```text
output [1,85,1801,3600]
  -> output[:,68] = sst from current input
  -> unnormalize()
  -> degenerate_output()
  -> [1,70,1801,3600]
```

`degenerate_output()`：

- 将 `Fuxi_channel` 映射回 `DIDA_channel`。
- 通道名包含 `"q"` 的湿度变量会除以 `1e3`。
- 启用 rollout 的 forcing 变量会从模型输出中更新。

## PPT 中的高层 FLOP 汇总

PPT 给出：

```text
FuXi params ≈ 1,174,528,512
FuXi forward FLOPs ≈ 195 TF
```

每个 block 的 FLOP 公式可以概括为：

```text
F_block = F_adaln + F_attn_proj + F_attn_core + F_attn_out + F_ffn
        = 16BNd^2 + 6BNdf + 4BNMd
```

30 个 block 之后，绝大多数计算量都在 Swin block 内部，尤其是 FFN 和大型 projection GEMM。

## 第一轮数据流风险

FuxiNova 需要重点消除以下数据移动风险：

1. `CubeEmbed` 输出从 convolution output 到 flattened hidden 的格式转换。
2. 每个 Swin block 内重复的 window partition/reverse。
3. 奇数 block 中 cyclic shift 的物化。
4. 三个独立 Q/K/V projection 反复读取同一个 hidden input。
5. Attention 前 Q/K/V reshape/transpose/reorder。
6. RoPE 作为单独 pass，而不是与 Q/K production 融合。
7. WO 之前 attention output 的 layout conversion。
8. FFN `w1_out` / `w3_out` 完整中间结果的写入和读取。
9. Deconv 前 final hidden `[N,d]` 到 `[d,H,W]` 的 rearrange。
10. 输出通道退化和单位转换作为一次完整图像 pass。

新实现应该优先关注重复 Swin block 内的风险，因为这些风险会被 30 个 block 放大，并且主导 16p 性能。
