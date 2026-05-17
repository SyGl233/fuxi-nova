# FuxiNova 优化数据流图

本文档描述 FuxiNova 面向单步 9km 推理的目标数据流。它不是 PyTorch graph 的机械翻译，而是按优化实现需要重新整理后的物理数据流。

核心目标：

- 写死 `batch=1`、`steps=1`、`n_predict_step=1`。
- 写死 `kBlocks=30`，不再保留 `depths=[5,5,5,5,5,5]` 这种训练/模型结构分组。
- 不把 PyTorch 中的 view/reshape 当成真实数据移动。
- 以 `HiddenWindowMajor [128,625,1536]` 作为 Swin block 内 canonical physical layout。
- 所有大 tensor 明确 shape、size、layout 和建议 tier。

本文中的 size 使用二进制 MiB 估算，`BF16=2 bytes`，`F32=4 bytes`。

## 一、全局静态假设

| 名称 | 值 | 说明 |
|---|---:|---|
| `kBatch` | `1` | 优化路径固定 |
| `kSteps` | `1` | 单步推理 |
| `kInputChannels` | `85` | FuXi model channel |
| `kDidaChannels` | `70` | 外部输入/输出 channel |
| `kImageH` | `1801` | 输入输出高度 |
| `kImageW` | `3600` | 输入输出宽度 |
| `kGridH` | `200` | patch 后 token grid 高度 |
| `kGridW` | `400` | patch 后 token grid 宽度 |
| `kTokens` | `80000` | `200 * 400` |
| `kWindows` | `128` | `8 * 16` |
| `kWindowTokens` | `625` | `25 * 25` |
| `kWindowTokensPadded` | `640` | attention packed layout 使用，canonical hidden 不使用 |
| `kHidden` | `1536` | hidden dim |
| `kHeads` | `24` | attention heads |
| `kHeadDim` | `64` | `1536 / 24` |
| `kFfnHidden` | `4096` | FFN intermediate dim |
| `kBlocks` | `30` | 直接写死，不保留 depth 分组 |

## 二、Layout 解释原则

PyTorch 代码中经常出现这些形状：

```text
[1,1536,200,400]
[1,200,400,1536]
[1,80000,1536]
[128,625,1536]
```

在 FuxiNova 中，它们不应该自动对应不同的物理 buffer。优化路径只应该保留必要的物理 layout，并把其他形状视为逻辑 index 解释。

推荐原则：

| PyTorch 形状 | FuxiNova 处理 |
|---|---|
| `[1,1536,200,400]` | 不作为 block 内物理主布局，只在 patch/deconv 边界需要时解释 |
| `[1,200,400,1536]` | 逻辑 grid view，不物化为独立 buffer |
| `[1,80000,1536]` | reference/对拍用的 token-major view，不作为优化主布局 |
| `[128,625,1536]` | block 内主物理 layout：`HiddenWindowMajor` |

`HiddenWindowMajor` 的物理含义：

```text
hidden[window][window_token][channel]
shape: [128,625,1536]
size:  234.4 MiB bf16
tier:  DDR by default; HBM ablation optional
```

这使 attention 的 window locality 成为默认属性，而不是每个 block 内反复执行 `window_partition`。

## 三、Packing 分层原则

本文档的数据流图主要描述跨 stage 的 canonical layout 和主要 consumer layout，不把所有 kernel micro packing 展开为全局主路径。

需要区分：

| 层级 | 例子 | 是否应出现在全局主数据流 | 说明 |
|---|---|---|---|
| Canonical layout | `HiddenWindowMajor` | 是 | block boundary 保存格式，稳定、可对拍 |
| Consumer packed layout | `QPackedAttention`、`KPackedAttention`、`VPackedAttention` | 可以 | 下游 attention core 的真实输入契约，可把 token 维度 pad 到 640 |
| Kernel micro packing | `SmeA2Way`、`SmeB2Way`、VL interleave、tile padding | 默认不展开 | kernel 内部格式，不应污染全局数据流 |

实现路线：

```text
v0 correctness:
  canonical/simple activation output
    -> explicit pack stage
    -> consumer packed layout

v1 optimized:
  producer directly writes consumer packed layout
```

权重 packing 应尽量离线静态完成；activation packing 先通过显式 pack stage 建立正确性和计时基线，再逐步把 QKV 等热点 producer 改成 direct packed writer。

当前 padding 决策：

```text
HiddenWindowMajor canonical:
  [128,625,1536] compact

QPacked/KPacked/VPacked attention layout:
  [128,24,640,64] padded
  valid_token_count = 625
```

这样 attention core 获得规整的 640 token tile，同时避免 FFN/QKV/WO/RMSNorm/residual 处理 canonical padding 带来的 2.4% dummy token。

## 四、顶层优化数据流图

目标主路径：

```text
ExternalInput70F32 DDR
  -> generate_input + normalize, preferably streamed
  -> PatchEmbed directly writes HiddenWindowMajor
  -> add/precompute ConstEmbed in HiddenWindowMajor
  -> store H0Skip
  -> repeat SwinBlock x 30
  -> Final AdaLN + H0 residual
  -> Deconv from HiddenWindowMajor or one final boundary conversion
  -> Output85
  -> sst fix + unnormalize + degenerate_output
  -> Output70F32 DDR
```

不建议的路径：

```text
Conv output NCHW
  -> NHWC
  -> flatten [80000,1536]
  -> window_partition [128,625,1536]
  -> attention
  -> window_reverse
  -> flatten again
```

这些转换在 PyTorch 中很多只是 view 或框架层表达，在 C++ 低层实现中如果物化，会形成大量冗余内存访问。

## 五、主要 persistent tensor

| Tensor / Buffer | Shape | DType | Size | Layout | Tier | 说明 |
|---|---:|---|---:|---|---|---|
| `ExternalInput70` | `[70,1801,3600]` | F32 | 1731.3 MiB | `InputNCHW` | DDR | 文件输入和最终 reference 对拍 |
| `Input85Norm` | `[85,1801,3600]` | BF16 | 1051.2 MiB | `InputNCHW` | DDR | v0 可物化；优化版应尽量 stream 到 patch |
| `Const6` | `[6,1801,3600]` | BF16 | 74.2 MiB | `InputNCHW` | DDR | 静态 const 输入 |
| `HiddenPing` | `[128,625,1536]` | BF16 | 234.4 MiB | `HiddenWindowMajor` | DDR default, HBM ablation | block 输入/输出 ping-pong |
| `HiddenPong` | `[128,625,1536]` | BF16 | 234.4 MiB | `HiddenWindowMajor` | DDR default, HBM ablation | block 输入/输出 ping-pong |
| `H0Skip` | `[128,625,1536]` | BF16 | 234.4 MiB | `HiddenWindowMajor` | DDR, optional HBM | 只在 final residual 读一次，优先级低于 block workspace |
| `Embed` | `[1536]` | BF16/F32 | <0.01 MiB | `Vector` | DDR default | step/hour/doy sum |
| `Output85` | `[85,1801,3600]` | BF16/F32 | 1051.2 MiB bf16 / 2102.3 MiB f32 | `OutputNCHW` | DDR | deconv 输出，后续 unnormalize |
| `Output70` | `[70,1801,3600]` | F32 | 1731.3 MiB | `OutputNCHW` | DDR | 最终外部输出 |

`Input85Norm` 是否物化是一个实现选择。为了尽快对拍，v0 可以物化；为了性能，最终路径应将 generate/normalize 和 patch embed 做成 tile-streaming，减少一次 1GiB 级别的写读。

## 六、Patch / 输入阶段数据流

目标图：

```text
ExternalInput70F32 [70,1801,3600] DDR
  -> channel map + q scaling + forcing + ws10m
  -> normalize/log1p
  -> CubeEmbed Conv2d(85 -> 1536, k=9, s=9)
  -> LayerNorm
  -> HiddenPing [128,625,1536] BF16 DDR default, HBM ablation optional
```

建议：

| 中间结果 | 是否物化 | 理由 |
|---|---|---|
| `Input85F32 [85,1801,3600]` | 不建议 | 约 2102.3 MiB，且只服务 patch embed |
| `Input85BF16 [85,1801,3600]` | v0 可选 | 约 1051.2 MiB，便于对拍但不是最终优化目标 |
| `MiddleNCHW [1536,200,400]` | 不建议 | 应直接写 `HiddenWindowMajor` |
| `MiddleTokenMajor [80000,1536]` | 不建议 | 只是 reference view，不应成为优化路径物理 buffer |
| `ConstEmbed [128,625,1536]` | 可离线/初始化预计算 | const 如果固定，可预计算为 `HiddenWindowMajor` 后在 patch 阶段相加 |

Patch stage 的理想输出不是 `[1,1536,200,400]`，而是：

```text
HiddenWindowMajor:
  window_id = (grid_y / 25) * 16 + (grid_x / 25)
  window_token = (grid_y % 25) * 25 + (grid_x % 25)
  channel = 0..1535
```

这样第一个 Swin block 可以直接进入 window-major 路径。

## 七、单个 SwinBlock 数据流

每个 block 的输入输出：

```text
X_in  = HiddenPing/Pong [128,625,1536] BF16 DDR default, HBM ablation optional
X_out = HiddenPong/Ping [128,625,1536] BF16 DDR default, HBM ablation optional
```

Block 内不需要保留 PyTorch 的 module 边界。推荐物理数据流：

```text
X_in HiddenWindowMajor
  -> AdaLN params from Embed: scale1/gate1/scale2/gate2 [4,1536]
  -> RMSNorm + scale1, preferably fused with QKV A packing
  -> QKV projection
  -> v0 explicit pack or v1 direct packed writer
  -> Q/K/V packed attention layouts
  -> v0 materialized S/P attention core or later online attention core
  -> WO, directly fused with gate1 residual into X_mid
  -> RMSNorm + scale2, preferably fused with FFN A packing
  -> W1/W3 GEMM into DDR intermediates by default, HBM ablation optional
  -> fast SiLU + multiply
  -> W2, directly fused with gate2 residual into X_out
```

### 7.1 AdaLN / RMSNorm

| Tensor | Shape | DType | Size | Layout | Tier | 说明 |
|---|---:|---|---:|---|---|---|
| `AdaLN4` | `[4,1536]` | BF16/F32 | <0.02 MiB | `Vector` | DDR/register | 每个 block 由 embed 生成 |
| `XNorm1` | `[128,625,1536]` | BF16 | 234.4 MiB | virtual | 不物化 | 应与 QKV A packing 融合 |
| `XNorm2` | `[128,625,1536]` | BF16 | 234.4 MiB | virtual | 不物化 | 应与 FFN A packing 融合 |

关键点：`RMSNorm(x) * (1 + scale)` 不应该默认写成一个完整 hidden buffer。对于 QKV/FFN 来说，它更适合作为 GEMM A-side packing 前的 fused producer。

### 7.2 QKV + RoPE + Attention 输入

| Tensor | Shape | DType | Size | Layout | Tier | 说明 |
|---|---:|---|---:|---|---|---|
| `Q_simple/K_simple/V_simple` | `3 * [128,625,24,64]` | BF16 | 703.1 MiB | simple window-head layout | DDR default, scratch | v0 可物化，便于对拍 |
| `Q` | `[128,24,640,64]` | BF16 | 240.0 MiB | `QPackedAttention` | DDR default, HBM ablation | v0 由 pack 得到，v1 写出时完成 RoPE；valid=625 |
| `K` | `[128,24,640,64]` | BF16 | 240.0 MiB | `KPackedAttention` | DDR default, HBM ablation | v0 由 pack 得到，v1 写出时完成 RoPE；valid=625 |
| `V` | `[128,24,640,64]` | BF16 | 240.0 MiB | `VPackedAttention` | DDR default, HBM ablation | v0 由 pack 得到，不需要 RoPE；valid=625 |
| `QKV packed total` | `3 * [128,24,640,64]` | BF16 | 720.0 MiB | packed | DDR default, HBM ablation | attention consumer 输入 |

v0 正确性路径：

```text
HiddenWindowMajor
  -> QKV GEMM
  -> Q_simple/K_simple/V_simple
  -> apply RoPE to Q_simple/K_simple
  -> explicit pack_qkv_attention
  -> QPackedAttention / KPackedAttention / VPackedAttention [128,24,640,64]
```

v1 优化路径：

```text
HiddenWindowMajor
  -> fused QKV GEMM
  -> apply RoPE while Q/K are hot
  -> QPackedAttention / KPackedAttention / VPackedAttention [128,24,640,64]
```

不建议作为最终优化路径：

```text
Q row-major [128,625,1536]
K row-major [128,625,1536]
V row-major [128,625,1536]
  -> reshape [128,625,24,64]
  -> transpose [128,24,625,64]
  -> pack
```

这个不建议路径会把 Q/K/V 各写读至少一次，compact 规模约 `3 * 234.4 MiB`，最终还需要写入 padded packed layout 约 `3 * 240.0 MiB`。

现阶段不要求第一版就实现 v1 direct packed writer。更稳妥的路线是先实现 v0，把 `QKV GEMM`、`RoPE`、`pack_qkv_attention` 分段计时；当正确性稳定后，再把 QKV producer 改成直接写 `QPackedAttention/KPackedAttention/VPackedAttention`。

### 7.3 Attention core

完整物化 attention score 的成本：

```text
S/P full logical shape: [128,24,625,625]
elements: 1,200,000,000
size f32: 4577.6 MiB
```

这已经超过单 NUMA 4GB HBM，不能作为物理 tensor 设计。

推荐：

```text
for window in 128:
  for head in 24:
    for q_tile:
      Q tile + K tile -> score tile in fp32 scratch/L2
      online softmax
      multiply V tile
      accumulate O tile
```

| Tensor | Shape | DType | Size | Layout | Tier | 说明 |
|---|---:|---|---:|---|---|---|
| `ScoreTile` | tile-local | F32 | L2 级别 | scratch | L2/register | 不写 HBM |
| `P` | tile-local | F32 | L2 级别 | scratch | L2/register | 不写 HBM |
| `O_packed` | `[128,24,640,64]` | BF16 | 240.0 MiB | `OPackedAttention` | DDR default, HBM ablation | 可选物化；valid=625 |

更激进的方向是让 attention core 输出直接成为 WO 的输入 tile，避免完整 `O_packed` 物化。但 v0 可以先保留 `O_packed`，因为它比 full S/P 小得多，且便于对拍。

### 7.4 WO + residual/gate

推荐：

```text
O_packed or O_tile
  -> WO GEMM
  -> gate1 multiply
  -> residual add X_in
  -> X_mid HiddenWindowMajor
```

| Tensor | Shape | DType | Size | Layout | Tier | 说明 |
|---|---:|---|---:|---|---|---|
| `AttnOut` | `[128,625,1536]` | BF16 | 234.4 MiB | `HiddenWindowMajor` | virtual or DDR | 最好不完整物化 |
| `X_mid` | `[128,625,1536]` | BF16 | 234.4 MiB | `HiddenWindowMajor` | DDR default, HBM ablation | 可写入另一侧 ping/pong |

如果 WO kernel 能直接在输出 tile 上做 `X_in + gate1 * WO(O)`，就可以避免 `AttnOut` 完整写入。

### 7.5 FFN

v0 默认采用 DDR intermediate；HBM intermediate 作为 ablation 开关：

```text
X_mid
  -> RMSNorm + scale2, fused with A packing if possible
  -> W1 GEMM -> FfnW1
  -> W3 GEMM -> FfnW3
  -> SiLU(FfnW1) * FfnW3, overwrite FfnW1 as gated intermediate
  -> W2 GEMM
  -> gate2 multiply + residual add X_mid
  -> X_out
```

| Tensor | Shape | DType | Size | Layout | Tier | 说明 |
|---|---:|---|---:|---|---|---|
| `FfnW1` | `[128,625,4096]` | BF16 | 625.0 MiB | `FfnIntermediate` | DDR default, HBM ablation | 可被 SiLU gate 结果覆盖 |
| `FfnW3` | `[128,625,4096]` | BF16 | 625.0 MiB | `FfnIntermediate` | DDR default, HBM ablation | SiLU multiply 输入 |
| `FfnGated` | `[128,625,4096]` | BF16 | 625.0 MiB | `FfnIntermediate` | alias `FfnW1` | 不新增 buffer |
| `FfnOut` | `[128,625,1536]` | BF16 | 234.4 MiB | `HiddenWindowMajor` | virtual or DDR | 最好由 W2 直接写入 X_out |

未来 streaming FFN 目标：

```text
for f_tile in 4096:
  W1 tile + W3 tile
  SiLU gate tile
  W2 partial accumulation
```

但这应作为后续研究，不直接继承旧 `FUXI_OPT_TILED_FFN`。

## 八、Shifted-window 处理

PyTorch 奇数 block 会做 cyclic roll：

```text
shift_size = 12
roll by (-12,-12)
window_partition
...
window_reverse
inverse roll
```

FuxiNova 不应该物化完整 roll。推荐表达为 index mapping：

```text
logical_grid_y = ...
logical_grid_x = ...

if shifted:
  shifted_y = (logical_grid_y + 12) mod 200
  shifted_x = (logical_grid_x + 12) mod 400
else:
  shifted_y = logical_grid_y
  shifted_x = logical_grid_x

window_id = (shifted_y / 25) * 16 + (shifted_x / 25)
window_token = (shifted_y % 25) * 25 + (shifted_x % 25)
```

实现路线：

| 阶段 | 做法 | 目的 |
|---|---|---|
| reference | 先写清楚 `grid <-> window` index map | 保证语义正确 |
| v0 optimized | QKV producer 根据 index map 读取 `HiddenWindowMajor` | 避免 roll 物化 |
| later | 为 shifted/unshifted 各自生成 specialized kernel | 减少分支和 index 开销 |

shifted mask 也应该以 block/window/head 可复用的小型 mask 或规则表达，不应该生成大型 dense attention mask。

## 九、Final AdaLN / Deconv / Output

目标图：

```text
Hidden after block29 [128,625,1536] DDR default, HBM ablation optional
  -> final RMSNorm + scale/shift
  -> add H0Skip
  -> DeconvHead
  -> Output85 [85,1801,3600] DDR
  -> sst fix + unnormalize + degenerate_output
  -> Output70 [70,1801,3600] DDR
```

| Tensor | Shape | DType | Size | Layout | Tier | 说明 |
|---|---:|---|---:|---|---|---|
| `FinalHidden` | `[128,625,1536]` | BF16 | 234.4 MiB | `HiddenWindowMajor` | DDR default, HBM ablation | block29 输出 |
| `H0Skip` | `[128,625,1536]` | BF16 | 234.4 MiB | `HiddenWindowMajor` | DDR, optional HBM | final residual |
| `Output85` | `[85,1801,3600]` | BF16/F32 | 1051.2 MiB bf16 / 2102.3 MiB f32 | `OutputNCHW` | DDR | model output |
| `Output70` | `[70,1801,3600]` | F32 | 1731.3 MiB | `OutputNCHW` | DDR | exported result |

Deconv 有两个可选方向：

| 方向 | 说明 | 当前建议 |
|---|---|---|
| `HiddenWindowMajor -> custom deconv` | deconv 直接通过 index map 读取 window-major hidden | 长期更好 |
| `HiddenWindowMajor -> NCHW/grid conversion -> deconv` | 允许一次最终边界 conversion | v0 可接受 |

因为 deconv 只发生一次，它的 layout conversion 优先级低于 30 个 Swin block 内的重复 conversion。

## 十、HBM workspace 复用建议

单 NUMA HBM 只有 4GB，因此不能把所有可能中间结果都常驻 HBM。FuxiNova 第一版默认不启用 HBM，采用 DDR-first 路径。HBM 作为后续 ablation 开关：只有当基础 Nova 正确性和分段计时稳定后，才打开 HBM placement 比较收益。

这个决策尤其重要，因为如果不做 FlashAttention，完整物化 `S/P [640,640]` 的基础 attention core 会产生很大的 workspace 压力。默认路径不应该假设这些 workspace 可以进入 HBM。

HBM ablation 版本可以采用静态 slot + lifetime alias。

| HBM slot | Size | 生命周期 | 可复用对象 |
|---|---:|---|---|
| `HiddenPing` | 234.4 MiB | 全部 block | block input/output |
| `HiddenPong` | 234.4 MiB | 全部 block | block input/output |
| `AttentionQ` | 240.0 MiB | attention 阶段 | padded 640，可与部分 FFN scratch alias |
| `AttentionK` | 240.0 MiB | attention 阶段 | padded 640，可与部分 FFN scratch alias |
| `AttentionV` | 240.0 MiB | attention 阶段 | padded 640，可与部分 FFN scratch alias |
| `AttentionO` | 240.0 MiB | attention 到 WO | padded 640，可选；若 WO tile-consume 可省 |
| `FfnW1` | 625.0 MiB | FFN 阶段 | 可 alias attention workspace |
| `FfnW3` | 625.0 MiB | FFN 阶段 | 可 alias attention workspace |
| `SmallScratch` | <64 MiB | 全流程 | norm、mask、tile scratch |

粗略 HBM 常驻压力：

```text
HiddenPing + HiddenPong: 468.8 MiB
Q/K/V/O worst-case:      960.0 MiB
FFN W1/W3:              1250.0 MiB
H0Skip optional:          234.4 MiB
```

Attention workspace 和 FFN workspace 生命周期不重叠，HBM ablation 版本应该通过 memory plan alias 复用。这样静态 HBM plan 才可能保持在 4GB 内，并保留足够 scratch 余量。

## 十一、权重和 init 设计

你的判断是正确的：如果权重操作尽可能静态化，新版本 runtime init 可以比旧版本轻很多。

旧版本 init 的重负担主要来自：

- 构造大量 module/class 对象。
- 构造 oneDNN memory descriptor 和 primitive descriptor。
- 声明并分配各模块私有 memory。
- runtime 做权重 reorder 或格式转换。
- 每个模块独立维护 layout 偏好。

FuxiNova 的 init 应该变成：

```text
load runtime config paths
  -> verify static config/version
  -> mmap/read prepacked weights
  -> verify checksums and pack metadata
  -> allocate static DDR/HBM memory plan
  -> set NUMA/HBM/thread affinity
  -> initialize small constants, masks, RoPE tables
```

应移到离线或 build-time 的工作：

| 工作 | Runtime init 是否执行 | 建议 |
|---|---|---|
| 权重 dtype conversion | 不执行 | 离线脚本完成 |
| SME B-side weight packing | 不执行 | 离线脚本完成 |
| const patch embedding 预计算 | 尽量不执行 | 如果 const 固定，离线或安装时生成 |
| oneDNN descriptor 构造 | 不执行 | 优化路径移除 oneDNN |
| module class tree 构造 | 不执行 | 使用 flat execution plan |
| HBM/DDR 大 buffer 分配 | 执行一次 | runtime init 必须做 |
| packed weight checksum | 执行 | 防止权重和 kernel layout 不匹配 |
| RoPE/mask 小表初始化 | 执行或加载 | 成本很小 |

因此，runtime init 不会完全消失，但会从“动态构造模型和转换权重”变成“加载已经准备好的静态资产并建立 memory plan”。这更符合 fixed-shape 高性能推理实现，也更容易在论文中解释。

## 十二、第一版实现优先级

建议第一版按以下顺序实现和验证：

1. `HiddenWindowMajor` index mapping，包括 unshifted 和 shifted。
2. Patch output 直接写 `HiddenWindowMajor` 的 reference 版本。
3. QKV flow benchmark，输入使用真实 hidden dump。
4. QKV v0：先实现 `QKV GEMM -> RoPE -> explicit pack_qkv_attention`，建立正确性和分段计时。
5. QKV v1：将 producer 升级为 direct packed writer，直接写 `QPackedAttention/KPackedAttention/VPackedAttention`。
6. Attention core v0 可先使用 materialized S/P 基础路径；Flash/online attention 作为后续优化和 ablation。
7. WO + gate/residual 直接写回 `HiddenWindowMajor`。
8. FFN v0 默认使用 DDR W1/W3 intermediates；HBM W1/W3 作为 ablation 开关。
9. Final deconv 先允许一次边界 conversion，再决定是否 custom deconv。

这条路径优先解决 30 个 block 中重复出现的数据移动问题，而不是先优化只发生一次的输入输出边界。
