# Layout 和内存设计原则

本文档定义 FuxiNova 第一版 layout 和 memory policy。它故意比当前 `fuxi_cpp` 设计更严格：layout 是全局契约，不是各个模块内部的私有实现细节。

## 核心规则

每个热 tensor 都必须有明确的物理 layout。

任何阶段都不能悄悄把 tensor reorder 成自己的私有 layout，再把成本隐藏在 class 边界之后。如果 conversion 必须存在，它应该被表达为：

- 一个命名的 conversion stage，或者
- 一个 fused producer，直接写出 consumer 需要的 layout。

## 建议的核心类型

FuxiNova 应该使用项目自有的简单 descriptor：

```cpp
enum class DType {
    F32,
    BF16,
};

enum class MemoryTier {
    DDR,
    HBM,
};

enum class Layout {
    Unknown,
    InputNCHW,
    HiddenTokenMajor,
    HiddenGridNHWC,
    HiddenWindowMajor,
    QkvFusedTokenMajor,
    QPackedAttention,
    KPackedAttention,
    VPackedAttention,
    OPackedAttention,
    SmeA2Way,
    SmeB2Way,
    FfnIntermediate,
    BlockMajorMask,
    OutputNCHW,
};

enum class BufferId {
    Input85,
    Output85,
    Output70,
    HiddenPing,
    HiddenPong,
    Embed,
    ConstEmbed,
    QkvWorkspace,
    AttentionQ,
    AttentionK,
    AttentionV,
    AttentionO,
    AttentionScratch,
    FfnW1,
    FfnW3,
    FfnScratch,
    DeconvScratch,
    DumpScratch,
};
```

Kernel 热路径不应该依赖重量级 tensor object。kernel 应该接收 typed raw pointer 和固定编译期维度。调试和验证阶段可以使用轻量 `TensorView`：

```cpp
struct TensorView {
    void* data;
    DType dtype;
    Layout layout;
    MemoryTier tier;
    int64_t shape[6];
    int64_t stride[6];
};
```

`DType::F32` 主要用于权重源数据、reference path、dump/compare 和少量必须保留 fp32 的权重处理。FuxiNova 的优化推理路径不需要支持完整 fp32 activation execution；热路径 activation 默认按 bf16 设计。

## 静态 shape 策略

热路径维度应该放在一个中心 header 中，而不是分散成 magic number：

```cpp
static constexpr int kBatch = 1;
static constexpr int kInputChannels = 85;
static constexpr int kOutputChannels = 85;
static constexpr int kDidaChannels = 70;
static constexpr int kImageH = 1801;
static constexpr int kImageW = 3600;
static constexpr int kPatch = 9;
static constexpr int kGridH = 200;
static constexpr int kGridW = 400;
static constexpr int kTokens = 80000;
static constexpr int kHidden = 1536;
static constexpr int kFfnHidden = 4096;
static constexpr int kHeads = 24;
static constexpr int kHeadDim = 64;
static constexpr int kWindowH = 25;
static constexpr int kWindowW = 25;
static constexpr int kWindowTokens = 625;
static constexpr int kWindowTokensPadded = 640;
static constexpr int kWindows = 128;
static constexpr int kAttnTile = 128;
static constexpr int kBlocks = 30;
```

优化路径不应该把这些值作为运行时参数反复传递。运行时开关仍然可以用于验证和 backend 选择。

## Block canonical hidden layout

根据当前设计决策，block 内长期 canonical hidden layout 应该优先使用 `HiddenWindowMajor`，而不是沿用 PyTorch 的 row-major token order。`HiddenTokenMajor` 保留为 reference dump、过渡实现和与旧 C++ 对拍时的桥接 layout。

推荐的 block canonical layout：

```text
HiddenWindowMajor
logical:  hidden[window][window_token][channel]
shape:    [128,625,1536]
dtype:    optimized path 使用 bf16
physical: 每个 window 内 token 连续，每个 token 内 channel 连续
```

这个 layout 的主要动机是减少 Swin block 内重复出现的 window partition/reverse 和 cyclic roll 物化。Attention 的自然输入就是 window-major，因此让 block boundary 采用 window-major，可以把 attention 侧的 layout pressure 前移到 producer，而不是每个 block 内都重复整理。

这个 layout 仍然适合：

- 沿 channel 维度做 RMSNorm。
- FFN W1/W3/W2 GEMM，其中 `A` 仍可看成 `[tokens, hidden]`，只是 token 行顺序从 row-major 变成 window-major。
- residual add 和 gate multiply。
- block-to-block ping/pong。

需要注意：

- 线性层权重按 channel 维度工作，token 顺序变化不要求改变权重数学含义。
- 如果某个 packed GEMM 或 cache-blocking 方案对 token 行顺序有假设，packing 脚本和 layout 文档必须显式说明。
- final deconv 和外部 dump 可能需要 window-major 到 grid/NCHW 的 index mapping，但这类转换只发生在边界，优先级低于 30 个 block 内的重复转换。
- Shifted-window block 不应该物化完整 cyclic roll；更合理的方向是在 window-major producer/consumer 中用 index mapping 表达 shift。

## Packing 分层策略

FuxiNova 需要明确区分三类 layout，否则全局数据流会被某个 kernel 的内部格式污染，重新变得复杂。

### 1. Canonical layout

Canonical layout 是跨 stage 保存的物理布局。它应该稳定、可 dump、可对拍，并且不和某个具体 micro-kernel 过度绑定。

当前决策：

```text
Block boundary canonical layout:
  HiddenWindowMajor [128,625,1536]
```

`HiddenWindowMajor` 不应该进一步替换成 `SmeA2Way` 这类 kernel packing layout。原因是同一份 block hidden 需要服务 QKV、FFN、residual、dump、final deconv 等多个 consumer。把 block boundary 绑定到某个 GEMM packing，会让其他 consumer 付出反向 unpack 或重新解释成本。

### 2. Consumer packed layout

Consumer packed layout 是下游 stage 的真实输入布局，可以出现在 stage 边界上。例如 attention core 的输入：

```text
QPackedAttention
KPackedAttention
VPackedAttention
OPackedAttention
```

这类 layout 可以被数据流图展示，因为它不是某个单条 SME 指令的临时格式，而是 attention consumer 的稳定输入契约。

### 3. Kernel micro packing

Kernel micro packing 是某个 kernel 内部为了 SME/SVE/VL/cache 而使用的临时布局，例如：

```text
SmeA2Way
SmeB2Way
VL-dependent interleave
tile-local padding
625 -> 640 padding
```

这类 layout 默认不应该成为全局数据流主布局。它应该存在于 kernel、packing helper 或 weight pack metadata 内部，并通过计时项和字节量统计暴露成本。

## Activation packing 路线

权重 packing 和 activation packing 应分开处理。

权重是静态的，应该从第一版就尽量离线 pack：

```text
canonical weight
  -> offline pack script
  -> packed weight file
  -> runtime load + checksum
```

Activation 只能在运行时产生，因此所谓 activation prepack 实际上有两种路径：

```text
v0: producer writes simple/canonical output -> explicit pack stage -> consumer packed layout
v1: producer directly writes consumer packed layout
```

当前建议：

1. 第一版正确性路径优先实现 v0，显式保留 pack stage 并计时。
2. QKV 是第一批升级到 v1 的目标，因为 Q/K/V compact 总量约 `703.1 MiB bf16`，padded attention layout 总量约 `720.0 MiB bf16`，且 producer 和 attention consumer 紧邻。
3. Block boundary 仍保持 `HiddenWindowMajor`，不因 QKV 或 FFN 的 packing 需求改变。
4. 如果某个 v1 direct writer 失败或精度不稳定，必须能 fallback 到 v0 显式 pack 路径对拍。

## Attention layout 候选

Attention 的优化 layout 应该从 consumer 反推：

```text
Q/K/V logical shape:
  [window][head][window_token][head_dim]
```

目标物理 layout 进一步按 tile 拆分，并在 attention consumer layout 中把 token 维度从 625 pad 到 640：

```text
QPackedAttention:
  valid tokens: 625
  padded tokens: 640
  [window][head][q_block][q_local][dim_pair/interleave]

KPackedAttention:
  valid tokens: 625
  padded tokens: 640
  [window][head][k_block][dim_pair][k_local]

VPackedAttention:
  valid tokens: 625
  padded tokens: 640
  [window][head][v_block][v_local][dim/interleave]
```

Padding 只进入 attention consumer packed layout，不进入 block boundary canonical layout。`HiddenWindowMajor` 仍保持 `[128,625,1536]`，避免 QKV/WO/FFN/RMSNorm/residual 被迫处理 2.4% dummy token。

精确公式取决于最终选择的 SME attention kernel。关键要求是 QKV projection 加 RoPE 最终应该直接写出这个 layout：

v0 正确性路径：

```text
HiddenWindowMajor
  -> QKV output in simple contiguous window/head layout
  -> RoPE
  -> explicit pack_qkv_attention
  -> QPackedAttention / KPackedAttention / VPackedAttention [128,24,640,64]
```

v1 优化路径：

```text
HiddenWindowMajor
  -> fused QKV SME/KBLAS reference
  -> RoPE while registers/cache are hot
  -> QPackedAttention / KPackedAttention / VPackedAttention [128,24,640,64]
```

这可以避免：

- 三个通用 row-major layout 的 Q/K/V 输出 tensor。
- 单独遍历 Q/K 的 RoPE pass。
- 单独的 Q/V reorder。
- 单独的 K tile packing。

注意：v1 是优化目标，不应阻塞 v0 正确性实现。v0 必须把 `pack_qkv_attention` 单独计时和统计字节量，这样后续才能证明 direct writer 是否真的消除了瓶颈。

## FFN layout 候选

安全的初始 FFN layout 是：

```text
FfnIntermediate:
  w1_out[token][ffn_channel]
  w3_out[token][ffn_channel]
  shape: [80000,4096]
```

这与 PyTorch 模型概念上的 channel layout 一致，但 token 行顺序可以继承 `HiddenWindowMajor`。之前测量已经说明，把这些中间结果放入 HBM 是有效路径之一，但在 FuxiNova 第一版中 HBM 只作为 ablation 开关，不进入默认实现。

未来可以设计 streaming layout，避免完整物化：

```text
for f_tile in FFN hidden dim:
    W1 tile -> W3 tile -> SiLU gate tile
    immediately accumulate W2 contribution
```

这个未来设计应该独立于旧的 `FUXI_OPT_TILED_FFN` 路径。旧 tiled FFN 路径已经测出较慢，不应直接复用。

## Memory tier 策略

FuxiNova v0 应该先使用静态分配：

- 所有大型 activation/workspace buffer 在初始化阶段分配。
- 热路径中不做 `malloc/free`。
- 每个 `BufferId` 的 HBM/DDR placement 显式指定。
- 即使第一版 allocator 很简单，也要记录 buffer lifetime。

第一版默认策略：DDR-first。

理由：

- 不做 FlashAttention 时，完整物化 `S/P [640,640]` 会造成很大的 attention workspace 压力，不能把 HBM 作为默认假设。
- HBM 本身有论文 ablation 价值，应该作为显式开关衡量，而不是混入第一版 baseline。
- 第一版目标是先得到正确、可跑、可对拍的去框架 Nova；HBM placement 在 correctness 稳定后再作为独立变量加入。

默认 placement：

| Buffer 类别 | 默认 tier | 原因 |
|---|---|---|
| Hidden ping/pong | DDR | v0 baseline 简单、容量安全 |
| Attention Q/K/V/O workspace | DDR | materialized attention 基础路径可能产生大 workspace，HBM 不作为默认 |
| FFN W1/W3 intermediates | DDR | HBM 后续作为 ablation 开关 |
| Time embed / 小向量 | DDR | 字节量低 |
| Weights | DDR | 每 NUMA 只有 4GB HBM；权重常驻 HBM 不作为第一版目标 |
| Debug dumps | DDR | 非热路径 |
| Final output | DDR | 外部接口和文件输出 |

HBM ablation 策略：

| Buffer 类别 | 初始 tier | 原因 |
|---|---|---|
| Hidden ping/pong | HBM candidate | 30 个 block 中反复读写 |
| Attention Q/K/V/O workspace | HBM candidate | layout/packing 和 attention core workspace；必须避免 full S/P 进入 HBM |
| FFN W1/W3 intermediates | HBM candidate | 已经测得是强 HBM 收益点 |
| Time embed / 小向量 | DDR 或小 HBM scratch | 字节量低 |
| Weights | 初始放 DDR | 每 NUMA 只有 4GB HBM；activation 收益已被证明 |
| Debug dumps | DDR | 非热路径 |
| Final output | DDR | 外部接口和文件输出 |

也就是说，`MemoryTier::HBM`、`HbmLease` 和后续 allocator 接口需要保留，但默认 build/runtime 不应该依赖 HBM。后续再用类似 `FUXI_NOVA_HBM=ON` 或 runtime config 打开 HBM ablation。

## 动态 HBM 兼容性

v0 allocator 可以是静态的，但 API 应该预留动态 HBM 调度能力：

```cpp
struct HbmLease {
    void* ptr;
    size_t bytes;
    int slot;
};

HbmLease acquire_hbm_scratch(size_t bytes, const char* purpose);
void release_hbm_scratch(HbmLease lease);

Event prefetch_to_hbm_async(HbmLease dst, const void* src, size_t bytes);
void wait_event(Event event);
```

第一版实现可以是同步的，甚至可以是 no-op wrapper。但接口应该先存在，这样未来加入 DDR->HBM prefetch 和 compute/copy overlap 时，不需要改动每个 stage。

在真正实现动态 prefetch 之前，必须先用 microbench 证明目标平台是否具有可用的异步 DDR<->HBM 传输能力。如果传输本质上只是 CPU `memcpy`，prefetch 仍然可以建模，但它会消耗核心和带宽，必须用测量证明收益。

## Reorder 记账

每个 layout conversion 都应该记录：

```text
name
source layout
destination layout
shape
dtype
bytes read
bytes written
producer stage
consumer stage
can be fused?
can write consumer layout directly?
```

超过小阈值的 conversion 还应该有计时 tag。一个合理阈值是一个完整 hidden tensor：

```text
80000 * 1536 * 2 bytes = 245,760,000 bytes ≈ 234.4 MiB
```

任何这种规模、并且在 30 个 block 中重复出现的 conversion，都是一等性能风险。

## KBLAS fallback 不能拥有 layout

KBLAS 可以作为 fallback backend，但它不能拥有 tensor abstraction。KBLAS 只接收 FuxiNova layout 提供的 raw pointer 和 leading dimension，不应该引入 oneDNN descriptor 或隐藏 reorder。

可接受：

```text
HiddenWindowMajor A + packed/reference B -> KBLAS GEMM -> explicit output layout
```

不可接受：

```text
wrap tensor in dnnl::memory -> let library choose layout -> reorder back
```

## Layout 决策和剩余问题

已确认决策：

1. Block 内长期 canonical hidden layout 优先采用 `HiddenWindowMajor`。
2. `HiddenTokenMajor` 保留为 reference/transition layout，不作为最终优化路径的核心 layout。
3. 第一版 QKV flow benchmark 优先使用真实 hidden dump，而不是只使用 synthetic input。
4. Dump 目录和命名采用 `04_reference_and_validation.md` 中定义的 FuxiNova 规范。
5. HBM 不进入第一版默认路径；作为后续 ablation 开关。动态 HBM prefetch/overlap 不进入第一版实现，先保留接口，等待平台能力确认和 microbench 数据。
6. 权重 packing 尽量离线静态完成；activation packing 先保留显式 pack stage，再把热点 producer 升级为 direct packed writer。

仍需通过实现或 microbenchmark 回答的问题：

1. Shifted-window attention 的 index mapping 具体如何表达，才能完全避免 cyclic roll 物化？
2. Final deconv 是否直接消费 `HiddenWindowMajor`，还是允许一次最终 NCHW conversion？
3. QKV direct writer 应该写出三个独立 attention layout，还是一个 interleaved QKV layout？
4. 对于非对齐 conv/deconv 或边界 shape，padding 和 masked SME tail 哪一个更值得？
5. FFN streaming 是否能在 `HiddenWindowMajor` token 顺序下稳定超过 HBM intermediate 策略？

这些剩余问题仍然应该由针对性 microbenchmark 回答，而不是靠猜测决定。
