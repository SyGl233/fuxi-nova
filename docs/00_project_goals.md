# FuxiNova 项目目标

## 目的

FuxiNova 是针对 9km FuXi 模型重新设计的固定形状推理实现。它不是通用深度学习运行时，也不应该被设计成一个小型框架。这个新版本的核心目标是围绕全局数据流、显式 tensor layout、SME 专用 kernel 和 HBM 感知的内存规划重新组织模型。

这次重写的直接原因是架构问题：当前 `fuxi_cpp` 实现太接近 PyTorch 的模块结构。每个子模块维护自己的 `dnnl::memory` 描述符，并且经常把输入转换成该模块内部偏好的 layout。这个设计让早期功能迁移更容易，但也在模块边界引入了大量重复的 reorder/copy。对于 30 个 Swin block 来说，即使每个 block 只多一次完整 hidden tensor 的无效 reorder，最终代价也会被放大 30 倍。

因此，FuxiNova 应该围绕全局执行计划设计，而不是围绕彼此独立的模块类设计。

## 参考输入

第一轮设计使用以下本地参考：

- `fuxi_py/main.py`：9km Python 入口和当前运行逻辑。
- `fuxi_py/inference.py`：输入生成、归一化 wrapper、通道映射、forcing 更新和模型构造。
- `fuxi_py/model.py`：PyTorch 模型定义和 forward graph。
- `fuxi_cpp`：当前 C++ 实现、二进制 dump/check 基础设施、性能日志和已有优化工作。
- `fuxi_intro.pptx`：模型结构、参数量估算、FLOP 估算和内存估算。
- `optimization_journal_fuxi.html`：优化历史和已经测量出的瓶颈。

## 非目标

FuxiNova 应该明确避免以下目标：

- 优化路径不支持任意图像大小、patch 大小、hidden 维度或 head 数。
- 不使用 `dnnl::memory` 作为核心 tensor 表示。
- 如果 PyTorch 风格的模块边界会导致额外 reorder/copy，就不保留这些边界。
- 不为了通用抽象牺牲显式数据移动控制。
- 不把 KBLAS 当成最终主优化实现；KBLAS 可以作为 fallback/reference backend。

## 固定 9km 模型配置

优化路径应该围绕固定常量编译：

| 项目 | 数值 | 来源 / 备注 |
|---|---:|---|
| Batch | `1` | Python/PPT |
| 模型输入通道 | `85` | `fuxi_py/inference.py` 中的 `Fuxi_channel` |
| 外部 DIDA 输入通道 | `70` | `DIDA_channel`；会映射到 85 个模型通道 |
| 图像尺寸 | 输入 `1801 x 3600`，有效 patch grid `200 x 400` | Python config 使用 `1801`；PPT FLOP 估算为方便整除使用 `1800` |
| Patch size / stride | `9 x 9` | Python config 和 PPT |
| Token grid | `200 x 400` | 来自 Conv2d kernel/stride 的 floor 结果，与 PPT 一致 |
| Token 数 | `80000` | `200 * 400` |
| Hidden dimension | `1536` | Python config |
| Head 数 | `24` | Python config |
| Head dim | `64` | `1536 / 24` |
| Window size | `25 x 25` | Python config |
| Window token 数 | `625` | `25 * 25` |
| Window 数 | `128` | `200/25 * 400/25 = 8 * 16` |
| Swin block 数 | `30` | `depths=[5,5,5,5,5,5]` |
| FFN hidden dim | `4096` | PyTorch `SwiGLU_FFN` 公式向 256 的倍数取整 |
| Decoder 输出通道 | `85` | `upper=65`，`lower=20` |
| 最终导出通道 | `70` | `degenerate_output()` 将模型输出映射回 DIDA 通道 |

## 架构原则

1. 使用全局执行计划，而不是一棵自包含 operator class 树。
2. 热路径维度使用编译期常量。
3. 热 tensor 由项目自有的 memory plan 分配 raw pointer，不以 `dnnl::memory` 表示。
4. 把 tensor layout 视为全局契约。只要可行，producer 应该直接写出 consumer 需要的 layout。
5. 每一次 layout conversion 都必须显式命名、显式计时、显式统计字节量。
6. 推理热路径中不做内存分配和释放。
7. 第一版默认使用 DDR-first 静态分配；HBM 不进入默认路径，只作为后续 ablation 开关。memory API 仍预留未来 HBM placement、prefetch 和 lease 调度能力。
8. 热 GEMM 类工作优先使用 SME kernel。KBLAS 保留为开发 fallback 和性能 baseline，而不是最终论文主路径。
9. 逐步与 PyTorch 和现有 C++ 二进制 dump 对拍。
10. 优先优化 16 进程 NUMA 吞吐，同时不能显著牺牲 1 进程性能。

## oneDNN 移除策略

FuxiNova 的优化路径不应该再把 oneDNN 当作内存架构。

允许：

- oneDNN 可以继续存在于旧的 `fuxi_cpp` baseline 中。
- 如有必要，可以在临时 reference bridge 中使用 oneDNN 辅助验证。
- 临时 oneDNN fallback 必须清晰标注，并且不能计入优化路径结论。

优化路径中不允许：

- 以 `dnnl::memory` 作为主要 tensor object。
- 以 oneDNN reorder 作为隐式 layout conversion。
- 让 oneDNN primitive descriptor 决定热 tensor layout。
- 在 forward 阶段通过 oneDNN descriptor 做权重 reorder。

FuxiNova 应该改用：

- `MemoryTier`：`DDR` / `HBM`。
- `Layout`：项目自定义物理 layout。
- `BufferId`：项目自定义命名 buffer。
- `MemoryPlan`：静态分配和未来动态 HBM 调度接口。
- kernel 内直接使用 `float*` / `bf16*` / packed SME pointer。

## 后端策略

优化方向是 SME-first，但开发阶段需要保留 fallback：

| Backend | 作用 |
|---|---|
| Scalar/reference | 小规模测试和边界情况的正确性 oracle |
| KBLAS fallback | GEMM 性能 baseline 和调试 fallback |
| SME optimized | 热 GEMM 与 fused layout-producing kernel 的目标后端 |

最终 optimized build 可以禁用 KBLAS，但早期实现不应该过早删除 fallback。对于一次完整模型重写来说，没有 fallback 会让调试风险不必要地升高。

## 第一个里程碑

第一个里程碑不是可运行的完整模型，而是正确的设计基础：

- 记录完整 PyTorch 模型数据流。
- 定义初始 layout 和 memory 原则。
- 定义第一版执行计划和验证策略。
- 确定第一个实现 slice。

推荐的第一个实现 slice 是 production-like QKV flow：

```text
HiddenWindowMajor canonical
  -> norm/modulation input
  -> fused QKV projection
  -> RoPE
  -> attention packed Q/K/V layout
```

这个 slice 直接针对当前 16p 瓶颈 `Acquire QKV`，能承接之前 Stage 15 的 SME scratch-pack 结果，也能验证 window-major block layout 是否能减少 attention 前后的重复数据整理。
