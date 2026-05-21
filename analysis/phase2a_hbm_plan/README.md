# Phase2A HBM Workspace 分配方案

本目录记录 Phase2A 之后的 HBM workspace 方案。

文件：

- `phase2a_hbm_workspace_plan.svg`
- `phase2a_workspace_sizes.csv`
- `hbm_slots.csv`
- `generate_hbm_plan.py`

## 当前尺寸判断

Phase2A 之后，默认 `threads=36, ffn_tile_rows=512` 时，`OneStepWorkspace` 的逻辑 tensor 合计约 `8968.9 MiB / 8.76 GiB`。

这个数值比 Phase1-B 的 9.70 GiB 低约 962 MiB，原因是 `w1_gate + w3_out` 从完整 `[80000,4096] * 2 = 1250.0 MiB` 变成 `36 * 512 * 4096 * 2 * 2 = 288.0 MiB`。

单 NUMA HBM 只有 4 GiB，因此 Phase2A 后仍然不能把所有逻辑 workspace 独立放入 HBM。必须使用静态 arena + 生命周期 alias。

## 推荐 HBM 静态槽位

```text
slot_L0      1536 MiB  patch_im2col -> fused_qkv/O_packed -> upper_deconv_gemm
slot_L1       768 MiB  packed Q/K/V -> Phase2A FFN tile -> lower_deconv_gemm
slot_H0       256 MiB  hidden 临时槽 1
slot_H1       256 MiB  hidden 临时槽 2
slot_H2       256 MiB  hidden 临时槽 3
slot_STATE    256 MiB  block_hidden，30 blocks HBM 常驻
slot_SCRATCH  192 MiB  Projection/RoPE/Attention scratch
guard         576 MiB  对齐、页粒度、未来 metadata 和调试余量
```

主动分配合计 3520 MiB，预留 576 MiB guard。

## 关键决策

- `patch_im2col` 可以放 HBM，但不能作为独立常驻 vector；patch 结束后应释放/alias 到 Attention 和 deconv 的大槽。
- `block_hidden` 建议 HBM 常驻，因为它贯穿 30 个 block 且每层都读写。
- `h0` 默认不放 HBM。它从 patch 后保留到 final AdaLN，但中间 30 个 block 不访问，放 HBM 会长期占用 234 MiB 热容量。
- `fused_qkv`、packed Q/K/V、Phase2A FFN tile 是 block 内最重要的 HBM 对象，但 Attention 和 FFN 生命周期不重叠，应复用同一批大槽。
- `upper_deconv_gemm` 当前完整物化 1.39 GiB，可以复用 `slot_L0`。后续如果做 deconv tiled，`slot_L0` 可进一步缩小。

## 关于“精确统计”

当前 CSV/图表对 `OneStepWorkspace` 中具名 tensor 的逻辑元素数是精确的：shape、dtype、元素数都来自当前代码常量和构造函数。

但它不是完整进程 RSS 统计，也不是运行时 allocator 实测值。未包含：

- `std::vector::capacity()` 可能大于 `size()` 的实现细节。
- malloc/posix_memalign/libnuma 的 metadata、页对齐、透明大页或 NUMA page policy 影响。
- 外部运行输入输出：`dida_input` 和 `dida_output` 各约 1.69 GiB，`forcing` 约 49.5 MiB。
- `OneStepAssets`：权重、packed weights、const input、mean/std、channel mask、RoPE cos/sin、mask 等。
- 初始化阶段的短生命周期峰值，例如 raw weight 读入后再 pack 的临时副本。
- MPI runtime、线程栈、动态库、文件缓存、最终 reference check 读入的 Stage10-C dump。

因此，当前统计适合做 workspace 设计和 HBM slot plan；若要精确到运行时内存占用，需要新增 `WorkspaceAccounting`，打印每个 vector 的 `size/capacity/bytes/tier/numa_node`，再结合 `/proc/self/status` 的 VmRSS/VmHWM。
