# Phase 2A: FFN Tiled 中间内存压缩

Phase 2A 把 SwinBlock 内部 FFN 从全量物化改成 row-tiled 流水。

## 修改前

原始 FFN 路径：

```text
norm2_out [80000,1536]
  -> W1 GEMM -> w1_gate [80000,4096]  625.0 MiB
  -> W3 GEMM -> w3_out  [80000,4096]  625.0 MiB
  -> SiLU(w1) * w3，原位写回 w1_gate
  -> W2 GEMM -> ffn_output [80000,1536] 234.4 MiB
```

`w1_gate + w3_out` 合计 1250.0 MiB，虽然只在 FFN 内部使用，但在 Phase1-B 的
`OneStepWorkspace` 中作为两个完整常驻 vector 分配。

## 修改后

默认路径变成：

```text
for each thread-owned row tile:
  norm2_out[row_tile]
    -> W1 GEMM -> thread_local_w1_gate [tile_rows,4096]
    -> W3 GEMM -> thread_local_w3_out  [tile_rows,4096]
    -> SiLU(w1) * w3，原位写回 thread_local_w1_gate
    -> W2 GEMM -> ffn_output[row_tile]
```

默认 `tile_rows=512`，`threads=36` 时：

```text
thread_local_w1_gate total = 36 * 512 * 4096 * 2 = 144.0 MiB
thread_local_w3_out  total = 36 * 512 * 4096 * 2 = 144.0 MiB
两者合计 = 288.0 MiB
```

因此 FFN 中间从 `1250.0 MiB` 降到 `288.0 MiB`，理论减少 `962.0 MiB`。

## 当前开关

生产入口 `fuxi_nova_one_step` 新增：

```text
--ffn-tiled 0|1
--ffn-tile-rows N
```

脚本环境变量：

```text
FUXI_NOVA_FFN_TILED=1
FUXI_NOVA_FFN_TILE_ROWS=512
```

默认启用 tiled FFN。若需要回退 Phase1-B 全量物化路径：

```bash
FUXI_NOVA_FFN_TILED=0 scripts/run_one_step.sh
```

tile rows 必须满足：

```text
ffn_tile_rows >= m_block
ffn_tile_rows <= 80000
ffn_tile_rows % m_block == 0
```

## 计时口径

旧路径的 `ffn.w1_ms / w3_ms / gate_ms / w2_ms` 是全局分段 wall time。

新 tiled 路径没有全局 W1/W3/gate/W2 barrier，每个线程在自己的 row tile 内流水执行。
因此 Phase 2A 中：

- `ffn.total_ms` 仍然是真实 FFN wall time。
- `ffn.w1_ms / w3_ms / gate_ms / w2_ms` 是各线程累计子阶段耗时的最大值，用于诊断，不应再理解成全局 barrier wall time。

## 预期

这一步主要目标是降低常驻 workspace，为后续 HBM memory plan 和 lifetime alias 做准备。性能可能受 tile rows 影响：

- `512` 行：内存较小，默认推荐先测。
- `1024` 行：kernel 调用次数更少，可能更快，但 FFN tile buffer 变成 576.0 MiB。
- `2048` 行：进一步减少调用次数，但 tile buffer 变成 1152.0 MiB，已经接近旧路径容量。

建议目标机先跑：

```bash
FUXI_NOVA_LOG_DIR=../logs_nova/phase2-a \
FUXI_NOVA_LOG_NAME=v1-1p-tile512.log \
FUXI_NOVA_FFN_TILED=1 \
FUXI_NOVA_FFN_TILE_ROWS=512 \
scripts/run_one_step.sh
```

12p 稳定 NUMA 集合：

```bash
FUXI_NOVA_LOG_DIR=../logs_nova/phase2-a \
FUXI_NOVA_LOG_NAME=v1-12p-tile512.log \
FUXI_NOVA_NUMA_LIST=0-3,8-15 \
FUXI_NOVA_MPI_NP=12 \
FUXI_NOVA_FFN_TILED=1 \
FUXI_NOVA_FFN_TILE_ROWS=512 \
scripts/run_one_step_mpi.sh
```

如果性能明显退化，优先 sweep：

```text
FUXI_NOVA_FFN_TILE_ROWS=512
FUXI_NOVA_FFN_TILE_ROWS=1024
FUXI_NOVA_FFN_TILE_ROWS=2048
```
