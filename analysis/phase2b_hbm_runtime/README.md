# Phase 2B HBM Runtime Workspace

本目录记录 Phase 2B 第一版 HBM runtime workspace 接入。

## 实现范围

Phase 2B v1 没有一次性把 `OneStepWorkspace` 的所有 tensor 都放入 HBM，而是先迁移生命周期清晰、尺寸大、访存热度高的 workspace：

```text
slot_L0 1536 MiB:
  patch_im2col
  fused_qkv + attention_packed_output
  upper_deconv_gemm

slot_L1 768 MiB:
  packed_q + packed_k + packed_v
  tiled FFN w1_gate + w3_out
  lower_deconv_gemm

slot_STATE 256 MiB:
  block_hidden
```

默认 `threads=36, ffn_tile_rows=512` 时，上述 HBM 逻辑对象合计约 4774.3 MiB；通过 slot alias，实际 HBM 物理分配为 2560 MiB。

这些对象复用同一批 HBM slot，但不会在同一生命周期内互相覆盖。`norm1_out`、`shifted_attn_input`、`wo_input`、`after_attn`、`norm2_out`、`ffn_output` 等 hidden 临时张量仍然留在 DDR；这是为了避免第一版引入复杂 alias 语义后难以定位正确性问题。

HBM slot 分配后会清零一次，使语义对齐原先 `std::vector(size)` 的零初始化。这部分只发生在 workspace 初始化阶段，不属于单步推理 wall time。

## 内存监控

`fuxi_nova_one_step` 新增运行参数：

```text
--memory-report 0|1
--memory-detail 0|1
```

`--memory-report 1` 会输出：

```text
memory_status:
  /proc/self/status 中的 VmRSS / VmHWM / VmSize

workspace_accounting:
  OneStepWorkspace 具名 tensor 的 logical bytes
  DDR vector/scratch 的 capacity bytes
  HBM slot 的 physical capacity bytes
```

`--memory-detail 1` 会额外输出每个 workspace buffer 的明细。MPI 下默认不建议打开 detail，否则日志会很长。

注意：workspace accounting 是对 `OneStepWorkspace` 的运行时分配统计，不等价于完整进程 RSS。完整 RSS 还包含输入输出 f32 buffer、权重和 packed weights、初始化临时权重、MPI runtime、线程栈、动态库和文件缓存。

## 运行方法

1p HBM：

```bash
FUXI_NOVA_LOG_DIR=../logs_nova/phase2-b \
FUXI_NOVA_LOG_NAME=v1-1p-hbm.log \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_MEMORY_REPORT=1 \
FUXI_NOVA_MEMORY_DETAIL=0 \
scripts/run_one_step.sh
```

12p HBM：

```bash
FUXI_NOVA_LOG_DIR=../logs_nova/phase2-b \
FUXI_NOVA_LOG_NAME=v1-12p-hbm.log \
FUXI_NOVA_NUMA_LIST=0-3,8-15 \
FUXI_NOVA_MPI_NP=12 \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_MEMORY_REPORT=1 \
FUXI_NOVA_MEMORY_DETAIL=0 \
scripts/run_one_step_mpi.sh
```

在当前目标机上，诊断显示 `CPU NUMA0 + HBM16` 配对不稳定，但 `0+17`、`1+16`、`1+17` 都稳定。包含 NUMA0/1 的 HBM 多进程测试建议固定交换 0/1 的 HBM 映射：

```bash
FUXI_NOVA_LOG_DIR=../logs_nova/phase2-b \
FUXI_NOVA_LOG_NAME=v2-12p-hbm-map-swap01.log \
FUXI_NOVA_NUMA_LIST=0-3,8-15 \
FUXI_NOVA_MPI_NP=12 \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_HBM_NODE=-1 \
FUXI_NOVA_HBM_NODE_MAP=0:17,1:16 \
FUXI_NOVA_MEMORY_REPORT=1 \
FUXI_NOVA_MEMORY_DETAIL=0 \
scripts/run_one_step_mpi.sh
```

后续实测表明，即使交换 `0/1` 的 HBM 映射，NUMA0 仍可能出现不稳定。短期主线建议改用稳定 NUMA 子集做 HBM/算子优化对比：

```bash
FUXI_NOVA_LOG_DIR=../logs_nova/phase2-b \
FUXI_NOVA_LOG_NAME=v2-8p-numa8-15-hbm-hidden.log \
FUXI_NOVA_NUMA_LIST=8-15 \
FUXI_NOVA_MPI_NP=8 \
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_HBM_NODE=-1 \
FUXI_NOVA_MEMORY_REPORT=1 \
FUXI_NOVA_MEMORY_DETAIL=0 \
scripts/run_one_step_mpi.sh
```

这个口径适合工程调优，但论文中应明确写为 stable NUMA subset，而不是完整 16p。

脚本在 `FUXI_NOVA_HBM_WORKSPACE=1` 时会自动用 `FUXI_NOVA_ENABLE_NUMA=ON` 编译。若手动跳过编译，需要确保已有 binary 是 `-DFUXI_NOVA_ENABLE_NUMA=ON` 构建，否则程序会在启动时直接报错。

默认 `FUXI_NOVA_HBM_NODE=-1`，程序会根据当前 rank 的 CPU affinity 自动推断 HBM NUMA node：

```text
hbm_node = FUXI_NOVA_HBM_NODE_BASE + first_allowed_cpu / FUXI_NOVA_CPU_STRIDE
默认：16 + first_allowed_cpu / 38
```

`FUXI_NOVA_HBM_NODE_MAP` 只在 `FUXI_NOVA_HBM_NODE=-1` 时生效，格式为 `cpu_numa:hbm_node` 的逗号分隔列表。没有写进 map 的 NUMA 仍使用默认本地映射。

如果要手动指定单进程 HBM node：

```bash
FUXI_NOVA_HBM_WORKSPACE=1 \
FUXI_NOVA_HBM_NODE=16 \
scripts/run_one_step.sh
```

## Phase2B v2 HBM Slot

v2 在 v1 的 `L0/L1/STATE` 基础上新增 `H0/H1/H2` 三个 256 MiB hidden slot：

```text
slot_L0      1536 MiB  patch_im2col -> fused_qkv/O_packed -> upper_deconv_gemm
slot_L1       768 MiB  packed Q/K/V -> FFN tile -> lower_deconv_gemm
slot_H0       256 MiB  patch/const GEMM, norm1, wo_input, canonical attention, norm2, final token
slot_H1       256 MiB  patch/const middle, h_start, shifted input, attention windows output, ffn_output
slot_H2       256 MiB  const_embed, after_attention, final_h
slot_STATE    256 MiB  block_hidden
```

物理 HBM workspace 为 `3328 MiB`。每个 hidden tensor 逻辑大小为 `234.375 MiB`，因此可以安全放入 256 MiB slot。`h0` 仍保留在 DDR，因为它生命周期很长但在 30 个 Swin blocks 中间不访问。

相对 v1，v2 会把 16 个 hidden-sized DDR vector 变成 3 个 HBM alias slot。预期 `workspace_accounting` 的 physical capacity 从约 `6754.7 MiB` 降到约 `3772.7 MiB`；logical tensor 总量基本不变，HBM logical 会增加、DDR capacity 会显著下降。

`slot_SCRATCH` 仍未迁移；当前 per-thread scratch 还由独立 vector/posix allocation 管理，适合作为 v3 单独处理。

## 后续方向

- 如果 Phase 2B v2 正确性通过且性能有收益，再考虑迁移 per-thread `slot_SCRATCH`，进一步减少 DDR scratch 读写。
- 如果 HBM 收益不明显，优先检查 `workspace_accounting` 和 `VmRSS/VmHWM`，确认实际热对象是否进入 HBM，以及进程是否仍被输入输出/权重 RSS 主导。
- deconv 当前仍完整物化 `upper_deconv_gemm`，后续做 deconv tiled 后可以缩小 `slot_L0`，给 hidden/scratch 留出更多 HBM 空间。
