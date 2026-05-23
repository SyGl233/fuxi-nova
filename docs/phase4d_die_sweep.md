# Phase 4D-A：full-die MPI sweep 设计

本实验用于验证两件事：

- 之前观察到的 NUMA/die 不稳定是否来自其它用户或系统占用。
- 在“每个 die 都被用满”的前提下，`4p / 8p / 12p / 16p` 的每 rank 性能是否接近。

默认运行配置：

```text
1die = NUMA 12-15      = 4p
2die = NUMA 8-15       = 8p
3die = NUMA 0-3,8-15   = 12p
4die = NUMA 0-15       = 16p
```

注意：如果把 `3die` 写成 `0-4,8-15`，会变成 `13p`，并且引入 NUMA4，不再是干净的 full-die 对照。因此脚本默认使用 `0-3,8-15`。如需复现这个诊断组合，可显式覆盖：

```bash
FUXI_NOVA_PHASE4D_CASES=3die \
FUXI_NOVA_PHASE4D_THREE_DIE_NUMA_LIST=0-4,8-15 \
./scripts/run_phase4d_die_sweep.sh
```

## 默认模型路径

该 sweep 使用当前主要优化路径：

```text
FFN tiled = 1
FFN packed-weight HBM staging = 1
FlashAttention = 1
Flash KV cache = 1
HBM workspace = 1
Patch GEMM K-blocking = 1
Patch GEMM K_TILE = 1536
Patch/Const Embed detail = 1
```

## 运行方法

目标机：

```bash
cd /root/shy/fuxi_nova
source /root/shy/fuxi_cpp/scripts-shy/kp.sourceme
./scripts/run_phase4d_die_sweep.sh
```

只跑某些 case：

```bash
FUXI_NOVA_PHASE4D_CASES="1die 2die" \
./scripts/run_phase4d_die_sweep.sh
```

如果本地已经完成编译和 NUMA binary/assets duplication：

```bash
FUXI_NOVA_SKIP_BUILD=1 \
./scripts/run_phase4d_die_sweep.sh
```

如果需要在 sweep 前准备 NUMA assets：

```bash
FUXI_NOVA_PREPARE_NUMA_ASSETS=1 \
./scripts/run_phase4d_die_sweep.sh
```

默认日志：

```text
logs_nova/phase4-d/die-sweep/1die-4p-numa12-15.log
logs_nova/phase4-d/die-sweep/2die-8p-numa8-15.log
logs_nova/phase4-d/die-sweep/3die-12p-numa0-3_8-15.log
logs_nova/phase4-d/die-sweep/4die-16p-numa0-15.log
```

## 预期判断口径

如果所有 die 状态健康，并且主要瓶颈是每 NUMA 私有资源，例如核心、私有 L2、本 NUMA HBM，理论上 `4p / 8p / 12p / 16p` 的每 rank `wall_ms`、`block_chain_ms`、`attention/ffn/patch` 分项应接近。

但“用满 die 后理论上一样”并不是绝对成立。仍然可能出现差异的共享资源包括：

- 每 die 共享 DDR 带宽，官方数据约 `180GB/s/die`。
- die 内或 die 间互连、内存控制器、系统级功耗/频率策略。
- MPI runtime、日志输出、OS jitter、后台系统进程。
- 如果 NUMA duplication 或 local allocation 不完全，权重或 workspace 可能跨 NUMA/die 访问。

因此本实验的主要判据不是只看总平均值，而是看：

- 每个 rank 的 `last_wall_ms` 是否同步。
- 每个 rank 对应真实 NUMA 后，慢 rank 是否固定落在某些 NUMA/die。
- 其它 rank 结束后，剩余 rank 是否再次出现明显拖尾。
- `patch_embed_timing_summary`、`attention_timing_summary`、`ffn_timing_summary` 是否只有某一类分项异常，还是整个 block 同时变慢。
