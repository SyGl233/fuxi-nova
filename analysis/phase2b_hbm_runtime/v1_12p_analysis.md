# Phase 2B v1 12p HBM 结果分析

日志：

```text
logs_nova/phase2-b/v1-12p.log
```

## 运行配置

```text
np=12
NUMA_LIST=0,1,2,3,8,9,10,11,12,13,14,15
threads=36
m_block=64
ffn_tiled=1
ffn_tile_rows=512
hbm_workspace=1
memory_report=1
memory_detail=0
NUMA duplication=1
rank assets=1
```

rank 到 NUMA 的映射：

```text
rank0  -> numa0   cpu=0-35    hbm_node=16
rank1  -> numa1   cpu=38-73   hbm_node=17
rank2  -> numa2   cpu=76-111  hbm_node=18
rank3  -> numa3   cpu=114-149 hbm_node=19
rank4  -> numa8   cpu=304-339 hbm_node=24
rank5  -> numa9   cpu=342-377 hbm_node=25
rank6  -> numa10  cpu=380-415 hbm_node=26
rank7  -> numa11  cpu=418-453 hbm_node=27
rank8  -> numa12  cpu=456-491 hbm_node=28
rank9  -> numa13  cpu=494-529 hbm_node=29
rank10 -> numa14  cpu=532-567 hbm_node=30
rank11 -> numa15  cpu=570-605 hbm_node=31
```

## 正确性与内存

正确性：

```text
nonfinite_dida_output=0
所有 rank checksum_dida_output=3247763017.717733
```

workspace accounting 每个 rank 一致：

```text
logical_mib=8968.995 MiB
capacity_mib=6754.688 MiB
ddr_logical_bytes=4398449616
ddr_capacity_bytes=4398449616
hbm_logical_bytes=5006222848
hbm_capacity_bytes=2684354560
hbm_capacity_mib=2560.000 MiB
```

判断：

- HBM slot 已按预期生效：逻辑 HBM tensor 约 4774.3 MiB，通过 alias 后物理 HBM 分配为 2560 MiB。
- 运行结束各 rank RSS 约 13.55 GB，符合输入输出、权重、DDR workspace 与 2.5 GiB HBM slot 同时存在的预期。

## 性能

整体结果：

```text
one_step_wall_avg_ms:
  rank_avg=69605.386
  rank_min=62374.106
  rank_max=85761.925
```

对比 Phase2A：

```text
Phase2A v1-12p:
  rank_avg=79549.6ms
  rank_min=67639.8ms
  rank_max=129916.6ms

Phase2B HBM v1-12p:
  rank_avg=69605.4ms
  rank_min=62374.1ms
  rank_max=85761.9ms
```

HBM v1 相比 Phase2A 明显改善了平均值和最坏值，但仍存在长尾。

rank wall time：

```text
rank0  numa0   wall=85761.925ms  block_chain=80028.211ms
rank1  numa1   wall=66077.223ms  block_chain=60298.362ms
rank2  numa2   wall=63916.490ms  block_chain=58170.753ms
rank3  numa3   wall=62374.106ms  block_chain=56554.760ms
rank4  numa8   wall=69662.356ms  block_chain=63688.809ms
rank5  numa9   wall=70007.076ms  block_chain=64039.749ms
rank6  numa10  wall=69799.337ms  block_chain=63840.890ms
rank7  numa11  wall=69833.038ms  block_chain=63847.125ms
rank8  numa12  wall=69045.493ms  block_chain=63053.871ms
rank9  numa13  wall=69234.720ms  block_chain=63332.983ms
rank10 numa14  wall=68900.492ms  block_chain=62935.917ms
rank11 numa15  wall=70652.372ms  block_chain=64864.334ms
```

## rank0 长尾

这次主要长尾不是 `numa4/numa12`，而是 `rank0/numa0`。异常集中在最后 4 个 block，且几乎全部来自 attention：

```text
rank0 block26: block=3663.5ms  attention=2988.6ms  ffn=621.6ms
rank0 block27: block=5076.2ms  attention=4451.2ms  ffn=562.5ms
rank0 block28: block=8136.9ms  attention=7487.4ms  ffn=596.8ms
rank0 block29: block=5966.5ms  attention=5373.8ms  ffn=530.2ms
```

其余 rank 的 block time 基本在 1.9-2.3s 区间，最慢 attention 通常约 1.0-1.2s；只有 rank0 后段 attention 突然升到 3.0-7.5s。

判断：

- 这不像 HBM slot alias 或 correctness 问题。若是 HBM 绑定错误或 kernel 逻辑错误，应当更稳定地影响同一个算子或所有 rank。
- 这也不像单纯 DDR/HBM 带宽瓶颈，因为 rank0 的 FFN 在异常 block 反而较快，异常集中在 attention。
- 更像运行中途的 CPU 抢占、系统噪声、IRQ/ksoftirqd、MPI/launcher 噪声或其他用户进程干扰。`numa0` 包含 CPU0-35，通常更容易承载系统 housekeeping 和未绑定进程。

## 后续验证建议

1. 重复跑 2-3 次 `FUXI_NOVA_SKIP_BUILD=1` 的 Phase2B 12p，确认慢 rank 是否固定为 rank0/numa0，还是会漂移。
2. 跑一个避开 numa0 的对照，例如 `FUXI_NOVA_NUMA_LIST=1-3,8-15` 的 11p，确认 rank0/numa0 是否是主要噪声源。
3. 跑一个保留 numa0 但避开每个 NUMA 第一个 CPU 的对照，例如 `FUXI_NOVA_THREADS=35 FUXI_NOVA_CPUS_PER_RANK=36 FUXI_NOVA_PIN_CPU_OFFSET=1`，观察是否能减少 CPU0/每 NUMA 首核带来的系统噪声。
4. 如果仍需确认外部进程干扰，应加入 OS noise monitor，在运行期间采样 rank CPU 范围内的 `ps -eLo pid,psr,pcpu,comm` 或 `pidstat`，记录是否有非 Nova 进程落在对应 CPU 上。

## 补充实验结论

用户继续拉取：

```text
logs_nova/phase2-b/v1-12p-repeat1.log
logs_nova/phase2-b/v1-11p-no-numa0.log
logs_nova/phase2-b/v1-12p-skip-first-cpu.log
logs_nova/phase2-b/v1-1p.log
```

汇总：

```text
v1-12p.log:
  avg=69605.386ms, median=69448.538ms, min=62374.106ms, max=85761.925ms
  excl_max_avg=68136.609ms
  慢 rank: rank0/numa0

v1-12p-repeat1.log:
  avg=69290.901ms, median=69426.193ms, min=62654.779ms, max=77065.835ms
  excl_max_avg=68584.089ms
  慢 rank: rank0/numa0

v1-12p-skip-first-cpu.log:
  avg=69204.103ms, median=69554.370ms, min=62793.328ms, max=76550.027ms
  excl_max_avg=68536.292ms
  仍然慢 rank0/numa0，说明跳过每个 NUMA 的首核不能根治。

v1-11p-no-numa0.log:
  avg=67629.415ms, median=69481.868ms, min=56998.111ms, max=71590.404ms
  excl_max_avg=67233.316ms
  避开 numa0 后整体稳定很多，最大值不再出现 85s/77s 级别长尾。
```

`v1-1p.log` 更关键：它不是 MPI 运行，而是：

```text
numactl --physcpubind=0-35 --localalloc ... --hbm-workspace 1 --hbm-node -1
实际 hbm_node=16
```

该 1p HBM 路径在 block1 开始即出现极端 attention 长尾：

```text
block1: block=5344.9ms, attention=4725.6ms
block2: block=4289.4ms, attention=3629.7ms
block3: block=5086.3ms, attention=4425.7ms
block6: block=8047.6ms, attention=7442.4ms
block7: block=7070.6ms, attention=6444.8ms
```

对照：

```text
phase2-a/v1-1p.log:
  wall=48033.842ms, block_chain=46061.125ms
  30 block 平均 1535.2ms，max_block=2557.1ms，max_attn=1896.1ms

phase1-b/v33-1p-baseline.log:
  wall=45661.020ms, block_chain=43734.310ms
  30 block 平均 1457.6ms，max_block=1562.7ms，max_attn=835.8ms

stage10-c/v1.log:
  wall=41675.039ms, block_chain=39806.204ms
  30 block 平均 1326.7ms，max_block=1397.9ms，max_attn=774.5ms
```

因此，当前判断需要修正：

- MPI 不是异常的必要条件，因为 `phase2-b/v1-1p.log` 在非 MPI 单进程下也不稳定。
- `rankfile`/CPU 绑核逻辑与 FuxiCpp 基本一致：都是 rankfile slot `numa*38 .. +threads-1`，launcher 根据 affinity 最小 CPU 推断 NUMA。
- 当前 Nova 比 FuxiCpp 多了一层 `ThreadTeam` 的 pthread 级显式 pinning；但 `skip-first-cpu` 无法根治，说明首核不是主要原因。
- 更可疑的是 Phase2B HBM 路径，尤其是 `numa0 -> hbm_node16`。Stage10-C 和 Phase2A 1p 都没有把 Attention 大中间张量放到 HBM slot，因此不能直接说明 HBM node16 是稳定的。

建议下一步诊断：

```text
A. 1p CPU0-35 + HBM off:
   验证当前 one_step 生产代码在 numa0 上、但不使用 HBM 时是否恢复 Phase2A/Stage10 水平。

B. 1p CPU0-35 + force hbm_node=17:
   诊断是 CPU0/numa0 计算侧问题，还是 hbm_node16 侧问题。

C. 1p CPU38-73 + auto hbm_node=17:
   验证 numa1/HBM17 的单进程稳定性。

D. 1p CPU38-73 + force hbm_node=16:
   如果这组也不稳定，基本可以指向 HBM16；如果稳定，则更像 CPU0-35/numa0 侧干扰。
```

补充诊断结果：

```text
CPU NUMA0 + HBM16: 不稳定
CPU NUMA0 + HBM17: 稳定
CPU NUMA1 + HBM16: 稳定
CPU NUMA1 + HBM17: 稳定
```

这个结果把问题进一步限定为 `CPU NUMA0 + HBM16` 的本地配对路径，而不是单独的 NUMA0、单独的 HBM16 或 MPI 运行时。后续 Phase2B 默认策略不应继续使用纯自动本地映射 `0->16,1->17,...`，而应该固定使用可复现的 HBM override：

```bash
FUXI_NOVA_HBM_NODE_MAP=0:17,1:16
```

只把 `0` 映射到 `17` 不够稳妥，因为包含 NUMA0 和 NUMA1 的 12p/16p 运行会让 NUMA0 与 NUMA1 同时占用 HBM17；Phase2B 当前每个进程物理 HBM slot 约 `2560 MiB`，两个进程挤到同一个 4GB HBM 节点上会引入容量和带宽混杂。`0:17,1:16` 相当于交换 0/1 的 HBM 配对，既避开异常 `0+16`，也避免 HBM17 双重占用。

指标口径建议：

- 工程调优阶段可以使用 `median_rank`、`avg_excluding_slowest_rank` 或固定排除已知异常 NUMA 的 stable-subset 作为优化对比口径。
- 论文中不建议只报告“剔除长尾”的数值。更稳妥的写法是同时报告 raw max / raw avg / median / trimmed avg，并说明硬件/系统噪声下的异常 NUMA 排除规则。
