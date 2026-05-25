# Phase9A：Patch Embed im2col-to-A-pack fusion

## 目标

Phase9A 处理当前 Patch Embed 的主要剩余冗余：

```text
DIDA70 / forcing
  -> normalized Fuxi85 patch im2col [80000, 6886] bf16
  -> SME A-pack scratch [m_block, K_TILE/full K]
  -> Patch GEMM [80000, 1536] bf16
```

Phase4C 已经通过 K-blocking 把 Patch GEMM 本体修到比较健康的状态，但 `patch_im2col` 仍然完整物化，逻辑写出量约：

```text
80000 * 6886 * sizeof(bf16) = 1050.7 MiB
```

Phase9A 的新路径改为：

```text
DIDA70 / forcing
  -> 每线程按 m_block 直接生成 SME A-pack scratch
  -> prepacked-A K-blocked Patch GEMM
  -> Patch GEMM [80000, 1536] bf16
```

也就是说，`patch_im2col` 不再作为全局 workspace tensor 存在；DIDA-direct producer 直接写入当前线程的 GEMM A 侧 scratch。

## Layout 变化

旧路径的 row-major im2col：

```text
patch_im2col[token, k]

token0: k0 k1 k2 k3 ... k6885
token1: k0 k1 k2 k3 ... k6885
...
```

SME A-pack layout：

```text
a_packed[(k / 2), row, lane2]

k pair 0: token0.k0 token0.k1 | token1.k0 token1.k1 | ... | token63.k0 token63.k1
k pair 1: token0.k2 token0.k3 | token1.k2 token1.k3 | ... | token63.k2 token63.k3
...
```

Phase9A 的 producer 直接写第二种 layout：

```text
for pair in K/2:
  for row in m_block:
    a_packed[pair, row, 0] = DIDA-direct patch value(token=row_begin+row, k=2*pair)
    a_packed[pair, row, 1] = DIDA-direct patch value(token=row_begin+row, k=2*pair+1)
```

这个 layout 与现有 4ZA SME GEMM 的 A 侧读取方式一致：

```text
svld1_bf16(a_packed + kk * m_block + 2 * row_group)
```

因此 GEMM kernel 不再需要从 row-major `patch_im2col` 读取并重新 pack A。

## 实现边界

新增运行时开关：

```text
FUXI_NOVA_PATCH_IM2COL_PACK_FUSION=1
--patch-im2col-pack-fusion 1
```

约束：

- 该开关要求 `patch_gemm_kblocked=1`，因为第一版复用 Phase4C 的 FP32 partial accumulation 口径。
- 关闭时完全走旧路径，用于性能和正确性 ablation。
- `const_embed` 暂不改。它只有 `K=486`，且不包含 DIDA/forcing/reset 动态逻辑，优先级低于 patch DIDA-direct 路径。

关键新增接口：

```text
build_patch_im2col_a_packed_from_dida_direct_bf16_block()
gemm_4za_prepacked_a_kblocked_accum_packed_b()
```

生产路径接入点：

```text
run_patch_embed_from_dida_direct()
```

开启 Phase9A 后，`OneStepWorkspace` 不再分配 DDR vector `patch_im2col`；HBM workspace accounting 也不再记录 `patch_im2col_hbm_tensor`。物理 HBM pool slot 仍然存在，因为它还会被后续 `fused_qkv`、Attention output 和 deconv GEMM buffer 复用。

## 计时口径

旧路径中：

```text
im2col_ms = 完整 patch_im2col 物化 wall time
gemm_ms   = 完整 Patch GEMM wall time
```

新路径中 im2col 和 GEMM 在同一个 `team.run_indexed()` 内按 block 交错执行，因此无法再用两个全局 wall pass 直接拆开。当前记录为：

```text
im2col_ms = 各线程 direct A-pack producer 累计时间的最大值
gemm_ms   = 各线程 prepacked-A GEMM 累计时间的最大值
```

这更接近关键路径线程耗时。`patch_embed_timing_summary` 会额外输出：

```text
patch_im2col_pack_fusion=0|1
```

## 运行方式

单独跑 1p correctness：

```bash
FUXI_NOVA_MPI_NP=1 \
FUXI_NOVA_NUMA_LIST=8 \
FUXI_NOVA_PATCH_IM2COL_PACK_FUSION=1 \
FUXI_NOVA_CHECK=1 \
FUXI_NOVA_PATCH_EMBED_DETAIL=1 \
./scripts/run_one_step_mpi.sh
```

完整 Phase9A ablation：

```bash
./scripts/run_phase9a_patch_im2col_pack_fusion.sh
```

默认输出：

```text
logs_nova/phase9-a/base-8p.log
logs_nova/phase9-a/fusion-8p.log
logs_nova/phase9-a/base-1p-check.log
logs_nova/phase9-a/fusion-1p-check.log
```

## 预期观察

- 正确性应与 Phase4C K-blocked 路径同量级；可能因为 block 内 pack/GEMM 调用顺序相同而几乎一致。
- `patch_im2col` 的全局 workspace 应从内存明细中消失，论文上可以作为“producer-consumer layout fusion 消除 1GiB 中间张量”的证据。
- 性能收益不保证等于完整 `im2col_ms`。新路径会增加每个 `m_block` 一次 prepacked-A kernel 调用，streaming-mode 入口次数从“每线程一次 range”变成“每 block 一次”，这可能抵消一部分收益。
- 如果 fusion 路径性能不升反降，下一步应做第二版：让 SME kernel 接收一个 producer 回调不现实，但可以考虑在普通 C++ 侧一次生成多个 m-block 的 A-pack buffer，再让 streaming worker 一次处理多个 block，以减少 kernel 入口开销。

## 结果

目标机日志：

```text
logs_nova/phase9-a/base-1p-check.log
logs_nova/phase9-a/fusion-1p-check.log
logs_nova/phase9-a/base-8p.log
logs_nova/phase9-a/fusion-8p.log
```

图表：

```text
docs/figures/phase9a_patch_im2col_pack_fusion.svg
```

正确性：

| 路径 | checksum | RMSE/ref std | nonfinite |
| --- | ---: | ---: | ---: |
| base 1p | `3247754114.622570` | `0.008910378%` | `0` |
| fusion 1p | `3247754114.622570` | `0.008910378%` | `0` |

1p 性能：

| 路径 | wall | Patch total | im2col/A-pack | GEMM | bias | LN | logical im2col write |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | `21.645s` | `626.793ms` | `392.311ms` | `204.043ms` | `8.717ms` | `21.721ms` | `1050.7MiB` |
| fusion | `21.402s` | `534.852ms` | `327.169ms` | `177.753ms` | `8.730ms` | `21.201ms` | `0MiB` |

8p 性能，按 rank 平均：

| 路径 | wall avg | wall min-max | Patch total | im2col/A-pack | GEMM | bias | LN | logical im2col write |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | `23.770s` | `23.063-23.999s` | `942.752ms` | `471.312ms` | `440.684ms` | `8.906ms` | `21.850ms` | `1050.7MiB/rank` |
| fusion | `23.902s` | `23.792-24.049s` | `787.779ms` | `360.006ms` | `397.136ms` | `8.846ms` | `21.791ms` | `0MiB/rank` |

内存统计：

| 路径 | workspace logical | HBM logical | HBM capacity |
| --- | ---: | ---: | ---: |
| base | `8777.221MiB` | `8290.306MiB` | `3392.000MiB` |
| fusion | `7726.501MiB` | `7239.586MiB` | `3392.000MiB` |

结论：

- 正确性完全健康，fusion 与 base 的 final DIDA checksum 和 `RMSE/ref_std` 完全一致。
- Phase9A 达成了数据流目标：`patch_im2col_hbm_tensor` 从 memory detail 中消失，`patch_dida_direct` 的 `im2col_write_mib` 从 `1050.720MiB` 变成 `0`。
- Patch Embed 本身有稳定收益：1p `626.793ms -> 534.852ms`，减少 `91.940ms`，约 `14.7%`；8p `942.752ms -> 787.779ms`，减少 `154.973ms/rank`，约 `16.4%`。
- 8p 端到端 wall 没有体现收益：rank 平均 `23.770s -> 23.902s`，但 base 有一个明显更快的 rank，比较 rank max 则是 `23.999s -> 24.049s`，基本在单轮机器波动范围内。并且 fusion 这轮 block chain 更慢，FFN 平均 `322.936ms/block -> 328.974ms/block`，Attention 平均 `356.726ms/block -> 358.553ms/block`，足以抵消一次性 Patch Embed 节省的约 `155ms`。
- 当前 fusion 的 `a_pack_scratch_kib=860.750`，因为 direct producer 一次生成完整 `K=6886` 的 A-pack scratch。它逻辑上消除了全局 im2col，但 per-thread A scratch 超过 768KiB L2；后续如果继续优化 Patch Embed，应考虑多 block 或 K-tile 组织，减少 streaming-mode 入口和改善 L2 局部性。
- 物理 HBM capacity 没变是预期现象。`slot_L0` 仍需要容纳后续 `upper_deconv_gemm`，所以 fusion 降低的是 logical tensor 占用和热路径写读，不会自动缩小当前静态 HBM pool。
