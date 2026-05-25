# Phase9B：Patch A-pack group sweep

## 目标

Phase9A 已经把 Patch Embed 的全局 `patch_im2col [80000,6886] bf16` 物化移除，改成：

```text
DIDA70 / forcing
  -> 每个 m_block 直接生成 SME A-pack scratch
  -> prepacked-A K-blocked Patch GEMM
```

但 Phase9A 的组织方式仍然是每个 `m_block` 调一次 prepacked-A SME GEMM。默认 `m_block=64`、`tokens=80000` 时共有：

```text
80000 / 64 = 1250 个 m-block
```

这意味着 fusion 路径虽然少写了 1GiB 级别的全局 im2col，但也引入了大量小粒度 streaming worker 调用。Phase9B 的目标是做一个结构性 sweep：一次生成多个连续 `m_block` 的 A-pack scratch，再让 SME worker 在同一次 streaming 入口中处理这些 block。

## 新路径

新增开关：

```text
FUXI_NOVA_PATCH_IM2COL_PACK_GROUP_BLOCKS=N
--patch-im2col-pack-group-blocks N
```

约束：

- sweep 脚本中的 `group=0` 表示 no-fusion base 路径：`DIDA-direct -> row-major patch_im2col -> K-blocked SME GEMM`。
- 运行时 `FUXI_NOVA_PATCH_IM2COL_PACK_GROUP_BLOCKS` 只在 `FUXI_NOVA_PATCH_IM2COL_PACK_FUSION=1` 时有效。
- `group=1` 等价 Phase9A。
- 当前运行时把有效 fusion group 限制在 `1..16`，避免误设置导致每线程 scratch 暴涨。

逻辑示意：

```text
for group_begin in assigned_m_blocks step group:
  actual = min(group, remaining_blocks)

  for local_block in 0..actual-1:
    row_begin = (group_begin + local_block) * m_block
    direct producer -> a_pack_group[local_block]

  grouped_prepacked_a_gemm(
    block_count = actual,
    a_pack_group,
    patch_weight_packed,
    patch_gemm[row_begin])
```

其中 `a_pack_group` 的 layout 是：

```text
a_pack_group[local_block, k_pair, row, lane2]
```

实际内存仍然是连续的一维 scratch：

```text
local_block_stride = m_block * K
a_pack_group + local_block * local_block_stride
```

## 预期收益与风险

预期收益：

- 减少 prepacked-A SME worker 调用次数。
- 减少 streaming-mode 入口/退出和 C++ wrapper 调用开销。
- 保持 Phase9A 的核心收益：不物化全局 `patch_im2col`。

风险：

- 每线程 A-pack scratch 按 `group` 线性增大：

| group | 每线程 A-pack scratch |
| ---: | ---: |
| 1 | `860.750 KiB` |
| 2 | `1721.500 KiB` |
| 4 | `3443.000 KiB` |
| 8 | `6886.000 KiB` |

- `group=1` 已经略大于单核私有 `768KiB L2`，更大的 group 可能进一步降低 L2 局部性。
- 因此 Phase9B 是实验性对比，不预设一定优于 Phase9A。

## 实现范围

- `include/fuxi_nova/kernels/sme_kernel.h`、`src/kernels/sme/sme_kernel.cpp`：
  - 新增 `gemm_4za_prepacked_a_kblocked_accum_packed_b_group()`。
  - SME worker 在一次 streaming 入口内循环处理 `block_count` 个连续 m-block。
- `include/fuxi_nova/model_sme.h`、`src/model/sme_model.cpp`：
  - `PatchEmbedSmeArgs`、`DecoderOneStepSmeRuntime` 新增 `im2col_pack_group_blocks`。
  - `run_patch_embed_from_dida_direct()` 的 fusion 分支改为按 group 生成 A-pack 并调用 grouped GEMM。
- `src/app/fuxi_nova_one_step.cpp`：
  - 新增 CLI/config。
  - `ProjectionScratch` 支持按 group 扩大每线程 scratch。
  - `patch_embed_timing_summary` 输出 `patch_im2col_pack_group_blocks` 和 group 后的 `a_pack_scratch_kib`。
- `scripts/run_one_step.sh`、`scripts/run_one_step_mpi.sh`：
  - 新增 `FUXI_NOVA_PATCH_IM2COL_PACK_GROUP_BLOCKS` 透传。
- 新增 `scripts/run_phase9b_patch_pack_group_sweep.sh`。

## 运行方式

完整 Phase9B sweep：

```bash
./scripts/run_phase9b_patch_pack_group_sweep.sh
```

默认会跑：

```text
group=0,1,2,4,8
8p performance
1p final correctness
```

默认日志：

```text
logs_nova/phase9-b/base-8p.log
logs_nova/phase9-b/group1-8p.log
logs_nova/phase9-b/group2-8p.log
logs_nova/phase9-b/group4-8p.log
logs_nova/phase9-b/group8-8p.log
logs_nova/phase9-b/base-1p-check.log
logs_nova/phase9-b/group1-1p-check.log
...
```

只跑 8p：

```bash
FUXI_NOVA_PHASE9B_RUN_1P_CHECK=0 \
./scripts/run_phase9b_patch_pack_group_sweep.sh
```

只扫指定 group：

```bash
FUXI_NOVA_PHASE9B_GROUPS=0,1,4,8 \
./scripts/run_phase9b_patch_pack_group_sweep.sh
```

## 判断标准

关注三类指标：

- 正确性：1p final checksum、`RMSE/ref_std`、`actual_nonfinite` 应与 Phase9A group=1 保持一致。
- Patch Embed：`patch_embed_timing_summary label=patch_dida_direct` 的 `total_ms`、`im2col_ms`、`gemm_ms`。
- 全流程：8p rank max wall 和 rank 平均 wall。由于 Patch Embed 只占全流程小部分，若 Patch 本身收益小但 end-to-end 不变，也属于合理结果。

如果 group=2/4/8 的 Patch GEMM 明显下降，说明 Phase9A 的瓶颈包含较多 kernel/streaming 入口开销；如果 group 变大后退化，则说明更大的 A-pack scratch 破坏 L2 局部性，Phase9A group=1 应保留为默认。

## 2026-05-25 部分结果：base/no-fusion

当前只拉取到 base/no-fusion 日志：

```text
logs_nova/phase9-b/base-1p-check.log
logs_nova/phase9-b/base-8p.log
```

没有 `group1/group2/group4/group8` 日志，因此这批结果只能作为 Phase9B sweep 的 no-fusion base 参考，不能判断 group 是否有效。

正确性：

| 路径 | checksum | RMSE/ref std | nonfinite |
| --- | ---: | ---: | ---: |
| base 1p | `3247754114.622570` | `0.008910378%` | `0` |

性能：

| 路径 | wall | Patch total | im2col/A-pack | GEMM | bias | LN | logical im2col write |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base 1p | `21.648s` | `631.088ms` | `395.877ms` | `204.788ms` | `8.699ms` | `21.724ms` | `1050.720MiB` |
| base 8p avg | `23.914s` | `1046.720ms` | `553.965ms` | `461.766ms` | `8.926ms` | `22.062ms` | `1050.720MiB/rank` |
| base 8p min-max | `23.608-24.232s` | `1020.420-1084.954ms` | `549.638-560.777ms` | `440.279-499.669ms` | `8.713-9.282ms` | `21.696-22.523ms` | `1050.720MiB/rank` |

与 Phase9A base 对比：

- 1p 基本一致：Phase9A base `21.645s / Patch 626.793ms`，本次 `21.648s / Patch 631.088ms`。
- 8p wall 同量级但本次略慢：Phase9A base avg `23.770s`，本次 `23.914s`。
- 8p Patch Embed 本次更慢：Phase9A base avg `942.752ms`，本次 `1046.720ms`。由于代码路径在 no-fusion 下等价，优先解释为本轮机器状态/并发环境波动，而不是 Phase9B group 代码影响。

后续应补跑真正的 group sweep：

```bash
FUXI_NOVA_SKIP_BUILD=1 \
FUXI_NOVA_PHASE9B_GROUPS=1,2,4,8 \
./scripts/run_phase9b_patch_pack_group_sweep.sh
```

如果希望从头完整跑：

```bash
FUXI_NOVA_PHASE9B_GROUPS=0,1,2,4,8 \
./scripts/run_phase9b_patch_pack_group_sweep.sh
```
