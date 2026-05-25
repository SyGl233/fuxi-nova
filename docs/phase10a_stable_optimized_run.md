# Phase10A：稳定优化版本运行脚本

## 目标

Phase10A 不引入新的 kernel 优化，而是把当前已经验证过、适合继续做 1p/8p/16p 性能复测的稳定优化组合固化成一个单独脚本：

```text
scripts/run_phase10a_stable_optimized.sh
```

它是 `scripts/run_one_step_mpi.sh` 的轻量 wrapper，继续复用现有 MPI、rankfile、NUMA duplication、HBM node 自动推断和 per-NUMA asset 逻辑。

## 默认稳定组合

默认开启：

- `FUXI_NOVA_HBM_WORKSPACE=1`
- `FUXI_NOVA_FFN_WEIGHT_STAGE=1`
- `FUXI_NOVA_ATTENTION_WEIGHT_STAGE=1`
- `FUXI_NOVA_FLASH_ATTENTION=1`
- `FUXI_NOVA_FLASH_KV_CACHE=1`
- `FUXI_NOVA_FLASH_KV_TILE=640`
- `FUXI_NOVA_ATTENTION_SOFTMAX_IMPL=sve_fexpa_exp2`
- `FUXI_NOVA_PATCH_GEMM_KBLOCKED=1`
- `FUXI_NOVA_PATCH_GEMM_K_TILE=1536`
- `FUXI_NOVA_FFN_FUSED=1`
- `FUXI_NOVA_FFN_FUSED_K_TILE=1024`
- `FUXI_NOVA_FUSED_FFN_GATE=poly5`
- `FUXI_NOVA_FUSED_FFN_ZA=4za_alt`
- `FUXI_NOVA_FFN_RESIDUAL2_FUSION=1`

默认关闭：

- `FUXI_NOVA_SMALL_OP_SVE=0`：Phase8A 结果显示该路径不稳定收益。
- `FUXI_NOVA_PATCH_IM2COL_PACK_FUSION=0`：Phase9A 对 Patch Embed 本身有效，但 8p end-to-end 未形成稳定 wall 收益；继续作为 ablation。
- `FUXI_NOVA_FFN_WEIGHT_PREFETCH=0` / `FUXI_NOVA_FFN_WEIGHT_PREFETCH_ASYNC=0`：当前稳定路径只保留同步 staging，不默认开启预取实验。

所有默认值都可以通过同名环境变量覆盖。

## 运行方式

1p correctness：

```bash
./scripts/run_phase10a_stable_optimized.sh 1p
```

8p 默认 NUMA8-15：

```bash
./scripts/run_phase10a_stable_optimized.sh 8p
```

16p 默认 NUMA0-15：

```bash
./scripts/run_phase10a_stable_optimized.sh 16p
```

自定义 NUMA 绑定：

```bash
FUXI_NOVA_NUMA_LIST=0-3,8-15 \
FUXI_NOVA_MPI_NP=12 \
./scripts/run_phase10a_stable_optimized.sh custom
```

只复用已编译二进制：

```bash
FUXI_NOVA_SKIP_BUILD=1 \
./scripts/run_phase10a_stable_optimized.sh 16p
```

如果目标机缺 per-NUMA assets：

```bash
FUXI_NOVA_PREPARE_NUMA_ASSETS=1 \
./scripts/run_phase10a_stable_optimized.sh 16p
```

## 默认日志

日志默认写到：

```text
logs_nova/phase10-a/stable-<mode>-np<NP>-numa<NUMA_LIST>.log
```

例如：

```text
logs_nova/phase10-a/stable-16p-np16-numa0-15.log
logs_nova/phase10-a/stable-8p-np8-numa8-15.log
logs_nova/phase10-a/stable-1p-np1-numa8.log
```

可以用 `FUXI_NOVA_LOG_PATH` 指定完整路径。

## 16p 初步观察

用户用 Phase8A 脚本临时跑出的 16p 日志已拉取：

```text
logs_nova/phase10-a/16p.log
```

该日志包含多个 Phase8A variant，均能完成 16p 推理，且输出 checksum 一致。日志中的四组 `one_step_wall_avg_ms` 为：

| 组 | rank avg | rank min | rank max |
| ---: | ---: | ---: | ---: |
| 0 | `23.985s` | `23.222s` | `25.041s` |
| 1 | `24.151s` | `23.745s` | `24.707s` |
| 2 | `24.066s` | `23.429s` | `24.774s` |
| 3 | `24.173s` | `23.580s` | `24.725s` |

这说明 16p 当前至少具备可运行性，且没有复现早期 rank 长尾卡死问题。后续应使用 Phase10A 稳定脚本固定参数和日志命名，再做 1p/8p/16p 横向对比。
