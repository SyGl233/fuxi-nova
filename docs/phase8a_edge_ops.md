# Phase8A：小算子 SVE 化与 residual2 fusion

## 目标

Phase8A 暂时不继续改 Attention，而是处理当前全流程中的边角内存/小算子开销。本阶段加入两个互相独立的运行时开关，方便做 ablation：

- `FUXI_NOVA_SMALL_OP_SVE=1` / `--small-op-sve 1`：把 SwinBlock residual gate 小算子切到 SVE 向量路径。
- `FUXI_NOVA_FFN_RESIDUAL2_FUSION=1` / `--ffn-residual2-fusion 1`：把第二个残差连接融合到 fused FFN 的输出阶段。

两个开关默认都关闭；关闭时沿用旧路径。

## 实现逻辑

### 小算子 SVE 化

当前第一版只覆盖 residual gate：

```text
output[row, col] = bf16(residual[row, col] + gate[col] * branch[row, col])
```

旧路径在每个元素上做 `bf16 -> f32 -> gate multiply/add -> bf16` 标量循环。SVE 路径按 `svcntw()` 个 hidden 元素一组：

```text
residual_bf16[col:col+VL] -> f32 vector
branch_bf16[col:col+VL]   -> f32 vector
gate_f32[col:col+VL]      -> f32 vector
out = residual + gate * branch
out -> bf16 vector store
```

这个开关会影响 residual1；如果没有开启 residual2 fusion，也会影响 residual2。RMSNorm 暂时不在 Phase8A 内做 SVE 化，因为它包含行内 reduction，收益和风险都需要单独评估。

### residual2 fusion

旧路径：

```text
norm2_out -> fused FFN -> workspace.ffn_output
workspace.after_attention + gate2 * workspace.ffn_output -> block output
```

Phase8A fusion 路径：

```text
norm2_out -> fused FFN -> block output
                      ^ 在 fused FFN final store 阶段直接执行：
                        bf16(after_attention + gate2 * bf16(ffn_accum))
```

这里仍然显式保留一次 `ffn_accum -> bf16 -> f32` 的舍入回读语义，目的是尽量对齐旧路径：

```text
旧路径实际是：branch = bf16(W2_accum)，然后 residual + gate2 * bf16_to_f32(branch)
```

因此 fused final store 不是直接用 FP32 W2 accumulator 做残差，而是先按 BF16 规则舍入，再参与 residual2。这样 correctness 应该接近旧路径，只减少 `workspace.ffn_output` 的一次全量写后再读和一次独立 residual2 team pass。

`--ffn-residual2-fusion 1` 要求 `--ffn-fused 1`，否则程序会报错，避免静默 no-op。

## 运行方式

单独指定：

```bash
FUXI_NOVA_SMALL_OP_SVE=1 \
FUXI_NOVA_FFN_RESIDUAL2_FUSION=1 \
./scripts/run_one_step_mpi.sh
```

完整 ablation：

```bash
./scripts/run_phase8a_edge_ops.sh
```

默认会跑四组：

```text
base        small_op_sve=0 residual2_fusion=0
small-sve   small_op_sve=1 residual2_fusion=0
residual2   small_op_sve=0 residual2_fusion=1
both        small_op_sve=1 residual2_fusion=1
```

默认输出：

```text
logs_nova/phase8-a/base-8p.log
logs_nova/phase8-a/small-sve-8p.log
logs_nova/phase8-a/residual2-8p.log
logs_nova/phase8-a/both-8p.log
logs_nova/phase8-a/base-1p-check.log
logs_nova/phase8-a/small-sve-1p-check.log
logs_nova/phase8-a/residual2-1p-check.log
logs_nova/phase8-a/both-1p-check.log
```

默认栈沿用当前 best production-like 配置：

```text
HBM workspace = 1
FFN weight stage = 1
Attention weight stage = 1
FlashAttention = 1
flash_kv_tile = 640
flash_kv_cache = 1
attention_softmax_impl = sve_fexpa_exp2
patch_gemm_kblocked = 1, patch_gemm_k_tile = 1536
ffn_fused = 1, ffn_fused_k_tile = 1024
fused_ffn_gate = poly5
fused_ffn_za = 4za_alt
```

## 预期观察

- `small-op SVE` 的收益上限较小，因为 residual gate 本身不是主瓶颈；但它能降低 residual1/residual2 的标量尾部开销。
- `residual2 fusion` 更可能有可见收益，因为它移除了 `ffn_output` 的独立 residual2 pass；如果结果显示收益很小，说明这部分已被 FFN GEMM 主体掩盖。
- 开启 residual2 fusion 后，日志中 `residual2_ms=0` 是预期行为；这段时间被计入 `ffn.total_ms`。

## 结果

目标机日志：

```text
logs_nova/phase8-a/base-8p.log
logs_nova/phase8-a/small-sve-8p.log
logs_nova/phase8-a/residual2-8p.log
logs_nova/phase8-a/both-8p.log
logs_nova/phase8-a/base-1p-check.log
logs_nova/phase8-a/small-sve-1p-check.log
logs_nova/phase8-a/residual2-1p-check.log
logs_nova/phase8-a/both-1p-check.log
```

图表：

```text
docs/figures/phase8a_edge_ops.svg
```

8p 性能：

| 路径 | wall avg | rank min-max | block avg | Attention/block | Core wall | Softmax thread | PV thread | FFN/block | Other/block |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | `24.115s` | `23.848-24.537s` | `738.913ms` | `361.653ms` | `219.810ms` | `173.160ms` | `11.512ms` | `316.024ms` | `61.237ms` |
| small-sve | `24.131s` | `23.897-24.666s` | `738.364ms` | `361.999ms` | `219.627ms` | `173.397ms` | `11.596ms` | `317.305ms` | `59.059ms` |
| residual2 | `23.371s` | `23.019-23.918s` | `715.658ms` | `354.950ms` | `216.932ms` | `171.408ms` | `11.626ms` | `310.644ms` | `50.065ms` |
| both | `24.127s` | `23.978-24.249s` | `737.228ms` | `358.123ms` | `214.959ms` | `169.432ms` | `12.051ms` | `328.657ms` | `50.449ms` |

1p correctness/performance：

| 路径 | wall | block avg | Attention/block | FFN/block | Other/block | checksum | RMSE/ref std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | `21.396s` | `671.407ms` | `336.161ms` | `279.103ms` | `56.143ms` | `3247754114.622570` | `0.008910378%` |
| small-sve | `21.741s` | `680.564ms` | `336.669ms` | `287.438ms` | `56.457ms` | `3247754114.622570` | `0.008910378%` |
| residual2 | `21.432s` | `670.359ms` | `335.377ms` | `288.496ms` | `46.486ms` | `3247754114.622570` | `0.008910378%` |
| both | `21.735s` | `680.117ms` | `336.395ms` | `296.944ms` | `46.778ms` | `3247754114.622570` | `0.008910378%` |

结论：

- 正确性完全健康。四组 1p final check 的 checksum、`RMSE/ref_std` 完全一致，且 `nonfinite_dida_output=0`。
- `residual2 fusion` 是本轮唯一值得保留为候选默认的优化。8p wall `24.115s -> 23.371s`，约 `3.09%`；block avg `738.913ms -> 715.658ms`，减少 `23.255ms/block`。
- `residual2 fusion` 的 1p wall 基本持平：`21.396s -> 21.432s`。这说明它不一定提升单进程延迟，但在 8p 并行时减少了独立 residual2 pass 和 `ffn_output` 物化读写，对带宽压力更敏感的场景更有价值。
- `small-op SVE` 不建议进入默认路径。它的 8p wall 与 base 基本持平，1p wall 明显变慢 `21.396s -> 21.741s`。推测 residual gate 已经足够内存带宽受限，手写 SVE 的 BF16 load/round/store 序列没有比当前 scalar/compiler path 更好。
- `both` 不是最佳组合。small-op SVE 抵消了 residual2-only 的收益，说明下一步不要继续在 residual gate 手写 SVE 上投入，除非先补更细的 residual/norm profiling。

推荐当前默认：

```text
FUXI_NOVA_FFN_RESIDUAL2_FUSION=1
FUXI_NOVA_SMALL_OP_SVE=0
```
