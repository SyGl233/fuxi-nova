# Phase 4C-A Patch GEMM K-blocking 说明

Phase 4C-A 的目标是在不引入 KBLAS fallback 的前提下，验证 Patch Embed 慢是否来自当前 SME GEMM 的 full-K A-pack 设计。

## 背景

Patch Embed GEMM 规模：

```text
A = [80000, 6886]
B = [6886, 1536]
C = [80000, 1536]
FLOPs = 2 * 80000 * 6886 * 1536 = 1.692 TFLOP
```

Phase 4B 结果：

```text
Nova 1p Patch GEMM = 945.955ms, 1.789 TF/s
Nova 8p Patch GEMM = 4577.098ms, 0.370 TF/s/rank
```

当前 full-K kernel 对每个 M block 先 pack：

```text
A_scratch = m_block * K * sizeof(bf16)
          = 64 * 6886 * 2
          = 860.75 KiB
```

这超过 920F 单核私有 L2 的 `768 KiB`。而 Const Embed 的 `K=486` 对应 A scratch 只有 `60.75 KiB`，同一 SME kernel 吞吐明显健康。因此 Phase 4C-A 只改 Patch GEMM 的 K 分块，验证这个判断。

## 本次实现

新增 SME kernel：

```text
gemm_4za_kblocked_accum_packed_b_range()
```

新增运行开关：

```text
--patch-gemm-kblocked 0|1
--patch-gemm-k-tile N

FUXI_NOVA_PATCH_GEMM_KBLOCKED=0|1
FUXI_NOVA_PATCH_GEMM_K_TILE=N
```

默认不开启，保证原主路径不变。

## 算法结构

第一版仍然读取已经物化的 `patch_im2col`，不融合 im2col。

伪代码：

```cpp
for each M block [m0, m0 + 64):
    zero fp32 C_acc[64, 1536]

    for k0 in range(0, 6886, K_TILE):
        pack A[m0:m0+64, k0:k0+K_TILE] -> A_scratch[64, K_TILE]

        for i in rows by 4*VL:
            for j in 1536 by VL:
                ZA = 0
                for kk in K_TILE by 2:
                    ZA += A_scratch[:, kk:kk+2] outer B[k0+kk:k0+kk+2, j:j+VL]
                C_acc[:, j:j+VL] += ZA

    convert C_acc -> bf16 C[m0:m0+64, :]
```

以当前默认 `K_TILE=1536` 为例：

```text
A_scratch = 64 * 1536 * 2 = 192 KiB
C_acc = 64 * 1536 * 4 = 384 KiB
B 当前 j tile = 1536 * VL * 2，VL=16 时约 48 KiB
活跃集约 624 KiB
```

这比 full-K 的 `860.75 KiB` A scratch 更适合 L2。

## 需要关注的风险

- K-blocked 路径会改变累加顺序：每个 K tile 的 ZA fp32 partial 会累加到 fp32 `C_acc`，最后再转 bf16。因此输出可能和原 full-K 路径存在轻微数值差异，但理论上仍应保持健康。
- 第一版没有融合 im2col，因此 `patch_im2col` 的 `~1.05GiB` HBM workspace 仍然存在。
- 如果 K-blocking 显著改善 GEMM，下一步才考虑把 DIDA-direct im2col 直接融合到 A panel producer。

## 目标机运行

默认运行 baseline + 多个 K tile，1p 与 8p 都跑：

```bash
cd /root/shy/fuxi_nova
source /root/shy/fuxi_cpp/scripts-shy/kp.sourceme
./scripts/run_phase4c_patch_gemm_kblocked.sh
```

只跑 1p：

```bash
FUXI_NOVA_PHASE4C_RUN_8P=0 \
./scripts/run_phase4c_patch_gemm_kblocked.sh
```

只跑 8p：

```bash
FUXI_NOVA_PHASE4C_RUN_1P=0 \
./scripts/run_phase4c_patch_gemm_kblocked.sh
```

只测少量 K tile：

```bash
FUXI_NOVA_PHASE4C_K_TILES="512 1024 1536" \
./scripts/run_phase4c_patch_gemm_kblocked.sh
```

如果目标机时间有限，建议先跑：

```bash
FUXI_NOVA_PHASE4C_RUN_8P=0 \
FUXI_NOVA_PHASE4C_K_TILES="1536" \
./scripts/run_phase4c_patch_gemm_kblocked.sh
```

默认日志：

```text
logs_nova/phase4-c/baseline-1p.log
logs_nova/phase4-c/ktile512-1p.log
logs_nova/phase4-c/ktile768-1p.log
logs_nova/phase4-c/ktile1024-1p.log
logs_nova/phase4-c/ktile1536-1p.log
logs_nova/phase4-c/ktile2048-1p.log
logs_nova/phase4-c/baseline-8p.log
logs_nova/phase4-c/ktile512-8p.log
logs_nova/phase4-c/ktile768-8p.log
logs_nova/phase4-c/ktile1024-8p.log
logs_nova/phase4-c/ktile1536-8p.log
logs_nova/phase4-c/ktile2048-8p.log
```

关键观察字段：

```text
patch_embed_timing_summary ... label=patch_dida_direct ...
patch_gemm_kblocked=1
patch_gemm_k_tile=<N>
gemm_ms=<...>
gemm_gflops=<...>
total_ms=<...>
```
