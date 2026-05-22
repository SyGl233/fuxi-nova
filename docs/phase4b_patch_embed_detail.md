# Phase 4B Patch Embed Detail 诊断说明

Phase 4B 的目标是解释 Nova `Patch Embed` 为什么明显慢于 FuxiCpp Stage17，并给后续优化提供可验证的拆分数据。

## 当前对比结论

FuxiCpp Stage17 记录中，1p Patch Embed 约为：

```text
Stage17A Patch Embed = 386 ms
Stage17B Patch Embed = 384 ms
```

Nova Phase4A 主路径中：

```text
Nova Patch Embed = 1568 ms
```

这个差距过大，不能只归因于框架差异，必须拆开看 `im2col / GEMM / bias / LayerNorm`。

## FuxiCpp 路径

FuxiCpp 中 decoder 的 patch embed 入口是 `Transformer::forward()`：

```text
input -> CubeEmbed::forward(input, h0)
```

`CubeEmbed::forward()` 主要做：

```text
input_proj Conv2d
  -> Conv2d::forward()
     -> im2col_cpu<bf16>()
     -> cblas_bgemm()
     -> add_bias_and_format()
NCHW middle reinterpret/reorder -> NHWC-like norm_out
LayerNorm(f32)
bf16 reorder/writeback
```

关键特点：

- 进入 `Patch Embed` 计时前，FuxiCpp 的 input 已经是模型内部输入张量，不包含 Nova 当前的 DIDA70/forcing 到 Fuxi85 的动态构造逻辑。
- `Conv2d` 使用 KBLAS `cblas_bgemm`，库内部大概率会对大 K 维做分块。
- `im2col` layout 是 `[IC*KH*KW, OH*OW]`，GEMM 形状等价于：

```text
[OC, K] x [K, tokens] -> [OC, tokens]
OC=1536, K=85*9*9=6885, tokens=80000
```

## Nova 路径

Nova 当前生产入口在 `run_decoder_one_step_sme()` 中调用：

```text
run_patch_embed_from_dida_direct()
```

该函数内部做：

```text
DIDA70 + forcing
  -> Fuxi85 channel mapping
  -> q channel scaling / tp log1p clipping / derived ws10m
  -> mean/std normalize
  -> channel_mask reset
  -> bf16 im2col
  -> SME GEMM
  -> bf16 bias
  -> bf16 input + f32 weight LayerNorm
  -> h0 TokenMajor [80000,1536]
```

Nova 与 FuxiCpp 的关键区别：

- Nova 的 `patch_embed` 计时包含 DIDA70/forcing 到 Fuxi85、归一化、mask/reset 和 bf16 转换；FuxiCpp 的 Stage17 `Patch Embed` 基本只覆盖已经准备好的输入张量进入 CubeEmbed 后的卷积和 norm。
- Nova GEMM 形状是：

```text
[tokens, K_padded] x [K_padded, hidden] -> [tokens, hidden]
tokens=80000, K_padded=6886, hidden=1536
```

- 当前通用 SME GEMM kernel 每次对 A 做 `m_block x K` scratch packing。默认 `m_block=64` 时：

```text
A-pack scratch = 64 * 6886 * 2 bytes = 881 KiB
```

这已经超过单核私有 L2 `768 KiB`。相比之下，普通 QKV/FFN GEMM 的 K 维较小或更适合当前 kernel，Patch Embed 的超大 K 可能触发 L2 溢出。
- 当前 4ZA kernel 的行 tile 以 `4*VL` 为基本结构；在 920F 上通常对应 64 行，因此不能简单把全局 `m_block` 改成 32，否则需要先改 SME kernel 的尾行/小行块支持。

## Phase4B 新增输出

开启：

```text
--patch-embed-detail 1
FUXI_NOVA_PATCH_EMBED_DETAIL=1
```

每轮输出：

```text
rank=<r> patch_embed_timing_summary iter=<i> label=patch_dida_direct ...
rank=<r> patch_embed_timing_summary iter=<i> label=const_nchw ...
```

关键字段：

```text
total_ms
im2col_ms
gemm_ms
bias_ms
layernorm_ms
im2col_share
gemm_share
layernorm_share
tokens
hidden
k_padded
m_block
gemm_gflop
gemm_gflops
im2col_write_mib
hidden_tensor_mib
a_pack_scratch_kib
private_l2_kib
```

判断方法：

- 如果 `im2col_ms` 占大头，说明 Nova 的 DIDA-direct 构造、归一化、mask/reset、bf16 conversion 或 im2col 写带宽是主要问题。后续方向应是把 DIDA70/forcing 转 Fuxi85 与 im2col 做更强的行/patch 向量化，或者静态重排权重以减少 Fuxi85 物化逻辑。
- 如果 `gemm_ms` 占大头，并且 `gemm_gflops` 远低于 FFN/QKV 的 SME GEMM，有较大概率是 `K=6886` 导致当前 SME kernel 的 A-pack scratch 超 L2。后续方向应是 Patch-specific K-blocked SME GEMM，或临时回退 KBLAS 作为 fallback。
- 如果 `layernorm_ms` 占大头，说明 Patch Embed 后处理需要单独向量化；但从算量和访存规模看，它理论上不应该成为最大项。

## 目标机运行

主路径 1p + 8p：

```bash
cd /root/shy/fuxi_nova
source /root/shy/fuxi_cpp/scripts-shy/kp.sourceme
./scripts/run_phase4b_patch_embed_detail.sh
```

只跑 1p：

```bash
FUXI_NOVA_PHASE4B_RUN_8P=0 \
./scripts/run_phase4b_patch_embed_detail.sh
```

只跑 8p：

```bash
FUXI_NOVA_PHASE4B_RUN_1P=0 \
./scripts/run_phase4b_patch_embed_detail.sh
```

同时做 DDR workspace 对照：

```bash
FUXI_NOVA_PHASE4B_RUN_DDR=1 \
./scripts/run_phase4b_patch_embed_detail.sh
```

默认日志：

```text
logs_nova/phase4-b/main-hbm-tile512-1p.log
logs_nova/phase4-b/main-hbm-tile512-8p.log
logs_nova/phase4-b/main-ddr-tile512-1p.log   # optional
logs_nova/phase4-b/main-ddr-tile512-8p.log   # optional
```
