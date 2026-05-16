# FuxiNova 权重资产和 Packing 设计

本文档定义 FuxiNova 的权重读取、packed 权重命名和 metadata 策略。

## 核心原则

- 不批量修改现有 `.bin` 权重文件名。
- FuxiNova 使用自己的 lightweight catalog，不直接 include 旧 C++ 的 oneDNN-based `model_weights_config.hpp`。
- 原始权重目录保持兼容旧结构：`weights/` 存 bf16，`weights_f32/` 存 f32。
- 需要 packing 的权重生成新文件，放入独立 packed 目录。
- 每个 packed 权重必须记录 source 权重、pack 脚本、consumer kernel、packed layout 和 shape。

## Canonical 权重

旧 C++ 的 `DataController` 按以下规则加载：

```text
bf16: ckpt_root/weights/<filename>
f32:  ckpt_root/weights_f32/<filename>
```

FuxiNova 保留这个路径约定。`WeightStore` 根据 `WeightCatalog` 中的 logical name 找到原始 filename，然后按 dtype 选择子目录。

示例：

```text
logical name:
  decoder.layers.0.attn.wq.weight.transposed

source file:
  weights/decoder_layers_0_attn_wq_weight.bin.transposed

logical shape:
  [1536,1536]

dtype:
  bf16
```

对于 GEMM，当前优先使用 `.weight.transposed` 作为 canonical GEMM source，因为旧 C++ `Linear` 也是以 row-major `A[M,K] * B[K,N]` 消费这些 transposed weight。

## Packed 权重

Packed 权重不覆盖原始 `.bin`，而是生成新文件。建议目录：

```text
packed_weights/
  manifest.txt
  decoder_layers_0_attn_qkv_weight.smeb2way.pack
  decoder_layers_0_attn_wo_weight.smeb2way.pack
  decoder_layers_0_mlp_w1w3_weight.smeb2way.pack
  decoder_layers_0_mlp_w2_weight.smeb2way.pack
```

第一版 packed manifest 是文本格式，便于人工检查。后续如果需要更快加载，可以生成二进制 sidecar，但文本 manifest 应保留作为可审计说明。

每个条目包含：

```text
name
file
kind
dtype
layout
consumer_kernel
pack_script
shape
sources
notes
```

## 第一批 packed 目标

每个 block 初始定义四类 packed 权重：

| Packed 权重 | Source 权重 | Consumer |
|---|---|---|
| `attn.qkv.weight.packed` | `wq/wk/wv.weight.transposed` | QKV v1 direct packed writer |
| `attn.wo.weight.packed` | `wo.weight.transposed` | WO GEMM |
| `mlp.w1w3.weight.packed` | `w1/w3.weight.transposed` | FFN W1/W3 path |
| `mlp.w2.weight.packed` | `w2.weight.transposed` | FFN W2 GEMM |

当前实现只定义 metadata，不实现真实 SME pack kernel。真实 pack 顺序必须由后续 `tools/pack_weights.py` 和 kernel 协议共同定义。

## Runtime init 变化

旧版本 init 中的权重相关重工作包括：

- 按需加载 oneDNN memory。
- runtime reorder weight。
- 每个 module 维护私有 weight descriptor。

FuxiNova 目标：

```text
runtime init:
  -> load packed manifest
  -> validate source/packed metadata
  -> mmap/read packed weights
  -> checksum/version check
  -> expose raw pointers to kernels
```

如果 packed 权重缺失，debug path 可以 fallback 到 canonical 权重加 explicit pack；optimized path 不应该在热 forward 中临时 pack 权重。

