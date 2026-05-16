# Reference 和验证计划

FuxiNova 是一次低层重写，因此验证必须从一开始就设计好。旧 C++ 实现和 PyTorch 版本都应该保留为 active reference，直到新优化路径完全稳定。

## 参考来源

| 来源 | 作用 |
|---|---|
| `fuxi_py` | 模型 graph 和输出的数学 reference |
| `fuxi_cpp` | 当前优化 C++ baseline、二进制 dump 基础设施、性能 reference |
| FuxiNova scalar/reference kernels | 固定 kernel 的小规模本地 oracle |
| KBLAS fallback | GEMM 性能和正确性 fallback |
| SME kernels | 目标优化实现 |

## 现有 PyTorch dump 行为

`fuxi_py/model.py` 定义：

```python
class Outputer:
    def output_to_file(self, x, file_path):
        data = x.detach().cpu().numpy()
        data.tofile("../test_output/" + file_path)
```

`print_stats(name, tensor)` 会打印统计并 dump：

```text
../test_output/{name}.bin
```

当前重要 dump 名包括：

```text
normalized_inputs.bin
curr_input.bin
input.bin
middle.bin
after_patch_embed.bin
embed.bin
h_start.bin
h0.bin
h_{i}.bin
final_h.bin
output.bin
output_before_fix.bin
output_after_sst_fix.bin
final_result.bin
tmp_result_0.bin
```

部分名称可能会随代码路径和 `middle` 命名行为变化。

## 现有 C++ dump 行为

`fuxi_cpp/src/utils.cpp` 定义：

```cpp
output_memory_to_file(dnnl::memory& mem, std::string filename)
```

如果 dtype 是 bf16，会追加 `.bf16`。

当前硬编码 dump 路径：

```text
/home/share/zhouyongxiao/eapp_data/fuxi-shy/test_output/
```

`fuxi_cpp/src/check.cpp` 在以下目录之间比较二进制文件：

```text
C++: /home/songhy/fuxi_cpp/test_output
Py:  /home/songhy/fuxi/my-fuxi/test_output
```

FuxiNova 不应该复制这些硬编码路径。它应该定义可配置 dump root，但在有用时可以保持兼容的二进制内容和文件命名。

## FuxiNova dump 策略

每个 dump 都应该让以下事实没有歧义：

- logical tensor name。
- stage。
- layout。
- dtype。
- shape。
- 16p 运行时的 rank。
- reference 还是 optimized。

采用以下约定作为 FuxiNova 默认 dump 规范：

```text
dump/
  rank000/
    000_input_f32_InputNCHW_1x85x1801x3600.bin
    010_patch_hidden_bf16_HiddenWindowMajor_128x625x1536.bin
    100_block00_q_bf16_QPackedAttention_128x24x625x64.bin
    190_block00_out_bf16_HiddenWindowMajor_128x625x1536.bin
```

对于大型 dump，FuxiNova 应该支持 selective dump mask：

```text
FUXI_NOVA_DUMP=input,patch,block0.attn,block0.out,final
```

## 比较指标

二进制比较应该报告：

- element count。
- max absolute error。
- mean absolute error。
- RMSE。
- 带 epsilon 的 max relative error。
- p50/p90/p99 relative error。
- nonfinite counts。
- first mismatch location。
- 图像 tensor 可选 per-channel summary。

对于 bf16 路径，relative error 不能单独使用，因为接近 0 的值会产生很大的相对误差。必须同时报告 absolute error 和 nonfinite counts。

## 建议 tolerance

初始 tolerance 应该按 stage 区分：

| Stage | 预期 tolerance |
|---|---|
| preprocessing / channel mapping | fp32 应该精确，除非发生 dtype conversion 或 q scaling |
| patch embed reference | 如果使用 f32 reference，应接近 PyTorch fp32；optimized path 以 bf16 为主 |
| bf16 patch embed | bf16 级别 tolerance |
| RMSNorm / AdaLN | 允许小的 fp32/bf16 差异 |
| QKV GEMM SME | 使用 bf16-aware tolerance 与 KBLAS/PyTorch 比较 |
| attention softmax | 先检查 nonfinite；使用 abs/RMSE 和 relative percentiles |
| FFN SME | 预期存在 bf16 GEMM 累加差异 |
| final 70-channel output | 完整实现后应满足当前 C++ acceptance criteria |

第一轮应该记录 observed tolerances，而不是过早硬编码最终 pass/fail 阈值。

## 验证里程碑

### Milestone 1：Preprocessing

验证：

```text
rsv [1,70,1801,3600]
  -> generate_input equivalent [1,85,1801,3600]
  -> normalize equivalent
  -> reset_input equivalent
```

参考：

- PyTorch dumps：`input_gen`、`normalized_inputs`、`curr_input`。

### Milestone 2：Patch 和 Const Embedding

验证：

```text
CubeEmbed input_proj + LayerNorm
Const PatchEmbed + add
```

参考：

- PyTorch：`middle`、`after_patch_embed`、`h_start`、`h0`。
- C++：如果 verbose path 打开，使用 `middle.bin`、`after_patch_embed.bin`、`h_start.bin`。

### Milestone 3：Time Embedding

验证：

```text
step/hour/doy sincos embedding
MLP(32 -> 1536 -> 1536)
sum embed [1,1536]
```

这部分很小，但很重要，因为 AdaLN 在每个 block 中都会使用它。

### Milestone 4：一个 unshifted Swin Block

验证 block 0：

```text
RMSNorm/modulation
QKV projection
RoPE
attention
WO
residual
FFN
residual
```

必要时先使用 mixed backend：

- GEMM 使用 reference/KBLAS。
- elementwise 使用 scalar/SVE。
- 如有必要，attention core 使用现有 fallback。

然后再把 QKV flow 替换为 SME。

### Milestone 5：一个 shifted Swin Block

验证 block 1：

- cyclic shift 语义。
- shifted-window mask。
- window partition/reverse 等价性。
- 输出 layout 回到 block boundary canonical layout。

这个里程碑必须在扩展到 30 个 block 前完成，因为一半 block 都是 shifted。

### Milestone 6：全部 30 个 Blocks

验证：

```text
h_0, h_1, ..., h_29
```

不要等到最终输出才验证。按 block dump 才能定位误差来源。

### Milestone 7：Final AdaLN 和 Deconv

验证：

```text
final AdaLN + h0 residual
HiddenWindowMajor -> deconv input layout
upper/lower ConvTranspose2d
crop to [1801,3600]
```

### Milestone 8：最终输出和 Degeneration

验证：

```text
output [1,85,1801,3600]
sst fix
unnormalize
degenerate_output -> [1,70,1801,3600]
tmp_result_0.bin
```

## 性能验证

性能验证始终应该和当前最佳优化 C++ baseline 比较，而不只是和 PyTorch 比较。

根据之前日志，当前重要 baseline 事实：

- Stage 14v3-C double exp 让 `Attention Tiling` 明显变快。
- Stage 16 compressed HBM combo 是目前最强端到端收益。
- Stage 17 说明 SiLU 不是剩余 FFN 瓶颈；W2/GEMM 行为才是。
- 当前 16p 瓶颈包括 `Attention`、`Acquire QKV`、`Attention Tiling` 和 FFN `W2 GEMM`。

FuxiNova timing 应该包含：

```text
Run time
Patch embed
Acquire Embed
Per-block total
Block RMSNorm/AdaLN
Acquire QKV
RoPE + QKV layout
Attention core
WO
FFN W1/W3
SiLU
FFN W2
Final norm
Pred/deconv
Output degeneration
```

每个涉及 layout conversion 的 timing tag 都应该附带字节移动估算。

## 1p 和 16p 验证

功能验证可以从 1p 开始。性能验证必须包含 16p，因为目标系统是 16 NUMA processes，而且之前日志已经说明 16p 瓶颈与 1p 不同。

16p 验证规则：

- 默认只 dump 一个 rank，通常是 rank 0。
- 如果 dump 多个 rank，使用 rank-specific dump directory。
- 输出 global min/mean/max timing summary。
- 记录每个 rank 的 HBM allocation 和 NUMA node。
- 确认没有 rank 因 HBM 失败而静默 fallback 到 DDR。

## 故障排查顺序

出现 mismatch 时：

1. 先检查 shape 和 layout。
2. 检查 dtype 解释是否正确，比如 `float` 和 raw `bf16`。
3. 检查 PyTorch 在该点使用的是 `[N,C,H,W]`、`[N,H,W,C]`、`[tokens,C]`，还是 window-major。
4. 检查 RoPE sequence index，尤其是跨 window 时。
5. 检查 shifted-window mask 和 cyclic shift 方向。
6. 检查 q-channel scaling 和最终 q-channel inverse scaling。
7. 检查输出通道 index 68 的 sst overwrite。
8. 检查正在比较的 dump 是 unnormalize 之前还是之后。

早期最可能出现的问题是 layout/indexing mismatch，而不是数值精度问题。
