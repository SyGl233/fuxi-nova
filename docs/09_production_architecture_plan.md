# FuxiNova 阶段总结与生产架构设计

日期：2026-05-19

本文档用于承接 Stage10-C 之后的工作：当前实现过程已经完成了从 PyTorch dump 到 DIDA-direct 单步全流程的 correctness 闭环，下一步应该从大型 bench 中提取规范生产代码，并在这个基础上继续做 MPI、HBM 和后续优化。

核心判断：

- FuxiNova 已经证明“从全局数据流重新实现 FuXi 单步推理”是可行的，Stage10-C 端到端输出与 PyTorch 对齐，最终 DIDA70 输出 `rmse/ref_std=0.013389%`，无 NaN/Inf。
- FuxiNova 相比 FuxiCpp 的最大亮点不是当前绝对速度，而是数据流和 layout 已经被重新整理：不再围绕 oneDNN module class 和频繁 reorder 组织模型，而是围绕 fixed-shape、WindowMajor、SME kernel、显式 memory plan 组织模型。
- 生产代码应先做 correctness-preserving extraction，不应在提取过程中同时引入大量新优化。MPI 和 HBM 预取必须在架构中预留接口，但应该分阶段进入主线。
- 当前性能差距的首要优化方向是 FFN/MLP 和 HBM workspace 策略；attention 主体已经比较健康，不应继续把大部分精力投入 isolated attention micro-optimization。

## 一、相比 FuxiCpp 已经形成的亮点

### 1. 数据流从模块边界改成全局执行计划

FuxiCpp 的核心问题是每个模块各自维护 `dnnl::memory`、primitive descriptor 和内部 layout，模块之间通过大量 reorder/copy 对齐。这个设计有利于早期功能迁移，但对 30 个 Swin block 会把额外内存访问放大 30 倍。

FuxiNova 当前已经验证了另一条路线：

```text
DIDA70 + forcing
  -> direct patch im2col / normalize / reset
  -> HiddenWindowMajor
  -> 30 x SwinBlock WindowMajor
  -> final AdaLN + h0
  -> selected deconv
  -> DIDA70 output
```

这个数据流不再把 PyTorch 里的 view/reshape 当成必须物化的 C++ buffer，也不再把 `TokenMajor <-> WindowMajor` 作为每个 block 内反复发生的操作。Stage10-C 中显式 layout conversion 只剩下边界性质的转换，例如初始 token-to-window 和最终 window-to-token，而且它们的计时都很小。

### 2. Stage10-C 去掉了 Fuxi85 输入/输出大张量

Stage10-C 的 DIDA-direct path 去掉了旧方案中两次全量通道 glue：

```text
旧路径:
  DIDA70 -> materialized Fuxi85 -> model -> materialized Fuxi85 -> DIDA70

Stage10-C:
  DIDA70/forcing -> patch 时按 Fuxi85 逻辑通道即时取值
  deconv selected channels -> 直接 scatter/unnormalize 到 DIDA70
```

这样做的意义不是单纯节省几百毫秒，而是把“模型内部通道顺序”和“外部 DIDA 通道顺序”从 runtime 大张量转换中解耦出来。后续生产版可以进一步通过离线重排 patch/deconv 权重，彻底把 Fuxi85 channel order 从热路径中移除。

Stage10-C 关键结果来自 `logs_nova/stage10-c/v1.log`：

| 指标 | 数值 |
|---|---:|
| `stage10c_patch_direct_embed_total` | `1310.426 ms` |
| `stage10c_const_embed_total` | `42.431 ms` |
| `stage10c_30block_chain_wall` | `39806.204 ms` |
| `stage10c_deconv_dida_total` | `447.858 ms` |
| `stage10c_dida_direct_full_wall` | `41675.039 ms` |
| `stage10c_dida_output_vs_py rmse/ref_std` | `0.013389%` |
| `nonfinite_stage10c_h_start/final_h/dida_output` | `0 / 0 / 0` |

对比 Stage10-A，Stage10-C 的 full wall 从 `42115.468 ms` 降到 `41675.039 ms`。更重要的是，Stage10-C 不再需要 Stage10-B 的独立 outer wrapper glue，并且输出侧只计算 DIDA70 实际需要的 deconv 通道。

### 3. Canonical layout 明确为 WindowMajor

当前 block 内 canonical layout 是：

```text
HiddenWindowMajor [128,625,1536] bf16
window_id = (grid_y / 25) * 16 + (grid_x / 25)
window_token = (grid_y % 25) * 25 + (grid_x % 25)
channel = 0..1535
```

这比 FuxiCpp/PyTorch-like 的写法更适合生产实现，因为 attention 天然以 window 为计算单位。长期目标是让 patch producer 直接写 WindowMajor，让 deconv consumer 直接读 WindowMajor 或只做一次最终边界转换。

需要注意：canonical hidden 没有 pad 到 640，仍保持 `[128,625,1536]`。Attention consumer layout 内部才使用 `[128,24,640,64]`，这样不会把 2.4% padding dummy token 扩散到 FFN、RMSNorm、residual 等所有路径。

### 4. SME kernel 变成可解释的主路径

FuxiCpp 当前很多热 GEMM 仍依赖 KBLAS 或 oneDNN。FuxiNova 已经把主要热路径迁移到项目内可解释的 SME/SVE 实现：

- QKV projection。
- RoPE + Q/K/V attention packing。
- QK attention score GEMM。
- softmax/PV。
- Wo projection。
- FFN W1/W3/W2。
- patch/deconv 的 GEMM-based path。

这对论文价值很关键：优化不再只是调用黑盒库，而是可以解释 SME ZA、BF16->FP32 accumulation、packing layout、WindowMajor 数据流和 thread/team 分工。

同时，Nova 已经踩过并解决了一个重要工程问题：SME 编译选项不应污染普通源码。现在 SME kernel 需要被隔离在专用 namespace/source 中，bench 和未来生产代码都通过统一接口调用，而不是在每个 bench 文件里复制 SME inline asm。

### 5. Correctness ladder 比旧版更系统

FuxiNova 不是直接写全模型后才对拍，而是建立了逐层验证路线：

```text
SME GEMM microbench
  -> QKV/RoPE/attention synthetic bench
  -> attention PyTorch dump bench
  -> FFN PyTorch dump bench
  -> block-level dump bench
  -> 30-block chain
  -> AdaLN / patch / deconv
  -> Stage10-C DIDA-direct full flow
```

这个过程的价值在于每个阶段都有明确语义边界和误差口径。即使生产代码从 bench 中提取出去，Stage10-C bench 也应该继续保留为 regression oracle。

### 6. Init 逻辑可以比 FuxiCpp 轻很多

FuxiCpp init 阶段需要构造大量模块类、oneDNN descriptor、primitive、memory pool，并可能发生 runtime weight reorder。FuxiNova 生产版应该转成：

```text
load config/path
  -> verify static config and asset manifest
  -> mmap/read canonical and packed weights
  -> allocate static DDR/HBM memory plan
  -> init thread/MPI/NUMA runtime
  -> init small constants: RoPE, mask, timestep tables
```

权重 dtype conversion、SME B-side packing、通道重排、部分 const embed 都应该尽量离线完成。这样 init 从“动态构造模型”变成“加载静态资产 + 分配内存计划”。

## 二、当前与 FuxiCpp 的性能位置

当前 1p 数字：

| 实现/阶段 | 1p wall | 备注 |
|---|---:|---|
| FuxiCpp Stage1 | `45.137 s` | 原早期 baseline |
| FuxiCpp Stage14v3c | `39.771 s` | double exp 接入后的较好 attention 路径 |
| FuxiCpp Stage17A | `38.096 s` | HBM/FFN 相关优化后 |
| FuxiCpp Stage17B | `38.307 s` | 与 Stage17A 接近 |
| FuxiNova Stage10-A | `42.115 s` | decoder core，不含完整 DIDA-direct wrapper |
| FuxiNova Stage10-C | `41.675 s` | DIDA-direct full flow |

当前 16p 可参考的 FuxiCpp 数字：

| 实现/阶段 | 16p avg wall | 备注 |
|---|---:|---|
| FuxiCpp Stage1 | `72.116 s` | `logs/stage1/9km-16p-rankfile-bf16.log` |
| FuxiCpp Stage14v3c | `69.995 s` | attention softmax/tiling 改善 |
| FuxiCpp Stage17A | `59.421 s` | HBM/FFN 策略后 |
| FuxiCpp Stage17B | `59.484 s` | 与 Stage17A 接近 |

Nova 还没有 16p 全流程数据，因此不能声称 16p 已经优于 FuxiCpp。当前可以下的结论是：

- Nova 1p 已经超过 FuxiCpp Stage1，但仍落后 Stage17A/B 约 `3.4~3.6s`。
- Nova attention 单 block `~700ms`，与 FuxiCpp Stage17B 1p attention `~732ms` 接近，甚至略好。
- Nova FFN 单 block `~567~593ms`，明显慢于 FuxiCpp Stage17A/B 1p MLP `~254~255ms`。
- 因此下一阶段主要矛盾是 FFN/HBM/packing/workspace，而不是继续孤立优化 attention core。

这个判断也符合 16p 目标：旧日志显示 FuxiCpp 16p 下 MLP 和 Acquire QKV 都会受内存系统、NUMA 并发和实现策略影响。Nova 如果要优化 16p，必须把 MPI rank-local 内存、HBM workspace 和 prefetch 作为生产 runtime 能力，而不是只做单核 kernel 微优化。

## 三、生产实现的总体结构

生产代码建议从 Stage10-C bench 中提取，但不要保留“一切都在一个大文件里”的形态。推荐目录结构：

```text
include/fuxi_nova/
  static_config.h
  dtype.h
  layout.h
  tensor_view.h
  model.h
  weights.h
  runtime/
    context.h
    thread_team.h
    profiler.h
    numa_topology.h
    mpi_runtime.h
    memory_plan.h
    memory_allocator.h
    prefetch_engine.h
  kernels/
    sme_kernel.h
    sve_elementwise.h
    scalar_reference.h

src/
  app/
    fuxi_nova_main.cpp
    fuxi_nova_mpi_main.cpp
  runtime/
    context.cpp
    thread_team.cpp
    profiler.cpp
    numa_topology.cpp
    mpi_runtime.cpp
    memory_plan.cpp
    memory_allocator.cpp
    prefetch_engine.cpp
  model/
    fuxi_nova_model.cpp
    timestep_embed.cpp
    patch_embed.cpp
    swin_block.cpp
    attention.cpp
    ffn.cpp
    final_adaln.cpp
    deconv_output.cpp
    dida_io.cpp
  weights/
    weight_store.cpp
    packed_weight_registry.cpp
    asset_manifest.cpp
  kernels/
    sme/
      sme_kernel.cpp
      sme_gemm_fixed_shapes.cpp
    sve/
      rope.cpp
      softmax.cpp
      elementwise.cpp
    scalar/
      reference_kernels.cpp

bench/
  keep existing stage benches as regression and microbench tools
```

生产热路径核心接口建议是：

```cpp
struct FuxiNovaContext {
    RuntimeTopology topology;
    ThreadTeam team;
    MemoryPlan memory;
    WeightStore weights;
    PrefetchEngine prefetch;
    Profiler profiler;
};

class FuxiNovaModel {
public:
    void init(FuxiNovaContext& ctx, const AssetManifest& assets);
    void run_one_step(const float* dida70_input,
                      ForcingState& forcing,
                      const Timestamp& ts,
                      float* dida70_output);
};
```

原则：

- `FuxiNovaModel` 不拥有大 buffer，只通过 `MemoryPlan` 获取 named workspace。
- stage 函数只接受 `TensorView` 或 raw pointer view，不在热路径分配内存。
- debug dump、PyTorch dump 对拍、sampled correctness 不进入 production model 源码主体，而是放在 validator/bench 层。
- KBLAS 只作为 fallback backend，不能污染 SME-first hot path 的 layout 设计。
- `forcing` 必须是可变状态，而不是 `const` 输入。FuxiCpp/Python 的语义是 `forcing_var={sst,tcw}`、`rollout={false,true}`：每步输入生成会使用当前 `sst/tcw`，输出退化后会用模型输出的 `tcw` 覆盖 forcing state，下一步推理继续使用这个更新后的 `tcw`。
- Stage10-C 当前 DIDA-direct 输出只生成 DIDA70，不包含 Fuxi85 的 `tcw` 通道。因此它足够验证单步 DIDA70 输出，但未来 production 多步 rollout 必须额外保留或计算 `Fuxi85::tcw`，否则无法完整复现 forcing 更新语义。

## 四、生产数据流拆分

生产版第一阶段应该严格复刻 Stage10-C 语义：

```text
run_one_step
  -> prepare_timestep_embed(ts)
  -> prepare_block_adaln_modulations(embed)
  -> patch_embed_dida_direct(input70, forcing, HiddenPing)
  -> const_embed(ConstField, ConstHidden)
  -> h0_plus_const_and_save_h0(HiddenPing, ConstHidden, H0Skip)
  -> token_to_window(H0Skip, BlockInput)
  -> for block in 0..29:
       run_swin_block(block, in, out, shifted = block % 2 == 1)
       swap(in, out)
  -> window_to_token(final_block_output, FinalTokenMajor)
  -> final_adaln_residual(FinalTokenMajor, H0Skip)
  -> deconv_dida_direct(final_hidden, output70)
  -> update_forcing_if_needed(output_aux_tcw, forcing)
```

每个 `run_swin_block` 的生产切分：

```text
X_in
  -> norm1 + scale1
  -> qkv_projection + rope + pack
  -> attention_core + wo
  -> gate1 residual -> X_mid
  -> norm2 + scale2
  -> ffn_w1/w3 + silu gate + ffn_w2
  -> gate2 residual -> X_out
```

短期可以保持 Stage10-C 的实现颗粒度。长期应该把以下 producer/consumer 融合掉：

- `norm1 + scale1` 与 QKV A-side packing 融合。
- QKV projection epilogue 与 RoPE/attention packing 融合。
- PV output 与 Wo input layout 融合。
- `norm2 + scale2` 与 FFN A-side packing 融合。
- FFN W2 epilogue 与 gate2 residual 融合。

## 五、MPI 接入设计

FuxiCpp 的 `scripts-shy/run-bf16.sh` 和 `src/main.cpp` 给了一个可以直接继承的 16p 模式：

- rankfile 中 `rank i` 绑定到 CPU `38*i .. 38*i + OMP_NUM_THREADS - 1`。
- 当前用户机器每个 NUMA 逻辑上使用 36 线程，虽然 CPU list 每个 NUMA 有 38 个编号。
- 运行时通过 `sched_getcpu()` 和 `numa_node_of_cpu()` 得到当前 rank 所在 DDR NUMA node。
- HBM node 约定为 `16 + numa_id`。
- `MPI_Barrier` 放在 timed run 前，避免 init 差异污染 run time。

Nova 生产版建议支持两种构建：

| 构建 | 用途 |
|---|---|
| `FUXI_NOVA_ENABLE_MPI=OFF` | 默认 1p、本地开发、target 单进程 benchmark |
| `FUXI_NOVA_ENABLE_MPI=ON` | 16p production run，使用 `mpicxx/mpicc` wrapper |

MPI runtime 应单独封装：

```cpp
struct MpiRuntime {
    bool enabled;
    int world_rank;
    int world_size;
    int local_rank;
    void barrier();
    void finalize();
};
```

建议使用 `MPI_Init_thread`，请求 `MPI_THREAD_FUNNELED` 即可，因为模型计算线程不需要调用 MPI。只有主线程负责 barrier、rank 信息和最终统计聚合。

NUMA id 获取优先级：

```text
1. 环境变量 FUXI_NOVA_NUMA_ID
2. launcher 根据 CPU 亲和性注入的 local rank
3. sched_getcpu() + numa_node_of_cpu()
```

原因是生产运行中最好不要让模型代码猜测 rank placement；launcher/rankfile 是更明确的契约。但保留 fallback 能降低调试成本。

推荐脚本形态：

```text
scripts/run_mpi.sh
  -> 生成 rankfile
  -> 设置 OMP_NUM_THREADS=36
  -> 设置 OMP_PROC_BIND / OMP_PLACES / OMP_WAIT_POLICY
  -> 可选设置 KUPL / HBM env
  -> mpirun --rankfile ...

scripts/nova-numa-launch.sh
  -> 从 taskset 或 /proc/self/status 推断 min_cpu
  -> numa_id = min_cpu / 38
  -> export FUXI_NOVA_NUMA_ID
  -> exec fuxi_nova_main
```

生产版不建议延续 FuxiCpp 的 `build/noshared_libraries/numa_*` 多副本模式作为默认。Nova 第一版可以使用同一个 binary + rank-local asset path。如果后续发现动态链接、page placement 或权重 mmap 导致跨 NUMA 干扰，再考虑 per-NUMA asset duplication。

## 六、HBM 和预取架构

### 1. HBM 不能作为“全局放进去就快”的开关

目标机每个 NUMA 有 32GB DDR 和 4GB HBM。HBM 容量很小，完整物化所有热 tensor 不现实。当前已知单个大 buffer 量级：

| Buffer | 大小 |
|---|---:|
| `HiddenPing` / `HiddenPong` | `234.4 MiB` each |
| `Q/K/V/O packed [128,24,640,64]` | `240.0 MiB` each |
| `FFN W1/W3 [80000,4096] bf16` | `625.0 MiB` each |
| `ExternalInput70/Output70 f32` | `1731.3 MiB` each |

因此 HBM 策略必须是 slot + lifetime alias：

```text
HBM_SLOT_A: AttentionQ or FfnW1
HBM_SLOT_B: AttentionK or FfnW3
HBM_SLOT_C: AttentionV or SmallScratch
HBM_SLOT_D: AttentionO or WoInput or temporary pack
Optional: HiddenPing/Pong in HBM only under ablation
```

短期最合理的默认路径仍是 DDR-first，HBM 作为 ablation build/runtime option。生产架构必须支持 HBM tier，但不应默认强行 HBM。

### 2. 先做静态 HBM workspace，再做动态预取

建议分三层实现：

```text
Layer 0: MemoryTier API
  DDR / HBM 分配接口稳定，上层不关心具体 allocator。

Layer 1: Static HBM placement
  根据编译/运行配置把指定 workspace slot 放到 HBM。
  无异步，无预取，只验证 HBM 对 FFN/Attention/Hidden 的真实收益。

Layer 2: PrefetchEngine
  提供 async copy 抽象，后端可以是 no-op、sync memcpy、KUPL SDMA。
  通过 handle/event 显式 wait。
```

不建议一开始就做复杂动态规划。原因是当前还没有 Nova 16p 的真实分段瓶颈，也没有证明 KUPL async DDR<->HBM 能在本模型上有效 overlap。先把接口设计好，再通过 microbench 和 ablation 决定是否值得复杂化。

### 3. KUPL 预取接口边界

用户给出的 `https://gitee.com/openeuler/kupl-sample` 当前页面显示项目已迁移到 AtomGit，并且 README 中 sample 分类包括 `memory/memcpy_async`、`memory/memcpy2d`、`memory/memcpy_between_numa_nodes`、`memory/hbw`、`mt/queue_event_dependency` 等。

鲲鹏官方 HPCKit 文档给出的关键接口形态包括：

- `kupl_memcpy_async(void *dst, const void *src, size_t count, kupl_queue_h queue, kupl_event_h event)`。
- `kupl_memcpy2d_async(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height, kupl_queue_h queue, kupl_event_h event)`。
- `kupl_queue_create()` / `kupl_queue_submit()` / `kupl_queue_wait()`。
- `kupl_event_record()` / `kupl_event_wait()` / `kupl_queue_wait_event()`.

官方文档还明确了一个重要边界：`kupl_memcpy_async` 有单线程 glibc、SDMA、多线程 memcpy 三种实现选择；真正异步的是 SDMA memcpy。环境变量 `KUPL_MEMCPY_MT_THRESHOLD` 和 `KUPL_SDMA_MEMCPY_THRESHOLD` 会影响方法选择，默认阈值分别是 `512KB` 和 `2MB`。因此 Nova 不能只因为调用了 `kupl_memcpy_async` 就声称完成了 copy/compute overlap，必须通过 target microbench 证明 SDMA 路径被使用且 overlap 真实存在。

参考链接：

- [openEuler kupl-sample on Gitee](https://gitee.com/openeuler/kupl-sample)
- [鲲鹏 HPCKit kupl_memcpy_async 文档](https://www.hikunpeng.com/document/detail/zh/kunpenghpcs/hpckit/devg/KunpengHPCKit_developer_076.html)
- [鲲鹏 HPCKit queue/event 文档：kupl_queue_create](https://www.hikunpeng.com/document/detail/zh/kunpenghpcs/hpckit/devg/KunpengHPCKit_developer_047.html)
- [鲲鹏 HPCKit queue/event 文档：kupl_queue_submit](https://www.hikunpeng.com/document/detail/zh/kunpenghpcs/hpckit/devg/KunpengHPCKit_developer_055.html)

### 4. PrefetchEngine 设计

推荐接口：

```cpp
enum class PrefetchBackend {
    Disabled,
    SyncMemcpy,
    KuplSdma
};

struct PrefetchHandle {
    uint64_t id;
};

class PrefetchEngine {
public:
    void init(PrefetchBackend backend, int numa_id, int hbm_node);
    PrefetchHandle copy_to_hbm(void* hbm_dst, const void* ddr_src, size_t bytes);
    PrefetchHandle copy_to_ddr(void* ddr_dst, const void* hbm_src, size_t bytes);
    PrefetchHandle copy2d(void* dst, size_t dpitch,
                          const void* src, size_t spitch,
                          size_t width, size_t height);
    void wait(PrefetchHandle handle);
    void wait_all();
};
```

后端行为：

| Backend | 行为 |
|---|---|
| `Disabled` | 不做 copy，仅用于代码路径保持一致 |
| `SyncMemcpy` | 立即同步 memcpy，方便 correctness 和 fallback |
| `KuplSdma` | 创建 queue/event，提交 KUPL async copy，`wait()` 时同步 |

生产 stage 不应该直接包含 `kupl.h`。`kupl.h` 只出现在 `src/runtime/prefetch_engine_kupl.cpp` 之类的文件里，并由 `FUXI_NOVA_ENABLE_KUPL` 控制编译。

### 5. 预取最可能有价值的位置

优先级从高到低：

1. FFN workspace 和 FFN tile streaming。Nova 当前最大差距在 FFN，且 W1/W3 intermediate 两个 `625 MiB` buffer 很适合做 HBM slot/alias 和 tile 化验证。
2. QKV/Attention packed workspace。Attention 当前不是最大差距，但 16p 下 attention workspace 并发可能放大 DDR 压力。
3. deconv workspace。只发生一次，优先级低于 30 block 内反复出现的 FFN/attention。
4. 权重预取。只有在权重不常驻 HBM 且权重读取成为瓶颈时才考虑；否则会浪费 HBM 容量和 copy 带宽。

需要单独补一个 `hbm_prefetch_overlap_bench`：

```text
case A: DDR->HBM sync copy only
case B: DDR->HBM kupl async copy + independent compute
case C: DDR->HBM kupl async copy + dependent wait
case D: double-buffer tile pipeline
```

只有当 B/C/D 证明 copy 能被计算隐藏，才进入生产 prefetch。

## 七、内存计划

生产版不应继续使用 FuxiCpp 的 `dnnl::memory` pool。建议使用自有 `MemoryPlan`：

```cpp
enum class MemoryTier { DDR, HBM };

enum class BufferId {
    HiddenPing,
    HiddenPong,
    H0Skip,
    AttentionQ,
    AttentionK,
    AttentionV,
    AttentionO,
    FfnW1,
    FfnW3,
    FfnGated,
    PatchIm2Col,
    DeconvIm2Col,
    OutputDida70,
    SmallScratch
};

struct BufferSpec {
    BufferId id;
    size_t bytes;
    size_t alignment;
    MemoryTier tier;
    int alias_group;
};
```

关键规则：

- 热路径不分配内存。
- 每个 buffer 的 tier、size、alias group 在 init 时打印。
- DDR/HBM 是不同 pool，同名 logical buffer 可以有不同 tier 版本，但必须显式命名，避免 FuxiCpp 后期 tag 复用混乱。
- alias 只能发生在 lifecycle 已经由数据流证明不重叠的 buffer 之间，例如 Attention workspace 与 FFN workspace。
- HBM 分配失败必须显式报错或显式 fallback 并打印，不能静默降级。

## 八、权重资产和离线 packing

生产版权重目录应从“原始 checkpoint 导出的很多 bin 文件”升级为 manifest 驱动：

```text
weights/
  canonical/
    decoder_layers_00_attn_wq_weight.bf16.bin
    ...
  packed/
    sme_b_2way/
      decoder_layers_00_attn_wq_weight.bf16.sme_b2way.bin
      ...
  manifest.json
```

`manifest.json` 至少记录：

- 原始 PyTorch key。
- canonical bin path。
- packed bin path。
- dtype。
- shape。
- layout。
- pack script version。
- checksum。
- target kernel family。

生产 init 只加载 manifest 中声明的资产，不在运行时猜文件名。这样后续做 patch/deconv channel reorder、SME B-side packing、FFN packed weight 版本管理时不会混乱。

## 九、生产提取阶段计划

### Phase 0：冻结 Stage10-C bench 作为 oracle

目标：

- 保留 `decoder_full_flow_bench stage10c`。
- 保留最终 DIDA70 dump。
- 不再把大规模新逻辑直接堆到 bench 文件里。
- 目标机现有 `dump/stage10_c/nova_dida_output_f32_DidaNCHW_1x70x1801x3600.bin` 作为只读 oracle；后续 production 对拍可以读取它，但默认不能覆盖 `dump/stage10_c` 下的基准文件。

通过标准：

- Stage10-C 仍能复现实测 correctness。
- 生产代码初版输出必须能与 Stage10-C 对拍，而不只是与 PyTorch 对拍。

### Phase 1：提取 1p DDR production skeleton

目标：

- 新增 `FuxiNovaModel::run_one_step()`。
- 复用现有 SME kernels 和 Stage10-C 的 stage 函数逻辑。
- 不启用 MPI，不启用 HBM，不启用 KUPL。

Phase 1 应拆成两个可验证子阶段：

```text
Phase 1-A:
  建立生产接口、ForcingState、RunOptions、Stage10-C oracle 只读契约、
  production smoke target。此阶段不把 bench 通过 include 或 system()
  伪装成生产实现。

Phase 1-B:
  把 Stage10-C 的热路径按 stage 函数逐步迁入 src/model，包括
  DIDA-direct patch、30-block chain、final AdaLN、selected deconv。
```

通过标准：

- Phase 1-A：`fuxi_nova_phase1_smoke` 通过，接口中 forcing 为可变状态，默认 oracle 路径不会被覆盖。
- Phase 1-B 第一块：Fuxi85/DIDA70 channel mapping、forcing rollout channel 和 DIDA-direct normalize/reset 语义进入 `src/model`，bench 复用同一份生产 mapping，避免 `68/83/84` 等魔法数漂移。
- Phase 1-B 第二块：DIDA-direct patch im2col producer 进入 `src/model/patch_embed.cpp`，Stage10-C bench 保留计时 wrapper 和 `ThreadTeam` 调度，但每个 token range 调用生产 patch producer。
- Phase 1-B 追加进展：生产 `ThreadTeam`、`model_sme` 边界、patch/const embed、timestep/block AdaLN/final AdaLN、WindowMajor layout adapter、SwinBlock 普通逐元素/归一化算子、SwinBlock FFN SME 子路径、attention 非 SME ops、QK/softmax/PV attention core、DIDA-direct deconv 已进入 `src/model`。`FuxiNovaModel` 已固定 `full_flow_stage_order()`，当前剩余最大缺口是完整 attention pipeline 编排、完整 30-block chain 编排与权重/工作区装配。
- Phase 1-B：1p 输出与 Stage10-C 一致。
- Phase 1-B：hot wall 与 Stage10-C 接近，允许少量抽象开销，但不能超过 `1~2%`。
- Phase 1-B：生产源码结构清晰，bench 只负责调用和验证。

### Phase 2：MPI 1p/16p runtime

目标：

- 加入 `FUXI_NOVA_ENABLE_MPI`。
- 新增 `scripts/run_mpi.sh`。
- 实现 rankfile、rank->NUMA、barrier、global profiler reduce。

通过标准：

- `np=1` MPI 路径与非 MPI 路径性能接近。
- `np=16` 能稳定运行，每 rank 输出本地 topology、DDR node、HBM node、thread count。
- 16p 不要求立刻优化到最佳，但必须提供可信分段统计。

### Phase 3：静态 HBM workspace ablation

目标：

- `FUXI_NOVA_ENABLE_NUMA=ON`。
- MemoryPlan 支持 per-buffer tier。
- 提供运行时策略：`ddr_all`、`hbm_ffn_w1w3`、`hbm_attention_workspace`、`hbm_hidden_pingpong`、`hbm_combo`。

通过标准：

- 每个策略打印 HBM 占用。
- 1p 和 16p 都能跑。
- 根据分段统计判断 HBM 应用于 FFN、attention 或 hidden 的收益，而不是只看总 wall。

### Phase 4：KUPL prefetch microbench 和集成

目标：

- 新增 `hbm_prefetch_overlap_bench`。
- 实现 `PrefetchEngine` 的 `SyncMemcpy` 和 `KuplSdma` 后端。
- 验证 SDMA async 是否真的可用。

通过标准：

- 能证明 copy/compute overlap，否则不进入生产默认路径。
- 如果只得到同步或多线程 memcpy 行为，则保留 API，但不宣传为异步预取优化。

### Phase 5：针对瓶颈做结构性优化

优先方向：

- FFN tile streaming：减少 W1/W3 全量 intermediate 的 DDR/HBM 往返。
- `norm2 + scale2 + FFN A packing` 融合。
- FFN W2 epilogue 直接做 gate2 residual。
- QKV projection epilogue 直接做 RoPE/pack，减少中间 QKV materialization。
- patch/deconv 权重离线重排，彻底去掉 runtime Fuxi85 channel order。
- 如果 attention 后续成为 16p 瓶颈，再做 online/FlashAttention 版本。

## 十、当前不建议立即做的事

不建议现在重写所有 kernel：

当前最重要的是把 Stage10-C 变成规范生产路径，并建立 1p/16p profiler。没有生产 profiler，继续做 microbench 优化容易偏离真实瓶颈。

不建议立刻做复杂 HBM 动态规划：

动态规划需要准确的 tensor lifecycle、copy bandwidth、compute overlap、HBM capacity 和多 rank 并发模型。当前缺的是 KUPL overlap 证据和 Nova 16p 分段数据，因此先做静态 HBM slot 和 PrefetchEngine 接口更稳。

不建议把 MPI 写进模型核心：

MPI 是 runtime concern，不是 model concern。`FuxiNovaModel` 只需要知道自己的 local context，不应该直接散落 `MPI_Comm_rank` 或 `MPI_Barrier`。

不建议把 debug dump 混进 production hot path：

Stage10-C 证明 dump 很有价值，但生产代码应把 dump 作为 wrapper/validator 功能。否则模型代码会再次变成 bench-style 大文件。

## 十一、下一步最具体的执行建议

1. 新建 production skeleton：`include/fuxi_nova/model.h`、`src/model/fuxi_nova_model.cpp`、`src/app/fuxi_nova_main.cpp`。
2. 把 Stage10-C 中的 DIDA-direct input、30-block chain、deconv output 按 stage 函数搬出 bench，但先不重写内部算法。
3. 保持 `decoder_full_flow_bench` 调用生产 model，并用 Stage10-C 原逻辑做对拍。
4. 加 `RuntimeContext`、`MemoryPlan`、`Profiler`，把计时代码从 bench 内部迁到 runtime profiler。
5. 等 1p production 与 Stage10-C 对齐后，再做 MPI runtime 和 `scripts/run_mpi.sh`。
6. 拿到 Nova 16p baseline 后，再决定 HBM 静态策略和 KUPL prefetch 是否进入主线。

如果只选一个短期优化点，建议先做 FFN production profiling + HBM/static alias，而不是 attention。理由是 Stage10-C 已经显示 attention 不再是 Nova 相对 FuxiCpp Stage17 的最大差距，FFN 才是。
