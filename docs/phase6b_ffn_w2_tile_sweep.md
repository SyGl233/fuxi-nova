# Phase 6B：FFN W2 行分块诊断

## 目标

Phase 6A 之后，`sve_fexpa` 已经把 FFN gate 从约 `169ms/block` 压到约 `17ms/block`，继续优化 SiLU 本身的收益有限。新的主要 FFN 热点转移到 W2 GEMM：

```text
W1:   [80000, 1536] x [1536, 4096]
W3:   [80000, 1536] x [1536, 4096]
gate: silu(W1) * W3
W2:   [80000, 4096] x [4096, 1536]
```

Phase 6B 的第一步不改变数学路径，只研究 row blocking：

- `FUXI_NOVA_FFN_TILE_ROWS`：控制 W1/W3/gate/W2 的外层 tile 行数，也是每线程 FFN tile scratch 的大小。
- `FUXI_NOVA_FFN_W2_TILE_ROWS`：新增参数，只在 tiled FFN 的非 gate-pack 路径生效；`0` 表示 W2 继续使用 `FFN_TILE_ROWS`，非零时表示 gate 之后把 W2 GEMM 再按更小 row tile 切分。

这个参数用于回答一个具体问题：W2 慢是因为 tile 太大导致活跃集不友好，还是因为更小 tile 带来的额外 pack/kernel 调用开销更大。

## 实现口径

默认行为不变：

```text
FUXI_NOVA_FFN_W2_TILE_ROWS=0
```

此时 W2 仍然一次处理当前 FFN tile 的全部行。

显式设置：

```text
FUXI_NOVA_FFN_TILE_ROWS=512
FUXI_NOVA_FFN_W2_TILE_ROWS=128
```

含义是：

```text
1. 每个线程取 512 行 X。
2. 对这 512 行执行 W1 GEMM。
3. 对这 512 行执行 W3 GEMM。
4. 对这 512 行执行 SVE FEXPA gate。
5. W2 不再一次吃 512 行，而是拆成 4 次 128 行 GEMM。
```

`FFN_W2_TILE_ROWS` 必须满足：

```text
0 或者 m_block 的整数倍
>= m_block
<= FFN_TILE_ROWS
```

当前 SVE gate 实现仍然要求：

```text
FUXI_NOVA_FFN_GATE_PACK=0
FUXI_NOVA_FFN_GATE_IMPL=sve_fexpa
```

## 运行方式

推荐先跑 8p：

```bash
FUXI_NOVA_PHASE6B_LOG_DIR=../logs_nova/phase6-b \
FUXI_NOVA_NUMA_LIST=8-15 \
./scripts/run_phase6b_ffn_w2_tile_sweep.sh
```

默认会跑两组 sweep：

```text
tile256-w2same-8p.log
tile384-w2same-8p.log
tile512-w2same-8p.log
tile768-w2same-8p.log
tile1024-w2same-8p.log
tile512-w264-8p.log
tile512-w2128-8p.log
tile512-w2256-8p.log
tile512-w2512-8p.log
```

如果只想跑 W2-only sweep：

```bash
FUXI_NOVA_PHASE6B_RUN_TILE_SWEEP=0 \
FUXI_NOVA_PHASE6B_BASE_TILE_ROWS=512 \
FUXI_NOVA_PHASE6B_W2_TILE_ROWS="64 128 256 512" \
./scripts/run_phase6b_ffn_w2_tile_sweep.sh
```

如果想做 1p correctness：

```bash
FUXI_NOVA_PHASE6B_RUN_8P=0 \
FUXI_NOVA_PHASE6B_RUN_1P=1 \
FUXI_NOVA_CPU_BIND=304-339 \
./scripts/run_phase6b_ffn_w2_tile_sweep.sh
```

## 图表

拉取日志后，在本地生成图表：

```bash
python3 scripts/plot_perf_charts.py --logs-root ../logs_nova --output-dir docs/figures
```

新增图表：

```text
docs/figures/phase6b_ffn_tile_rows_8p.svg
docs/figures/phase6b_ffn_w2_tile_rows_8p.svg
```

## 判断口径

优先看：

```text
one_step_wall_avg_ms rank_avg/rank_max
ffn_timing_summary ffn_avg_ms
ffn_timing_summary ffn_w2_avg_ms
ffn_timing_summary ffn_w2_component_share
```

解释方式：

- 如果更小的 `FFN_W2_TILE_ROWS` 降低 `ffn_w2_avg_ms` 且 wall 同步下降，说明 W2 的 row tile 过大，后续可以把 W2 row blocking 固化。
- 如果 `ffn_w2_avg_ms` 下降但 wall 不降，说明额外 kernel/pack 调用或 rank spread 抵消收益。
- 如果 `ffn_w2_avg_ms` 上升，说明当前 W2 更偏好大 row tile，下一步不应继续做 W2 row blocking，而应看 K-blocking 或权重预取。
- 如果 tile sweep 中 `FFN_TILE_ROWS=512` 仍然接近最优，可以继续保留当前默认值；如果 `384/768/1024` 明显更好，再考虑调整默认。
