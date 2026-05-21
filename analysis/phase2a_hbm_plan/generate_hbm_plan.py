#!/usr/bin/env python3
"""Generate Phase2A HBM workspace allocation plan artifacts."""

from __future__ import annotations

import csv
import html
from pathlib import Path


ROOT = Path(__file__).resolve().parent
README_PATH = ROOT / "README.md"
SVG_PATH = ROOT / "phase2a_hbm_workspace_plan.svg"
WORKSPACE_CSV_PATH = ROOT / "phase2a_workspace_sizes.csv"
SLOTS_CSV_PATH = ROOT / "hbm_slots.csv"

MIB = 1024**2
GIB = 1024**3

TOKENS = 80_000
HIDDEN = 1536
FFN_HIDDEN = 4096
HEADS = 24
HEAD_DIM = 64
WINDOWS = 128
PADDED = 640
IMAGE_H = 1801
IMAGE_W = 3600
INPUT_CHANNELS = 85
CONST_CHANNELS = 6
PATCH = 9
DECONV_KERNEL = 12
UPPER_SELECTED = 65
LOWER_SELECTED = 5
THREADS = 36
M_BLOCK = 64
FFN_TILE_ROWS = 512
HBM_BUDGET_MIB = 4096.0

PATCH_K = (INPUT_CHANNELS * PATCH * PATCH + 1) & ~1
CONST_K = CONST_CHANNELS * PATCH * PATCH


def bf16(elements: int) -> int:
    return elements * 2


def f32(elements: int) -> int:
    return elements * 4


def mib(bytes_: int) -> float:
    return bytes_ / MIB


def fmt_mib(value: float | int) -> str:
    if isinstance(value, int):
        value = mib(value)
    if value >= 1024.0:
        return f"{value:.1f} MiB / {value / 1024.0:.2f} GiB"
    return f"{value:.1f} MiB"


def hidden_bytes() -> int:
    return bf16(TOKENS * HIDDEN)


def packed_bytes() -> int:
    return bf16(WINDOWS * HEADS * PADDED * HEAD_DIM)


def row(name: str, shape: str, dtype: str, bytes_: int, group: str, hbm: str, note: str) -> dict[str, object]:
    return {
        "name": name,
        "shape": shape,
        "dtype": dtype,
        "bytes": bytes_,
        "mib": mib(bytes_),
        "group": group,
        "hbm_plan": hbm,
        "note": note,
    }


def workspace_rows() -> list[dict[str, object]]:
    h = hidden_bytes()
    p = packed_bytes()
    ffn_tile = bf16(THREADS * FFN_TILE_ROWS * FFN_HIDDEN)
    rows: list[dict[str, object]] = [
        row("patch_im2col", f"[80000,{PATCH_K}]", "bf16", bf16(TOKENS * PATCH_K), "embed", "slot_L0", "conv/patch GEMM 前后最热大输入，patch 后释放"),
        row("const_im2col", f"[80000,{CONST_K}]", "bf16", bf16(TOKENS * CONST_K), "embed", "slot_SCRATCH_tail", "较小，可放 HBM，和 attention scratch 生命周期不重叠"),
        row("patch_gemm", "[80000,1536]", "bf16", h, "embed", "slot_H0", "patch GEMM 输出，bias/LN 后释放"),
        row("patch_middle", "[80000,1536]", "bf16", h, "embed", "slot_H1", "patch bias 输出，LN 后释放"),
        row("h0", "[80000,1536]", "bf16", h, "embed", "DDR_or_optional_HBM", "final AdaLN 残差需要保留到末尾，访问频度低，默认 DDR"),
        row("const_gemm", "[80000,1536]", "bf16", h, "embed", "slot_H0", "const GEMM 输出，可复用 patch_gemm slot"),
        row("const_middle", "[80000,1536]", "bf16", h, "embed", "slot_H1", "const bias 输出，可复用 patch_middle slot"),
        row("const_embed", "[80000,1536]", "bf16", h, "embed", "slot_H0", "加到 h0 后释放"),
        row("h_start", "[80000,1536]", "bf16", h, "embed", "slot_H1", "token_to_window 后释放"),
        row("block_hidden", "[80000,1536]", "bf16", h, "block", "slot_STATE", "30 blocks 主状态，最适合 HBM 常驻"),
        row("norm1_out", "[80000,1536]", "bf16", h, "attention", "slot_H0", "Attention 输入，shift/attention 后释放"),
        row("shifted_attn_input", "[80000,1536]", "bf16", h, "attention", "slot_H1", "奇数 block shift 输入，attention 后释放"),
        row("fused_qkv", "[80000,4608]", "bf16", bf16(TOKENS * HIDDEN * 3), "attention", "slot_L0", "QKV projection 输出，RoPE+pack 后释放"),
        row("packed_q", "[128,24,640,64]", "bf16", p, "attention", "slot_L1", "attention core 输入"),
        row("packed_k", "[128,24,640,64]", "bf16", p, "attention", "slot_L1", "attention core 输入"),
        row("packed_v", "[128,24,640,64]", "bf16", p, "attention", "slot_L1", "attention core 输入"),
        row("attn_packed_output", "[128,24,640,64]", "bf16", p, "attention", "slot_L0_tail", "fused_qkv 释放后复用 L0 的一部分"),
        row("wo_input", "[80000,1536]", "bf16", h, "attention", "slot_H0", "O layout 后 WO 输入"),
        row("attn_windows_output", "[80000,1536]", "bf16", h, "attention", "slot_H1", "WO projection 输出"),
        row("attn_canonical_output", "[80000,1536]", "bf16", h, "attention", "slot_H1", "奇数 block unshift 输出"),
        row("after_attn", "[80000,1536]", "bf16", h, "attention", "slot_H2", "residual1 后，FFN residual2 前需要保留"),
        row("norm2_out", "[80000,1536]", "bf16", h, "ffn", "slot_H0", "FFN 输入"),
        row("ffn_tile_w1_gate", "[36,512,4096]", "bf16", ffn_tile, "ffn", "slot_L1", "Phase2A tile buffer，可复用 packed QKV slot"),
        row("ffn_tile_w3_out", "[36,512,4096]", "bf16", ffn_tile, "ffn", "slot_L1", "这里 CSV 按逻辑列出，实际 L1 内两段合计 288 MiB"),
        row("ffn_output", "[80000,1536]", "bf16", h, "ffn", "slot_H1", "W2 输出，residual2 后释放"),
        row("final_block_token_major", "[80000,1536]", "bf16", h, "final", "slot_H0", "window_to_token 临时"),
        row("final_h", "[80000,1536]", "bf16", h, "final", "slot_STATE_or_H1", "final AdaLN 输出，deconv 输入"),
        row("upper_deconv_gemm", "[80000,65*144]", "bf16", bf16(TOKENS * UPPER_SELECTED * DECONV_KERNEL * DECONV_KERNEL), "deconv", "slot_L0", "当前未 tiled deconv 时可复用 L0"),
        row("lower_deconv_gemm", "[80000,5*144]", "bf16", bf16(TOKENS * LOWER_SELECTED * DECONV_KERNEL * DECONV_KERNEL), "deconv", "slot_L1_or_H0", "较小，可复用 L1/H0"),
        row("ProjectionScratch", "[36,64,6886]", "bf16", bf16(THREADS * M_BLOCK * max(PATCH_K, FFN_HIDDEN)), "scratch", "slot_SCRATCH", "SME A packing scratch"),
        row("RopeScratch", "[36,24,32,64]*3", "bf16", bf16(THREADS * HEADS * 32 * HEAD_DIM * 3), "scratch", "slot_SCRATCH", "RoPE tile scratch"),
        row("AttentionScratch", "[36]*(Q/K/V/S/P tile)", "mixed", int(95.71 * MIB), "scratch", "slot_SCRATCH", "attention per-thread S/P tile scratch"),
    ]
    return rows


def slot_rows() -> list[dict[str, object]]:
    slots = [
        ("slot_L0", 1536.0, "patch_im2col -> fused_qkv/O_packed -> upper_deconv_gemm", "最大复用槽；覆盖 patch、attention、deconv 三段互斥生命周期"),
        ("slot_L1", 768.0, "packed Q/K/V -> Phase2A FFN tile -> lower_deconv_gemm", "attention 与 FFN 不重叠；QKV 需要 720 MiB，FFN tile512 需要 288 MiB"),
        ("slot_H0", 256.0, "patch_gemm/const_gemm/norm1/wo_input/norm2/final_token", "hidden 临时槽 1"),
        ("slot_H1", 256.0, "patch_middle/h_start/shifted/attention_branch/ffn_output", "hidden 临时槽 2"),
        ("slot_H2", 256.0, "after_attention/final_h", "hidden 临时槽 3"),
        ("slot_STATE", 256.0, "block_hidden", "30 block 主状态 HBM 常驻"),
        ("slot_SCRATCH", 192.0, "ProjectionScratch + RopeScratch + AttentionScratch", "当前约 136 MiB，留出余量"),
        ("guard", HBM_BUDGET_MIB - (1536 + 768 + 256 * 4 + 192), "allocator/page/调试余量", "不主动分配，避免逼近 4 GiB"),
    ]
    return [
        {"slot": name, "mib": size, "purpose": purpose, "note": note}
        for name, size, purpose, note in slots
    ]


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def text(x: float, y: float, s: str, cls: str = "body", anchor: str = "start") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}">{esc(s)}</text>'


def rect(x: float, y: float, w: float, h: float, fill: str, stroke: str, rx: float = 10) -> str:
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>'


def generate_svg() -> str:
    slots = slot_rows()
    colors = {
        "slot_L0": ("#fee2e2", "#dc2626"),
        "slot_L1": ("#ffedd5", "#ea580c"),
        "slot_H0": ("#dbeafe", "#2563eb"),
        "slot_H1": ("#dbeafe", "#2563eb"),
        "slot_H2": ("#dbeafe", "#2563eb"),
        "slot_STATE": ("#dcfce7", "#16a34a"),
        "slot_SCRATCH": ("#f1f5f9", "#64748b"),
        "guard": ("#f8fafc", "#94a3b8"),
    }
    out: list[str] = []
    out.append('<svg xmlns="http://www.w3.org/2000/svg" width="1780" height="1380" viewBox="0 0 1780 1380">')
    out.append(
        """<defs>
  <style>
    text { font-family: "PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", sans-serif; fill: #0f172a; }
    .title { font-size: 34px; font-weight: 800; }
    .subtitle { font-size: 16px; fill: #475569; }
    .section { font-size: 23px; font-weight: 800; }
    .body { font-size: 14px; fill: #334155; }
    .small { font-size: 12px; fill: #64748b; }
    .slot-name { font-size: 15px; font-weight: 800; }
    .slot-text { font-size: 13px; fill: #334155; }
    .phase { font-size: 15px; font-weight: 800; fill: #0f172a; }
    .phase-note { font-size: 13px; fill: #475569; }
    .arrow { stroke: #64748b; stroke-width: 2.2; marker-end: url(#arrowhead); fill: none; }
  </style>
  <marker id="arrowhead" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto">
    <path d="M0,0 L10,4 L0,8 Z" fill="#64748b"/>
  </marker>
</defs>"""
    )
    out.append('<rect width="1780" height="1380" fill="#ffffff"/>')
    out.append(text(40, 52, "Phase2A HBM Workspace 分配方案", "title"))
    out.append(text(40, 84, "设计目标：单 NUMA 4 GiB HBM 内，通过静态 arena + 生命周期 alias，覆盖 patch / attention / FFN / deconv 的热点中间张量。", "subtitle"))
    out.append(text(40, 112, "注意：这不是把当前每个 std::vector 独立搬到 HBM；当前逻辑 workspace 仍约 8.76 GiB，必须做 slot 复用。", "subtitle"))

    # Slot stack.
    out.append(text(40, 165, "HBM 静态槽位", "section"))
    x0, y0 = 60, 195
    bar_w_total = 980
    for i, slot in enumerate(slots):
        name = str(slot["slot"])
        size = float(slot["mib"])
        fill, stroke = colors[name]
        w = bar_w_total * size / HBM_BUDGET_MIB
        y = y0 + i * 62
        out.append(text(x0, y + 21, name, "slot-name"))
        out.append(rect(x0 + 135, y, w, 30, fill, stroke, 7))
        out.append(text(x0 + 145, y + 21, f"{size:.0f} MiB", "slot-text"))
        out.append(text(x0 + 135 + max(w, 70) + 20, y + 20, str(slot["purpose"]), "slot-text"))
        out.append(text(x0 + 135 + max(w, 70) + 20, y + 40, str(slot["note"]), "small"))

    total_slots = sum(float(s["mib"]) for s in slots if s["slot"] != "guard")
    out.append(rect(40, 735, 1660, 88, "#f8fafc", "#cbd5e1", 18))
    out.append(text(65, 770, f"主动 HBM 分配合计 {total_slots:.0f} MiB / {total_slots / 1024.0:.2f} GiB，保留 {HBM_BUDGET_MIB - total_slots:.0f} MiB guard。", "section"))
    out.append(text(65, 800, "这个 guard 用来吸收 arena 对齐、页粒度、临时诊断 buffer 和未来 HBM allocator metadata，避免逼近 4 GiB 后出现不可控失败。", "body"))

    # Timeline phases.
    out.append(text(40, 875, "生命周期复用流程", "section"))
    phases = [
        ("Patch/Const", "L0=patch_im2col; H0/H1=patch/const hidden 临时; STATE=block_hidden", "#e0f2fe", "#0284c7"),
        ("30x Attention", "L0=fused_qkv 后复用为 O_packed; L1=packed Q/K/V; H0/H1/H2=hidden 临时", "#dbeafe", "#2563eb"),
        ("30x FFN", "L1=Phase2A w1/w3 tile; H0=norm2_out; H1=ffn_output; STATE 写回", "#ffedd5", "#ea580c"),
        ("Final/Deconv", "H0=final token; H2=final_h; L0=upper_deconv_gemm; L1=lower_deconv_gemm", "#fee2e2", "#dc2626"),
    ]
    px, py, pw, ph = 60, 910, 380, 145
    for i, (name, note, fill, stroke) in enumerate(phases):
        x = px + i * 420
        out.append(rect(x, py, pw, ph, fill, stroke, 18))
        out.append(text(x + 22, py + 36, name, "phase"))
        # split manually for readability
        words = note.split("; ")
        yy = py + 70
        for line in words:
            out.append(text(x + 22, yy, line, "phase-note"))
            yy += 24
        if i < len(phases) - 1:
            out.append(f'<path d="M{x + pw + 10} {py + 72} L{x + pw + 38} {py + 72}" class="arrow"/>')

    out.append(rect(40, 1100, 1660, 210, "#fff7ed", "#fb923c", 18))
    out.append(text(65, 1138, "实现建议", "section"))
    impl = [
        "1. 新增 WorkspaceArena：按 HBM/DDR tier 建立少量大 slot，按阶段绑定到现有 WorkspaceView 指针。",
        "2. 先做 HBM arena，不立即改算子语义；只要保证被 alias 的 tensor 生命周期不重叠，正确性风险可控。",
        "3. 第一版不要把 h0、weights、dida_input/dida_output 放 HBM；它们容量大或访问频度低，会挤占热点 workspace。",
        "4. 若不做 arena alias，而只是把现有 vector 按 tag 放 HBM，Phase2A 后仍有约 8.76 GiB workspace，无法塞进 4 GiB HBM。",
        "5. 后续再做 deconv tiled 后，slot_L0 可以从 1536 MiB 降到约 1024 MiB，给更多 hidden 常驻或权重预取留空间。",
    ]
    yy = 1172
    for line in impl:
        out.append(text(75, yy, line, "body"))
        yy += 28

    out.append("</svg>")
    return "\n".join(out) + "\n"


def write_csvs(rows: list[dict[str, object]]) -> None:
    with WORKSPACE_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, ["name", "shape", "dtype", "bytes", "mib", "group", "hbm_plan", "note"])
        writer.writeheader()
        for item in rows:
            out = dict(item)
            out["mib"] = f"{float(item['mib']):.6f}"
            writer.writerow(out)
    with SLOTS_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, ["slot", "mib", "purpose", "note"])
        writer.writeheader()
        for item in slot_rows():
            out = dict(item)
            out["mib"] = f"{float(item['mib']):.3f}"
            writer.writerow(out)


def write_readme(rows: list[dict[str, object]]) -> None:
    phase2a_workspace_mib = 8968.9
    readme = f"""# Phase2A HBM Workspace 分配方案

本目录记录 Phase2A 之后的 HBM workspace 方案。

文件：

- `phase2a_hbm_workspace_plan.svg`
- `phase2a_workspace_sizes.csv`
- `hbm_slots.csv`
- `generate_hbm_plan.py`

## 当前尺寸判断

Phase2A 之后，默认 `threads=36, ffn_tile_rows=512` 时，`OneStepWorkspace` 的逻辑 tensor 合计约 `{phase2a_workspace_mib:.1f} MiB / {phase2a_workspace_mib / 1024.0:.2f} GiB`。

这个数值比 Phase1-B 的 9.70 GiB 低约 962 MiB，原因是 `w1_gate + w3_out` 从完整 `[80000,4096] * 2 = 1250.0 MiB` 变成 `36 * 512 * 4096 * 2 * 2 = 288.0 MiB`。

单 NUMA HBM 只有 4 GiB，因此 Phase2A 后仍然不能把所有逻辑 workspace 独立放入 HBM。必须使用静态 arena + 生命周期 alias。

## 推荐 HBM 静态槽位

```text
slot_L0      1536 MiB  patch_im2col -> fused_qkv/O_packed -> upper_deconv_gemm
slot_L1       768 MiB  packed Q/K/V -> Phase2A FFN tile -> lower_deconv_gemm
slot_H0       256 MiB  hidden 临时槽 1
slot_H1       256 MiB  hidden 临时槽 2
slot_H2       256 MiB  hidden 临时槽 3
slot_STATE    256 MiB  block_hidden，30 blocks HBM 常驻
slot_SCRATCH  192 MiB  Projection/RoPE/Attention scratch
guard         576 MiB  对齐、页粒度、未来 metadata 和调试余量
```

主动分配合计 3520 MiB，预留 576 MiB guard。

## 关键决策

- `patch_im2col` 可以放 HBM，但不能作为独立常驻 vector；patch 结束后应释放/alias 到 Attention 和 deconv 的大槽。
- `block_hidden` 建议 HBM 常驻，因为它贯穿 30 个 block 且每层都读写。
- `h0` 默认不放 HBM。它从 patch 后保留到 final AdaLN，但中间 30 个 block 不访问，放 HBM 会长期占用 234 MiB 热容量。
- `fused_qkv`、packed Q/K/V、Phase2A FFN tile 是 block 内最重要的 HBM 对象，但 Attention 和 FFN 生命周期不重叠，应复用同一批大槽。
- `upper_deconv_gemm` 当前完整物化 1.39 GiB，可以复用 `slot_L0`。后续如果做 deconv tiled，`slot_L0` 可进一步缩小。

## 关于“精确统计”

当前 CSV/图表对 `OneStepWorkspace` 中具名 tensor 的逻辑元素数是精确的：shape、dtype、元素数都来自当前代码常量和构造函数。

但它不是完整进程 RSS 统计，也不是运行时 allocator 实测值。未包含：

- `std::vector::capacity()` 可能大于 `size()` 的实现细节。
- malloc/posix_memalign/libnuma 的 metadata、页对齐、透明大页或 NUMA page policy 影响。
- 外部运行输入输出：`dida_input` 和 `dida_output` 各约 1.69 GiB，`forcing` 约 49.5 MiB。
- `OneStepAssets`：权重、packed weights、const input、mean/std、channel mask、RoPE cos/sin、mask 等。
- 初始化阶段的短生命周期峰值，例如 raw weight 读入后再 pack 的临时副本。
- MPI runtime、线程栈、动态库、文件缓存、最终 reference check 读入的 Stage10-C dump。

因此，当前统计适合做 workspace 设计和 HBM slot plan；若要精确到运行时内存占用，需要新增 `WorkspaceAccounting`，打印每个 vector 的 `size/capacity/bytes/tier/numa_node`，再结合 `/proc/self/status` 的 VmRSS/VmHWM。
"""
    README_PATH.write_text(readme, encoding="utf-8")


def main() -> None:
    rows = workspace_rows()
    write_csvs(rows)
    write_readme(rows)
    SVG_PATH.write_text(generate_svg(), encoding="utf-8")


if __name__ == "__main__":
    main()
