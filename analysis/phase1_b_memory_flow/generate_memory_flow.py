#!/usr/bin/env python3
"""Generate Phase1-B one-step materialized tensor memory-flow artifacts."""

from __future__ import annotations

import csv
import html
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SVG_PATH = ROOT / "current_one_step_materialized_tensors.svg"
CSV_PATH = ROOT / "workspace_sizes.csv"
README_PATH = ROOT / "README.md"

MIB = 1024**2
GIB = 1024**3

TOKENS = 80_000
HIDDEN = 1536
FFN_HIDDEN = 4096
HEADS = 24
HEAD_DIM = 64
WINDOWS = 128
WINDOW_TOKENS_PADDED = 640
IMAGE_H = 1801
IMAGE_W = 3600
INPUT_CHANNELS = 85
DIDA_CHANNELS = 70
CONST_CHANNELS = 6
PATCH = 9
DECONV_KERNEL = 12
UPPER_SELECTED = 65
LOWER_SELECTED = 5
THREADS = 36
M_BLOCK = 64

PATCH_K = (INPUT_CHANNELS * PATCH * PATCH + 1) & ~1
CONST_K = CONST_CHANNELS * PATCH * PATCH


def bf16_bytes(elements: int) -> int:
    return elements * 2


def f32_bytes(elements: int) -> int:
    return elements * 4


def mib(value: int) -> float:
    return value / MIB


def gib(value: int) -> float:
    return value / GIB


def fmt_mib(value: int) -> str:
    value_mib = mib(value)
    if value_mib >= 1024:
        return f"{value_mib:.1f} MiB / {gib(value):.2f} GiB"
    return f"{value_mib:.1f} MiB"


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def hidden_bytes() -> int:
    return bf16_bytes(TOKENS * HIDDEN)


def attention_packed_bytes() -> int:
    return bf16_bytes(WINDOWS * HEADS * WINDOW_TOKENS_PADDED * HEAD_DIM)


def row(name: str, shape: str, dtype: str, bytes_: int, group: str, note: str) -> dict[str, object]:
    return {
        "name": name,
        "shape": shape,
        "dtype": dtype,
        "bytes": bytes_,
        "mib": mib(bytes_),
        "gib": gib(bytes_),
        "group": group,
        "note": note,
    }


def rows() -> list[dict[str, object]]:
    h = hidden_bytes()
    packed = attention_packed_bytes()
    out: list[dict[str, object]] = []

    out.extend(
        [
            row("dida_input", "[70,1801,3600]", "f32", f32_bytes(DIDA_CHANNELS * IMAGE_H * IMAGE_W), "external", "运行输入，不属于 OneStepWorkspace"),
            row("forcing", "[2,1801,3600]", "f32", f32_bytes(2 * IMAGE_H * IMAGE_W), "external", "运行输入/状态，不属于 OneStepWorkspace"),
            row("dida_output", "[70,1801,3600]", "f32", f32_bytes(DIDA_CHANNELS * IMAGE_H * IMAGE_W), "external", "运行输出，不属于 OneStepWorkspace"),
            row("const_input", "[6,1801,3600]", "f32", f32_bytes(CONST_CHANNELS * IMAGE_H * IMAGE_W), "asset", "静态资产，当前随权重加载"),
        ]
    )

    out.extend(
        [
            row("patch_im2col", f"[80000,{PATCH_K}]", "bf16", bf16_bytes(TOKENS * PATCH_K), "embed", "DIDA85 patch im2col，当前完整物化"),
            row("const_im2col", f"[80000,{CONST_K}]", "bf16", bf16_bytes(TOKENS * CONST_K), "embed", "const patch im2col，当前完整物化"),
            row("patch_gemm", "[80000,1536]", "bf16", h, "embed", "patch projection GEMM 输出"),
            row("patch_middle", "[80000,1536]", "bf16", h, "embed", "patch bias/LN 中间"),
            row("h0", "[80000,1536]", "bf16", h, "embed", "最终 AdaLN 残差需要保留到末尾"),
            row("const_gemm", "[80000,1536]", "bf16", h, "embed", "const projection GEMM 输出"),
            row("const_middle", "[80000,1536]", "bf16", h, "embed", "const bias/LN 中间"),
            row("const_embed", "[80000,1536]", "bf16", h, "embed", "加到 h0 后死亡"),
            row("h_start", "[80000,1536]", "bf16", h, "embed", "TokenMajor -> WindowMajor 前临时"),
            row("block_hidden", "[80000,1536]", "bf16", h, "block_state", "30 block 原地更新的主状态"),
        ]
    )

    out.extend(
        [
            row("norm1_out", "[80000,1536]", "bf16", h, "attention", "Attention 输入归一化输出"),
            row("shifted_attn_input", "[80000,1536]", "bf16", h, "attention", "奇数 block shift 后输入"),
            row("fused_qkv", "[80000,4608]", "bf16", bf16_bytes(TOKENS * HIDDEN * 3), "attention", "QKV projection 全量输出，优化优先级高"),
            row("packed_q", "[128,24,640,64]", "bf16", packed, "attention", "RoPE 后 packed Q"),
            row("packed_k", "[128,24,640,64]", "bf16", packed, "attention", "RoPE 后 packed K"),
            row("packed_v", "[128,24,640,64]", "bf16", packed, "attention", "packed V"),
            row("attn_packed_output", "[128,24,640,64]", "bf16", packed, "attention", "PV 输出，之后 layout 到 wo_input"),
            row("wo_input", "[80000,1536]", "bf16", h, "attention", "O layout 后的 WO 输入"),
            row("attn_windows_output", "[80000,1536]", "bf16", h, "attention", "WO projection 输出"),
            row("attn_canonical_output", "[80000,1536]", "bf16", h, "attention", "奇数 block unshift 后输出"),
            row("after_attn", "[80000,1536]", "bf16", h, "attention", "Attention 残差后状态"),
        ]
    )

    out.extend(
        [
            row("norm2_out", "[80000,1536]", "bf16", h, "ffn", "FFN 输入归一化输出"),
            row("w1_gate", "[80000,4096]", "bf16", bf16_bytes(TOKENS * FFN_HIDDEN), "ffn", "W1 输出，SiLU gate 原位写回"),
            row("w3_out", "[80000,4096]", "bf16", bf16_bytes(TOKENS * FFN_HIDDEN), "ffn", "W3 输出，与 w1_gate 同时常驻"),
            row("ffn_output", "[80000,1536]", "bf16", h, "ffn", "W2 输出，残差后写回 block_hidden"),
        ]
    )

    out.extend(
        [
            row("final_block_token_major", "[80000,1536]", "bf16", h, "final", "WindowMajor -> TokenMajor 后临时"),
            row("final_h", "[80000,1536]", "bf16", h, "final", "final AdaLN + h0 残差输出"),
            row("upper_deconv_gemm", "[80000,65*144]", "bf16", bf16_bytes(TOKENS * UPPER_SELECTED * DECONV_KERNEL * DECONV_KERNEL), "final", "upper deconv GEMM 全量输出，优化优先级高"),
            row("lower_deconv_gemm", "[80000,5*144]", "bf16", bf16_bytes(TOKENS * LOWER_SELECTED * DECONV_KERNEL * DECONV_KERNEL), "final", "lower selected deconv GEMM 输出"),
        ]
    )

    projection_scratch = bf16_bytes(THREADS * M_BLOCK * max(PATCH_K, FFN_HIDDEN))
    rope_scratch = bf16_bytes(THREADS * HEADS * 32 * HEAD_DIM * 3)
    attention_scratch = (
        THREADS
        * (
            4 * WINDOW_TOKENS_PADDED * HEAD_DIM * 2
            + 3 * WINDOW_TOKENS_PADDED * WINDOW_TOKENS_PADDED * 2
            + 625 * 4
        )
    )
    out.extend(
        [
            row("ProjectionScratch", f"[36,64,{max(PATCH_K, FFN_HIDDEN)}]", "bf16", projection_scratch, "scratch", "SME A packing scratch"),
            row("RopeScratch", "[36,24,32,64]*3", "bf16", rope_scratch, "scratch", "RoPE pack tile scratch"),
            row("AttentionScratch", "[36]*(Q/K/V/S/P tile)", "mixed", attention_scratch, "scratch", "每线程 S/P/Ppack 等 attention tile scratch"),
        ]
    )
    return out


def group_total(items: list[dict[str, object]], group: str) -> int:
    return sum(int(item["bytes"]) for item in items if item["group"] == group)


def workspace_total(items: list[dict[str, object]]) -> int:
    return sum(
        int(item["bytes"])
        for item in items
        if item["group"] not in {"external", "asset"}
    )


def bar(x: float, y: float, w: float, h: float, fill: str, stroke: str = "#334155", rx: float = 9) -> str:
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>'


def text(x: float, y: float, value: str, cls: str = "body", anchor: str = "start") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}">{esc(value)}</text>'


def wrap_text(value: str, width: int = 92) -> list[str]:
    """Wrap Chinese-heavy SVG text by character count with punctuation preference."""
    parts: list[str] = []
    current = value
    preferred = "，；。:：,; "
    while len(current) > width:
        cut = -1
        for i in range(width, max(width - 24, 0), -1):
            if current[i] in preferred:
                cut = i + 1
                break
        if cut <= 0:
            cut = width
        parts.append(current[:cut].strip())
        current = current[cut:].strip()
    if current:
        parts.append(current)
    return parts


def flow_card(x: int, y: int, w: int, title: str, lines: list[str], fill: str, stroke: str) -> list[str]:
    out = [bar(x, y, w, 150, fill, stroke, 18)]
    out.append(text(x + 18, y + 34, title, "card-title"))
    yy = y + 64
    for line in lines:
        out.append(text(x + 18, yy, line, "card-line"))
        yy += 24
    return out


def tensor_bar(x: int, y: int, name: str, shape: str, size: str, note: str, group: str, max_mib: float = 1536.0) -> list[str]:
    fills = {
        "embed": ("#e0f2fe", "#0284c7"),
        "block_state": ("#dcfce7", "#16a34a"),
        "attention": ("#dbeafe", "#2563eb"),
        "ffn": ("#ffedd5", "#ea580c"),
        "final": ("#fee2e2", "#dc2626"),
        "scratch": ("#f1f5f9", "#64748b"),
        "external": ("#f8fafc", "#64748b"),
        "asset": ("#f5f3ff", "#7c3aed"),
    }
    fill, stroke = fills[group]
    size_mib = float(size.split()[0])
    width = max(28.0, min(520.0, 520.0 * size_mib / max_mib))
    out = []
    out.append(text(x, y + 20, name, "tensor-name"))
    out.append(bar(x + 205, y, width, 28, fill, stroke, 7))
    out.append(text(x + 215, y + 20, size, "tensor-size"))
    out.append(text(x + 745, y + 20, shape, "tensor-shape"))
    out.append(text(x + 1040, y + 20, note, "tensor-note"))
    return out


def generate_svg(items: list[dict[str, object]]) -> str:
    total = workspace_total(items)
    embed_total = group_total(items, "embed") + group_total(items, "block_state")
    attn_total = group_total(items, "attention")
    ffn_total = group_total(items, "ffn")
    final_total = group_total(items, "final")
    scratch_total = group_total(items, "scratch")

    lines: list[str] = []
    lines.append('<svg xmlns="http://www.w3.org/2000/svg" width="1800" height="2700" viewBox="0 0 1800 2700">')
    lines.append(
        """<defs>
  <style>
    text { font-family: "PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", sans-serif; fill: #0f172a; }
    .title { font-size: 34px; font-weight: 800; }
    .subtitle { font-size: 17px; fill: #475569; }
    .section { font-size: 24px; font-weight: 800; }
    .body { font-size: 15px; fill: #334155; }
    .small { font-size: 13px; fill: #64748b; }
    .card-title { font-size: 19px; font-weight: 800; }
    .card-line { font-size: 14px; fill: #334155; }
    .tensor-name { font-size: 15px; font-weight: 700; }
    .tensor-size { font-size: 13px; font-weight: 800; fill: #0f172a; }
    .tensor-shape { font-size: 13px; fill: #475569; }
    .tensor-note { font-size: 13px; fill: #475569; }
    .legend { font-size: 13px; fill: #334155; }
    .arrow { stroke: #64748b; stroke-width: 2.5; marker-end: url(#arrowhead); fill: none; }
    .dash { stroke-dasharray: 8 6; }
  </style>
  <marker id="arrowhead" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto">
    <path d="M0,0 L10,4 L0,8 Z" fill="#64748b"/>
  </marker>
</defs>"""
    )
    lines.append('<rect width="1800" height="2140" fill="#ffffff"/>')
    lines.append(text(40, 52, "FuxiNova Phase1-B 当前 one-step 物化张量数据流", "title"))
    lines.append(text(40, 84, "目标：在做 HBM ablation 前，先看清当前生产路径到底物化了哪些大 buffer，以及哪些 buffer 不适合常驻 HBM。", "subtitle"))
    lines.append(text(40, 114, f"静态尺寸：tokens=80000, hidden=1536, ffn_hidden=4096, windows=128, padded_window_tokens=640, threads=36, m_block=64。OneStepWorkspace 合计约 {fmt_mib(total)}。", "subtitle"))

    # Legend.
    legend = [
        ("Embedding/Conv", "#e0f2fe", "#0284c7"),
        ("Block state", "#dcfce7", "#16a34a"),
        ("Attention", "#dbeafe", "#2563eb"),
        ("FFN", "#ffedd5", "#ea580c"),
        ("Final/Deconv", "#fee2e2", "#dc2626"),
        ("Scratch", "#f1f5f9", "#64748b"),
        ("External/Asset", "#f8fafc", "#64748b"),
    ]
    lx = 42
    for label, fill, stroke in legend:
        lines.append(bar(lx, 142, 18, 18, fill, stroke, 4))
        lines.append(text(lx + 26, 156, label, "legend"))
        lx += 185

    # Top cards.
    card_y = 190
    cards = [
        (
            40,
            "外部 I/O",
            [
                "dida_input f32: 1.69 GiB",
                "dida_output f32: 1.69 GiB",
                "forcing f32: 49.5 MiB",
                "不计入 OneStepWorkspace",
            ],
            "#f8fafc",
            "#64748b",
        ),
        (
            330,
            "Patch/Const Embed",
            [
                f"workspace: {fmt_mib(embed_total)}",
                f"patch_im2col: {fmt_mib(bf16_bytes(TOKENS * PATCH_K))}",
                "h0 需要保留到 final AdaLN",
                "im2col 是首个大内存候选",
            ],
            "#e0f2fe",
            "#0284c7",
        ),
        (
            620,
            "30x Swin Block",
            [
                f"block workspace: {fmt_mib(attn_total + ffn_total)}",
                f"Attention: {fmt_mib(attn_total)} + hidden 临时",
                f"FFN: {fmt_mib(ffn_total)}",
                "同一套 buffer 被 30 层复用",
            ],
            "#eef2ff",
            "#4f46e5",
        ),
        (
            910,
            "Final/Deconv",
            [
                f"workspace: {fmt_mib(final_total)}",
                f"upper_deconv_gemm: {fmt_mib(bf16_bytes(TOKENS * UPPER_SELECTED * DECONV_KERNEL * DECONV_KERNEL))}",
                "当前完整物化 GEMM 输出",
                "适合做 tiled scatter",
            ],
            "#fee2e2",
            "#dc2626",
        ),
        (
            1200,
            "Thread Scratch",
            [
                f"total: {fmt_mib(scratch_total)}",
                "Attention S/P 是 per-thread tile",
                "不是主要常驻内存瓶颈",
                "可放 HBM，但优先级较低",
            ],
            "#f1f5f9",
            "#64748b",
        ),
        (
            1490,
            "HBM 判断",
            [
                "单 NUMA HBM: 4 GiB",
                f"当前 workspace: {gib(total):.2f} GiB",
                "不能整体搬迁",
                "必须先做复用/分块",
            ],
            "#fef3c7",
            "#d97706",
        ),
    ]
    for x, title, card_lines, fill, stroke in cards:
        lines.extend(flow_card(x, card_y, 260, title, card_lines, fill, stroke))
    for x in [300, 590, 880, 1170, 1460]:
        lines.append(f'<path d="M{x} {card_y + 75} L{x + 26} {card_y + 75}" class="arrow"/>')

    # Current vs HBM note.
    y = 385
    lines.append(bar(40, y, 1720, 100, "#f8fafc", "#cbd5e1", 18))
    lines.append(text(65, y + 34, "当前内存结论", "section"))
    lines.append(text(65, y + 64, "OneStepWorkspace 目前是“按逻辑 tensor 常驻分配”，不是 lifetime alias 的静态内存池；这会让 HBM 选择变得困难，因为很多不同时期使用的 buffer 同时占用地址空间。", "body"))
    lines.append(text(65, y + 88, "因此在 HBM 前先做 Attention/FFN/deconv 中间内存优化是合理的，目标不是只省容量，也是在减少 DDR/HBM 带宽压力和页迁移风险。", "body"))

    # Detailed bars.
    y = 535
    lines.append(text(40, y, "物化张量明细：按当前 OneStepWorkspace 成员分组", "section"))
    lines.append(text(245, y + 38, "内存条长度按 1536 MiB 归一化；红/橙色的大条是优先优化对象。", "small"))
    y += 65

    sections = [
        ("Embedding / 入口阶段", ["patch_im2col", "const_im2col", "patch_gemm", "patch_middle", "h0", "const_gemm", "const_middle", "const_embed", "h_start", "block_hidden"]),
        ("Attention 每层复用 workspace", ["norm1_out", "shifted_attn_input", "fused_qkv", "packed_q", "packed_k", "packed_v", "attn_packed_output", "wo_input", "attn_windows_output", "attn_canonical_output", "after_attn"]),
        ("FFN 每层复用 workspace", ["norm2_out", "w1_gate", "w3_out", "ffn_output"]),
        ("Final / Deconv", ["final_block_token_major", "final_h", "upper_deconv_gemm", "lower_deconv_gemm"]),
        ("Per-thread Scratch", ["ProjectionScratch", "RopeScratch", "AttentionScratch"]),
    ]
    by_name = {str(item["name"]): item for item in items}
    for title, names in sections:
        lines.append(text(40, y + 6, title, "section"))
        y += 30
        for name in names:
            item = by_name[name]
            note = str(item["note"])
            size = f"{mib(int(item['bytes'])):.1f} MiB"
            if mib(int(item["bytes"])) >= 1024:
                size = f"{mib(int(item['bytes'])):.1f} MiB"
            lines.extend(
                tensor_bar(
                    65,
                    y,
                    name,
                    str(item["shape"]),
                    size,
                    note,
                    str(item["group"]),
                )
            )
            y += 38
        y += 24

    # Optimization plan.
    y += 5
    lines.append(bar(40, y, 1720, 370, "#fff7ed", "#fb923c", 18))
    lines.append(text(65, y + 38, "建议的中间内存优化优先级", "section"))
    bullets = [
        "P0 FFN 分块/融合：避免同时完整物化 w1_gate 与 w3_out 两个 [80000,4096]，把 W1/W3/gate/W2 改成按 token block 或 channel block 流式执行。直接节省约 1.25 GiB 常驻 workspace，并减少 FFN DDR 带宽。",
        "P1 Attention QKV 直出 packed layout：避免 fused_qkv [80000,4608] 全量常驻，Q/K/V projection 后按 window/head/tile 直接 RoPE+pack；进一步合并 O layout 与 WO 的 A packing，减少 packed O/wo_input 的中间搬运。",
        "P2 Deconv tiled GEMM + scatter：upper_deconv_gemm 当前约 1.39 GiB，是 full-flow 尾部最大单 buffer。按 token row block 或 channel block 做 GEMM 后立即 scatter，可以把该 buffer 降到几十 MiB 量级。",
        "P3 Lifetime-based static workspace pool：patch_im2col、Attention workspace、FFN workspace、deconv_gemm 生命周期不重叠，不应各自常驻独立 vector；HBM 版本应在静态 memory plan 中 alias 这些 slot。",
        "P4 HBM ablation 顺序：先在 DDR 中完成 P0/P2 或静态复用，再把 block_hidden、Attention/FFN hot tiles、deconv tile buffer 放入 HBM；避免把 9.70 GiB 逻辑 workspace 直接映射到 4 GiB HBM。",
    ]
    yy = y + 72
    for bullet in bullets:
        for wrapped in wrap_text(bullet, 92):
            lines.append(text(75, yy, wrapped, "body"))
            yy += 25
        yy += 9

    # Footer.
    y += 420
    lines.append(bar(40, y, 1720, 96, "#f8fafc", "#cbd5e1", 18))
    lines.append(text(65, y + 34, "对应代码路径", "section"))
    lines.append(text(65, y + 64, "src/app/fuxi_nova_one_step.cpp: OneStepWorkspace 分配；src/model/sme_model.cpp: run_decoder_one_step_dida_direct 与 run_swin_block_window_major 执行流。", "body"))
    lines.append(text(65, y + 88, "v33 baseline 参考：1p one_step_wall≈45.66s；12p rank_avg≈76.42s, rank_max≈101.81s，慢 rank 主要在后段 Attention 长尾。", "body"))

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def write_csv(items: list[dict[str, object]]) -> None:
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["name", "shape", "dtype", "bytes", "mib", "gib", "group", "note"],
        )
        writer.writeheader()
        for item in items:
            out = dict(item)
            out["mib"] = f"{float(item['mib']):.6f}"
            out["gib"] = f"{float(item['gib']):.6f}"
            writer.writerow(out)


def write_readme(items: list[dict[str, object]]) -> None:
    total = workspace_total(items)
    embed_total = group_total(items, "embed") + group_total(items, "block_state")
    attn_total = group_total(items, "attention")
    ffn_total = group_total(items, "ffn")
    final_total = group_total(items, "final")
    scratch_total = group_total(items, "scratch")
    text = f"""# Phase1-B 当前物化张量数据流

本目录记录当前 `fuxi_nova_one_step` 生产路径的内存物化情况，用于决定 HBM ablation 前是否要先做中间张量压缩。

主图：

- `current_one_step_materialized_tensors.svg`

配套表格：

- `workspace_sizes.csv`

## 尺寸结论

当前 `OneStepWorkspace` 约 `{fmt_mib(total)}`，不包含 `dida_input/dida_output/forcing` 这些外部 f32 运行输入输出，也不包含权重资产。按逻辑分组：

- Embedding/入口阶段加 `block_hidden`：`{fmt_mib(embed_total)}`
- Attention 逻辑中间：`{fmt_mib(attn_total)}`，其中 `fused_qkv` 是 `{fmt_mib(bf16_bytes(TOKENS * HIDDEN * 3))}`，packed Q/K/V/O 合计 `{fmt_mib(4 * attention_packed_bytes())}`
- FFN 逻辑中间：`{fmt_mib(ffn_total)}`，其中 `w1_gate + w3_out` 合计 `{fmt_mib(2 * bf16_bytes(TOKENS * FFN_HIDDEN))}`
- Final/deconv：`{fmt_mib(final_total)}`，其中 `upper_deconv_gemm` 是 `{fmt_mib(bf16_bytes(TOKENS * UPPER_SELECTED * DECONV_KERNEL * DECONV_KERNEL))}`
- Per-thread scratch：`{fmt_mib(scratch_total)}`

单 NUMA HBM 只有 4 GiB，因此当前 9.70 GiB 级别的 workspace 不能整体搬进 HBM。更合理的路线是先减少物化和做 lifetime alias，再把剩余热点 slot 放到 HBM。

## 优化判断

P0 是 FFN 分块/融合。当前 `w1_gate` 与 `w3_out` 都是 `[80000,4096] bf16`，两个 buffer 合计 1.25 GiB，且生命周期只在 FFN 内部。把 W1/W3/gate/W2 改成按 token block 或 channel block 流式执行，可以显著降低常驻 workspace，也更适合 HBM tile。

P1 是 Attention 的 QKV 直出 packed layout。当前先完整物化 `fused_qkv [80000,4608]`，再 RoPE+pack 到 Q/K/V。后续应让 Q/K/V projection 直接写入 window/head packed layout，或者按 window/tile 生成、RoPE、计算 attention，避免 `fused_qkv` 常驻。

P2 是 deconv tiled GEMM + scatter。`upper_deconv_gemm` 是当前最大的单个中间 buffer，约 1.39 GiB。按 token row block 或 selected-channel block 做 GEMM 后立即 scatter，可以把这部分降到 tile 级别。

P3 是静态 workspace pool。当前实现是每个逻辑 tensor 一个 `std::vector`，但 patch im2col、Attention、FFN、deconv 的生命周期不重叠。生产版 HBM memory plan 应该用静态 slot alias，而不是按逻辑 tensor 一一分配。

## 数据来源

- `src/app/fuxi_nova_one_step.cpp` 的 `OneStepWorkspace`
- `src/model/sme_model.cpp` 的 `run_decoder_one_step_dida_direct`
- `include/fuxi_nova/static_config.h`
- `logs_nova/phase1-b/v33-1p-baseline.log`
- `logs_nova/phase1-b/v33-12p-baseline.log`
"""
    README_PATH.write_text(text, encoding="utf-8")


def main() -> None:
    items = rows()
    write_csv(items)
    write_readme(items)
    SVG_PATH.write_text(generate_svg(items), encoding="utf-8")


if __name__ == "__main__":
    main()
