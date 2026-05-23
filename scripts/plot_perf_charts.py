#!/usr/bin/env python3
"""Generate performance charts from pulled FuxiNova benchmark logs.

The script intentionally uses only the Python standard library so it can run on
the local workstation without installing matplotlib.
"""

from __future__ import annotations

import argparse
import html
import math
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Optional


@dataclass
class Phase2Result:
    name: str
    path: Path
    wall_avg_s: float
    wall_min_s: float
    wall_max_s: float
    block_avg_ms: float
    attn_avg_ms: float
    ffn_avg_ms: float
    progress_rows: int


@dataclass
class Phase3Result:
    tile_rows: int
    path: Path
    wall_avg_s: float
    wall_min_s: float
    wall_max_s: float
    block_avg_ms: float
    attn_avg_ms: float
    ffn_avg_ms: float
    ffn_p95_ms: float
    w1_ms: float
    w3_ms: float
    gate_ms: float
    w2_ms: float
    w2_share: float
    progress_rows: int
    ffn_summary_rows: int


@dataclass
class Phase6BResult:
    name: str
    sweep: str
    mpi_size: int
    tile_rows: int
    w2_tile_rows: int
    path: Path
    wall_avg_s: float
    wall_min_s: float
    wall_max_s: float
    ffn_avg_ms: float
    ffn_p95_ms: float
    w1_ms: float
    w3_ms: float
    gate_ms: float
    w2_ms: float
    w2_share: float
    rank_rows: int


@dataclass
class Phase6CResult:
    k_tile: int
    path: Path
    fused_gate_impl: str
    fused_za_strategy: str
    baseline_total_ms: float
    baseline_w1_ms: float
    baseline_w3_ms: float
    baseline_gate_ms: float
    baseline_w2_ms: float
    baseline_tflops: float
    blocked_total_ms: float
    blocked_w1_ms: float
    blocked_w3_ms: float
    blocked_gate_ms: float
    blocked_w2_ms: float
    blocked_tflops: float
    speedup: float
    fused_total_ms: Optional[float]
    fused_tflops: Optional[float]
    fused_speedup_vs_baseline: Optional[float]
    fused_speedup_vs_blocked: Optional[float]
    fused_scratch_w1_kib: Optional[float]
    fused_scratch_gate_kib: Optional[float]
    fused_scratch_accum_kib: Optional[float]
    fused_rmse_ref_std_pct: Optional[float]
    fused_nonfinite: Optional[int]
    fused_checksum_delta_abs: Optional[float]
    scratch_gate_pair_kib: float
    scratch_c_accum_kib: float
    baseline_rmse_ref_std_pct: float
    blocked_rmse_ref_std_pct: float
    baseline_nonfinite: int
    blocked_nonfinite: int
    checksum_delta_abs: float


@dataclass
class Phase3BResult:
    name: str
    path: Path
    gate_pack: int
    wall_avg_s: float
    wall_min_s: float
    wall_max_s: float
    block_avg_ms: float
    attn_avg_ms: float
    ffn_avg_ms: float
    ffn_p95_ms: float
    w1_ms: float
    w3_ms: float
    gate_ms: float
    w2_ms: float
    w2_share: float
    progress_rows: int
    ffn_summary_rows: int


@dataclass
class Phase3CResult:
    name: str
    path: Path
    weight_stage: int
    wall_avg_s: float
    wall_min_s: float
    wall_max_s: float
    block_avg_ms: float
    attn_avg_ms: float
    ffn_avg_ms: float
    ffn_p95_ms: float
    w1_ms: float
    w3_ms: float
    gate_ms: float
    w2_ms: float
    w2_share: float
    stage_ms: float
    progress_rows: int
    ffn_summary_rows: int
    stage_rows: int


@dataclass
class Phase3DResult:
    name: str
    path: Path
    weight_stage: int
    weight_prefetch: int
    weight_prefetch_async: int
    wall_avg_s: float
    wall_min_s: float
    wall_max_s: float
    block_avg_ms: float
    attn_avg_ms: float
    ffn_avg_ms: float
    ffn_p95_ms: float
    w1_ms: float
    w3_ms: float
    gate_ms: float
    w2_ms: float
    w2_share: float
    stage_ms: float
    prefetch_submit_ms: float
    prefetch_wait_ms: float
    prefetch_sync_copy_ms: float
    prefetch_async_copy_ms: float
    progress_rows: int
    ffn_summary_rows: int
    stage_rows: int


@dataclass
class Phase3EResult:
    name: str
    path: Path
    wall_avg_s: float
    wall_min_s: float
    wall_max_s: float
    block_chain_ms: float
    hbm_capacity_mib: float
    attention_stage_ms: float
    ffn_stage_ms: float
    attention_avg_ms: float
    attention_projection_ms: float
    attention_rope_pack_ms: float
    attention_core_ms: float
    attention_wo_layout_ms: float
    attention_wo_projection_ms: float
    attention_wo_total_ms: float
    ffn_avg_ms: float
    ffn_w1_ms: float
    ffn_w3_ms: float
    ffn_gate_ms: float
    ffn_w2_ms: float
    rank_rows: int


@dataclass
class Phase4AResult:
    name: str
    path: Path
    wall_avg_s: float
    wall_min_s: float
    wall_max_s: float
    block_chain_ms: float
    patch_embed_ms: float
    const_embed_ms: float
    deconv_ms: float
    attention_avg_ms: float
    attention_projection_ms: float
    attention_rope_pack_ms: float
    attention_core_ms: float
    attention_wo_projection_ms: float
    ffn_avg_ms: float
    core_input_pack_ms: float
    core_qk_ms: float
    core_softmax_ms: float
    core_pv_ms: float
    core_worker_total_ms: float
    core_wall_ms: float
    rank_rows: int


@dataclass
class Phase4BResult:
    name: str
    path: Path
    wall_avg_s: float
    wall_min_s: float
    wall_max_s: float
    block_chain_ms: float
    attention_avg_ms: float
    ffn_avg_ms: float
    patch_total_ms: float
    patch_im2col_ms: float
    patch_gemm_ms: float
    patch_bias_ms: float
    patch_layernorm_ms: float
    patch_gemm_gflops: float
    const_total_ms: float
    const_im2col_ms: float
    const_gemm_ms: float
    const_bias_ms: float
    const_layernorm_ms: float
    const_gemm_gflops: float
    rank_rows: int


@dataclass
class Phase4CResult:
    name: str
    path: Path
    mpi_size: int
    k_tile: int
    wall_avg_s: float
    wall_min_s: float
    wall_max_s: float
    block_chain_ms: float
    attention_avg_ms: float
    ffn_avg_ms: float
    patch_total_ms: float
    patch_im2col_ms: float
    patch_gemm_ms: float
    patch_bias_ms: float
    patch_layernorm_ms: float
    patch_gemm_gflops: float
    patch_effective_a_scratch_kib: float
    final_rmse_ref_std_pct: float
    rank_rows: int


@dataclass
class Phase5AResult:
    case: str
    impl: str
    mode: str
    path: Path
    wall_ms: float
    thread_avg_ms: float
    thread_min_ms: float
    thread_max_ms: float
    thread_max_over_avg: float
    per_slice_us: float
    active_elements: int
    active_row_tiles: int
    melem_per_s: float
    p_zero_mib: float
    p_write_mib: float
    acc_scale_rw_mib: float
    checksum: float


@dataclass
class Phase5ACheck:
    case: str
    impl: str
    path: Path
    count: int
    nonfinite: int
    max_abs: float
    mean_abs: float
    rmse: float
    max_rel: float
    row_sum_max_abs: float


@dataclass
class FuxiCppStage17Result:
    name: str
    path: Path
    mpi_size: int
    run_time_s: float
    run_min_s: float
    run_max_s: float
    swin_block_ms: float
    attention_ms: float
    attention_tiling_ms: float
    acquire_qkv_ms: float
    rope_ms: float
    wo_projection_ms: float
    mlp_ms: float
    patch_embed_ms: float
    const_embed_ms: float
    acquire_embed_ms: float
    norm_layer_ms: float
    pred_layer_ms: float


WALL_RE = re.compile(
    r"one_step_wall_avg_ms rank_avg=([0-9.]+) rank_min=([0-9.]+) rank_max=([0-9.]+)"
)
MEASURED_WALL_RE = re.compile(
    r"rank=(\d+) iter=\d+ measured=yes wall_ms=([0-9.]+)"
)
PROGRESS_RE = re.compile(
    r"rank=(\d+) progress=block_done block=(\d+) shifted=(\d+) "
    r"elapsed_ms=([0-9.]+) block_ms=([0-9.]+) attn_ms=([0-9.]+) ffn_ms=([0-9.]+)"
)
FFN_RE = re.compile(
    r"rank=(\d+) ffn_timing_summary iter=0 blocks=(\d+) ffn_tiled=(\d+) "
    r"ffn_tile_rows=(\d+) ffn_avg_ms=([0-9.]+) ffn_min_ms=([0-9.]+) "
    r"ffn_p50_ms=([0-9.]+) ffn_p95_ms=([0-9.]+) ffn_max_ms=([0-9.]+) "
    r"ffn_slowest_block=(\d+) ffn_w1_avg_ms=([0-9.]+) ffn_w3_avg_ms=([0-9.]+) "
    r"ffn_gate_avg_ms=([0-9.]+) ffn_w2_avg_ms=([0-9.]+) "
    r"ffn_component_sum_avg_ms=([0-9.]+) ffn_w2_component_share=([0-9.]+)"
)
FFN_GATE_PACK_RE = re.compile(
    r"rank=(\d+) ffn_timing_summary iter=0 blocks=(\d+) ffn_tiled=(\d+) "
    r"ffn_tile_rows=(\d+) ffn_avg_ms=([0-9.]+) ffn_min_ms=([0-9.]+) "
    r"ffn_p50_ms=([0-9.]+) ffn_p95_ms=([0-9.]+) ffn_max_ms=([0-9.]+) "
    r"ffn_slowest_block=(\d+) ffn_w1_avg_ms=([0-9.]+) ffn_w3_avg_ms=([0-9.]+) "
    r"ffn_gate_avg_ms=([0-9.]+) ffn_w2_avg_ms=([0-9.]+) "
    r"ffn_component_sum_avg_ms=([0-9.]+) ffn_w2_component_share=([0-9.]+) "
    r"ffn_gate_pack=(\d+)"
)
FFN_WEIGHT_STAGE_RE = re.compile(
    r"rank=(\d+) ffn_timing_summary iter=0 blocks=(\d+) ffn_tiled=(\d+) "
    r"ffn_tile_rows=(\d+) ffn_avg_ms=([0-9.]+) ffn_min_ms=([0-9.]+) "
    r"ffn_p50_ms=([0-9.]+) ffn_p95_ms=([0-9.]+) ffn_max_ms=([0-9.]+) "
    r"ffn_slowest_block=(\d+) ffn_w1_avg_ms=([0-9.]+) ffn_w3_avg_ms=([0-9.]+) "
    r"ffn_gate_avg_ms=([0-9.]+) ffn_w2_avg_ms=([0-9.]+) "
    r"ffn_component_sum_avg_ms=([0-9.]+) ffn_w2_component_share=([0-9.]+) "
    r"ffn_gate_pack=(\d+) ffn_weight_stage=(\d+)(?: ffn_weight_prefetch=(\d+))?"
    r"(?: ffn_weight_prefetch_async=(\d+))?"
)
FFN_STAGE_TIMING_RE = re.compile(
    r"rank=(\d+) iter=\d+ measured=yes wall_ms=([0-9.]+) "
    r"block_chain_ms=([0-9.]+) ffn_weight_stage_ms=([0-9.]+)"
    r"(?: ffn_weight_prefetch_submit_ms=([0-9.]+) "
    r"ffn_weight_prefetch_wait_ms=([0-9.]+) "
    r"ffn_weight_prefetch_sync_copy_ms=([0-9.]+)"
    r"(?: ffn_weight_prefetch_async_copy_ms=([0-9.]+))?)?"
)
PHASE3E_ITER_RE = re.compile(r"rank=(\d+) iter=\d+ measured=yes (.*)")
ATTENTION_SUMMARY_RE = re.compile(r"rank=(\d+) attention_timing_summary (.*)")
HBM_CAPACITY_RE = re.compile(r'hbm_capacity_mib="([0-9.]+) MiB"')


def parse_key_values(line_tail: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for key, value in re.findall(r"([A-Za-z0-9_]+)=([-+0-9.eE]+)", line_tail):
        try:
            values[key] = float(value)
        except ValueError:
            continue
    return values


def read_text(path: Path) -> str:
    return path.read_text(errors="ignore")


def maybe_float(value: str | None) -> float | None:
    if value is None:
        return 0.0
    try:
        return float(value)
    except ValueError:
        return None


def parse_wall_seconds(text: str, path: Path) -> tuple[float, float, float]:
    match = WALL_RE.search(text)
    if not match:
        values = []
        for item in MEASURED_WALL_RE.finditer(text):
            value = maybe_float(item.group(2))
            if value is not None:
                values.append(value / 1000.0)
        if not values:
            raise ValueError(f"missing one_step_wall_avg_ms in {path}")
        return mean(values), min(values), max(values)
    avg, min_v, max_v = (float(x) / 1000.0 for x in match.groups())
    return avg, min_v, max_v


def parse_progress(text: str) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for match in PROGRESS_RE.finditer(text):
        elapsed = maybe_float(match.group(4))
        block_ms = maybe_float(match.group(5))
        attn_ms = maybe_float(match.group(6))
        ffn_ms = maybe_float(match.group(7))
        if elapsed is None or block_ms is None or attn_ms is None or ffn_ms is None:
            continue
        rows.append(
            {
                "rank": int(match.group(1)),
                "block": int(match.group(2)),
                "shifted": int(match.group(3)),
                "elapsed_ms": elapsed,
                "block_ms": block_ms,
                "attn_ms": attn_ms,
                "ffn_ms": ffn_ms,
            }
        )
    return rows


def parse_phase2(logs_root: Path) -> list[Phase2Result]:
    specs = [
        ("Materialized", logs_root / "phase2-d" / "materialized-8p-rerun.log"),
        ("Flash B1", logs_root / "phase2-d" / "flash-original-8p.log"),
        ("Flash B2 prepack", logs_root / "phase2-d" / "flash-b2-qkv-prepack-8p.log"),
        ("Flash B3 KV cache", logs_root / "phase2-d" / "flash-b3-kv-cache-8p.log"),
        ("B3 repeat", logs_root / "phase2-d" / "b3-repeat.log"),
    ]
    out: list[Phase2Result] = []
    for name, path in specs:
        text = read_text(path)
        wall_avg_s, wall_min_s, wall_max_s = parse_wall_seconds(text, path)
        rows = parse_progress(text)
        if not rows:
            raise ValueError(f"missing progress rows in {path}")
        out.append(
            Phase2Result(
                name=name,
                path=path,
                wall_avg_s=wall_avg_s,
                wall_min_s=wall_min_s,
                wall_max_s=wall_max_s,
                block_avg_ms=mean(row["block_ms"] for row in rows),
                attn_avg_ms=mean(row["attn_ms"] for row in rows),
                ffn_avg_ms=mean(row["ffn_ms"] for row in rows),
                progress_rows=len(rows),
            )
        )
    return out


def parse_phase3(logs_root: Path) -> list[Phase3Result]:
    out: list[Phase3Result] = []
    for path in sorted((logs_root / "phase3-a").glob("tile*-8p.log")):
        tile_match = re.search(r"tile(\d+)-8p", path.name)
        if not tile_match:
            continue
        tile_rows = int(tile_match.group(1))
        text = read_text(path)
        wall_avg_s, wall_min_s, wall_max_s = parse_wall_seconds(text, path)
        progress = parse_progress(text)
        ffn_rows = []
        for match in FFN_RE.finditer(text):
            ffn_rows.append(
                {
                    "rank": int(match.group(1)),
                    "tile_rows": int(match.group(4)),
                    "ffn_avg_ms": float(match.group(5)),
                    "ffn_p95_ms": float(match.group(8)),
                    "w1_ms": float(match.group(11)),
                    "w3_ms": float(match.group(12)),
                    "gate_ms": float(match.group(13)),
                    "w2_ms": float(match.group(14)),
                    "w2_share": float(match.group(16)),
                }
            )
        if not progress:
            raise ValueError(f"missing progress rows in {path}")
        if not ffn_rows:
            raise ValueError(f"missing ffn_timing_summary rows in {path}")
        out.append(
            Phase3Result(
                tile_rows=tile_rows,
                path=path,
                wall_avg_s=wall_avg_s,
                wall_min_s=wall_min_s,
                wall_max_s=wall_max_s,
                block_avg_ms=mean(row["block_ms"] for row in progress),
                attn_avg_ms=mean(row["attn_ms"] for row in progress),
                ffn_avg_ms=mean(row["ffn_avg_ms"] for row in ffn_rows),
                ffn_p95_ms=mean(row["ffn_p95_ms"] for row in ffn_rows),
                w1_ms=mean(row["w1_ms"] for row in ffn_rows),
                w3_ms=mean(row["w3_ms"] for row in ffn_rows),
                gate_ms=mean(row["gate_ms"] for row in ffn_rows),
                w2_ms=mean(row["w2_ms"] for row in ffn_rows),
                w2_share=mean(row["w2_share"] for row in ffn_rows),
                progress_rows=len(progress),
                ffn_summary_rows=len(ffn_rows),
            )
        )
    return sorted(out, key=lambda item: item.tile_rows)


def parse_phase6b(logs_root: Path) -> list[Phase6BResult]:
    out: list[Phase6BResult] = []
    phase_dir = logs_root / "phase6-b"
    if not phase_dir.exists():
        return out
    for path in sorted(phase_dir.glob("tile*-w2*-*p.log")):
        match = re.search(r"(tile(\d+)-w2(same|\d+))-(\d+)p", path.name)
        if not match:
            continue
        name = match.group(1)
        tile_rows = int(match.group(2))
        w2_token = match.group(3)
        w2_tile_rows = 0 if w2_token == "same" else int(w2_token)
        mpi_size = int(match.group(4))
        sweep = "tile_rows" if w2_tile_rows == 0 else "w2_tile_rows"

        text = read_text(path)
        wall_avg_s, wall_min_s, wall_max_s = parse_wall_seconds(text, path)
        ffn_rows: list[dict[str, float]] = []
        for line in text.splitlines():
            if " ffn_timing_summary " not in line:
                continue
            values = parse_key_values(line)
            required = [
                "ffn_avg_ms",
                "ffn_p95_ms",
                "ffn_w1_avg_ms",
                "ffn_w3_avg_ms",
                "ffn_gate_avg_ms",
                "ffn_w2_avg_ms",
                "ffn_w2_component_share",
            ]
            if all(key in values for key in required):
                ffn_rows.append(values)
        if not ffn_rows:
            raise ValueError(f"missing ffn_timing_summary rows in {path}")

        def row_mean(key: str) -> float:
            return mean(row[key] for row in ffn_rows if key in row)

        out.append(
            Phase6BResult(
                name=name,
                sweep=sweep,
                mpi_size=mpi_size,
                tile_rows=tile_rows,
                w2_tile_rows=w2_tile_rows,
                path=path,
                wall_avg_s=wall_avg_s,
                wall_min_s=wall_min_s,
                wall_max_s=wall_max_s,
                ffn_avg_ms=row_mean("ffn_avg_ms"),
                ffn_p95_ms=row_mean("ffn_p95_ms"),
                w1_ms=row_mean("ffn_w1_avg_ms"),
                w3_ms=row_mean("ffn_w3_avg_ms"),
                gate_ms=row_mean("ffn_gate_avg_ms"),
                w2_ms=row_mean("ffn_w2_avg_ms"),
                w2_share=row_mean("ffn_w2_component_share"),
                rank_rows=len(ffn_rows),
            )
        )
    return sorted(out, key=lambda item: (item.mpi_size, item.sweep, item.tile_rows, item.w2_tile_rows))


def parse_phase6c(logs_root: Path) -> list[Phase6CResult]:
    out: list[Phase6CResult] = []
    phase_dir = logs_root / "phase6-c-fused-ablation"
    if not phase_dir.exists() or not list(phase_dir.glob("blocked-k*.log")):
        phase_dir = logs_root / "phase6-c-fused4za"
    if not phase_dir.exists() or not list(phase_dir.glob("blocked-k*.log")):
        phase_dir = logs_root / "phase6-c"
    if not phase_dir.exists():
        return out

    def required_float(pattern: str, text: str, path: Path) -> float:
        match = re.search(pattern, text)
        if not match:
            raise ValueError(f"missing pattern {pattern!r} in {path}")
        return float(match.group(1))

    def required_int(pattern: str, text: str, path: Path) -> int:
        match = re.search(pattern, text)
        if not match:
            raise ValueError(f"missing pattern {pattern!r} in {path}")
        return int(match.group(1))

    def optional_float(pattern: str, text: str) -> Optional[float]:
        match = re.search(pattern, text)
        return float(match.group(1)) if match else None

    def optional_int(pattern: str, text: str) -> Optional[int]:
        match = re.search(pattern, text)
        return int(match.group(1)) if match else None

    for path in sorted(phase_dir.glob("blocked-k*.log")):
        match = re.search(r"blocked-k(\d+)(?:-.+)?\.log", path.name)
        if not match:
            continue
        k_tile = int(match.group(1))
        text = read_text(path)
        fused_config = re.search(
            r"fused4za_compile_gate_impl=(\S+)\s+fused4za_compile_za_strategy=(\S+)",
            text,
        )
        if fused_config:
            fused_gate_impl = fused_config.group(1)
            fused_za_strategy = fused_config.group(2)
        else:
            header_config = re.search(r"fused_gate=(\S+)\s+fused_za=(\S+)", text)
            fused_gate_impl = header_config.group(1) if header_config else ""
            fused_za_strategy = header_config.group(2) if header_config else ""

        scratch = re.search(
            r"blocked_scratch: k_tile=\d+ gate_pair_per_thread=([0-9.]+) KiB "
            r"c_accum_per_thread=([0-9.]+) KiB",
            text,
        )
        if not scratch:
            raise ValueError(f"missing blocked_scratch in {path}")

        baseline_checksum = required_float(r"checksum_FFN=([-+0-9.eE]+)", text, path)
        blocked_checksum = required_float(r"checksum_blocked_FFN=([-+0-9.eE]+)", text, path)
        baseline_total_ms = required_float(r"(?m)^  full_total\s+([0-9.]+) ms", text, path)
        blocked_total_ms = required_float(r"(?m)^  blocked_full_total\s+([0-9.]+) ms", text, path)
        fused_total_ms = optional_float(r"(?m)^  fused4za_full_total\s+([0-9.]+) ms", text)
        fused_tflops = optional_float(r"(?m)^  fused4za_ffn_total_TF/s\s+([0-9.]+)", text)
        fused_rmse = optional_float(r"fused4za_ffn_vs_py.*rmse/ref_std=([0-9.]+)%", text)
        fused_nonfinite = optional_int(r"nonfinite: fused4za_output=(\d+)", text)
        fused_checksum = optional_float(r"checksum_fused4za_FFN=([-+0-9.eE]+)", text)
        fused_scratch = re.search(
            r"fused4za_scratch: k_tile=\d+ w1_colmajor_per_thread=([0-9.]+) KiB "
            r"gate_a_packed_per_thread=([0-9.]+) KiB c_accum_per_thread=([0-9.]+) KiB",
            text,
        )

        out.append(
            Phase6CResult(
                k_tile=k_tile,
                path=path,
                fused_gate_impl=fused_gate_impl,
                fused_za_strategy=fused_za_strategy,
                baseline_total_ms=baseline_total_ms,
                baseline_w1_ms=required_float(r"(?m)^  w1_projection\s+([0-9.]+) ms", text, path),
                baseline_w3_ms=required_float(r"(?m)^  w3_projection\s+([0-9.]+) ms", text, path),
                baseline_gate_ms=required_float(r"(?m)^  silu_gate\s+([0-9.]+) ms", text, path),
                baseline_w2_ms=required_float(r"(?m)^  w2_projection\s+([0-9.]+) ms", text, path),
                baseline_tflops=required_float(r"(?m)^  ffn_total_TF/s\s+([0-9.]+)", text, path),
                blocked_total_ms=blocked_total_ms,
                blocked_w1_ms=required_float(r"(?m)^  blocked_w1_projection\s+([0-9.]+) ms", text, path),
                blocked_w3_ms=required_float(r"(?m)^  blocked_w3_projection\s+([0-9.]+) ms", text, path),
                blocked_gate_ms=required_float(r"(?m)^  blocked_silu_gate\s+([0-9.]+) ms", text, path),
                blocked_w2_ms=required_float(r"(?m)^  blocked_w2_accum_fp32\s+([0-9.]+) ms", text, path),
                blocked_tflops=required_float(r"(?m)^  blocked_ffn_total_TF/s\s+([0-9.]+)", text, path),
                speedup=baseline_total_ms / blocked_total_ms,
                fused_total_ms=fused_total_ms,
                fused_tflops=fused_tflops,
                fused_speedup_vs_baseline=baseline_total_ms / fused_total_ms if fused_total_ms else None,
                fused_speedup_vs_blocked=blocked_total_ms / fused_total_ms if fused_total_ms else None,
                fused_scratch_w1_kib=float(fused_scratch.group(1)) if fused_scratch else None,
                fused_scratch_gate_kib=float(fused_scratch.group(2)) if fused_scratch else None,
                fused_scratch_accum_kib=float(fused_scratch.group(3)) if fused_scratch else None,
                fused_rmse_ref_std_pct=fused_rmse,
                fused_nonfinite=fused_nonfinite,
                fused_checksum_delta_abs=abs(fused_checksum - baseline_checksum) if fused_checksum is not None else None,
                scratch_gate_pair_kib=float(scratch.group(1)),
                scratch_c_accum_kib=float(scratch.group(2)),
                baseline_rmse_ref_std_pct=required_float(
                    r"ffn_output_vs_py.*rmse/ref_std=([0-9.]+)%", text, path
                ),
                blocked_rmse_ref_std_pct=required_float(
                    r"blocked_ffn_vs_py.*rmse/ref_std=([0-9.]+)%", text, path
                ),
                baseline_nonfinite=required_int(r"nonfinite: w1_gate_after_silu=\d+ w3=\d+ output=(\d+)", text, path),
                blocked_nonfinite=required_int(r"nonfinite: blocked_output=(\d+)", text, path),
                checksum_delta_abs=abs(blocked_checksum - baseline_checksum),
            )
        )
    return sorted(out, key=lambda item: (item.k_tile, item.fused_za_strategy, item.fused_gate_impl))


def parse_phase3b(logs_root: Path) -> list[Phase3BResult]:
    specs = [
        ("baseline", logs_root / "phase3-b" / "baseline-tile512-8p.log"),
        ("gatepack", logs_root / "phase3-b" / "gatepack-tile512-8p.log"),
    ]
    out: list[Phase3BResult] = []
    for name, path in specs:
        if not path.exists():
            continue
        text = read_text(path)
        wall_avg_s, wall_min_s, wall_max_s = parse_wall_seconds(text, path)
        progress = parse_progress(text)
        ffn_rows = []
        for match in FFN_GATE_PACK_RE.finditer(text):
            ffn_rows.append(
                {
                    "rank": int(match.group(1)),
                    "tile_rows": int(match.group(4)),
                    "ffn_avg_ms": float(match.group(5)),
                    "ffn_p95_ms": float(match.group(8)),
                    "w1_ms": float(match.group(11)),
                    "w3_ms": float(match.group(12)),
                    "gate_ms": float(match.group(13)),
                    "w2_ms": float(match.group(14)),
                    "w2_share": float(match.group(16)),
                    "gate_pack": int(match.group(17)),
                }
            )
        if not progress:
            raise ValueError(f"missing progress rows in {path}")
        if not ffn_rows:
            raise ValueError(f"missing ffn_timing_summary rows in {path}")
        out.append(
            Phase3BResult(
                name=name,
                path=path,
                gate_pack=round(mean(row["gate_pack"] for row in ffn_rows)),
                wall_avg_s=wall_avg_s,
                wall_min_s=wall_min_s,
                wall_max_s=wall_max_s,
                block_avg_ms=mean(row["block_ms"] for row in progress),
                attn_avg_ms=mean(row["attn_ms"] for row in progress),
                ffn_avg_ms=mean(row["ffn_avg_ms"] for row in ffn_rows),
                ffn_p95_ms=mean(row["ffn_p95_ms"] for row in ffn_rows),
                w1_ms=mean(row["w1_ms"] for row in ffn_rows),
                w3_ms=mean(row["w3_ms"] for row in ffn_rows),
                gate_ms=mean(row["gate_ms"] for row in ffn_rows),
                w2_ms=mean(row["w2_ms"] for row in ffn_rows),
                w2_share=mean(row["w2_share"] for row in ffn_rows),
                progress_rows=len(progress),
                ffn_summary_rows=len(ffn_rows),
            )
        )
    return out


def parse_phase3c(logs_root: Path) -> list[Phase3CResult]:
    specs = [
        ("baseline", logs_root / "phase3-c" / "baseline-tile512-8p.log"),
        ("weightstage", logs_root / "phase3-c" / "weightstage-tile512-8p.log"),
    ]
    out: list[Phase3CResult] = []
    for name, path in specs:
        if not path.exists():
            continue
        text = read_text(path)
        wall_avg_s, wall_min_s, wall_max_s = parse_wall_seconds(text, path)
        progress = parse_progress(text)
        ffn_rows = []
        for match in FFN_WEIGHT_STAGE_RE.finditer(text):
            ffn_rows.append(
                {
                    "rank": int(match.group(1)),
                    "tile_rows": int(match.group(4)),
                    "ffn_avg_ms": float(match.group(5)),
                    "ffn_p95_ms": float(match.group(8)),
                    "w1_ms": float(match.group(11)),
                    "w3_ms": float(match.group(12)),
                    "gate_ms": float(match.group(13)),
                    "w2_ms": float(match.group(14)),
                    "w2_share": float(match.group(16)),
                    "weight_stage": int(match.group(18)),
                }
            )
        stage_rows = []
        for match in FFN_STAGE_TIMING_RE.finditer(text):
            stage_ms = maybe_float(match.group(4))
            if stage_ms is None:
                continue
            stage_rows.append({"rank": int(match.group(1)), "stage_ms": stage_ms})
        if not progress:
            raise ValueError(f"missing progress rows in {path}")
        if not ffn_rows:
            raise ValueError(f"missing ffn_timing_summary rows in {path}")
        out.append(
            Phase3CResult(
                name=name,
                path=path,
                weight_stage=round(mean(row["weight_stage"] for row in ffn_rows)),
                wall_avg_s=wall_avg_s,
                wall_min_s=wall_min_s,
                wall_max_s=wall_max_s,
                block_avg_ms=mean(row["block_ms"] for row in progress),
                attn_avg_ms=mean(row["attn_ms"] for row in progress),
                ffn_avg_ms=mean(row["ffn_avg_ms"] for row in ffn_rows),
                ffn_p95_ms=mean(row["ffn_p95_ms"] for row in ffn_rows),
                w1_ms=mean(row["w1_ms"] for row in ffn_rows),
                w3_ms=mean(row["w3_ms"] for row in ffn_rows),
                gate_ms=mean(row["gate_ms"] for row in ffn_rows),
                w2_ms=mean(row["w2_ms"] for row in ffn_rows),
                w2_share=mean(row["w2_share"] for row in ffn_rows),
                stage_ms=mean(row["stage_ms"] for row in stage_rows) if stage_rows else 0.0,
                progress_rows=len(progress),
                ffn_summary_rows=len(ffn_rows),
                stage_rows=len(stage_rows),
            )
        )
    return out


def parse_phase3d(logs_root: Path) -> list[Phase3DResult]:
    specs = [
        ("baseline", logs_root / "phase3-d" / "baseline-tile512-8p.log"),
        ("syncstage", logs_root / "phase3-d" / "syncstage-tile512-8p.log"),
        ("prefetchsync", logs_root / "phase3-d" / "prefetchsync-tile512-8p.log"),
        ("prefetchasync", logs_root / "phase3-d" / "prefetchasync-tile512-8p.log"),
    ]
    out: list[Phase3DResult] = []
    for name, path in specs:
        if not path.exists():
            continue
        text = read_text(path)
        wall_avg_s, wall_min_s, wall_max_s = parse_wall_seconds(text, path)
        progress = parse_progress(text)
        ffn_rows = []
        for match in FFN_WEIGHT_STAGE_RE.finditer(text):
            ffn_rows.append(
                {
                    "rank": int(match.group(1)),
                    "tile_rows": int(match.group(4)),
                    "ffn_avg_ms": float(match.group(5)),
                    "ffn_p95_ms": float(match.group(8)),
                    "w1_ms": float(match.group(11)),
                    "w3_ms": float(match.group(12)),
                    "gate_ms": float(match.group(13)),
                    "w2_ms": float(match.group(14)),
                    "w2_share": float(match.group(16)),
                    "weight_stage": int(match.group(18)),
                    "weight_prefetch": int(match.group(19) or 0),
                    "weight_prefetch_async": int(match.group(20) or 0),
                }
            )
        stage_rows = []
        for match in FFN_STAGE_TIMING_RE.finditer(text):
            stage_ms = maybe_float(match.group(4))
            prefetch_submit_ms = maybe_float(match.group(5))
            prefetch_wait_ms = maybe_float(match.group(6))
            prefetch_sync_copy_ms = maybe_float(match.group(7))
            prefetch_async_copy_ms = maybe_float(match.group(8))
            if (
                stage_ms is None
                or prefetch_submit_ms is None
                or prefetch_wait_ms is None
                or prefetch_sync_copy_ms is None
                or prefetch_async_copy_ms is None
            ):
                continue
            stage_rows.append(
                {
                    "rank": int(match.group(1)),
                    "stage_ms": stage_ms,
                    "prefetch_submit_ms": prefetch_submit_ms,
                    "prefetch_wait_ms": prefetch_wait_ms,
                    "prefetch_sync_copy_ms": prefetch_sync_copy_ms,
                    "prefetch_async_copy_ms": prefetch_async_copy_ms,
                }
            )
        if not progress:
            raise ValueError(f"missing progress rows in {path}")
        if not ffn_rows:
            raise ValueError(f"missing ffn_timing_summary rows in {path}")
        out.append(
            Phase3DResult(
                name=name,
                path=path,
                weight_stage=round(mean(row["weight_stage"] for row in ffn_rows)),
                weight_prefetch=round(mean(row["weight_prefetch"] for row in ffn_rows)),
                weight_prefetch_async=round(mean(row["weight_prefetch_async"] for row in ffn_rows)),
                wall_avg_s=wall_avg_s,
                wall_min_s=wall_min_s,
                wall_max_s=wall_max_s,
                block_avg_ms=mean(row["block_ms"] for row in progress),
                attn_avg_ms=mean(row["attn_ms"] for row in progress),
                ffn_avg_ms=mean(row["ffn_avg_ms"] for row in ffn_rows),
                ffn_p95_ms=mean(row["ffn_p95_ms"] for row in ffn_rows),
                w1_ms=mean(row["w1_ms"] for row in ffn_rows),
                w3_ms=mean(row["w3_ms"] for row in ffn_rows),
                gate_ms=mean(row["gate_ms"] for row in ffn_rows),
                w2_ms=mean(row["w2_ms"] for row in ffn_rows),
                w2_share=mean(row["w2_share"] for row in ffn_rows),
                stage_ms=mean(row["stage_ms"] for row in stage_rows) if stage_rows else 0.0,
                prefetch_submit_ms=mean(row["prefetch_submit_ms"] for row in stage_rows) if stage_rows else 0.0,
                prefetch_wait_ms=mean(row["prefetch_wait_ms"] for row in stage_rows) if stage_rows else 0.0,
                prefetch_sync_copy_ms=mean(row["prefetch_sync_copy_ms"] for row in stage_rows) if stage_rows else 0.0,
                prefetch_async_copy_ms=mean(row["prefetch_async_copy_ms"] for row in stage_rows) if stage_rows else 0.0,
                progress_rows=len(progress),
                ffn_summary_rows=len(ffn_rows),
                stage_rows=len(stage_rows),
            )
        )
    return out


def parse_phase3e(logs_root: Path) -> list[Phase3EResult]:
    specs = [
        ("baseline", logs_root / "phase3-e" / "baseline-tile512-8p.log"),
        ("ffnstage", logs_root / "phase3-e" / "ffnstage-tile512-8p.log"),
        ("attnstage", logs_root / "phase3-e" / "attnstage-tile512-8p.log"),
        ("combo", logs_root / "phase3-e" / "combo-tile512-8p.log"),
    ]
    out: list[Phase3EResult] = []
    for name, path in specs:
        if not path.exists():
            continue
        text = read_text(path)
        wall_avg_s, wall_min_s, wall_max_s = parse_wall_seconds(text, path)
        iter_rows: list[dict[str, float]] = []
        attention_rows: list[dict[str, float]] = []
        ffn_rows: list[dict[str, float]] = []
        hbm_capacity_mib = 0.0
        for match in HBM_CAPACITY_RE.finditer(text):
            hbm_capacity_mib = float(match.group(1))
            break
        for match in PHASE3E_ITER_RE.finditer(text):
            iter_rows.append(parse_key_values(match.group(2)))
        for match in ATTENTION_SUMMARY_RE.finditer(text):
            attention_rows.append(parse_key_values(match.group(2)))
        for match in FFN_WEIGHT_STAGE_RE.finditer(text):
            ffn_rows.append(
                {
                    "ffn_avg_ms": float(match.group(5)),
                    "ffn_w1_ms": float(match.group(11)),
                    "ffn_w3_ms": float(match.group(12)),
                    "ffn_gate_ms": float(match.group(13)),
                    "ffn_w2_ms": float(match.group(14)),
                }
            )
        if not iter_rows:
            raise ValueError(f"missing measured iter rows in {path}")
        if not attention_rows:
            raise ValueError(f"missing attention_timing_summary rows in {path}")
        if not ffn_rows:
            raise ValueError(f"missing ffn_timing_summary rows in {path}")

        def row_mean(rows: list[dict[str, float]], key: str) -> float:
            values = [row[key] for row in rows if key in row]
            return mean(values) if values else 0.0

        out.append(
            Phase3EResult(
                name=name,
                path=path,
                wall_avg_s=wall_avg_s,
                wall_min_s=wall_min_s,
                wall_max_s=wall_max_s,
                block_chain_ms=row_mean(iter_rows, "block_chain_ms"),
                hbm_capacity_mib=hbm_capacity_mib,
                attention_stage_ms=row_mean(iter_rows, "attention_weight_stage_ms"),
                ffn_stage_ms=row_mean(iter_rows, "ffn_weight_stage_ms"),
                attention_avg_ms=row_mean(attention_rows, "attention_avg_ms"),
                attention_projection_ms=row_mean(attention_rows, "attention_projection_avg_ms"),
                attention_rope_pack_ms=row_mean(attention_rows, "attention_rope_pack_avg_ms"),
                attention_core_ms=row_mean(attention_rows, "attention_core_wall_avg_ms"),
                attention_wo_layout_ms=row_mean(attention_rows, "attention_wo_layout_avg_ms"),
                attention_wo_projection_ms=row_mean(attention_rows, "attention_wo_projection_avg_ms"),
                attention_wo_total_ms=row_mean(attention_rows, "attention_wo_total_avg_ms"),
                ffn_avg_ms=row_mean(ffn_rows, "ffn_avg_ms"),
                ffn_w1_ms=row_mean(ffn_rows, "ffn_w1_ms"),
                ffn_w3_ms=row_mean(ffn_rows, "ffn_w3_ms"),
                ffn_gate_ms=row_mean(ffn_rows, "ffn_gate_ms"),
                ffn_w2_ms=row_mean(ffn_rows, "ffn_w2_ms"),
                rank_rows=len(iter_rows),
            )
        )
    return out


def parse_phase4a(logs_root: Path) -> list[Phase4AResult]:
    specs = [
        ("Nova 1p", logs_root / "phase4-a" / "main-tile512-1p.log"),
        ("Nova 8p", logs_root / "phase4-a" / "main-tile512-8p.log"),
    ]
    out: list[Phase4AResult] = []
    for name, path in specs:
        if not path.exists():
            continue
        text = read_text(path)
        wall_avg_s, wall_min_s, wall_max_s = parse_wall_seconds(text, path)
        iter_rows: list[dict[str, float]] = []
        attention_rows: list[dict[str, float]] = []
        core_rows: list[dict[str, float]] = []
        ffn_rows: list[dict[str, float]] = []
        stage_rows: dict[str, list[float]] = {
            "patch_embed": [],
            "const_embed": [],
            "upper_deconv": [],
            "lower_deconv": [],
        }
        for line in text.splitlines():
            if re.match(r"rank=\d+ iter=0 measured=yes ", line):
                iter_rows.append(parse_key_values(line))
            elif re.match(r"rank=\d+ attention_timing_summary ", line):
                attention_rows.append(parse_key_values(line))
            elif re.match(r"rank=\d+ attention_core_timing_summary ", line):
                core_rows.append(parse_key_values(line))
            elif re.match(r"rank=\d+ ffn_timing_summary ", line):
                ffn_rows.append(parse_key_values(line))
            match = re.match(
                r"rank=\d+ progress=decoder_([a-z0-9_]+)_done .*stage_ms=([0-9.]+)",
                line,
            )
            if match and match.group(1) in stage_rows:
                stage_rows[match.group(1)].append(float(match.group(2)))
        if not iter_rows or not attention_rows or not core_rows or not ffn_rows:
            raise ValueError(f"missing Phase4A summary rows in {path}")

        def row_mean(rows: list[dict[str, float]], key: str) -> float:
            values = [row[key] for row in rows if key in row]
            return mean(values) if values else 0.0

        def stage_mean(name: str) -> float:
            values = stage_rows[name]
            return mean(values) if values else 0.0

        out.append(
            Phase4AResult(
                name=name,
                path=path,
                wall_avg_s=wall_avg_s,
                wall_min_s=wall_min_s,
                wall_max_s=wall_max_s,
                block_chain_ms=row_mean(iter_rows, "block_chain_ms"),
                patch_embed_ms=stage_mean("patch_embed"),
                const_embed_ms=stage_mean("const_embed"),
                deconv_ms=stage_mean("upper_deconv") + stage_mean("lower_deconv"),
                attention_avg_ms=row_mean(attention_rows, "attention_avg_ms"),
                attention_projection_ms=row_mean(attention_rows, "attention_projection_avg_ms"),
                attention_rope_pack_ms=row_mean(attention_rows, "attention_rope_pack_avg_ms"),
                attention_core_ms=row_mean(attention_rows, "attention_core_wall_avg_ms"),
                attention_wo_projection_ms=row_mean(attention_rows, "attention_wo_projection_avg_ms"),
                ffn_avg_ms=row_mean(ffn_rows, "ffn_avg_ms"),
                core_input_pack_ms=row_mean(core_rows, "input_pack_thread_avg_ms"),
                core_qk_ms=row_mean(core_rows, "qk_thread_avg_ms"),
                core_softmax_ms=row_mean(core_rows, "softmax_thread_avg_ms"),
                core_pv_ms=row_mean(core_rows, "pv_thread_avg_ms"),
                core_worker_total_ms=row_mean(core_rows, "worker_thread_avg_total_ms"),
                core_wall_ms=row_mean(core_rows, "core_wall_avg_ms"),
                rank_rows=len(iter_rows),
            )
        )
    return out


def parse_phase4b(logs_root: Path) -> list[Phase4BResult]:
    specs = [
        ("Nova 1p", logs_root / "phase4-b" / "main-hbm-tile512-1p.log"),
        ("Nova 8p", logs_root / "phase4-b" / "main-hbm-tile512-8p.log"),
        ("Nova DDR 1p", logs_root / "phase4-b" / "main-ddr-tile512-1p.log"),
        ("Nova DDR 8p", logs_root / "phase4-b" / "main-ddr-tile512-8p.log"),
    ]
    out: list[Phase4BResult] = []
    for name, path in specs:
        if not path.exists():
            continue
        text = read_text(path)
        wall_avg_s, wall_min_s, wall_max_s = parse_wall_seconds(text, path)
        iter_rows: list[dict[str, float]] = []
        attention_rows: list[dict[str, float]] = []
        ffn_rows: list[dict[str, float]] = []
        patch_rows: list[dict[str, float]] = []
        const_rows: list[dict[str, float]] = []

        for line in text.splitlines():
            if re.match(r"rank=\d+ iter=0 measured=yes ", line):
                iter_rows.append(parse_key_values(line))
            elif re.match(r"rank=\d+ attention_timing_summary ", line):
                attention_rows.append(parse_key_values(line))
            elif re.match(r"rank=\d+ ffn_timing_summary ", line):
                ffn_rows.append(parse_key_values(line))
            match = re.match(r"rank=\d+ patch_embed_timing_summary .*label=([^ ]+) (.*)", line)
            if match:
                row = parse_key_values(match.group(2))
                if match.group(1) == "patch_dida_direct":
                    patch_rows.append(row)
                elif match.group(1) == "const_nchw":
                    const_rows.append(row)

        if not iter_rows or not attention_rows or not ffn_rows or not patch_rows or not const_rows:
            raise ValueError(f"missing Phase4B summary rows in {path}")

        def row_mean(rows: list[dict[str, float]], key: str) -> float:
            values = [row[key] for row in rows if key in row]
            return mean(values) if values else 0.0

        out.append(
            Phase4BResult(
                name=name,
                path=path,
                wall_avg_s=wall_avg_s,
                wall_min_s=wall_min_s,
                wall_max_s=wall_max_s,
                block_chain_ms=row_mean(iter_rows, "block_chain_ms"),
                attention_avg_ms=row_mean(attention_rows, "attention_avg_ms"),
                ffn_avg_ms=row_mean(ffn_rows, "ffn_avg_ms"),
                patch_total_ms=row_mean(patch_rows, "total_ms"),
                patch_im2col_ms=row_mean(patch_rows, "im2col_ms"),
                patch_gemm_ms=row_mean(patch_rows, "gemm_ms"),
                patch_bias_ms=row_mean(patch_rows, "bias_ms"),
                patch_layernorm_ms=row_mean(patch_rows, "layernorm_ms"),
                patch_gemm_gflops=row_mean(patch_rows, "gemm_gflops"),
                const_total_ms=row_mean(const_rows, "total_ms"),
                const_im2col_ms=row_mean(const_rows, "im2col_ms"),
                const_gemm_ms=row_mean(const_rows, "gemm_ms"),
                const_bias_ms=row_mean(const_rows, "bias_ms"),
                const_layernorm_ms=row_mean(const_rows, "layernorm_ms"),
                const_gemm_gflops=row_mean(const_rows, "gemm_gflops"),
                rank_rows=len(patch_rows),
            )
        )
    return out


def parse_phase4c(logs_root: Path) -> list[Phase4CResult]:
    phase_dir = logs_root / "phase4-c"
    if not phase_dir.exists():
        return []
    out: list[Phase4CResult] = []
    for path in sorted(phase_dir.glob("*.log")):
        if "-1p" not in path.name and "-8p" not in path.name:
            continue
        mpi_size = 1 if "-1p" in path.name else 8
        if path.name.startswith("baseline"):
            k_tile = 0
            name = "full-K"
        else:
            match = re.search(r"ktile(\d+)", path.name)
            if not match:
                continue
            k_tile = int(match.group(1))
            name = f"K{k_tile}"

        text = read_text(path)
        measured_walls = [float(match.group(2)) / 1000.0 for match in MEASURED_WALL_RE.finditer(text)]
        if measured_walls:
            wall_avg_s = mean(measured_walls)
            wall_min_s = min(measured_walls)
            wall_max_s = max(measured_walls)
        else:
            wall_avg_s, wall_min_s, wall_max_s = parse_wall_seconds(text, path)

        iter_rows: list[dict[str, float]] = []
        attention_rows: list[dict[str, float]] = []
        ffn_rows: list[dict[str, float]] = []
        patch_rows: list[dict[str, float]] = []
        for line in text.splitlines():
            if re.match(r"rank=\d+ iter=0 measured=yes ", line):
                iter_rows.append(parse_key_values(line))
            elif re.match(r"rank=\d+ attention_timing_summary ", line):
                attention_rows.append(parse_key_values(line))
            elif re.match(r"rank=\d+ ffn_timing_summary ", line):
                ffn_rows.append(parse_key_values(line))
            match = re.match(r"rank=\d+ patch_embed_timing_summary .*label=patch_dida_direct (.*)", line)
            if match:
                patch_rows.append(parse_key_values(match.group(1)))

        if not patch_rows:
            raise ValueError(f"missing Phase4C patch rows in {path}")

        def row_mean(rows: list[dict[str, float]], key: str) -> float:
            values = [row[key] for row in rows if key in row]
            return mean(values) if values else 0.0

        patch_k = row_mean(patch_rows, "k_padded")
        m_block = row_mean(patch_rows, "m_block")
        kblocked = row_mean(patch_rows, "patch_gemm_kblocked") > 0.5
        effective_k = row_mean(patch_rows, "patch_gemm_k_tile") if kblocked else patch_k
        if effective_k <= 0.0:
            effective_k = patch_k
        effective_scratch_kib = m_block * effective_k * 2.0 / 1024.0
        rmse_match = re.search(r"rmse/ref_std=([0-9.]+)%", text)
        final_rmse_ref_std_pct = float(rmse_match.group(1)) if rmse_match else 0.0

        out.append(
            Phase4CResult(
                name=name,
                path=path,
                mpi_size=mpi_size,
                k_tile=k_tile,
                wall_avg_s=wall_avg_s,
                wall_min_s=wall_min_s,
                wall_max_s=wall_max_s,
                block_chain_ms=row_mean(iter_rows, "block_chain_ms"),
                attention_avg_ms=row_mean(attention_rows, "attention_avg_ms"),
                ffn_avg_ms=row_mean(ffn_rows, "ffn_avg_ms"),
                patch_total_ms=row_mean(patch_rows, "total_ms"),
                patch_im2col_ms=row_mean(patch_rows, "im2col_ms"),
                patch_gemm_ms=row_mean(patch_rows, "gemm_ms"),
                patch_bias_ms=row_mean(patch_rows, "bias_ms"),
                patch_layernorm_ms=row_mean(patch_rows, "layernorm_ms"),
                patch_gemm_gflops=row_mean(patch_rows, "gemm_gflops"),
                patch_effective_a_scratch_kib=effective_scratch_kib,
                final_rmse_ref_std_pct=final_rmse_ref_std_pct,
                rank_rows=len(patch_rows),
            )
        )
    return sorted(out, key=lambda item: (item.mpi_size, item.k_tile))


def parse_phase5a(logs_root: Path) -> tuple[list[Phase5AResult], list[Phase5ACheck]]:
    phase_dir = logs_root / "phase5-a"
    if not phase_dir.exists():
        return [], []
    paths = sorted(
        phase_dir.glob("attention_softmax*.log"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    if not paths:
        return [], []
    path = paths[0]
    results: list[Phase5AResult] = []
    checks: list[Phase5ACheck] = []
    for line in read_text(path).splitlines():
        if line.startswith("phase5a_result "):
            row = parse_key_values(line)
            case_match = re.search(r"case=([^ ]+)", line)
            impl_match = re.search(r"impl=([^ ]+)", line)
            mode_match = re.search(r"mode=([^ ]+)", line)
            if not case_match or not impl_match or not mode_match:
                continue
            results.append(
                Phase5AResult(
                    case=case_match.group(1),
                    impl=impl_match.group(1),
                    mode=mode_match.group(1),
                    path=path,
                    wall_ms=row.get("wall_ms", 0.0),
                    thread_avg_ms=row.get("thread_avg_ms", 0.0),
                    thread_min_ms=row.get("thread_min_ms", 0.0),
                    thread_max_ms=row.get("thread_max_ms", 0.0),
                    thread_max_over_avg=row.get("thread_max_over_avg", 0.0),
                    per_slice_us=row.get("per_slice_us", 0.0),
                    active_elements=int(row.get("active_elements", 0.0)),
                    active_row_tiles=int(row.get("active_row_tiles", 0.0)),
                    melem_per_s=row.get("melem_per_s", 0.0),
                    p_zero_mib=row.get("p_zero_mib", 0.0),
                    p_write_mib=row.get("p_write_mib", 0.0),
                    acc_scale_rw_mib=row.get("acc_scale_rw_mib", 0.0),
                    checksum=row.get("checksum", 0.0),
                )
            )
        elif line.startswith("phase5a_check "):
            row = parse_key_values(line)
            case_match = re.search(r"case=([^ ]+)", line)
            impl_match = re.search(r"impl=([^ ]+)", line)
            if not case_match or not impl_match:
                continue
            checks.append(
                Phase5ACheck(
                    case=case_match.group(1),
                    impl=impl_match.group(1),
                    path=path,
                    count=int(row.get("count", 0.0)),
                    nonfinite=int(row.get("nonfinite", 0.0)),
                    max_abs=row.get("max_abs", 0.0),
                    mean_abs=row.get("mean_abs", 0.0),
                    rmse=row.get("rmse", 0.0),
                    max_rel=row.get("max_rel", 0.0),
                    row_sum_max_abs=row.get("row_sum_max_abs", 0.0),
                )
            )
    return results, checks


def parse_fuxicpp_stage17(logs_root: Path) -> list[FuxiCppStage17Result]:
    specs = [
        ("FuxiCpp17A 1p", logs_root / "stage17a" / "9km-1p-rankfile-bf16.log", 1),
        ("FuxiCpp17B 1p", logs_root / "stage17b" / "9km-1p-rankfile-bf16.log", 1),
        ("FuxiCpp17A 16p", logs_root / "stage17a" / "9km-16p-rankfile-bf16.log", 16),
        ("FuxiCpp17B 16p", logs_root / "stage17b" / "9km-16p-rankfile-bf16.log", 16),
    ]
    out: list[FuxiCppStage17Result] = []
    table_re = re.compile(
        r"(.+?)\s+(\d+)\s+\|\s+([0-9.]+)\s+\|\s+([0-9.]+)\s+\|\s+([0-9.]+)\s+\|\s+([0-9.]+)"
    )
    for name, path, mpi_size in specs:
        if not path.exists():
            continue
        rows: dict[str, tuple[int, float, float, float, float]] = {}
        for line in read_text(path).splitlines():
            match = table_re.match(line)
            if not match:
                continue
            tag = match.group(1).rstrip()
            rows[tag] = (
                int(match.group(2)),
                float(match.group(3)),
                float(match.group(4)),
                float(match.group(5)),
                float(match.group(6)),
            )
        if "Run time" not in rows:
            raise ValueError(f"missing FuxiCpp summary in {path}")

        def avg(tag: str) -> float:
            return rows.get(tag, (0, 0.0, 0.0, 0.0, 0.0))[1]

        def mn(tag: str) -> float:
            return rows.get(tag, (0, 0.0, 0.0, 0.0, 0.0))[3]

        def mx(tag: str) -> float:
            return rows.get(tag, (0, 0.0, 0.0, 0.0, 0.0))[4]

        out.append(
            FuxiCppStage17Result(
                name=name,
                path=path,
                mpi_size=mpi_size,
                run_time_s=avg("Run time") / 1000.0,
                run_min_s=mn("Run time") / 1000.0,
                run_max_s=mx("Run time") / 1000.0,
                swin_block_ms=avg("Swin Block"),
                attention_ms=avg("Attention"),
                attention_tiling_ms=avg("Attention Tiling"),
                acquire_qkv_ms=avg("Acquire QKV"),
                rope_ms=avg("RoPE"),
                wo_projection_ms=avg("Wo Projection"),
                mlp_ms=avg("MLP"),
                patch_embed_ms=avg("Patch Embed"),
                const_embed_ms=avg("Const Embed"),
                acquire_embed_ms=avg("Acquire Embed"),
                norm_layer_ms=avg("Norm Layer"),
                pred_layer_ms=avg("Pred Layer"),
            )
        )
    return out


class Svg:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.parts: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            "<defs>",
            "<style>",
            ".title{font:700 24px sans-serif;fill:#172033}",
            ".subtitle{font:13px sans-serif;fill:#475569}",
            ".axis{stroke:#334155;stroke-width:1.2}",
            ".grid{stroke:#cbd5e1;stroke-width:0.8;stroke-dasharray:4 5}",
            ".label{font:12px sans-serif;fill:#334155}",
            ".small{font:11px sans-serif;fill:#64748b}",
            ".legend{font:12px sans-serif;fill:#243044}",
            "</style>",
            "</defs>",
        ]

    def text(self, x: float, y: float, text: str, cls: str = "label", anchor: str = "start") -> None:
        self.parts.append(
            f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}">{html.escape(text)}</text>'
        )

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str,
        stroke: str | None = None,
        opacity: float | None = None,
    ) -> None:
        attrs = [f'x="{x:.1f}"', f'y="{y:.1f}"', f'width="{w:.1f}"', f'height="{h:.1f}"', f'fill="{fill}"']
        if stroke:
            attrs.append(f'stroke="{stroke}"')
        if opacity is not None:
            attrs.append(f'opacity="{opacity:.3f}"')
        self.parts.append("<rect " + " ".join(attrs) + "/>")

    def line(self, x1: float, y1: float, x2: float, y2: float, stroke: str, width: float = 1.4, dash: str | None = None) -> None:
        attrs = [
            f'x1="{x1:.1f}"',
            f'y1="{y1:.1f}"',
            f'x2="{x2:.1f}"',
            f'y2="{y2:.1f}"',
            f'stroke="{stroke}"',
            f'stroke-width="{width:.1f}"',
        ]
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        self.parts.append("<line " + " ".join(attrs) + "/>")

    def polyline(self, points: list[tuple[float, float]], stroke: str, width: float = 2.4) -> None:
        points_s = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        self.parts.append(
            f'<polyline points="{points_s}" fill="none" stroke="{stroke}" stroke-width="{width:.1f}" stroke-linejoin="round" stroke-linecap="round"/>'
        )

    def circle(self, x: float, y: float, r: float, fill: str, stroke: str = "white") -> None:
        self.parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>'
        )

    def save(self, path: Path) -> None:
        self.parts.append("</svg>")
        path.write_text("\n".join(self.parts) + "\n")


def nice_upper(value: float, step: float) -> float:
    return math.ceil(value / step) * step


def draw_y_axis(
    svg: Svg,
    x: float,
    y: float,
    h: float,
    min_v: float,
    max_v: float,
    ticks: int,
    suffix: str,
    grid_w: float,
) -> None:
    svg.line(x, y, x, y + h, "#334155")
    svg.line(x, y + h, x + 1, y + h, "#334155")
    for i in range(ticks + 1):
        v = min_v + (max_v - min_v) * i / ticks
        py = y + h - (v - min_v) / (max_v - min_v) * h
        svg.line(x, py, x + 6, py, "#334155")
        svg.line(x + 6, py, x + grid_w, py, "#cbd5e1", width=0.8, dash="4 5")
        svg.text(x - 8, py + 4, f"{v:.0f}{suffix}", "small", "end")


def plot_phase2(results: list[Phase2Result], output: Path) -> None:
    svg = Svg(1320, 760)
    svg.text(36, 42, "Phase 2D Attention Packing Strategies, 8p NUMA8-15", "title")
    svg.text(36, 66, "Bars compare whole-step wall time and per-block stage composition from pulled logs.", "subtitle")

    wall_x, wall_y, wall_w, wall_h = 80, 120, 540, 430
    stack_x, stack_y, stack_w, stack_h = 720, 120, 540, 430

    wall_min = 55.0
    wall_max = nice_upper(max(r.wall_max_s for r in results), 5.0)
    draw_y_axis(svg, wall_x, wall_y, wall_h, wall_min, wall_max, 5, "s", wall_w)
    svg.text(wall_x + 270, wall_y - 28, "whole step wall time", "label", "middle")

    bar_gap = 24
    group_w = (wall_w - bar_gap * (len(results) - 1)) / len(results)
    avg_color = "#2563eb"
    max_color = "#f97316"
    for i, result in enumerate(results):
        gx = wall_x + 36 + i * (group_w + bar_gap)
        bw = group_w * 0.36
        for j, (value, color, label) in enumerate(
            [(result.wall_avg_s, avg_color, "avg"), (result.wall_max_s, max_color, "max")]
        ):
            x = gx + j * (bw + 5)
            h = (value - wall_min) / (wall_max - wall_min) * wall_h
            svg.rect(x, wall_y + wall_h - h, bw, h, color)
            svg.text(x + bw / 2, wall_y + wall_h - h - 6, f"{value:.1f}", "small", "middle")
        svg.text(gx + bw + 3, wall_y + wall_h + 20, result.name, "small", "middle")
    svg.rect(wall_x + 380, wall_y - 40, 14, 14, avg_color)
    svg.text(wall_x + 400, wall_y - 29, "rank_avg", "legend")
    svg.rect(wall_x + 480, wall_y - 40, 14, 14, max_color)
    svg.text(wall_x + 500, wall_y - 29, "rank_max", "legend")

    stack_max = nice_upper(max(r.block_avg_ms for r in results), 250.0)
    draw_y_axis(svg, stack_x, stack_y, stack_h, 0.0, stack_max, 5, "ms", stack_w)
    svg.text(stack_x + 270, stack_y - 28, "per-block average composition", "label", "middle")
    colors = {
        "attention": "#0f766e",
        "ffn": "#dc2626",
        "other": "#94a3b8",
    }
    for i, result in enumerate(results):
        gx = stack_x + 38 + i * (group_w + bar_gap)
        bw = group_w * 0.58
        other = max(0.0, result.block_avg_ms - result.attn_avg_ms - result.ffn_avg_ms)
        parts = [("attention", result.attn_avg_ms), ("ffn", result.ffn_avg_ms), ("other", other)]
        y_cursor = stack_y + stack_h
        for name, value in parts:
            h = value / stack_max * stack_h
            y_cursor -= h
            svg.rect(gx, y_cursor, bw, h, colors[name])
        svg.text(gx + bw / 2, stack_y + stack_h + 20, result.name, "small", "middle")
        svg.text(gx + bw / 2, y_cursor - 6, f"{result.block_avg_ms:.0f}", "small", "middle")
    legend_x = stack_x + 330
    for idx, name in enumerate(["attention", "ffn", "other"]):
        svg.rect(legend_x + idx * 84, stack_y - 40, 14, 14, colors[name])
        svg.text(legend_x + idx * 84 + 20, stack_y - 29, name, "legend")

    best = min(results, key=lambda r: r.wall_avg_s)
    base = results[0]
    speedup = (base.wall_avg_s - best.wall_avg_s) / base.wall_avg_s * 100.0
    svg.text(80, 626, f"Best avg wall: {best.name} = {best.wall_avg_s:.2f}s, {speedup:.1f}% faster than materialized.", "label")
    svg.text(80, 650, "B2 prepack regresses: reducing K/V pack alone is not enough if producer-side writes damage locality.", "label")
    svg.text(80, 674, "Existing layout diagrams: phase2d_flash_attention.svg and phase2d_pack_layout.svg.", "small")
    svg.save(output)


def plot_phase3_wall(results: list[Phase3Result], output: Path) -> None:
    svg = Svg(1180, 680)
    svg.text(36, 42, "Phase 3A FFN tile_rows Sweep, 8p NUMA8-15", "title")
    svg.text(36, 66, "B3 FlashAttention + HBM workspace; min/max bars show rank spread.", "subtitle")

    x0, y0, w, h = 96, 120, 960, 400
    y_min = 55.0
    y_max = nice_upper(max(r.wall_max_s for r in results), 5.0)
    draw_y_axis(svg, x0, y0, h, y_min, y_max, 5, "s", w)
    svg.line(x0, y0 + h, x0 + w, y0 + h, "#334155")

    n = len(results)
    step = w / (n - 1)
    avg_points = []
    max_points = []
    min_points = []
    for i, result in enumerate(results):
        x = x0 + i * step
        def py(value: float) -> float:
            return y0 + h - (value - y_min) / (y_max - y_min) * h
        min_y = py(result.wall_min_s)
        max_y = py(result.wall_max_s)
        avg_y = py(result.wall_avg_s)
        svg.line(x, min_y, x, max_y, "#94a3b8", width=5.0)
        svg.line(x - 9, min_y, x + 9, min_y, "#64748b", width=1.4)
        svg.line(x - 9, max_y, x + 9, max_y, "#64748b", width=1.4)
        avg_points.append((x, avg_y))
        max_points.append((x, max_y))
        min_points.append((x, min_y))
        svg.text(x, y0 + h + 24, str(result.tile_rows), "label", "middle")
        svg.text(x, avg_y - 10, f"{result.wall_avg_s:.1f}s", "small", "middle")
    svg.polyline(avg_points, "#2563eb", width=3.0)
    for x, y in avg_points:
        svg.circle(x, y, 5.0, "#2563eb")
    svg.text(x0 + w / 2, y0 + h + 54, "tile_rows", "label", "middle")
    svg.rect(750, 92, 16, 16, "#94a3b8", opacity=0.7)
    svg.text(774, 105, "rank min/max", "legend")
    svg.line(880, 100, 920, 100, "#2563eb", width=3.0)
    svg.circle(900, 100, 5.0, "#2563eb")
    svg.text(930, 105, "rank_avg", "legend")

    best = min(results, key=lambda r: r.wall_avg_s)
    worst = max(results, key=lambda r: r.wall_avg_s)
    delta = (worst.wall_avg_s - best.wall_avg_s) / worst.wall_avg_s * 100.0
    svg.text(96, 595, f"Best avg wall: tile_rows={best.tile_rows}, {best.wall_avg_s:.2f}s.", "label")
    svg.text(96, 619, f"tile_rows={worst.tile_rows} is slowest; best vs slowest improves {delta:.1f}%.", "label")
    svg.text(96, 643, "512/768/1024 are close; 256 is clearly too small and pays more packing/loop overhead.", "small")
    svg.save(output)


def plot_phase3_components(results: list[Phase3Result], output: Path) -> None:
    svg = Svg(1180, 720)
    svg.text(36, 42, "Phase 3A FFN Component Breakdown by tile_rows", "title")
    svg.text(36, 66, "Component values are rank-averaged ffn_timing_summary fields, ms/block.", "subtitle")

    x0, y0, w, h = 96, 120, 960, 420
    max_total = nice_upper(max(r.w1_ms + r.w3_ms + r.gate_ms + r.w2_ms for r in results), 100.0)
    draw_y_axis(svg, x0, y0, h, 0.0, max_total, 5, "ms", w)
    svg.line(x0, y0 + h, x0 + w, y0 + h, "#334155")

    colors = {
        "W1": "#2563eb",
        "W3": "#06b6d4",
        "gate": "#f59e0b",
        "W2": "#dc2626",
    }
    n = len(results)
    band = w / n
    bar_w = band * 0.52
    for i, result in enumerate(results):
        x = x0 + band * i + band * 0.24
        y_cursor = y0 + h
        parts = [("W1", result.w1_ms), ("W3", result.w3_ms), ("gate", result.gate_ms), ("W2", result.w2_ms)]
        for name, value in parts:
            part_h = value / max_total * h
            y_cursor -= part_h
            svg.rect(x, y_cursor, bar_w, part_h, colors[name])
        total = sum(v for _, v in parts)
        svg.text(x + bar_w / 2, y_cursor - 8, f"{total:.0f}", "small", "middle")
        svg.text(x + bar_w / 2, y0 + h + 24, str(result.tile_rows), "label", "middle")
        svg.text(x + bar_w / 2, y0 + h + 44, f"W2 {result.w2_share * 100:.1f}%", "small", "middle")

    legend_x = 672
    for idx, name in enumerate(["W1", "W3", "gate", "W2"]):
        svg.rect(legend_x + idx * 86, 92, 14, 14, colors[name])
        svg.text(legend_x + idx * 86 + 20, 104, name, "legend")
    svg.text(96, 616, "W2 remains the largest FFN component for every tile_rows setting.", "label")
    svg.text(96, 640, "tile_rows=768 has the lowest wall time in this run, but 512/1024 are close enough to need rerun before changing defaults.", "label")
    svg.save(output)


def plot_phase6b_tile_sweep(results: list[Phase6BResult], output: Path) -> None:
    items = [r for r in results if r.mpi_size == 8 and r.sweep == "tile_rows"]
    if not items:
        return
    items = sorted(items, key=lambda r: r.tile_rows)

    svg = Svg(1180, 720)
    svg.text(36, 42, "Phase 6B FFN tile_rows Sweep, 8p NUMA8-15", "title")
    svg.text(36, 66, "Main path: FlashAttention + HBM + FEXPA softmax + FEXPA FFN gate; W2 uses same row tile.", "subtitle")

    x0, y0, w, h = 96, 118, 960, 410
    y_max = nice_upper(max(max(r.ffn_avg_ms, r.w2_ms) for r in items), 100.0)
    draw_y_axis(svg, x0, y0, h, 0.0, y_max, 5, "ms", w)
    svg.line(x0, y0 + h, x0 + w, y0 + h, "#334155")

    n = len(items)
    band = w / n
    bar_w = band * 0.28
    for i, item in enumerate(items):
        cx = x0 + band * i + band / 2
        ffn_h = item.ffn_avg_ms / y_max * h
        w2_h = item.w2_ms / y_max * h
        svg.rect(cx - bar_w - 3, y0 + h - ffn_h, bar_w, ffn_h, "#2563eb")
        svg.rect(cx + 3, y0 + h - w2_h, bar_w, w2_h, "#dc2626")
        svg.text(cx, y0 + h + 24, str(item.tile_rows), "label", "middle")
        svg.text(cx - bar_w / 2 - 3, y0 + h - ffn_h - 8, f"{item.ffn_avg_ms:.0f}", "small", "middle")
        svg.text(cx + bar_w / 2 + 3, y0 + h - w2_h - 8, f"{item.w2_ms:.0f}", "small", "middle")

    svg.rect(750, 92, 14, 14, "#2563eb")
    svg.text(770, 104, "FFN total", "legend")
    svg.rect(870, 92, 14, 14, "#dc2626")
    svg.text(890, 104, "W2", "legend")
    svg.text(x0 + w / 2, y0 + h + 54, "ffn_tile_rows", "label", "middle")

    best_wall = min(items, key=lambda r: r.wall_avg_s)
    best_ffn = min(items, key=lambda r: r.ffn_avg_ms)
    svg.text(96, 612, f"Best wall in this sweep: tile_rows={best_wall.tile_rows}, {best_wall.wall_avg_s:.2f}s rank_avg.", "label")
    svg.text(96, 636, f"Best FFN avg in this sweep: tile_rows={best_ffn.tile_rows}, {best_ffn.ffn_avg_ms:.1f}ms/block.", "label")
    svg.text(96, 660, "Use this chart to decide whether the old 512 default still holds after FEXPA gate.", "small")
    svg.save(output)


def plot_phase6b_w2_sweep(results: list[Phase6BResult], output: Path) -> None:
    items = [r for r in results if r.mpi_size == 8 and r.sweep == "w2_tile_rows"]
    if not items:
        return
    items = sorted(items, key=lambda r: (r.tile_rows, r.w2_tile_rows))

    svg = Svg(1180, 720)
    base_tile = items[0].tile_rows
    svg.text(36, 42, "Phase 6B W2-only row blocking Sweep, 8p NUMA8-15", "title")
    svg.text(36, 66, f"W1/W3/gate tile_rows={base_tile}; only W2 is split after gate.", "subtitle")

    x0, y0, w, h = 96, 118, 960, 410
    y_max = nice_upper(max(max(r.ffn_avg_ms, r.w2_ms) for r in items), 100.0)
    draw_y_axis(svg, x0, y0, h, 0.0, y_max, 5, "ms", w)
    svg.line(x0, y0 + h, x0 + w, y0 + h, "#334155")

    n = len(items)
    band = w / n
    bar_w = band * 0.28
    for i, item in enumerate(items):
        cx = x0 + band * i + band / 2
        ffn_h = item.ffn_avg_ms / y_max * h
        w2_h = item.w2_ms / y_max * h
        svg.rect(cx - bar_w - 3, y0 + h - ffn_h, bar_w, ffn_h, "#0f766e")
        svg.rect(cx + 3, y0 + h - w2_h, bar_w, w2_h, "#dc2626")
        svg.text(cx, y0 + h + 24, str(item.w2_tile_rows), "label", "middle")
        svg.text(cx - bar_w / 2 - 3, y0 + h - ffn_h - 8, f"{item.ffn_avg_ms:.0f}", "small", "middle")
        svg.text(cx + bar_w / 2 + 3, y0 + h - w2_h - 8, f"{item.w2_ms:.0f}", "small", "middle")

    svg.rect(750, 92, 14, 14, "#0f766e")
    svg.text(770, 104, "FFN total", "legend")
    svg.rect(870, 92, 14, 14, "#dc2626")
    svg.text(890, 104, "W2", "legend")
    svg.text(x0 + w / 2, y0 + h + 54, "ffn_w2_tile_rows", "label", "middle")

    best_wall = min(items, key=lambda r: r.wall_avg_s)
    best_w2 = min(items, key=lambda r: r.w2_ms)
    svg.text(96, 612, f"Best wall in this sweep: W2 tile_rows={best_wall.w2_tile_rows}, {best_wall.wall_avg_s:.2f}s rank_avg.", "label")
    svg.text(96, 636, f"Best W2 avg in this sweep: W2 tile_rows={best_w2.w2_tile_rows}, {best_w2.w2_ms:.1f}ms/block.", "label")
    svg.text(96, 660, "If smaller W2 chunks improve W2 but hurt wall, the extra GEMM launch/pack overhead dominates.", "small")
    svg.save(output)


def plot_phase6c_blocked_ffn(results: list[Phase6CResult], output: Path) -> None:
    if not results:
        return

    svg = Svg(1220, 760)
    svg.text(36, 42, "Phase 6C Blocked/Fused FFN hidden-K Prototype", "title")
    svg.text(
        36,
        66,
        "Microbench: block0, 1p NUMA8, DDR. Fused4ZA keeps one streaming worker and uses fast-rational SiLU.",
        "subtitle",
    )

    x0, y0, w, h = 96, 126, 980, 420
    max_total = nice_upper(
        max(
            max(
                r.baseline_total_ms,
                r.blocked_total_ms,
                r.fused_total_ms if r.fused_total_ms is not None else 0.0,
            )
            for r in results
        ),
        100.0,
    )
    draw_y_axis(svg, x0, y0, h, 0.0, max_total, 5, "ms", w)
    svg.line(x0, y0 + h, x0 + w, y0 + h, "#334155")

    colors = {
        "W1": "#2563eb",
        "W3": "#0891b2",
        "gate": "#f59e0b",
        "W2": "#dc2626",
        "fused": "#7c3aed",
    }
    band = w / len(results)
    bar_w = band * 0.15
    for idx, result in enumerate(results):
        group_x = x0 + band * idx + band / 2
        bars = [
            (
                group_x - 1.5 * bar_w - 12,
                "base",
                result.baseline_total_ms,
                [
                    ("W1", result.baseline_w1_ms),
                    ("W3", result.baseline_w3_ms),
                    ("gate", result.baseline_gate_ms),
                    ("W2", result.baseline_w2_ms),
                ],
                "#334155",
            ),
            (
                group_x - 0.5 * bar_w,
                "blocked",
                result.blocked_total_ms,
                [
                    ("W1", result.blocked_w1_ms),
                    ("W3", result.blocked_w3_ms),
                    ("gate", result.blocked_gate_ms),
                    ("W2", result.blocked_w2_ms),
                ],
                "#0f766e",
            ),
        ]
        if result.fused_total_ms is not None:
            bars.append(
                (
                    group_x + 0.5 * bar_w + 12,
                    "fused4za",
                    result.fused_total_ms,
                    [("fused", result.fused_total_ms)],
                    "#7c3aed",
                )
            )
        for x, label, total, parts, label_color in bars:
            y_cursor = y0 + h
            for part_name, value in parts:
                part_h = value / max_total * h
                y_cursor -= part_h
                svg.rect(x, y_cursor, bar_w, part_h, colors[part_name])
            svg.text(x + bar_w / 2, y_cursor - 8, f"{total:.0f}", "small", "middle")
            svg.text(x + bar_w / 2, y0 + h + 24, label, "small", "middle")
            svg.line(x, y0 + h + 30, x + bar_w, y0 + h + 30, label_color, 2.0)

        svg.text(group_x, y0 + h + 54, f"K={result.k_tile}", "label", "middle")
        if result.fused_speedup_vs_baseline is not None:
            svg.text(
                group_x,
                y0 + h + 74,
                f"B {result.speedup:.2f}x / F {result.fused_speedup_vs_baseline:.2f}x",
                "small",
                "middle",
            )
        else:
            svg.text(group_x, y0 + h + 74, f"B {result.speedup:.2f}x", "small", "middle")

    legend_x = 700
    for i, name in enumerate(["W1", "W3", "gate", "W2", "fused"]):
        svg.rect(legend_x + i * 86, 94, 14, 14, colors[name])
        svg.text(legend_x + i * 86 + 20, 106, name, "legend")

    best = max(results, key=lambda r: r.fused_speedup_vs_baseline if r.fused_speedup_vs_baseline is not None else r.speedup)
    scratch_mib = (best.scratch_gate_pair_kib + best.scratch_c_accum_kib) * 36.0 / 1024.0
    if best.fused_total_ms is not None:
        best_line = (
            f"Best: K={best.k_tile}, fused4za {best.fused_total_ms:.1f} ms vs baseline "
            f"{best.baseline_total_ms:.1f} ms, speedup {best.fused_speedup_vs_baseline:.2f}x."
        )
        correctness_line = (
            f"Fused4ZA uses fast-rational SiLU: rmse/ref_std {best.fused_rmse_ref_std_pct:.6f}%, "
            f"nonfinite={best.fused_nonfinite}."
        )
        interpretation_line = (
            "Interpretation: fused streaming removes helper boundaries and Gate row-major materialization, "
            "but is an approximate-SiLU ablation."
        )
    else:
        best_line = (
            f"Best in this run: K={best.k_tile}, blocked {best.blocked_total_ms:.1f} ms vs baseline "
            f"{best.baseline_total_ms:.1f} ms, speedup {best.speedup:.2f}x."
        )
        correctness_line = (
            f"Correctness unchanged: blocked rmse/ref_std {best.blocked_rmse_ref_std_pct:.6f}%, "
            f"nonfinite={best.blocked_nonfinite}."
        )
        interpretation_line = "Interpretation: smaller K increases repeated SME helper calls; K=1024 is the best Phase6C-A prototype point."
    svg.text(
        96,
        642,
        best_line,
        "label",
    )
    svg.text(
        96,
        668,
        correctness_line,
        "label",
    )
    svg.text(
        96,
        694,
        f"Blocked scratch at K={best.k_tile}: {(best.scratch_gate_pair_kib + best.scratch_c_accum_kib):.0f} KiB/thread, about {scratch_mib:.1f} MiB for 36 threads.",
        "label",
    )
    svg.text(
        96,
        720,
        interpretation_line,
        "small",
    )
    svg.save(output)


def plot_phase3b(results: list[Phase3BResult], output: Path) -> None:
    if not results:
        return
    svg = Svg(1180, 720)
    svg.text(36, 42, "Phase 3B W2 gate-pack Fusion, 8p NUMA8-15", "title")
    svg.text(36, 66, "B3 FlashAttention + HBM workspace + tile_rows=512; lower is better.", "subtitle")

    x0, y0, w, h = 96, 120, 440, 400
    y_min = 58.0
    y_max = nice_upper(max(item.wall_max_s for item in results), 2.0)
    draw_y_axis(svg, x0, y0, h, y_min, y_max, 4, "s", w)
    svg.line(x0, y0 + h, x0 + w, y0 + h, "#334155")
    bar_w = 70
    colors = ["#2563eb", "#0f766e"]
    for i, item in enumerate(results):
        x = x0 + 120 + i * 170
        def py(value: float) -> float:
            return y0 + h - (value - y_min) / (y_max - y_min) * h
        svg.line(x + bar_w / 2, py(item.wall_min_s), x + bar_w / 2, py(item.wall_max_s), "#94a3b8", width=5.0)
        bar_h = (item.wall_avg_s - y_min) / (y_max - y_min) * h
        svg.rect(x, y0 + h - bar_h, bar_w, bar_h, colors[i % len(colors)])
        svg.text(x + bar_w / 2, y0 + h - bar_h - 8, f"{item.wall_avg_s:.2f}s", "small", "middle")
        svg.text(x + bar_w / 2, y0 + h + 24, item.name, "label", "middle")
    svg.text(x0 + w / 2, y0 - 28, "whole step wall time", "label", "middle")

    sx, sy, sw, sh = 660, 120, 420, 400
    max_total = nice_upper(max(item.w1_ms + item.w3_ms + item.gate_ms + item.w2_ms for item in results), 100.0)
    draw_y_axis(svg, sx, sy, sh, 0.0, max_total, 5, "ms", sw)
    svg.line(sx, sy + sh, sx + sw, sy + sh, "#334155")
    comp_colors = {
        "W1": "#2563eb",
        "W3": "#06b6d4",
        "gate": "#f59e0b",
        "W2": "#dc2626",
    }
    for i, item in enumerate(results):
        x = sx + 105 + i * 170
        y_cursor = sy + sh
        for name, value in [("W1", item.w1_ms), ("W3", item.w3_ms), ("gate", item.gate_ms), ("W2", item.w2_ms)]:
            part_h = value / max_total * sh
            y_cursor -= part_h
            svg.rect(x, y_cursor, bar_w, part_h, comp_colors[name])
        svg.text(x + bar_w / 2, y_cursor - 8, f"{item.ffn_avg_ms:.0f}", "small", "middle")
        svg.text(x + bar_w / 2, sy + sh + 24, item.name, "label", "middle")
    svg.text(sx + sw / 2, sy - 28, "FFN component timing, ms/block", "label", "middle")
    for idx, name in enumerate(["W1", "W3", "gate", "W2"]):
        lx = sx + 60 + idx * 82
        svg.rect(lx, sy + sh + 58, 14, 14, comp_colors[name])
        svg.text(lx + 20, sy + sh + 70, name, "legend")

    if len(results) >= 2:
        base, fused = results[0], results[1]
        wall_delta = base.wall_avg_s - fused.wall_avg_s
        ffn_delta = base.ffn_avg_ms - fused.ffn_avg_ms
        gate_delta = base.gate_ms - fused.gate_ms
        w2_delta = base.w2_ms - fused.w2_ms
        svg.text(96, 620, f"Wall delta: {wall_delta:+.3f}s, FFN delta: {ffn_delta:+.1f} ms/block.", "label")
        svg.text(96, 644, f"Gate improves {gate_delta:+.1f} ms/block, but W2 changes {w2_delta:+.1f} ms/block.", "label")
        svg.text(96, 668, "Conclusion: current gate-pack removes gate packing cost but does not reduce W2 GEMM bottleneck.", "small")
    svg.save(output)


def plot_phase3c(results: list[Phase3CResult], output: Path) -> None:
    if not results:
        return
    svg = Svg(1180, 760)
    svg.text(36, 42, "Phase 3C FFN Packed Weight HBM Staging, 8p NUMA8-15", "title")
    svg.text(36, 66, "B3 FlashAttention + HBM workspace + tile_rows=512; staging copy time is included in block_chain.", "subtitle")

    x0, y0, w, h = 96, 120, 440, 400
    y_min = max(0.0, math.floor((min(item.wall_min_s for item in results) - 1.0) / 2.0) * 2.0)
    y_max = nice_upper(max(item.wall_max_s for item in results), 2.0)
    draw_y_axis(svg, x0, y0, h, y_min, y_max, 4, "s", w)
    svg.line(x0, y0 + h, x0 + w, y0 + h, "#334155")
    bar_w = 70
    colors = ["#2563eb", "#7c3aed"]
    for i, item in enumerate(results):
        x = x0 + 120 + i * 170

        def py(value: float) -> float:
            return y0 + h - (value - y_min) / (y_max - y_min) * h

        svg.line(x + bar_w / 2, py(item.wall_min_s), x + bar_w / 2, py(item.wall_max_s), "#94a3b8", width=5.0)
        bar_h = (item.wall_avg_s - y_min) / (y_max - y_min) * h
        svg.rect(x, y0 + h - bar_h, bar_w, bar_h, colors[i % len(colors)])
        svg.text(x + bar_w / 2, y0 + h - bar_h - 8, f"{item.wall_avg_s:.2f}s", "small", "middle")
        svg.text(x + bar_w / 2, y0 + h + 24, item.name, "label", "middle")
    svg.text(x0 + w / 2, y0 - 28, "whole step wall time", "label", "middle")

    sx, sy, sw, sh = 660, 120, 420, 400
    max_total = nice_upper(
        max(item.w1_ms + item.w3_ms + item.gate_ms + item.w2_ms + item.stage_ms / 30.0 for item in results),
        100.0,
    )
    draw_y_axis(svg, sx, sy, sh, 0.0, max_total, 5, "ms", sw)
    svg.line(sx, sy + sh, sx + sw, sy + sh, "#334155")
    comp_colors = {
        "stage": "#7c3aed",
        "W1": "#2563eb",
        "W3": "#06b6d4",
        "gate": "#f59e0b",
        "W2": "#dc2626",
    }
    for i, item in enumerate(results):
        x = sx + 105 + i * 170
        y_cursor = sy + sh
        stage_per_block = item.stage_ms / 30.0
        for name, value in [
            ("stage", stage_per_block),
            ("W1", item.w1_ms),
            ("W3", item.w3_ms),
            ("gate", item.gate_ms),
            ("W2", item.w2_ms),
        ]:
            part_h = value / max_total * sh
            y_cursor -= part_h
            svg.rect(x, y_cursor, bar_w, part_h, comp_colors[name])
        svg.text(x + bar_w / 2, y_cursor - 8, f"{item.ffn_avg_ms + stage_per_block:.0f}", "small", "middle")
        svg.text(x + bar_w / 2, sy + sh + 24, item.name, "label", "middle")
    svg.text(sx + sw / 2, sy - 28, "FFN components + staging copy, ms/block", "label", "middle")
    for idx, name in enumerate(["stage", "W1", "W3", "gate", "W2"]):
        lx = sx + 16 + idx * 78
        svg.rect(lx, sy + sh + 58, 14, 14, comp_colors[name])
        svg.text(lx + 20, sy + sh + 70, name, "legend")

    if len(results) >= 2:
        base, staged = results[0], results[1]
        wall_delta = base.wall_avg_s - staged.wall_avg_s
        ffn_delta = base.ffn_avg_ms - staged.ffn_avg_ms
        w2_delta = base.w2_ms - staged.w2_ms
        svg.text(96, 620, f"Wall delta: {wall_delta:+.3f}s, FFN delta: {ffn_delta:+.1f} ms/block.", "label")
        svg.text(96, 644, f"W2 delta: {w2_delta:+.1f} ms/block; staging copy cost: {staged.stage_ms:.1f} ms/step.", "label")
        svg.text(96, 668, "If W1/W3/W2 fall more than staging cost, weight B reads were DDR-bandwidth sensitive.", "small")
        svg.text(96, 692, "If not, FFN is dominated by compute/kernel locality rather than packed-weight placement.", "small")
    svg.save(output)


def plot_phase3d(results: list[Phase3DResult], output: Path) -> None:
    if not results:
        return
    svg = Svg(1260, 800)
    svg.text(36, 42, "Phase 3D FFN Weight Prefetch, 8p NUMA8-15", "title")
    svg.text(36, 66, "Prefetch-sync uses double HBM buffers, but submit is still synchronous memcpy; speedup is expected only after real async backend.", "subtitle")

    x0, y0, w, h = 96, 120, 500, 420
    y_min = max(0.0, math.floor((min(item.wall_min_s for item in results) - 1.0) / 2.0) * 2.0)
    y_max = nice_upper(max(item.wall_max_s for item in results), 2.0)
    draw_y_axis(svg, x0, y0, h, y_min, y_max, 4, "s", w)
    svg.line(x0, y0 + h, x0 + w, y0 + h, "#334155")
    colors = {
        "baseline": "#2563eb",
        "syncstage": "#7c3aed",
        "prefetchsync": "#0f766e",
    }
    bar_w = 72
    step = w / max(1, len(results))
    for i, item in enumerate(results):
        x = x0 + 64 + i * step

        def py(value: float) -> float:
            return y0 + h - (value - y_min) / (y_max - y_min) * h

        svg.line(x + bar_w / 2, py(item.wall_min_s), x + bar_w / 2, py(item.wall_max_s), "#94a3b8", width=5.0)
        bar_h = (item.wall_avg_s - y_min) / (y_max - y_min) * h
        svg.rect(x, y0 + h - bar_h, bar_w, bar_h, colors.get(item.name, "#475569"))
        svg.text(x + bar_w / 2, y0 + h - bar_h - 8, f"{item.wall_avg_s:.2f}s", "small", "middle")
        svg.text(x + bar_w / 2, y0 + h + 24, item.name, "label", "middle")
    svg.text(x0 + w / 2, y0 - 28, "whole step wall time", "label", "middle")

    sx, sy, sw, sh = 720, 120, 430, 420
    max_total = nice_upper(
        max(item.w1_ms + item.w3_ms + item.gate_ms + item.w2_ms + item.stage_ms / 30.0 for item in results),
        100.0,
    )
    draw_y_axis(svg, sx, sy, sh, 0.0, max_total, 5, "ms", sw)
    svg.line(sx, sy + sh, sx + sw, sy + sh, "#334155")
    comp_colors = {
        "stage": "#7c3aed",
        "W1": "#2563eb",
        "W3": "#06b6d4",
        "gate": "#f59e0b",
        "W2": "#dc2626",
    }
    step2 = sw / max(1, len(results))
    for i, item in enumerate(results):
        x = sx + 52 + i * step2
        y_cursor = sy + sh
        stage_per_block = item.stage_ms / 30.0
        for name, value in [
            ("stage", stage_per_block),
            ("W1", item.w1_ms),
            ("W3", item.w3_ms),
            ("gate", item.gate_ms),
            ("W2", item.w2_ms),
        ]:
            part_h = value / max_total * sh
            y_cursor -= part_h
            svg.rect(x, y_cursor, bar_w, part_h, comp_colors[name])
        svg.text(x + bar_w / 2, y_cursor - 8, f"{item.ffn_avg_ms + stage_per_block:.0f}", "small", "middle")
        svg.text(x + bar_w / 2, sy + sh + 24, item.name, "label", "middle")
    svg.text(sx + sw / 2, sy - 28, "FFN components + staging/prefetch copy, ms/block", "label", "middle")
    for idx, name in enumerate(["stage", "W1", "W3", "gate", "W2"]):
        lx = sx + 20 + idx * 78
        svg.rect(lx, sy + sh + 58, 14, 14, comp_colors[name])
        svg.text(lx + 20, sy + sh + 70, name, "legend")

    prefetch_items = [item for item in results if item.weight_prefetch]
    if prefetch_items:
        sync_items = [item for item in prefetch_items if not item.weight_prefetch_async]
        async_items = [item for item in prefetch_items if item.weight_prefetch_async]
        if sync_items:
            item = sync_items[0]
            svg.text(96, 638, f"Prefetch-sync submit={item.prefetch_submit_ms:.1f} ms/step, wait={item.prefetch_wait_ms:.3f} ms/step, sync_copy={item.prefetch_sync_copy_ms:.1f} ms/step.", "label")
        if async_items:
            item = async_items[0]
            svg.text(96, 662, f"Prefetch-async submit={item.prefetch_submit_ms:.3f} ms/step, wait={item.prefetch_wait_ms:.1f} ms/step, async_copy={item.prefetch_async_copy_ms:.1f} ms/step.", "label")
        else:
            svg.text(96, 662, "Because submit currently performs memcpy immediately, this chart validates lifecycle/timing, not async overlap.", "label")
    if len(results) >= 2:
        base = results[0]
        best = min(results, key=lambda item: item.wall_avg_s)
        delta = base.wall_avg_s - best.wall_avg_s
        svg.text(96, 706, f"Best vs baseline wall delta: {delta:+.3f}s. Real KUPL async should target hiding the copy portion without stealing CPU.", "small")
    svg.save(output)


def plot_phase3e(results: list[Phase3EResult], output: Path) -> None:
    if not results:
        return
    svg = Svg(1400, 900)
    svg.text(36, 42, "Phase 3E Attention Packed Weight HBM Staging, 8p NUMA8-15", "title")
    svg.text(
        36,
        66,
        "Attention staging speeds up QKV/Wo projections, but final wall gain is limited by attention core and FFN interaction.",
        "subtitle",
    )

    # Panel A: whole-step wall time.
    x0, y0, w, h = 96, 124, 500, 360
    y_min = max(0.0, math.floor((min(item.wall_min_s for item in results) - 2.0) / 5.0) * 5.0)
    y_max = nice_upper(max(item.wall_max_s for item in results), 5.0)
    draw_y_axis(svg, x0, y0, h, y_min, y_max, 5, "s", w)
    svg.line(x0, y0 + h, x0 + w, y0 + h, "#334155")
    wall_colors = {
        "baseline": "#2563eb",
        "ffnstage": "#7c3aed",
        "attnstage": "#0f766e",
        "combo": "#ea580c",
    }
    bar_w = 64
    step = w / max(1, len(results))
    for i, item in enumerate(results):
        x = x0 + 42 + i * step

        def py(value: float) -> float:
            return y0 + h - (value - y_min) / (y_max - y_min) * h

        svg.line(x + bar_w / 2, py(item.wall_min_s), x + bar_w / 2, py(item.wall_max_s), "#94a3b8", width=5.0)
        svg.line(x + bar_w / 2 - 9, py(item.wall_min_s), x + bar_w / 2 + 9, py(item.wall_min_s), "#64748b", width=1.2)
        svg.line(x + bar_w / 2 - 9, py(item.wall_max_s), x + bar_w / 2 + 9, py(item.wall_max_s), "#64748b", width=1.2)
        bar_h = (item.wall_avg_s - y_min) / (y_max - y_min) * h
        svg.rect(x, y0 + h - bar_h, bar_w, bar_h, wall_colors.get(item.name, "#475569"))
        svg.text(x + bar_w / 2, y0 + h - bar_h - 8, f"{item.wall_avg_s:.1f}s", "small", "middle")
        svg.text(x + bar_w / 2, y0 + h + 24, item.name, "label", "middle")
    svg.text(x0 + w / 2, y0 - 28, "whole-step wall time", "label", "middle")
    svg.text(x0 + 324, y0 - 28, "bar=rank_avg, whisker=min/max", "small")

    # Panel B: attention substage stack.
    ax, ay, aw, ah = 740, 124, 530, 360
    attn_total_max = nice_upper(
        max(
            item.attention_stage_ms / 30.0
            + item.attention_projection_ms
            + item.attention_rope_pack_ms
            + item.attention_core_ms
            + item.attention_wo_total_ms
            for item in results
        ),
        100.0,
    )
    draw_y_axis(svg, ax, ay, ah, 0.0, attn_total_max, 5, "ms", aw)
    svg.line(ax, ay + ah, ax + aw, ay + ah, "#334155")
    attn_colors = {
        "stage": "#a855f7",
        "QKV": "#2563eb",
        "RoPE": "#f59e0b",
        "core": "#0f766e",
        "Wo": "#dc2626",
    }
    step2 = aw / max(1, len(results))
    for i, item in enumerate(results):
        x = ax + 48 + i * step2
        y_cursor = ay + ah
        parts = [
            ("stage", item.attention_stage_ms / 30.0),
            ("QKV", item.attention_projection_ms),
            ("RoPE", item.attention_rope_pack_ms),
            ("core", item.attention_core_ms),
            ("Wo", item.attention_wo_total_ms),
        ]
        for name, value in parts:
            part_h = value / attn_total_max * ah
            y_cursor -= part_h
            svg.rect(x, y_cursor, bar_w, part_h, attn_colors[name])
        total = sum(value for _, value in parts)
        svg.text(x + bar_w / 2, y_cursor - 8, f"{total:.0f}", "small", "middle")
        svg.text(x + bar_w / 2, ay + ah + 24, item.name, "label", "middle")
    svg.text(ax + aw / 2, ay - 28, "attention components, ms/block", "label", "middle")
    for idx, name in enumerate(["stage", "QKV", "RoPE", "core", "Wo"]):
        lx = ax + 42 + idx * 82
        svg.rect(lx, ay + ah + 58, 14, 14, attn_colors[name])
        svg.text(lx + 20, ay + ah + 70, name, "legend")

    # Panel C: FFN substage stack.
    fx, fy, fw, fh = 96, 602, 1174, 210
    ffn_total_max = nice_upper(
        max(
            item.ffn_stage_ms / 30.0 + item.ffn_w1_ms + item.ffn_w3_ms + item.ffn_gate_ms + item.ffn_w2_ms
            for item in results
        ),
        200.0,
    )
    draw_y_axis(svg, fx, fy, fh, 0.0, ffn_total_max, 4, "ms", fw)
    svg.line(fx, fy + fh, fx + fw, fy + fh, "#334155")
    ffn_colors = {
        "stage": "#a855f7",
        "W1": "#2563eb",
        "W3": "#06b6d4",
        "gate": "#f59e0b",
        "W2": "#dc2626",
    }
    f_step = fw / max(1, len(results))
    f_bar_w = 98
    for i, item in enumerate(results):
        x = fx + 88 + i * f_step
        y_cursor = fy + fh
        parts = [
            ("stage", item.ffn_stage_ms / 30.0),
            ("W1", item.ffn_w1_ms),
            ("W3", item.ffn_w3_ms),
            ("gate", item.ffn_gate_ms),
            ("W2", item.ffn_w2_ms),
        ]
        for name, value in parts:
            part_h = value / ffn_total_max * fh
            y_cursor -= part_h
            svg.rect(x, y_cursor, f_bar_w, part_h, ffn_colors[name])
        total = sum(value for _, value in parts)
        svg.text(x + f_bar_w / 2, y_cursor - 8, f"{total:.0f}", "small", "middle")
        svg.text(x + f_bar_w / 2, fy + fh + 24, item.name, "label", "middle")
    svg.text(fx + fw / 2, fy - 28, "FFN components + staging copy, ms/block", "label", "middle")
    for idx, name in enumerate(["stage", "W1", "W3", "gate", "W2"]):
        lx = fx + 780 + idx * 78
        svg.rect(lx, fy - 18, 14, 14, ffn_colors[name])
        svg.text(lx + 20, fy - 6, name, "legend")

    by_name = {item.name: item for item in results}
    ffnstage = by_name.get("ffnstage")
    combo = by_name.get("combo")
    if ffnstage and combo:
        wall_delta = ffnstage.wall_avg_s - combo.wall_avg_s
        qkv_delta = ffnstage.attention_projection_ms - combo.attention_projection_ms
        wo_delta = ffnstage.attention_wo_projection_ms - combo.attention_wo_projection_ms
        ffn_delta = combo.ffn_avg_ms - ffnstage.ffn_avg_ms
        rankmax_delta = ffnstage.wall_max_s - combo.wall_max_s
        svg.text(
            96,
            858,
            f"ffnstage -> combo: wall avg improves {wall_delta:.3f}s, rank max improves {rankmax_delta:.3f}s.",
            "label",
        )
        svg.text(
            610,
            858,
            f"Projection saves {(qkv_delta + wo_delta):.1f} ms/block (QKV {qkv_delta:.1f}, Wo {wo_delta:.1f}); FFN regresses {ffn_delta:.1f} ms/block.",
            "label",
        )
    svg.save(output)


def plot_phase4a(
    phase4a: list[Phase4AResult],
    fuxicpp: list[FuxiCppStage17Result],
    output: Path,
) -> None:
    if not phase4a:
        return
    svg = Svg(1440, 920)
    svg.text(36, 42, "Phase 4A Attention Core Detail and FuxiCpp Stage17 Comparison", "title")
    svg.text(
        36,
        66,
        "Nova FlashAttention core is softmax-dominated; compared with FuxiCpp Stage17, Nova's weak links are FFN and patch embed.",
        "subtitle",
    )

    nova1 = next((item for item in phase4a if item.name == "Nova 1p"), None)
    nova8 = next((item for item in phase4a if item.name == "Nova 8p"), None)
    cpp1 = next((item for item in fuxicpp if item.name == "FuxiCpp17A 1p"), None)
    cpp16 = next((item for item in fuxicpp if item.name == "FuxiCpp17A 16p"), None)

    # Panel A: whole-step stage composition.
    cases: list[tuple[str, float, float, float, float, float]] = []
    if nova1 is not None:
        other = max(
            0.0,
            nova1.wall_avg_s * 1000.0
            - nova1.block_chain_ms
            - nova1.patch_embed_ms
            - nova1.const_embed_ms
            - nova1.deconv_ms,
        )
        cases.append(("Nova 1p", nova1.wall_avg_s, nova1.block_chain_ms, nova1.patch_embed_ms + nova1.const_embed_ms, nova1.deconv_ms, other))
    if nova8 is not None:
        other = max(
            0.0,
            nova8.wall_avg_s * 1000.0
            - nova8.block_chain_ms
            - nova8.patch_embed_ms
            - nova8.const_embed_ms
            - nova8.deconv_ms,
        )
        cases.append(("Nova 8p", nova8.wall_avg_s, nova8.block_chain_ms, nova8.patch_embed_ms + nova8.const_embed_ms, nova8.deconv_ms, other))
    if cpp1 is not None:
        block_chain = cpp1.swin_block_ms * 30.0
        embed = cpp1.patch_embed_ms + cpp1.const_embed_ms + cpp1.acquire_embed_ms + cpp1.norm_layer_ms
        pred = cpp1.pred_layer_ms
        other = max(0.0, cpp1.run_time_s * 1000.0 - block_chain - embed - pred)
        cases.append(("Cpp17A 1p", cpp1.run_time_s, block_chain, embed, pred, other))
    if cpp16 is not None:
        block_chain = cpp16.swin_block_ms * 30.0
        embed = cpp16.patch_embed_ms + cpp16.const_embed_ms + cpp16.acquire_embed_ms + cpp16.norm_layer_ms
        pred = cpp16.pred_layer_ms
        other = max(0.0, cpp16.run_time_s * 1000.0 - block_chain - embed - pred)
        cases.append(("Cpp17A 16p", cpp16.run_time_s, block_chain, embed, pred, other))

    x0, y0, w, h = 92, 120, 520, 360
    y_max = nice_upper(max(case[1] for case in cases), 10.0) if cases else 60.0
    draw_y_axis(svg, x0, y0, h, 0.0, y_max, 5, "s", w)
    svg.line(x0, y0 + h, x0 + w, y0 + h, "#334155")
    stage_colors = {
        "block": "#0f766e",
        "embed": "#2563eb",
        "pred": "#ea580c",
        "other": "#94a3b8",
    }
    bar_w = 68
    step = w / max(1, len(cases))
    for i, (name, wall_s, block_ms, embed_ms, pred_ms, other_ms) in enumerate(cases):
        x = x0 + 38 + i * step
        y_cursor = y0 + h
        for part, value_ms in [
            ("other", other_ms),
            ("pred", pred_ms),
            ("embed", embed_ms),
            ("block", block_ms),
        ]:
            part_h = (value_ms / 1000.0) / y_max * h
            y_cursor -= part_h
            svg.rect(x, y_cursor, bar_w, part_h, stage_colors[part])
        svg.text(x + bar_w / 2, y_cursor - 8, f"{wall_s:.1f}s", "small", "middle")
        svg.text(x + bar_w / 2, y0 + h + 22, name, "small", "middle")
    svg.text(x0 + w / 2, y0 - 28, "whole-step composition", "label", "middle")
    for idx, (key, label) in enumerate([("block", "Swin blocks"), ("embed", "embed"), ("pred", "pred/deconv"), ("other", "other")]):
        lx = x0 + 110 + idx * 100
        svg.rect(lx, y0 + h + 50, 14, 14, stage_colors[key])
        svg.text(lx + 20, y0 + h + 62, label, "legend")

    # Panel B: Nova FlashAttention core detail.
    core_cases = [item for item in phase4a if item.name in {"Nova 1p", "Nova 8p"}]
    cx, cy, cw, ch = 760, 120, 520, 360
    core_y_max = nice_upper(max(item.core_wall_ms for item in core_cases), 100.0) if core_cases else 600.0
    draw_y_axis(svg, cx, cy, ch, 0.0, core_y_max, 5, "ms", cw)
    svg.line(cx, cy + ch, cx + cw, cy + ch, "#334155")
    core_colors = {
        "pack": "#2563eb",
        "QK": "#06b6d4",
        "softmax": "#dc2626",
        "PV": "#f59e0b",
        "gap": "#94a3b8",
    }
    step2 = cw / max(1, len(core_cases))
    bar_w2 = 96
    for i, item in enumerate(core_cases):
        x = cx + 110 + i * step2
        gap = max(
            0.0,
            item.core_wall_ms
            - item.core_input_pack_ms
            - item.core_qk_ms
            - item.core_softmax_ms
            - item.core_pv_ms,
        )
        y_cursor = cy + ch
        for part, value in [
            ("gap", gap),
            ("PV", item.core_pv_ms),
            ("QK", item.core_qk_ms),
            ("pack", item.core_input_pack_ms),
            ("softmax", item.core_softmax_ms),
        ]:
            part_h = value / core_y_max * ch
            y_cursor -= part_h
            svg.rect(x, y_cursor, bar_w2, part_h, core_colors[part])
        svg.text(x + bar_w2 / 2, y_cursor - 8, f"{item.core_wall_ms:.0f}", "small", "middle")
        svg.text(x + bar_w2 / 2, cy + ch + 22, item.name, "label", "middle")
    svg.text(cx + cw / 2, cy - 28, "Nova attention core detail, ms/block", "label", "middle")
    for idx, (key, label) in enumerate([("softmax", "online softmax"), ("pack", "pack"), ("QK", "QK"), ("PV", "PV"), ("gap", "gap")]):
        lx = cx + 48 + idx * 94
        svg.rect(lx, cy + ch + 50, 14, 14, core_colors[key])
        svg.text(lx + 20, cy + ch + 62, label, "legend")

    # Panel C: per-block SwinBlock comparison, 1p.
    sx, sy, sw, sh = 92, 620, 1188, 210
    swin_cases: list[tuple[str, float, float, float, float]] = []
    if nova1 is not None:
        block_ms = nova1.block_chain_ms / 30.0
        other = max(0.0, block_ms - nova1.attention_avg_ms - nova1.ffn_avg_ms)
        swin_cases.append(("Nova 1p", block_ms, nova1.attention_avg_ms, nova1.ffn_avg_ms, other))
    if cpp1 is not None:
        other = max(0.0, cpp1.swin_block_ms - cpp1.attention_ms - cpp1.mlp_ms)
        swin_cases.append(("Cpp17A 1p", cpp1.swin_block_ms, cpp1.attention_ms, cpp1.mlp_ms, other))
    if nova8 is not None:
        block_ms = nova8.block_chain_ms / 30.0
        other = max(0.0, block_ms - nova8.attention_avg_ms - nova8.ffn_avg_ms)
        swin_cases.append(("Nova 8p", block_ms, nova8.attention_avg_ms, nova8.ffn_avg_ms, other))
    if cpp16 is not None:
        other = max(0.0, cpp16.swin_block_ms - cpp16.attention_ms - cpp16.mlp_ms)
        swin_cases.append(("Cpp17A 16p", cpp16.swin_block_ms, cpp16.attention_ms, cpp16.mlp_ms, other))
    swin_y_max = nice_upper(max(item[1] for item in swin_cases), 500.0) if swin_cases else 2000.0
    draw_y_axis(svg, sx, sy, sh, 0.0, swin_y_max, 4, "ms", sw)
    svg.line(sx, sy + sh, sx + sw, sy + sh, "#334155")
    swin_colors = {
        "attention": "#0f766e",
        "ffn": "#dc2626",
        "other": "#94a3b8",
    }
    step3 = sw / max(1, len(swin_cases))
    bar_w3 = 92
    for i, (name, total, attention, ffn, other) in enumerate(swin_cases):
        x = sx + 88 + i * step3
        y_cursor = sy + sh
        for part, value in [("other", other), ("ffn", ffn), ("attention", attention)]:
            part_h = value / swin_y_max * sh
            y_cursor -= part_h
            svg.rect(x, y_cursor, bar_w3, part_h, swin_colors[part])
        svg.text(x + bar_w3 / 2, y_cursor - 8, f"{total:.0f}", "small", "middle")
        svg.text(x + bar_w3 / 2, sy + sh + 22, name, "small", "middle")
    svg.text(sx + sw / 2, sy - 28, "SwinBlock per-block composition", "label", "middle")
    for idx, (key, label) in enumerate([("attention", "attention"), ("ffn", "FFN/MLP"), ("other", "norm/residual/etc")]):
        lx = sx + 790 + idx * 130
        svg.rect(lx, sy - 18, 14, 14, swin_colors[key])
        svg.text(lx + 20, sy - 6, label, "legend")

    if nova1 is not None and cpp1 is not None:
        svg.text(
            92,
            884,
            f"1p: Nova wall {nova1.wall_avg_s:.2f}s vs FuxiCpp17A {cpp1.run_time_s:.2f}s; Nova Attention core {nova1.attention_core_ms:.1f} ms/block vs Cpp tiling {cpp1.attention_tiling_ms:.1f}.",
            "label",
        )
        svg.text(
            760,
            884,
            f"Nova FFN {nova1.ffn_avg_ms:.1f} ms/block vs Cpp MLP {cpp1.mlp_ms:.1f}; Nova patch embed {nova1.patch_embed_ms:.0f} ms vs Cpp {cpp1.patch_embed_ms:.0f}.",
            "label",
        )
    svg.save(output)


def plot_phase4b(
    phase4b: list[Phase4BResult],
    fuxicpp: list[FuxiCppStage17Result],
    output: Path,
) -> None:
    if not phase4b:
        return
    svg = Svg(1360, 820)
    svg.text(36, 42, "Phase 4B Patch Embed Detail", "title")
    svg.text(
        36,
        66,
        "Nova Patch Embed is GEMM-dominated; 8p sharply reduces Patch GEMM throughput.",
        "subtitle",
    )

    cpp1 = next((item for item in fuxicpp if item.name == "FuxiCpp17A 1p"), None)
    cpp16 = next((item for item in fuxicpp if item.name == "FuxiCpp17A 16p"), None)

    # Panel A: Patch DIDA-direct components.
    px, py, pw, ph = 92, 120, 520, 360
    patch_y_max = nice_upper(max(item.patch_total_ms for item in phase4b), 1000.0)
    draw_y_axis(svg, px, py, ph, 0.0, patch_y_max, 5, "ms", pw)
    svg.line(px, py + ph, px + pw, py + ph, "#334155")
    colors = {
        "im2col": "#2563eb",
        "gemm": "#dc2626",
        "bias": "#f59e0b",
        "ln": "#0f766e",
    }
    step = pw / max(1, len(phase4b))
    bar_w = 92
    for i, item in enumerate(phase4b):
        x = px + 80 + i * step
        y_cursor = py + ph
        for name, value in [
            ("ln", item.patch_layernorm_ms),
            ("bias", item.patch_bias_ms),
            ("im2col", item.patch_im2col_ms),
            ("gemm", item.patch_gemm_ms),
        ]:
            part_h = value / patch_y_max * ph
            y_cursor -= part_h
            svg.rect(x, y_cursor, bar_w, part_h, colors[name])
        svg.text(x + bar_w / 2, y_cursor - 8, f"{item.patch_total_ms:.0f}", "small", "middle")
        svg.text(x + bar_w / 2, py + ph + 22, item.name, "label", "middle")
    if cpp1 is not None:
        line_y = py + ph - cpp1.patch_embed_ms / patch_y_max * ph
        svg.line(px, line_y, px + pw, line_y, "#111827", width=1.8, dash="6 5")
        svg.text(px + pw - 4, line_y - 6, f"FuxiCpp17A 1p Patch {cpp1.patch_embed_ms:.0f} ms", "small", "end")
    if cpp16 is not None:
        line_y = py + ph - cpp16.patch_embed_ms / patch_y_max * ph
        svg.line(px, line_y, px + pw, line_y, "#64748b", width=1.4, dash="3 5")
        svg.text(px + pw - 4, line_y + 14, f"FuxiCpp17A 16p Patch {cpp16.patch_embed_ms:.0f} ms", "small", "end")
    svg.text(px + pw / 2, py - 28, "Patch DIDA-direct components", "label", "middle")
    for idx, (key, label) in enumerate([("gemm", "GEMM"), ("im2col", "im2col/preprocess"), ("bias", "bias"), ("ln", "LayerNorm")]):
        lx = px + 42 + idx * 120
        svg.rect(lx, py + ph + 50, 14, 14, colors[key])
        svg.text(lx + 20, py + ph + 62, label, "legend")

    # Panel B: GEMM throughput.
    gx, gy, gw, gh = 760, 120, 480, 360
    g_max = nice_upper(max(max(item.patch_gemm_gflops, item.const_gemm_gflops) for item in phase4b), 1000.0)
    draw_y_axis(svg, gx, gy, gh, 0.0, g_max, 5, "GF/s", gw)
    svg.line(gx, gy + gh, gx + gw, gy + gh, "#334155")
    g_step = gw / max(1, len(phase4b))
    for i, item in enumerate(phase4b):
        base_x = gx + 70 + i * g_step
        for offset, value, color, label in [
            (0, item.patch_gemm_gflops, "#dc2626", "patch"),
            (44, item.const_gemm_gflops, "#2563eb", "const"),
        ]:
            h = value / g_max * gh
            svg.rect(base_x + offset, gy + gh - h, 34, h, color)
            svg.text(base_x + offset + 17, gy + gh - h - 8, f"{value/1000.0:.2f}T", "small", "middle")
        svg.text(base_x + 39, gy + gh + 22, item.name, "label", "middle")
    svg.text(gx + gw / 2, gy - 28, "SME GEMM throughput", "label", "middle")
    svg.rect(gx + 150, gy + gh + 50, 14, 14, "#dc2626")
    svg.text(gx + 170, gy + gh + 62, "patch K=6886", "legend")
    svg.rect(gx + 290, gy + gh + 50, 14, 14, "#2563eb")
    svg.text(gx + 310, gy + gh + 62, "const K=486", "legend")

    # Panel C: whole-step/block context.
    cx, cy, cw, ch = 92, 620, 1148, 120
    wall_max = nice_upper(max(item.wall_max_s for item in phase4b), 10.0)
    draw_y_axis(svg, cx, cy, ch, 0.0, wall_max, 2, "s", cw)
    svg.line(cx, cy + ch, cx + cw, cy + ch, "#334155")
    c_step = cw / max(1, len(phase4b))
    for i, item in enumerate(phase4b):
        x = cx + 100 + i * c_step
        h = item.wall_avg_s / wall_max * ch
        svg.rect(x, cy + ch - h, 80, h, "#0f766e")
        svg.text(x + 40, cy + ch - h - 8, f"{item.wall_avg_s:.1f}s", "small", "middle")
        svg.text(x + 40, cy + ch + 22, item.name, "label", "middle")
        svg.text(x + 40, cy + ch + 40, f"block {item.block_chain_ms/1000.0:.1f}s", "small", "middle")
    svg.text(cx + cw / 2, cy - 28, "whole-step context", "label", "middle")

    nova1 = next((item for item in phase4b if item.name == "Nova 1p"), None)
    nova8 = next((item for item in phase4b if item.name == "Nova 8p"), None)
    if nova1 and nova8:
        slowdown = nova8.patch_gemm_ms / nova1.patch_gemm_ms
        throughput_drop = nova1.patch_gemm_gflops / nova8.patch_gemm_gflops
        svg.text(
            92,
            794,
            f"Patch GEMM: 1p {nova1.patch_gemm_ms:.0f} ms ({nova1.patch_gemm_gflops/1000.0:.2f} TF/s) -> 8p {nova8.patch_gemm_ms:.0f} ms ({nova8.patch_gemm_gflops/1000.0:.2f} TF/s).",
            "label",
        )
        svg.text(
            750,
            794,
            f"8p per-rank Patch GEMM is {slowdown:.1f}x slower; throughput drops {throughput_drop:.1f}x. A-pack scratch is 860.8 KiB > 768 KiB L2.",
            "label",
        )
    svg.save(output)


def plot_phase4c(phase4c: list[Phase4CResult], output: Path) -> None:
    if not phase4c:
        return
    svg = Svg(1440, 940)
    svg.text(36, 42, "Phase 4C Patch GEMM K-blocking", "title")
    svg.text(
        36,
        66,
        "K-blocking keeps the active A-pack panel inside private L2 and removes the full-K Patch GEMM collapse.",
        "subtitle",
    )

    order = [0, 512, 768, 1024, 1536, 2048]
    label_by_k = {0: "full-K", 512: "K512", 768: "K768", 1024: "K1024", 1536: "K1536", 2048: "K2048"}
    by_size: dict[int, list[Phase4CResult]] = {}
    for item in phase4c:
        by_size.setdefault(item.mpi_size, []).append(item)
    for values in by_size.values():
        values.sort(key=lambda item: order.index(item.k_tile) if item.k_tile in order else item.k_tile)

    # Panel A: whole-step wall-time saved against full-K baseline.
    ax, ay, aw, ah = 92, 124, 540, 310
    baselines = {size: next((item for item in items if item.k_tile == 0), None) for size, items in by_size.items()}
    savings = [
        max(0.0, baselines[item.mpi_size].wall_avg_s - item.wall_avg_s)
        for item in phase4c
        if baselines.get(item.mpi_size) is not None
    ]
    save_max = nice_upper(max(savings) if savings else 1.0, 1.0)
    draw_y_axis(svg, ax, ay, ah, 0.0, save_max, 5, "s", aw)
    svg.line(ax, ay + ah, ax + aw, ay + ah, "#334155")
    svg.text(ax + aw / 2, ay - 28, "whole-step wall saved vs full-K", "label", "middle")
    colors_by_size = {1: "#2563eb", 8: "#0f766e"}
    bar_w = 28
    group_w = aw / max(1, len(order))
    for i, k_tile in enumerate(order):
        gx = ax + 30 + i * group_w
        for j, mpi_size in enumerate([1, 8]):
            base = baselines.get(mpi_size)
            item = next((row for row in by_size.get(mpi_size, []) if row.k_tile == k_tile), None)
            if base is None or item is None:
                continue
            saved = max(0.0, base.wall_avg_s - item.wall_avg_s)
            h = saved / save_max * ah if save_max > 0.0 else 0.0
            x = gx + j * (bar_w + 6)
            svg.rect(x, ay + ah - h, bar_w, h, colors_by_size[mpi_size])
            if saved > 0.05:
                svg.text(x + bar_w / 2, ay + ah - h - 6, f"{saved:.1f}", "small", "middle")
        svg.text(gx + bar_w + 3, ay + ah + 22, label_by_k.get(k_tile, str(k_tile)), "small", "middle")
    svg.rect(ax + 352, ay - 44, 14, 14, colors_by_size[1])
    svg.text(ax + 372, ay - 32, "1p", "legend")
    svg.rect(ax + 416, ay - 44, 14, 14, colors_by_size[8])
    svg.text(ax + 436, ay - 32, "8p", "legend")

    # Panel B: 8p Patch Embed component stack.
    px, py, pw, ph = 780, 124, 520, 310
    phase8 = by_size.get(8, [])
    if phase8:
        patch_max = nice_upper(max(item.patch_total_ms for item in phase8), 1000.0)
        draw_y_axis(svg, px, py, ph, 0.0, patch_max, 5, "ms", pw)
        svg.line(px, py + ph, px + pw, py + ph, "#334155")
        svg.text(px + pw / 2, py - 28, "8p Patch DIDA-direct components", "label", "middle")
        comp_colors = {
            "im2col": "#2563eb",
            "gemm": "#dc2626",
            "other": "#f59e0b",
            "ln": "#0f766e",
        }
        band = pw / max(1, len(phase8))
        stack_w = 46
        for i, item in enumerate(phase8):
            x = px + 34 + i * band
            y_cursor = py + ph
            other = item.patch_bias_ms
            for name, value in [
                ("ln", item.patch_layernorm_ms),
                ("other", other),
                ("im2col", item.patch_im2col_ms),
                ("gemm", item.patch_gemm_ms),
            ]:
                part_h = value / patch_max * ph
                y_cursor -= part_h
                svg.rect(x, y_cursor, stack_w, part_h, comp_colors[name])
            svg.text(x + stack_w / 2, y_cursor - 7, f"{item.patch_total_ms:.0f}", "small", "middle")
            svg.text(x + stack_w / 2, py + ph + 22, item.name, "small", "middle")
        for idx, (key, label) in enumerate([("gemm", "GEMM"), ("im2col", "im2col"), ("other", "bias"), ("ln", "LN")]):
            lx = px + 78 + idx * 92
            svg.rect(lx, py + ph + 50, 14, 14, comp_colors[key])
            svg.text(lx + 20, py + ph + 62, label, "legend")

    # Panel C: Patch GEMM time vs K tile.
    gx, gy, gw, gh = 92, 586, 540, 250
    tiled = [item for item in phase4c if item.k_tile > 0]
    gemm_max = nice_upper(max(item.patch_gemm_ms for item in tiled), 100.0) if tiled else 800.0
    draw_y_axis(svg, gx, gy, gh, 0.0, gemm_max, 5, "ms", gw)
    svg.line(gx, gy + gh, gx + gw, gy + gh, "#334155")
    svg.text(gx + gw / 2, gy - 28, "Patch GEMM time after K-blocking", "label", "middle")
    k_values = [512, 768, 1024, 1536, 2048]
    step = gw / (len(k_values) - 1)

    def point_x(k_tile: int) -> float:
        return gx + k_values.index(k_tile) * step

    def point_y(value: float) -> float:
        return gy + gh - value / gemm_max * gh

    for mpi_size, color in [(1, colors_by_size[1]), (8, colors_by_size[8])]:
        points: list[tuple[float, float]] = []
        for k_tile in k_values:
            item = next((row for row in by_size.get(mpi_size, []) if row.k_tile == k_tile), None)
            if item is None:
                continue
            x = point_x(k_tile)
            y = point_y(item.patch_gemm_ms)
            points.append((x, y))
            svg.circle(x, y, 4.5, color)
            svg.text(x, y - 10, f"{item.patch_gemm_ms:.0f}", "small", "middle")
        if len(points) >= 2:
            svg.polyline(points, color, width=3.0)
    for k_tile in k_values:
        x = point_x(k_tile)
        svg.text(x, gy + gh + 24, str(k_tile), "label", "middle")
    svg.text(gx + gw / 2, gy + gh + 54, "K_TILE", "label", "middle")
    svg.line(gx + 360, gy - 36, gx + 398, gy - 36, colors_by_size[1], width=3.0)
    svg.text(gx + 408, gy - 31, "1p", "legend")
    svg.line(gx + 450, gy - 36, gx + 488, gy - 36, colors_by_size[8], width=3.0)
    svg.text(gx + 498, gy - 31, "8p", "legend")

    # Panel D: effective A-pack scratch.
    sx, sy, sw, sh = 780, 586, 520, 250
    scratch_rows = by_size.get(1) or by_size.get(8) or []
    scratch_max = 950.0
    draw_y_axis(svg, sx, sy, sh, 0.0, scratch_max, 5, "KiB", sw)
    svg.line(sx, sy + sh, sx + sw, sy + sh, "#334155")
    l2_y = sy + sh - 768.0 / scratch_max * sh
    svg.line(sx, l2_y, sx + sw, l2_y, "#111827", width=1.8, dash="6 5")
    svg.text(sx + sw - 4, l2_y - 7, "private L2 768KiB", "small", "end")
    svg.text(sx + sw / 2, sy - 28, "effective A-pack scratch per SME worker", "label", "middle")
    band2 = sw / max(1, len(scratch_rows))
    scratch_w = 46
    for i, item in enumerate(scratch_rows):
        x = sx + 34 + i * band2
        h = item.patch_effective_a_scratch_kib / scratch_max * sh
        fill = "#dc2626" if item.k_tile == 0 else "#2563eb"
        svg.rect(x, sy + sh - h, scratch_w, h, fill)
        svg.text(x + scratch_w / 2, sy + sh - h - 7, f"{item.patch_effective_a_scratch_kib:.0f}", "small", "middle")
        svg.text(x + scratch_w / 2, sy + sh + 22, item.name, "small", "middle")

    base8 = baselines.get(8)
    best_patch8 = min(phase8, key=lambda item: item.patch_gemm_ms) if phase8 else None
    best_wall8 = min(phase8, key=lambda item: item.wall_avg_s) if phase8 else None
    base1 = baselines.get(1)
    best_patch1 = min(by_size.get(1, []), key=lambda item: item.patch_gemm_ms) if by_size.get(1) else None
    if base1 and best_patch1 and base8 and best_patch8 and best_wall8:
        svg.text(
            92,
            890,
            f"1p Patch GEMM: {base1.patch_gemm_ms:.0f} -> {best_patch1.patch_gemm_ms:.0f} ms ({base1.patch_gemm_ms / best_patch1.patch_gemm_ms:.1f}x), best {best_patch1.name}.",
            "label",
        )
        svg.text(
            540,
            890,
            f"8p Patch GEMM: {base8.patch_gemm_ms:.0f} -> {best_patch8.patch_gemm_ms:.0f} ms ({base8.patch_gemm_ms / best_patch8.patch_gemm_ms:.1f}x), best {best_patch8.name}.",
            "label",
        )
        svg.text(
            990,
            890,
            f"8p best wall: {best_wall8.name} = {best_wall8.wall_avg_s:.2f}s, {base8.wall_avg_s - best_wall8.wall_avg_s:.2f}s saved.",
            "label",
        )
        svg.text(
            92,
            916,
            "After K-blocking, Patch Embed becomes im2col-dominated; next useful Patch optimization is direct im2col-to-A-panel fusion rather than more GEMM tuning.",
            "small",
        )
    svg.save(output)


def plot_phase5a(
    phase5a: list[Phase5AResult],
    phase5a_checks: list[Phase5ACheck],
    phase4a: list[Phase4AResult],
    output: Path,
) -> None:
    if not phase5a:
        return
    svg = Svg(1440, 920)
    svg.text(36, 42, "Phase 5A Attention Online Softmax Microbench", "title")
    svg.text(
        36,
        66,
        "Production-shaped 3072-slice FlashAttention softmax benchmark on NUMA8, 36 pinned threads.",
        "subtitle",
    )

    cases = ["nomask", "odd_mix", "masked"]
    impl_order = [
        "prod_double",
        "float_expf",
        "poly_exp5",
        "poly_exp7",
        "sve_poly_exp5",
        "sve_poly_exp7",
        "sve_fexpa_exp2",
        "fast_exp_bits",
    ]
    impls = [
        impl
        for impl in impl_order
        if any(row.impl == impl and row.mode == "full" for row in phase5a)
    ]
    impl_labels = {
        "prod_double": "double exp",
        "float_expf": "float exp",
        "poly_exp5": "poly5",
        "poly_exp7": "poly7",
        "sve_poly_exp5": "SVE poly5",
        "sve_poly_exp7": "SVE poly7",
        "sve_fexpa_exp2": "SVE FEXPA",
        "fast_exp_bits": "fast bits",
    }
    impl_colors = {
        "prod_double": "#2563eb",
        "float_expf": "#0f766e",
        "poly_exp5": "#f59e0b",
        "poly_exp7": "#a855f7",
        "sve_poly_exp5": "#16a34a",
        "sve_poly_exp7": "#7c3aed",
        "sve_fexpa_exp2": "#0891b2",
        "fast_exp_bits": "#dc2626",
    }

    def result(case: str, impl: str, mode: str) -> Phase5AResult | None:
        return next((row for row in phase5a if row.case == case and row.impl == impl and row.mode == mode), None)

    # Panel A: full mode thread time by case and exp implementation.
    ax, ay, aw, ah = 86, 124, 560, 330
    full_rows = [row for row in phase5a if row.mode == "full"]
    y_max = nice_upper(max(row.thread_avg_ms for row in full_rows), 100.0)
    draw_y_axis(svg, ax, ay, ah, 0.0, y_max, 5, "ms", aw)
    svg.line(ax, ay + ah, ax + aw, ay + ah, "#334155")
    svg.text(ax + aw / 2, ay - 30, "full mode: thread_avg_ms per block", "label", "middle")
    group_w = aw / len(cases)
    bar_w = 30 if len(impls) <= 3 else (20 if len(impls) <= 5 else 16)
    bar_gap = 8 if len(impls) <= 3 else 5
    for i, case in enumerate(cases):
        total_w = len(impls) * bar_w + max(0, len(impls) - 1) * bar_gap
        gx = ax + i * group_w + (group_w - total_w) / 2.0
        base = result(case, "prod_double", "full")
        for j, impl in enumerate(impls):
            row = result(case, impl, "full")
            if row is None:
                continue
            x = gx + j * (bar_w + bar_gap)
            h = row.thread_avg_ms / y_max * ah
            svg.rect(x, ay + ah - h, bar_w, h, impl_colors[impl])
            svg.text(x + bar_w / 2, ay + ah - h - 7, f"{row.thread_avg_ms:.0f}", "small", "middle")
            if base and impl != "prod_double":
                svg.text(
                    x + bar_w / 2,
                    ay + ah - h - 22,
                    f"{base.thread_avg_ms / row.thread_avg_ms:.2f}x",
                    "small",
                    "middle",
                )
        svg.text(gx + total_w / 2.0, ay + ah + 24, case, "label", "middle")
    for idx, impl in enumerate(impls):
        lx = ax + 64 + idx * 102
        svg.rect(lx, ay - 50, 14, 14, impl_colors[impl])
        svg.text(lx + 20, ay - 38, impl_labels[impl], "legend")

    # Panel B: odd_mix production-like mode decomposition.
    bx, by, bw, bh = 790, 124, 500, 330
    modes = ["full", "no_zero", "no_write", "no_acc_scale", "math_only"]
    mode_labels = {
        "full": "full",
        "no_zero": "no zero",
        "no_write": "no P write",
        "no_acc_scale": "no O scale",
        "math_only": "math only",
    }
    odd_prod = [result("odd_mix", "prod_double", mode) for mode in modes]
    odd_prod = [row for row in odd_prod if row is not None]
    y2_max = nice_upper(max(row.thread_avg_ms for row in odd_prod), 100.0)
    draw_y_axis(svg, bx, by, bh, 0.0, y2_max, 5, "ms", bw)
    svg.line(bx, by + bh, bx + bw, by + bh, "#334155")
    svg.text(bx + bw / 2, by - 30, "odd_mix prod_double: mode split", "label", "middle")
    band = bw / len(odd_prod)
    full = result("odd_mix", "prod_double", "full")
    mode_colors = {
        "full": "#2563eb",
        "no_zero": "#38bdf8",
        "no_write": "#f97316",
        "no_acc_scale": "#a855f7",
        "math_only": "#64748b",
    }
    for i, row in enumerate(odd_prod):
        x = bx + 28 + i * band
        h = row.thread_avg_ms / y2_max * bh
        svg.rect(x, by + bh - h, 46, h, mode_colors[row.mode])
        svg.text(x + 23, by + bh - h - 8, f"{row.thread_avg_ms:.0f}", "small", "middle")
        if full and row.mode != "full":
            saved = full.thread_avg_ms - row.thread_avg_ms
            svg.text(x + 23, by + bh - h - 24, f"-{saved:.0f}", "small", "middle")
        svg.text(x + 23, by + bh + 24, mode_labels[row.mode], "small", "middle")

    # Panel C: probability correctness table.
    tx, ty = 86, 560
    svg.text(tx, ty - 34, "probability correctness vs prod_double", "label")
    svg.text(tx, ty - 12, "float_exp is numerically very close; fast_exp_bits is fast but too rough for direct production use.", "subtitle")
    headers = ["case", "impl", "max_abs", "rmse", "max_rel", "row_sum_err"]
    col_x = [tx, tx + 95, tx + 225, tx + 355, tx + 485, tx + 615]
    for x, header in zip(col_x, headers):
        svg.text(x, ty + 18, header, "legend")
    check_rows = [
        row
        for row in phase5a_checks
        if row.impl != "prod_double" and row.case in ("nomask", "masked")
    ]
    for idx, row in enumerate(check_rows):
        y = ty + 48 + idx * 26
        fill = "#f8fafc" if idx % 2 == 0 else "#eef2ff"
        svg.rect(tx - 10, y - 17, 720, 23, fill)
        values = [
            row.case,
            impl_labels.get(row.impl, row.impl),
            f"{row.max_abs:.2e}",
            f"{row.rmse:.2e}",
            f"{row.max_rel:.2e}",
            f"{row.row_sum_max_abs:.2e}",
        ]
        for x, value in zip(col_x, values):
            svg.text(x, y, value, "small")

    # Panel D: relation to production Phase4A detail and next-step interpretation.
    ix, iy = 790, 560
    svg.text(ix, iy - 34, "interpretation", "label")
    odd_double = result("odd_mix", "prod_double", "full")
    odd_float = result("odd_mix", "float_expf", "full")
    odd_poly5 = result("odd_mix", "poly_exp5", "full")
    odd_poly7 = result("odd_mix", "poly_exp7", "full")
    odd_sve_poly5 = result("odd_mix", "sve_poly_exp5", "full")
    odd_sve_poly7 = result("odd_mix", "sve_poly_exp7", "full")
    odd_fexpa = result("odd_mix", "sve_fexpa_exp2", "full")
    odd_fast = result("odd_mix", "fast_exp_bits", "full")
    odd_math = result("odd_mix", "prod_double", "math_only")
    odd_nowrite = result("odd_mix", "prod_double", "no_write")
    prod_softmax = [row.core_softmax_ms for row in phase4a if row.core_softmax_ms > 0.0]
    if odd_double and prod_softmax:
        prod_avg = mean(prod_softmax)
        svg.text(
            ix,
            iy + 4,
            f"bench odd_mix double/full = {odd_double.thread_avg_ms:.1f} ms; Phase4A production softmax avg = {prod_avg:.1f} ms.",
            "label",
        )
        svg.text(
            ix,
            iy + 28,
            "The microbench is slightly lower but same-order, so it captures the dominant scalar softmax cost.",
            "small",
        )
    if odd_double and odd_float:
        saved = odd_double.thread_avg_ms - odd_float.thread_avg_ms
        svg.text(
            ix,
            iy + 66,
            f"float_exp saves {saved:.1f} ms/block in bench ({odd_double.thread_avg_ms / odd_float.thread_avg_ms:.3f}x).",
            "label",
        )
    poly_parts = []
    if odd_double and odd_poly5:
        poly_parts.append(f"poly5 {odd_double.thread_avg_ms / odd_poly5.thread_avg_ms:.2f}x")
    if odd_double and odd_poly7:
        poly_parts.append(f"poly7 {odd_double.thread_avg_ms / odd_poly7.thread_avg_ms:.2f}x")
    if odd_double and odd_sve_poly5:
        poly_parts.append(f"SVE poly5 {odd_double.thread_avg_ms / odd_sve_poly5.thread_avg_ms:.2f}x")
    if odd_double and odd_sve_poly7:
        poly_parts.append(f"SVE poly7 {odd_double.thread_avg_ms / odd_sve_poly7.thread_avg_ms:.2f}x")
    if odd_double and odd_fexpa:
        poly_parts.append(f"SVE FEXPA {odd_double.thread_avg_ms / odd_fexpa.thread_avg_ms:.2f}x")
    if poly_parts:
        svg.text(
            ix,
            iy + 90,
            "Polynomial speedups: " + ", ".join(poly_parts) + ".",
            "label",
        )
    if odd_double and odd_fast:
        saved = odd_double.thread_avg_ms - odd_fast.thread_avg_ms
        svg.text(
            ix,
            iy + 116 if poly_parts else iy + 92,
            f"fast_exp_bits saves {saved:.1f} ms/block ({odd_double.thread_avg_ms / odd_fast.thread_avg_ms:.2f}x) but max_abs reaches 1e-3..3e-3.",
            "label",
        )
    if odd_double and odd_math and odd_nowrite:
        overhead = odd_double.thread_avg_ms - odd_math.thread_avg_ms
        p_write = odd_double.thread_avg_ms - odd_nowrite.thread_avg_ms
        svg.text(
            ix,
            iy + 154 if poly_parts else iy + 130,
            f"Non-math overhead is only {overhead:.1f} ms; P write contributes about {p_write:.1f} ms.",
            "label",
        )
        svg.text(
            ix,
            iy + 178 if poly_parts else iy + 154,
            "Most time remains max/sum/exp, so Phase5B should prioritize float/polynomial/SVE exp before deeper P/PV fusion.",
            "small",
        )
    svg.text(
        ix,
        iy + 222 if poly_parts else iy + 198,
        "Recommended next experiment: choose the best accurate exp variant, then productionize behind a runtime/compile switch and compare 1p/8p.",
        "label",
    )

    svg.save(output)


def plot_phase5c_fexpa(
    phase5a: list[Phase5AResult],
    phase5a_checks: list[Phase5ACheck],
    output: Path,
) -> None:
    if not any(row.impl == "sve_fexpa_exp2" for row in phase5a):
        return

    svg = Svg(1280, 760)
    svg.text(36, 42, "Phase 5C FEXPA Attention Softmax", "title")
    svg.text(
        36,
        66,
        "FEXPA keeps poly7-like accuracy while reducing SVE softmax time versus poly5/poly7.",
        "subtitle",
    )

    cases = ["nomask", "odd_mix", "masked"]
    impls = ["prod_double", "sve_poly_exp5", "sve_poly_exp7", "sve_fexpa_exp2"]
    labels = {
        "prod_double": "double exp",
        "sve_poly_exp5": "SVE poly5",
        "sve_poly_exp7": "SVE poly7",
        "sve_fexpa_exp2": "SVE FEXPA",
    }
    colors = {
        "prod_double": "#2563eb",
        "sve_poly_exp5": "#16a34a",
        "sve_poly_exp7": "#7c3aed",
        "sve_fexpa_exp2": "#0891b2",
    }

    def result(case: str, impl: str, mode: str) -> Phase5AResult | None:
        return next((row for row in phase5a if row.case == case and row.impl == impl and row.mode == mode), None)

    def check(case: str, impl: str) -> Phase5ACheck | None:
        return next((row for row in phase5a_checks if row.case == case and row.impl == impl), None)

    def draw_perf_panel(x0: float, y0: float, w: float, h: float, mode: str, title: str) -> None:
        rows = [row for row in phase5a if row.mode == mode and row.impl in impls]
        if not rows:
            return
        y_max = nice_upper(max(row.thread_avg_ms for row in rows), 100.0)
        draw_y_axis(svg, x0, y0, h, 0.0, y_max, 5, "ms", w)
        svg.line(x0, y0 + h, x0 + w, y0 + h, "#334155")
        svg.text(x0 + w / 2, y0 - 28, title, "label", "middle")
        group_w = w / len(cases)
        bar_w = 24
        bar_gap = 6
        for i, case in enumerate(cases):
            total_w = len(impls) * bar_w + (len(impls) - 1) * bar_gap
            gx = x0 + i * group_w + (group_w - total_w) / 2.0
            poly5 = result(case, "sve_poly_exp5", mode)
            for j, impl in enumerate(impls):
                row = result(case, impl, mode)
                if row is None:
                    continue
                x = gx + j * (bar_w + bar_gap)
                bar_h = row.thread_avg_ms / y_max * h
                svg.rect(x, y0 + h - bar_h, bar_w, bar_h, colors[impl])
                svg.text(x + bar_w / 2, y0 + h - bar_h - 7, f"{row.thread_avg_ms:.0f}", "small", "middle")
                if impl == "sve_fexpa_exp2" and poly5 and row.thread_avg_ms > 0:
                    svg.text(
                        x + bar_w / 2,
                        y0 + h - bar_h - 22,
                        f"{poly5.thread_avg_ms / row.thread_avg_ms:.2f}x",
                        "small",
                        "middle",
                    )
            svg.text(gx + total_w / 2.0, y0 + h + 24, case, "label", "middle")

    draw_perf_panel(82, 128, 500, 270, "full", "full mode thread_avg_ms")
    draw_perf_panel(700, 128, 500, 270, "math_only", "math-only thread_avg_ms")

    legend_x = 350
    for idx, impl in enumerate(impls):
        lx = legend_x + idx * 150
        svg.rect(lx, 92, 14, 14, colors[impl])
        svg.text(lx + 20, 104, labels[impl], "legend")

    tx, ty = 82, 490
    svg.text(tx, ty - 32, "FEXPA probability correctness vs prod_double", "label")
    svg.text(tx, ty - 10, "The benchmark compares normalized softmax probabilities P, not the final O=P*V tensor.", "subtitle")
    headers = ["case", "nonfinite", "max_abs", "rmse", "max_rel", "row_sum_err"]
    col_x = [tx, tx + 120, tx + 235, tx + 365, tx + 495, tx + 640]
    for x, header in zip(col_x, headers):
        svg.text(x, ty + 18, header, "legend")
    for idx, case in enumerate(["nomask", "masked"]):
        row = check(case, "sve_fexpa_exp2")
        if row is None:
            continue
        y = ty + 50 + idx * 30
        svg.rect(tx - 10, y - 18, 760, 24, "#f8fafc" if idx == 0 else "#eef2ff")
        values = [
            case,
            str(row.nonfinite),
            f"{row.max_abs:.2e}",
            f"{row.rmse:.2e}",
            f"{row.max_rel:.2e}",
            f"{row.row_sum_max_abs:.2e}",
        ]
        for x, value in zip(col_x, values):
            svg.text(x, y, value, "small")

    ix, iy = 82, 620
    odd_poly5 = result("odd_mix", "sve_poly_exp5", "full")
    odd_fexpa = result("odd_mix", "sve_fexpa_exp2", "full")
    odd_math_poly5 = result("odd_mix", "sve_poly_exp5", "math_only")
    odd_math_fexpa = result("odd_mix", "sve_fexpa_exp2", "math_only")
    odd_double = result("odd_mix", "prod_double", "full")
    masked_check = check("masked", "sve_fexpa_exp2")
    if odd_poly5 and odd_fexpa and odd_double:
        svg.text(
            ix,
            iy,
            f"odd_mix/full: FEXPA {odd_fexpa.thread_avg_ms:.1f} ms, poly5 {odd_poly5.thread_avg_ms:.1f} ms, double {odd_double.thread_avg_ms:.1f} ms.",
            "label",
        )
        svg.text(
            ix,
            iy + 26,
            f"FEXPA is {odd_poly5.thread_avg_ms / odd_fexpa.thread_avg_ms:.2f}x faster than SVE poly5 and {odd_double.thread_avg_ms / odd_fexpa.thread_avg_ms:.2f}x faster than double.",
            "label",
        )
    if odd_math_poly5 and odd_math_fexpa:
        svg.text(
            ix,
            iy + 52,
            f"math_only isolates exp/reduction better: FEXPA/poly5 speedup is {odd_math_poly5.thread_avg_ms / odd_math_fexpa.thread_avg_ms:.2f}x.",
            "label",
        )
    if masked_check:
        svg.text(
            ix,
            iy + 78,
            f"masked correctness remains clean: nonfinite={masked_check.nonfinite}, rmse={masked_check.rmse:.2e}, row_sum_err={masked_check.row_sum_max_abs:.2e}.",
            "label",
        )

    svg.save(output)


def print_tables(
    phase2: list[Phase2Result],
    phase3: list[Phase3Result],
    phase6b: list[Phase6BResult],
    phase6c: list[Phase6CResult],
    phase3b: list[Phase3BResult],
    phase3c: list[Phase3CResult],
    phase3d: list[Phase3DResult],
    phase3e: list[Phase3EResult],
    phase4a: list[Phase4AResult],
    phase4b: list[Phase4BResult],
    phase4c: list[Phase4CResult],
    phase5a: list[Phase5AResult],
    phase5a_checks: list[Phase5ACheck],
    fuxicpp17: list[FuxiCppStage17Result],
) -> None:
    print("Phase2D attention packing")
    print("name,wall_avg_s,wall_min_s,wall_max_s,block_avg_ms,attn_avg_ms,ffn_avg_ms,progress_rows")
    for item in phase2:
        print(
            f"{item.name},{item.wall_avg_s:.3f},{item.wall_min_s:.3f},{item.wall_max_s:.3f},"
            f"{item.block_avg_ms:.1f},{item.attn_avg_ms:.1f},{item.ffn_avg_ms:.1f},{item.progress_rows}"
        )
    print()
    print("Phase3A FFN tile sweep")
    print("tile_rows,wall_avg_s,wall_min_s,wall_max_s,block_avg_ms,attn_avg_ms,ffn_avg_ms,ffn_p95_ms,w1_ms,w3_ms,gate_ms,w2_ms,w2_share,progress_rows,ffn_summary_rows")
    for item in phase3:
        print(
            f"{item.tile_rows},{item.wall_avg_s:.3f},{item.wall_min_s:.3f},{item.wall_max_s:.3f},"
            f"{item.block_avg_ms:.1f},{item.attn_avg_ms:.1f},{item.ffn_avg_ms:.1f},{item.ffn_p95_ms:.1f},"
            f"{item.w1_ms:.1f},{item.w3_ms:.1f},{item.gate_ms:.1f},{item.w2_ms:.1f},"
            f"{item.w2_share * 100:.1f}%,{item.progress_rows},{item.ffn_summary_rows}"
        )
    if phase6b:
        print()
        print("Phase6B FFN W2 row-blocking sweep")
        print("name,sweep,mpi_size,tile_rows,w2_tile_rows,wall_avg_s,wall_min_s,wall_max_s,ffn_avg_ms,ffn_p95_ms,w1_ms,w3_ms,gate_ms,w2_ms,w2_share,rank_rows")
        for item in phase6b:
            print(
                f"{item.name},{item.sweep},{item.mpi_size},{item.tile_rows},{item.w2_tile_rows},"
                f"{item.wall_avg_s:.3f},{item.wall_min_s:.3f},{item.wall_max_s:.3f},"
                f"{item.ffn_avg_ms:.1f},{item.ffn_p95_ms:.1f},{item.w1_ms:.1f},"
                f"{item.w3_ms:.1f},{item.gate_ms:.1f},{item.w2_ms:.1f},"
                f"{item.w2_share * 100:.1f}%,{item.rank_rows}"
            )
    if phase6c:
        print()
        print("Phase6C blocked/fused FFN hidden-K prototype")
        print("k_tile,fused_za_strategy,fused_gate_impl,baseline_total_ms,blocked_total_ms,blocked_speedup,fused_total_ms,fused_speedup_vs_baseline,fused_speedup_vs_blocked,baseline_w1_ms,baseline_w3_ms,baseline_gate_ms,baseline_w2_ms,blocked_w1_ms,blocked_w3_ms,blocked_gate_ms,blocked_w2_ms,blocked_tflops,fused_tflops,scratch_gate_pair_kib,scratch_c_accum_kib,fused_scratch_w1_kib,fused_scratch_gate_kib,fused_scratch_accum_kib,baseline_rmse_ref_std_pct,blocked_rmse_ref_std_pct,fused_rmse_ref_std_pct,baseline_nonfinite,blocked_nonfinite,fused_nonfinite,checksum_delta_abs,fused_checksum_delta_abs")
        for item in phase6c:
            def fmt(value: Optional[float], digits: int = 3) -> str:
                return f"{value:.{digits}f}" if value is not None else ""

            print(
                f"{item.k_tile},{item.fused_za_strategy},{item.fused_gate_impl},"
                f"{item.baseline_total_ms:.3f},{item.blocked_total_ms:.3f},"
                f"{item.speedup:.4f},"
                f"{fmt(item.fused_total_ms)},{fmt(item.fused_speedup_vs_baseline, 4)},"
                f"{fmt(item.fused_speedup_vs_blocked, 4)},"
                f"{item.baseline_w1_ms:.3f},{item.baseline_w3_ms:.3f},"
                f"{item.baseline_gate_ms:.3f},{item.baseline_w2_ms:.3f},"
                f"{item.blocked_w1_ms:.3f},{item.blocked_w3_ms:.3f},"
                f"{item.blocked_gate_ms:.3f},{item.blocked_w2_ms:.3f},"
                f"{item.blocked_tflops:.3f},{fmt(item.fused_tflops)},"
                f"{item.scratch_gate_pair_kib:.1f},{item.scratch_c_accum_kib:.1f},"
                f"{fmt(item.fused_scratch_w1_kib, 1)},{fmt(item.fused_scratch_gate_kib, 1)},"
                f"{fmt(item.fused_scratch_accum_kib, 1)},"
                f"{item.baseline_rmse_ref_std_pct:.6f},{item.blocked_rmse_ref_std_pct:.6f},"
                f"{fmt(item.fused_rmse_ref_std_pct, 6)},"
                f"{item.baseline_nonfinite},{item.blocked_nonfinite},"
                f"{item.fused_nonfinite if item.fused_nonfinite is not None else ''},"
                f"{item.checksum_delta_abs:.6f},{fmt(item.fused_checksum_delta_abs, 6)}"
            )
    if phase3b:
        print()
        print("Phase3B W2 gate-pack fusion")
        print("name,gate_pack,wall_avg_s,wall_min_s,wall_max_s,block_avg_ms,attn_avg_ms,ffn_avg_ms,ffn_p95_ms,w1_ms,w3_ms,gate_ms,w2_ms,w2_share,progress_rows,ffn_summary_rows")
        for item in phase3b:
            print(
                f"{item.name},{item.gate_pack},{item.wall_avg_s:.3f},{item.wall_min_s:.3f},{item.wall_max_s:.3f},"
                f"{item.block_avg_ms:.1f},{item.attn_avg_ms:.1f},{item.ffn_avg_ms:.1f},{item.ffn_p95_ms:.1f},"
                f"{item.w1_ms:.1f},{item.w3_ms:.1f},{item.gate_ms:.1f},{item.w2_ms:.1f},"
                f"{item.w2_share * 100:.1f}%,{item.progress_rows},{item.ffn_summary_rows}"
            )
    if phase3c:
        print()
        print("Phase3C FFN packed weight HBM staging")
        print("name,weight_stage,wall_avg_s,wall_min_s,wall_max_s,block_avg_ms,attn_avg_ms,ffn_avg_ms,ffn_p95_ms,w1_ms,w3_ms,gate_ms,w2_ms,w2_share,stage_ms,progress_rows,ffn_summary_rows,stage_rows")
        for item in phase3c:
            print(
                f"{item.name},{item.weight_stage},{item.wall_avg_s:.3f},{item.wall_min_s:.3f},{item.wall_max_s:.3f},"
                f"{item.block_avg_ms:.1f},{item.attn_avg_ms:.1f},{item.ffn_avg_ms:.1f},{item.ffn_p95_ms:.1f},"
                f"{item.w1_ms:.1f},{item.w3_ms:.1f},{item.gate_ms:.1f},{item.w2_ms:.1f},"
                f"{item.w2_share * 100:.1f}%,{item.stage_ms:.1f},{item.progress_rows},{item.ffn_summary_rows},{item.stage_rows}"
            )
    if phase3d:
        print()
        print("Phase3D FFN packed weight prefetch")
        print("name,weight_stage,weight_prefetch,weight_prefetch_async,wall_avg_s,wall_min_s,wall_max_s,block_avg_ms,attn_avg_ms,ffn_avg_ms,ffn_p95_ms,w1_ms,w3_ms,gate_ms,w2_ms,w2_share,stage_ms,prefetch_submit_ms,prefetch_wait_ms,prefetch_sync_copy_ms,prefetch_async_copy_ms,progress_rows,ffn_summary_rows,stage_rows")
        for item in phase3d:
            print(
                f"{item.name},{item.weight_stage},{item.weight_prefetch},{item.weight_prefetch_async},"
                f"{item.wall_avg_s:.3f},{item.wall_min_s:.3f},{item.wall_max_s:.3f},"
                f"{item.block_avg_ms:.1f},{item.attn_avg_ms:.1f},{item.ffn_avg_ms:.1f},{item.ffn_p95_ms:.1f},"
                f"{item.w1_ms:.1f},{item.w3_ms:.1f},{item.gate_ms:.1f},{item.w2_ms:.1f},"
                f"{item.w2_share * 100:.1f}%,{item.stage_ms:.1f},{item.prefetch_submit_ms:.1f},"
                f"{item.prefetch_wait_ms:.3f},{item.prefetch_sync_copy_ms:.1f},{item.prefetch_async_copy_ms:.1f},"
                f"{item.progress_rows},{item.ffn_summary_rows},{item.stage_rows}"
            )
    if phase3e:
        print()
        print("Phase3E attention packed weight HBM staging")
        print("name,wall_avg_s,wall_min_s,wall_max_s,hbm_capacity_mib,block_chain_ms,attention_stage_ms,ffn_stage_ms,attention_avg_ms,attention_projection_ms,attention_core_ms,attention_wo_projection_ms,ffn_avg_ms,ffn_w1_ms,ffn_w3_ms,ffn_gate_ms,ffn_w2_ms,rank_rows")
        for item in phase3e:
            print(
                f"{item.name},{item.wall_avg_s:.3f},{item.wall_min_s:.3f},{item.wall_max_s:.3f},"
                f"{item.hbm_capacity_mib:.1f},{item.block_chain_ms:.1f},{item.attention_stage_ms:.1f},"
                f"{item.ffn_stage_ms:.1f},{item.attention_avg_ms:.1f},{item.attention_projection_ms:.1f},"
                f"{item.attention_core_ms:.1f},{item.attention_wo_projection_ms:.1f},{item.ffn_avg_ms:.1f},"
                f"{item.ffn_w1_ms:.1f},{item.ffn_w3_ms:.1f},{item.ffn_gate_ms:.1f},{item.ffn_w2_ms:.1f},"
                f"{item.rank_rows}"
            )
    if phase4a:
        print()
        print("Phase4A attention core detail")
        print("name,wall_avg_s,wall_min_s,wall_max_s,block_chain_ms,patch_embed_ms,const_embed_ms,deconv_ms,attention_avg_ms,attention_projection_ms,attention_rope_pack_ms,attention_core_ms,attention_wo_projection_ms,ffn_avg_ms,core_input_pack_ms,core_qk_ms,core_softmax_ms,core_pv_ms,core_wall_ms,rank_rows")
        for item in phase4a:
            print(
                f"{item.name},{item.wall_avg_s:.3f},{item.wall_min_s:.3f},{item.wall_max_s:.3f},"
                f"{item.block_chain_ms:.1f},{item.patch_embed_ms:.1f},{item.const_embed_ms:.1f},"
                f"{item.deconv_ms:.1f},{item.attention_avg_ms:.1f},{item.attention_projection_ms:.1f},"
                f"{item.attention_rope_pack_ms:.1f},{item.attention_core_ms:.1f},"
                f"{item.attention_wo_projection_ms:.1f},{item.ffn_avg_ms:.1f},"
                f"{item.core_input_pack_ms:.1f},{item.core_qk_ms:.1f},"
                f"{item.core_softmax_ms:.1f},{item.core_pv_ms:.1f},"
                f"{item.core_wall_ms:.1f},{item.rank_rows}"
            )
    if phase4b:
        print()
        print("Phase4B patch embed detail")
        print("name,wall_avg_s,wall_min_s,wall_max_s,block_chain_ms,attention_avg_ms,ffn_avg_ms,patch_total_ms,patch_im2col_ms,patch_gemm_ms,patch_bias_ms,patch_layernorm_ms,patch_gemm_gflops,const_total_ms,const_im2col_ms,const_gemm_ms,const_bias_ms,const_layernorm_ms,const_gemm_gflops,rank_rows")
        for item in phase4b:
            print(
                f"{item.name},{item.wall_avg_s:.3f},{item.wall_min_s:.3f},{item.wall_max_s:.3f},"
                f"{item.block_chain_ms:.1f},{item.attention_avg_ms:.1f},{item.ffn_avg_ms:.1f},"
                f"{item.patch_total_ms:.1f},{item.patch_im2col_ms:.1f},{item.patch_gemm_ms:.1f},"
                f"{item.patch_bias_ms:.1f},{item.patch_layernorm_ms:.1f},{item.patch_gemm_gflops:.1f},"
                f"{item.const_total_ms:.1f},{item.const_im2col_ms:.1f},{item.const_gemm_ms:.1f},"
                f"{item.const_bias_ms:.1f},{item.const_layernorm_ms:.1f},{item.const_gemm_gflops:.1f},"
                f"{item.rank_rows}"
            )
    if phase4c:
        print()
        print("Phase4C Patch GEMM K-blocking")
        print("mpi_size,name,k_tile,wall_avg_s,wall_min_s,wall_max_s,block_chain_ms,attention_avg_ms,ffn_avg_ms,patch_total_ms,patch_im2col_ms,patch_gemm_ms,patch_bias_ms,patch_layernorm_ms,patch_gemm_gflops,patch_effective_a_scratch_kib,final_rmse_ref_std_pct,rank_rows")
        for item in phase4c:
            print(
                f"{item.mpi_size},{item.name},{item.k_tile},{item.wall_avg_s:.3f},"
                f"{item.wall_min_s:.3f},{item.wall_max_s:.3f},{item.block_chain_ms:.1f},"
                f"{item.attention_avg_ms:.1f},{item.ffn_avg_ms:.1f},"
                f"{item.patch_total_ms:.1f},{item.patch_im2col_ms:.1f},{item.patch_gemm_ms:.1f},"
                f"{item.patch_bias_ms:.1f},{item.patch_layernorm_ms:.1f},{item.patch_gemm_gflops:.1f},"
                f"{item.patch_effective_a_scratch_kib:.1f},{item.final_rmse_ref_std_pct:.6f},{item.rank_rows}"
            )
    if phase5a:
        print()
        print("Phase5A attention online softmax microbench")
        print("case,impl,mode,wall_ms,thread_avg_ms,thread_min_ms,thread_max_ms,thread_max_over_avg,per_slice_us,active_elements,melem_per_s,p_zero_mib,p_write_mib,acc_scale_rw_mib")
        for item in phase5a:
            print(
                f"{item.case},{item.impl},{item.mode},{item.wall_ms:.3f},{item.thread_avg_ms:.3f},"
                f"{item.thread_min_ms:.3f},{item.thread_max_ms:.3f},{item.thread_max_over_avg:.4f},"
                f"{item.per_slice_us:.3f},{item.active_elements},{item.melem_per_s:.1f},"
                f"{item.p_zero_mib:.1f},{item.p_write_mib:.1f},{item.acc_scale_rw_mib:.1f}"
            )
    if phase5a_checks:
        print()
        print("Phase5A correctness vs prod_double")
        print("case,impl,count,nonfinite,max_abs,mean_abs,rmse,max_rel,row_sum_max_abs")
        for item in phase5a_checks:
            print(
                f"{item.case},{item.impl},{item.count},{item.nonfinite},{item.max_abs:.6e},"
                f"{item.mean_abs:.6e},{item.rmse:.6e},{item.max_rel:.6e},{item.row_sum_max_abs:.6e}"
            )
    if fuxicpp17:
        print()
        print("FuxiCpp Stage17")
        print("name,mpi_size,run_time_s,run_min_s,run_max_s,swin_block_ms,attention_ms,attention_tiling_ms,acquire_qkv_ms,rope_ms,wo_projection_ms,mlp_ms,patch_embed_ms,const_embed_ms,acquire_embed_ms,norm_layer_ms,pred_layer_ms")
        for item in fuxicpp17:
            print(
                f"{item.name},{item.mpi_size},{item.run_time_s:.3f},{item.run_min_s:.3f},"
                f"{item.run_max_s:.3f},{item.swin_block_ms:.1f},{item.attention_ms:.1f},"
                f"{item.attention_tiling_ms:.1f},{item.acquire_qkv_ms:.1f},{item.rope_ms:.1f},"
                f"{item.wo_projection_ms:.1f},{item.mlp_ms:.1f},{item.patch_embed_ms:.1f},"
                f"{item.const_embed_ms:.1f},{item.acquire_embed_ms:.1f},{item.norm_layer_ms:.1f},"
                f"{item.pred_layer_ms:.1f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-root", type=Path, default=Path("../logs_nova"))
    parser.add_argument("--fuxicpp-logs-root", type=Path, default=Path("../logs"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    phase2 = parse_phase2(args.logs_root)
    phase3 = parse_phase3(args.logs_root)
    phase6b = parse_phase6b(args.logs_root)
    phase6c = parse_phase6c(args.logs_root)
    phase3b = parse_phase3b(args.logs_root)
    phase3c = parse_phase3c(args.logs_root)
    phase3d = parse_phase3d(args.logs_root)
    phase3e = parse_phase3e(args.logs_root)
    phase4a = parse_phase4a(args.logs_root)
    phase4b = parse_phase4b(args.logs_root)
    phase4c = parse_phase4c(args.logs_root)
    phase5a, phase5a_checks = parse_phase5a(args.logs_root)
    fuxicpp17 = parse_fuxicpp_stage17(args.fuxicpp_logs_root)
    plot_phase2(phase2, args.output_dir / "phase2d_attention_packing_perf_8p.svg")
    plot_phase3_wall(phase3, args.output_dir / "phase3a_ffn_tile_sweep_wall_8p.svg")
    plot_phase3_components(phase3, args.output_dir / "phase3a_ffn_tile_sweep_components_8p.svg")
    plot_phase6b_tile_sweep(phase6b, args.output_dir / "phase6b_ffn_tile_rows_8p.svg")
    plot_phase6b_w2_sweep(phase6b, args.output_dir / "phase6b_ffn_w2_tile_rows_8p.svg")
    plot_phase6c_blocked_ffn(phase6c, args.output_dir / "phase6c_blocked_ffn_k_tile.svg")
    plot_phase3b(phase3b, args.output_dir / "phase3b_w2_gate_pack_8p.svg")
    plot_phase3c(phase3c, args.output_dir / "phase3c_ffn_weight_hbm_stage_8p.svg")
    plot_phase3d(phase3d, args.output_dir / "phase3d_ffn_weight_prefetch_8p.svg")
    plot_phase3e(phase3e, args.output_dir / "phase3e_attention_weight_stage_8p.svg")
    plot_phase4a(phase4a, fuxicpp17, args.output_dir / "phase4a_attention_core_detail.svg")
    plot_phase4b(phase4b, fuxicpp17, args.output_dir / "phase4b_patch_embed_detail.svg")
    plot_phase4c(phase4c, args.output_dir / "phase4c_patch_gemm_kblocked.svg")
    plot_phase5a(phase5a, phase5a_checks, phase4a, args.output_dir / "phase5a_attention_softmax.svg")
    plot_phase5c_fexpa(phase5a, phase5a_checks, args.output_dir / "phase5c_fexpa_softmax.svg")
    print_tables(
        phase2,
        phase3,
        phase6b,
        phase6c,
        phase3b,
        phase3c,
        phase3d,
        phase3e,
        phase4a,
        phase4b,
        phase4c,
        phase5a,
        phase5a_checks,
        fuxicpp17,
    )


if __name__ == "__main__":
    main()
