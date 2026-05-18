#!/usr/bin/env python3
"""Export Fuxi model buffers used by the Stage10-B outer-wrapper bench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export mean/std/const/channel_mask .nc buffers to simple binary files."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("../fuxi_py/model"),
        help="Directory containing mean.nc, std.nc, const.nc and channel_mask.nc.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("."),
        help="FuxiNova root. Writes model_buffers/ under this path.",
    )
    return parser.parse_args()


def write_array(path: Path, values: np.ndarray) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    contiguous = np.ascontiguousarray(values)
    contiguous.tofile(path)
    return int(contiguous.nbytes)


def load_dataarray(model_dir: Path, name: str) -> xr.DataArray:
    path = model_dir / f"{name}.nc"
    if not path.is_file():
        raise FileNotFoundError(f"missing model buffer: {path}")
    return xr.open_dataarray(path)


def export_buffers(model_dir: Path, out_root: Path) -> list[dict[str, Any]]:
    out_dir = out_root / "model_buffers"
    entries: list[dict[str, Any]] = []

    mean = load_dataarray(model_dir, "mean").values.astype(np.float32, copy=False).reshape(85)
    std = load_dataarray(model_dir, "std").values.astype(np.float32, copy=False).reshape(85)
    const = load_dataarray(model_dir, "const").values.astype(np.float32, copy=False)
    channel_mask = load_dataarray(model_dir, "channel_mask").values.astype(np.uint8, copy=False)

    exports = [
        ("mean", "mean_f32_85.bin", mean, "f32", [85]),
        ("std", "std_f32_85.bin", std, "f32", [85]),
        ("const", "const_f32_6x1801x3600.bin", const, "f32", [6, 1801, 3600]),
        (
            "channel_mask",
            "channel_mask_u8_85x1801x3600.bin",
            channel_mask,
            "u8",
            [85, 1801, 3600],
        ),
    ]

    for logical_name, filename, array, dtype, shape in exports:
        path = out_dir / filename
        bytes_written = write_array(path, array)
        entries.append(
            {
                "name": logical_name,
                "file": str(path.relative_to(out_root)),
                "dtype": dtype,
                "shape": shape,
                "bytes": bytes_written,
            }
        )
        print(f"exported {logical_name}: {path} bytes={bytes_written}", flush=True)

    manifest = {
        "schema": "fuxi_nova_model_buffers_v1",
        "source_model_dir": str(model_dir),
        "entries": entries,
    }
    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(f"wrote manifest: {manifest_path}", flush=True)
    return entries


def main() -> None:
    args = parse_args()
    export_buffers(args.model_dir, args.out_root)


if __name__ == "__main__":
    main()
