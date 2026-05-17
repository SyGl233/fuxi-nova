#!/usr/bin/env python3
"""Export Fuxi attention weights from a PyTorch checkpoint for FuxiNova benches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch


ATTN_NAMES = ("wq", "wk", "wv", "wo")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export block attention weights from a Fuxi PyTorch checkpoint."
    )
    parser.add_argument(
        "--ckpt",
        required=True,
        type=Path,
        help="Path to fuxi.pt or another compatible PyTorch checkpoint.",
    )
    parser.add_argument(
        "--out-root",
        default=Path("."),
        type=Path,
        help="FuxiNova asset root. Writes weights/ and/or weights_f32/ under this path.",
    )
    parser.add_argument(
        "--blocks",
        nargs="+",
        type=int,
        default=[0, 1],
        help="Block indices to export. Default: 0 1.",
    )
    parser.add_argument(
        "--dtype",
        choices=("bf16", "f32", "both"),
        default="bf16",
        help="Output dtype. Default: bf16.",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=1536,
        help="Expected attention weight size. Default: 1536.",
    )
    return parser.parse_args()


def load_state_dict(ckpt_path: Path) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and isinstance(ckpt.get("model"), dict):
        ckpt = ckpt["model"]
    if not isinstance(ckpt, dict):
        raise TypeError(f"unsupported checkpoint format: {type(ckpt)!r}")
    return ckpt


def candidate_keys(layer: int, attn_name: str) -> List[str]:
    suffix = f"layers.{layer}.attn.{attn_name}.weight"
    return [
        f"decoder.{suffix}",
        f"module.decoder.{suffix}",
        suffix,
        f"module.{suffix}",
    ]


def find_tensor(state: Dict[str, torch.Tensor], layer: int, attn_name: str) -> torch.Tensor:
    for key in candidate_keys(layer, attn_name):
        value = state.get(key)
        if value is not None:
            return value

    suffix = f"layers.{layer}.attn.{attn_name}.weight"
    matches = [value for key, value in state.items() if key.endswith(suffix)]
    if len(matches) == 1:
        return matches[0]
    available = ", ".join(key for key in state if key.endswith(f"attn.{attn_name}.weight"))
    raise KeyError(
        f"cannot find layer {layer} attn.{attn_name}.weight; "
        f"candidate suffix={suffix}; available attention keys include: {available[:1000]}"
    )


def bf16_bits_from_f32(values: np.ndarray) -> np.ndarray:
    f32 = np.asarray(values, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even when truncating fp32 mantissa to bf16.
    lsb = (u32 >> 16) & 1
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype(np.uint16)


def write_tensor(path: Path, tensor: torch.Tensor, dtype: str) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = tensor.detach().cpu().to(torch.float32).contiguous().numpy()
    if dtype == "f32":
        values.astype(np.float32, copy=False).tofile(path)
        return int(values.size * 4)
    if dtype == "bf16":
        bf16_bits_from_f32(values).tofile(path)
        return int(values.size * 2)
    raise ValueError(f"unsupported dtype: {dtype}")


def output_dirs(out_root: Path, dtype: str) -> List[tuple[str, Path]]:
    if dtype == "bf16":
        return [("bf16", out_root / "weights")]
    if dtype == "f32":
        return [("f32", out_root / "weights_f32")]
    return [("bf16", out_root / "weights"), ("f32", out_root / "weights_f32")]


def export_weights(args: argparse.Namespace) -> List[dict]:
    state = load_state_dict(args.ckpt)
    out_root = args.out_root
    entries = []

    for layer in args.blocks:
        for attn_name in ATTN_NAMES:
            tensor = find_tensor(state, layer, attn_name)
            expected_shape = (args.hidden_size, args.hidden_size)
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(
                    f"layer {layer} attn.{attn_name}.weight shape={tuple(tensor.shape)}, "
                    f"expected={expected_shape}"
                )

            file_prefix = f"decoder_layers_{layer}_attn_{attn_name}_weight.bin"
            raw = tensor.contiguous()
            transposed = tensor.t().contiguous()

            for dtype, out_dir in output_dirs(out_root, args.dtype):
                raw_path = out_dir / file_prefix
                transposed_path = out_dir / f"{file_prefix}.transposed"
                raw_bytes = write_tensor(raw_path, raw, dtype)
                transposed_bytes = write_tensor(transposed_path, transposed, dtype)
                entries.append(
                    {
                        "block": layer,
                        "name": f"decoder.layers.{layer}.attn.{attn_name}.weight",
                        "dtype": dtype,
                        "shape": list(raw.shape),
                        "raw_file": str(raw_path.relative_to(out_root)),
                        "raw_bytes": raw_bytes,
                        "transposed_file": str(transposed_path.relative_to(out_root)),
                        "transposed_shape": list(transposed.shape),
                        "transposed_bytes": transposed_bytes,
                    }
                )
                print(
                    f"exported block={layer} {attn_name} dtype={dtype} "
                    f"raw={raw_path} transposed={transposed_path}",
                    flush=True,
                )

    return entries


def main() -> None:
    args = parse_args()
    args.ckpt = args.ckpt.expanduser().resolve()
    args.out_root = args.out_root.expanduser().resolve()
    entries = export_weights(args)

    manifest = {
        "schema": "fuxi_nova_attn_weight_export_v1",
        "checkpoint": str(args.ckpt),
        "out_root": str(args.out_root),
        "blocks": args.blocks,
        "dtype": args.dtype,
        "entries": entries,
    }
    manifest_path = args.out_root / "weights_export_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(f"wrote manifest={manifest_path}", flush=True)


if __name__ == "__main__":
    main()
