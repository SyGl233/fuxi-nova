#!/usr/bin/env python3
"""Export Fuxi block weights from a PyTorch checkpoint for FuxiNova benches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch


ATTN_NAMES = ("wq", "wk", "wv", "wo")
FFN_NAMES = ("w1", "w2", "w3")
BLOCK_VECTOR_NAMES = ("norm1", "norm2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export block attention/FFN weights from a Fuxi PyTorch checkpoint."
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
        "--include",
        nargs="+",
        choices=("attn", "ffn", "block", "all"),
        default=["attn"],
        help="Weight groups to export. Default keeps legacy behavior: attn.",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=1536,
        help="Expected attention weight size. Default: 1536.",
    )
    parser.add_argument(
        "--ffn-hidden-size",
        type=int,
        default=4096,
        help="Expected SwiGLU hidden size. Default: 4096.",
    )
    return parser.parse_args()


def load_state_dict(ckpt_path: Path) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and isinstance(ckpt.get("model"), dict):
        ckpt = ckpt["model"]
    if not isinstance(ckpt, dict):
        raise TypeError(f"unsupported checkpoint format: {type(ckpt)!r}")
    return ckpt


def candidate_keys(layer: int, module_name: str, weight_name: str) -> List[str]:
    suffix = f"layers.{layer}.{module_name}.{weight_name}.weight"
    return [
        f"decoder.{suffix}",
        f"module.decoder.{suffix}",
        suffix,
        f"module.{suffix}",
    ]


def candidate_layer_keys(layer: int, suffix: str) -> List[str]:
    layer_suffix = f"layers.{layer}.{suffix}"
    return [
        f"decoder.{layer_suffix}",
        f"module.decoder.{layer_suffix}",
        layer_suffix,
        f"module.{layer_suffix}",
    ]


def find_tensor(state: Dict[str, torch.Tensor], layer: int, module_name: str, weight_name: str) -> torch.Tensor:
    for key in candidate_keys(layer, module_name, weight_name):
        value = state.get(key)
        if value is not None:
            return value

    suffix = f"layers.{layer}.{module_name}.{weight_name}.weight"
    matches = [value for key, value in state.items() if key.endswith(suffix)]
    if len(matches) == 1:
        return matches[0]
    available = ", ".join(key for key in state if key.endswith(f"{module_name}.{weight_name}.weight"))
    raise KeyError(
        f"cannot find layer {layer} {module_name}.{weight_name}.weight; "
        f"candidate suffix={suffix}; available keys include: {available[:1000]}"
    )


def find_layer_tensor(state: Dict[str, torch.Tensor], layer: int, suffix: str) -> torch.Tensor:
    for key in candidate_layer_keys(layer, suffix):
        value = state.get(key)
        if value is not None:
            return value

    layer_suffix = f"layers.{layer}.{suffix}"
    matches = [value for key, value in state.items() if key.endswith(layer_suffix)]
    if len(matches) == 1:
        return matches[0]
    available = ", ".join(key for key in state if key.endswith(suffix))
    raise KeyError(
        f"cannot find layer {layer} tensor suffix={suffix}; "
        f"available keys include: {available[:1000]}"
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


def wants_group(args: argparse.Namespace, group: str) -> bool:
    requested = set(args.include)
    return "all" in requested or group in requested


def export_one_weight(
    *,
    out_root: Path,
    dtype_arg: str,
    layer: int,
    module_name: str,
    weight_name: str,
    tensor: torch.Tensor,
) -> List[dict]:
    file_prefix = f"decoder_layers_{layer}_{module_name}_{weight_name}_weight.bin"
    raw = tensor.contiguous()
    transposed = tensor.t().contiguous()
    entries = []

    for dtype, out_dir in output_dirs(out_root, dtype_arg):
        raw_path = out_dir / file_prefix
        transposed_path = out_dir / f"{file_prefix}.transposed"
        raw_bytes = write_tensor(raw_path, raw, dtype)
        transposed_bytes = write_tensor(transposed_path, transposed, dtype)
        entries.append(
            {
                "block": layer,
                "name": f"decoder.layers.{layer}.{module_name}.{weight_name}.weight",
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
            f"exported block={layer} {module_name}.{weight_name} dtype={dtype} "
            f"raw={raw_path} transposed={transposed_path}",
            flush=True,
        )

    return entries


def export_one_vector(
    *,
    out_root: Path,
    dtype_arg: str,
    layer: int,
    name: str,
    tensor: torch.Tensor,
) -> List[dict]:
    file_prefix = f"decoder_layers_{layer}_{name}_weight.bin"
    raw = tensor.contiguous().view(-1)
    entries = []

    for dtype, out_dir in output_dirs(out_root, dtype_arg):
        raw_path = out_dir / file_prefix
        raw_bytes = write_tensor(raw_path, raw, dtype)
        entries.append(
            {
                "block": layer,
                "name": f"decoder.layers.{layer}.{name}.weight",
                "dtype": dtype,
                "shape": list(raw.shape),
                "raw_file": str(raw_path.relative_to(out_root)),
                "raw_bytes": raw_bytes,
            }
        )
        print(
            f"exported block={layer} {name}.weight dtype={dtype} raw={raw_path}",
            flush=True,
        )

    return entries


def export_weights(args: argparse.Namespace) -> List[dict]:
    state = load_state_dict(args.ckpt)
    out_root = args.out_root
    entries = []

    for layer in args.blocks:
        if wants_group(args, "attn"):
            for attn_name in ATTN_NAMES:
                tensor = find_tensor(state, layer, "attn", attn_name)
                expected_shape = (args.hidden_size, args.hidden_size)
                if tuple(tensor.shape) != expected_shape:
                    raise ValueError(
                        f"layer {layer} attn.{attn_name}.weight shape={tuple(tensor.shape)}, "
                        f"expected={expected_shape}"
                    )
                entries.extend(
                    export_one_weight(
                        out_root=out_root,
                        dtype_arg=args.dtype,
                        layer=layer,
                        module_name="attn",
                        weight_name=attn_name,
                        tensor=tensor,
                    )
                )

        if wants_group(args, "ffn"):
            for ffn_name in FFN_NAMES:
                tensor = find_tensor(state, layer, "mlp", ffn_name)
                expected_shape = (
                    (args.ffn_hidden_size, args.hidden_size)
                    if ffn_name in ("w1", "w3")
                    else (args.hidden_size, args.ffn_hidden_size)
                )
                if tuple(tensor.shape) != expected_shape:
                    raise ValueError(
                        f"layer {layer} mlp.{ffn_name}.weight shape={tuple(tensor.shape)}, "
                        f"expected={expected_shape}"
                    )
                entries.extend(
                    export_one_weight(
                        out_root=out_root,
                        dtype_arg=args.dtype,
                        layer=layer,
                        module_name="mlp",
                        weight_name=ffn_name,
                        tensor=tensor,
                    )
                )

        if wants_group(args, "block"):
            for vector_name in BLOCK_VECTOR_NAMES:
                tensor = find_layer_tensor(state, layer, f"{vector_name}.weight")
                expected_shape = (args.hidden_size,)
                if tuple(tensor.shape) != expected_shape:
                    raise ValueError(
                        f"layer {layer} {vector_name}.weight shape={tuple(tensor.shape)}, "
                        f"expected={expected_shape}"
                    )
                entries.extend(
                    export_one_vector(
                        out_root=out_root,
                        dtype_arg=args.dtype,
                        layer=layer,
                        name=vector_name,
                        tensor=tensor,
                    )
                )

    return entries


def main() -> None:
    args = parse_args()
    args.ckpt = args.ckpt.expanduser().resolve()
    args.out_root = args.out_root.expanduser().resolve()
    entries = export_weights(args)

    manifest = {
        "schema": "fuxi_nova_block_weight_export_v2",
        "checkpoint": str(args.ckpt),
        "out_root": str(args.out_root),
        "blocks": args.blocks,
        "dtype": args.dtype,
        "include": args.include,
        "entries": entries,
    }
    manifest_path = args.out_root / "weights_export_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(f"wrote manifest={manifest_path}", flush=True)


if __name__ == "__main__":
    main()
