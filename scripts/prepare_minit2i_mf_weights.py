#!/usr/bin/env python3
"""Convert the MiniT2I-B/16-MF JAX checkpoint's student to torch safetensors.

Run with a JAX + orbax + torch (CPU is enough) interpreter:

    python scripts/prepare_minit2i_mf_weights.py \
        --checkpoint models/MiniT2I-B-16-MF-jax/checkpoint \
        --output models/minit2i_b16_mf_torch

Writes ``model.safetensors`` (float32; keys = ``minit2i_mf.MeanFlowMMJiT``'s
state dict) and ``conversion.json`` (source repo/revision, sha256, key map).
Only ``params/net`` (the student) is converted; ``params/pt_net`` (the frozen
diffusion teacher) is the already released torch B/16 and is skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

JAX_REPO = "MiniT2I/MiniT2I-B-16-MF-jax"
JAX_REVISION = "922ce3b5d66c28e895add8e9d93f576eea88584e"
#: Student modules outside the torch release's MMJiT (state-dict root, not model.net).
AUX = {
    "aux_pooled_embedder", "h_embedder", "omega_embedder", "t_min_embedder", "t_max_embedder",
    "context_tokens", "omega_tokens", "t_min_tokens", "t_max_tokens", "time_tokens",
}
WRAPPERS = {"_flax_linear", "_flax_rmsnorm", "_flax_param", "param_tensor"}


def torch_name(parts: list[str]) -> tuple[str, str]:
    """JAX path (below params/net) -> (torch key, kind)."""
    kind = parts[-1]
    names = [p.removeprefix("layers_") for p in parts[:-1] if p not in WRAPPERS]
    if parts[-1] == "param_tensor":
        names, kind = [p.removeprefix("layers_") for p in parts if p not in WRAPPERS], "param"
    elif kind == "kernel":
        names.append("weight")
    else:
        names.append(kind)
    prefix = "" if parts[0] in AUX else "model.net."
    return prefix + ".".join(names), kind


def to_torch_layout(value: np.ndarray, parts: list[str], kind: str) -> np.ndarray:
    if kind != "kernel":
        return value
    if value.ndim == 4:  # flax Conv (kh, kw, in, out) -> torch (out, in, kh, kw)
        return value.transpose(3, 2, 0, 1)
    if value.ndim == 2:  # flax Dense (in, out) -> torch Linear (out, in)
        return value.T
    if value.ndim == 1 and "_flax_rmsnorm" in parts:  # RMSNorm scale
        return value
    raise ValueError(f"unexpected kernel {'/'.join(parts)} {value.shape}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    import orbax.checkpoint as ocp
    import torch
    from safetensors.torch import save_file

    restored = ocp.PyTreeCheckpointer().restore(str(args.checkpoint.resolve()))
    student = restored["params"]["net"]
    tensors, key_map = {}, {}

    def walk(tree, parts):
        if isinstance(tree, dict):
            for key in sorted(tree):
                walk(tree[key], parts + [str(key)])
            return
        name, kind = torch_name(parts)
        value = to_torch_layout(np.asarray(tree, dtype=np.float32), parts, kind)
        if name in tensors:
            raise ValueError(f"two JAX leaves map to {name}")
        tensors[name] = torch.from_numpy(np.ascontiguousarray(value))
        key_map["/".join(parts)] = name

    walk(student, [])
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "model.safetensors"
    save_file(tensors, str(path), metadata={"source": f"{JAX_REPO}@{JAX_REVISION}"})
    record = {
        "source_repo": JAX_REPO,
        "source_revision": JAX_REVISION,
        "source_subtree": "params/net",
        "num_tensors": len(tensors),
        "num_parameters": int(sum(t.numel() for t in tensors.values())),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "key_map": key_map,
    }
    (args.output / "conversion.json").write_text(json.dumps(record, indent=1))
    print(json.dumps({k: v for k, v in record.items() if k != "key_map"}, indent=1))


if __name__ == "__main__":
    main()
