"""Frozen fp8 linears for running (and back-propagating through) an fp8 checkpoint.

ComfyUI's ``*_fp8_scaled`` checkpoints (e.g. ``Comfy-Org/HiDream-O1-Image``
``checkpoints/hidream_o1_image_fp8_scaled.safetensors``) store each quantized
linear as ``<name>.weight`` (``float8_e4m3fn``), ``<name>.weight_scale`` (a
float32 scalar: ``W ~= weight * scale``) and ``<name>.comfy_quant`` (JSON bytes,
``{"format": "float8_e4m3fn", "full_precision_matrix_mult": bool}``).  When
``full_precision_matrix_mult`` is true ComfyUI dequantizes the weight and runs
the matmul in the activation dtype; when it is false (HiDream: every MLP
``gate_proj``/``up_proj``) it quantizes the activation to fp8 too and runs a
scaled fp8 matmul.

:class:`Fp8Linear` reproduces both.  The fp8 weight is a frozen buffer and is
never modified.  Gradients flow to the *input* only (the adapters sit next to
this module, see :mod:`jello.adapters.lora`): the backward of the fp8-matmul path
uses the dequantized weight with a straight-through estimator for the activation
rounding, the standard QLoRA / fp8-training treatment.  ``weight`` is a
read-only dequantized view, so code that only reads base weights (the NoRA SVD,
dtype/device probes) works unchanged; anything that tries to write it in place
must check :func:`is_fp8_linear` first.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

FP8_MAX = 448.0
QUANT_SUFFIX = ".comfy_quant"


def _torch():
    import torch
    from torch import nn

    return torch, nn


def read_comfy_fp8(path: str | Path) -> dict[str, dict[str, Any]]:
    """``{module_name: {"weight", "scale", "fp8_matmul", "bias"?}}`` for every quantized linear."""

    torch, _ = _torch()
    from safetensors import safe_open

    out: dict[str, dict[str, Any]] = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        for key in sorted(k for k in keys if k.endswith(QUANT_SUFFIX)):
            name = key[: -len(QUANT_SUFFIX)]
            meta = json.loads(bytes(handle.get_tensor(key).tolist()).decode("utf-8"))
            if meta.get("format") != "float8_e4m3fn":
                raise ValueError(f"{name}: unsupported quant format {meta!r}")
            weight = handle.get_tensor(f"{name}.weight")
            if weight.dtype != torch.float8_e4m3fn:
                raise ValueError(f"{name}.weight is {weight.dtype}, expected float8_e4m3fn")
            entry = {
                "weight": weight,
                "scale": handle.get_tensor(f"{name}.weight_scale").float().reshape(()),
                "fp8_matmul": not bool(meta.get("full_precision_matrix_mult", True)),
            }
            if f"{name}.bias" in keys:
                entry["bias"] = handle.get_tensor(f"{name}.bias")
            out[name] = entry
    return out


def _make_classes():
    torch, nn = _torch()

    class _Fp8MatmulFn(torch.autograd.Function):
        """``x @ (w8 * scale)^T`` with x quantized per-tensor to e4m3 for the forward."""

        @staticmethod
        def forward(ctx, x, w8, scale, bias, out_dtype):
            shape = x.shape
            x2 = x.reshape(-1, shape[-1])
            amax = x2.detach().abs().amax().float().clamp(min=1e-12)
            x_scale = (amax / FP8_MAX).reshape(())
            x8 = (x2.float() / x_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
            rows = x8.shape[0]
            pad = (-rows) % 16
            if pad:
                x8 = torch.nn.functional.pad(x8.view(torch.uint8), (0, 0, 0, pad)).view(torch.float8_e4m3fn)
            y = torch._scaled_mm(
                x8, w8.t(), scale_a=x_scale, scale_b=scale, out_dtype=out_dtype,
                bias=None if bias is None else bias.to(out_dtype),
            )
            if pad:
                y = y[:rows]
            ctx.save_for_backward(w8, scale)
            ctx.x_dtype = x.dtype
            return y.reshape(*shape[:-1], y.shape[-1])

        @staticmethod
        def backward(ctx, grad):
            w8, scale = ctx.saved_tensors
            w = (w8.to(torch.float32) * scale).to(grad.dtype)
            return (grad @ w).to(ctx.x_dtype), None, None, None, None

    class Fp8Linear(nn.Linear):
        """A frozen ``nn.Linear`` whose weight is stored as e4m3 x per-tensor scale."""

        def __init__(self, w8: Any, scale: Any, bias: Any, *, fp8_matmul: bool, compute_dtype: Any) -> None:
            nn.Module.__init__(self)
            self.out_features, self.in_features = int(w8.shape[0]), int(w8.shape[1])
            self.register_buffer("weight_fp8", w8.contiguous())
            self.register_buffer("weight_scale", scale.float().reshape(()).to(w8.device))
            if bias is None:
                self.register_buffer("bias_buf", None)
            else:
                self.register_buffer("bias_buf", bias.to(w8.device, compute_dtype))
            self.fp8_matmul = bool(fp8_matmul)
            self.compute_dtype = compute_dtype

        # nn.Linear exposes ``weight``/``bias`` as Parameters; here they are
        # derived, read-only tensors (never trained, never written).
        @property
        def weight(self) -> Any:  # type: ignore[override]
            return (self.weight_fp8.to(torch.float32) * self.weight_scale).to(self.compute_dtype)

        @property
        def bias(self) -> Any:  # type: ignore[override]
            return self.bias_buf

        def forward(self, x: Any) -> Any:
            if self.fp8_matmul and x.is_cuda:
                return _Fp8MatmulFn.apply(x, self.weight_fp8, self.weight_scale, self.bias_buf, x.dtype)
            return torch.nn.functional.linear(x, self.weight.to(x.dtype), None if self.bias_buf is None else self.bias_buf.to(x.dtype))

        def extra_repr(self) -> str:
            return f"in={self.in_features}, out={self.out_features}, fp8_matmul={self.fp8_matmul}"

    return Fp8Linear


_FP8_LINEAR = None


def fp8_linear_class():
    global _FP8_LINEAR
    if _FP8_LINEAR is None:
        _FP8_LINEAR = _make_classes()
    return _FP8_LINEAR


def is_fp8_linear(module: Any) -> bool:
    return _FP8_LINEAR is not None and isinstance(module, _FP8_LINEAR)


def install_fp8_linears(
    model: Any,
    path: str | Path,
    *,
    fp8_matmul: bool = True,
    skip_prefixes: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Replace every ``nn.Linear`` the checkpoint quantizes with an :class:`Fp8Linear`.

    Modules named in the file but not linears in ``model`` (e.g. a quantized
    embedding table) are dequantized into the existing module's weight instead.
    ``fp8_matmul=False`` forces the dequantize-then-bf16 path everywhere
    (weight-only fp8).  Returns counts for provenance.
    """

    torch, nn = _torch()
    cls = fp8_linear_class()
    entries = read_comfy_fp8(path)
    modules = dict(model.named_modules())
    replaced = dequantized = fp8mm = skipped = 0
    for name, entry in entries.items():
        if any(name.startswith(p) for p in skip_prefixes) or name not in modules:
            skipped += 1
            continue
        module = modules[name]
        if type(module) is nn.Linear:
            device, dtype = module.weight.device, module.weight.dtype
            if tuple(module.weight.shape) != tuple(entry["weight"].shape):
                raise ValueError(f"{name}: fp8 shape {tuple(entry['weight'].shape)} != {tuple(module.weight.shape)}")
            bias = entry.get("bias", module.bias.detach() if module.bias is not None else None)
            use_mm = bool(fp8_matmul and entry["fp8_matmul"])
            new = cls(entry["weight"].to(device), entry["scale"], bias, fp8_matmul=use_mm, compute_dtype=dtype)
            parent_name, _, child = name.rpartition(".")
            setattr(modules[parent_name] if parent_name else model, child, new)
            replaced += 1
            fp8mm += int(use_mm)
        else:
            weight = getattr(module, "weight", None)
            if weight is None or tuple(weight.shape) != tuple(entry["weight"].shape):
                raise ValueError(f"{name}: cannot place fp8 tensor into {type(module).__name__}")
            with torch.no_grad():
                weight.copy_((entry["weight"].float() * entry["scale"]).to(weight.device, weight.dtype))
            dequantized += 1
    return {
        "fp8_linears": replaced,
        "fp8_matmul_linears": fp8mm,
        "dequantized_non_linear": dequantized,
        "skipped": skipped,
    }


__all__ = ["fp8_linear_class", "install_fp8_linears", "is_fp8_linear", "read_comfy_fp8"]
