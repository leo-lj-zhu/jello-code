"""CPU checks for frozen FP8 linears and NoRA adapters (``fp8_linear`` + ``lora``)."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from jello.adapters.lora import AdapterSpec, install_block_adapters  # noqa: E402
from jello.models.fp8_linear import fp8_linear_class, install_fp8_linears, is_fp8_linear  # noqa: E402


class _Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(64, 32, bias=False)


def _fp8_file(tmp_path, weight, *, fp8_matmul=False):
    from safetensors.torch import save_file

    scale = weight.abs().max() / 448.0
    meta = json.dumps({"format": "float8_e4m3fn", "full_precision_matrix_mult": not fp8_matmul}).encode()
    path = tmp_path / "w.safetensors"
    save_file(
        {
            "0.proj.weight": (weight / scale).to(torch.float8_e4m3fn),
            "0.proj.weight_scale": scale.reshape(()).float(),
            "0.proj.comfy_quant": torch.tensor(list(meta), dtype=torch.uint8),
        },
        str(path),
    )
    return path, scale


def test_fp8_nora_preserves_base_and_trains(tmp_path):
    torch.manual_seed(0)
    blocks = torch.nn.ModuleList([_Block()])
    path, scale = _fp8_file(tmp_path, blocks[0].proj.weight.detach().clone())
    counts = install_fp8_linears(blocks, path)
    assert counts["fp8_linears"] == 1 and is_fp8_linear(blocks[0].proj)
    fp8 = blocks[0].proj
    w8_before = fp8.weight_fp8.clone()
    x = torch.randn(5, 64)
    ref = fp8(x).detach()
    expected = x @ (w8_before.float() * scale).t()
    assert torch.allclose(ref, expected, atol=1e-5)

    spec = AdapterSpec(rank=4, alpha=4.0, targets=("proj",), lora_init="nora", nora_rank=16, nora_method="cpu_float64")
    handle = install_block_adapters(blocks, spec, basis_dir=tmp_path / "basis", param_dtype=torch.float32)
    wrapped = blocks[0].proj
    assert wrapped.base is fp8 and torch.equal(fp8.weight_fp8, w8_before)  # base never written
    assert torch.allclose(wrapped(x), ref, atol=1e-4)  # function-preserving at init

    handle.set_trainable(True)
    xg = x.clone().requires_grad_(True)
    wrapped(xg).square().sum().backward()
    assert wrapped.lora_A.grad is not None and wrapped.lora_A.grad.abs().sum() > 0
    assert xg.grad is not None and torch.isfinite(xg.grad).all()
    with torch.no_grad():
        wrapped.lora_A.add_(0.1)
    assert not torch.allclose(wrapped(x), ref, atol=1e-4)
    handle.reset()
    assert torch.allclose(wrapped(x), ref, atol=1e-4)


def test_fp8_linear_weight_is_read_only_view():
    cls = fp8_linear_class()
    w = torch.randn(32, 16)
    scale = w.abs().max() / 448.0
    lin = cls((w / scale).to(torch.float8_e4m3fn), scale, None, fp8_matmul=True, compute_dtype=torch.float32)
    assert lin.weight.shape == (32, 16) and not lin.weight.requires_grad
    assert torch.allclose(lin.weight, w, rtol=0.07, atol=1e-3)
    x = torch.randn(3, 16)
    assert torch.allclose(lin(x), x @ lin.weight.t(), atol=1e-5)
