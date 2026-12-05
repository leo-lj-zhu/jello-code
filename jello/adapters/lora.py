"""Per-block learned adapters for the Scale-RAE Lamarckian inner loop.

``scale_rae.py`` learns one scalar residual-strength gate per loop.  This
module adds the "full" Lamarckian state: a low-rank LoRA update on the linear layers
of every LightningDiT block plus an optional additive offset on each block's
AdaLN modulation output.  Both are keyed by *base block index*, so they stay
meaningful when a child's loop topology differs from its parent's: blocks are
shared weights, and a loop only changes how often a block is traversed.

Design constraints:

* Function preserving at initialisation.  LoRA ``B`` and the AdaLN offsets
  start at zero, so an untrained adapter reproduces the frozen model exactly.
* Idempotent installation.  The wrappers are installed once per process on
  the base block objects and reused by every candidate; a candidate only
  loads/resets parameter *values*.  This keeps torch.compile'd leaf blocks
  usable (the compiled graph sees the same module structure every time).
* Content-addressed persistence.  A candidate's adapter tensors are written
  to ``<state_dir>/<sha256>.safetensors``; the search state carries only the
  reference and hash, which keeps checkpoints small and makes state transfer
  across GPU worker processes a file path instead of a tensor tree.

The module imports torch lazily inside functions so that importing
``jello`` on a CPU test host stays cheap.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any


DEFAULT_TARGETS: tuple[str, ...] = ("attn.qkv", "attn.proj", "mlp.w12", "mlp.w3")
STATE_SCHEMA = "loop_dit_rae_adapter_state_v1"
LORA_INITS: tuple[str, ...] = ("gaussian", "nora", "pissa", "tara")
NORA_BASIS_SCHEMA = "loop_dit_nora_basis_v1"
#: How the pretrained weight's top-``nora_rank`` SVD basis is computed.
#: ``cpu_float64`` (default; the Scale-RAE path) is a full float64 SVD on the
#: host.  ``device_float32`` is a full float32 ``torch.linalg.svd`` on the
#: weight's own device, and ``device_lowrank`` a seeded randomized SVD (power
#: iterations) there: on a GPU these turn the one-time cost of hundreds of
#: 12288 x 4096 matrices from hours into minutes.  Bases from different
#: methods are cached under different manifest keys and file names.
NORA_METHODS: tuple[str, ...] = ("cpu_float64", "device_float32", "device_lowrank")
DEFAULT_NORA_METHOD = "cpu_float64"
RANDOMIZED_OVERSAMPLE = 64
RANDOMIZED_POWER_ITERATIONS = 6
RANDOMIZED_SEED = 0
TARA_INIT_SCHEMA = "loop_dit_tara_init_v1"


@dataclass(frozen=True)
class AdapterSpec:
    """What the learned per-block state consists of."""

    rank: int = 0
    alpha: float | None = None
    targets: tuple[str, ...] = DEFAULT_TARGETS
    adaln_offsets: bool = False
    init_seed: int = 0
    init_scale: float = 1.0
    # ``nora`` (Li et al., ICCV 2025): frozen
    # outer factors from the SVD of each pretrained weight, trainable inner
    # factors between them seeded from the square roots of the leading
    # singular values, and the base weight residualised so the initial
    # function is still the pretrained one.  ``nora_rank`` is the frozen outer
    # rank r_out; the trainable inner width is ``nora_rank // rank``.
    # ``pissa`` (Meng et al., 2024): ordinary trainable ``B``/``A`` started at
    # the top-``rank`` singular triplets, ``B = U_r sqrt(S_r)``,
    # ``A = sqrt(S_r) V_r^T``, with the base residualised.  It reuses the NoRA
    # basis cache when ``nora_rank >= rank`` (the leading triplets are the same).
    # ``tara`` (Kim & Park, arXiv 2609.02639): the same structure, but ``BA``
    # is the curvature-weighted rank-``rank`` approximation
    # ``S_G^-1 SVD_r(S_G W S_X) S_X^-1`` from K-FAC activation / output-gradient
    # covariances collected on reward-gradient calibration trajectories.  The
    # factors are precomputed (``tara_factors``) into ``init_path``.
    lora_init: str = "gaussian"
    nora_rank: int = 0
    init_path: str | None = None
    # How the NoRA / PiSSA SVD basis is computed (``NORA_METHODS``).  Part of
    # the spec because the basis defines what an inherited inner factor means:
    # a learned state is only valid in the basis it was trained in.
    nora_method: str = DEFAULT_NORA_METHOD

    def __post_init__(self) -> None:
        if isinstance(self.rank, bool) or int(self.rank) < 0:
            raise ValueError("adapter rank must be a non-negative integer")
        object.__setattr__(self, "rank", int(self.rank))
        init = str(self.lora_init).strip().lower()
        if init not in LORA_INITS:
            raise ValueError(f"adapter lora_init must be one of {LORA_INITS}")
        object.__setattr__(self, "lora_init", init)
        object.__setattr__(self, "nora_rank", int(self.nora_rank or 0))
        method = str(self.nora_method or DEFAULT_NORA_METHOD).strip().lower()
        if method not in NORA_METHODS:
            raise ValueError(f"adapter nora_method must be one of {NORA_METHODS}")
        object.__setattr__(self, "nora_method", method)
        if init == "nora" and (
            self.rank <= 0
            or self.nora_rank < self.rank
            or self.nora_rank % self.rank
        ):
            raise ValueError(
                "lora_init 'nora' needs rank > 0 and nora_rank a positive multiple of rank"
            )
        if init == "pissa" and self.rank <= 0:
            raise ValueError("lora_init 'pissa' needs rank > 0")
        if init == "tara" and (self.rank <= 0 or not self.init_path):
            raise ValueError("lora_init 'tara' needs rank > 0 and an init_path")
        object.__setattr__(
            self, "init_path", None if not self.init_path else str(self.init_path)
        )
        object.__setattr__(
            self, "targets", tuple(str(target) for target in self.targets)
        )
        if self.alpha is not None and float(self.alpha) <= 0:
            raise ValueError("adapter alpha must be positive when given")
        object.__setattr__(self, "adaln_offsets", bool(self.adaln_offsets))
        object.__setattr__(self, "init_seed", int(self.init_seed))

    @property
    def enabled(self) -> bool:
        return self.rank > 0 or self.adaln_offsets

    @property
    def scaling(self) -> float:
        if self.rank <= 0:
            return 0.0
        alpha = float(self.rank if self.alpha is None else self.alpha)
        return alpha / float(self.rank)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "alpha": self.alpha,
            "targets": list(self.targets),
            "adaln_offsets": self.adaln_offsets,
            "init_seed": self.init_seed,
            "init_scale": self.init_scale,
            # Only recorded when set, so gaussian states match older runs.
            **(
                {"lora_init": self.lora_init, "nora_rank": self.nora_rank}
                if self.lora_init != "gaussian"
                else {}
            ),
            **({"init_path": self.init_path} if self.init_path else {}),
            # Only recorded when non-default, so older states/provenance match.
            **(
                {"nora_method": self.nora_method}
                if self.nora_method != DEFAULT_NORA_METHOD
                else {}
            ),
        }

    @classmethod
    def from_config(cls, config: Any) -> "AdapterSpec":
        """Read the ``rae_adapter_*`` fields of an evaluation config."""

        targets = getattr(config, "rae_adapter_targets", None) or DEFAULT_TARGETS
        if isinstance(targets, str):
            targets = tuple(part.strip() for part in targets.split(",") if part.strip())
        return cls(
            rank=int(getattr(config, "rae_adapter_rank", 0) or 0),
            alpha=getattr(config, "rae_adapter_alpha", None),
            targets=tuple(targets),
            adaln_offsets=bool(getattr(config, "rae_adapter_adaln_offsets", False)),
            init_seed=int(getattr(config, "rae_adapter_init_seed", 0) or 0),
            init_scale=float(getattr(config, "rae_adapter_init_scale", 1.0) or 1.0),
            lora_init=str(getattr(config, "rae_adapter_lora_init", "gaussian") or "gaussian"),
            nora_rank=int(getattr(config, "rae_adapter_nora_rank", 0) or 0),
            init_path=getattr(config, "rae_adapter_init_path", None) or None,
            nora_method=str(
                getattr(config, "rae_adapter_nora_method", None) or DEFAULT_NORA_METHOD
            ),
        )


def _torch():
    import torch
    from torch import nn

    return torch, nn


def _resolve_submodule(root: Any, dotted: str) -> tuple[Any, str]:
    parts = dotted.split(".")
    parent = root
    for name in parts[:-1]:
        parent = getattr(parent, name)
    return parent, parts[-1]


def _unwrap_block(block: Any) -> Any:
    """Return the eager module behind a ``torch.compile`` wrapper, if any."""

    return getattr(block, "_orig_mod", block)


def _is_fp8_base(base: Any) -> bool:
    from jello.models.fp8_linear import is_fp8_linear

    return is_fp8_linear(base)


def _subtract_delta(weight: Any, delta: Any) -> None:
    """``weight -= delta`` in place, keeping the base dtype.

    ``delta`` is a float64 tensor.  An fp32 weight takes the historical
    ``weight.sub_(round(delta))`` path bit-for-bit.  A reduced-precision weight
    (bf16 PixelUMM) is residualised in float64 and rounded to the base dtype
    once; subtracting a separately rounded bf16 ``delta`` would round twice.
    """

    torch, _ = _torch()
    with torch.no_grad():
        if weight.dtype == torch.float32:
            weight.sub_(delta.to(weight.device, weight.dtype))
            return
        residual = weight.detach().to("cpu", torch.float64)
        residual.sub_(delta.to("cpu", torch.float64))
        weight.copy_(residual.to(weight.dtype))


def _make_lora_linear_class():
    torch, nn = _torch()

    class LoRALinear(nn.Module):
        """``base(x) + scaling * B(A(x))`` with a zero-initialised ``B``.

        With a NoRA ``basis`` (``U``, ``Vh``, ``sqrt_s`` from the pretrained
        weight's SVD) the update is ``scaling * U B A Vh x`` instead: ``U``/``Vh``
        are frozen buffers, ``A``/``B`` are the trainable inner factors and start
        at ``diag(sqrt_s)`` slices, and the base weight is residualised once
        here so the wrapped layer still computes the pretrained function.

        ``param_dtype`` is the dtype of the trainable ``A``/``B`` (default: the
        base weight's).  A bf16 backbone wants fp32 masters: an AdamW step of
        ~1e-4 on a bf16 parameter of magnitude ~1 is below half a bf16 ulp and
        is rounded away.  The forward casts them to the activation dtype, and
        the frozen ``U``/``Vh`` buffers (and the residualised base weight) stay
        in the base dtype.
        """

        def __init__(
            self,
            base: Any,
            rank: int,
            scaling: float,
            key: str,
            *,
            basis: Any = None,
            factors: Any = None,
            init_name: str | None = None,
            param_dtype: Any = None,
        ) -> None:
            super().__init__()
            if not isinstance(base, nn.Linear):
                raise TypeError(
                    f"LoRA target {key!r} must be an nn.Linear, got {type(base).__name__}"
                )
            self.base = base
            self.rank = int(rank)
            self.scaling = float(scaling)
            self.adapter_key = str(key)
            self.lora_init = "gaussian" if basis is None else "nora"
            # Calibration accumulator (``tara_calibration``); None otherwise.
            self.calibration = None
            weight = base.weight
            pdtype = weight.dtype if param_dtype is None else param_dtype
            if factors is not None:
                # PiSSA / TaRA: plain trainable B (d_out x r) and A (r x d_in)
                # whose product at init is ``b0 @ a0`` (the effective update,
                # scaling included), with the base residualised by it.
                self.lora_init = str(init_name or "pissa")
                self.nora_U = None
                self.nora_Vh = None
                b0, a0 = factors
                if tuple(b0.shape) != (base.out_features, self.rank) or tuple(a0.shape) != (
                    self.rank,
                    base.in_features,
                ):
                    raise ValueError(
                        f"{key}: init factors {tuple(b0.shape)} x {tuple(a0.shape)} do not "
                        f"match rank {self.rank} on {base.out_features}x{base.in_features}"
                    )
                root = float(self.scaling) ** 0.5
                self.register_buffer(
                    "init_B", (b0.to(torch.float64) / root).to(weight.device, pdtype).contiguous().clone()
                )
                self.register_buffer(
                    "init_A", (a0.to(torch.float64) / root).to(weight.device, pdtype).contiguous().clone()
                )
                self.lora_A = nn.Parameter(self.init_A.clone())
                self.lora_B = nn.Parameter(self.init_B.clone())
                if _is_fp8_base(base):
                    raise NotImplementedError(f"{key}: PiSSA/TaRA on a frozen fp8 base; use NoRA")
                delta = b0.to(weight.device, torch.float64) @ a0.to(weight.device, torch.float64)
                _subtract_delta(base.weight, delta)
            elif basis is None:
                self.nora_U = None
                self.nora_Vh = None
                self.lora_A = nn.Parameter(
                    torch.zeros(self.rank, base.in_features, dtype=pdtype, device=weight.device)
                )
                self.lora_B = nn.Parameter(
                    torch.zeros(base.out_features, self.rank, dtype=pdtype, device=weight.device)
                )
            else:
                u, vh, sqrt_s = basis
                outer = int(sqrt_s.shape[0])
                inner = outer // self.rank
                self.nora_inner = inner
                # Fresh copies: a basis loaded from the cache file and one just
                # computed must not differ in memory layout, or CPU BLAS rounds
                # the same values differently in different workers.
                self.register_buffer("nora_U", u.to(weight.device, weight.dtype).contiguous().clone())
                self.register_buffer("nora_Vh", vh.to(weight.device, weight.dtype).contiguous().clone())
                self.register_buffer("nora_sqrt_s", sqrt_s.to(weight.device, torch.float32).contiguous().clone())
                self.lora_A = nn.Parameter(
                    torch.zeros(inner, outer, dtype=pdtype, device=weight.device)
                )
                self.lora_B = nn.Parameter(
                    torch.zeros(outer, inner, dtype=pdtype, device=weight.device)
                )
                self.reset_nora()
                # W' = W - scaling * U_k S_k V_k^T, computed in float64 from the
                # factors the forward pass will actually use (rounded to the
                # base dtype: a no-op for fp32), so base + adapter reproduces W
                # at the initial inner factors up to the base dtype's precision
                # however accurate the SVD was.
                u_used = u[:, :inner].to(weight.dtype).to(torch.float64)
                vh_used = vh[:inner].to(weight.dtype).to(torch.float64)
                s_k = sqrt_s[:inner].to(weight.dtype).to(torch.float64).square()
                if _is_fp8_base(base):
                    # The fp8 base is frozen bit-exact and cannot be
                    # residualised in place: subtract the same init delta in
                    # the forward instead (``base(x) - scaling * U_k S_k V_k^T x``),
                    # which is the residualised base up to rounding.
                    self.register_buffer(
                        "residual_U", (u_used * s_k * self.scaling).to(weight.device, weight.dtype).contiguous()
                    )
                    self.register_buffer("residual_Vh", vh_used.to(weight.device, weight.dtype).contiguous())
                else:
                    delta = (u_used * s_k) @ vh_used
                    _subtract_delta(base.weight, delta * self.scaling)
            self.enabled = True

        def reset_init(self) -> None:
            """Return a non-gaussian adapter to its function-preserving start."""

            if self.lora_init == "nora":
                self.reset_nora()
                return
            with torch.no_grad():
                self.lora_A.copy_(self.init_A)
                self.lora_B.copy_(self.init_B)

        def reset_nora(self) -> None:
            with torch.no_grad():
                inner = self.nora_inner
                diag = torch.diag(self.nora_sqrt_s)
                self.lora_A.copy_(diag[:inner, :].to(self.lora_A.dtype))
                self.lora_B.copy_(diag[:, :inner].to(self.lora_B.dtype))

        def forward(self, x: Any) -> Any:
            out = self.base(x)
            residual_u = getattr(self, "residual_U", None)
            if residual_u is not None:
                linear0 = torch.nn.functional.linear
                out = out - linear0(linear0(x, self.residual_Vh.to(x.dtype)), residual_u.to(x.dtype))
            if not self.enabled:
                return out
            linear = torch.nn.functional.linear
            lora_a, lora_b = self.lora_A, self.lora_B
            if lora_a.dtype != x.dtype and not torch.is_autocast_enabled(x.device.type):
                # fp32 master adapters under a bf16 forward without autocast
                # (under autocast ``linear`` casts them itself, as before).
                lora_a, lora_b = lora_a.to(x.dtype), lora_b.to(x.dtype)
            if self.nora_U is not None:
                update = linear(linear(linear(linear(x, self.nora_Vh), lora_a), lora_b), self.nora_U)
            else:
                update = linear(linear(x, lora_a), lora_b)
            result = out + update * self.scaling
            if self.calibration is not None and result.requires_grad:
                _register_calibration_hook(self.calibration, x, result)
            return result

    return LoRALinear


def _make_adaln_offset_class():
    torch, nn = _torch()

    class AdaLNOffset(nn.Module):
        """Adds a learned per-block bias to the AdaLN modulation output."""

        def __init__(self, modulation: Any, width: int, key: str, *, dtype: Any, device: Any) -> None:
            super().__init__()
            self.modulation = modulation
            self.adapter_key = str(key)
            self.offset = nn.Parameter(torch.zeros(int(width), dtype=dtype, device=device))
            self.enabled = True

        def forward(self, c: Any) -> Any:
            out = self.modulation(c)
            if not self.enabled:
                return out
            return out + self.offset

    return AdaLNOffset


@dataclass
class AdapterHandle:
    """Bookkeeping for adapters installed on one stack of base blocks."""

    spec: AdapterSpec
    lora: dict[str, Any] = field(default_factory=dict)
    adaln: dict[str, Any] = field(default_factory=dict)
    # Set when this install computed or loaded NoRA/PiSSA bases: method, how
    # many were computed vs read from the cache, and the compute wall time.
    basis_info: dict[str, Any] = field(default_factory=dict)

    @property
    def modules(self) -> dict[str, Any]:
        merged: dict[str, Any] = dict(self.lora)
        merged.update(self.adaln)
        return merged

    def parameters(self) -> tuple[Any, ...]:
        params: list[Any] = []
        for key in sorted(self.lora):
            module = self.lora[key]
            params.extend((module.lora_A, module.lora_B))
        for key in sorted(self.adaln):
            params.append(self.adaln[key].offset)
        return tuple(params)

    def set_trainable(self, flag: bool) -> None:
        for parameter in self.parameters():
            parameter.requires_grad_(bool(flag))

    def set_enabled(self, flag: bool) -> None:
        for module in self.modules.values():
            module.enabled = bool(flag)

    def state_tensors(self) -> dict[str, Any]:
        """Detached CPU tensors keyed by ``lora:<block>:<target>:{A,B}``."""

        tensors: dict[str, Any] = {}
        for key in sorted(self.lora):
            module = self.lora[key]
            tensors[f"{key}:A"] = module.lora_A.detach().to("cpu", copy=True)
            tensors[f"{key}:B"] = module.lora_B.detach().to("cpu", copy=True)
        for key in sorted(self.adaln):
            tensors[key] = self.adaln[key].offset.detach().to("cpu", copy=True)
        return tensors

    def load_tensors(self, tensors: Mapping[str, Any], *, strict: bool = False) -> int:
        """Copy values into the installed adapters; returns the count loaded."""

        torch, _ = _torch()
        loaded = 0
        missing: list[str] = []
        with torch.no_grad():
            for key in sorted(self.lora):
                module = self.lora[key]
                for suffix, parameter in (("A", module.lora_A), ("B", module.lora_B)):
                    value = tensors.get(f"{key}:{suffix}")
                    if value is None:
                        missing.append(f"{key}:{suffix}")
                        continue
                    if tuple(value.shape) != tuple(parameter.shape):
                        raise ValueError(
                            f"adapter tensor {key}:{suffix} has shape {tuple(value.shape)}; "
                            f"installed parameter expects {tuple(parameter.shape)}"
                        )
                    parameter.copy_(value.to(parameter.device, parameter.dtype))
                    loaded += 1
            for key in sorted(self.adaln):
                parameter = self.adaln[key].offset
                value = tensors.get(key)
                if value is None:
                    missing.append(key)
                    continue
                if tuple(value.shape) != tuple(parameter.shape):
                    raise ValueError(
                        f"adapter tensor {key} has shape {tuple(value.shape)}; "
                        f"installed parameter expects {tuple(parameter.shape)}"
                    )
                parameter.copy_(value.to(parameter.device, parameter.dtype))
                loaded += 1
        if strict and missing:
            raise KeyError(f"adapter state is missing tensors: {missing[:5]}")
        return loaded

    def reset(self, seed: int | None = None) -> None:
        """Return every adapter to its function-preserving initial state.

        ``A`` is re-drawn from a seeded generator so a reset is reproducible
        across processes and hosts; ``B`` and AdaLN offsets are zeroed.  NoRA
        modules return to their ``diag(sqrt_s)`` inner factors instead.
        """

        torch, _ = _torch()
        seed = self.spec.init_seed if seed is None else int(seed)
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        with torch.no_grad():
            for key in sorted(self.lora):
                module = self.lora[key]
                if getattr(module, "lora_init", "gaussian") != "gaussian":
                    module.reset_init()
                    continue
                fan_in = int(module.lora_A.shape[1])
                bound = self.spec.init_scale / float(fan_in) ** 0.5
                sample = torch.empty(module.lora_A.shape, dtype=torch.float32).uniform_(
                    -bound, bound, generator=generator
                )
                module.lora_A.copy_(sample.to(module.lora_A.device, module.lora_A.dtype))
                module.lora_B.zero_()
            for key in sorted(self.adaln):
                self.adaln[key].offset.zero_()


# ---------------------------------------------------------------------------
# NoRA basis: computed once, shared by every worker through a locked cache


@contextmanager
def _locked(directory: Path):
    import fcntl

    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / ".lock", "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _weight_fingerprint(weight: Any) -> str:
    """Identity of a pretrained weight: shape, dtype and raw bytes.

    No floating-point reduction is involved.  An earlier version hashed a
    float64 sum, whose last bits depend on the CPU thread count, so a
    single-process smoke and 8-thread GPU workers disagreed for 52 of 128
    weights and recomputed their bases.  Dtypes numpy cannot represent (bf16)
    are hashed through a uint8 view of the same bytes; fp32 digests are
    unchanged.
    """

    torch, _ = _torch()
    digest = hashlib.sha256()
    digest.update(json.dumps([list(weight.shape), str(weight.dtype)]).encode())
    flat = weight.detach().to("cpu").contiguous().view(-1)
    try:
        raw = flat.numpy()
    except TypeError:
        raw = flat.view(torch.uint8).numpy()
    digest.update(raw.tobytes())
    return digest.hexdigest()[:16]


def _randomized_svd(
    matrix: Any,
    outer: int,
    *,
    oversample: int = RANDOMIZED_OVERSAMPLE,
    power_iterations: int = RANDOMIZED_POWER_ITERATIONS,
    seed: int = RANDOMIZED_SEED,
) -> tuple[Any, Any, Any]:
    """Top-``outer`` SVD of a float32 ``matrix`` by randomized subspace iteration.

    Halko-Martinsson-Tropp with QR re-orthonormalisation after every product
    and a ``seed``-ed generator on the matrix's own device (``torch.svd_lowrank``
    cannot be seeded), so the result is reproducible for one device type.  The
    cost is a handful of ``(m x n) @ (n x q)`` products plus an SVD of a
    ``q x n`` matrix, with ``q = outer + oversample``.
    """

    torch, _ = _torch()
    rows, cols = matrix.shape
    width = min(int(outer) + int(oversample), rows, cols)
    generator = torch.Generator(device=matrix.device).manual_seed(int(seed))
    sketch = torch.randn(cols, width, generator=generator, device=matrix.device, dtype=matrix.dtype)
    basis = matrix @ sketch
    for _ in range(int(power_iterations)):
        basis, _r = torch.linalg.qr(basis)
        right, _r = torch.linalg.qr(matrix.T @ basis)
        basis = matrix @ right
    basis, _r = torch.linalg.qr(basis)
    small = basis.T @ matrix
    u_small, s, vh = torch.linalg.svd(small, full_matrices=False)
    return (basis @ u_small)[:, :outer], s[:outer], vh[:outer]


def _svd_basis(
    weight: Any, outer: int, method: str = DEFAULT_NORA_METHOD
) -> tuple[Any, Any, Any]:
    """Top-``outer`` SVD factors with canonical signs, as float32 CPU tensors.

    Singular vectors are unique only up to sign.  Lamarckian children move
    between GPU workers, and an inherited inner factor applied in a
    sign-flipped basis computes a different function, so every worker has to
    see the same basis: it is computed once and cached, and each left singular
    vector's largest-magnitude entry is made positive.

    ``method`` (see ``NORA_METHODS``): ``cpu_float64`` is the full float64 SVD
    on the host (Scale-RAE's default); ``device_float32`` a full float32 SVD on
    the weight's device; ``device_lowrank`` a seeded randomized SVD on the
    weight's device.  Whatever the method, ``LoRALinear`` residualises the base
    weight with the exact factors returned here, so the initial function does
    not depend on the SVD's accuracy.
    """

    torch, _ = _torch()
    if method not in NORA_METHODS:
        raise ValueError(f"unknown NoRA basis method {method!r}; expected one of {NORA_METHODS}")
    if outer > min(weight.shape):
        raise ValueError(f"nora_rank {outer} exceeds min{tuple(weight.shape)}")
    if method == "cpu_float64":
        matrix = weight.detach().to("cpu", torch.float64)
        u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
        u, s, vh = u[:, :outer], s[:outer], vh[:outer]
    else:
        matrix = weight.detach().to(torch.float32)
        if method == "device_float32":
            u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
            u, s, vh = u[:, :outer], s[:outer], vh[:outer]
        else:
            u, s, vh = _randomized_svd(matrix, outer)
        del matrix
    pivot = u.abs().argmax(dim=0)
    signs = torch.sign(u[pivot, torch.arange(outer, device=u.device)])
    signs[signs == 0] = 1.0
    u_out = (u * signs).float().cpu()
    vh_out = (vh * signs[:, None]).float().cpu()
    return u_out, vh_out, s.sqrt().float().cpu()


NORA_MANIFEST = "manifest.json"


def _basis_manifest_key(key: str, outer: int, method: str) -> str:
    """Manifest key of one target's basis.

    The default (Scale-RAE) method keeps its historical key and file names, so
    existing caches and manifests stay valid; every other method is part of
    both, so a GPU-computed basis can never be mistaken for a CPU float64 one.
    """

    if method == DEFAULT_NORA_METHOD:
        return f"{key}:r{outer}"
    return f"{key}:r{outer}:{method}"


def _basis_file_name(key: str, outer: int, method: str, weight: Any) -> str:
    stem = f"{key.replace(':', '_')}-r{outer}"
    if method != DEFAULT_NORA_METHOD:
        stem += f"-{method}"
    return f"{stem}-{_weight_fingerprint(weight)}.safetensors"


def _load_or_compute_bases(
    targets: Sequence[tuple[str, Any]],
    outer: int,
    basis_dir: Path,
    *,
    method: str = DEFAULT_NORA_METHOD,
    stats: dict[str, Any] | None = None,
) -> dict[str, tuple[Any, Any, Any]]:
    """Load each target's basis, computing and caching any that are missing.

    ``manifest.json`` pins the file each target uses in this directory, so a
    resumed run (or a worker with a different fingerprint) reuses exactly the
    basis its inherited adapters were trained in rather than a recomputed one.
    Manifest keys and file names carry ``method`` unless it is the default, so
    bases from different methods never mix.  ``stats`` (optional) receives
    ``computed`` / ``loaded`` counts and ``compute_seconds`` for provenance.
    """

    import time

    from safetensors.torch import load_file, save_file

    torch, _ = _torch()
    bases: dict[str, tuple[Any, Any, Any]] = {}
    manifest_path = basis_dir / NORA_MANIFEST
    computed = loaded = 0
    compute_seconds = 0.0
    on_cuda = False
    with _locked(basis_dir):
        manifest: dict[str, str] = {}
        if manifest_path.exists():
            manifest = dict(json.loads(manifest_path.read_text()).get("files", {}))
        changed = False
        previous_threads = torch.get_num_threads()
        try:
            # Other workers wait on the lock, so the computing one may use the
            # whole machine for the one-time SVDs.
            torch.set_num_threads(max(previous_threads, min(32, os.cpu_count() or 1)))
            for key, weight in targets:
                manifest_key = _basis_manifest_key(key, outer, method)
                pinned = manifest.get(manifest_key)
                if pinned and (basis_dir / pinned).exists():
                    tensors = load_file(str(basis_dir / pinned))
                    if tuple(tensors["U"].shape) != (weight.shape[0], outer) or tuple(
                        tensors["Vh"].shape
                    ) != (outer, weight.shape[1]):
                        raise ValueError(f"pinned NoRA basis {pinned} does not match {key}")
                    bases[key] = (tensors["U"], tensors["Vh"], tensors["sqrt_s"])
                    loaded += 1
                    continue
                name = _basis_file_name(key, outer, method, weight)
                path = basis_dir / name
                manifest[manifest_key] = name
                changed = True
                if path.exists():
                    tensors = load_file(str(path))
                    bases[key] = (tensors["U"], tensors["Vh"], tensors["sqrt_s"])
                    loaded += 1
                    continue
                started = time.perf_counter()
                u, vh, sqrt_s = _svd_basis(weight, outer, method)
                if weight.device.type == "cuda":
                    on_cuda = True
                    torch.cuda.synchronize(weight.device)
                compute_seconds += time.perf_counter() - started
                computed += 1
                handle, temp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".safetensors", dir=basis_dir)
                os.close(handle)
                try:
                    save_file(
                        {"U": u.contiguous(), "Vh": vh.contiguous(), "sqrt_s": sqrt_s.contiguous()},
                        temp_name,
                        metadata={"schema": NORA_BASIS_SCHEMA, "key": key, "method": method},
                    )
                    os.replace(temp_name, path)
                finally:
                    if os.path.exists(temp_name):
                        os.unlink(temp_name)
                bases[key] = (u, vh, sqrt_s)
            if changed:
                handle, temp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=basis_dir)
                os.close(handle)
                Path(temp_name).write_text(
                    json.dumps({"schema": NORA_BASIS_SCHEMA, "files": manifest}, indent=1, sort_keys=True)
                )
                os.replace(temp_name, manifest_path)
        finally:
            torch.set_num_threads(previous_threads)
    if on_cuda:
        # Give the SVD workspaces back before training allocates its own.
        torch.cuda.empty_cache()
    if stats is not None:
        stats.update(
            method=method,
            computed=computed,
            loaded=loaded,
            compute_seconds=round(compute_seconds, 3),
        )
    return bases


def install_block_adapters(
    blocks: Sequence[Any],
    spec: AdapterSpec,
    *,
    basis_dir: str | os.PathLike[str] | None = None,
    param_dtype: Any = None,
) -> AdapterHandle:
    """Install (or reuse) LoRA/AdaLN wrappers on a stack of base blocks.

    ``basis_dir`` holds the shared NoRA SVD cache; it must be the same path
    for every worker of a run.  It is unused by the gaussian init.
    ``param_dtype`` is the dtype of the trainable LoRA factors (default: each
    base weight's); a bf16 backbone passes ``torch.float32`` for fp32 masters.
    """

    torch, nn = _torch()
    handle = AdapterHandle(spec=spec)
    if not spec.enabled:
        return handle
    LoRALinear = _make_lora_linear_class()
    AdaLNOffset = _make_adaln_offset_class()
    bases: dict[str, tuple[Any, Any, Any]] = {}
    factors: dict[str, tuple[Any, Any]] = {}
    if spec.rank > 0 and spec.lora_init == "tara":
        from safetensors.torch import load_file

        stored = load_file(str(spec.init_path))
        for index in range(len(blocks)):
            for target in spec.targets:
                key = f"lora:{index}:{target}"
                if f"{key}:B0" not in stored:
                    raise KeyError(f"TaRA init {spec.init_path} has no factors for {key}")
                factors[key] = (stored[f"{key}:B0"], stored[f"{key}:A0"])
    if spec.rank > 0 and spec.lora_init in ("nora", "pissa"):
        pending = []
        for index, raw_block in enumerate(blocks):
            block = _unwrap_block(raw_block)
            for target in spec.targets:
                key = f"lora:{index}:{target}"
                parent, name = _resolve_submodule(block, target)
                existing = getattr(parent, name)
                if getattr(existing, "adapter_key", None) != key:
                    pending.append((key, existing.weight))
        if pending:
            root = Path(basis_dir) if basis_dir is not None else Path(tempfile.gettempdir()) / "loop_dit_nora_basis"
            outer = spec.nora_rank if spec.nora_rank >= spec.rank else spec.rank
            handle.basis_info = {}
            bases = _load_or_compute_bases(
                pending, outer, root, method=spec.nora_method, stats=handle.basis_info
            )
    if spec.lora_init == "pissa":
        for key, (u, vh, sqrt_s) in list(bases.items()):
            r = spec.rank
            factors[key] = (u[:, :r] * sqrt_s[:r], sqrt_s[:r, None] * vh[:r])
        bases = {}
    for index, raw_block in enumerate(blocks):
        block = _unwrap_block(raw_block)
        if spec.rank > 0:
            for target in spec.targets:
                key = f"lora:{index}:{target}"
                parent, name = _resolve_submodule(block, target)
                existing = getattr(parent, name)
                if getattr(existing, "adapter_key", None) == key:
                    module = existing
                    if int(module.rank) != spec.rank:
                        raise ValueError(
                            f"{key} was installed with rank {module.rank}; "
                            f"cannot switch to rank {spec.rank} in-process"
                        )
                    if getattr(module, "lora_init", "gaussian") != spec.lora_init:
                        raise ValueError(
                            f"{key} was installed with lora_init {module.lora_init!r}; "
                            f"cannot switch to {spec.lora_init!r} in-process"
                        )
                    module.scaling = spec.scaling
                else:
                    module = LoRALinear(
                        existing,
                        spec.rank,
                        spec.scaling,
                        key,
                        basis=bases.get(key),
                        factors=factors.get(key),
                        init_name=spec.lora_init,
                        param_dtype=param_dtype,
                    )
                    setattr(parent, name, module)
                handle.lora[key] = module
        if spec.adaln_offsets:
            key = f"adaln:{index}"
            existing = getattr(block, "adaLN_modulation", None)
            if existing is None:
                raise AttributeError(
                    f"block {index} has no adaLN_modulation; cannot install AdaLN offsets"
                )
            if getattr(existing, "adapter_key", None) == key:
                module = existing
            else:
                last_linear = None
                for child in reversed(list(existing.modules())):
                    if isinstance(child, nn.Linear):
                        last_linear = child
                        break
                if last_linear is None:
                    raise TypeError(
                        f"block {index} adaLN_modulation has no Linear; cannot size the offset"
                    )
                module = AdaLNOffset(
                    existing,
                    int(last_linear.out_features),
                    key,
                    dtype=last_linear.weight.dtype,
                    device=last_linear.weight.device,
                )
                setattr(block, "adaLN_modulation", module)
            handle.adaln[key] = module
    return handle


# ---------------------------------------------------------------------------
# TaRA: K-FAC calibration statistics and the curvature-weighted init


def _register_calibration_hook(stats: dict[str, Any], x: Any, result: Any) -> None:
    """Accumulate ``X^T X`` and ``G^T G`` for one layer call, once.

    Both are added inside the output's gradient hook.  Under non-reentrant
    activation checkpointing the block is re-run during backward, but only
    the original output tensors take part in the backward graph, so a
    recomputed call registers a hook that never fires and nothing is counted
    twice.  The detached input is held until that hook runs.
    """

    torch, _ = _torch()
    held = x.detach()

    def hook(grad: Any) -> None:
        xs = held.reshape(-1, held.shape[-1]).to(torch.float32)
        gs = grad.detach().reshape(-1, grad.shape[-1]).to(torch.float32)
        if "xx" not in stats:
            stats["xx"] = torch.zeros(xs.shape[1], xs.shape[1], dtype=torch.float32, device=xs.device)
            stats["gg"] = torch.zeros(gs.shape[1], gs.shape[1], dtype=torch.float32, device=gs.device)
            stats["tokens"] = 0
        stats["xx"].addmm_(xs.T, xs)
        stats["gg"].addmm_(gs.T, gs)
        stats["tokens"] += int(xs.shape[0])

    result.register_hook(hook)


@contextmanager
def tara_calibration(handle: AdapterHandle):
    """Collect per-layer K-FAC covariances while this context is open.

    Yields ``{adapter_key: stats}``; every backward pass through the wrapped
    layers (their outputs must require grad, e.g. with trainable adapters)
    adds its token rows.  The covariances live on the layer's device in fp32:
    for DiT-2.4B's four targets that is ~27 GB in total, so this is meant for
    a >= 80 GB card.
    """

    collected: dict[str, dict[str, Any]] = {}
    for key, module in handle.lora.items():
        collected[key] = {}
        module.calibration = collected[key]
    try:
        yield collected
    finally:
        for module in handle.lora.values():
            module.calibration = None


def tara_factors(
    weight: Any,
    xx: Any,
    gg: Any,
    rank: int,
    *,
    damping: float = 1e-2,
    shrinkage: float = 0.0,
) -> tuple[Any, Any]:
    """TaRA init (Algorithm 1) for one ``d_out x d_in`` weight.

    ``BA = S_G^-1 SVD_r(S_G W S_X) S_X^-1`` with ``B = S_G^-1 U_r S_r^1/2`` and
    ``A = S_r^1/2 V_r^T S_X^-1``.  The paper leaves the covariance scale open,
    and the B/A balance (hence the Adam step per factor) depends on it, so both
    covariances are first normalised to unit mean eigenvalue.  Optional
    Ledoit-Wolf shrinkage (paper App. E) blends toward the identity, which at
    1 recovers PiSSA; the ``damping * I`` term (c = 1e-2, the paper's value)
    is then added and used consistently in the product and the solves.
    Returns float32 CPU ``(B0, A0)`` whose product is the effective update.
    """

    torch, _ = _torch()
    device = xx.device
    w = weight.detach().to(device, torch.float64)
    covariances = []
    for cov in (gg, xx):
        c = cov.to(torch.float64)
        c = 0.5 * (c + c.T)
        dim = c.shape[0]
        c = c / (torch.trace(c) / dim).clamp_min(1e-30)
        eye = torch.eye(dim, dtype=torch.float64, device=device)
        if shrinkage:
            c = (1.0 - float(shrinkage)) * c + float(shrinkage) * eye
        c = c + float(damping) * (torch.trace(c) / dim) * eye
        covariances.append(c)
    sigma_g, sigma_x = covariances
    u, s, vh = torch.linalg.svd(sigma_g @ w @ sigma_x, full_matrices=False)
    root = s[:rank].sqrt()
    b0 = torch.linalg.solve(sigma_g, u[:, :rank] * root)
    a0 = torch.linalg.solve(sigma_x, (root[:, None] * vh[:rank]).T).T
    return b0.float().cpu(), a0.float().cpu()


def compute_tara_init(
    handle: AdapterHandle,
    collected: Mapping[str, Mapping[str, Any]],
    *,
    damping: float = 1e-2,
    shrinkage: float = 0.0,
) -> dict[str, Any]:
    """TaRA factors for every installed LoRA layer from ``tara_calibration``.

    The wrapped base weights must still be the pretrained ones, i.e. the
    handle was installed with the gaussian init (which never residualises).
    """

    tensors: dict[str, Any] = {}
    for key in sorted(handle.lora):
        module = handle.lora[key]
        if getattr(module, "lora_init", "gaussian") != "gaussian":
            raise ValueError("TaRA calibration needs unresidualised (gaussian-init) layers")
        stats = collected.get(key) or {}
        if "xx" not in stats:
            raise ValueError(f"no calibration statistics reached {key}")
        b0, a0 = tara_factors(
            module.base.weight, stats["xx"], stats["gg"], handle.spec.rank,
            damping=damping, shrinkage=shrinkage,
        )
        tensors[f"{key}:B0"] = b0
        tensors[f"{key}:A0"] = a0
    return tensors


def save_tara_init(tensors: Mapping[str, Any], path: str | os.PathLike[str], metadata: Mapping[str, Any]) -> str:
    """Write TaRA factors atomically; returns the file's sha256."""

    from safetensors.torch import save_file

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".safetensors", dir=target.parent)
    os.close(handle)
    try:
        save_file(
            {key: value.contiguous() for key, value in tensors.items()},
            temp_name,
            metadata={"schema": TARA_INIT_SCHEMA, **{str(k): json.dumps(v) for k, v in metadata.items()}},
        )
        os.replace(temp_name, target)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return hashlib.sha256(target.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Content-addressed persistence


def _tensor_digest(tensors: Mapping[str, Any]) -> str:
    """Deterministic digest of a tensor mapping (names, shapes, bytes)."""

    torch, _ = _torch()
    digest = hashlib.sha256()
    for key in sorted(tensors):
        value = tensors[key].detach().to("cpu", torch.float32).contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(json.dumps(list(value.shape)).encode("utf-8"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def save_state_file(tensors: Mapping[str, Any], state_dir: str | os.PathLike[str]) -> tuple[str, str]:
    """Write ``tensors`` as ``<state_dir>/<sha>.safetensors``; return (path, sha)."""

    from safetensors.torch import save_file

    torch, _ = _torch()
    root = Path(state_dir)
    root.mkdir(parents=True, exist_ok=True)
    sha = _tensor_digest(tensors)
    path = root / f"{sha}.safetensors"
    if not path.exists():
        payload = {
            key: value.detach().to("cpu", torch.float32).contiguous()
            for key, value in tensors.items()
        }
        # Write atomically: a worker on another GPU may be reading the same
        # content-addressed file while this one is being created.
        handle, temp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".safetensors", dir=root)
        os.close(handle)
        try:
            save_file(payload, temp_name, metadata={"schema": STATE_SCHEMA})
            os.replace(temp_name, path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)
    return str(path), sha


def load_state_file(path: str | os.PathLike[str]) -> dict[str, Any]:
    from safetensors.torch import load_file

    return dict(load_file(str(path)))


# ---------------------------------------------------------------------------
# Structured learned-state trees


def is_structured_state(state: Mapping[str, Any] | None) -> bool:
    return bool(state) and isinstance(state, Mapping) and (
        "gates" in state or "adapter_ref" in state or "schema" in state
    )


def split_state(state: Mapping[str, Any] | None) -> tuple[dict[str, float], str | None, str | None]:
    """Return ``(gates, adapter_path, adapter_sha)`` from any accepted layout.

    state was a flat ``{loop_key: strength}`` mapping; the
    structured layout nests those under ``gates`` and adds the adapter
    reference.  Both are accepted so historical checkpoints still resume.
    """

    if not state:
        return {}, None, None
    if is_structured_state(state):
        gates = {
            str(key): float(value) for key, value in dict(state.get("gates") or {}).items()
        }
        ref = state.get("adapter_ref")
        sha = state.get("adapter_sha256")
        return gates, (None if ref is None else str(ref)), (None if sha is None else str(sha))
    gates = {}
    for key, value in state.items():
        try:
            gates[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return gates, None, None


def build_state(
    gates: Mapping[str, float],
    *,
    adapter_path: str | None,
    adapter_sha: str | None,
    spec: AdapterSpec,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "schema": STATE_SCHEMA,
        "gates": {str(key): float(value) for key, value in sorted(gates.items())},
    }
    if adapter_path is not None:
        state["adapter_ref"] = str(adapter_path)
        state["adapter_sha256"] = str(adapter_sha)
        state["adapter"] = spec.to_dict()
    return state


__all__ = [
    "AdapterHandle",
    "AdapterSpec",
    "DEFAULT_TARGETS",
    "compute_tara_init",
    "save_tara_init",
    "tara_calibration",
    "tara_factors",
    "STATE_SCHEMA",
    "build_state",
    "install_block_adapters",
    "is_structured_state",
    "load_state_file",
    "save_state_file",
    "split_state",
]
