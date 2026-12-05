"""GLASS transitions (arXiv:2509.25170v3, Algorithm 1).

Canonical time runs from noise (0) to data (1). Adapters must evaluate a
continuous-time *clean denoiser*, including conditioning/CFG, in the same
coordinates as the state. Network calls may use low precision; all transition
arithmetic uses float64. No assumptions about latent rank or decoder type.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol


class GaussianPath(Protocol):
    def alpha(self, t: float) -> float: ...
    def sigma(self, t: float) -> float: ...
    def inverse_noise_ratio(self, variance: float) -> float: ...


@dataclass(frozen=True)
class LinearPath:
    def alpha(self, t: float) -> float:
        return t

    def sigma(self, t: float) -> float:
        return 1 - t

    def inverse_noise_ratio(self, variance: float) -> float:
        return 1 / (1 + math.sqrt(variance))


@dataclass(frozen=True)
class VariancePreservingPath:
    def alpha(self, t: float) -> float:
        return math.sqrt(t)

    def sigma(self, t: float) -> float:
        return math.sqrt(1 - t)

    def inverse_noise_ratio(self, variance: float) -> float:
        return 1 / (1 + variance)


def correlation(path: GaussianPath, t: float, end: float, rho: float | str) -> float:
    if rho == "ddpm":
        return path.alpha(t) * path.sigma(end) / (path.sigma(t) * path.alpha(end))
    value = float(rho)
    if not math.isfinite(value) or not -1 <= value <= 1:
        raise ValueError("rho must be in [-1, 1] or 'ddpm'")
    return value


def glass_transition(
    denoise: Callable[[Any, float], Any],
    x: Any,
    t: float,
    end: float,
    *,
    steps: int,
    noise: Any,
    rho: float | str = 0.4,
    path: GaussianPath | None = None,
    initial_std: float = 1.0,
    inner_solver: str = "euler",
    initial_clean: Any = None,
) -> Any:
    """Integrate the CondOT inner flow; exactly ``steps`` NFEs.

    Uses independent measurements (x_t, x_bar - gamma*x_t) to compute the
    sufficient statistic. This is algebraically Eq. 20, without a matrix
    inversion, and handles t=0/s=0 without dividing by alpha(0).
    ``noise`` is explicit so callers own RNG and resampling streams.

    ``inner_solver="euler"`` is Algorithm 1.  ``"dpm2m"`` is DPM-Solver++(2M)
    in data prediction on the same inner Gaussian path ``u = y - gamma*x =
    A(s) z + S(s) eps`` (A = s*target_a, S = (1-s)*std0 + s*target_sig):
    first order (DDIM) on the first two and the last step -- lambda(0) is
    -inf and lambda(1) may be +inf -- and 2M in between.  With a constant
    denoiser it is exact; with ``steps=1`` both solvers coincide.
    ``initial_clean`` is the denoiser output at ``(x, t)`` when the caller
    already has it (an FKS preview at this boundary); it replaces the first
    NFE, which then is not made.
    """
    import torch

    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not 0 <= t < end <= 1:
        raise ValueError("transition requires 0 <= t < end <= 1")
    if not math.isfinite(initial_std) or initial_std <= 0:
        raise ValueError("initial_std must be positive and finite")
    if not x.is_floating_point() or noise.shape != x.shape:
        raise ValueError("noise must match a floating point state")
    if inner_solver not in {"euler", "dpm2m"}:
        raise ValueError("inner_solver must be euler or dpm2m")
    path = path or LinearPath()
    a, sig = path.alpha(t), path.sigma(t)
    r = correlation(path, t, end, rho)
    gamma = r * path.sigma(end) / sig
    target_a = path.alpha(end) - gamma * a
    target_sig = path.sigma(end) * math.sqrt(max(0.0, 1 - r * r))
    original_dtype = x.dtype
    x = x.to(torch.float64)
    y = gamma * x + initial_std * noise.to(device=x.device, dtype=torch.float64)
    previous = None
    for index in range(steps):
        s = index / steps  # Never evaluate at singular s=1.
        inner_a = s * target_a
        inner_sig = (1 - s) * initial_std + s * target_sig
        if index == 0 and initial_clean is not None:
            clean = initial_clean.to(device=x.device, dtype=torch.float64)
        elif index == 0:
            clean = denoise(x.to(original_dtype), t).to(torch.float64)
        else:
            precision = a * a / (sig * sig) + inner_a * inner_a / (
                inner_sig * inner_sig
            )
            variance = 1 / precision
            star = path.inverse_noise_ratio(variance)
            sufficient = (
                a * x / (sig * sig)
                + inner_a * (y - gamma * x) / (inner_sig * inner_sig)
            ) / precision
            clean = denoise(
                (path.alpha(star) * sufficient).to(original_dtype), star
            ).to(torch.float64)
        if clean.shape != x.shape or not torch.isfinite(clean).all():
            raise ValueError("denoiser must return a finite tensor matching the state")
        if inner_solver == "euler":
            w1 = (target_sig - initial_std) / inner_sig
            y = y + (w1 * (y - gamma * x) + (target_a - inner_a * w1) * clean) / steps
        else:
            y = gamma * x + _dpm2m_inner_step(
                y - gamma * x, clean, previous, index, steps, target_a, target_sig, initial_std
            )
        previous = clean
    return y.to(original_dtype)


def _dpm2m_inner_step(u, clean, previous, index, steps, target_a, target_sig, std0):
    """One DPM-Solver++(2M) step of ``u = A z + S eps`` from s_i to s_{i+1}."""

    def a_of(s):
        return s * target_a

    def s_of(s):
        return (1 - s) * std0 + s * target_sig

    s0, s1 = index / steps, (index + 1) / steps
    a0, a1, sig0, sig1 = a_of(s0), a_of(s1), s_of(s0), s_of(s1)
    # First order == DDIM: exact for a constant denoiser, no log(0).
    first = (sig1 / sig0) * u + (a1 - a0 * sig1 / sig0) * clean
    if index < 2 or index == steps - 1 or previous is None or a1 <= 0 or sig1 <= 0:
        return first
    sp = (index - 1) / steps
    lam_p = math.log(a_of(sp) / s_of(sp))
    lam_0 = math.log(a0 / sig0)
    lam_1 = math.log(a1 / sig1)
    h, h_0 = lam_1 - lam_0, lam_0 - lam_p
    phi_1 = math.expm1(-h)
    d1 = (h / h_0) * (clean - previous)
    return first - 0.5 * (a1 * phi_1) * d1


def ddpm_transition(
    denoise, x, t, end, *, steps, noise_fn, path=None, grid=None, initial_clean=None
):
    """Discrete DDPM Gaussian kernels on a fine grid (Eq. 51/53).

    This is the DDPM proposal baseline, not an Euler-Maruyama approximation
    at the singular noise endpoint. Each substep costs one clean-denoiser NFE.
    ``grid`` (``steps + 1`` times from ``t`` to ``end``) replaces the uniform
    substeps, e.g. with a sampler's shifted grid.
    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    path = path or LinearPath()
    if grid is None:
        grid = [t + (end - t) * index / steps for index in range(steps + 1)]
    grid = [float(value) for value in grid]
    if len(grid) != steps + 1 or grid[0] != t or grid[-1] != end:
        raise ValueError("grid must hold steps + 1 times from t to end")
    for index, (start, stop) in enumerate(zip(grid, grid[1:])):
        x = glass_transition(
            denoise,
            x,
            start,
            stop,
            steps=1,
            noise=noise_fn(x),
            rho="ddpm",
            path=path,
            initial_clean=initial_clean if index == 0 else None,
        )
    return x
