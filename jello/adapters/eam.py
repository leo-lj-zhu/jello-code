"""Efficient Adjoint Matching (Shin et al., arXiv 2605.11480): no-loop baselines and inner loop.

EAM fine-tunes a flow model towards ``p_base(x) exp(lambda r(x))`` without
backpropagating through the sampler: each sample ``x1`` is drawn with the
current model (no gradients), the reward gradient is taken once at ``x1``, and
the fine-tuned velocity at one noised point ``x_t`` is regressed onto a
closed-form target built from the frozen base velocity there, the sample's own
noise and that reward gradient.

Conventions follow :mod:`jello.models.raev2`: the backbone predicts
``v = eps - x0`` and is called with ``sigma`` in [0, 1] (1 = noise).  The paper
and the released code (github.com/swswss/EAM, ``train_eam.py``) write
``t = 1 - sigma`` (1 = data) and train SD3, whose velocity has the same sign,
so the coefficients below are the reference code's, in ``t``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class EamObjective:
    """The reference ``train_eam_single.sh`` defaults, except ``reward_scale``.

    ``reward_scale`` is lambda on the raw reward (the reference trains
    PickScore/26 at 52000, i.e. 2000 x raw PickScore); it does not transfer
    across rewards or latent spaces and has to be swept.  ``c`` is the EAM
    linear-drift constant (> 1/2; the reference runs 1) and ``eps_scale`` the
    weight of the stochastic epsilon term (the reference sets it to 0).
    """

    reward_scale: float = 2000.0
    c: float = 1.0
    eps_scale: float = 0.0
    reward_coeff_max: float = 100.0
    # Share of the sorted t grid on the noise side; half of every batch is
    # drawn below it and half above.
    noise_fraction: float = 0.6
    t_floor: float = 0.02
    # Experimental sampler-aware mixture; zero preserves the original recipe.
    deployed_time_fraction: float = 0.0

    def __post_init__(self) -> None:
        if self.c <= 0.5:
            raise ValueError("EAM needs c > 1/2")
        if not 0.0 < self.noise_fraction < 1.0:
            raise ValueError("noise_fraction must be in (0, 1)")
        if not 0.0 <= self.deployed_time_fraction <= 1.0:
            raise ValueError("deployed_time_fraction must be in [0, 1]")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def training_t_grid(shift: float, count: int = 1000) -> Any:
    """EAM times ``t = 1 - sigma`` on the sampler's shifted ``count``-step grid.

    The reference draws ``t`` from SD3's 1000-step scheduler sigmas; here the
    sigmas are this backbone's shifted Euler grid (:func:`euler_sample`), with
    the pure-noise point ``t = 0`` dropped.
    """

    import torch

    u = torch.linspace(1.0, 0.0, int(count) + 1, dtype=torch.float64)[:-1]
    sigma = shift * u / (1 + (shift - 1) * u)
    t = 1.0 - sigma
    return t[t > 0]


def sample_training_times(grid: Any, batch: int, generator: Any, *, noise_fraction: float = 0.6) -> Any:
    """One ``t`` per sample: half below the grid's ``noise_fraction`` quantile, half above."""

    import torch

    ordered = grid.sort().values
    n = len(ordered)
    middle = max(1, min(round(n * noise_fraction), n - 1))
    image = int(batch) // 2
    noise = int(batch) - image
    positions = torch.cat(
        [
            torch.randint(0, middle, (noise,), generator=generator),
            torch.randint(middle, n, (image,), generator=generator),
        ]
    )
    return ordered[positions[torch.randperm(int(batch), generator=generator)]]


def eam_coefficients(t: Any, objective: EamObjective) -> dict[str, Any]:
    """Target coefficients and loss weight, in float64 as the reference computes them."""

    import torch

    t = t.to(torch.float64)
    c = float(objective.c)
    denominator = 2 * c * t**2 - 2 * t + 1
    floor = t.clamp(min=objective.t_floor)
    return {
        "base": (2 * c - 1) * t**2 / denominator,
        "cond_v": (1 - t) ** 2 / denominator,
        "eps": (2 * c - 1) * t * (1 - t) / denominator,
        "reward": ((1 - t) ** 0.9 / floor**1.5).clamp(max=objective.reward_coeff_max),
        "weight": floor**1.5 / ((1 - t) ** 0.9 + 1e-8),
    }


def eam_target(
    t: Any,
    x1: Any,
    eps: Any,
    v_base: Any,
    reward_grad: Any,
    objective: EamObjective,
) -> Any:
    """Regression target for ``v = eps - x0`` at ``x_t = t x1 + (1 - t) eps``.

    ``reward_grad`` is the raw ``d r / d x1``; it is scaled by
    ``objective.reward_scale`` here.  Without a reward the target's
    expectation over ``eps`` given ``x_t`` is ``v_base`` (the coefficients of
    ``v_base`` and ``eps - x1`` sum to 1), so the base model is a fixed point.

    ``v_base=None`` drops that anchor (the ``v_base`` and ``eps - x1`` terms
    together): the target is the reward term alone.  At a ``reward_scale``
    whose reward term is ~1e4 x the base velocity the anchor is ~1e-4 of the
    residual, so this changes the update by about that much and saves the
    reference forward.
    """

    import torch

    shape = (-1,) + (1,) * (x1.ndim - 1)
    co = {
        key: value.view(shape).to(torch.float32)
        for key, value in eam_coefficients(t, objective).items()
    }
    if v_base is None:
        return -objective.eps_scale * co["eps"] * eps - co["reward"] * (
            objective.reward_scale * reward_grad
        )
    return (
        co["base"] * v_base.float()
        + co["cond_v"] * (eps - x1)
        - objective.eps_scale * co["eps"] * eps
        - co["reward"] * (objective.reward_scale * reward_grad)
    )


def eam_loss(v_pred: Any, target: Any, t: Any, objective: EamObjective) -> tuple[Any, Any]:
    """``(weighted mean loss, per-sample unweighted loss)``, as the reference."""

    import torch

    dims = tuple(range(1, v_pred.ndim))
    per_sample = 2.0 * (v_pred.float() - target).square().mean(dim=dims)
    weight = eam_coefficients(t, objective)["weight"].to(torch.float32)
    return (weight * per_sample).mean(), per_sample


def adapter_parameters(handle: Any) -> dict[str, Any]:
    """Installed adapter parameters, keyed like ``AdapterHandle.state_tensors``."""

    params: dict[str, Any] = {}
    for key in sorted(handle.lora):
        module = handle.lora[key]
        params[f"{key}:A"] = module.lora_A
        params[f"{key}:B"] = module.lora_B
    for key in sorted(handle.adaln):
        params[key] = handle.adaln[key].offset
    return params


def initial_adapter_tensors(handle: Any) -> dict[str, Any]:
    """Device copies of the adapters' function-preserving initial factors."""

    handle.reset()
    return {key: p.detach().clone() for key, p in adapter_parameters(handle).items()}


@contextmanager
def reference_adapters(handle: Any, initial: Mapping[str, Any]) -> Iterator[None]:
    """Run the frozen checkpoint through installed adapters.

    NoRA/PiSSA residualise the base weights, so ``set_enabled(False)`` is not
    the pretrained model (see ``transition_adapters.assert_adapter_free``);
    the initial factors are.  Swapping ``.data`` costs no copies.
    """

    params = adapter_parameters(handle)
    saved: dict[str, Any] = {}
    try:
        for key, parameter in params.items():
            saved[key] = parameter.data
            parameter.data = initial[key]
        yield
    finally:
        for key, data in saved.items():
            params[key].data = data


def _loss_and_stats(v_pred, v_base, x1, eps, reward_grad, t, objective):
    import torch

    shape = (-1,) + (1,) * (x1.ndim - 1)
    target = eam_target(t, x1, eps, v_base, reward_grad, objective)
    loss, per_sample = eam_loss(v_pred, target, t, objective)
    with torch.no_grad():
        co = eam_coefficients(t, objective)
        reward_rms = (
            (co["reward"].view(shape).float() * objective.reward_scale * reward_grad)
            .square()
            .mean()
            .sqrt()
        )
        stats = {"loss": float(loss.detach()), "per_sample_loss": float(per_sample.mean())}
        if v_base is None:
            # Without the reference forward, the fine-tuned velocity is the scale.
            pred_rms = v_pred.detach().float().square().mean().sqrt()
            stats["reward_to_pred"] = float(reward_rms / pred_rms.clamp_min(1e-12))
        else:
            base_rms = v_base.float().square().mean().sqrt()
            stats["reward_to_base"] = float(reward_rms / base_rms.clamp_min(1e-12))
            stats["drift_rms"] = float((v_pred.detach().float() - v_base.float()).square().mean().sqrt())
    return loss, stats


def regression_loss(
    velocity: Callable[[Any, Any], Any],
    reference: Callable[[], Any],
    x1: Any,
    reward_grad: Any,
    t: Any,
    eps: Any,
    objective: EamObjective,
) -> tuple[Any, dict[str, float]]:
    """EAM loss of one batch; ``velocity(x_t, sigma)`` is the fine-tuned model.

    ``reference()`` returns a context manager under which ``velocity`` is the
    frozen base model.  Returns the loss and scalar diagnostics; the
    ``reward_to_base`` ratio (RMS of the reward term over the base-velocity
    term) is what ``reward_scale`` should be read against.
    """

    import torch

    shape = (-1,) + (1,) * (x1.ndim - 1)
    tt = t.view(shape).to(x1.dtype)
    xt = tt * x1 + (1 - tt) * eps
    sigma = (1 - t).to(x1.dtype)
    v_pred = velocity(xt, sigma)
    with torch.no_grad(), reference():
        v_base = velocity(xt, sigma)
    return _loss_and_stats(v_pred, v_base, x1, eps, reward_grad, t, objective)


# ---------------------------------------------------------------------------
# EAM as the Lamarckian inner loop (``EvaluationConfig.rae_adapt_eam``)

_INNER_KEYS = frozenset({*EamObjective.__dataclass_fields__, "t_grid_size"})


def eam_settings(values: Mapping[str, Any]) -> tuple[EamObjective, int]:
    """``(objective, t_grid_size)`` of an ``rae_adapt_eam`` mapping."""

    unknown = set(values) - _INNER_KEYS
    if unknown:
        raise ValueError(f"rae_adapt_eam has unknown keys {sorted(unknown)}")
    if "reward_scale" not in values:
        raise ValueError("rae_adapt_eam needs reward_scale")
    fields = {key: float(value) for key, value in values.items() if key != "t_grid_size"}
    return EamObjective(**fields), int(values.get("t_grid_size", 1000))


def call_indices(sigma: Any, steps: int, shift: float) -> Any:
    """The deployed call ``i`` whose interval ``(sigma_{i+1}, sigma_i]`` holds each ``sigma``.

    The grid is :func:`jello.models.raev2.euler_sample`'s shifted ``steps``-call
    grid.  A genome sets the loop config per call; read as a velocity field over
    continuous time, an EAM training time runs the loops, gates and adapters of
    the call whose interval holds it, and at every time the sampler queries
    (``sigma_i``) the field is exactly deployed call ``i``.
    """

    import torch

    grid = torch.linspace(1.0, 0.0, int(steps) + 1)
    grid = (shift * grid / (1 + (shift - 1) * grid)).to(sigma.device)
    index = (grid[None, :] >= sigma.float()[:, None]).sum(dim=1) - 1
    return index.clamp(0, int(steps) - 1)


# ---------------------------------------------------------------------------
# Family conventions.  The EAM code works in one space: ``x_t = t x1 + (1 - t) eps`` with unit
# Gaussian ``eps``, ``t`` = 1 at data, and ``v = eps - x0``.  DiffusionBench RAE is natively that
# space (called with ``sigma = 1 - t`` on its shifted Euler grid).  A generator in another space
# (MiniT2I: pixels, noise std 2, x-prediction, t = 1 at data) provides ``eam_*`` hooks that map
# into it; these helpers fall back to the RAE methods otherwise.


def eam_t_grid(generator: Any, count: int) -> Any:
    """EAM training times on the family's own sampler grid."""

    hook = getattr(generator, "eam_t_grid", None)
    return hook(count) if callable(hook) else training_t_grid(generator.shift, count)


def eam_call_index(generator: Any, t: Any, steps: int) -> Any:
    """The deployed call whose interval holds each EAM time ``t``."""

    hook = getattr(generator, "eam_call_indices", None)
    return hook(t, steps) if callable(hook) else call_indices(1 - t, steps, generator.shift)


def sample_genome_training_times(generator, grid, batch, noise, objective, *, steps):
    """Dense EAM times mixed with uniformly chosen deployed RAE calls.

    Returns explicit call indices for a mixture so floating-point boundary
    comparisons cannot select an adjacent call. The initial noise node uses
    the dense grid's smallest positive time, with call zero retained.
    This changes the time objective; no importance correction is applied.
    """
    import torch

    t = sample_training_times(grid, batch, noise, noise_fraction=objective.noise_fraction)
    count = round(int(batch) * objective.deployed_time_fraction)
    if not count:
        return t, None
    if callable(getattr(generator, "eam_t_grid", None)):
        raise NotImplementedError("deployed-time mixture currently supports native DiffusionBench RAE only")
    calls = eam_call_index(generator, t, steps)
    rows = torch.randperm(int(batch), generator=noise)[:count]
    selected = torch.randint(int(steps), (count,), generator=noise)
    u = torch.linspace(1.0, 0.0, int(steps) + 1, dtype=torch.float64)[:-1]
    shift = float(generator.shift)
    nodes = 1.0 - shift * u / (1.0 + (shift - 1.0) * u)
    nodes[0] = grid[grid > 0].min()
    t[rows] = nodes[selected].to(t.dtype)
    calls[rows] = selected
    return t, calls


def eam_sample(generator: Any, conditioning: Any, seeds: list[int]) -> Any:
    """No-grad final samples ``x1`` of the installed schedule, in EAM space."""

    hook = getattr(generator, "eam_sample", None)
    return hook(conditioning, seeds) if callable(hook) else generator.sample_latent_batch(conditioning, seeds)


def eam_decode(generator: Any, x1: Any) -> Any:
    """Differentiable images in [0, 1] from EAM-space samples."""

    hook = getattr(generator, "eam_decode", None)
    if callable(hook):
        return hook(x1)
    with generator._autocast():
        return generator._decode_tensor(x1).float().clamp(0, 1)


def eam_velocity(generator: Any, xt: Any, t: Any, call: int, conditioning: Any) -> Any:
    """The installed (looped, adapted) call ``call`` as an EAM-space velocity."""

    hook = getattr(generator, "eam_velocity", None)
    if callable(hook):
        return hook(xt, t, call, conditioning).float()
    with generator._autocast():
        return generator._velocity(xt, (1 - t).to(xt.dtype), call, conditioning).float()


def eam_base_velocity(generator: Any, xt: Any, t: Any, conditioning: Any) -> Any:
    """One no-loop call through the installed adapters, as an EAM-space velocity."""

    hook = getattr(generator, "eam_base_velocity", None)
    if callable(hook):
        return hook(xt, t, conditioning).float()
    with generator._autocast():
        return generator._base_velocity(xt, (1 - t).to(xt.dtype), conditioning).float()


def latent_reward_gradient(generator: Any, scorer: Any, latents: Any, prompts: list[str], chunk: int):
    """``(d r / d x1, rewards)`` of the inner reward through the decoder only, chunked."""

    import torch

    from jello.search.evaluator import _differentiable_image_reward

    grads, rewards = [], []
    chunk = max(1, int(chunk))
    for start in range(0, len(prompts), chunk):
        end = min(len(prompts), start + chunk)
        x = latents[start:end].detach().float().requires_grad_(True)
        with torch.enable_grad():
            image = eam_decode(generator, x)
            reward = _differentiable_image_reward(scorer, image, list(prompts[start:end]))
            (grad,) = torch.autograd.grad(reward.sum(), x)
        grads.append(grad.detach().float())
        rewards.extend(float(value) for value in reward.detach().cpu())
    return torch.cat(grads), rewards


def genome_regression_loss(
    generator: Any,
    conditioning: Any,
    x1: Any,
    reward_grad: Any,
    t: Any,
    eps: Any,
    objective: EamObjective,
    initial: Mapping[str, Any] | None,
    *,
    steps: int,
    call_index: Any = None,
) -> tuple[Any, dict[str, float]]:
    """:func:`regression_loss` through the installed genome's ``steps``-call schedule.

    Each row runs the looped call of its time's interval (:func:`call_indices`).
    The reference is the pretrained model: initial adapters and no loops, the
    same anchor as the no-loop EAM baseline.  ``initial=None`` drops the anchor
    and its forward (:func:`eam_target`).
    """

    import torch

    shape = (-1,) + (1,) * (x1.ndim - 1)
    tt = t.view(shape).to(x1.dtype)
    xt = tt * x1 + (1 - tt) * eps
    index = eam_call_index(generator, t, steps) if call_index is None else call_index.to(t.device)
    parts, order = [], []
    for call in index.unique().tolist():
        rows = (index == call).nonzero().flatten()
        parts.append(eam_velocity(generator, xt[rows], t[rows], int(call), conditioning[rows.tolist()]))
        order.append(rows)
    v_pred = torch.cat(parts)[torch.argsort(torch.cat(order))]
    v_base = None
    if initial is not None:
        with torch.no_grad(), reference_adapters(generator._adapter_handle, initial):
            v_base = eam_base_velocity(generator, xt, t, conditioning)
    return _loss_and_stats(v_pred, v_base, x1, eps, reward_grad, t, objective)


def snapshot_initial_adapters(handle: Any) -> dict[str, Any]:
    """:func:`initial_adapter_tensors` without losing the installed (inherited) values."""

    current = handle.state_tensors()
    initial = initial_adapter_tensors(handle)
    handle.load_tensors(current, strict=True)
    return initial


def eam_inner_update(
    generator: Any,
    scorer: Any,
    conditioning: Any,
    prompts: list[str],
    seeds: list[int],
    *,
    objective: EamObjective,
    grid: Any,
    steps: int,
    initial: Mapping[str, Any],
    noise: Any,
    micro_batch: int,
) -> dict[str, float]:
    """Gradients of one EAM inner update (the caller clips and steps).

    ``conditioning`` holds one row per prompt; the rollouts are the installed
    genome's sampler with no gradients, and ``noise`` (a CPU ``torch.Generator``)
    draws the training times and epsilons.
    """

    import torch

    with torch.no_grad():
        x1 = eam_sample(generator, conditioning, seeds).float()
    return eam_latent_gradient(
        generator,
        scorer,
        conditioning,
        prompts,
        x1,
        objective=objective,
        grid=grid,
        steps=steps,
        initial=initial,
        noise=noise,
        micro_batch=micro_batch,
    )


def eam_latent_gradient(
    generator: Any,
    scorer: Any,
    conditioning: Any,
    prompts: list[str],
    x1: Any,
    *,
    objective: EamObjective,
    grid: Any,
    steps: int,
    initial: Mapping[str, Any] | None,
    noise: Any,
    micro_batch: int,
) -> dict[str, float]:
    """:func:`eam_inner_update` from given final latents ``x1`` (no rollout).

    The latents may come from an earlier model (the shared-backbone search
    reuses its fitness rollouts); with the anchor (``initial``) dropped the
    update only needs ``x1``, its reward gradient and one looped call.
    """

    import statistics

    import torch

    x1 = x1.float()
    # The evaluator caches prompt conditioning on the host; the sampler moves its own copy.
    conditioning = conditioning.to(x1.device)
    grad, rewards = latent_reward_gradient(generator, scorer, x1, prompts, micro_batch)
    t, call_index = sample_genome_training_times(generator, grid, len(x1), noise, objective, steps=steps)
    t = t.to(x1.device)
    if call_index is not None:
        call_index = call_index.to(x1.device)
    eps = torch.randn(tuple(x1.shape), generator=noise).to(x1.device)
    stats: dict[str, list[float]] = {}
    micro_batch = max(1, int(micro_batch))
    with torch.enable_grad():
        for start in range(0, len(x1), micro_batch):
            rows = list(range(start, min(len(x1), start + micro_batch)))
            loss, chunk = genome_regression_loss(
                generator, conditioning[rows], x1[rows], grad[rows], t[rows], eps[rows], objective, initial,
                steps=steps, call_index=None if call_index is None else call_index[rows],
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite EAM inner loss")
            (loss * len(rows) / len(x1)).backward()
            for key, value in chunk.items():
                stats.setdefault(key, []).append(value)
    out = {key: statistics.fmean(values) for key, values in stats.items()}
    out["rollout_reward"] = statistics.fmean(rewards)
    out["training_t_mean"] = float(t.double().mean())
    out["training_t_max"] = float(t.max())
    out["deployed_time_fraction"] = objective.deployed_time_fraction
    return out


__all__ = [
    "EamObjective",
    "adapter_parameters",
    "call_indices",
    "eam_base_velocity",
    "eam_call_index",
    "eam_decode",
    "eam_sample",
    "eam_t_grid",
    "eam_velocity",
    "eam_coefficients",
    "eam_inner_update",
    "eam_latent_gradient",
    "eam_loss",
    "eam_settings",
    "eam_target",
    "genome_regression_loss",
    "initial_adapter_tensors",
    "latent_reward_gradient",
    "reference_adapters",
    "regression_loss",
    "sample_training_times",
    "snapshot_initial_adapters",
    "training_t_grid",
]
