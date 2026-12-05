"""Model-agnostic GLASS/BoN-GLASS and Feynman-Kac steering baselines.

FKS supports max (the paper's image default), sum, and difference potentials,
with a terminal correction so their product is exp(beta*r_final),
predicted-clean rewards at intermediate boundaries and actual rewards
at the endpoint. Unresampled weights carry forward, and ancestry follows
resampling. Supports DDPM and GLASS proposals, without reward gradients.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from typing import Any, Protocol

from jello.tts.glass import LinearPath, ddpm_transition, glass_transition
from jello.tts.scaling import (
    CandidateResult,
    DenoiserAccounting,
    IntermediateScore,
    PromptScalingResult,
    ScalingResult,
    _finite_score,
    _normalize_seed_pools,
    _positive_int,
    _validate_seed_fields,
)


class TransitionAdapter(Protocol):
    """Continuous-time capability, independent of the scheduler/architecture.

    Tensor batch dimension is particles for ONE prompt. Methods must not
    mutate inputs. CFG belongs inside denoise; it returns E[z | x_t].
    Optional ``path`` is a GaussianPath; default is LinearPath.
    """

    def initial_latents(self, prompt: Any, seeds: Sequence[int]) -> Any: ...
    def denoise(self, x: Any, t: float, *, prompt: Any) -> Any: ...
    def decode_latents(self, x: Any, *, prompt: Any) -> Sequence[Any]: ...
    def score_many(self, pairs: Sequence[tuple[Any, Any]]) -> Sequence[float]: ...


@dataclass(frozen=True)
class TransitionConfig:
    num_steps: int = 20  # Per-particle proposal NFEs; excludes reward previews.
    num_particles: int = 4
    num_transitions: int = 5
    rho: float | str = 0.4
    potential: str = "max"
    reward_scale: float = 10.0
    ess_threshold: float = 1.0
    resampling: str = "multinomial"
    final_selection: str = "best"
    start_seed: int = 0
    seed_step: int = 1
    transition_times: tuple[float, ...] | None = None
    # Full ``num_steps + 1`` canonical-time grid (e.g. a sampler's shifted
    # grid); boundaries are every ``num_steps / num_transitions``-th point and
    # DDPM substeps follow it.  Overrides ``transition_times``.
    step_times: tuple[float, ...] | None = None
    # GLASS inner-flow integrator: Algorithm 1's Euler or DPM-Solver++(2M).
    inner_solver: str = "euler"
    # The FKS preview x0 at a boundary is exactly the next transition's first
    # denoiser call (same state, same time); reuse it instead of recomputing.
    reuse_preview: bool = False
    # Prompts whose particles share one denoiser batch; results do not
    # depend on it (all RNG streams are per prompt / per particle slot).
    prompt_batch: int = 1
    # Interior transition boundaries as step indices (strictly increasing in
    # (0, num_steps), num_transitions - 1 of them).  None = every
    # num_steps / num_transitions steps (which must then divide).
    boundary_steps: tuple[int, ...] | None = None

    def __post_init__(self):
        for name in ("num_steps", "num_particles", "num_transitions", "prompt_batch"):
            _positive_int(name, getattr(self, name))
        _validate_seed_fields(self.start_seed, self.seed_step)
        if self.boundary_steps is not None:
            steps = tuple(int(v) for v in self.boundary_steps)
            if (
                len(steps) != self.num_transitions - 1
                or any(not 0 < v < self.num_steps for v in steps)
                or any(not a < b for a, b in pairwise(steps))
            ):
                raise ValueError(
                    "boundary_steps must be num_transitions - 1 strictly increasing "
                    "step indices inside (0, num_steps)"
                )
            object.__setattr__(self, "boundary_steps", steps)
        elif self.num_steps % self.num_transitions:
            raise ValueError("num_steps must be divisible by num_transitions")
        if not math.isfinite(self.reward_scale) or self.reward_scale < 0:
            raise ValueError("reward_scale must be finite and nonnegative")
        if not math.isfinite(self.ess_threshold) or not 0 <= self.ess_threshold <= 1:
            raise ValueError("ess_threshold must be in [0, 1]")
        if self.potential not in {"difference", "max", "sum"}:
            raise ValueError("potential must be difference, max or sum")
        if self.resampling not in {"multinomial", "systematic"}:
            raise ValueError("unknown resampling scheme")
        if self.final_selection not in {"best", "weighted"}:
            raise ValueError("final_selection must be best or weighted")
        if self.inner_solver not in {"euler", "dpm2m"}:
            raise ValueError("inner_solver must be euler or dpm2m")
        if self.rho != "ddpm" and (
            not math.isfinite(float(self.rho)) or not -1 <= float(self.rho) <= 1
        ):
            raise ValueError("rho must be in [-1, 1] or ddpm")
        object.__setattr__(self, "reuse_preview", bool(self.reuse_preview))
        if self.transition_times is not None:
            ts = _time_grid(self.transition_times, self.num_transitions + 1)
            object.__setattr__(self, "transition_times", ts)
        if self.step_times is not None:
            ts = _time_grid(self.step_times, self.num_steps + 1)
            object.__setattr__(self, "step_times", ts)

    @property
    def segment_edges(self) -> tuple[int, ...]:
        """Step index of every boundary, ``0`` first and ``num_steps`` last."""
        if self.boundary_steps is not None:
            return (0, *self.boundary_steps, self.num_steps)
        m = self.num_steps // self.num_transitions
        return tuple(i * m for i in range(self.num_transitions + 1))

    @property
    def boundary_times(self) -> tuple[float, ...]:
        if self.step_times is not None:
            return tuple(self.step_times[e] for e in self.segment_edges)
        if self.boundary_steps is not None:
            return tuple(e / self.num_steps for e in self.segment_edges)
        if self.transition_times is not None:
            return self.transition_times
        k = self.num_transitions
        return tuple(i / k for i in range(k + 1))

    def to_dict(self):
        return asdict(self)


def _time_grid(values, count):
    """Validate a strictly increasing grid in [0, 1] ending at data (t=1).

    The first point may exceed 0: a sampler that starts just below pure noise
    (PixelUMM's DPM-Solver++ starts at sigma=0.9997) treats its initial noise
    as the state at that time, exactly like the native sampler.
    """

    ts = tuple(float(t) for t in values)
    if (
        len(ts) != count
        or not 0 <= ts[0] < 1
        or ts[-1] != 1
        or any(not a < b for a, b in pairwise(ts))
    ):
        raise ValueError(
            f"time grids must increase from [0, 1) to 1 with {count} entries"
        )
    return ts


def _resample(weights, generator, scheme):
    import torch

    if scheme == "multinomial":
        return torch.multinomial(
            weights, len(weights), replacement=True, generator=generator
        )
    positions = (
        torch.arange(len(weights), dtype=torch.float64)
        + torch.rand((), generator=generator)
    ) / len(weights)
    return torch.searchsorted(weights.cumsum(0), positions).clamp_max(len(weights) - 1)


@dataclass
class _PromptState:
    index: int
    prompt: Any
    seeds: tuple[int, ...]
    offset: int
    resample_rng: Any
    ancestry: list
    histories: list
    old_rewards: Any
    logw: Any
    potential_sum: Any
    running_max: Any
    running_sum: Any
    trace: list
    weights: Any = None
    scores: tuple = ()
    images: tuple = ()


def transition_scaling(
    adapter: TransitionAdapter,
    prompts: Sequence[Any],
    config: TransitionConfig,
    *,
    method: str = "glass_fks",
    seeds_by_prompt=None,
    prompt_ids=None,
    metadata=None,
) -> ScalingResult:
    """Run ``glass`` (BoN-GLASS), ``fks`` (DDPM), or ``glass_fks``.

    All initial seeds, branch RNG, and resampling RNG are local. A cloned
    particle gets fresh branch noise even when its parent was duplicated.
    Results include boundary weights, ESS, parents, source seeds, and costs.
    ``config.prompt_batch`` prompts share every denoiser call; an adapter
    with ``denoise_rows(x, t, prompts=row_prompts)`` gets them as one batch.
    """
    import torch

    if method not in {"glass", "fks", "glass_fks"}:
        raise ValueError(f"unknown transition baseline {method!r}")
    for name in ("initial_latents", "denoise", "decode_latents", "score_many"):
        if not callable(getattr(adapter, name, None)):
            raise TypeError(f"transition baseline requires adapter.{name}()")
    prompts = tuple(prompts)
    pools = _normalize_seed_pools(
        num_prompts=len(prompts),
        num_candidates=config.num_particles,
        start_seed=config.start_seed,
        seed_step=config.seed_step,
        seeds_by_prompt=seeds_by_prompt,
    )
    ids = tuple(range(len(prompts))) if prompt_ids is None else tuple(prompt_ids)
    if len(ids) != len(prompts) or len(set(ids)) != len(ids):
        raise ValueError("prompt_ids must be unique and match prompts")
    n, k = config.num_particles, config.num_transitions
    edges = config.segment_edges
    times = config.boundary_times
    grid = config.step_times
    path = getattr(adapter, "path", LinearPath())
    reuse = config.reuse_preview and method != "glass"
    rows_per_step = [0] * config.num_steps
    preview_rows = reused_rows = decodes = rewards = 0
    results, traces = [None] * len(prompts), [None] * len(prompts)
    batched_denoise = getattr(adapter, "denoise_rows", None)
    indexed_denoise = getattr(adapter, "denoise_rows_at_step", None)
    with torch.inference_mode():
        for group_start in range(0, len(prompts), config.prompt_batch):
            group = range(group_start, min(len(prompts), group_start + config.prompt_batch))
            states, blocks, generators = [], [], []
            for slot, pi in enumerate(group):
                seeds = pools[pi]
                block = adapter.initial_latents(prompts[pi], seeds)
                if (
                    block.shape[0] != n
                    or not block.is_floating_point()
                    or not torch.isfinite(block).all()
                ):
                    raise ValueError(
                        "initial_latents must return one finite floating tensor row per seed"
                    )
                blocks.append(block)
                # Branch streams are attached to output slots, never copied with ancestry.
                generators.extend(
                    torch.Generator().manual_seed((seed + 0x474C415353) % (2**63))
                    for seed in seeds
                )
                logw = torch.zeros(n, dtype=torch.float64)
                states.append(
                    _PromptState(
                        index=pi,
                        prompt=prompts[pi],
                        seeds=seeds,
                        offset=slot * n,
                        resample_rng=torch.Generator().manual_seed(
                            (seeds[0] + 0x464B53) % (2**63)
                        ),
                        ancestry=list(range(n)),
                        histories=[[] for _ in range(n)],
                        old_rewards=torch.zeros(n, dtype=torch.float64),
                        logw=logw,
                        potential_sum=torch.zeros_like(logw),
                        running_max=torch.full_like(logw, -float("inf")),
                        running_sum=torch.zeros_like(logw),
                        trace=[],
                    )
                )
            x = torch.cat(blocks)
            rows = len(x)
            row_prompts = [state.prompt for state in states for _ in range(n)]

            def noise_fn(value, generators=generators):
                return torch.cat(
                    [
                        torch.randn(
                            (1, *value.shape[1:]), generator=g, dtype=torch.float64
                        )
                        for g in generators
                    ]
                ).to(value.device, value.dtype)

            def denoise(value, t, states=states, row_prompts=row_prompts):
                nonlocal denoise_index
                index = denoise_index
                denoise_index += 1
                if callable(indexed_denoise):
                    return indexed_denoise(value, t, prompts=row_prompts, step_index=index)
                if callable(batched_denoise):
                    return batched_denoise(value, t, prompts=row_prompts)
                return torch.cat(
                    [
                        adapter.denoise(
                            value[st.offset : st.offset + n], t, prompt=st.prompt
                        )
                        for st in states
                    ]
                )

            cached = None
            for boundary, (t, end) in enumerate(pairwise(times)):
                lo, hi = edges[boundary], edges[boundary + 1]
                m = hi - lo
                # JELLO programs/gates are indexed by logical call, including when
                # GLASS evaluates an off-grid sufficient-statistic time. A reused
                # FKS preview has already paid for the first call of this segment.
                denoise_index = lo + int(cached is not None)
                if method == "fks":
                    x = ddpm_transition(
                        denoise,
                        x,
                        t,
                        end,
                        steps=m,
                        noise_fn=noise_fn,
                        path=path,
                        grid=None if grid is None else grid[lo : hi + 1],
                        initial_clean=cached,
                    )
                else:
                    x = glass_transition(
                        denoise,
                        x,
                        t,
                        end,
                        steps=m,
                        noise=noise_fn(x),
                        rho=config.rho,
                        path=path,
                        inner_solver=config.inner_solver,
                        initial_clean=cached,
                    )
                for step in range(lo, hi):
                    rows_per_step[step] += rows
                if cached is not None:
                    # Paid for by the preview counted at this step below.
                    rows_per_step[lo] -= rows
                    reused_rows += rows
                cached = None
                final = boundary == k - 1
                if method == "glass" and not final:
                    continue
                denoise_index = hi
                clean = x if final else denoise(x, end)
                if not final:
                    preview_rows += rows
                    preview_step = hi if reuse else hi - 1
                    rows_per_step[preview_step] += rows
                pairs = []
                for st in states:
                    images = tuple(
                        adapter.decode_latents(
                            clean[st.offset : st.offset + n], prompt=st.prompt
                        )
                    )
                    if len(images) != n:
                        raise ValueError(
                            "decode_latents must return one image per particle"
                        )
                    st.images = images
                    pairs.extend((st.prompt, image) for image in images)
                raw_scores = tuple(adapter.score_many(tuple(pairs)))
                if len(raw_scores) != len(pairs):
                    raise ValueError("score_many must return one reward per particle")
                all_scores = tuple(_finite_score(s) for s in raw_scores)
                rewards += len(pairs)
                if not final:
                    decodes += len(pairs)
                order = list(range(rows))
                for st in states:
                    scores = all_scores[st.offset : st.offset + n]
                    st.scores = scores
                    values = torch.tensor(scores, dtype=torch.float64)
                    for history, score in zip(st.histories, scores):
                        history.append(IntermediateScore(hi, score))
                    increment = torch.zeros_like(st.logw)
                    if method != "glass":
                        if final:
                            # Terminal correction makes product(G) = exp(beta*r_final)
                            # for *all* potentials, including after resampling.
                            increment = config.reward_scale * values - st.potential_sum
                        elif config.potential == "difference":
                            increment = config.reward_scale * (values - st.old_rewards)
                        elif config.potential == "max":
                            st.running_max = torch.maximum(st.running_max, values)
                            increment = config.reward_scale * st.running_max
                        else:
                            st.running_sum = st.running_sum + values
                            increment = config.reward_scale * st.running_sum
                        st.potential_sum = st.potential_sum + increment
                        st.logw = st.logw + increment
                    if not torch.isfinite(st.logw).all():
                        raise ValueError("FKS log weights overflowed; reduce reward_scale")
                    weights = torch.softmax(st.logw, dim=0)
                    st.weights = weights
                    ess = float(1 / weights.square().sum())
                    parents = list(range(n))
                    resampled = (
                        not final
                        and method != "glass"
                        and ess <= config.ess_threshold * n
                    )
                    if resampled:
                        indices = _resample(weights, st.resample_rng, config.resampling)
                        parents = indices.tolist()
                        order[st.offset : st.offset + n] = [st.offset + i for i in parents]
                        st.ancestry = [st.ancestry[i] for i in parents]
                        st.histories = [list(st.histories[i]) for i in parents]
                        st.old_rewards = values[indices]
                        st.potential_sum = st.potential_sum[indices]
                        st.running_max = st.running_max[indices]
                        st.running_sum = st.running_sum[indices]
                        st.logw = torch.zeros_like(st.logw)
                    else:
                        st.old_rewards = values
                    st.trace.append(
                        {
                            "time": end,
                            "scores": list(scores),
                            "weights": weights.tolist(),
                            "log_potential": increment.tolist(),
                            "ess": ess,
                            "resampled": resampled,
                            "parents": parents,
                            "source_seeds": [st.seeds[i] for i in st.ancestry],
                        }
                    )
                if not final:
                    if order != list(range(rows)):
                        index = torch.tensor(order, device=x.device)
                        x = x.index_select(0, index).clone()
                        if reuse:
                            clean = clean.index_select(0, index.to(clean.device))
                    cached = clean if reuse else None
            for st in states:
                if config.final_selection == "best":
                    winner = max(range(n), key=lambda i: (st.scores[i], -i))
                else:
                    winner = int(torch.multinomial(st.weights, 1, generator=st.resample_rng))
                candidates = tuple(
                    CandidateResult(
                        st.index,
                        i,
                        st.seeds[st.ancestry[i]],
                        final_image=st.images[i],
                        final_score=st.scores[i],
                        intermediate_scores=tuple(st.histories[i][:-1]),
                        status="selected" if i == winner else "survivor",
                    )
                    for i in range(n)
                )
                results[st.index] = PromptScalingResult(
                    st.index, candidates[winner], candidates
                )
                traces[st.index] = {"prompt_id": ids[st.index], "boundaries": st.trace}
    accounting = DenoiserAccounting(
        len(prompts),
        config.num_steps,
        sum(rows_per_step),
        tuple(rows_per_step),
        decodes,
        len(prompts) * n,
        rewards,
    )
    evidence = dict(metadata or {})
    evidence.update(
        proposal="ddpm_gaussian" if method == "fks" else "glass",
        traces=traces,
        preview_denoiser_rows=preview_rows,
        reused_preview_rows=reused_rows,
        total_denoiser_rows=accounting.denoiser_rows,
        proposal_denoiser_rows=accounting.denoiser_rows - preview_rows,
        final_selection=config.final_selection,
        potential=config.potential,
        transition_times=list(times),
        inner_solver=config.inner_solver,
    )
    return ScalingResult(
        method, config, prompts, tuple(results), accounting, ids, evidence
    )


def feynman_kac_steering(adapter, prompts, config, **kwargs):
    return transition_scaling(adapter, prompts, config, **kwargs)
