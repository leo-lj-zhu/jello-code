"""Scale-RAE support for :mod:`jello.models`.

The official Scale-RAE checkpoints are not Diffusers pipelines.  Their image
denoiser is a ``FullSequenceRectifiedFlowProjector`` whose
``model.dit_blocks`` is a 32-block ``LightningDiT`` stack, and whose sampler
is an Euler rectified-flow integrator.  This module keeps that integration
behind the same small contract used by the other loop adapters:

* :func:`build_config` and :func:`compile_schedule` are dependency-light and
  produce auditable JSON schedule artifacts;
* :class:`RaeLoopSchedule` materialises shared-weight loop wrappers around a
  LightningDiT ``ModuleList``; and
* :class:`RaeImageGenerator` lazily imports the upstream Scale-RAE package and
  exposes ``encode_prompts``/``generate_images`` to the common evaluator.

The upstream repository intentionally remains an external runtime dependency.
Set ``evaluation.rae_code_path`` to its checkout (or install it into the uv
environment with ``uv pip install --no-deps -e /path/to/Scale-RAE``).  Importing
this module, manipulating genomes, and running CPU tests do not import that
package or download model weights.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
import random
import sys
import tempfile
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any

from jello.genome.damping import (
    BLOCK as DAMPING_BLOCK,
    DEFAULT_LOOP_DAMPING,
    NONE as DAMPING_NONE,
    legacy_damped_flag,
    normalize_loop_damping,
)

from . import compile_cache
from jello.adapters import lora as rae_adapter
from jello.genome.representation import LoopGenome, SegmentLoop, TimeSpecificLoopGenome


DEFAULT_NUM_BLOCKS = 32
DEFAULT_NUM_STEPS = 25
DEFAULT_GUIDANCE_SCALE = 1.0
DEFAULT_MODEL_WEIGHTS = "nyu-visionx/Scale-RAE-Qwen1.5B_DiT2.4B"
DEFAULT_MODEL_WEIGHTS_9_8B = "nyu-visionx/Scale-RAE-Qwen7B_DiT9.8B"
DEFAULT_DECODER_REPO = "nyu-visionx/siglip2_decoder"

Genome = LoopGenome | TimeSpecificLoopGenome

#: How a damped loop's step size depends on its traversal count ``K``.  The
#: step is ``coefficient * strength / P(K)``; the default ``(1.0, "K")`` is the
#: paper's ``1/K`` and reproduces every existing run exactly.
LOOP_STEP_NORMALIZERS: dict[str, Any] = {
    "K": lambda traversals: float(traversals),
    "sqrt": lambda traversals: math.sqrt(float(traversals)),
    "one": lambda traversals: 1.0,
}
_LOOP_STEP_RULE: tuple[float, str] = (1.0, "K")


def set_loop_step_rule(coefficient: float = 1.0, normalizer: str = "K") -> None:
    """Set the process-wide damped-loop step rule ``coefficient / P(K)``.

    Read at forward time by every loop wrapper, so it also applies to
    schedules that are already installed or cached.  Only the damping sweep
    changes it; searches never do.
    """

    global _LOOP_STEP_RULE
    if normalizer not in LOOP_STEP_NORMALIZERS:
        raise ValueError(
            f"unknown loop step normalizer {normalizer!r}; expected one of "
            f"{sorted(LOOP_STEP_NORMALIZERS)}"
        )
    coefficient = float(coefficient)
    if not math.isfinite(coefficient) or coefficient <= 0.0:
        raise ValueError("loop step coefficient must be positive and finite")
    _LOOP_STEP_RULE = (coefficient, normalizer)


def loop_step_rule() -> tuple[float, str]:
    return _LOOP_STEP_RULE


#: How ``K`` flow points are realised on the upstream flow.  ``rebuild`` (all
#: runs before 2026-10-12) replaces the 1000-point grid with a K-point one, so
#: the last denoising call stops at the shifted ``1/K`` -- sigma 0.26 at K=25
#: with Scale-RAE's 8.49x resolution shift.  ``upstream`` keeps the default
#: grid and picks K of its 50 used points, as the Loop Guidance paper's
#: ``set_scale_rae_sampler_step_count`` does; it denoises to sigma 0.008.
SAMPLER_SCHEDULES = ("rebuild", "upstream")
#: How a denoiser call picks its step genome.  ``sigma_linear`` is the
#: historical ``round((1 - t) * (K - 1))`` on the *shifted* sigma, which
#: crowds most calls into genome steps 0-9 and never runs others.
#: ``call_index`` runs genome step ``c`` on call ``c`` (the paper's gating).
#: ``legacy_transfer`` replays, by call position, whatever ``sigma_linear``
#: executed under the ``rebuild`` sampler, so existing genomes and learned
#: states keep their behaviour on a different sampler.
STEP_DISPATCHES = ("sigma_linear", "call_index", "legacy_transfer")


def legacy_sigma_step(value: float, num_flow_points: int) -> int:
    """The historical sigma -> genome step map (see ``STEP_DISPATCHES``)."""

    value = max(0.0, min(1.0, float(value)))
    return max(
        0,
        min(
            num_flow_points - 1,
            int(round((1.0 - value) * (num_flow_points - 1))),
        ),
    )


def flow_call_times(flow: Any) -> tuple[float, ...]:
    """The ``t`` each upstream ``p_sample_loop`` denoiser call receives, in order.

    Upstream runs ``used[i] -> used[i-1]`` for ``i = len-2 .. 1`` and then a
    final ``used[-2] -> used[-1]`` call, so the first and last calls share a
    ``t`` and only a call position can tell them apart.
    """

    used = list(flow.used_timesteps)
    sampler = flow.sampler_timesteps
    if len(used) < 2:
        raise ValueError("a Scale-RAE flow needs at least two used timesteps")
    times = [float(sampler[used[i]]) for i in range(len(used) - 2, 0, -1)]
    times.append(float(sampler[used[-2]]))
    return tuple(times)


def _as_model_time(value: float) -> float:
    """Round like the fp32 ``t`` tensor the model actually receives."""

    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a project runtime dep
        return float(value)
    return float(torch.tensor(float(value), dtype=torch.float32).item())


class _CallPositionResolver:
    """Map each denoiser call to a genome step by its position in the trajectory.

    The position advances once per call and is re-synchronised from ``t``
    whenever the received time is not the expected next one (a new image, or
    an aborted trajectory), so no explicit reset is needed.
    """

    def __init__(self, call_times: Sequence[float], steps: Sequence[int]) -> None:
        if len(call_times) != len(steps):
            raise ValueError("one genome step is required per denoiser call")
        self.call_times = tuple(_as_model_time(value) for value in call_times)
        self.steps = tuple(int(step) for step in steps)
        self.position = 0
        gaps = [
            abs(a - b)
            for i, a in enumerate(self.call_times)
            for b in self.call_times[i + 1 :]
            if a != b
        ]
        self.tolerance = min([1e-5, *(gap / 4 for gap in gaps)])

    def reset(self) -> None:
        self.position = 0

    def __call__(self, timestep: Any) -> int:
        try:
            value = float(timestep.detach().flatten()[0].item())
        except AttributeError:
            value = float(timestep)
        position = self.position
        if position >= len(self.call_times) or abs(
            value - self.call_times[position]
        ) > self.tolerance:
            position = next(
                (
                    index
                    for index, expected in enumerate(self.call_times)
                    if abs(value - expected) <= self.tolerance
                ),
                None,
            )
            if position is None:
                raise RuntimeError(
                    f"denoiser called at t={value!r}, which is not on the installed "
                    "flow schedule; call-position dispatch needs an fp32 time input"
                )
        self.position = position + 1
        return self.steps[position]


def _flow_samples_to_latents(samples: Any, diff_head: Any) -> Any:
    """Project rectified-flow ``BCHW`` samples to Scale-RAE ``BLC`` tokens.

    This mirrors ``FullSequenceRectifiedFlowProjector.infer`` in the upstream
    Scale-RAE runtime.  That projector always uses a dense full-sequence
    layout; unlike the older token-split projector it has no
    ``split_per_token`` attribute.  Keeping the conversion local lets the
    differentiable adaptation path avoid the upstream ``@torch.no_grad``
    wrapper while preserving its optional data denormalisation exactly.
    """

    import torch

    if not torch.is_tensor(samples) or samples.ndim != 4:
        raise ValueError("Scale-RAE flow samples must be a rank-4 BCHW tensor")
    channels = int(getattr(diff_head, "diffusion_channels", samples.shape[1]))
    if channels != int(samples.shape[1]):
        raise ValueError(
            "Scale-RAE flow sample channels do not match diffusion_channels: "
            f"{samples.shape[1]} != {channels}"
        )
    latents = samples.permute(0, 2, 3, 1).contiguous().view(
        samples.shape[0], -1, channels
    )
    if bool(getattr(diff_head, "normalize_data", False)):
        mean = getattr(diff_head, "data_mean", None)
        std = getattr(diff_head, "data_std", None)
        if mean is None or std is None:
            raise AttributeError(
                "Scale-RAE normalization is enabled but data_mean/data_std "
                "are unavailable on the diffusion head"
            )
        if not torch.is_tensor(mean):
            mean = torch.as_tensor(mean, device=latents.device, dtype=latents.dtype)
        else:
            mean = mean.to(device=latents.device, dtype=latents.dtype)
        if not torch.is_tensor(std):
            std = torch.as_tensor(std, device=latents.device, dtype=latents.dtype)
        else:
            std = std.to(device=latents.device, dtype=latents.dtype)
        latents = latents * std + mean
    return latents


def _as_genome(value: Genome | Mapping[str, Any]) -> Genome:
    if isinstance(value, (LoopGenome, TimeSpecificLoopGenome)):
        return value
    if not isinstance(value, Mapping):
        raise TypeError(
            f"genome must be a LoopGenome or mapping, got {type(value).__name__}"
        )
    if (
        value.get("time_specific") is True
        or "step_genomes" in value
        or "genomes" in value
        or "schedules" in value
        or "repeats" in value
        or "alleles" in value
    ):
        return TimeSpecificLoopGenome.from_dict(value)
    return LoopGenome.from_dict(value)


def _select_step(genome: Genome, step: int | None) -> LoopGenome:
    if isinstance(genome, TimeSpecificLoopGenome):
        if step is None:
            if genome.num_steps != 1:
                raise ValueError(
                    "a multi-step TimeSpecificLoopGenome requires step="
                )
            return genome.genome_at(0)
        return genome.genome_at(int(step))
    return genome


def build_config(
    genome: Genome | Mapping[str, Any],
    *,
    loop_damping: str | None = None,
    damped: bool | None = None,
    step: int | None = None,
) -> dict[str, Any]:
    """Build a JSON-compatible Scale-RAE loop configuration.

    The loop representation counts *additional* traversals.  A segment with
    ``extra_repeats=3`` therefore has four total evaluations, matching the
    paper's ``K=4`` dense-token loop.  ``loop_damping="block"`` applies the
    paper's ``lambda_loop=1`` residual update independently to every block.
    """

    mode = normalize_loop_damping(loop_damping, damped=damped)
    selected = _select_step(_as_genome(genome), step)
    config: dict[str, Any] = {
        "num_blocks": selected.num_blocks,
        "input": {"outputs": ["0"]},
        "output": {"inputs": [str(selected.num_blocks - 1)]},
        "loop_damping": mode,
        "damped": legacy_damped_flag(mode),
        "loop_strength": 1.0,
        "layers": [],
    }
    for block in range(selected.num_blocks):
        config[str(block)] = {
            "inputs": ["input" if block == 0 else str(block - 1)],
            "outputs": [
                "output" if block == selected.num_blocks - 1 else str(block + 1)
            ],
        }
    for loop in selected.loops:
        # Keep the graph-shaped spelling used by PixArt/Flux artifacts while
        # retaining an explicit total-loop count for readers of the RAE code.
        config[str(loop.end)].update(
            {
                "repeat_count": loop.extra_repeats,
                "repeat_target": str(loop.start),
                "total_traversals": loop.traversals,
                "loop_damping": mode,
                "damped": legacy_damped_flag(mode),
            }
        )
        config["layers"].append(
            {
                "start": loop.start,
                "end": loop.end,
                "extra_repeats": loop.extra_repeats,
                "total_traversals": loop.traversals,
                "strength": 1.0,
            }
        )
    return config


def _expanded_modules(
    blocks: Sequence[Any],
    genome: LoopGenome,
    *,
    loop_damping: str,
    trainable: bool = False,
    learned_state: Mapping[str, Any] | None = None,
    state_prefix: str = "",
    grad_checkpoint: bool = False,
) -> Any:
    """Materialise one schedule while retaining the original block objects.

    ``grad_checkpoint`` wraps every block call in activation checkpointing.
    It is only used on the Lamarckian inner-loop path: a differentiable
    24-call trajectory through 32 blocks (times the loop traversals) does
    not fit in memory otherwise, and recomputing a block in backward is far
    cheaper than the reward gradient it enables.  Inference paths never set
    it, so evaluation numerics are untouched.
    """

    try:
        import torch
        from torch import nn
    except ImportError as exc:  # pragma: no cover - torch is a project runtime dep
        raise ImportError("Scale-RAE schedule installation requires torch") from exc

    if len(blocks) != genome.num_blocks:
        raise ValueError(
            f"expected {genome.num_blocks} RAE blocks, got {len(blocks)}"
        )

    def _checkpointed_call(block: Any, state: Any, conditioning: Any, feat_rope: Any, kwargs: Any) -> Any:
        if not (grad_checkpoint and torch.is_grad_enabled()):
            return block(state, conditioning, feat_rope=feat_rope, **kwargs)
        from torch.utils.checkpoint import checkpoint

        def _run(hidden: Any, cond: Any) -> Any:
            return block(hidden, cond, feat_rope=feat_rope, **kwargs)

        return checkpoint(_run, state, conditioning, use_reentrant=False)

    class _CheckpointedBlock(nn.Module):
        """Plain block wrapper that checkpoints its call while training."""

        def __init__(self, block: Any) -> None:
            super().__init__()
            self.block = block

        def forward(self, hidden_states: Any, conditioning: Any, feat_rope: Any = None, **kwargs: Any) -> Any:
            return _checkpointed_call(self.block, hidden_states, conditioning, feat_rope, kwargs)

    class _LoopSegment(nn.Module):
        """Shared-weight LightningDiT segment with residual loop damping."""

        def __init__(
            self,
            segment: Sequence[Any],
            traversals: int,
            mode: str,
            *,
            state_key: str,
            initial_strength: Any = 1.0,
            trainable_strength: bool = False,
        ) -> None:
            super().__init__()
            self.blocks = nn.ModuleList(tuple(segment))
            self.traversals = int(traversals)
            self.loop_damping = normalize_loop_damping(mode)
            self.loop_key = str(state_key)
            # One scalar per loop scales the residual update, leaving block weights
            # frozen and preserving the paper's 1/K initialization exactly.
            self.loop_strength = nn.Parameter(
                torch.as_tensor(initial_strength, dtype=torch.float32).reshape(()),
                requires_grad=bool(trainable_strength),
            )

        @property
        def damped(self) -> bool:
            return legacy_damped_flag(self.loop_damping)

        def forward(
            self,
            hidden_states: Any,
            conditioning: Any,
            feat_rope: Any = None,
            **kwargs: Any,
        ) -> Any:
            # LightningDiTBlock's third argument is ``feat_rope``.  Forward
            # unknown kwargs as well so the wrapper remains compatible with
            # DDT variants that add a block option in a later upstream commit.
            def _call(block: Any, state: Any) -> Any:
                return _checkpointed_call(block, state, conditioning, feat_rope, kwargs)

            alpha = None
            if self.loop_damping != DAMPING_NONE and self.traversals > 1:
                coefficient, normalizer = _LOOP_STEP_RULE
                strength = self.loop_strength.clamp(0.0, 2.0)
                if (coefficient, normalizer) == (1.0, "K"):
                    alpha = strength / float(self.traversals)
                else:
                    alpha = (coefficient * strength) / LOOP_STEP_NORMALIZERS[
                        normalizer
                    ](self.traversals)

            if alpha is not None and self.loop_damping == DAMPING_BLOCK:
                # This is Eq. (3) in the RAE paper: each selected layer's own
                # residual is scaled by 1/K before the next layer consumes it.
                # Algorithm 1's dense order is layer-major (j=a..b, then
                # r=1..K), rather than K complete traversals of the segment.
                # This distinction is observable for non-commuting blocks.
                state = hidden_states
                for block in self.blocks:
                    for _ in range(self.traversals):
                        state = state + alpha * (_call(block, state) - state)
                return state

            state = hidden_states
            for _ in range(self.traversals):
                next_state = state
                for block in self.blocks:
                    next_state = _call(block, next_state)
                if alpha is None:
                    state = next_state
                else:
                    state = state + alpha * (next_state - state)
            return state

    def _plain(items: Sequence[Any]) -> list[Any]:
        if grad_checkpoint:
            return [_CheckpointedBlock(block) for block in items]
        return list(items)

    expanded: list[Any] = []
    cursor = 0
    for loop in genome.loops:
        expanded.extend(_plain(blocks[cursor : loop.start]))
        expanded.append(
            _LoopSegment(
                blocks[loop.start : loop.end + 1],
                loop.traversals,
                loop_damping,
                state_key=(
                    f"{state_prefix}loop:{loop.start}:{loop.end}:"
                    f"{loop.extra_repeats}"
                ),
                initial_strength=(
                    (learned_state or {}).get(
                        f"{state_prefix}loop:{loop.start}:{loop.end}:{loop.extra_repeats}",
                        (learned_state or {}).get(
                            f"loop:{loop.start}:{loop.end}:{loop.extra_repeats}",
                            1.0,
                        ),
                    )
                ),
                trainable_strength=trainable,
            )
        )
        cursor = loop.end + 1
    expanded.extend(_plain(blocks[cursor:]))
    if not expanded:
        raise ValueError("refusing to install an empty Scale-RAE block stack")
    executed = sum(
        (loop.end - loop.start + 1) * loop.traversals for loop in genome.loops
    ) + (genome.num_blocks - sum(loop.end - loop.start + 1 for loop in genome.loops))
    if executed < genome.num_blocks:
        raise ValueError(
            f"schedule executes {executed} block calls per step; every step must "
            f"run all {genome.num_blocks} blocks at least once"
        )
    return nn.ModuleList(expanded)


@dataclass(frozen=True)
class RaeLoopSchedule:
    """Compiled Scale-RAE schedule for one or more Euler steps."""

    num_blocks: int
    num_inference_steps: int
    step_genomes: tuple[LoopGenome, ...]
    loop_damping: str = DEFAULT_LOOP_DAMPING
    name: str | None = None
    attributes: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "loop_damping", normalize_loop_damping(self.loop_damping)
        )
        if int(self.num_blocks) < 1:
            raise ValueError("num_blocks must be positive")
        if int(self.num_inference_steps) < 1:
            raise ValueError("num_inference_steps must be positive")
        if len(self.step_genomes) != int(self.num_inference_steps):
            raise ValueError(
                f"expected {self.num_inference_steps} step genomes, "
                f"got {len(self.step_genomes)}"
            )
        for index, genome in enumerate(self.step_genomes):
            if genome.num_blocks != int(self.num_blocks):
                raise ValueError(
                    f"step genome {index} has num_blocks={genome.num_blocks}; "
                    f"expected {self.num_blocks}"
                )

    @property
    def damped(self) -> bool:
        return legacy_damped_flag(self.loop_damping)

    @property
    def identity(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.identity.encode("utf-8")).hexdigest()

    @property
    def num_block_calls_per_step(self) -> tuple[int, ...]:
        return tuple(genome.num_block_calls for genome in self.step_genomes)

    @property
    def is_static(self) -> bool:
        return all(genome == self.step_genomes[0] for genome in self.step_genomes)

    @property
    def schedule(self) -> dict[int, dict[str, Any]]:
        return {
            step: build_config(genome, loop_damping=self.loop_damping)
            for step, genome in enumerate(self.step_genomes)
        }

    def genome_at(self, step: int) -> LoopGenome:
        if isinstance(step, bool) or not isinstance(step, int):
            raise TypeError("step must be an integer")
        if step < 0 or step >= self.num_inference_steps:
            raise IndexError(
                f"step {step} outside [0, {self.num_inference_steps})"
            )
        return self.step_genomes[step]

    def module_list(
        self,
        blocks: Sequence[Any],
        *,
        step: int = 0,
        trainable: bool = False,
        learned_state: Mapping[str, Any] | None = None,
        grad_checkpoint: bool = False,
    ) -> Any:
        """Materialise one per-step ``ModuleList`` with shared originals.

        ``trainable``/``learned_state`` are used by the optional RAE
        Lamarckian inner loop.  They default to the historical frozen gate
        value so every existing schedule remains numerically unchanged.
        """

        return _expanded_modules(
            blocks,
            self.genome_at(step),
            loop_damping=self.loop_damping,
            trainable=trainable,
            learned_state=learned_state,
            state_prefix=(f"step:{step}:" if not self.is_static else ""),
            grad_checkpoint=grad_checkpoint,
        )

    def _step_for_timestep(self, timestep: Any) -> int:
        """Map descending rectified-flow sigma values to schedule positions."""

        try:
            value = float(timestep.detach().flatten()[0].item())
        except AttributeError:
            try:
                value = float(timestep)
            except (TypeError, ValueError):
                value = 1.0
        # Historical ``sigma_linear`` dispatch.  It assumes t falls linearly
        # from 1 to 0, but ``t`` is the resolution-shifted sigma, so it is NOT
        # the call position; see ``STEP_DISPATCHES``.
        return legacy_sigma_step(value, self.num_inference_steps)

    def apply_to_model(
        self,
        model: Any,
        *,
        trainable: bool = False,
        learned_state: Mapping[str, Any] | None = None,
        grad_checkpoint: bool = False,
        loop_guidance: float | None = None,
    ) -> Any:
        """Install this schedule on a Scale-RAE LightningDiT model.

        ``TimeSpecificLoopGenome`` schedules are supported by a tiny forward
        dispatcher keyed by the Euler flow time.  Static schedules take the
        cheaper direct ``ModuleList`` path.  In both cases the original block
        modules are retained and reused; installing a new candidate never
        nests wrappers from a previous candidate.
        """

        try:
            blocks = getattr(model, "_loop_dit_base_blocks")
        except AttributeError:
            blocks = tuple(getattr(model, "dit_blocks", ()))
            if not blocks:
                raise TypeError(
                    "Scale-RAE diffusion model does not expose a non-empty "
                    "dit_blocks ModuleList"
                )
            setattr(model, "_loop_dit_base_blocks", blocks)
        if len(blocks) != self.num_blocks:
            raise ValueError(
                f"Scale-RAE model exposes {len(blocks)} blocks; "
                f"schedule expects {self.num_blocks}"
            )

        original_forward = getattr(model, "_loop_dit_original_forward", None)
        if original_forward is None:
            original_forward = model.forward
            setattr(model, "_loop_dit_original_forward", original_forward)

        # Loop Guidance always needs the dispatcher: looped steps run a plain and a
        # looped pass and extrapolate between them.
        setattr(model, "_loop_dit_loop_guidance", loop_guidance)
        if loop_guidance is not None:
            import torch

            setattr(model, "_loop_dit_plain_list", torch.nn.ModuleList(blocks))
        if self.is_static and loop_guidance is None:
            # Restore the unpatched method when a candidate following a
            # time-specific candidate uses a static schedule.
            model.forward = original_forward
            model.dit_blocks = self.module_list(
                blocks,
                trainable=trainable,
                learned_state=learned_state,
                grad_checkpoint=grad_checkpoint,
            )
            setattr(model, "_loop_dit_schedule", self)
            return model

        step_lists = tuple(
            self.module_list(
                blocks,
                step=step,
                trainable=trainable,
                learned_state=learned_state,
                grad_checkpoint=grad_checkpoint,
            )
            for step in range(self.num_inference_steps)
        )
        setattr(model, "_loop_dit_step_lists", step_lists)
        setattr(model, "_loop_dit_schedule", self)

        def _dispatch(
            instance: Any,
            hidden: Any,
            t: Any = None,
            y: Any = None,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            schedule = instance._loop_dit_schedule
            resolver = getattr(instance, "_loop_dit_step_resolver", None)
            index = (
                schedule._step_for_timestep(t) if resolver is None else resolver(t)
            )
            guidance = getattr(instance, "_loop_dit_loop_guidance", None)
            if guidance is not None and schedule.step_genomes[index].loops:
                instance.dit_blocks = instance._loop_dit_plain_list
                base = instance._loop_dit_original_forward(hidden, t=t, y=y, *args, **kwargs)
                instance.dit_blocks = instance._loop_dit_step_lists[index]
                looped = instance._loop_dit_original_forward(hidden, t=t, y=y, *args, **kwargs)
                return base + guidance * (looped - base)
            instance.dit_blocks = instance._loop_dit_step_lists[index]
            return instance._loop_dit_original_forward(
                hidden, t=t, y=y, *args, **kwargs
            )

        model.forward = MethodType(_dispatch, model)
        model.dit_blocks = step_lists[0]
        return model

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_kind": "rae_loop_schedule",
            "num_blocks": self.num_blocks,
            "num_inference_steps": self.num_inference_steps,
            "loop_damping": self.loop_damping,
            "damped": self.damped,
            "loop_strength": 1.0,
            "name": self.name or "loop_rae",
            "attributes": dict(self.attributes or {}),
            "step_genomes": [genome.to_dict() for genome in self.step_genomes],
            "schedule": {str(step): config for step, config in self.schedule.items()},
        }


def compile_schedule(
    genome: Genome | Mapping[str, Any],
    num_inference_steps: int,
    *,
    num_blocks: int = DEFAULT_NUM_BLOCKS,
    loop_damping: str | None = None,
    damped: bool | None = None,
    name: str | None = None,
    attributes: Mapping[str, Any] | None = None,
) -> RaeLoopSchedule:
    """Compile a static or timestep-specific genome for Scale-RAE."""

    steps = int(num_inference_steps)
    if steps < 1:
        raise ValueError("num_inference_steps must be positive")
    parsed = _as_genome(genome)
    expected_blocks = int(num_blocks)
    if isinstance(parsed, TimeSpecificLoopGenome):
        if parsed.num_steps != steps:
            raise ValueError(
                f"time-specific genome has num_steps={parsed.num_steps}, "
                f"expected {steps}"
            )
        selected = parsed.step_genomes
    else:
        selected = (parsed,) * steps
    for item in selected:
        if item.num_blocks != expected_blocks:
            raise ValueError(
                f"Scale-RAE genome declares {item.num_blocks} blocks; "
                f"expected {expected_blocks}"
            )
    schedule = RaeLoopSchedule(
        num_blocks=expected_blocks,
        num_inference_steps=steps,
        step_genomes=tuple(selected),
        loop_damping=normalize_loop_damping(loop_damping, damped=damped),
        name=name,
        attributes=attributes,
    )
    if schedule.name is None:
        object.__setattr__(schedule, "name", f"loop_{schedule.fingerprint[:12]}")
    return schedule


def _assign_buffer(root: Any, qualified_name: str, value: Any) -> None:
    """Rebind a buffer addressed by its dotted ``named_buffers`` path."""

    parts = qualified_name.split(".")
    owner = root
    for part in parts[:-1]:
        owner = getattr(owner, part)
    setattr(owner, parts[-1], value)


def _add_upstream_path(path: str | Path | None) -> None:
    """Make a checked-out Scale-RAE source tree importable, if configured."""

    if path is None:
        return
    root = str(Path(path).expanduser().resolve())
    if root not in sys.path:
        sys.path.insert(0, root)


def _seed_everything(seed: int) -> None:
    """Seed all RNGs used by the upstream ``RectifiedFlow`` sampler."""

    random.seed(int(seed))
    try:
        import numpy as np

        np.random.seed(int(seed) % (2**32 - 1))
    except ImportError:  # pragma: no cover - numpy is a project dependency
        pass
    import torch

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _seeded_noise(
    seed: int,
    shape: Sequence[int],
    *,
    device: Any,
    dtype: Any,
    noise_std: Any | None = None,
    noise_mean: Any | None = None,
) -> Any:
    """Create one deterministic diffusion terminal state for one row.

    A single generator shared by a batch makes a row's noise depend on the
    surrounding prompts and on chunk boundaries.  Scale-RAE's flow sampler
    accepts an explicit ``x_end`` tensor, so use one generator per row and
    stack the resulting tensors before entering the sampler.  CUDA generators
    are used when available; CPU generation is the portable fallback for MPS
    and for the CPU/mock test path.  The optional affine transform mirrors
    ``RectifiedFlow.get_x_end`` when a checkpoint carries noise statistics.
    """

    import torch

    target_device = torch.device(device)
    try:
        generator = torch.Generator(device=target_device)
        noise = torch.randn(
            tuple(int(value) for value in shape),
            generator=generator.manual_seed(int(seed)),
            device=target_device,
            dtype=dtype,
        )
    except (RuntimeError, TypeError):
        # ``torch.Generator(device="mps")`` is not supported by every PyTorch
        # release.  CPU generation still gives each row an independent,
        # repeatable stream, and the transfer happens before sampling.
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        noise = torch.randn(
            tuple(int(value) for value in shape),
            generator=generator,
            device="cpu",
            dtype=dtype,
        ).to(target_device)

    if noise_std is not None and noise_mean is not None:
        channels = int(noise.shape[1])
        std = (
            noise_std
            if torch.is_tensor(noise_std)
            else torch.as_tensor(noise_std)
        ).to(target_device)
        mean = (
            noise_mean
            if torch.is_tensor(noise_mean)
            else torch.as_tensor(noise_mean)
        ).to(target_device)
        view_shape = (1, channels) + (1,) * (noise.ndim - 2)
        noise = noise * std.view(view_shape) + mean.view(view_shape)
    return noise


class _PromptConditioningUnavailable(RuntimeError):
    """The model needs a sequence-level AR strategy not yet cached here."""


class RaeImageGenerator:
    """Lazy Scale-RAE runtime implementing the loop evaluator protocol."""

    def __init__(self, config: Any) -> None:
        self.config = config
        self.device = str(getattr(config, "device", "cuda"))
        self.model_path = str(
            getattr(config, "transformer_weights", None) or DEFAULT_MODEL_WEIGHTS
        )
        self.decoder_repo = str(
            getattr(config, "rae_decoder_repo", None) or DEFAULT_DECODER_REPO
        )
        self.rae_code_path = getattr(config, "rae_code_path", None)
        self.max_new_tokens = int(getattr(config, "rae_max_new_tokens", 512))
        self.prompt_template = str(
            getattr(config, "rae_prompt_template", None) or "{prompt}"
        )
        self.guidance_scale = float(
            getattr(config, "guidance_scale", DEFAULT_GUIDANCE_SCALE)
        )
        self.model: Any | None = None
        self.tokenizer: Any | None = None
        self.image_processor: Any | None = None
        self.context_len: int | None = None
        self.decoder: Any | None = None
        # These names intentionally mirror the Diffusers generator lifecycle;
        # the common evaluator only requires that they exist and can be
        # created lazily.
        self.encoder_pipeline: Any | None = None
        self.diffusion_pipeline: Any | None = None
        self.num_inference_steps = int(
            getattr(config, "denoising_steps", DEFAULT_NUM_STEPS)
        )
        # Scale-RAE's upstream transport receives a list of flow points, then
        # ``p_sample_loop`` evaluates each adjacent interval except that the
        # final point is handled separately.  Consequently a list of N points
        # produces N-1 denoiser calls.  Keep both values explicit so run
        # artifacts cannot silently call a 25-point schedule a 25-call run.
        self.configured_flow_points = self.num_inference_steps
        self.actual_denoising_calls = max(0, self.num_inference_steps - 1)
        self._schedule: RaeLoopSchedule | None = None
        # ``torch.compile`` settings.  These only affect latency, never the
        # value a candidate computes, so they are deliberately excluded from
        # the fingerprinted search config (see ``compile_cache``).
        self.torch_compile = bool(getattr(config, "torch_compile", False))
        self.torch_compile_mode = str(
            getattr(config, "torch_compile_mode", None) or "default"
        )
        self.torch_compile_cache_dir = getattr(
            config, "torch_compile_cache_dir", None
        )
        # Prompt conditioning is produced by the autoregressive Qwen front
        # end and is independent of both the loop genome and diffusion seed.
        # Keep it on the generator so every GA candidate/generation can reuse
        # the same tensors after ``encode_prompts`` has run once.
        self._prompt_conditioning_cache: dict[str, Any] = {}
        self.prompt_conditioning_cache_dir = getattr(
            config, "rae_prompt_cache_dir", None
        )
        # Unlike the compile flags this one alters the arithmetic, so it is
        # part of the fingerprinted config.
        self.matmul_precision = str(
            getattr(config, "matmul_precision", None) or "highest"
        )
        self._compiled_blocks = False
        # Full Lamarckian state: per-block LoRA / AdaLN offsets on top of
        # Per-loop gates. Installed lazily on the base blocks once per
        # process; each candidate only loads/resets the parameter values.
        self.adapter_spec = rae_adapter.AdapterSpec.from_config(config)
        self._adapter_handle: Any | None = None
        self._adapter_file_cache: dict[str, dict[str, Any]] = {}
        self.state_dir = getattr(config, "rae_state_dir", None)
        self.grad_checkpoint = bool(getattr(config, "rae_adapt_grad_checkpoint", True))
        self.adapt_batch_size = max(1, int(getattr(config, "rae_adapt_batch_size", 1) or 1))
        # ``rae_offload_llm``: keep the Qwen backbone on the host while idle.
        self.offload_llm = bool(getattr(config, "rae_offload_llm", False))
        guidance = getattr(config, "rae_loop_guidance", None)
        self.loop_guidance = None if guidance is None else float(guidance)
        self.sampler_schedule = str(
            getattr(config, "rae_sampler_schedule", None) or "rebuild"
        )
        if self.sampler_schedule not in SAMPLER_SCHEDULES:
            raise ValueError(
                f"rae_sampler_schedule must be one of {SAMPLER_SCHEDULES}, "
                f"got {self.sampler_schedule!r}"
            )
        self.step_dispatch = str(
            getattr(config, "rae_step_dispatch", None) or "sigma_linear"
        )
        if self.step_dispatch not in STEP_DISPATCHES:
            raise ValueError(
                f"rae_step_dispatch must be one of {STEP_DISPATCHES}, "
                f"got {self.step_dispatch!r}"
            )
        self.executed_steps: tuple[int, ...] = ()
        self._llm_offloaded = False

    def _load_model(self) -> Any:
        if self.model is not None:
            return self.model

        # The Scale-RAE diffusion head runs in fp32 (``set_diff_fp32`` below),
        # where Ampere/Hopper cards default to strict fp32 matmuls and leave
        # the tensor cores idle.  "high" enables TF32 and is typically a much
        # larger win than Inductor on this stack -- but it is a numerics
        # change, so it is opt-in and fingerprinted rather than assumed.
        import torch

        torch.set_float32_matmul_precision(self.matmul_precision)

        _add_upstream_path(self.rae_code_path)
        try:
            from scale_rae.model.builder import load_pretrained_model
        except ImportError as exc:
            raise ImportError(
                "Scale-RAE runtime is not installed. Clone the official "
                "repository and run `uv pip install --no-deps -e "
                "/path/to/Scale-RAE`, or set evaluation.rae_code_path to "
                "that checkout."
            ) from exc

        # The upstream loader intentionally keeps the checkpoint's FP32
        # diffusion head.  ``torch_dtype`` is left as None because the loader
        # currently strips it before calling ``from_pretrained``.
        tokenizer, model, image_processor, context_len = load_pretrained_model(
            model_path=self.model_path,
            model_name="scale_rae_qwen2",
            device=self.device,
            device_map={"": self.device},
            torch_dtype=None,
        )
        model.eval()
        self._patch_attn_implementation(model)
        self._patch_qwen_forward(model)
        if bool(getattr(self.config, "rae_diffusion_fp32", True)):
            self._ensure_diffusion_fp32(model)
        self.tokenizer = tokenizer
        self.model = model
        self.image_processor = image_processor
        self.context_len = context_len
        return model

    def _llm_modules(self) -> tuple[Any, ...]:
        """The Qwen2 transformer (embeddings, layers, final norm) and the LM head.

        Only these: ``model.model`` also owns the multimodal decoder, vision
        tower and projectors used on every generation, and ``diff_head`` /
        ``diff_head_projector`` hang off the outer model.
        """

        model = self.model
        if model is None:
            return ()
        backbone = getattr(model, "model", None)
        parts = [getattr(backbone, name, None) for name in ("embed_tokens", "layers", "norm")]
        parts.append(getattr(model, "lm_head", None))
        return tuple(m for m in parts if m is not None)

    def _ensure_llm_on_device(self) -> None:
        """Bring an offloaded Qwen backbone back before any code path that runs it."""

        if not self._llm_offloaded:
            return
        for module in self._llm_modules():
            module.to(self.device)
        self._llm_offloaded = False

    def _offload_llm(self) -> None:
        """Park the Qwen backbone on the host (``rae_offload_llm``)."""

        if not self.offload_llm or self._llm_offloaded or self.model is None:
            return
        import torch

        for module in self._llm_modules():
            module.to("cpu")
        self._llm_offloaded = True
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def create_encoder_pipeline(self) -> None:
        """Compatibility no-op: Scale-RAE encodes prompts in ``generate``."""

        self.encoder_pipeline = None

    def free_encoder_pipeline(self) -> None:
        self.encoder_pipeline = None

    @staticmethod
    def _patch_attn_implementation(model: Any) -> int:
        """Restore the per-module ``_attn_implementation`` attribute.

        Scale-RAE pins ``transformers==4.37.0``, where ``PreTrainedModel``
        stored the resolved attention backend on every module instance.  We
        install the upstream checkout with ``--no-deps`` against this
        repository's much newer transformers, which keeps that value only on
        the *config*.  ``ScaleRAEQwenModel.forward`` still reads
        ``self._attn_implementation`` and dies with ``AttributeError`` on the
        first generate call.

        Mirroring the config value back onto the modules is the smallest fix
        that keeps one transformers version for the whole repository.  It
        cannot change which kernel runs: the value is copied, not chosen.
        """

        default = getattr(
            getattr(model, "config", None), "_attn_implementation", "eager"
        )
        patched = 0
        for module in model.modules():
            if "_attn_implementation" in vars(module):
                continue
            module_config = getattr(module, "config", None)
            value = default
            if module_config is not None:
                value = getattr(module_config, "_attn_implementation", default)
            setattr(module, "_attn_implementation", value)
            patched += 1
        return patched

    @staticmethod
    def _patch_qwen_forward(model: Any) -> bool:
        """Route the vendored Qwen2 backbone through the modern decoder loop.

        Scale-RAE pins ``transformers==4.37.0`` and copies that release's
        ``Qwen2Model.forward`` into ``ScaleRAEQwenModel``.  Against the
        4.57 stack locked here, that copy calls each decoder layer without
        ``position_embeddings`` and expects tuple layer outputs, so the very
        first ``greedy_decode`` dies in the attention rotary step.  The
        vendored copy adds nothing to the text path (its vision arguments are
        unused at inference), so the instance is rebound to the installed
        ``Qwen2Model.forward``, which computes rotary embeddings and masks
        for the current layer API.

        ``greedy_decode`` runs with ``use_cache=False`` and re-feeds the full
        embedding sequence with an all-ones ``(1, 1)`` attention mask that the
        old mask helper happened to broadcast.  Such a mask carries no
        information, so it is dropped and the causal mask is derived from the
        sequence alone.  Returns whether the patch was applied.
        """

        from types import MethodType

        try:
            from transformers.models.qwen2.modeling_qwen2 import Qwen2Model
        except ImportError:  # pragma: no cover - transformers is a runtime dep
            return False
        backbone = getattr(model, "model", None)
        if backbone is None or not isinstance(backbone, Qwen2Model):
            return False
        if getattr(backbone, "_loop_dit_modern_forward", False):
            return True

        def _forward(
            self: Any,
            input_ids: Any = None,
            attention_mask: Any = None,
            position_ids: Any = None,
            past_key_values: Any = None,
            inputs_embeds: Any = None,
            use_cache: Any = None,
            output_attentions: Any = None,
            output_hidden_states: Any = None,
            return_dict: Any = None,
            **unused: Any,
        ) -> Any:
            del output_attentions, output_hidden_states, return_dict, unused
            mask = attention_mask
            if mask is not None:
                length = (
                    inputs_embeds.shape[1]
                    if inputs_embeds is not None
                    else input_ids.shape[1]
                )
                if mask.ndim != 2 or mask.shape[-1] != length or bool(mask.all()):
                    mask = None
            return Qwen2Model.forward(
                self,
                input_ids=input_ids,
                attention_mask=mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=bool(use_cache),
            )

        backbone.forward = MethodType(_forward, backbone)
        backbone._loop_dit_modern_forward = True
        return True

    @staticmethod
    def _ensure_diffusion_fp32(model: Any) -> str:
        """Put the diffusion head in fp32, working around an upstream TPU-ism.

        Scale-RAE's own ``set_diff_fp32`` calls ``ensure_float32``, which opens
        with ``xm.mark_step()`` -- a torch_xla call.  Upstream imports
        ``torch_xla.core.xla_model as xm`` inside a guarded ``try``, so on a
        CUDA host the name is simply never bound and the call raises
        ``NameError`` before converting anything.  The remainder of that
        function is ordinary PyTorch dtype conversion and is perfectly valid on
        CUDA, so we perform it here rather than patching the vendored checkout.

        Upstream is still tried first, so this silently stops mattering if they
        fix it.  Returns which path ran, for provenance.
        """

        import torch

        if getattr(model, "set_to_fp32", False):
            return "already_fp32"

        if hasattr(model, "set_diff_fp32"):
            try:
                model.set_diff_fp32()
                return "upstream"
            except NameError:
                # The torch_xla path above.  Fall through to the local
                # conversion; anything else is a real error and propagates.
                pass

        diff_model = getattr(getattr(model, "diff_head", None), "model", None)
        if diff_model is None:
            raise RuntimeError(
                "cannot force fp32: model.diff_head.model is missing"
            )
        with torch.no_grad():
            for param in diff_model.parameters(recurse=True):
                if param.dtype != torch.float32:
                    param.data = param.data.to(torch.float32)
            for name, buffer in list(diff_model.named_buffers(recurse=True)):
                if buffer is not None and buffer.is_floating_point():
                    if buffer.dtype != torch.float32:
                        _assign_buffer(diff_model, name, buffer.to(torch.float32))
        # Mirror upstream's guard so a later call is a no-op either way.
        model.set_to_fp32 = True
        return "local"

    def _compile_dit_blocks(self, diff_model: Any) -> None:
        """Compile the 32 leaf LightningDiT blocks, once per process.

        Compiling *leaf* blocks rather than the whole diffusion head is what
        makes this compatible with the search.  A candidate genome changes only
        how ``_LoopSegment`` wrappers order and repeat these modules, and the
        wrappers stay eager Python, so all candidates share one set of compiled
        graphs and no genome triggers a recompile.  Compiling the head instead
        would bake the traversal order into the graph and recompile for every
        candidate.

        This must run before the first ``apply_to_model``, which stashes the
        block objects it finds as ``_loop_dit_base_blocks`` and reuses them for
        every later candidate.  ``create_diffusion_pipeline`` is always called
        first by ``set_loop_schedule``, so that ordering holds.
        """

        if self._compiled_blocks or not self.torch_compile:
            return

        import torch

        if not str(self.device).startswith("cuda"):
            # Inductor on CPU is not the target here and would only slow the
            # CPU smoke path down.
            self._compiled_blocks = True
            return

        blocks = getattr(diff_model, "dit_blocks", None)
        if blocks is None or len(blocks) == 0:
            raise RuntimeError(
                "cannot compile Scale-RAE blocks: dit_blocks is missing or empty"
            )
        if getattr(diff_model, "_loop_dit_base_blocks", None) is not None:
            raise RuntimeError(
                "refusing to compile after a loop schedule was installed; the "
                "original blocks are already stashed and compiling now would "
                "leave the stashed (eager) modules in use"
            )

        if self.torch_compile_cache_dir:
            compile_cache.configure_cache_dir(self.torch_compile_cache_dir)
            compile_cache.load_artifacts(self.torch_compile_cache_dir)

        # The image-token sequence is pinned at 256 by the decoder's
        # ``num_patches``.  Prompt/image rows are now sampled in chunks; the
        # batcher pads a short final chunk when compilation is enabled, so
        # each candidate sees one stable row shape.  ``rae_max_new_tokens``
        # grows only the Qwen text loop, which runs before the diffusion head
        # and is not compiled here.  ``dynamic=False`` therefore avoids
        # paying for symbolic shape machinery while preserving reusable leaf
        # graphs.
        for index in range(len(blocks)):
            blocks[index] = torch.compile(
                blocks[index],
                mode=self.torch_compile_mode,
                dynamic=False,
            )
        self._compiled_blocks = True

    def create_diffusion_pipeline(self) -> Any:
        model = self._load_model()
        diff_head = getattr(model, "diff_head", None)
        diff_model = getattr(diff_head, "model", None)
        if diff_head is None or diff_model is None:
            raise RuntimeError(
                "Scale-RAE checkpoint has no diffusion head/model; expected "
                "model.diff_head.model.dit_blocks"
            )
        self._compile_dit_blocks(diff_model)
        # ``DiffusionEvaluator`` uses this only for lifecycle/provenance.  A
        # Scale-RAE model is not a Diffusers transformer, so TMAC accounting is
        # deliberately disabled by the RAE configs and falls back to exact
        # block-call accounting.
        self.diffusion_pipeline = SimpleNamespace(transformer=diff_model)
        self._set_inference_steps(self.num_inference_steps)
        return self.diffusion_pipeline

    def _set_inference_steps(self, steps: int) -> None:
        model = self._load_model()
        flow = getattr(getattr(model, "diff_head", None), "inference_flow", None)
        if flow is None:
            raise RuntimeError("Scale-RAE diffusion head has no inference_flow")
        steps = int(steps)
        if steps < 2:
            raise ValueError(
                "Scale-RAE requires at least two flow points (one denoiser call)"
            )
        # FullSequenceRectifiedFlowProjector constructs a 50-step flow by
        # default.  Reusing its flow object while refreshing these schedule
        # arrays lets loop_dit compare candidate/reference horizons without
        # rebuilding or reloading the enormous diffusion head.
        if not hasattr(flow, "_loop_dit_original_schedule") and all(
            hasattr(flow, name)
            for name in ("diffusion_steps", "used_timesteps", "sampler_timesteps")
        ):
            flow._loop_dit_original_schedule = (
                int(flow.diffusion_steps),
                list(flow.used_timesteps),
                list(flow.sampler_timesteps),
            )
        if self.sampler_schedule == "upstream":
            diffusion_steps, used, sampler = flow._loop_dit_original_schedule
            last = len(used) - 1
            if steps > len(used):
                raise ValueError(
                    f"upstream sampler schedule has {len(used)} flow points; "
                    f"cannot select {steps}"
                )
            picks = [round(i * last / (steps - 1)) for i in range(steps)]
            if len(set(picks)) != len(picks):
                raise ValueError(f"cannot pick {steps} unique upstream flow points")
            flow.diffusion_steps = diffusion_steps
            flow.used_timesteps = [used[index] for index in picks]
            flow.sampler_timesteps = list(sampler)
        else:
            flow.diffusion_steps = steps
            flow.used_timesteps = list(range(steps))
            flow.sampler_timesteps = flow.get_sampler_timesteps(steps)
        self.num_inference_steps = steps
        used = tuple(flow.used_timesteps)
        sampler = tuple(flow.sampler_timesteps)
        if len(used) < 2:
            raise RuntimeError(
                "Scale-RAE inference_flow has fewer than two usable flow points"
            )
        if not sampler or max(used) >= len(sampler):
            raise RuntimeError(
                "Scale-RAE inference_flow timestep arrays are inconsistent: "
                f"max used index={max(used)}, sampler length={len(sampler)}"
            )
        if str(getattr(flow, "step_type", "euler")).lower() != "euler":
            raise RuntimeError(
                "Scale-RAE loop adapter accounts Euler transport only; got "
                f"step_type={getattr(flow, 'step_type', None)!r}"
            )
        self.configured_flow_points = len(used)
        self.actual_denoising_calls = len(used) - 1
        self._install_step_resolver(flow, steps)

    def _install_step_resolver(self, flow: Any, steps: int) -> None:
        """Bind call -> genome-step dispatch for the flow just installed."""

        call_times = flow_call_times(flow)
        if self.step_dispatch == "sigma_linear":
            executed = [
                legacy_sigma_step(_as_model_time(value), steps) for value in call_times
            ]
        elif self.step_dispatch == "call_index":
            executed = list(range(len(call_times)))
        else:
            grid = flow.get_sampler_timesteps(steps)
            legacy_times = [grid[i] for i in range(steps - 2, 0, -1)] + [grid[steps - 2]]
            if len(legacy_times) != len(call_times):
                raise RuntimeError("legacy transfer needs the same number of calls")
            executed = [
                legacy_sigma_step(_as_model_time(value), steps)
                for value in legacy_times
            ]
        self.executed_steps = tuple(executed)
        diff_model = getattr(getattr(self.model, "diff_head", None), "model", None)
        if diff_model is None:
            return
        resolver = (
            None
            if self.step_dispatch == "sigma_linear"
            else _CallPositionResolver(call_times, executed)
        )
        setattr(diff_model, "_loop_dit_step_resolver", resolver)

    def executed_block_calls(self, schedule: RaeLoopSchedule | None = None) -> int:
        """Block calls one trajectory actually runs (not the genome's nominal sum)."""

        schedule = schedule or self._schedule
        if schedule is None:
            return DEFAULT_NUM_BLOCKS * len(self.executed_steps)
        costs = schedule.num_block_calls_per_step
        return int(sum(costs[step] for step in self.executed_steps))

    def set_loop_schedule(
        self,
        schedule: RaeLoopSchedule,
        *,
        trainable: bool = False,
        learned_state: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(schedule, RaeLoopSchedule):
            raise TypeError(
                f"expected RaeLoopSchedule, got {type(schedule).__name__}"
            )
        self.create_diffusion_pipeline()
        model = getattr(self.model.diff_head, "model", None)
        # The pretrained diffusion stack is the execution substrate.  Only
        # loop-strength scalars and the small per-block adapters are ever
        # trainable; freezing here also keeps accidental gradients out of the
        # 2.4B/9.8B backbone during an inner update while preserving autograd
        # through the gate/adapter-to-image path.
        if hasattr(model, "requires_grad_"):
            model.requires_grad_(False)
        gates, adapter_path, adapter_sha = rae_adapter.split_state(learned_state)
        handle = self._ensure_adapters(model)
        if handle is not None and handle.spec.enabled:
            if adapter_path:
                handle.load_tensors(self._adapter_tensors(adapter_path, adapter_sha))
            else:
                handle.reset()
            handle.set_trainable(bool(trainable))
            handle.set_enabled(True)
        schedule.apply_to_model(
            model,
            trainable=bool(trainable),
            learned_state=gates,
            grad_checkpoint=bool(trainable) and self.grad_checkpoint,
            loop_guidance=self.loop_guidance,
        )
        self._set_inference_steps(schedule.num_inference_steps)
        self._schedule = schedule

    def _ensure_adapters(self, model: Any) -> Any | None:
        """Install the configured per-block adapters once per process."""

        if self._adapter_handle is not None:
            return self._adapter_handle
        if not self.adapter_spec.enabled:
            self._adapter_handle = rae_adapter.AdapterHandle(spec=self.adapter_spec)
            return self._adapter_handle
        blocks = getattr(model, "_loop_dit_base_blocks", None)
        if blocks is None:
            blocks = tuple(getattr(model, "dit_blocks", ()))
        if not blocks:
            raise RuntimeError("cannot install adapters: Scale-RAE dit_blocks is empty")
        self._adapter_handle = rae_adapter.install_block_adapters(
            blocks,
            self.adapter_spec,
            basis_dir=self.resolved_state_dir() / "nora_basis",
        )
        return self._adapter_handle

    def _adapter_tensors(self, path: str, expected_sha: str | None) -> dict[str, Any]:
        cached = self._adapter_file_cache.get(path)
        if cached is None:
            cached = rae_adapter.load_state_file(path)
            if expected_sha:
                actual = rae_adapter._tensor_digest(cached)
                if actual != expected_sha:
                    raise ValueError(
                        f"adapter state {path} has digest {actual[:12]}; "
                        f"the search recorded {expected_sha[:12]}"
                    )
            if len(self._adapter_file_cache) >= 64:
                self._adapter_file_cache.pop(next(iter(self._adapter_file_cache)))
            self._adapter_file_cache[path] = cached
        return cached

    def resolved_state_dir(self) -> Path:
        if self.state_dir:
            return Path(self.state_dir)
        root = Path(tempfile.gettempdir()) / "loop_dit_rae_learned_states"
        root.mkdir(parents=True, exist_ok=True)
        return root

    def parameter_groups(
        self,
        *,
        lr: float,
        gate_lr: float | None = None,
        weight_decay: float = 0.0,
    ) -> list[dict[str, Any]]:
        """AdamW parameter groups: adapters at ``lr``, loop gates at ``gate_lr``."""

        gates = [
            parameter
            for parameter in self.loop_parameters()
            if parameter.ndim == 0
        ]
        adapters = [
            parameter
            for parameter in self.loop_parameters()
            if parameter.ndim > 0
        ]
        groups: list[dict[str, Any]] = []
        if adapters:
            groups.append({"params": adapters, "lr": float(lr), "weight_decay": float(weight_decay)})
        if gates:
            groups.append(
                {
                    "params": gates,
                    "lr": float(lr if gate_lr is None else gate_lr),
                    "weight_decay": 0.0,
                }
            )
        return groups

    def loop_parameters(self) -> tuple[Any, ...]:
        """Return unique learned loop-strength parameters on the active model."""

        model = getattr(getattr(self.model, "diff_head", None), "model", None)
        if model is None:
            return ()
        parameters: list[Any] = []
        seen: set[int] = set()
        for module in model.modules():
            parameter = getattr(module, "loop_strength", None)
            if parameter is None or id(parameter) in seen:
                continue
            seen.add(id(parameter))
            if getattr(parameter, "requires_grad", False):
                parameters.append(parameter)
        handle = self._adapter_handle
        if handle is not None:
            for parameter in handle.parameters():
                if id(parameter) in seen:
                    continue
                seen.add(id(parameter))
                if getattr(parameter, "requires_grad", False):
                    parameters.append(parameter)
        return tuple(parameters)

    def loop_gates(self) -> dict[str, float]:
        """Snapshot active loop gates as a JSON-friendly mapping."""

        model = getattr(getattr(self.model, "diff_head", None), "model", None)
        if model is None:
            return {}
        output: dict[str, float] = {}
        for module in model.modules():
            key = getattr(module, "loop_key", None)
            parameter = getattr(module, "loop_strength", None)
            if key is None or parameter is None:
                continue
            output[str(key)] = float(parameter.detach().cpu().item())
        return output

    def loop_state(self) -> dict[str, Any]:
        """Snapshot the candidate's learned state.

        Gate-only configurations return a flat ``{loop_key: strength}``
        mapping so historical checkpoints and tests are unchanged.  With
        per-block adapters enabled the tensors are written to a
        content-addressed safetensors file and the returned tree carries the
        gates plus that file reference and digest.
        """

        gates = self.loop_gates()
        handle = self._adapter_handle
        if handle is None or not handle.spec.enabled:
            return gates
        path, sha = rae_adapter.save_state_file(
            handle.state_tensors(), self.resolved_state_dir()
        )
        return rae_adapter.build_state(
            gates, adapter_path=path, adapter_sha=sha, spec=handle.spec
        )

    def clear_prompt_conditioning_cache(self) -> None:
        """Drop cached Qwen conditioning tensors.

        The normal GA lifecycle keeps this cache for the lifetime of the
        generator.  This explicit hook is useful for callers that swap the
        checkpoint or prompt template in a long-lived worker.
        """

        self._prompt_conditioning_cache.clear()

    def _prompt_conditioning_cache_key(self, prompt: str) -> str:
        """Fingerprint every input that can change Qwen conditioning."""

        payload = {
            "version": 1,
            "model_path": self.model_path,
            "prompt_template": self.prompt_template,
            "prompt": str(prompt),
        }
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _prompt_conditioning_cache_path(self, prompt: str) -> Path | None:
        if not self.prompt_conditioning_cache_dir:
            return None
        root = Path(self.prompt_conditioning_cache_dir).expanduser().resolve()
        return root / f"{self._prompt_conditioning_cache_key(prompt)}.pt"

    @staticmethod
    @contextmanager
    def _locked_cache_path(path: Path):
        """Serialize creation of one cache entry across worker processes."""

        import fcntl

        path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = path.with_suffix(path.suffix + ".lock")
        with lock_path.open("a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _load_disk_prompt_conditioning(self, prompt: str, path: Path) -> Any | None:
        import torch

        if not path.is_file():
            return None
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except (EOFError, OSError, RuntimeError, ValueError):
            # A stale/corrupt entry is recomputed while holding its lock.
            return None
        if not isinstance(payload, Mapping):
            return None
        if payload.get("key") != self._prompt_conditioning_cache_key(prompt):
            return None
        value = payload.get("conditioning")
        if not torch.is_tensor(value) or value.ndim < 2:
            return None
        return value.detach().to("cpu")

    def _save_disk_prompt_conditioning(
        self, prompt: str, path: Path, conditioning: Any
    ) -> None:
        """Atomically publish one CPU conditioning for other workers."""

        import torch

        payload = {
            "key": self._prompt_conditioning_cache_key(prompt),
            "conditioning": conditioning.detach().to("cpu"),
        }
        fd, temporary = tempfile.mkstemp(
            prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent
        )
        os.close(fd)
        try:
            torch.save(payload, temporary)
            os.replace(temporary, path)
        finally:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass

    def _cached_prompt_conditioning(self, prompt: str) -> Any:
        """Load or compute one conditioning with cross-process exclusion."""

        path = self._prompt_conditioning_cache_path(prompt)
        if path is None:
            return self._capture_prompt_conditioning(prompt)
        with self._locked_cache_path(path):
            cached = self._load_disk_prompt_conditioning(prompt, path)
            if cached is not None:
                return cached
            conditioning = self._capture_prompt_conditioning(prompt)
            self._save_disk_prompt_conditioning(prompt, path, conditioning)
            return conditioning

    def _run_greedy_decode(
        self,
        prompt: str,
        *,
        infer_override: Any | None = None,
    ) -> Any:
        """Run Scale-RAE's custom decoder with an optional infer hook.

        Keeping this small call in one place is important: conditioning
        extraction and the legacy single-row fallback must use the same
        prompt preparation/token IDs.  ``infer_override`` is installed on the
        instance (matching Python's normal bound-method call convention) and
        is always restored before returning.
        """

        import torch

        input_ids, start_id, end_id, eos_ids = self._prepare_prompt(prompt)
        model = self.model
        if model is None:
            raise RuntimeError("Scale-RAE model is not loaded")
        self._ensure_llm_on_device()
        inputs_embeds = model.get_model().embed_tokens(input_ids)
        diff_head = getattr(model, "diff_head", None)
        original_infer = None
        if infer_override is not None:
            if diff_head is None or not hasattr(diff_head, "infer"):
                raise RuntimeError(
                    "Scale-RAE model has no diffusion-head infer method"
                )
            original_infer = diff_head.infer
            diff_head.infer = infer_override
        try:
            with torch.inference_mode():
                return model.greedy_decode(
                    position_ids=None,
                    attention_mask=None,
                    inputs_embeds=inputs_embeds,
                    start_image_token_id=start_id,
                    end_image_token_id=end_id,
                    eos_token_id=eos_ids,
                    do_sample=True,
                    temperature=0.0,
                    use_cache=True,
                    max_new_tokens=self.max_new_tokens,
                    output_image=True,
                    guidance_level=self.guidance_scale,
                )
        finally:
            if original_infer is not None:
                diff_head.infer = original_infer

    def _capture_prompt_conditioning(self, prompt: str) -> Any:
        """Extract the Qwen-produced diffusion condition for one prompt.

        Official Scale-RAE checkpoints are query-conditioned: the custom
        decoder enters image mode once, produces a ``(1, 256, z_channels)``
        condition, and then invokes the diffusion head.  Replacing that
        invocation with a correctly-shaped zero result lets us run the
        autoregressive front end without paying for a throwaway diffusion
        sample.  The captured condition is the argument *after* any upstream
        ``diff_head_projector``, exactly the tensor accepted by
        ``FullSequenceRectifiedFlowProjector.infer``.

        Older causal checkpoints invoke the diffusion head once per image
        token and therefore need a different sequence-level cache.  They are
        reported as unavailable so ``generate_images`` can retain its tested
        single-row fallback instead of silently changing their semantics.
        """

        import torch

        self._load_model()
        model = self.model
        if model is None:
            raise RuntimeError("Scale-RAE model is not loaded")
        diff_head = getattr(model, "diff_head", None)
        if diff_head is None:
            raise RuntimeError("Scale-RAE model has no diffusion head")
        vision_mode = str(
            getattr(
                model,
                "vision_loss_mode",
                getattr(getattr(model, "config", None), "vision_loss_mode", ""),
            )
        ).lower()
        if vision_mode and vision_mode not in {
            "query",
            "query-block",
            "half-query",
        }:
            raise _PromptConditioningUnavailable(
                "Scale-RAE vision_loss_mode="
                f"{vision_mode!r} uses per-token diffusion conditioning"
            )

        captured: list[Any] = []

        def _capture(z: Any, x_end: Any = None, guidance_level: Any = None) -> Any:
            del x_end, guidance_level
            if not torch.is_tensor(z):
                raise RuntimeError(
                    "Scale-RAE diffusion conditioning is not a tensor"
                )
            captured.append(z.detach().clone())
            tokens = int(
                getattr(
                    diff_head,
                    "diffusion_tokens",
                    getattr(model, "num_image_tokens", 1),
                )
            )
            channels = getattr(diff_head, "diffusion_channels", None)
            if channels is None:
                channels = getattr(getattr(diff_head, "model", None), "in_channels", None)
            if channels is None:
                raise RuntimeError(
                    "cannot infer Scale-RAE diffusion latent channel count"
                )
            return z.new_zeros((z.shape[0], tokens, int(channels)))

        self._run_greedy_decode(prompt, infer_override=_capture)
        if len(captured) != 1:
            raise _PromptConditioningUnavailable(
                "Scale-RAE checkpoint invoked diffusion infer "
                f"{len(captured)} times for one prompt; only the query-"
                "conditioned path currently supports reusable prompt caching"
            )
        conditioning = captured[0]
        if conditioning.ndim == 1:
            conditioning = conditioning.unsqueeze(0)
        if conditioning.ndim < 2:
            raise RuntimeError(
                "Scale-RAE prompt conditioning must have a batch dimension"
            )
        # Qwen activations are large enough that retaining one copy per prompt
        # on the GPU is needlessly expensive.  The diffusion batcher moves the
        # compact cache back to the model device per chunk.
        return conditioning.detach().to("cpu")

    def encode_prompts(
        self, prompts: Sequence[str], *, batch_size: int | None = None
    ) -> Mapping[str, Any]:
        import torch

        del batch_size
        # The Qwen front end is intentionally run once per *unique* prompt.
        # Its output does not depend on the loop genome, diffusion seed, or GA
        # generation, so the resulting CPU tensors can be reused indefinitely
        # by the evaluator.  Keep the prompt text as well for provenance and
        # for the legacy fallback used by unsupported causal checkpoints.
        self._load_model()
        normalized = tuple(str(prompt) for prompt in prompts)
        for prompt in dict.fromkeys(normalized):
            if prompt in self._prompt_conditioning_cache:
                continue
            try:
                self._prompt_conditioning_cache[prompt] = (
                    self._cached_prompt_conditioning(prompt)
                )
            except _PromptConditioningUnavailable:
                self._prompt_conditioning_cache[prompt] = None
        self._offload_llm()

        conditionings = [
            self._prompt_conditioning_cache[prompt] for prompt in normalized
        ]
        stacked = None
        if conditionings and all(value is not None for value in conditionings):
            stacked = torch.cat(conditionings, dim=0)
        return {
            "prompts": normalized,
            # ``conditionings`` is the descriptive spelling used by the RAE
            # path.  The singular aliases make the mapping pleasant to use in
            # small external evaluators and are all the same tensor object.
            "conditionings": stacked,
            "prompt_conditioning": stacked,
            "conditioning": stacked,
        }

    def _prepare_prompt(self, prompt: str) -> tuple[Any, int, int, list[int]]:
        _add_upstream_path(self.rae_code_path)
        try:
            from scale_rae.constants import (
                DEFAULT_IMAGE_TOKEN,
                DEFAULT_IM_END_TOKEN,
                DEFAULT_IM_START_TOKEN,
                IMAGE_PLACEHOLDER,
                IMAGE_TOKEN_INDEX,
            )
            from scale_rae.conversation import conv_templates
            from scale_rae.mm_utils import tokenizer_image_token
        except ImportError as exc:
            raise ImportError(
                "Scale-RAE prompt helpers are unavailable; check "
                "evaluation.rae_code_path"
            ) from exc

        del DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
        text = str(prompt).replace(IMAGE_PLACEHOLDER, "")
        # Ask for an image explicitly.  Scale-RAE is instruction-tuned, and on
        # a bare keyword prompt it often replies with text and emits no image
        # tokens -- measured on ImageRewardPrompts, where 4 of the first 5
        # prompts produced no image raw but succeeded when wrapped.  The
        # wrapping is confined to this generation call, so the scorer still
        # sees the original prompt.
        text = self.prompt_template.format(prompt=text)
        conv = conv_templates["qwen_2"].copy()
        conv.append_message(conv.roles[0], text)
        conv.append_message(conv.roles[1], None)
        input_ids = tokenizer_image_token(
            conv.get_prompt(), self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0)
        device = next(self.model.parameters()).device
        input_ids = input_ids.to(device)
        start_id = self.tokenizer.convert_tokens_to_ids("<im_start>")
        end_id = self.tokenizer.convert_tokens_to_ids("<im_end>")
        eos_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        # The upstream greedy decoder normalizes a scalar to ``[scalar]`` but
        # does not understand a tuple: a tuple would become ``[(scalar,)]``
        # and never match ``next_token.item()``.  Return the list spelling it
        # expects so EOS can actually terminate text decoding.
        eos_ids = [int(eos_id)]
        return input_ids, int(start_id), int(end_id), eos_ids

    def _load_decoder(self) -> Any:
        if self.decoder is not None:
            return self.decoder
        _add_upstream_path(self.rae_code_path)
        try:
            from huggingface_hub import hf_hub_download
            from scale_rae.model.multimodal_decoder import MultimodalDecoder
        except ImportError as exc:
            raise ImportError(
                "Scale-RAE decoder dependencies are unavailable; install the "
                "upstream runtime in the uv environment"
            ) from exc

        repo = self.decoder_repo
        if Path(repo).is_dir():
            config_path = str(Path(repo) / "config.json")
            checkpoint_path = str(Path(repo) / "model.pt")
        else:
            config_path = hf_hub_download(repo_id=repo, filename="config.json")
            checkpoint_path = hf_hub_download(repo_id=repo, filename="model.pt")
        model_config = getattr(self.model, "config", None)
        towers = getattr(model_config, "mm_vision_tower_aux_list", None) or ()
        encoder_path = str(towers[0]).split("-interp")[0] if towers else ""
        with self._vit_mae_attention_default():
            decoder = MultimodalDecoder(
                pretrained_encoder_path=encoder_path,
                general_decoder_config=config_path,
                num_patches=256,
                drop_cls_token=True,
                decoder_path=checkpoint_path,
            )
        model_device = next(self.model.parameters()).device
        decoder = decoder.to(model_device)
        # ``MultimodalDecoder.to`` moves registered parameters and buffers,
        # but the upstream decoder keeps these normalization tensors as plain
        # attributes in some checkpoint revisions.  Move both explicitly so
        # decoding never mixes CPU statistics with CUDA activations.
        for name in ("image_mean", "image_std"):
            value = getattr(decoder, name, None)
            if value is not None and hasattr(value, "to"):
                setattr(decoder, name, value.to(model_device))
        # Decoder weights are part of the frozen RAE runtime.  Their forward
        # pass still carries gradients with respect to image embeddings, but
        # disabling parameter gradients keeps the inner-loop graph bounded to
        # the learned loop-strength scalars.
        if hasattr(decoder, "requires_grad_"):
            decoder.requires_grad_(False)
        decoder.eval()
        self.decoder = decoder
        return decoder

    @staticmethod
    @contextmanager
    def _vit_mae_attention_default():
        """Give the vendored ViT-MAE decoder config a resolved attention backend.

        The upstream decoder copies transformers' ViT-MAE and indexes its
        attention classes by ``config._attn_implementation``.  Under the
        transformers release locked here a config built from a JSON file
        leaves that value ``None`` until a ``PreTrainedModel`` resolves it,
        which the vendored copy never does, so construction fails with
        ``KeyError: None``.  While the decoder is being built, configs that
        come out with no backend get ``sdpa`` (the same kernel the model's
        other towers use); everything else is untouched.
        """

        try:
            from transformers.models.vit_mae.configuration_vit_mae import ViTMAEConfig
        except ImportError:  # pragma: no cover - transformers is a runtime dep
            yield
            return
        original = ViTMAEConfig.__init__

        def _init(self: Any, *args: Any, **kwargs: Any) -> None:
            original(self, *args, **kwargs)
            if getattr(self, "_attn_implementation", None) is None:
                self._attn_implementation = "sdpa"

        ViTMAEConfig.__init__ = _init
        try:
            yield
        finally:
            ViTMAEConfig.__init__ = original

    def _decode_tensor(self, image_embeds: Any) -> Any:
        """Decode image tokens to BCHW without quantizing away gradients."""

        import torch

        if image_embeds is None or not torch.is_tensor(image_embeds):
            return None
        if image_embeds.ndim == 1 or image_embeds.numel() == 0:
            return None
        decoder = self._load_decoder()
        values = image_embeds.unsqueeze(0) if image_embeds.ndim == 2 else image_embeds
        empty_cls = torch.zeros(
            (values.shape[0], 1, values.shape[-1]),
            device=values.device,
            dtype=values.dtype,
        )
        features = torch.cat([empty_cls, values], dim=1)
        decoded = decoder(features)
        if not torch.is_tensor(decoded):
            raise RuntimeError("Scale-RAE decoder returned a non-tensor result")
        if decoded.ndim != 4:
            raise RuntimeError(
                "Scale-RAE decoder returned an unexpected rank; expected BCHW"
            )
        # Current checkpoints return BCHW.  A few early decoder revisions
        # returned BHWC, so normalize the shape defensively before scoring.
        if decoded.shape[1] not in (1, 3, 4) and decoded.shape[-1] in (1, 3, 4):
            decoded = decoded.permute(0, 3, 1, 2)
        return decoded.float().clamp(0.0, 1.0)

    def _decode(self, image_embeds: Any) -> list[Any]:
        import torch
        from PIL import Image

        if image_embeds is None or not torch.is_tensor(image_embeds):
            return []
        if image_embeds.ndim == 1 or image_embeds.numel() == 0:
            return []
        # Load the decoder outside inference mode: parameters created inside
        # it are inference tensors, which the differentiable adaptation path
        # (``generate_image_tensor*``) could then never back-propagate through.
        self._load_decoder()
        with torch.inference_mode():
            decoded = self._decode_tensor(image_embeds)
            if decoded is None:
                return []
            decoded = decoded.permute(0, 2, 3, 1).cpu().numpy()
        return [
            Image.fromarray((sample * 255).astype("uint8")) for sample in decoded
        ]

    def _infer_with_grad(self, z: Any, x_end: Any = None, guidance_level: Any = None) -> Any:
        """Run Scale-RAE's rectified-flow sampler with autograd enabled.

        Upstream decorates ``infer`` with ``@torch.no_grad`` because its
        normal use is generation.  Lamarckian gate updates need the same
        sampler trajectory to retain a graph, so this is a deliberately small
        local equivalent that delegates all timestep arithmetic to the
        upstream ``p_sample_loop``.
        """

        import torch

        diff_head = self.model.diff_head
        if guidance_level is not None:
            diff_head.guidance_scale = guidance_level
            diff_head.use_cfg = guidance_level > 1.0
        guidance_scale = diff_head.guidance_scale
        cfg_interval = diff_head.cfg_interval
        batch = z.shape[0]
        shape = (batch, diff_head.model.in_channels, diff_head.input_size, diff_head.input_size)
        if x_end is None:
            x_end = diff_head.inference_flow.get_x_end(
                shape, device=z.device, dtype=z.dtype
            )
        if diff_head.use_cfg:
            x_end = torch.cat([x_end, x_end], dim=0)
            model_kwargs = {"y": z, "cfg_scale": guidance_scale, "cfg_interval": cfg_interval}
            sample_fn = diff_head.model.forward_with_cfg
        else:
            model_kwargs = {"y": z}
            sample_fn = diff_head.model.forward
        samples = diff_head.inference_flow.p_sample_loop(
            sample_fn,
            shape,
            x_end,
            clip_denoised=False,
            model_kwargs=model_kwargs,
            progress=False,
            device=z.device,
        )
        if diff_head.use_cfg:
            samples, _ = samples.chunk(2, dim=0)
        # Keep the same dense BCHW -> BLC projection and optional
        # denormalisation as FullSequenceRectifiedFlowProjector.infer.  The
        # full-sequence projector does not expose the legacy
        # ``split_per_token`` field used by P_to_L.
        return _flow_samples_to_latents(samples, diff_head)

    @staticmethod
    def _conditioning_from_embeddings(
        embeddings: Mapping[str, Any], prompt_count: int
    ) -> Any | None:
        """Read a cached prompt-condition tensor from an embedding mapping."""

        import torch

        value = None
        for key in ("conditionings", "prompt_conditioning", "conditioning"):
            candidate = embeddings.get(key)
            if candidate is not None:
                value = candidate
                break
        if value is None or not torch.is_tensor(value):
            return None
        if value.ndim == 1:
            value = value.unsqueeze(0)
        if value.ndim < 2 or int(value.shape[0]) != int(prompt_count):
            raise ValueError(
                "cached Scale-RAE prompt conditioning must have one row per "
                f"prompt (expected {prompt_count}, got {getattr(value, 'shape', None)})"
            )
        return value

    def _diffusion_noise_shape(self) -> tuple[int, int, int]:
        """Return ``(channels, height, width)`` for one flow terminal state."""

        model = self.model
        diff_head = getattr(model, "diff_head", None)
        diff_model = getattr(diff_head, "model", None)
        channels = getattr(diff_head, "diffusion_channels", None)
        if channels is None:
            channels = getattr(diff_model, "in_channels", None)
        size = getattr(diff_head, "input_size", None)
        if size is None:
            size = getattr(diff_model, "input_size", None)
        if channels is None or size is None:
            raise RuntimeError(
                "Scale-RAE diffusion head does not expose its latent shape"
            )
        return int(channels), int(size), int(size)

    def _generate_images_batched(
        self,
        conditionings: Any,
        images_per_prompt: int,
        *,
        max_rows_per_call: int | None,
        row_seeds: Sequence[int],
    ) -> list[list[Any]]:
        """Run batched Scale-RAE flow sampling and decoding.

        ``conditionings`` contains one Qwen-produced condition per prompt.
        The prompt-major grid is expanded to ``P * N`` rows, with an
        independently seeded ``x_end`` for every row.  Chunks are sliced only
        after those row states have been built, so changing the chunk size or
        the number of prompts cannot change which noise belongs to a sample.
        """

        import torch

        P = int(conditionings.shape[0])
        N = int(images_per_prompt)
        total = P * N
        if len(row_seeds) != total:
            raise ValueError(
                "row_seeds must contain exactly one seed per prompt/image row "
                f"(expected {total}, got {len(row_seeds)})"
            )
        if total == 0:
            return [[] for _ in range(P)]

        model = self.model
        if model is None:
            raise RuntimeError("Scale-RAE model is not loaded")
        diff_head = getattr(model, "diff_head", None)
        if diff_head is None or not hasattr(diff_head, "infer"):
            raise RuntimeError("Scale-RAE model has no diffusion-head infer method")
        device = torch.device(self.device)
        conditionings = conditionings.to(device)
        conditionings = conditionings.repeat_interleave(N, dim=0)

        channels, latent_h, latent_w = self._diffusion_noise_shape()
        inference_flow = getattr(diff_head, "inference_flow", None)
        noise_std = getattr(inference_flow, "noise_std", None)
        noise_mean = getattr(inference_flow, "noise_mean", None)
        noise_rows = [
            _seeded_noise(
                int(seed),
                (1, channels, latent_h, latent_w),
                device=device,
                dtype=conditionings.dtype,
                noise_std=noise_std,
                noise_mean=noise_mean,
            )
            for seed in row_seeds
        ]
        x_end = torch.cat(noise_rows, dim=0)

        chunk_size = total if max_rows_per_call is None else max(1, int(max_rows_per_call))
        flat_images: list[Any] = []
        n_chunks = (total + chunk_size - 1) // chunk_size
        for start in range(0, total, chunk_size):
            stop = min(start + chunk_size, total)
            chunk_z = conditionings[start:stop]
            chunk_x_end = x_end[start:stop]
            valid_rows = stop - start

            # Leaf torch.compile graphs specialize on the batch dimension.
            # Pad only a short final remainder when there was already a full
            # chunk, keeping every compiled invocation at ``chunk_size``.
            # The extra rows are discarded immediately after decoding.
            if (
                self.torch_compile
                and n_chunks > 1
                and valid_rows < chunk_size
            ):
                pad = chunk_size - valid_rows
                repeats = (pad + valid_rows - 1) // valid_rows
                chunk_z = torch.cat(
                    [chunk_z, chunk_z.repeat((repeats,) + (1,) * (chunk_z.ndim - 1))[:pad]],
                    dim=0,
                )
                chunk_x_end = torch.cat(
                    [
                        chunk_x_end,
                        chunk_x_end.repeat(
                            (repeats,) + (1,) * (chunk_x_end.ndim - 1)
                        )[:pad],
                    ],
                    dim=0,
                )

            with torch.inference_mode():
                image_embeds = diff_head.infer(
                    chunk_z,
                    x_end=chunk_x_end,
                    guidance_level=self.guidance_scale,
                )
            chunk_images = self._decode(image_embeds)
            if len(chunk_images) < valid_rows:
                raise RuntimeError(
                    "Scale-RAE decoder returned fewer images than diffusion "
                    f"rows ({len(chunk_images)} < {valid_rows})"
                )
            flat_images.extend(chunk_images[:valid_rows])

        if len(flat_images) != total:
            raise RuntimeError(
                "Scale-RAE batched generation returned an unexpected number "
                f"of images ({len(flat_images)} != {total})"
            )
        return [
            flat_images[start : start + N]
            for start in range(0, total, N)
        ]

    def _eam_noise_stats(self, x: Any) -> tuple[Any, Any]:
        """Affine noise coordinates; EAM always sees unit Gaussian noise."""
        import torch

        flow = self.model.diff_head.inference_flow
        def stat(name, default):
            value = getattr(flow, name, None)
            value = torch.as_tensor(default if value is None else value, device=x.device, dtype=x.dtype)
            if value.ndim == 1:
                value = value.view(1, -1, 1, 1)
            return value
        mean, std = stat("noise_mean", 0.0), stat("noise_std", 1.0)
        if not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError("Scale-RAE EAM needs finite positive noise_std")
        return mean, std

    def eam_sample(self, conditioning: Any, seeds: Sequence[int]) -> Any:
        """Final BCHW flow samples in standardized EAM coordinates."""
        import torch

        self.create_diffusion_pipeline()
        z = conditioning.to(self.device).clone()
        if len(seeds) != len(z) or not seeds:
            raise ValueError("one seed is required per conditioning row")
        shape = self._diffusion_noise_shape()
        noise = torch.cat([_seeded_noise(int(seed), (1, *shape), device=self.device,
                                       dtype=z.dtype) for seed in seeds])
        mean, std = self._eam_noise_stats(noise)
        head = self.model.diff_head
        cfg = self.guidance_scale > 1.0
        x = noise * std + mean
        with torch.no_grad():
            samples = head.inference_flow.p_sample_loop(
                head.model.forward_with_cfg if cfg else head.model.forward,
                (len(z), *shape), torch.cat([x, x]) if cfg else x,
                clip_denoised=False,
                model_kwargs=({"y": z, "cfg_scale": self.guidance_scale,
                               "cfg_interval": head.cfg_interval} if cfg else {"y": z}),
                progress=False, device=z.device,
            )
        if cfg:
            samples = samples.chunk(2)[0]
        return (samples - mean) / std

    def eam_decode(self, x: Any) -> Any:
        mean, std = self._eam_noise_stats(x)
        tokens = _flow_samples_to_latents(x * std + mean, self.model.diff_head)
        return self._decode_tensor(tokens).float().clamp(0, 1)

    def eam_t_grid(self, count: int) -> Any:
        import torch

        flow = self.model.diff_head.inference_flow
        grid = torch.as_tensor(flow.get_sampler_timesteps(int(count)), dtype=torch.float64)
        t = 1 - flow.get_sigmas(grid)
        return t[(t > 0) & (t < 1)]

    def eam_call_indices(self, t: Any, steps: int) -> Any:
        import torch

        if int(steps) != self.num_inference_steps:
            raise ValueError("EAM horizon differs from installed Scale-RAE flow")
        flow = self.model.diff_head.inference_flow
        nodes = flow.get_sigmas(torch.tensor(flow_call_times(flow), device=t.device, dtype=t.dtype))
        # The upstream final call repeats the initial time; assign it its own
        # low-noise interval, rather than sorting the repeated time to the front.
        boundaries = torch.cat([nodes[1:-1], nodes[-2:-1] / 2]) if len(nodes) > 1 else nodes[:0]
        return ((1 - t)[:, None] < boundaries[None, :]).sum(dim=1).long()

    def _eam_velocity(self, x: Any, t: Any, conditioning: Any, call: int | None) -> Any:
        import torch

        head = self.model.diff_head
        model = head.model
        mean, std = self._eam_noise_stats(x)
        hidden, sigma = x * std + mean, (1 - t).to(x.dtype)
        old_blocks = model.dit_blocks
        old_resolver = getattr(model, "_loop_dit_step_resolver", None)
        try:
            if call is None:
                model.dit_blocks = torch.nn.ModuleList(model._loop_dit_base_blocks)
                forward = model._loop_dit_original_forward
            else:
                step = self.executed_steps[int(call)]
                model._loop_dit_step_resolver = lambda _: step
                forward = model.forward
            z = conditioning.to(x.device).clone()
            # CFG must use the same explicitly selected blocks in both halves.
            if self.guidance_scale > 1.0:
                original = model.forward
                model.forward = forward
                try:
                    velocity = model.forward_with_cfg(torch.cat([hidden, hidden]),
                        torch.cat([sigma, sigma]), y=z, cfg_scale=self.guidance_scale,
                        cfg_interval=head.cfg_interval).chunk(2)[0]
                finally:
                    model.forward = original
            else:
                velocity = forward(hidden, t=sigma, y=z)
            return velocity.float() / std
        finally:
            model.dit_blocks = old_blocks
            model._loop_dit_step_resolver = old_resolver

    def eam_velocity(self, x: Any, t: Any, call: int, conditioning: Any) -> Any:
        return self._eam_velocity(x, t, conditioning, call)

    def eam_base_velocity(self, x: Any, t: Any, conditioning: Any) -> Any:
        return self._eam_velocity(x, t, conditioning, None)

    def generate_image_tensor(self, prompt: str, seed: int) -> Any:
        """Generate one differentiable BCHW image for reward adaptation."""

        import torch

        self.create_diffusion_pipeline()
        _seed_everything(seed)
        input_ids, start_id, end_id, eos_ids = self._prepare_prompt(prompt)
        model = self.model
        if model is None:
            raise RuntimeError("Scale-RAE model is not loaded")
        self._ensure_llm_on_device()
        # Calling ``generate`` would enter the upstream @no_grad wrapper.
        # ``greedy_decode`` is the same deterministic custom decoder without
        # that wrapper; its discrete token decisions do not need gradients,
        # while the generated image trajectory does.
        inputs_embeds = model.get_model().embed_tokens(input_ids)
        diff_head = model.diff_head
        original_infer = diff_head.infer
        diff_head.infer = self._infer_with_grad
        try:
            with torch.enable_grad():
                result = model.greedy_decode(
                    position_ids=None,
                    attention_mask=None,
                    inputs_embeds=inputs_embeds,
                    start_image_token_id=start_id,
                    end_image_token_id=end_id,
                    eos_token_id=eos_ids,
                    do_sample=True,
                    temperature=0.0,
                    use_cache=True,
                    max_new_tokens=self.max_new_tokens,
                    output_image=True,
                    guidance_level=self.guidance_scale,
                )
                if not isinstance(result, (tuple, list)) or len(result) < 2:
                    raise RuntimeError(
                        "Scale-RAE greedy_decode returned no image embedding"
                    )
                image = self._decode_tensor(result[1])
        finally:
            diff_head.infer = original_infer
        if image is None or not torch.isfinite(image).all():
            raise RuntimeError("Scale-RAE generated no finite differentiable image")
        return image

    def generate_image_tensor_batch(self, conditionings: Any, seeds: Sequence[int]) -> Any:
        """Differentiable BCHW images from cached Qwen conditioning.

        This is the inner-loop counterpart of :meth:`_generate_images_batched`:
        the same per-row seeded terminal noise and the same rectified-flow
        sampler, but with autograd retained through the trajectory and the
        frozen decoder.  Skipping the autoregressive Qwen pass per update
        (its output is prompt-only and already cached) is what makes several
        reward updates per candidate affordable.
        """

        import torch

        self.create_diffusion_pipeline()
        model = self.model
        if model is None:
            raise RuntimeError("Scale-RAE model is not loaded")
        diff_head = getattr(model, "diff_head", None)
        if diff_head is None:
            raise RuntimeError("Scale-RAE model has no diffusion head")
        if not torch.is_tensor(conditionings) or conditionings.ndim < 2:
            raise ValueError("conditionings must be a [B, ...] tensor")
        if int(conditionings.shape[0]) != len(seeds):
            raise ValueError("one seed is required per conditioning row")
        device = torch.device(self.device)
        # The cached conditioning was captured under ``torch.inference_mode``;
        # such tensors cannot take part in autograd, so take an ordinary copy.
        z = conditionings.to(device).clone()
        channels, latent_h, latent_w = self._diffusion_noise_shape()
        inference_flow = getattr(diff_head, "inference_flow", None)
        x_end = torch.cat(
            [
                _seeded_noise(
                    int(seed),
                    (1, channels, latent_h, latent_w),
                    device=device,
                    dtype=z.dtype,
                    noise_std=getattr(inference_flow, "noise_std", None),
                    noise_mean=getattr(inference_flow, "noise_mean", None),
                )
                for seed in seeds
            ],
            dim=0,
        )
        with torch.enable_grad():
            latents = self._infer_with_grad(
                z, x_end=x_end, guidance_level=self.guidance_scale
            )
            image = self._decode_tensor(latents)
        if image is None or not torch.isfinite(image).all():
            raise RuntimeError("Scale-RAE generated no finite differentiable image")
        return image

    def generate_image_tensors(
        self,
        prompts: Sequence[str],
        seeds: Sequence[int],
    ) -> list[Any]:
        if len(prompts) != len(seeds):
            raise ValueError("prompts and seeds must have the same length")
        return [self.generate_image_tensor(prompt, int(seed)) for prompt, seed in zip(prompts, seeds)]

    def _generate_one(self, prompt: str, seed: int) -> Any:
        import torch

        _seed_everything(seed)
        input_ids, start_id, end_id, eos_ids = self._prepare_prompt(prompt)
        self._ensure_llm_on_device()
        with torch.inference_mode():
            result = self.model.generate(
                input_ids,
                images=None,
                output_image=True,
                do_sample=True,
                temperature=0.0,
                use_customize_greedy=True,
                top_p=None,
                num_beams=1,
                max_new_tokens=self.max_new_tokens,
                use_cache=True,
                start_image_token_id=start_id,
                end_image_token_id=end_id,
                eos_token_id=eos_ids,
                guidance_level=self.guidance_scale,
            )
        if not isinstance(result, (tuple, list)) or len(result) < 2:
            raise RuntimeError(
                "Scale-RAE model.generate returned an unexpected result; "
                "expected (output_ids, image_embeds, ...)"
            )
        images = self._decode(result[1])
        if not images:
            raise RuntimeError("Scale-RAE generated no decodable image embedding")
        return images[0]

    def generate_images(
        self,
        embeddings: Mapping[str, Any],
        *,
        images_per_prompt: int = 1,
        height: int = 224,
        width: int = 224,
        batch_images_per_prompt: bool = True,
        max_rows_per_call: int | None = None,
        row_seeds: Sequence[int] | None = None,
    ) -> list[list[Any]]:
        del height, width
        self.create_diffusion_pipeline()
        prompts = tuple(embeddings.get("prompts", ()))
        n = int(images_per_prompt)
        if n < 1:
            raise ValueError("images_per_prompt must be positive")
        expected = len(prompts) * n
        if row_seeds is None:
            row_seeds = tuple(range(expected))
        if len(row_seeds) != expected:
            raise ValueError(
                f"expected {expected} row seeds for {len(prompts)} prompts x {n}; "
                f"got {len(row_seeds)}"
            )

        if row_seeds is not None and not batch_images_per_prompt:
            raise ValueError("row_seeds requires batch_images_per_prompt=True")

        conditionings = self._conditioning_from_embeddings(
            embeddings, len(prompts)
        )
        if batch_images_per_prompt and conditionings is not None:
            # ``batch_size`` is the evaluator's memory ceiling.  Direct
            # callers can override it with max_rows_per_call; leaving both
            # unset means one call for the complete prompt/image grid.
            if max_rows_per_call is None:
                max_rows_per_call = getattr(self.config, "batch_size", None)
            return self._generate_images_batched(
                conditionings,
                n,
                max_rows_per_call=max_rows_per_call,
                row_seeds=tuple(int(seed) for seed in row_seeds),
            )

        # Unsupported causal checkpoints retain the original exact path.  It
        # still honors explicit row seeds, but cannot share the Qwen
        # sequence-level conditioning safely yet.
        output: list[list[Any]] = []
        cursor = 0
        for prompt in prompts:
            rows = []
            for _ in range(n):
                rows.append(self._generate_one(prompt, int(row_seeds[cursor])))
                cursor += 1
            output.append(rows)
        return output

    def provenance(self) -> dict[str, Any]:
        return {
            "backend": "scale_rae",
            "model_path": self.model_path,
            "decoder_repo": self.decoder_repo,
            "num_blocks": DEFAULT_NUM_BLOCKS,
            "sampling": "rectified_flow_euler_upstream",
            "configured_flow_points": self.configured_flow_points,
            "actual_denoising_calls": self.actual_denoising_calls,
            "sampler_schedule": self.sampler_schedule,
            "step_dispatch": self.step_dispatch,
            "executed_genome_steps": list(self.executed_steps),
            "executed_block_calls": (
                self.executed_block_calls() if self.executed_steps else None
            ),
            "upstream_dependency": "ZitengWangNYU/Scale-RAE",
            # What the model was actually asked, which is not the prompt the
            # scorer sees.  Recorded so a frontier cannot be compared against
            # one generated under different phrasing.
            "prompt_template": self.prompt_template,
            "torch_compile": self.torch_compile,
            "torch_compile_mode": self.torch_compile_mode if self.torch_compile else None,
            "matmul_precision": self.matmul_precision,
            "compute_kind": "estimated_block_traversals",
            "compute_note": (
                "Scale-RAE is not a Diffusers transformer; this adapter records "
                "exact LightningDiT block calls and leaves TMAC accounting unavailable. "
                "The upstream p_sample_loop performs len(used_timesteps)-1 "
                "denoiser calls, so configured flow points and actual calls are "
                "reported separately."
            ),
        }


__all__ = [
    "DEFAULT_DECODER_REPO",
    "DEFAULT_GUIDANCE_SCALE",
    "DEFAULT_MODEL_WEIGHTS",
    "DEFAULT_MODEL_WEIGHTS_9_8B",
    "DEFAULT_NUM_BLOCKS",
    "DEFAULT_NUM_STEPS",
    "RaeImageGenerator",
    "RaeLoopSchedule",
    "build_config",
    "compile_schedule",
]
