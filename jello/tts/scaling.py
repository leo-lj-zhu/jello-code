"""Model-independent test-time scaling for diffusion and flow models.

This module contains the orchestration shared by the loop-DiT experiment's
seed-search baselines.  It deliberately does not import torch, diffusers, or
PIL.  A model family only needs to provide a small :class:`SamplerAdapter`
implementation:

* ``init_state`` creates a denoising state from a prompt and an explicit seed;
* ``denoise_step`` advances one state and returns the next state together with
  a predicted-clean sample (the ``x_0`` estimate already available to most
  diffusion schedulers);
* ``decode`` turns either a predicted-clean sample or a final state into a
  scoreable image; and
* ``score`` returns the black-box reward for one prompt/image pair.

The optional ``denoise_batch`` method lets a concrete adapter run active
particles in one model batch.  The accounting remains exact because the
orchestrator counts rows, not Python calls: one active particle contributes
one denoiser row at every denoising step.

``best_of_n`` fully denoises a fixed seed pool and chooses the highest-reward
final image independently for every prompt.  ``progressive_seed_pruning``
(PSP) starts with a larger pool, scores predicted-clean images at configured
boundaries, and removes the lowest-scoring particles before continuing.  The
default schedule is the paper's matched-compute ``2N -> N -> N/2`` schedule
with pruning at 25% and 50% of the denoising trajectory.

The public functions accept arbitrary prompt and state objects.  Model-specific
adapters can therefore wrap PixArt, Flux, SDXL, a CPU fake, or another sampler
without changing these algorithms.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
import math
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, runtime_checkable

if TYPE_CHECKING:
    from jello.tts.fks import TransitionConfig


PromptT = TypeVar("PromptT")
StateT = TypeVar("StateT")
ImageT = TypeVar("ImageT")


def _positive_int(name: str, value: object) -> int:
    """Validate a strictly positive integer without accepting ``bool``."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _nonnegative_int(name: str, value: object) -> int:
    """Validate a non-negative integer without accepting ``bool``."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _finite_score(value: object) -> float:
    """Normalize a reward and fail closed on NaN/inf values."""

    if isinstance(value, bool):
        raise ValueError(f"score must be a finite number, got {value!r}")
    try:
        score = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"score must be a finite number, got {value!r}") from exc
    if not math.isfinite(score):
        raise ValueError(f"score must be a finite number, got {value!r}")
    return score


@dataclass(frozen=True, slots=True)
class DenoiseStep:
    """Result of one adapter denoising step.

    ``next_state`` is the state consumed by the next step.  ``predicted_clean``
    is a scoreable estimate of the final clean sample associated with the
    current model output.  Keeping both values explicit avoids coupling PSP to
    any scheduler's state representation.
    """

    next_state: Any
    predicted_clean: Any
    timestep: Any = None


@runtime_checkable
class SamplerAdapter(Protocol[PromptT, StateT, ImageT]):
    """Protocol implemented by one diffusion/flow model family.

    The protocol is intentionally row-oriented.  ``denoise_step`` may be
    called once per active particle, while adapters that support batching can
    additionally expose ``denoise_batch`` with the same keyword arguments and
    one :class:`DenoiseStep` result per input state.
    """

    def init_state(self, prompt: PromptT, seed: int, *, num_steps: int) -> StateT:
        """Create the initial state for one prompt/seed trajectory."""

    def denoise_step(
        self,
        state: StateT,
        *,
        prompt: PromptT,
        step: int,
        num_steps: int,
    ) -> DenoiseStep:
        """Advance one trajectory by one step and expose its clean estimate."""

    def decode(
        self,
        sample: Any,
        *,
        prompt: PromptT,
        step: int,
        predicted_clean: bool,
    ) -> ImageT:
        """Decode an intermediate clean estimate or final state to an image."""

    def score(self, prompt: PromptT, image: ImageT) -> float:
        """Return the black-box reward for one prompt/image pair."""


@dataclass(frozen=True, slots=True)
class BestOfNConfig:
    """Configuration for a fixed-pool Best-of-N run."""

    num_steps: int
    num_candidates: int
    start_seed: int = 0
    seed_step: int = 1

    def __post_init__(self) -> None:
        _positive_int("num_steps", self.num_steps)
        _positive_int("num_candidates", self.num_candidates)
        _validate_seed_fields(self.start_seed, self.seed_step)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PSPSchedule:
    """A progressive particle-count schedule.

    ``initial_particles`` are initialized before step zero.  At each
    ``prune_after_steps[i]`` boundary (a one-based count of completed steps),
    the active set is scored and reduced to ``keep_particles[i]``.  Boundaries
    must be strictly increasing and strictly before the final step; final
    images are always decoded and scored after the last denoising step.
    """

    initial_particles: int
    prune_after_steps: tuple[int, ...]
    keep_particles: tuple[int, ...]

    def __post_init__(self) -> None:
        _positive_int("initial_particles", self.initial_particles)
        boundaries = tuple(self.prune_after_steps)
        keeps = tuple(self.keep_particles)
        if len(boundaries) != len(keeps):
            raise ValueError(
                "prune_after_steps and keep_particles must have the same length"
            )
        previous = 0
        for boundary in boundaries:
            _positive_int("prune_after_steps entry", boundary)
            if boundary <= previous:
                raise ValueError("prune_after_steps must be strictly increasing")
            previous = boundary
        current = self.initial_particles
        for keep in keeps:
            _positive_int("keep_particles entry", keep)
            if keep > current:
                raise ValueError(
                    "keep_particles cannot increase the active particle count: "
                    f"{keep} > {current}"
                )
            current = keep

    @classmethod
    def default(cls, num_steps: int, num_candidates: int) -> "PSPSchedule":
        """Return the paper's matched-compute ``2N -> N -> N/2`` schedule.

        Integer step counts are rounded down to the nearest available
        boundary, with safeguards for short trajectories.  The resulting
        accounting is always the actual row count; it is not silently rounded
        to the target multiplier.
        """

        steps = _positive_int("num_steps", num_steps)
        candidates = _positive_int("num_candidates", num_candidates)
        if steps < 3:
            raise ValueError("PSP's two pruning boundaries require num_steps >= 3")
        first = max(1, steps // 4)
        second = max(first + 1, steps // 2)
        second = min(second, steps - 1)
        first = min(first, second - 1)
        return cls(
            initial_particles=2 * candidates,
            prune_after_steps=(first, second),
            keep_particles=(candidates, max(1, candidates // 2)),
        )

    @classmethod
    def from_best_of_n(
        cls, num_steps: int, num_candidates: int
    ) -> "PSPSchedule":
        """Alias documenting that the schedule is matched to BoN's ``N``."""

        return cls.default(num_steps, num_candidates)

    def active_particles_per_step(self, num_steps: int) -> tuple[int, ...]:
        """Return the exact active count for each zero-based denoising step."""

        steps = _positive_int("num_steps", num_steps)
        if self.prune_after_steps and self.prune_after_steps[-1] >= steps:
            raise ValueError(
                "all prune_after_steps must be strictly before num_steps; "
                f"got last boundary {self.prune_after_steps[-1]} for {steps} steps"
            )
        counts: list[int] = []
        current = self.initial_particles
        boundary_index = 0
        for completed_step in range(1, steps + 1):
            counts.append(current)
            if (
                boundary_index < len(self.prune_after_steps)
                and completed_step == self.prune_after_steps[boundary_index]
            ):
                current = self.keep_particles[boundary_index]
                boundary_index += 1
        return tuple(counts)

    def denoiser_rows(self, num_steps: int) -> int:
        """Return the exact number of active denoiser rows for one prompt."""

        return sum(self.active_particles_per_step(num_steps))

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_particles": self.initial_particles,
            "prune_after_steps": list(self.prune_after_steps),
            "keep_particles": list(self.keep_particles),
        }


@dataclass(frozen=True, slots=True)
class PSPConfig:
    """Configuration for Progressive Seed Pruning."""

    num_steps: int
    schedule: PSPSchedule
    start_seed: int = 0
    seed_step: int = 1

    def __post_init__(self) -> None:
        _positive_int("num_steps", self.num_steps)
        if not isinstance(self.schedule, PSPSchedule):
            raise TypeError("schedule must be a PSPSchedule")
        _validate_seed_fields(self.start_seed, self.seed_step)
        # Validate boundaries at configuration construction so a bad schedule
        # cannot make it into a partially evaluated run.
        self.schedule.active_particles_per_step(self.num_steps)

    @classmethod
    def matched(cls, num_steps: int, num_candidates: int, **kwargs: Any) -> "PSPConfig":
        """Construct PSP matched to a BoN ``num_candidates`` budget."""

        return cls(
            num_steps=num_steps,
            schedule=PSPSchedule.default(num_steps, num_candidates),
            **kwargs,
        )

    def to_dict(self) -> dict[str, Any]:
        output = asdict(self)
        output["schedule"] = self.schedule.to_dict()
        return output


@dataclass(frozen=True, slots=True)
class DenoiserAccounting:
    """Exact row-level compute and scoring accounting for one run."""

    num_prompts: int
    num_steps: int
    denoiser_rows: int
    rows_per_step: tuple[int, ...]
    intermediate_decodes: int
    final_decodes: int
    reward_evaluations: int

    def __post_init__(self) -> None:
        _nonnegative_int("num_prompts", self.num_prompts)
        _positive_int("num_steps", self.num_steps)
        _nonnegative_int("denoiser_rows", self.denoiser_rows)
        rows = tuple(self.rows_per_step)
        if len(rows) != self.num_steps:
            raise ValueError(
                f"rows_per_step must contain {self.num_steps} values, got {len(rows)}"
            )
        if any(_nonnegative_int("rows_per_step entry", row) != row for row in rows):
            raise ValueError("rows_per_step entries must be non-negative integers")
        if sum(rows) != self.denoiser_rows:
            raise ValueError(
                "denoiser_rows must equal sum(rows_per_step): "
                f"{self.denoiser_rows} != {sum(rows)}"
            )
        _nonnegative_int("intermediate_decodes", self.intermediate_decodes)
        _nonnegative_int("final_decodes", self.final_decodes)
        _nonnegative_int("reward_evaluations", self.reward_evaluations)

    @property
    def dense_rows(self) -> int:
        """Rows for one ordinary trajectory per prompt."""

        return self.num_prompts * self.num_steps

    @property
    def compute_multiplier(self) -> float:
        """Denoiser-row multiplier relative to one trajectory per prompt."""

        if self.dense_rows == 0:
            return 0.0
        return float(self.denoiser_rows) / float(self.dense_rows)

    @property
    def model_forward_rows(self) -> int:
        """Explicit alias used by reports that call denoiser work forwards."""

        return self.denoiser_rows

    def to_dict(self) -> dict[str, Any]:
        output = asdict(self)
        output["rows_per_step"] = list(self.rows_per_step)
        output["dense_rows"] = self.dense_rows
        output["compute_multiplier"] = self.compute_multiplier
        output["model_forward_rows"] = self.model_forward_rows
        return output


@dataclass(frozen=True, slots=True)
class IntermediateScore:
    """One predicted-clean reward observation used by PSP pruning."""

    step: int
    score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CandidateResult:
    """Final/partial evidence for one prompt/seed trajectory."""

    prompt_index: int
    candidate_index: int
    seed: int
    final_image: Any = None
    final_score: float | None = None
    intermediate_scores: tuple[IntermediateScore, ...] = ()
    status: str = "survivor"
    pruned_at_step: int | None = None

    def __post_init__(self) -> None:
        _nonnegative_int("prompt_index", self.prompt_index)
        _nonnegative_int("candidate_index", self.candidate_index)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"seed must be an integer, got {self.seed!r}")
        if self.final_score is not None:
            _finite_score(self.final_score)
        if self.status not in {"selected", "survivor", "pruned"}:
            raise ValueError(f"unknown candidate status {self.status!r}")
        if self.pruned_at_step is not None:
            _positive_int("pruned_at_step", self.pruned_at_step)
        object.__setattr__(self, "intermediate_scores", tuple(self.intermediate_scores))

    def to_dict(self, *, include_image: bool = False) -> dict[str, Any]:
        output: dict[str, Any] = {
            "prompt_index": self.prompt_index,
            "candidate_index": self.candidate_index,
            "seed": self.seed,
            "final_score": self.final_score,
            "intermediate_scores": [item.to_dict() for item in self.intermediate_scores],
            "status": self.status,
            "pruned_at_step": self.pruned_at_step,
        }
        if include_image:
            output["final_image"] = self.final_image
        return output


@dataclass(frozen=True, slots=True)
class PromptScalingResult:
    """Per-prompt results, including the independently selected candidate."""

    prompt_index: int
    selected: CandidateResult
    candidates: tuple[CandidateResult, ...]

    def __post_init__(self) -> None:
        _nonnegative_int("prompt_index", self.prompt_index)
        if self.selected.prompt_index != self.prompt_index:
            raise ValueError("selected candidate belongs to a different prompt")
        object.__setattr__(self, "candidates", tuple(self.candidates))
        if not self.candidates:
            raise ValueError("a prompt result must contain at least one candidate")
        if any(
            candidate.prompt_index != self.prompt_index
            for candidate in self.candidates
        ):
            raise ValueError("all candidates must belong to the prompt result")

    def to_dict(self, *, include_images: bool = False) -> dict[str, Any]:
        return {
            "prompt_index": self.prompt_index,
            "selected": self.selected.to_dict(include_image=include_images),
            "candidates": [
                candidate.to_dict(include_image=include_images)
                for candidate in self.candidates
            ],
        }


@dataclass(frozen=True, slots=True)
class ScalingResult:
    """Complete output of a seed-search or transition-scaling run."""

    method: str
    config: BestOfNConfig | PSPConfig | TransitionConfig
    prompts: tuple[Any, ...]
    prompt_results: tuple[PromptScalingResult, ...]
    accounting: DenoiserAccounting
    prompt_ids: tuple[Hashable, ...] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.method not in {"best_of_n", "psp", "glass", "fks", "glass_fks"}:
            raise ValueError(f"unknown scaling method {self.method!r}")
        if len(self.prompts) != self.accounting.num_prompts:
            raise ValueError("accounting.num_prompts must match prompts")
        if len(self.prompt_results) != len(self.prompts):
            raise ValueError("one PromptScalingResult is required per prompt")
        if self.prompt_ids is not None and len(self.prompt_ids) != len(self.prompts):
            raise ValueError("prompt_ids must match prompts when provided")
        object.__setattr__(self, "prompt_results", tuple(self.prompt_results))
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def selected_images(self) -> tuple[Any, ...]:
        return tuple(item.selected.final_image for item in self.prompt_results)

    @property
    def selected_scores(self) -> tuple[float, ...]:
        return tuple(
            float(item.selected.final_score)
            for item in self.prompt_results
            if item.selected.final_score is not None
        )

    @property
    def mean_selected_score(self) -> float | None:
        scores = self.selected_scores
        return None if not scores else float(sum(scores) / len(scores))

    def to_dict(self, *, include_images: bool = False) -> dict[str, Any]:
        config = self.config.to_dict()
        return {
            "method": self.method,
            "config": config,
            "prompt_count": len(self.prompts),
            "prompt_ids": None if self.prompt_ids is None else list(self.prompt_ids),
            "prompt_results": [
                item.to_dict(include_images=include_images)
                for item in self.prompt_results
            ],
            "accounting": self.accounting.to_dict(),
            "mean_selected_score": self.mean_selected_score,
            "metadata": dict(self.metadata),
        }


@dataclass(slots=True)
class _Particle:
    prompt_index: int
    candidate_index: int
    seed: int
    state: Any
    intermediate_scores: list[IntermediateScore] = field(default_factory=list)
    pruned_at_step: int | None = None


def _validate_seed_fields(start_seed: object, seed_step: object) -> None:
    if isinstance(start_seed, bool) or not isinstance(start_seed, int):
        raise ValueError(f"start_seed must be an integer, got {start_seed!r}")
    if isinstance(seed_step, bool) or not isinstance(seed_step, int) or seed_step <= 0:
        raise ValueError(f"seed_step must be a positive integer, got {seed_step!r}")


def make_seed_pool(
    num_prompts: int,
    num_candidates: int,
    *,
    start_seed: int = 0,
    seed_step: int = 1,
) -> tuple[tuple[int, ...], ...]:
    """Create deterministic, prompt-disjoint explicit seed pools.

    Seed ``j`` for prompt ``i`` is ``start_seed + (i*N + j)*seed_step``.
    This is independent of batching and is therefore safe to share across
    loop, BoN, and PSP comparisons.
    """

    prompts = _nonnegative_int("num_prompts", num_prompts)
    candidates = _positive_int("num_candidates", num_candidates)
    _validate_seed_fields(start_seed, seed_step)
    return tuple(
        tuple(
            int(start_seed) + (prompt_index * candidates + candidate_index) * int(seed_step)
            for candidate_index in range(candidates)
        )
        for prompt_index in range(prompts)
    )


def _normalize_seed_pools(
    *,
    num_prompts: int,
    num_candidates: int,
    seeds_by_prompt: Sequence[Sequence[int]] | None,
    start_seed: int,
    seed_step: int,
) -> tuple[tuple[int, ...], ...]:
    if seeds_by_prompt is None:
        return make_seed_pool(
            num_prompts,
            num_candidates,
            start_seed=start_seed,
            seed_step=seed_step,
        )
    pools = tuple(tuple(pool) for pool in seeds_by_prompt)
    if len(pools) != num_prompts:
        raise ValueError(
            f"seeds_by_prompt must contain {num_prompts} pools, got {len(pools)}"
        )
    for prompt_index, pool in enumerate(pools):
        if len(pool) != num_candidates:
            raise ValueError(
                f"seed pool {prompt_index} must contain {num_candidates} seeds, "
                f"got {len(pool)}"
            )
        normalized: list[int] = []
        for seed in pool:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError(f"seed values must be integers, got {seed!r}")
            normalized.append(int(seed))
        if len(set(normalized)) != len(normalized):
            raise ValueError(f"seed pool {prompt_index} contains duplicate seeds")
    return tuple(tuple(int(seed) for seed in pool) for pool in pools)


def _validate_adapter(adapter: Any) -> None:
    required = ("init_state", "denoise_step", "decode", "score")
    missing = [name for name in required if not callable(getattr(adapter, name, None))]
    if missing:
        raise TypeError(
            "adapter is missing required callable(s): " + ", ".join(missing)
        )


def _coerce_step(value: Any) -> DenoiseStep:
    """Accept the public dataclass and convenient mapping/2-tuple adapters."""

    if isinstance(value, DenoiseStep):
        return value
    if isinstance(value, Mapping):
        if "next_state" not in value or "predicted_clean" not in value:
            raise TypeError(
                "denoise_step mapping must contain next_state and predicted_clean"
            )
        return DenoiseStep(
            next_state=value["next_state"],
            predicted_clean=value["predicted_clean"],
            timestep=value.get("timestep"),
        )
    if isinstance(value, tuple) and len(value) == 2:
        return DenoiseStep(next_state=value[0], predicted_clean=value[1])
    raise TypeError(
        "denoise_step must return DenoiseStep, a mapping, or a (next_state, "
        "predicted_clean) tuple"
    )


def _step_particles(
    adapter: Any,
    particles: Sequence[_Particle],
    *,
    prompt: Any,
    step: int,
    num_steps: int,
) -> tuple[DenoiseStep, ...]:
    """Advance particles, using an optional adapter batch fast path."""

    states = tuple(particle.state for particle in particles)
    batch = getattr(adapter, "denoise_batch", None)
    if callable(batch):
        raw = batch(states, prompt=prompt, step=step, num_steps=num_steps)
        try:
            values = tuple(raw)
        except TypeError as exc:
            raise TypeError("denoise_batch must return one result per state") from exc
        if len(values) != len(particles):
            raise ValueError(
                f"denoise_batch returned {len(values)} results for "
                f"{len(particles)} states"
            )
        return tuple(_coerce_step(value) for value in values)
    return tuple(
        _coerce_step(
            adapter.denoise_step(
                particle.state,
                prompt=prompt,
                step=step,
                num_steps=num_steps,
            )
        )
        for particle in particles
    )


def _rank_particles(
    particles: Sequence[_Particle], scores: Mapping[int, float]
) -> list[_Particle]:
    """Sort descending by reward, then ascending seed/index deterministically."""

    return sorted(
        particles,
        key=lambda particle: (
            -float(scores[particle.candidate_index]),
            int(particle.seed),
            int(particle.candidate_index),
        ),
    )


def _candidate_result(
    particle: _Particle,
    *,
    final_image: Any = None,
    final_score: float | None = None,
    status: str = "survivor",
) -> CandidateResult:
    return CandidateResult(
        prompt_index=particle.prompt_index,
        candidate_index=particle.candidate_index,
        seed=particle.seed,
        final_image=final_image,
        final_score=final_score,
        intermediate_scores=tuple(particle.intermediate_scores),
        status=status,
        pruned_at_step=particle.pruned_at_step,
    )


def _finalize_prompt(
    adapter: Any,
    particles: Sequence[_Particle],
    *,
    prompt: Any,
    prompt_index: int,
    final_step: int,
) -> tuple[PromptScalingResult, int, int]:
    """Decode/score surviving particles and return result + operation counts."""

    if not particles:
        raise RuntimeError("cannot finalize a prompt with no active particles")
    rows: list[tuple[_Particle, Any, float]] = []
    for particle in particles:
        image = adapter.decode(
            particle.state,
            prompt=prompt,
            step=final_step,
            predicted_clean=False,
        )
        score = _finite_score(adapter.score(prompt, image))
        rows.append((particle, image, score))
    ranked = sorted(rows, key=lambda item: (-item[2], item[0].seed, item[0].candidate_index))
    selected_particle, selected_image, selected_score = ranked[0]
    selected = _candidate_result(
        selected_particle,
        final_image=selected_image,
        final_score=selected_score,
        status="selected",
    )
    candidate_results: list[CandidateResult] = []
    for particle, image, score in rows:
        candidate_results.append(
            _candidate_result(
                particle,
                final_image=image,
                final_score=score,
                status=("selected" if particle is selected_particle else "survivor"),
            )
        )
    # Canonical candidate ordering makes artifacts stable regardless of a
    # backend's batch result order.
    candidate_results.sort(key=lambda item: item.candidate_index)
    return (
        PromptScalingResult(
            prompt_index=prompt_index,
            selected=selected,
            candidates=tuple(candidate_results),
        ),
        len(rows),
        len(rows),
    )


def best_of_n(
    adapter: SamplerAdapter[Any, Any, Any],
    prompts: Sequence[Any],
    config: BestOfNConfig,
    *,
    seeds_by_prompt: Sequence[Sequence[int]] | None = None,
    prompt_ids: Sequence[Hashable] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> ScalingResult:
    """Run Best-of-N with deterministic, per-prompt final selection."""

    _validate_adapter(adapter)
    prompt_values = tuple(prompts)
    pools = _normalize_seed_pools(
        num_prompts=len(prompt_values),
        num_candidates=config.num_candidates,
        seeds_by_prompt=seeds_by_prompt,
        start_seed=config.start_seed,
        seed_step=config.seed_step,
    )
    if prompt_ids is not None:
        prompt_ids = tuple(prompt_ids)
        if len(prompt_ids) != len(prompt_values):
            raise ValueError("prompt_ids must have one entry per prompt")

    prompt_results: list[PromptScalingResult] = []
    rows_per_step = [0] * config.num_steps
    final_decodes = 0
    reward_evaluations = 0
    for prompt_index, (prompt, seed_pool) in enumerate(zip(prompt_values, pools)):
        particles = [
            _Particle(
                prompt_index=prompt_index,
                candidate_index=candidate_index,
                seed=seed,
                state=adapter.init_state(prompt, seed, num_steps=config.num_steps),
            )
            for candidate_index, seed in enumerate(seed_pool)
        ]
        for step in range(config.num_steps):
            results = _step_particles(
                adapter,
                particles,
                prompt=prompt,
                step=step,
                num_steps=config.num_steps,
            )
            rows_per_step[step] += len(particles)
            for particle, result in zip(particles, results):
                particle.state = result.next_state
        prompt_result, decoded, scored = _finalize_prompt(
            adapter,
            particles,
            prompt=prompt,
            prompt_index=prompt_index,
            final_step=config.num_steps - 1,
        )
        prompt_results.append(prompt_result)
        final_decodes += decoded
        reward_evaluations += scored

    accounting = DenoiserAccounting(
        num_prompts=len(prompt_values),
        num_steps=config.num_steps,
        denoiser_rows=sum(rows_per_step),
        rows_per_step=tuple(rows_per_step),
        intermediate_decodes=0,
        final_decodes=final_decodes,
        reward_evaluations=reward_evaluations,
    )
    return ScalingResult(
        method="best_of_n",
        config=config,
        prompts=prompt_values,
        prompt_results=tuple(prompt_results),
        accounting=accounting,
        prompt_ids=None if prompt_ids is None else tuple(prompt_ids),
        metadata=dict(metadata or {}),
    )


def progressive_seed_pruning(
    adapter: SamplerAdapter[Any, Any, Any],
    prompts: Sequence[Any],
    config: PSPConfig,
    *,
    seeds_by_prompt: Sequence[Sequence[int]] | None = None,
    prompt_ids: Sequence[Hashable] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> ScalingResult:
    """Run Progressive Seed Pruning with independent per-prompt particle sets."""

    _validate_adapter(adapter)
    prompt_values = tuple(prompts)
    schedule = config.schedule
    pools = _normalize_seed_pools(
        num_prompts=len(prompt_values),
        num_candidates=schedule.initial_particles,
        seeds_by_prompt=seeds_by_prompt,
        start_seed=config.start_seed,
        seed_step=config.seed_step,
    )
    if prompt_ids is not None:
        prompt_ids = tuple(prompt_ids)
        if len(prompt_ids) != len(prompt_values):
            raise ValueError("prompt_ids must have one entry per prompt")

    prompt_results: list[PromptScalingResult] = []
    rows_per_step = [0] * config.num_steps
    intermediate_decodes = 0
    final_decodes = 0
    reward_evaluations = 0
    boundaries = {
        boundary: index
        for index, boundary in enumerate(schedule.prune_after_steps)
    }
    for prompt_index, (prompt, seed_pool) in enumerate(zip(prompt_values, pools)):
        particles = [
            _Particle(
                prompt_index=prompt_index,
                candidate_index=candidate_index,
                seed=seed,
                state=adapter.init_state(prompt, seed, num_steps=config.num_steps),
            )
            for candidate_index, seed in enumerate(seed_pool)
        ]
        pruned: list[_Particle] = []
        for step in range(config.num_steps):
            results = _step_particles(
                adapter,
                particles,
                prompt=prompt,
                step=step,
                num_steps=config.num_steps,
            )
            rows_per_step[step] += len(particles)
            for particle, result in zip(particles, results):
                particle.state = result.next_state

            completed = step + 1
            if completed not in boundaries:
                continue
            boundary_index = boundaries[completed]
            scores: dict[int, float] = {}
            for particle, result in zip(particles, results):
                image = adapter.decode(
                    result.predicted_clean,
                    prompt=prompt,
                    step=step,
                    predicted_clean=True,
                )
                score = _finite_score(adapter.score(prompt, image))
                particle.intermediate_scores.append(
                    IntermediateScore(step=completed, score=score)
                )
                scores[particle.candidate_index] = score
            intermediate_decodes += len(particles)
            reward_evaluations += len(particles)
            keep = schedule.keep_particles[boundary_index]
            ranked = _rank_particles(particles, scores)
            survivors = ranked[:keep]
            survivor_ids = {id(particle) for particle in survivors}
            for particle in particles:
                if id(particle) not in survivor_ids:
                    particle.pruned_at_step = completed
                    pruned.append(particle)
            particles = survivors

        prompt_result, decoded, scored = _finalize_prompt(
            adapter,
            particles,
            prompt=prompt,
            prompt_index=prompt_index,
            final_step=config.num_steps - 1,
        )
        final_decodes += decoded
        reward_evaluations += scored

        # Include pruned candidates for auditability while keeping the final
        # result's selected/survivor entries scoreable.  Pruned trajectories do
        # not have a final image/reward because PSP intentionally saved that
        # compute; their intermediate evidence remains available.
        pruned_results = [_candidate_result(particle, status="pruned") for particle in pruned]
        all_candidates = tuple(
            sorted(
                (*prompt_result.candidates, *pruned_results),
                key=lambda item: item.candidate_index,
            )
        )
        prompt_results.append(
            PromptScalingResult(
                prompt_index=prompt_index,
                selected=prompt_result.selected,
                candidates=all_candidates,
            )
        )

    accounting = DenoiserAccounting(
        num_prompts=len(prompt_values),
        num_steps=config.num_steps,
        denoiser_rows=sum(rows_per_step),
        rows_per_step=tuple(rows_per_step),
        intermediate_decodes=intermediate_decodes,
        final_decodes=final_decodes,
        reward_evaluations=reward_evaluations,
    )
    return ScalingResult(
        method="psp",
        config=config,
        prompts=prompt_values,
        prompt_results=tuple(prompt_results),
        accounting=accounting,
        prompt_ids=None if prompt_ids is None else tuple(prompt_ids),
        metadata=dict(metadata or {}),
    )


# Short aliases make the two comparison methods discoverable by callers that
# prefer imperative names.
run_best_of_n = best_of_n
run_psp = progressive_seed_pruning


__all__ = [
    "BestOfNConfig",
    "CandidateResult",
    "DenoiseStep",
    "DenoiserAccounting",
    "IntermediateScore",
    "PSPConfig",
    "PSPSchedule",
    "PromptScalingResult",
    "SamplerAdapter",
    "ScalingResult",
    "best_of_n",
    "make_seed_pool",
    "progressive_seed_pruning",
    "run_best_of_n",
    "run_psp",
]
