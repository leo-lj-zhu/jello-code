"""Standalone runner/configuration layer for loop-vs-scaling comparisons.

This module deliberately does not import a diffusion implementation.  A model
family (PixArt, Flux, or another diffusion/flow model) supplies a *step-wise*
adapter and the runner supplies the experiment contract around it:

* BoN evaluates ``N`` complete trajectories and selects the final reward
  winner;
* PSP starts from a larger pool and applies a predetermined top-k schedule to
  intermediate predicted-clean-image rewards; and
* the loop method is passed through to the same adapter for a paired run.

The adapter is intentionally narrow.  It must implement
``run_method(method=..., prompt_records=..., config=..., schedule=...)`` and
return one mapping (or :class:`PromptMethodResult`) per prompt.  The mapping
must contain a final reward and may contain winner/pruning details.  Keeping
the denoising loop out of this module is important: extracting ``x0`` from a
DDIM, Euler-flow, or another solver is model/scheduler specific and belongs in
the concrete adapter.  The runner nevertheless validates and records the
compute schedule so a backend cannot silently compare mismatched budgets.

The module is CPU-safe.  It is useful for validating configs and artifact
schemas before model weights, VAE decoding, ImageReward, or CUDA are present.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


COMPARISON_VERSION = "loop_dit_scaling_comparison_v1"
SUPPORTED_METHODS = ("loop", "bon", "psp", "glass", "fks", "glass_fks")




def _as_int(name: str, value: Any, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return int(value)


def _as_float(name: str, value: Any, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    output = float(value)
    if not math.isfinite(output):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and output < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return output


@dataclass(frozen=True, slots=True)
class PromptRecord:
    """A prompt/seed pair shared by all methods in one comparison."""

    index: int
    prompt: str
    seed: int

    def __post_init__(self) -> None:
        _as_int("index", self.index, minimum=0)
        if not str(self.prompt).strip():
            raise ValueError("prompt must not be empty")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PruningSchedule:
    """A validated PSP schedule.

    ``prune_steps`` are one-based completed denoising steps.  At a prune step
    the current step's forward has already happened; the resulting survivors
    are used for subsequent steps.  Thus ``counts`` is ``initial_candidates``
    before the first prune, followed by each corresponding keep count.
    """

    total_steps: int
    initial_candidates: int
    prune_steps: tuple[int, ...]
    keep_counts: tuple[int, ...]
    target_multiplier: float

    def __post_init__(self) -> None:
        _as_int("total_steps", self.total_steps)
        _as_int("initial_candidates", self.initial_candidates)
        if len(self.prune_steps) != len(self.keep_counts):
            raise ValueError("prune_steps and keep_counts must have equal length")
        previous = 0
        current = self.initial_candidates
        for step, keep in zip(self.prune_steps, self.keep_counts):
            _as_int("prune step", step)
            _as_int("keep count", keep)
            if step <= previous or step >= self.total_steps:
                raise ValueError(
                    "prune steps must be strictly increasing and lie in "
                    f"[1, {self.total_steps - 1}]"
                )
            if keep >= current:
                raise ValueError("keep counts must strictly decrease at every prune")
            if keep > self.initial_candidates:
                raise ValueError("keep count cannot exceed initial_candidates")
            previous = step
            current = keep
        _as_float("target_multiplier", self.target_multiplier, minimum=0.0)
        if abs(self.compute_evaluations - self.target_compute) > 1e-9:
            raise ValueError(
                "PSP schedule does not match the requested compute budget: "
                f"got {self.compute_evaluations}, expected {self.target_compute}"
            )

    @property
    def counts(self) -> tuple[int, ...]:
        return (self.initial_candidates, *self.keep_counts)

    @property
    def intervals(self) -> tuple[int, ...]:
        boundaries = (0, *self.prune_steps, self.total_steps)
        return tuple(b - a for a, b in zip(boundaries, boundaries[1:]))

    @property
    def compute_evaluations(self) -> int:
        return sum(count * interval for count, interval in zip(self.counts, self.intervals))

    @property
    def target_compute(self) -> float:
        return float(self.target_multiplier) * self.total_steps

    @property
    def effective_multiplier(self) -> float:
        return self.compute_evaluations / self.total_steps

    def count_at_step(self, step: int) -> int:
        """Return the live candidate count for one one-based step."""

        step = _as_int("step", step)
        if step > self.total_steps:
            raise ValueError("step exceeds total_steps")
        for boundary, count in zip(self.prune_steps, self.counts):
            if step <= boundary:
                return count
        return self.keep_counts[-1] if self.keep_counts else self.initial_candidates

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "initial_candidates": self.initial_candidates,
            "prune_steps": list(self.prune_steps),
            "keep_counts": list(self.keep_counts),
            "counts": list(self.counts),
            "intervals": list(self.intervals),
            "compute_evaluations": self.compute_evaluations,
            "target_multiplier": self.target_multiplier,
            "effective_multiplier": self.effective_multiplier,
        }


def default_psp_schedule(
    total_steps: int, *, bon_samples: int = 4
) -> PruningSchedule:
    """Build the paper's off-the-shelf ``2N -> N -> N/2`` schedule.

    The two cut points are 25% and 50% progress.  Rounding is deterministic
    for short smoke runs; the function rejects runs too short to contain two
    distinct interior prune points.  For ``T=64, N=4`` this returns
    ``8 -> 4 -> 2`` at steps ``16, 32`` and exactly ``4T`` denoiser rows.
    """

    total_steps = _as_int("total_steps", total_steps, minimum=3)
    bon_samples = _as_int("bon_samples", bon_samples)
    keep = max(1, bon_samples // 2)
    # For N=1 there is no meaningful halving; use a one-candidate schedule
    # that still has valid strictly decreasing counts only by omitting PSP
    # pruning.  The caller can still request PSP, but it is equivalent to BoN-1.
    if bon_samples == 1:
        return PruningSchedule(
            total_steps=total_steps,
            initial_candidates=1,
            prune_steps=(),
            keep_counts=(),
            target_multiplier=1.0,
        )
    # The paper's fractional cut points are exact for the usual T=32/64
    # schedules.  For short smoke runs, round to the nearest *integer pair*
    # that still spends exactly BoN(N)'s budget.  This keeps the comparison
    # honest instead of silently reporting a 3.5x or 4.25x PSP run as 4x.
    desired = (total_steps * 0.25, total_steps * 0.50)
    pairs: list[tuple[float, int, int]] = []
    for first in range(1, total_steps - 1):
        for second in range(first + 1, total_steps):
            candidate = (
                2 * bon_samples * first
                + bon_samples * (second - first)
                + keep * (total_steps - second)
            )
            if candidate != bon_samples * total_steps:
                continue
            distance = abs(first - desired[0]) + abs(second - desired[1])
            pairs.append((distance, first, second))
    if not pairs:
        raise ValueError(
            "cannot build an exact two-prune PSP schedule for "
            f"T={total_steps}, BoN N={bon_samples}; provide an explicit "
            "comparison.psp schedule or choose a different N"
        )
    _, first, second = min(pairs)
    return PruningSchedule(
        total_steps=total_steps,
        initial_candidates=2 * bon_samples,
        prune_steps=(first, second),
        keep_counts=(bon_samples, keep),
        target_multiplier=float(bon_samples),
    )


@dataclass(frozen=True, slots=True)
class ComparisonConfig:
    """Serializable settings for one loop/BoN/PSP comparison."""

    model_name: str = "pixart_alpha"
    # Resolution and checkpoint are part of what an arm *pays for*, so they
    # live on the serialized config rather than only on the runtime settings:
    # downstream cost accounting reads ``comparison_config.json`` and would
    # otherwise mis-cost a 512^2 run against 256^2 units.
    transformer_weights: str | None = None
    height: int = 256
    width: int = 256
    denoising_steps: int = 20
    bon_samples: int = 4
    methods: tuple[str, ...] = ("loop", "bon", "psp")
    reward_name: str = "ImageReward-v1.0"
    prompts: str = "prompts/ImageRewardPrompts.txt"
    num_prompts: int = 100
    start_seed: int = 0
    seed_step: int = 1
    split: str = "heldout"
    loop_genome: Mapping[str, Any] | None = None
    scaling_backbone: str = "dense"
    learned_state: Mapping[str, Any] | None = None
    psp: PruningSchedule | None = None
    adapter: str | None = None
    output_dir: str | None = None
    transition: Mapping[str, Any] = field(default_factory=dict)
    runtime: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.scaling_backbone not in ("dense", "jello"):
            raise ValueError("scaling_backbone must be dense or jello")
        if self.scaling_backbone == "jello" and not self.loop_genome:
            raise ValueError("JELLO scaling requires loop_genome")
        _as_int("denoising_steps", self.denoising_steps)
        _as_int("height", self.height, minimum=8)
        _as_int("width", self.width, minimum=8)
        _as_int("bon_samples", self.bon_samples)
        _as_int("num_prompts", self.num_prompts)
        if isinstance(self.start_seed, bool) or not isinstance(self.start_seed, int):
            raise TypeError("start_seed must be an integer")
        if isinstance(self.seed_step, bool) or not isinstance(self.seed_step, int):
            raise TypeError("seed_step must be an integer")
        if self.seed_step == 0:
            raise ValueError("seed_step must not be zero")
        methods = tuple(str(value).lower() for value in self.methods)
        if not methods:
            raise ValueError("methods must contain at least one method")
        unknown = sorted(set(methods) - set(SUPPORTED_METHODS))
        if unknown:
            raise ValueError(f"unknown comparison methods: {', '.join(unknown)}")
        if len(set(methods)) != len(methods):
            raise ValueError("methods must not contain duplicates")
        object.__setattr__(self, "methods", methods)
        if not str(self.model_name).strip():
            raise ValueError("model_name must not be empty")
        if not str(self.reward_name).strip():
            raise ValueError("reward_name must not be empty")
        if self.psp is None and "psp" in methods:
            object.__setattr__(
                self,
                "psp",
                default_psp_schedule(self.denoising_steps, bon_samples=self.bon_samples),
            )
        if self.psp is not None and self.psp.total_steps != self.denoising_steps:
            raise ValueError("psp.total_steps must equal denoising_steps")
        if not isinstance(self.transition, Mapping) or not isinstance(self.runtime, Mapping):
            raise TypeError("transition and runtime must be mappings")
        if set(methods) & {"glass", "fks", "glass_fks"}:
            from jello.tts.fks import TransitionConfig
            TransitionConfig(**{"num_steps": self.denoising_steps, "num_particles": self.bon_samples,
                               "start_seed": self.start_seed, "seed_step": self.seed_step, **dict(self.transition)})

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "ComparisonConfig":
        """Build from a flat mapping or a top-level ``comparison`` section."""

        raw: dict[str, Any] = {}
        section = values.get("comparison")
        if isinstance(section, Mapping):
            raw.update(section)
        raw.update({key: value for key, value in values.items() if key != "comparison"})
        psp_value = raw.get("psp")
        psp: PruningSchedule | None
        if isinstance(psp_value, PruningSchedule):
            psp = psp_value
        elif isinstance(psp_value, Mapping):
            total_steps = int(psp_value.get("total_steps", raw.get("denoising_steps", cls.denoising_steps)))
            initial = int(psp_value.get("initial_candidates", 2 * int(psp_value.get("bon_samples", raw.get("bon_samples", cls.bon_samples)))))
            target = float(psp_value.get("target_multiplier", raw.get("bon_samples", cls.bon_samples)))
            psp = PruningSchedule(
                total_steps=total_steps,
                initial_candidates=initial,
                prune_steps=tuple(int(value) for value in psp_value.get("prune_steps", ())),
                keep_counts=tuple(int(value) for value in psp_value.get("keep_counts", ())),
                target_multiplier=target,
            )
        else:
            psp = None
        raw.pop("psp", None)
        if isinstance(raw.get("methods"), str):
            raw["methods"] = tuple(method.strip() for method in raw["methods"].split(",") if method.strip())
        allowed = set(cls.__dataclass_fields__) - {"psp"}
        kwargs = {key: value for key, value in raw.items() if key in allowed}
        kwargs["psp"] = psp
        return cls(**kwargs)

    def prompt_records(self) -> tuple[PromptRecord, ...]:
        """Read a simple text/JSON prompt file into paired deterministic rows."""

        path = Path(self.prompts)
        if not path.exists():
            raise FileNotFoundError(f"prompt file not found: {path}")
        if path.suffix.lower() == ".json":
            payload = json.loads(path.read_text())
            if isinstance(payload, Mapping):
                payload = payload.get("prompts", list(payload.values()))
            if not isinstance(payload, list):
                raise ValueError("JSON prompts must be a list or an object with 'prompts'")
            prompts = []
            for item in payload:
                if isinstance(item, Mapping):
                    item = item.get("prompt", item.get("caption", item.get("text", "")))
                if str(item).strip():
                    prompts.append(str(item).strip())
        else:
            prompts = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        if self.num_prompts > 0:
            prompts = prompts[: self.num_prompts]
        if not prompts:
            raise ValueError(f"no prompts found in {path}")
        return tuple(
            PromptRecord(index=index, prompt=prompt, seed=self.start_seed + index * self.seed_step)
            for index, prompt in enumerate(prompts)
        )

    def to_dict(self) -> dict[str, Any]:
        value = {
            "model_name": self.model_name,
            "transformer_weights": self.transformer_weights,
            "height": self.height,
            "width": self.width,
            "denoising_steps": self.denoising_steps,
            "bon_samples": self.bon_samples,
            "methods": list(self.methods),
            "reward_name": self.reward_name,
            "prompts": self.prompts,
            "num_prompts": self.num_prompts,
            "start_seed": self.start_seed,
            "seed_step": self.seed_step,
            "split": self.split,
            "loop_genome": self.loop_genome,
            "scaling_backbone": self.scaling_backbone,
            "learned_state": self.learned_state,
            "adapter": self.adapter,
            "output_dir": self.output_dir,
            "transition": dict(self.transition),
            "runtime": dict(self.runtime),
        }
        value["psp"] = self.psp.to_dict() if self.psp is not None else None
        return value


@dataclass(frozen=True, slots=True)
class PromptMethodResult:
    """Normalized per-prompt result written to the audit artifact."""

    prompt_index: int
    prompt: str
    seed: int
    method: str
    final_reward: float
    winner_index: int | None = None
    winner_seed: int | None = None
    candidate_count: int | None = None
    compute_evaluations: int | None = None
    pruning_trace: tuple[Mapping[str, Any], ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.method not in SUPPORTED_METHODS:
            raise ValueError(f"unknown method {self.method!r}")
        if not math.isfinite(float(self.final_reward)):
            raise ValueError("final_reward must be finite")
        if self.compute_evaluations is not None and self.compute_evaluations < 0:
            raise ValueError("compute_evaluations must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_index": self.prompt_index,
            "prompt": self.prompt,
            "seed": self.seed,
            "method": self.method,
            "final_reward": float(self.final_reward),
            "winner_index": self.winner_index,
            "winner_seed": self.winner_seed,
            "candidate_count": self.candidate_count,
            "compute_evaluations": self.compute_evaluations,
            "pruning_trace": [dict(row) for row in self.pruning_trace],
            "details": dict(self.details),
        }


@runtime_checkable
class StepwiseComparisonAdapter(Protocol):
    """Protocol implemented by a concrete model/scheduler integration.

    The adapter owns prompt encoding, initial-noise creation, denoising,
    predicted-clean-image extraction, VAE decoding, and scalar reward calls.
    It must return one result row per supplied prompt.  The ``schedule`` is
    ``None`` for looping/BoN and a :class:`PruningSchedule` for PSP.
    """

    def run_method(
        self,
        *,
        method: str,
        prompt_records: Sequence[PromptRecord],
        config: ComparisonConfig,
        schedule: PruningSchedule | None,
    ) -> Sequence[Mapping[str, Any] | PromptMethodResult]: ...


AdapterFactory = Callable[[ComparisonConfig], StepwiseComparisonAdapter]
_ADAPTER_FACTORIES: dict[str, AdapterFactory] = {}


def register_scaling_adapter(
    model_names: str | Iterable[str], factory: AdapterFactory, *, overwrite: bool = False
) -> None:
    """Register a model-family adapter factory for the standalone runner."""

    if not callable(factory):
        raise TypeError("factory must be callable")
    names = (model_names,) if isinstance(model_names, str) else tuple(model_names)
    if not names:
        raise ValueError("model_names must contain at least one name")
    for name in names:
        key = str(name).strip().lower()
        if not key:
            raise ValueError("model names must not be empty")
        if key in _ADAPTER_FACTORIES and not overwrite:
            raise ValueError(f"scaling adapter already registered for {key!r}")
        _ADAPTER_FACTORIES[key] = factory


def registered_scaling_adapters() -> tuple[str, ...]:
    return tuple(sorted(_ADAPTER_FACTORIES))


def _load_factory(spec: str) -> AdapterFactory:
    module_name, separator, attribute = str(spec).partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("adapter must be a dotted path in the form module:factory")
    module = importlib.import_module(module_name)
    factory = getattr(module, attribute)
    if not callable(factory):
        raise TypeError(f"adapter factory {spec!r} is not callable")
    return factory


def resolve_scaling_adapter(
    config: ComparisonConfig, factory: AdapterFactory | None = None
) -> StepwiseComparisonAdapter:
    """Resolve a supplied, registered, or dotted-path adapter factory."""

    selected = factory
    if selected is None and config.adapter:
        selected = _load_factory(config.adapter)
    if selected is None:
        selected = _ADAPTER_FACTORIES.get(str(config.model_name).lower())
        if (selected is not None
                and set(config.methods) & {"glass", "fks", "glass_fks"}
                and selected.__module__ == "jello.tts.scale_rae_stepwise"):
            # The legacy Scale-RAE factory only exposes scheduler-grid steps.
            selected = None
    if selected is None and set(config.methods) & {"glass", "fks", "glass_fks"}:
        from jello.tts.bridges import make_transition_adapter
        selected = make_transition_adapter
    if selected is None:
        available = ", ".join(registered_scaling_adapters()) or "none"
        raise RuntimeError(
            "No step-wise comparison adapter is configured for "
            f"model {config.model_name!r}. Register a model-family adapter with "
            "register_scaling_adapter() or set comparison.adapter to "
            "module:factory. The adapter must expose denoising-step x0 "
            f"estimates; registered adapters: {available}."
        )
    adapter = selected(config)
    # The standalone runner accepts either its batch-oriented ``run_method``
    # hook or the row-oriented SamplerAdapter protocol.  The latter is the preferred integration for
    # concrete PixArt/Flux schedulers because the shared core owns BoN/PSP
    # selection and exact per-step accounting.
    if not isinstance(adapter, StepwiseComparisonAdapter):
        required = ("initial_latents", "denoise", "decode_latents", "score_many") if set(config.methods) <= {"glass", "fks", "glass_fks"} else ("init_state", "denoise_step", "decode", "score")
        if not all(callable(getattr(adapter, name, None)) for name in required):
            raise TypeError("comparison adapter must implement run_method(...) or methods " + "/".join(required))
    return adapter


def _normalize_result(
    raw: Mapping[str, Any] | PromptMethodResult,
    *,
    method: str,
    record: PromptRecord,
    default_compute: int | None,
) -> PromptMethodResult:
    if isinstance(raw, PromptMethodResult):
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError("adapter results must be mappings or PromptMethodResult values")
    final_reward = raw.get("final_reward", raw.get("reward", raw.get("score")))
    if final_reward is None:
        raise ValueError(f"adapter result for prompt {record.index} has no final_reward")
    trace = raw.get("pruning_trace", raw.get("trace", ())) or ()
    if isinstance(trace, Mapping):
        trace = (trace,)
    return PromptMethodResult(
        prompt_index=int(raw.get("prompt_index", record.index)),
        prompt=str(raw.get("prompt", record.prompt)),
        seed=int(raw.get("seed", record.seed)),
        method=str(raw.get("method", method)).lower(),
        final_reward=float(final_reward),
        winner_index=(None if raw.get("winner_index") is None else int(raw["winner_index"])),
        winner_seed=(None if raw.get("winner_seed") is None else int(raw["winner_seed"])),
        candidate_count=(None if raw.get("candidate_count") is None else int(raw["candidate_count"])),
        compute_evaluations=(
            default_compute
            if raw.get("compute_evaluations") is None
            else int(raw["compute_evaluations"])
        ),
        pruning_trace=tuple(dict(row) for row in trace),
        details=dict(raw.get("details") or {}),
    )


def _method_schedule(
    method: str, config: ComparisonConfig
) -> tuple[PruningSchedule | None, int | None]:
    if method == "psp":
        schedule = config.psp
        if schedule is None:
            raise ValueError("PSP is enabled but no pruning schedule is configured")
        return schedule, schedule.compute_evaluations
    if method == "bon":
        return None, config.bon_samples * config.denoising_steps
    # A loop run has one trajectory; the adapter may account for extra block
    # traversals and should override this value in its result mapping.
    return None, config.denoising_steps


def _core_schedule(schedule: PruningSchedule) -> Any:
    """Translate the runner's auditable schedule to the shared core type."""

    from jello.tts.scaling import PSPSchedule

    return PSPSchedule(
        initial_particles=schedule.initial_candidates,
        prune_after_steps=schedule.prune_steps,
        keep_particles=schedule.keep_counts,
    )


def _core_result_rows(
    result: Any,
    *,
    method: str,
    records: Sequence[PromptRecord],
) -> list[dict[str, Any]]:
    """Convert a core ``ScalingResult`` into one auditable row per prompt."""

    prompt_results = tuple(result.prompt_results)
    accounting = result.accounting
    if len(prompt_results) != len(records):
        raise ValueError(
            f"core returned {len(prompt_results)} prompt results for {len(records)} prompts"
        )
    per_prompt_compute = accounting.denoiser_rows // max(1, len(records))
    if accounting.denoiser_rows % max(1, len(records)):
        # A custom adapter may use a prompt-dependent schedule.  Preserve the
        # aggregate evidence and leave the per-prompt field explicit rather
        # than assigning a misleading integer.
        per_prompt_compute = None
    rows: list[dict[str, Any]] = []
    for record, prompt_result in zip(records, prompt_results):
        selected = prompt_result.selected
        if selected.final_score is None:
            raise ValueError(f"core result has no final score for prompt {record.index}")
        trace: list[dict[str, Any]] = []
        for candidate in prompt_result.candidates:
            for observation in candidate.intermediate_scores:
                trace.append(
                    {
                        "candidate_index": candidate.candidate_index,
                        "seed": candidate.seed,
                        "step": observation.step,
                        "score": observation.score,
                        "status": candidate.status,
                        "pruned_at_step": candidate.pruned_at_step,
                    }
                )
        trace.sort(key=lambda item: (int(item["step"]), int(item["candidate_index"])))
        rows.append(
            {
                "prompt_index": record.index,
                "prompt": record.prompt,
                "seed": record.seed,
                "method": method,
                "final_reward": float(selected.final_score),
                "_selected_image": selected.final_image,
                "winner_index": selected.candidate_index,
                "winner_seed": selected.seed,
                "candidate_count": len(prompt_result.candidates),
                "compute_evaluations": per_prompt_compute,
                "pruning_trace": trace,
                "details": {
                    "candidate_statuses": [
                        {
                            "candidate_index": candidate.candidate_index,
                            "seed": candidate.seed,
                            "status": candidate.status,
                            "pruned_at_step": candidate.pruned_at_step,
                            "final_score": candidate.final_score,
                        }
                        for candidate in prompt_result.candidates
                    ],
                    "accounting": accounting.to_dict(),
                    "core_method": result.method,
                },
            }
        )
    return rows


def _run_core_method(
    adapter: Any,
    *,
    method: str,
    records: Sequence[PromptRecord],
    config: ComparisonConfig,
    schedule: PruningSchedule | None,
) -> list[dict[str, Any]]:
    """Run the shared model-independent BoN/PSP engine for a SamplerAdapter."""

    from jello.tts.scaling import (
        BestOfNConfig,
        PSPConfig,
        best_of_n,
        make_seed_pool,
        progressive_seed_pruning,
    )

    prompts = tuple(record.prompt for record in records)
    if method in {"glass", "fks", "glass_fks"}:
        from jello.tts.fks import TransitionConfig, transition_scaling
        tc = TransitionConfig(**{"num_steps": config.denoising_steps, "num_particles": config.bon_samples,
                                 "start_seed": config.start_seed, "seed_step": config.seed_step, **dict(config.transition)})
        result = transition_scaling(adapter, prompts, tc, method=method, prompt_ids=tuple(r.index for r in records))
        rows = _core_result_rows(result, method=method, records=records)
        for row, trace in zip(rows, result.metadata["traces"]):
            row["compute_evaluations"] = result.metadata["total_denoiser_rows"] // len(records)
            row["details"].update(transition_config=tc.to_dict(), transition_trace=trace,
                                  sampler_metadata={k:v for k,v in result.metadata.items() if k != "traces"})
        return rows
    if method == "bon":
        method_config = BestOfNConfig(
            num_steps=config.denoising_steps,
            num_candidates=config.bon_samples,
            start_seed=config.start_seed,
            seed_step=config.seed_step,
        )
        seed_pools = make_seed_pool(
            len(records),
            config.bon_samples,
            start_seed=config.start_seed,
            seed_step=config.seed_step,
        )
        result = best_of_n(
            adapter,
            prompts,
            method_config,
            seeds_by_prompt=seed_pools,
            prompt_ids=tuple(record.index for record in records),
            metadata={"runner": COMPARISON_VERSION, "reward_name": config.reward_name},
        )
        return _core_result_rows(result, method=method, records=records)
    if method == "psp":
        if schedule is None:
            raise ValueError("PSP requires a pruning schedule")
        method_config = PSPConfig(
            num_steps=config.denoising_steps,
            schedule=_core_schedule(schedule),
            start_seed=config.start_seed,
            seed_step=config.seed_step,
        )
        seed_pools = make_seed_pool(
            len(records),
            schedule.initial_candidates,
            start_seed=config.start_seed,
            seed_step=config.seed_step,
        )
        result = progressive_seed_pruning(
            adapter,
            prompts,
            method_config,
            seeds_by_prompt=seed_pools,
            prompt_ids=tuple(record.index for record in records),
            metadata={"runner": COMPARISON_VERSION, "reward_name": config.reward_name},
        )
        return _core_result_rows(result, method=method, records=records)
    raise ValueError(f"shared core does not implement method {method!r}")


def _run_method(
    adapter: Any,
    *,
    method: str,
    records: Sequence[PromptRecord],
    config: ComparisonConfig,
    schedule: PruningSchedule | None,
) -> Sequence[Mapping[str, Any] | PromptMethodResult]:
    """Dispatch a custom batch hook or the shared row-oriented core."""

    custom = getattr(adapter, "run_method", None)
    if callable(custom):
        return custom(
            method=method,
            prompt_records=records,
            config=config,
            schedule=schedule,
        )
    if method == "loop":
        loop_runner = getattr(adapter, "run_loop", None)
        if not callable(loop_runner):
            raise RuntimeError(
                "loop comparison requires the adapter's run_loop(...) hook or "
                "a custom run_method(...); the shared core owns only BoN and PSP"
            )
        return loop_runner(prompt_records=records, config=config)
    return _run_core_method(
        adapter,
        method=method,
        records=records,
        config=config,
        schedule=schedule,
    )


def run_comparison(
    config: ComparisonConfig | Mapping[str, Any],
    *,
    output_dir: str | Path | None = None,
    adapter: StepwiseComparisonAdapter | None = None,
    adapter_factory: AdapterFactory | None = None,
    prompt_records: Sequence[PromptRecord] | None = None,
) -> dict[str, Any]:
    """Run all configured methods and write auditable JSON/CSV artifacts.

    ``adapter``/``adapter_factory`` are intentionally explicit so a CPU test
    double can exercise the complete artifact path.  The CLI uses a dotted
    factory path; real model integrations should register their family rather
    than adding model-specific conditionals here.
    """

    if not isinstance(config, ComparisonConfig):
        config = ComparisonConfig.from_mapping(config)
    records = tuple(prompt_records) if prompt_records is not None else config.prompt_records()
    if not records:
        raise ValueError("comparison requires at least one prompt record")
    out = Path(output_dir or config.output_dir or "comparison_output")
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    manifest = {
        "comparison_version": COMPARISON_VERSION,
        "created_unix": started,
        "elapsed_s": time.time() - started,
        "config": config.to_dict(),
        "schedule": config.psp.to_dict() if config.psp is not None else None,
        "methods": list(config.methods),
        "prompt_count": len(records),
        "adapter": {
            "model_name": config.model_name,
            "factory": config.adapter,
            "stepwise_x0_required": True,
            "reward_name": config.reward_name,
            "compute_definition": (
                "denoiser row evaluations; VAE/reward overhead is recorded by adapter "
                "details and is not silently counted as model compute"
            ),
        },
        "artifacts": {
            "config": "comparison_config.json",
            "prompts": "comparison_prompts.json",
            "results": "comparison_results.json",
            "rows": "comparison_rows.jsonl",
        },
    }
    (out / "comparison_config.json").write_text(json.dumps(config.to_dict(), indent=2, sort_keys=True, default=str) + "\n")
    (out / "comparison_prompts.json").write_text(
        json.dumps([record.to_dict() for record in records], indent=2, sort_keys=True) + "\n"
    )
    (out / "comparison_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n"
    )

    resolved_adapter = adapter or resolve_scaling_adapter(config, adapter_factory)
    provenance = getattr(resolved_adapter, "provenance", None)
    if callable(provenance):
        manifest["adapter"]["provenance"] = provenance()
    methods_payload: dict[str, list[dict[str, Any]]] = {}
    all_rows: list[dict[str, Any]] = []
    for method in config.methods:
        schedule, default_compute = _method_schedule(method, config)
        raw_rows = _run_method(
            resolved_adapter,
            method=method,
            records=records,
            config=config,
            schedule=schedule,
        )
        if len(raw_rows) != len(records):
            raise ValueError(
                f"adapter returned {len(raw_rows)} rows for {len(records)} prompts "
                f"while running {method}"
            )
        for record, raw in zip(records, raw_rows):
            if isinstance(raw, dict) and callable(getattr(raw.get("_selected_image"), "save", None)):
                image_path = out / "images" / method / f"{record.index:06d}.png"
                image_path.parent.mkdir(parents=True, exist_ok=True)
                raw.pop("_selected_image").save(image_path)
                raw.setdefault("details", {})["image_path"] = str(image_path.relative_to(out))
        rows = [
            _normalize_result(raw, method=method, record=record, default_compute=default_compute)
            for raw, record in zip(raw_rows, records)
        ]
        if any(row.method != method for row in rows):
            raise ValueError(f"adapter returned a method label different from {method!r}")
        method_rows = [row.to_dict() for row in rows]
        methods_payload[method] = method_rows
        all_rows.extend(method_rows)

    result_payload = {
        "comparison_version": COMPARISON_VERSION,
        "config": config.to_dict(),
        "schedule": config.psp.to_dict() if config.psp is not None else None,
        "methods": methods_payload,
    }
    (out / "comparison_results.json").write_text(
        json.dumps(result_payload, indent=2, sort_keys=True, default=str) + "\n"
    )
    with (out / "comparison_rows.jsonl").open("w", encoding="utf-8") as handle:
        for row in all_rows:
            handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")
    manifest["elapsed_s"] = time.time() - started
    (out / "comparison_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n"
    )
    return manifest


def load_comparison_config(path: str | Path) -> ComparisonConfig:
    """Load YAML/JSON without importing the diffusion runtime."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() in {".yaml", ".yml"}:
        from jello.config import load_yaml

        values = load_yaml(path)
    else:
        values = json.loads(path.read_text())
    if not isinstance(values, Mapping):
        raise ValueError("comparison config must be a mapping")
    return ComparisonConfig.from_mapping(values)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML/JSON comparison config")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--adapter",
        default=None,
        help="Optional dotted adapter factory path, module:factory",
    )
    args = parser.parse_args(argv)
    config = load_comparison_config(args.config)
    if args.adapter:
        config = replace(
            config,
            adapter=args.adapter if args.adapter else config.adapter,
        )
    manifest = run_comparison(config, output_dir=args.output_dir)
    print(json.dumps(manifest, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":  # pragma: no cover
    main()


__all__ = [
    "COMPARISON_VERSION",
    "SUPPORTED_METHODS",
    "AdapterFactory",
    "ComparisonConfig",
    "PromptMethodResult",
    "PromptRecord",
    "PruningSchedule",
    "StepwiseComparisonAdapter",
    "default_psp_schedule",
    "load_comparison_config",
    "main",
    "register_scaling_adapter",
    "registered_scaling_adapters",
    "resolve_scaling_adapter",
    "run_comparison",
]
