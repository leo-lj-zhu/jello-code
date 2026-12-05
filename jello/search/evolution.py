"""CPU-first evolutionary search for static DiT segment-loop genomes.

The search space is intentionally small in this first experiment.  A genome is
an :class:`~jello.genome.representation.LoopGenome`: each gene is a
contiguous, inclusive block segment and an integer number of extra traversals.
The same genome is applied at every denoising step.  Genetic operators repair
their output into the representation's canonical, sorted, disjoint form, so
they cannot introduce arbitrary permutations or nested loops.

No model or accelerator is required by this module.  A model adapter only has
to implement ``evaluate(genome, context)`` and return an ``Evaluation``, a
mapping with a reward/quality value, or a numeric reward.  The evaluator can
therefore be swapped from the deterministic dummy implementation below to a
PixArt/ImageReward runner later without changing the GA.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
import inspect
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Protocol, TypeVar

from jello.genome.representation import LoopGenome, SegmentLoop, TimeSpecificLoopGenome

from jello.genome.representation import normalized_times, resample_genome


_GenomeT = TypeVar("_GenomeT", bound=LoopGenome)
Genome = LoopGenome | TimeSpecificLoopGenome


def _json_safe(value: Any) -> Any:
    """Convert common metadata values to deterministic JSON-compatible data."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    # Lamarckian adapters may return a small tensor tree (for example, scalar
    # loop gates and Adam state).  Checkpoint payloads are JSON, so preserve
    # the numeric value rather than falling through to ``Tensor.__dict__``
    # (which is both non-serializable and needlessly large).
    if hasattr(value, "detach") and callable(value.detach):
        tensor = value.detach()
        if hasattr(tensor, "cpu"):
            tensor = tensor.cpu()
        if hasattr(tensor, "tolist"):
            return _json_safe(tensor.tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, set):
        return sorted(_json_safe(item) for item in value)
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _json_safe(value.to_dict())
    if hasattr(value, "__dict__"):
        return _json_safe(vars(value))
    return repr(value)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _json_safe(value),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )


def _tupleify(value: Any) -> Any:
    """Turn JSON lists back into tuples for ``random.Random.setstate``."""

    if isinstance(value, list):
        return tuple(_tupleify(item) for item in value)
    return value


def _genome_identity(genome: Genome) -> str:
    """Return the representation's stable identity with compatibility aliases."""

    identity = getattr(genome, "identity", None)
    if callable(identity):
        identity = identity()
    if identity is not None:
        return str(identity)
    canonical = getattr(genome, "canonical_json", None)
    if callable(canonical):
        return str(canonical())
    to_dict = getattr(genome, "to_dict", None)
    if callable(to_dict):
        return _canonical_json(to_dict())
    return _canonical_json(genome)


def _genome_to_dict(genome: Genome) -> dict[str, Any]:
    to_dict = getattr(genome, "to_dict", None)
    if callable(to_dict):
        value = to_dict()
        if not isinstance(value, Mapping):
            raise TypeError("LoopGenome.to_dict() must return a mapping")
        return dict(_json_safe(value))
    loops = []
    for loop in _loops(genome):
        loops.append(
            {
                "start": int(loop.start),
                "end": int(loop.end),
                "extra_repeats": int(loop.extra_repeats),
            }
        )
    return {"num_blocks": int(genome.num_blocks), "loops": loops}


def _genome_from_dict(value: Mapping[str, Any]) -> Genome:
    if (
        value.get("time_specific") is True
        or "step_genomes" in value
        or "genomes" in value
        or "schedules" in value
        or "repeats" in value
    ):
        return TimeSpecificLoopGenome.from_dict(value)
    constructor = getattr(LoopGenome, "from_dict", None)
    if callable(constructor):
        return constructor(value)
    return LoopGenome(
        num_blocks=int(value["num_blocks"]),
        loops=tuple(
            SegmentLoop(
                int(item["start"]),
                int(item["end"]),
                int(item.get("extra_repeats", 1)),
            )
            for item in value.get("loops", ())
        ),
    )


def _loops(genome: LoopGenome) -> tuple[SegmentLoop, ...]:
    return tuple(getattr(genome, "loops", getattr(genome, "segments", ())))


def _step_genomes(genome: Genome, num_steps: int | None = None) -> tuple[LoopGenome, ...]:
    """Return the static schedule at each requested timestep.

    Static genomes are intentionally repeated here rather than converted at
    construction time.  That keeps old evaluator/adaptor callers working
    while allowing the search to lift its population into the time-specific
    representation at one well-defined boundary.
    """

    if isinstance(genome, TimeSpecificLoopGenome):
        if num_steps is None:
            return genome.step_genomes
        if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 0:
            raise ValueError("num_steps must be a non-negative integer")
        if num_steps > genome.num_steps:
            raise ValueError(
                f"cannot use {num_steps} steps from a {genome.num_steps}-step genome"
            )
        return genome.step_genomes[:num_steps]
    if num_steps is None:
        return (genome,)
    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 0:
        raise ValueError("num_steps must be a non-negative integer")
    return (genome,) * num_steps


def _as_time_specific(genome: Genome, config: "SearchConfig") -> Genome:
    """Lift a static candidate into the configured timestep search space."""

    if not config.time_specific:
        return genome
    if isinstance(genome, TimeSpecificLoopGenome):
        if config.evolve_num_steps:
            # A supplied time-specific genome keeps its own K, but it still
            # has to land inside the searched range.
            return _clamp_num_steps(genome, config)
        return genome
    return TimeSpecificLoopGenome(
        genome,
        num_steps=_default_num_steps(config),
        num_blocks=config.num_blocks,
    )


def _default_num_steps(config: "SearchConfig") -> int:
    """Return K for a genome that does not carry one of its own."""

    if not config.evolve_num_steps:
        return config.denoising_steps
    seed = (
        config.denoising_steps if config.seed_num_steps is None else config.seed_num_steps
    )
    return max(config.min_num_steps, min(config.max_num_steps, int(seed)))


def _genome_num_steps(genome: Genome, config: "SearchConfig") -> int:
    """Return the step count that actually applies to ``genome``.

    Under variable-K search the genome is authoritative; ``denoising_steps``
    is only a default for candidates that do not carry a K yet.
    """

    if isinstance(genome, TimeSpecificLoopGenome):
        return int(genome.num_steps)
    return _default_num_steps(config)


def _clamp_num_steps(
    genome: TimeSpecificLoopGenome, config: "SearchConfig"
) -> TimeSpecificLoopGenome:
    """Resample ``genome`` into ``[min_num_steps, max_num_steps]``."""

    target = max(config.min_num_steps, min(config.max_num_steps, genome.num_steps))
    if target == genome.num_steps:
        return genome
    return resample_genome(genome, target)


def _make_genome(num_blocks: int, loops: Iterable[SegmentLoop]) -> LoopGenome:
    """Construct a canonical representation genome."""

    # LoopGenome canonicalizes no-op alleles and validates ordering itself.
    return LoopGenome(num_blocks=int(num_blocks), loops=tuple(loops))


def _make_time_genome(
    step_genomes: Iterable[LoopGenome],
    config: "SearchConfig",
    *,
    num_steps: int | None = None,
) -> TimeSpecificLoopGenome:
    """Build a time-specific genome, defaulting K to the configured value.

    ``num_steps`` is explicit on the variable-K paths so an operator can
    return a child whose K differs from ``config.denoising_steps``.
    """

    schedules = tuple(step_genomes)
    if num_steps is None:
        num_steps = len(schedules) if config.evolve_num_steps else config.denoising_steps
    return TimeSpecificLoopGenome(
        schedules,
        num_steps=int(num_steps),
        num_blocks=config.num_blocks,
    )


def _num_block_calls(genome: Genome, num_steps: int = 1) -> int:
    """Compute exact block calls without relying on model-specific code."""

    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 0:
        raise ValueError("num_steps must be a non-negative integer")
    block_calls = getattr(genome, "block_calls", None)
    if callable(block_calls):
        value = block_calls(num_steps)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return int(value)
    compute_cost = getattr(genome, "compute_cost", None)
    if callable(compute_cost):
        value = compute_cost(num_steps)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return int(value)
    per_step = getattr(genome, "num_block_calls", None)
    if callable(per_step):
        per_step = per_step()
    if per_step is None:
        per_step = int(genome.num_blocks) + sum(
            int(loop.end - loop.start + 1) * int(loop.extra_repeats)
            for loop in _loops(genome)
        )
    return int(per_step) * num_steps


def _genome_diagnostics(genome: Genome, num_steps: int | None = None) -> dict[str, Any]:
    """Return the per-genome record fields the variable-K analysis needs.

    Recorded for every evaluated genome so a finished run can be analysed
    without re-deriving anything from the raw chromosome: the step count K,
    how many loop operations exist and where, and how the block-call budget
    splits between the unavoidable base pass and the extra loop traversals.
    """

    if isinstance(genome, TimeSpecificLoopGenome):
        steps = int(genome.num_steps)
        schedules = genome.step_genomes
    else:
        steps = 1 if num_steps is None else max(1, int(num_steps))
        schedules = (genome,) * steps
    operations = [
        [
            {
                "start": int(loop.start),
                "end": int(loop.end),
                "extra_repeats": int(loop.extra_repeats),
            }
            for loop in _loops(schedule)
        ]
        for schedule in schedules
    ]
    base_compute = int(genome.num_blocks) * steps
    total_compute = sum(int(schedule.num_block_calls) for schedule in schedules)
    loop_compute = total_compute - base_compute
    return {
        "num_steps": steps,
        "loop_count": sum(len(row) for row in operations),
        "loops_per_step": [len(row) for row in operations],
        "loop_operations_per_step": operations,
        "base_compute": base_compute,
        "loop_compute": loop_compute,
        "total_compute": total_compute,
        "loop_compute_fraction": (
            0.0 if total_compute <= 0 else loop_compute / total_compute
        ),
    }


def _loop_density_profile(
    genomes: Sequence[Genome], bins: int
) -> list[dict[str, float]]:
    """Mean extra block calls per step as a function of normalized time.

    Genomes with different K live on different time grids, so each step is
    placed at its normalized time tau = i/(K-1) and binned onto one shared
    grid.  That makes "where in diffusion time does the search put its
    loops?" answerable across a variable-K population.
    """

    bins = max(1, int(bins))
    totals = [0.0] * bins
    counts = [0] * bins
    for genome in genomes:
        if isinstance(genome, TimeSpecificLoopGenome):
            steps = genome.step_genomes
        else:
            steps = (genome,)
        times = normalized_times(len(steps))
        for tau, schedule in zip(times, steps):
            index = min(bins - 1, int(tau * bins))
            totals[index] += float(
                schedule.num_block_calls - schedule.num_blocks
            )
            counts[index] += 1
    profile: list[dict[str, float]] = []
    for index in range(bins):
        profile.append(
            {
                "bin": index,
                "time_low": index / bins,
                "time_high": (index + 1) / bins,
                "steps": counts[index],
                "mean_loop_block_calls": (
                    0.0 if not counts[index] else totals[index] / counts[index]
                ),
            }
        )
    return profile


def _summarize(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    ordered = sorted(float(item) for item in values)
    return {
        "min": ordered[0],
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
        "median": ordered[len(ordered) // 2],
    }


def _validate_genome(
    genome: LoopGenome,
    config: "SearchConfig",
    *,
    num_steps: int | None = None,
) -> None:
    """Validate the current search-space constraints and compute budget."""

    if not isinstance(genome, (LoopGenome, TimeSpecificLoopGenome)):
        raise TypeError(
            f"expected LoopGenome or TimeSpecificLoopGenome, got {type(genome).__name__}"
        )
    if genome.num_blocks != config.num_blocks:
        raise ValueError(
            f"genome has num_blocks={genome.num_blocks}, expected "
            f"{config.num_blocks}"
        )
    schedules = _step_genomes(genome)
    if isinstance(genome, TimeSpecificLoopGenome):
        if config.evolve_num_steps:
            # K is part of the genome; only the searched range constrains it.
            if not config.min_num_steps <= genome.num_steps <= config.max_num_steps:
                raise ValueError(
                    f"genome has num_steps={genome.num_steps}, outside the "
                    f"searched range [{config.min_num_steps}, {config.max_num_steps}]"
                )
        elif genome.num_steps != config.denoising_steps:
            raise ValueError(
                f"genome has num_steps={genome.num_steps}, expected "
                f"{config.denoising_steps}"
            )
    if not schedules:
        raise ValueError("genome has no denoising steps; an empty program is not a model")
    for schedule in schedules:
        loops = _loops(schedule)
        # A candidate must execute the full transformer at every step.  The
        # loop genome can only add traversals, so this is a hard invariant
        # rather than a search preference: the loop-learning population
        # collapse (242/256 survivors with zero DiT blocks in an earlier
        # search) must not be
        # representable here.
        step_calls = getattr(schedule, "num_block_calls", None)
        if step_calls is not None and int(step_calls) < int(config.num_blocks):
            raise ValueError(
                f"genome executes {step_calls} block calls in a step; every step "
                f"must run all {config.num_blocks} blocks at least once"
            )
        if len(loops) > config.max_loops:
            raise ValueError(
                f"genome has {len(loops)} loops; max is {config.max_loops}"
            )
        previous: SegmentLoop | None = None
        for loop in loops:
            if loop.start < 0 or loop.end >= config.num_blocks:
                raise ValueError(f"loop {loop} is outside the block range")
            if loop.end < loop.start:
                raise ValueError(f"loop {loop} has a reversed segment")
            if loop.extra_repeats < 0 or loop.extra_repeats > config.max_traversals:
                raise ValueError(
                    f"loop {loop} exceeds max extra traversals="
                    f"{config.max_traversals}"
                )
            if previous is not None and loop.start <= previous.end:
                raise ValueError(f"loops overlap or nest: {previous} and {loop}")
            previous = loop
    if num_steps is not None:
        steps = num_steps
    elif config.evolve_num_steps:
        steps = _genome_num_steps(genome, config)
    else:
        steps = config.denoising_steps
    if isinstance(genome, TimeSpecificLoopGenome):
        # The time-specific chromosome has one budgeted locus per step.  Both
        # the per-step cap and aggregate cap matter when both are configured.
        per_step_cap = config.max_block_calls_per_step_for(
            genome.num_steps if config.evolve_num_steps else config.denoising_steps
        )
        if any(value > per_step_cap for value in genome.num_block_calls_per_step):
            raise ValueError("time-specific genome exceeds per-step block-call budget")
    if config.evolve_num_steps:
        # One absolute ceiling for every K, so a heavily-looped high-K mutant
        # cannot buy itself a bigger budget simply by adding steps.
        max_total = config.global_max_total_block_calls
    elif num_steps is None or steps == config.denoising_steps:
        max_total = config.effective_max_total_block_calls
    elif config.max_extra_block_calls_per_step is not None:
        max_total = config.max_total_block_calls_for(steps)
    else:
        max_total = config.effective_max_block_calls_per_step * steps
    calls = _num_block_calls(genome, steps)
    if calls > max_total:
        raise ValueError(
            f"genome requires {calls} block calls, budget is {max_total}"
        )


@dataclass
class SearchConfig:
    """Configuration for a seeded, resumable multi-objective GA.

    ``max_traversals`` is the maximum number of *additional* traversals for a
    segment, matching ``SegmentLoop.extra_repeats``.  With no explicit cap,
    the default compute cap is the larger of the candidate and reference
    no-loop costs, so the identity genome remains feasible.  The effective cap
    is the intersection of any explicit total and per-step caps, which keeps
    repair and validation on the same budget when both are set.
    """

    population_size: int = 24
    generations: int = 20
    mutation_rate: float = 0.8
    crossover_rate: float = 0.8
    # Standard NSGA-II survival already preserves the best Pareto-ranked
    # candidates.  An additional reward-only elite pool can crowd out the
    # compute-efficient side of the frontier, so explicit elites are opt-in.
    elite_size: int = 0
    # Survivor and parent ranking only: a candidate that costs at most this
    # much MORE compute (same unit as ``Evaluation.compute``) but scores a
    # higher reward still dominates.  Near-identical programs (one extra
    # span-1 call) then stop filling the first front on seed noise.  Zero is
    # plain Pareto dominance; reported fronts always use plain dominance.
    selection_compute_epsilon: float = 0.0
    tournament_size: int = 3
    num_blocks: int = 28
    denoising_steps: int = 20
    baseline_steps: int = 50
    max_loops: int = 3
    max_traversals: int = 3
    max_extra_repeats: int | None = None
    max_block_calls_per_step: int | None = None
    # Time-specific search only: a K-independent limit on the EXTRA (looped)
    # block calls any single step may carry.  Unset, each step's allowance
    # is its even share of the total cap (``total // K``), which forbids
    # spending heavily on a few early steps at large K.  Set, a step may use
    # up to ``num_blocks + max_extra_block_calls_per_step`` calls and only
    # the total cap rations spending across steps (repair prunes latest
    # steps first).  Its job is to stop arbitrarily long loops, not to
    # ration the budget.
    max_extra_block_calls_per_step: int | None = None
    max_total_block_calls: int | None = None
    max_compute: int | None = None
    compute_cap: int | None = None
    evaluation_budget: int | None = None
    seed: int = 0
    batch_size: int = 100
    cfg_rows: int = 200
    checkpoint_path: str | Path | None = None
    checkpoint_every: int = 1
    cache_scope: str = "fitness"
    evaluate_baseline: bool = True
    # Time-specific search is the default experiment: each denoising step has
    # its own LoopGenome and the resulting chromosome is flattened in C order
    # for crossover.  ``False`` preserves the original static search exactly.
    time_specific: bool = True
    # Optional contiguous stage ranges for architectures whose blocks do not
    # all share one forward contract (for example Flux 2's double/single
    # streams).  Repair splits a candidate that crosses a boundary into
    # stage-local segments before validation, so the GA never emits a schedule
    # that the model adapter cannot install.
    stage_ranges: tuple[tuple[int, int], ...] | None = None
    # --- variable-K search (opt-in) -------------------------------------
    # When ``evolve_num_steps`` is False every field below is inert and the
    # search behaves exactly as the fixed-K GA always has.  When it is True
    # the number of denoising steps K becomes part of the genome: crossover
    # inherits one parent's K, mutation nudges it, and ``denoising_steps``
    # degrades to a mere default/seed value rather than a global invariant.
    evolve_num_steps: bool = False
    min_num_steps: int = 1
    max_num_steps: int = 50
    # p_K: probability that a child receives a structural K mutation *after*
    # its loop mutations have been applied.
    num_steps_mutation_rate: float = 0.2
    # DeltaK proposal distribution.  Small steps dominate so the population
    # walks the K axis rather than teleporting along it.
    num_steps_delta_weights: Mapping[int, float] | None = None
    # Rare uniform re-draw of K.  Off by default; plumbed for later use.
    num_steps_random_reset_rate: float = 0.0
    # K used when lifting a static seed/initial genome into the time-specific
    # space under variable-K search.  ``None`` means ``denoising_steps``.
    seed_num_steps: int | None = None
    # Number of resampled+mutated variants generated per supplied seed genome
    # during initialization (the "6 of 72 from my best K=4 schedule" hook).
    seed_variants: int = 0
    # The global compute ceiling under variable K is the no-loop cost of a
    # vanilla schedule of this many steps.  It is deliberately larger than
    # ``max_num_steps`` (50): a cap at the 50-step no-loop cost would leave a
    # K=50 genome no headroom to loop at all, so the search could not trade
    # steps against loops at the top of the K range.  75 gives real room
    # across the whole range while remaining an absolute, K-independent
    # ceiling.
    max_num_steps_compute_reference: int = 75
    # Number of equal-width bins over normalized diffusion time used by the
    # per-generation loop-density diagnostic.
    diagnostic_time_bins: int = 10
    # --- per-generation seed shuffling (opt-in) -------------------------
    # With fixed seeds a long search can overfit the one noise draw every
    # candidate is scored on: late generations keep selecting schedules that
    # happen to suit seed 0's latents rather than schedules that are good in
    # general.  ``shuffle_seeds`` redraws the whole paired seed block once per
    # generation, so every candidate *within* a generation is still scored on
    # identical prompt/seed pairs -- the ordinal comparison NSGA-II needs is
    # untouched -- while no single draw is optimized against for long.
    #
    # Parents are re-evaluated on the new draw before survivor selection (a
    # parent scored on last generation's seeds is not comparable to a child
    # scored on this generation's), so a shuffled run costs roughly
    # ``population + children`` evaluations per generation instead of
    # ``children`` alone.  Fitness splits only: the baseline and the holdout
    # keep the fixed seed block so they stay a stable reference.
    shuffle_seeds: bool = False
    # --- per-generation reference deltas (opt-in, frozen GA only) -------
    # With ``shuffle_seeds`` the default cost of comparability is re-scoring
    # every parent on each new draw (``reevaluate_parents: true``).  Setting
    # ``fitness_reference_steps`` (and ``reevaluate_parents: false``) replaces
    # that with a paired control: each generation scores ONE fixed unlooped
    # genome (no loops, K = ``fitness_reference_steps``) on the generation's
    # seed block alongside the children, and every child's fitness reward is
    # its mean score minus that reference's mean score on the same block.  All
    # of a generation's children share prompts and seeds, so this is the paired
    # mean delta.  Parents are never re-scored: they keep the delta of the
    # generation that scored them, and NSGA-II survivor/parent selection reads
    # those deltas.  Evaluations per generation drop to children + 1.
    # Raw reward, reference reward and the draw's seed offset stay in each
    # record's metadata.  ``None`` (default) leaves historical behaviour intact.
    fitness_reference_steps: int | None = None
    reevaluate_parents: bool = True
    # Spacing between consecutive generations' seed blocks.  Must exceed the
    # span of one block (``num_prompts * images_per_prompt * seed_step``) for
    # the draws to be disjoint; the 100k default covers every configuration
    # in this repository by a wide margin.
    seed_shuffle_stride: int = 100_000
    # Number of distinct seed blocks cycled through.  The block index for a
    # generation is drawn without replacement from ``range(seed_shuffle_pool)``
    # in a deterministic, ``seed``-derived permutation, so a run visits many
    # different draws before any repeats.
    seed_shuffle_pool: int = 1024
    # --- optional Lamarckian inner-loop adaptation --------------------
    # These fields are the inheritance controls.  A
    # reset/zero-step configuration is exactly the historical frozen-weight
    # GA; enabling an inner loop requires an evaluator implementing the
    # optional ``adapt``/``evaluate_with_state`` protocol below.
    inheritance: str = "reset"
    inner_steps: int = 0
    # Inner-loop updates applied when a surviving parent is *re-scored* on a
    # new seed block (``shuffle_seeds``).  ``None`` re-adapts parents with
    # ``inner_steps`` (survivors keep learning while they live); ``0`` only
    # re-scores their existing state, halving the per-generation inner-loop
    # cost and making the re-score a clean seed-generalisation measurement.
    rescore_inner_steps: int | None = None
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    adaptation_seed: int | None = None
    # --- dispatch and reporting (never change what is trained or selected) ---
    # Run each candidate's inner loop and its scoring as one pool job on one
    # worker, and hand a pool its jobs longest-predicted-first.  Every job is a
    # pure function of (genome, context, parent state, seed), so the records
    # are identical to the two-phase dispatch; only barrier idle time changes.
    fused_dispatch: bool = False
    # Also send the block-adjusted archive front (``block_adjusted_archive``)
    # to the held-out evaluation, so both pick rules can be reported.  The
    # raw pooled-mean front stays ``SearchResult.pareto_front``.
    block_adjusted_pick: bool = False
    # Curriculum start: a learned-state JSON (``loop_state()`` / ``state_at_<step>.json``
    # tree) every genome without a parent adapts from, instead of the adapters'
    # function-preserving init -- e.g. a previously trained no-loop baseline.
    # Its adapter spec must match this search's.  Gates it lacks start at 1.
    # References (no-loop baselines) are never adapted and stay the frozen model.
    warm_start_state: str | None = None
    # ``inheritance: shared`` (:mod:`jello.search.shared_backbone`): one adapter set trained by
    # EAM on the population's schedules before every generation, then every
    # genome scored with it.  ``shared_backbone.SharedSettings`` fields.
    shared: Mapping[str, Any] | None = None
    # --- search-economy arms (efficiency ablations 2026-10-27, T2; all off) ---
    # Anchor re-scoring (Q4): under ``shuffle_seeds`` re-score only this many
    # surviving parents per generation, chosen by ``Random(f"anc:{seed}:{g}")``.
    # Every other survivor keeps its previous value shifted by the anchors' mean
    # change (new draw minus previous value) instead of being re-scored.
    anchor_rescore: int | None = None
    # Prompt subsets (Q5): each fitness evaluation of generation ``g`` scores
    # ``fitness_prompt_subset`` of the ``fitness_prompt_pool`` train prompts,
    # the same ones for every candidate of ``g``, drawn by
    # ``Random(f"p40:{seed}:{g}")``.  Baseline and held-out keep every prompt.
    fitness_prompt_subset: int | None = None
    fitness_prompt_pool: int | None = None
    # Initial K range (Q8b): generation 0 draws K inside ``[low, high]`` while
    # mutation keeps the full ``[min_num_steps, max_num_steps]``.
    initial_num_steps_range: tuple[int, int] | None = None
    # K-window curriculum: the allowed K range slides linearly from ``start`` to
    # ``end`` (each ``[low, high]``) between ``start_generation`` and
    # ``end_generation``.  Children are bred inside the window of the generation
    # they are born in and survivors are drawn from it, so an equal ``low`` (or
    # ``high``) makes a ceiling-only (or floor-only) arm.  Genomes are never
    # rewritten: out-of-window parents just stop surviving.
    k_window: Mapping[str, Any] | None = None
    # Per-generation compute ledger in ``history`` (outer evaluations, images
    # scored, adapter updates, block calls generated, wall seconds).
    record_compute: bool = False
    # Stopping (T2, protocol §4), checked at generation boundaries: after the
    # generation at which ``stop_gpu_count`` x the run's wall time reaches
    # ``stop_gpu_hours``, or ``stop_target_patience`` generations after the best
    # archive mean over genomes with ``stop_target_min_draws`` or more seed
    # draws first reaches ``stop_target_reward``.
    stop_gpu_hours: float | None = None
    stop_gpu_count: int = 8
    stop_target_reward: float | None = None
    stop_target_min_draws: int = 2
    stop_target_patience: int = 3

    _DEFAULT_NUM_STEPS_DELTA_WEIGHTS = {-2: 0.10, -1: 0.40, 1: 0.40, 2: 0.10}
    #: The fields above with their defaults; ``to_dict`` leaves a field out while
    #: it is at its default, so configs that do not use them serialize as before.
    _ECONOMY_DEFAULTS = (
        ("anchor_rescore", None),
        ("fitness_prompt_subset", None),
        ("fitness_prompt_pool", None),
        ("initial_num_steps_range", None),
        ("k_window", None),
        ("record_compute", False),
        ("stop_gpu_hours", None),
        ("stop_gpu_count", 8),
        ("stop_target_reward", None),
        ("stop_target_min_draws", 2),
        ("stop_target_patience", 3),
    )
    #: Fields that only decide when a run ends or what it logs, never its trajectory.
    _LIFECYCLE_FIELDS = (
        "record_compute",
        "stop_gpu_hours",
        "stop_gpu_count",
        "stop_target_reward",
        "stop_target_min_draws",
        "stop_target_patience",
    )

    def __post_init__(self) -> None:
        if self.max_extra_repeats is not None:
            self.max_traversals = self.max_extra_repeats
        # ``max_compute`` and ``compute_cap`` are historical aliases for the
        # total block-call cap.  Accept them when they agree, but do not let a
        # later alias silently override a value supplied by the caller.
        aliases = [
            value
            for value in (self.max_compute, self.compute_cap)
            if value is not None
        ]
        if aliases and any(value != aliases[0] for value in aliases[1:]):
            raise ValueError("max_compute and compute_cap must agree")
        if aliases:
            alias = aliases[0]
            if (
                self.max_total_block_calls is not None
                and self.max_total_block_calls != alias
            ):
                raise ValueError(
                    "max_total_block_calls, max_compute, and compute_cap must agree"
                )
            self.max_total_block_calls = alias
        # The checked-in runner uses zero to mean "no explicit evaluation
        # limit".  Keep None as the in-memory spelling while preserving the
        # conventional command/config value.
        if self.evaluation_budget == 0:
            self.evaluation_budget = None
        integer_fields = (
            "population_size",
            "generations",
            "elite_size",
            "tournament_size",
            "num_blocks",
            "denoising_steps",
            "baseline_steps",
            "max_loops",
            "max_traversals",
            "batch_size",
            "cfg_rows",
            "checkpoint_every",
            "min_num_steps",
            "max_num_steps",
            "max_num_steps_compute_reference",
            "diagnostic_time_bins",
            "seed_variants",
            "seed_shuffle_stride",
            "seed_shuffle_pool",
            "inner_steps",
        )
        if self.rescore_inner_steps is not None:
            value = self.rescore_inner_steps
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("rescore_inner_steps must be a non-negative integer or None")
        if isinstance(self.baseline_steps, (tuple, list)):
            if not self.baseline_steps:
                raise ValueError("baseline_steps cannot be empty")
            self.baseline_steps = max(int(item) for item in self.baseline_steps)
        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.population_size < 1 or self.num_blocks < 1:
            raise ValueError("population_size and num_blocks must be positive")
        if self.denoising_steps < 1 or self.baseline_steps < 1:
            raise ValueError("denoising_steps and baseline_steps must be positive")
        if self.checkpoint_every < 1:
            raise ValueError("checkpoint_every must be positive")
        if self.elite_size > self.population_size:
            raise ValueError("elite_size cannot exceed population_size")
        if self.tournament_size < 1:
            raise ValueError("tournament_size must be positive")
        if not isinstance(self.evolve_num_steps, bool):
            raise ValueError("evolve_num_steps must be a boolean")
        if not isinstance(self.shuffle_seeds, bool):
            raise ValueError("shuffle_seeds must be a boolean")
        self.inheritance = str(self.inheritance).strip().lower()
        if self.inheritance not in {"reset", "baldwinian", "lamarckian", "shared"}:
            raise ValueError(
                "inheritance must be one of reset, baldwinian, lamarckian, or shared"
            )
        if self.inheritance == "shared":
            from jello.search.shared_backbone import SharedSettings

            SharedSettings.from_mapping(self.shared)  # raises on unknown keys / bad values
            if self.inner_steps != 0 or self.rescore_inner_steps not in (None, 0):
                raise ValueError(
                    "inheritance: shared trains one backbone between generations; "
                    "set inner_steps: 0 (and leave rescore_inner_steps unset)"
                )
            if self.anchor_rescore is not None or not self.reevaluate_parents:
                raise ValueError(
                    "inheritance: shared re-scores every parent with each generation's "
                    "backbone; anchor_rescore and reevaluate_parents: false do not apply"
                )
        elif self.shared is not None:
            raise ValueError("search.shared needs inheritance: shared")
        if self.adaptation_seed is not None:
            if isinstance(self.adaptation_seed, bool) or not isinstance(
                self.adaptation_seed, int
            ):
                raise ValueError("adaptation_seed must be an integer or None")
        epsilon = self.selection_compute_epsilon
        if (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, (int, float))
            or not math.isfinite(float(epsilon))
            or epsilon < 0
        ):
            raise ValueError("selection_compute_epsilon must be finite and non-negative")
        self.selection_compute_epsilon = float(epsilon)
        if not math.isfinite(float(self.learning_rate)) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(float(self.weight_decay)) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")
        if not math.isfinite(float(self.grad_clip)) or self.grad_clip <= 0:
            raise ValueError("grad_clip must be finite and positive")
        if not isinstance(self.reevaluate_parents, bool):
            raise ValueError("reevaluate_parents must be a boolean")
        if self.fitness_reference_steps is not None:
            value = self.fitness_reference_steps
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(
                    "fitness_reference_steps must be a positive integer or None"
                )
            if self.reevaluate_parents:
                raise ValueError(
                    "fitness_reference_steps replaces parent re-evaluation; "
                    "set reevaluate_parents: false"
                )
            if not self.shuffle_seeds:
                raise ValueError(
                    "fitness_reference_steps requires shuffle_seeds: true (the "
                    "per-generation reference is only needed when the seed "
                    "block changes)"
                )
            if self.inheritance != "reset" or self.inner_steps > 0:
                raise ValueError(
                    "fitness_reference_steps supports only the frozen search "
                    "(inheritance: reset, inner_steps: 0)"
                )
            if not self.evolve_num_steps:
                raise ValueError("fitness_reference_steps requires evolve_num_steps")
            if not self.min_num_steps <= value <= self.max_num_steps:
                raise ValueError(
                    "fitness_reference_steps must lie in "
                    "[min_num_steps, max_num_steps]"
                )
        elif not self.reevaluate_parents:
            raise ValueError(
                "reevaluate_parents: false needs fitness_reference_steps; "
                "rewards from different seed blocks are not comparable otherwise"
            )
        if self.shuffle_seeds:
            if self.seed_shuffle_stride < 1:
                raise ValueError("seed_shuffle_stride must be positive")
            if self.seed_shuffle_pool < 2:
                raise ValueError(
                    "seed_shuffle_pool must be at least 2 for seed shuffling "
                    "to draw more than one seed block"
                )
        if self.evolve_num_steps and not self.time_specific:
            raise ValueError(
                "evolve_num_steps requires time_specific=True: K is only "
                "meaningful when each denoising step carries its own program"
            )
        # Model horizons differ (MiniT2I uses 100 Euler steps). The explicit
        # compute cap controls search cost; there is no model-wide 50-step limit.
        if not 1 <= self.min_num_steps <= self.max_num_steps:
            raise ValueError(
                "require 1 <= min_num_steps <= max_num_steps, got "
                f"{self.min_num_steps} and {self.max_num_steps}"
            )
        if self.max_num_steps_compute_reference < 1:
            raise ValueError("max_num_steps_compute_reference must be positive")
        if self.diagnostic_time_bins < 1:
            raise ValueError("diagnostic_time_bins must be positive")
        if self.seed_num_steps is not None:
            value = self.seed_num_steps
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError("seed_num_steps must be an integer or None")
            if not self.min_num_steps <= value <= self.max_num_steps:
                raise ValueError(
                    "seed_num_steps must lie in [min_num_steps, max_num_steps]"
                )
        self.num_steps_delta_weights = self._normalized_delta_weights(
            self.num_steps_delta_weights
        )
        for name in (
            "mutation_rate",
            "crossover_rate",
            "num_steps_mutation_rate",
            "num_steps_random_reset_rate",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("max_block_calls_per_step", "max_total_block_calls"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer")
        if self.max_block_calls_per_step is not None and self.max_block_calls_per_step < self.num_blocks:
            raise ValueError("max_block_calls_per_step cannot be below num_blocks")
        extra_per_step = self.max_extra_block_calls_per_step
        if extra_per_step is not None:
            if isinstance(extra_per_step, bool) or not isinstance(extra_per_step, int) or extra_per_step < 0:
                raise ValueError("max_extra_block_calls_per_step must be a non-negative integer")
            if self.max_block_calls_per_step is not None:
                raise ValueError(
                    "set either max_block_calls_per_step (a share of the total cap) or "
                    "max_extra_block_calls_per_step (a K-independent step limit), not both"
                )
        # Under variable K the cheapest feasible schedule is the no-loop
        # genome at ``min_num_steps``; requiring headroom for the *default*
        # K would reject legitimately tight global ceilings.
        identity_steps = (
            self.min_num_steps if self.evolve_num_steps else self.denoising_steps
        )
        if (
            self.max_total_block_calls is not None
            and self.max_total_block_calls < self.num_blocks * identity_steps
        ):
            raise ValueError("max_total_block_calls cannot be below the identity cost")
        if self.evaluation_budget is not None and self.evaluation_budget < 0:
            raise ValueError("evaluation_budget must be non-negative")
        if not self.cache_scope:
            raise ValueError("cache_scope must not be empty")
        if not isinstance(self.time_specific, bool):
            raise ValueError("time_specific must be a boolean")
        if self.stage_ranges is not None:
            raw_ranges = tuple(self.stage_ranges)
            parsed_ranges: list[tuple[int, int]] = []
            cursor = 0
            for raw in raw_ranges:
                if not isinstance(raw, (tuple, list)) or len(raw) != 2:
                    raise ValueError(
                        "stage_ranges must contain [start, end] pairs"
                    )
                start, end = (int(raw[0]), int(raw[1]))
                if start != cursor or start < 0 or end < start or end >= self.num_blocks:
                    raise ValueError(
                        "stage_ranges must tile [0, num_blocks) in order"
                    )
                parsed_ranges.append((start, end))
                cursor = end + 1
            if cursor != self.num_blocks:
                raise ValueError("stage_ranges must cover every block")
            self.stage_ranges = tuple(parsed_ranges)
        self._validate_economy()

    def _validate_economy(self) -> None:
        """Checks for the opt-in search-economy and stopping fields."""

        def positive_int(name: str) -> None:
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer or None")

        for name in ("anchor_rescore", "fitness_prompt_subset", "fitness_prompt_pool"):
            positive_int(name)
        if self.anchor_rescore is not None and not (
            self.shuffle_seeds and self.reevaluate_parents
        ):
            raise ValueError(
                "anchor_rescore replaces the per-generation parent re-score: it needs "
                "shuffle_seeds: true and reevaluate_parents: true"
            )
        if (self.fitness_prompt_subset is None) != (self.fitness_prompt_pool is None):
            raise ValueError("set fitness_prompt_subset and fitness_prompt_pool together")
        if (
            self.fitness_prompt_subset is not None
            and self.fitness_prompt_pool is not None
            and self.fitness_prompt_subset > self.fitness_prompt_pool
        ):
            raise ValueError("fitness_prompt_subset cannot exceed fitness_prompt_pool")
        if self.initial_num_steps_range is not None:
            raw = self.initial_num_steps_range
            if not isinstance(raw, (tuple, list)) or len(raw) != 2:
                raise ValueError("initial_num_steps_range must be [low, high]")
            low, high = int(raw[0]), int(raw[1])
            if not self.evolve_num_steps:
                raise ValueError("initial_num_steps_range needs evolve_num_steps: true")
            if not self.min_num_steps <= low <= high <= self.max_num_steps:
                raise ValueError(
                    "initial_num_steps_range must lie in [min_num_steps, max_num_steps]"
                )
            self.initial_num_steps_range = (low, high)
        if self.k_window is not None:
            self.k_window = self._validated_k_window(self.k_window)
        if not isinstance(self.record_compute, bool):
            raise ValueError("record_compute must be a boolean")
        for name in ("stop_gpu_hours", "stop_target_reward"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite or None")
        if self.stop_gpu_hours is not None and float(self.stop_gpu_hours) <= 0:
            raise ValueError("stop_gpu_hours must be positive")
        for name in ("stop_gpu_count", "stop_target_min_draws"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(self.stop_target_patience, bool)
            or not isinstance(self.stop_target_patience, int)
            or self.stop_target_patience < 0
        ):
            raise ValueError("stop_target_patience must be a non-negative integer")

    @property
    def stop_rules_enabled(self) -> bool:
        return self.stop_gpu_hours is not None or self.stop_target_reward is not None

    def initial_config(self) -> SearchConfig:
        """The config generation 0 is drawn under (``initial_num_steps_range``,
        else generation 0's ``k_window``).

        Only the K bounds change: the total block-call ceiling is pinned to this
        config's, so every per-step and total allowance stays the same.  Without
        an initial range or window this is ``self``.
        """

        if self.initial_num_steps_range is not None:
            return self._with_k_bounds(*self.initial_num_steps_range)
        if self.k_window is not None:
            return self._with_k_bounds(*self.k_window_bounds(0))
        return self

    def window_config(self, generation: int) -> SearchConfig:
        """The config children born in ``generation`` are bred under."""

        bounds = self.k_window_bounds(generation)
        return self if bounds is None else self._with_k_bounds(*bounds)

    def _with_k_bounds(self, low: int, high: int) -> SearchConfig:
        from dataclasses import replace

        seed_steps = self.seed_num_steps
        if seed_steps is not None:
            seed_steps = max(low, min(high, int(seed_steps)))
        return replace(
            self,
            min_num_steps=low,
            max_num_steps=high,
            max_total_block_calls=self.global_max_total_block_calls,
            seed_num_steps=seed_steps,
            initial_num_steps_range=None,
            k_window=None,
        )

    @staticmethod
    def _normalized_delta_weights(
        value: Any,
    ) -> dict[int, float]:
        """Coerce a YAML-friendly DeltaK weight mapping into ``{int: float}``.

        Config files round-trip through JSON/YAML, where mapping keys arrive
        as strings such as ``"-1"``.  Normalizing defensively here means every
        downstream consumer can assume integer keys and positive weights.
        """

        if value is None:
            return dict(SearchConfig._DEFAULT_NUM_STEPS_DELTA_WEIGHTS)
        if not isinstance(value, Mapping):
            raise ValueError("num_steps_delta_weights must be a mapping")
        weights: dict[int, float] = {}
        for raw_key, raw_weight in value.items():
            try:
                key = int(str(raw_key).strip())
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"num_steps_delta_weights key {raw_key!r} is not an integer"
                ) from exc
            if key == 0:
                raise ValueError("num_steps_delta_weights cannot contain delta 0")
            weight = float(raw_weight)
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(
                    "num_steps_delta_weights values must be finite and non-negative"
                )
            weights[key] = weights.get(key, 0.0) + weight
        if not weights or sum(weights.values()) <= 0.0:
            raise ValueError("num_steps_delta_weights must not be empty or all-zero")
        # Sorting makes sampling order deterministic for a seeded RNG
        # regardless of the order the mapping was authored in.
        return {key: weights[key] for key in sorted(weights)}

    def _validated_k_window(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(raw, Mapping):
            raise ValueError("k_window must be a mapping")
        if not self.evolve_num_steps:
            raise ValueError("k_window needs evolve_num_steps: true")
        unknown = set(raw) - {"start", "end", "start_generation", "end_generation"}
        if unknown:
            raise ValueError(f"unknown k_window keys: {sorted(unknown)}")
        window: dict[str, Any] = {}
        for key in ("start", "end"):
            pair = raw.get(key)
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"k_window.{key} must be [low, high]")
            low, high = int(pair[0]), int(pair[1])
            if not self.min_num_steps <= low <= high <= self.max_num_steps:
                raise ValueError(
                    f"k_window.{key} must lie in [min_num_steps, max_num_steps]"
                )
            window[key] = [low, high]
        first = int(raw.get("start_generation", 0))
        last = int(raw.get("end_generation", self.generations))
        if not 0 <= first <= last:
            raise ValueError("k_window needs 0 <= start_generation <= end_generation")
        window["start_generation"], window["end_generation"] = first, last
        return window

    def k_window_bounds(self, generation: int) -> tuple[int, int] | None:
        """``(low, high)`` K allowed for genomes born in ``generation``."""

        if self.k_window is None:
            return None
        window = self.k_window
        first, last = window["start_generation"], window["end_generation"]
        fraction = 1.0 if last == first else min(1.0, max(0.0, (generation - first) / (last - first)))
        low, high = (
            round(a + (b - a) * fraction)
            for a, b in zip(window["start"], window["end"])
        )
        return int(low), int(max(low, high))

    def _default_total_block_calls(self, num_steps: int) -> int:
        """Return the implicit total block-call budget for ``num_steps``."""

        if self.evolve_num_steps:
            # An absolute ceiling that deliberately does NOT scale with K:
            # a K-step genome and a 2K-step genome compete for one budget.
            return self.num_blocks * self.max_num_steps_compute_reference
        return self.num_blocks * max(self.baseline_steps, num_steps)

    def max_block_calls_per_step_for(self, num_steps: int) -> int:
        """Per-step block-call cap for a schedule with ``num_steps`` steps."""

        num_steps = max(1, int(num_steps))
        # A caller-supplied per-step cap is authoritative when no total cap
        # was supplied.  When both are explicit, their intersection is the
        # actual allowance; previously the per-step value won, allowing repair
        # to create a genome that violated the total cap.
        per_step = self.max_block_calls_per_step
        total = self.max_total_block_calls
        if total is None:
            total = self._default_total_block_calls(num_steps)
        total_per_step = total // num_steps
        if self.max_extra_block_calls_per_step is not None:
            per_step = self.num_blocks + self.max_extra_block_calls_per_step
            if not self.time_specific:
                # A static program runs at every step, so the even share of
                # the total still bounds it.
                per_step = min(per_step, total_per_step)
            return max(self.num_blocks, per_step)
        if per_step is None:
            per_step = total_per_step
        elif self.max_total_block_calls is not None or self.evolve_num_steps:
            # Under variable K the global ceiling always binds, even when it
            # is implicit, so an explicit per-step cap cannot overspend it.
            per_step = min(per_step, total_per_step)
        return max(self.num_blocks, per_step)

    def max_total_block_calls_for(self, num_steps: int) -> int:
        """Total block-call cap applicable to a ``num_steps``-step genome."""

        num_steps = max(1, int(num_steps))
        total = self.max_total_block_calls
        if total is None:
            if self.max_block_calls_per_step is not None and not self.evolve_num_steps:
                # An explicit per-step cap defines the total horizon when no
                # separate total cap is present.
                return self.max_block_calls_per_step_for(num_steps) * num_steps
            total = self._default_total_block_calls(num_steps)
        if self.evolve_num_steps:
            # One global budget for every K.  Intersecting with the per-step
            # cap here would make the ceiling shrink with K again.
            return total
        # Keep the exposed total cap aligned with the per-step intersection;
        # callers can safely use either effective property for validation.
        return min(total, self.max_block_calls_per_step_for(num_steps) * num_steps)

    @property
    def global_max_total_block_calls(self) -> int:
        """The K-independent ceiling used by the variable-K code paths."""

        if not self.evolve_num_steps:
            return self.effective_max_total_block_calls
        return self.max_total_block_calls_for(self.max_num_steps)

    @property
    def effective_max_block_calls_per_step(self) -> int:
        return self.max_block_calls_per_step_for(self.denoising_steps)

    @property
    def effective_max_total_block_calls(self) -> int:
        return self.max_total_block_calls_for(self.denoising_steps)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["checkpoint_path"] = (
            None if self.checkpoint_path is None else str(self.checkpoint_path)
        )
        result["effective_max_block_calls_per_step"] = self.effective_max_block_calls_per_step
        result["effective_max_total_block_calls"] = self.effective_max_total_block_calls
        if self.fitness_reference_steps is None and self.reevaluate_parents:
            # Keep checkpoints/manifests of pre-existing configs byte-identical.
            result.pop("fitness_reference_steps", None)
            result.pop("reevaluate_parents", None)
        for key in ("fused_dispatch", "block_adjusted_pick", "warm_start_state", "shared"):
            if not result[key]:
                result.pop(key)
        for key, default in self._ECONOMY_DEFAULTS:
            if result[key] == default:
                result.pop(key)
        return _json_safe(result)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SearchConfig":
        data = dict(data)
        # Older configs used a small nested ``lamarckian`` block in a few experiment
        # manifests while the GA's existing settings are flat.  Accept both
        # spellings and emit one canonical flat representation in checkpoints
        # so resume validation remains deterministic.
        lamarckian = data.pop("lamarckian", None)
        if isinstance(lamarckian, Mapping):
            nested = dict(lamarckian)
            if nested.pop("enabled", None) is True and "inheritance" not in data:
                data["inheritance"] = "lamarckian"
            aliases = {
                "steps": "inner_steps",
                "adaptation_steps": "inner_steps",
                "lr": "learning_rate",
                "adaptation_lr": "learning_rate",
                "optimizer_weight_decay": "weight_decay",
                "gradient_clip": "grad_clip",
                "seed": "adaptation_seed",
            }
            for key, value in nested.items():
                canonical = aliases.get(key, key)
                data.setdefault(canonical, value)
        elif lamarckian is not None:
            raise ValueError("lamarckian must be a mapping when provided")
        # Accept the spellings used by older experiment configs and by the
        # repository's timestep-aware GA while emitting one canonical field.
        if "time_specific" not in data:
            for alias in ("time_step_specific", "timestep_specific", "per_step"):
                if alias in data:
                    data["time_specific"] = data[alias]
                    break
        if "time_specific" not in data and "schedule_mode" in data:
            mode = str(data["schedule_mode"]).strip().lower()
            if mode in {"static", "shared", "uniform"}:
                data["time_specific"] = False
            elif mode in {"time_specific", "timestep", "per_step", "temporal"}:
                data["time_specific"] = True
        names = {item.name for item in fields(cls)}
        kwargs = {key: value for key, value in data.items() if key in names}
        return cls(**kwargs)


@dataclass(frozen=True)
class EvaluationContext:
    """Immutable evaluator inputs shared by all model adapters."""

    denoising_steps: int
    split: str = "fitness"
    baseline_steps: int = 50
    batch_size: int = 100
    cfg_rows: int = 200
    max_block_calls_per_step: int | None = None
    max_total_block_calls: int | None = None
    # Additive shift applied to every per-image generation seed by the model
    # adapter.  Zero reproduces the historical fixed-seed behaviour; the GA
    # advances it once per generation under ``SearchConfig.shuffle_seeds`` so
    # a schedule cannot overfit one noise draw across many generations.
    seed_offset: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def total_block_call_budget(self) -> int | None:
        return self.max_total_block_calls

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(asdict(self))


@dataclass(frozen=True, init=False)
class Evaluation:
    """A quality/compute measurement returned by an evaluator.

    ``quality`` is accepted as an alias for ``reward`` because ImageReward
    and other scoring adapters tend to use that name.  ``block_calls`` is
    similarly accepted as an alias for ``compute``.
    """

    reward: float
    compute: float
    metadata: Mapping[str, Any]
    provenance: Mapping[str, Any]

    def __init__(
        self,
        reward: float | None = None,
        compute: float | None = None,
        *,
        quality: float | None = None,
        block_calls: float | None = None,
        metadata: Mapping[str, Any] | None = None,
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        if reward is None:
            reward = quality
        if reward is None:
            raise ValueError("Evaluation requires reward or quality")
        if compute is None:
            compute = block_calls
        if compute is None:
            raise ValueError("Evaluation requires compute or block_calls")
        object.__setattr__(self, "reward", float(reward))
        object.__setattr__(self, "compute", float(compute))
        object.__setattr__(self, "metadata", dict(metadata or {}))
        object.__setattr__(self, "provenance", dict(provenance or {}))

    @property
    def quality(self) -> float:
        return self.reward

    @property
    def score(self) -> float:
        return self.reward

    @property
    def block_calls(self) -> float:
        return self.compute

    def to_dict(self) -> dict[str, Any]:
        return {
            "reward": self.reward,
            "compute": self.compute,
            "metadata": _json_safe(self.metadata),
            "provenance": _json_safe(self.provenance),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Evaluation":
        return cls(
            reward=data.get("reward", data.get("quality")),
            compute=data.get("compute", data.get("block_calls")),
            metadata=data.get("metadata", {}),
            provenance=data.get("provenance", {}),
        )


class Evaluator(Protocol):
    """Protocol implemented by a model/ImageReward adapter."""

    provenance: Mapping[str, Any]

    def evaluate(self, genome: LoopGenome, context: EvaluationContext) -> Evaluation:
        ...

    # Adapters that can keep a model resident on a worker may implement this
    # optional fast path.  The search coordinator supplies only uncached
    # genomes, in first-seen order, and expects one result per input in that
    # same order.  Runtime dispatch below keeps the single-genome protocol
    # available for simple evaluators and tests.
    def evaluate_many(
        self,
        genomes: Sequence[LoopGenome],
        context: EvaluationContext,
    ) -> Sequence[Evaluation]:
        ...

    # Optional stateful hooks.  ``adapt`` may train a small
    # adapter/gate state against the evaluator's differentiable objective;
    # ``evaluate_with_state`` must score that state without mutating the
    # caller's parent.  They are intentionally structural so existing
    # evaluator implementations remain valid when inheritance is reset.
    def adapt(
        self,
        genome: LoopGenome,
        context: EvaluationContext,
        *,
        parent_state: Mapping[str, Any] | None = None,
        parent_optimizer_state: Mapping[str, Any] | None = None,
        steps: int = 0,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        grad_clip: float = 1.0,
        seed: int = 0,
    ) -> Any:
        ...

    def evaluate_with_state(
        self,
        genome: LoopGenome,
        context: EvaluationContext,
        state: Mapping[str, Any] | None,
    ) -> Evaluation:
        ...


@dataclass(frozen=True)
class EvaluatedGenome:
    genome: LoopGenome
    evaluation: Evaluation
    generation: int = 0
    cache_hit: bool = False
    context: EvaluationContext | None = None
    # Optional learned state carried by a Lamarckian/Baldwinian evaluator.
    # State is deliberately opaque to the GA; adapters own compatibility and
    # tensor semantics, while the search only persists and routes it.
    learned_state: Mapping[str, Any] | None = None
    optimizer_state: Mapping[str, Any] | None = None
    adaptation: Mapping[str, Any] = field(default_factory=dict)

    @property
    def schedule(self) -> LoopGenome:
        """Alias useful to runners that call a genome a schedule."""

        return self.genome

    @property
    def reward(self) -> float:
        return self.evaluation.reward

    @property
    def compute(self) -> float:
        return self.evaluation.compute

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome": _genome_to_dict(self.genome),
            "evaluation": self.evaluation.to_dict(),
            "generation": self.generation,
            "cache_hit": self.cache_hit,
            "context": None if self.context is None else self.context.to_dict(),
            "learned_state": None if self.learned_state is None else _json_safe(self.learned_state),
            "optimizer_state": None if self.optimizer_state is None else _json_safe(self.optimizer_state),
            "adaptation": _json_safe(self.adaptation),
            # Per-genome diagnostics travel with the record so checkpoints and
            # result dumps are self-describing under variable-K search.
            "diagnostics": _genome_diagnostics(
                self.genome,
                None if self.context is None else self.context.denoising_steps,
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvaluatedGenome":
        raw_context = data.get("context")
        context = None
        if raw_context is not None:
            context = EvaluationContext(**raw_context)
        return cls(
            genome=_genome_from_dict(data["genome"]),
            evaluation=Evaluation.from_dict(data["evaluation"]),
            generation=int(data.get("generation", 0)),
            cache_hit=bool(data.get("cache_hit", False)),
            context=context,
            learned_state=(
                None
                if data.get("learned_state") is None
                else dict(data.get("learned_state", {}))
            ),
            optimizer_state=(
                None
                if data.get("optimizer_state") is None
                else dict(data.get("optimizer_state", {}))
            ),
            adaptation=dict(data.get("adaptation", {})),
        )


class EvaluationCache:
    """A provenance- and split-scoped cache for expensive evaluations."""

    def __init__(
        self,
        *,
        scope: str = "fitness",
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        if not scope:
            raise ValueError("cache scope must not be empty")
        self.scope = str(scope)
        self.provenance = dict(_json_safe(provenance or {}))
        self._values: dict[str, Evaluation] = {}

    def key(
        self,
        genome: LoopGenome,
        context: EvaluationContext | None = None,
    ) -> str:
        payload = {
            "scope": self.scope,
            "provenance": self.provenance,
            "genome": _genome_identity(genome),
            "context": None if context is None else context.to_dict(),
        }
        return _canonical_json(payload)

    def get(
        self,
        genome: LoopGenome,
        context: EvaluationContext | None = None,
    ) -> Evaluation | None:
        return self._values.get(self.key(genome, context))

    def put(
        self,
        genome: LoopGenome,
        evaluation: Evaluation,
        context: EvaluationContext | None = None,
    ) -> None:
        self._values[self.key(genome, context)] = evaluation

    def __len__(self) -> int:
        return len(self._values)

    @property
    def entries(self) -> Mapping[str, Evaluation]:
        return dict(self._values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "provenance": _json_safe(self.provenance),
            "values": {
                key: value.to_dict() for key, value in sorted(self._values.items())
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvaluationCache":
        cache = cls(scope=str(data["scope"]), provenance=data.get("provenance", {}))
        cache._values = {
            str(key): Evaluation.from_dict(value)
            for key, value in data.get("values", {}).items()
        }
        return cache


@dataclass
class SearchResult:
    """Search output, including the discovered quality/compute frontier."""

    pareto_front: tuple[EvaluatedGenome, ...]
    evaluations: tuple[EvaluatedGenome, ...]
    population: tuple[EvaluatedGenome, ...]
    history: tuple[Mapping[str, Any], ...]
    generation: int
    baseline: EvaluatedGenome | None = None
    holdout: tuple[EvaluatedGenome, ...] = ()
    cache_hits: int = 0
    cache_misses: int = 0
    budget_exhausted: bool = False
    checkpoint_path: str | None = None
    # Front of the block-adjusted archive (``block_adjusted_archive``) and the
    # per-generation offsets behind it.  Reporting only: selection never reads
    # them, and ``pareto_front`` keeps the historical pooled-mean rule.
    block_adjusted_front: tuple[EvaluatedGenome, ...] = ()
    block_offsets: Mapping[int, float] = field(default_factory=dict)

    @property
    def best(self) -> EvaluatedGenome | None:
        if not self.pareto_front:
            return None
        return max(self.pareto_front, key=lambda item: (item.reward, -item.compute))

    @property
    def front(self) -> tuple[EvaluatedGenome, ...]:
        return self.pareto_front


def _as_evaluation(
    value: Any,
    *,
    genome: LoopGenome,
    context: EvaluationContext,
    provenance: Mapping[str, Any],
) -> Evaluation:
    if isinstance(value, Evaluation):
        reward = value.reward
        compute = value.compute
        metadata = value.metadata
        returned_provenance = value.provenance
    elif isinstance(value, Mapping):
        reward = value.get("reward", value.get("quality", value.get("score")))
        compute = value.get("compute", value.get("block_calls", value.get("cost")))
        metadata = value.get("metadata", {})
        returned_provenance = value.get("provenance", {})
    elif isinstance(value, (int, float)):
        reward = value
        compute = None
        metadata = {}
        returned_provenance = {}
    else:
        reward = getattr(value, "reward", getattr(value, "quality", None))
        compute = getattr(value, "compute", getattr(value, "block_calls", None))
        metadata = getattr(value, "metadata", None)
        if metadata is None and callable(getattr(value, "to_dict", None)):
            # EvaluationResult carries useful reward validity, synthetic-vs-
            # measured status, prompt counts, latency, and model details in
            # its serialized form.  Retain them for provenance reports.
            metadata = value.to_dict()
        if metadata is None:
            metadata = {}
        returned_provenance = getattr(value, "provenance", {})
    if reward is None:
        raise ValueError("evaluator result must contain reward/quality/score")
    if compute is None:
        # Under variable K the genome carries its own horizon; the context's
        # ``denoising_steps`` is only the default for genomes that do not.
        if isinstance(genome, TimeSpecificLoopGenome):
            compute = genome.num_block_calls
        else:
            compute = _num_block_calls(genome, context.denoising_steps)
    result = Evaluation(
        reward=float(reward),
        compute=float(compute),
        metadata=metadata,
        provenance={**_json_safe(provenance), **_json_safe(returned_provenance)},
    )
    if not math.isfinite(result.reward):
        raise ValueError(f"evaluator returned non-finite reward {result.reward!r}")
    if not math.isfinite(result.compute) or result.compute < 0:
        raise ValueError(f"evaluator returned invalid compute {result.compute!r}")
    return result


#: Evaluation-config keys that change only latency or memory.  Resume compares
#: evaluator provenance without them, as ``run_search.config_fingerprint``
#: leaves them out of the run fingerprint.
LATENCY_ONLY_CONFIG_KEYS = frozenset(
    {
        "torch_compile",
        "torch_compile_mode",
        "torch_compile_cache_dir",
        "rae_prompt_cache_dir",
        "pixelumm_offload_und",
        "pixelumm_grad_checkpoint",
        "hidream_grad_checkpoint",
        "hidream_split_cfg",
        "rae_offload_llm",
        "workers_per_device",
        "rae_adapt_checkpoint_policy",
        "rae_adapt_checkpoint_budget_gib",
        "rae_adapt_activation_mib_per_call",
    }
)


def _resume_comparable(value: Any) -> Any:
    """Provenance without latency-only settings, for resume checks.

    Drops ``LATENCY_ONLY_CONFIG_KEYS`` from any nested ``config`` and reduces a
    worker pool's layout to its distinct devices, so a run can resume with
    a different ``workers_per_device`` (or checkpoint policy) but not on other
    GPUs or with another scorer.
    """

    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if key == "worker_count":
                continue
            if key == "devices" and isinstance(item, (list, tuple)):
                result[key] = sorted({str(device) for device in item})
            elif key == "config" and isinstance(item, Mapping):
                result[key] = {
                    name: _resume_comparable(entry)
                    for name, entry in item.items()
                    if name not in LATENCY_ONLY_CONFIG_KEYS
                }
            else:
                result[key] = _resume_comparable(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_resume_comparable(item) for item in value]
    return value


def _evaluator_provenance(evaluator: Any) -> dict[str, Any]:
    value = getattr(evaluator, "provenance", None)
    if callable(value):
        value = value()
    if value is None:
        cls = type(evaluator)
        value = {"module": cls.__module__, "qualname": cls.__qualname__}
    # Runner evaluators keep model, prompt, scorer, and seed settings on a
    # small ``config``/``prompt_split`` object.  Include those values so a
    # checkpoint cannot silently reuse a score produced by another setup.
    if isinstance(value, Mapping):
        value = dict(value)
    else:
        value = {"value": value}
    config = getattr(evaluator, "config", None)
    if config is not None:
        config_value = config.to_dict() if callable(getattr(config, "to_dict", None)) else vars(config)
        value["config"] = _json_safe(config_value)
    prompt_split = getattr(evaluator, "prompt_split", None)
    if prompt_split is not None:
        split_value = prompt_split.to_dict() if callable(getattr(prompt_split, "to_dict", None)) else vars(prompt_split)
        value["prompt_split"] = _json_safe(split_value)
    return dict(_json_safe(value))


def _invoke_evaluator(
    evaluator: Any,
    genome: LoopGenome,
    context: EvaluationContext,
) -> Any:
    """Invoke the fixed protocol, while accepting simple one-argument dummies."""

    function = getattr(evaluator, "evaluate", evaluator)
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return function(genome, context)
    parameters = tuple(signature.parameters.values())
    if any(item.kind == inspect.Parameter.VAR_POSITIONAL for item in parameters):
        return function(genome, context)
    if any(item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters):
        return function(genome, context=context)
    positional = [
        item
        for item in parameters
        if item.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 2:
        return function(genome, context)
    if "context" in signature.parameters:
        return function(genome, context=context)
    return function(genome)


def _invoke_evaluator_many(
    evaluator: Any,
    genomes: Sequence[LoopGenome],
    context: EvaluationContext,
) -> Any:
    """Invoke an evaluator's optional batch method with compatibility shims."""

    function = getattr(evaluator, "evaluate_many", None)
    if function is None or not callable(function):
        raise AttributeError("evaluator does not implement evaluate_many")
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return function(genomes, context)
    parameters = tuple(signature.parameters.values())
    if any(item.kind == inspect.Parameter.VAR_POSITIONAL for item in parameters):
        return function(genomes, context)
    if any(item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters):
        return function(genomes, context=context)
    positional = [
        item
        for item in parameters
        if item.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 2:
        return function(genomes, context)
    if "context" in signature.parameters:
        return function(genomes, context=context)
    return function(genomes)


def _state_fingerprint(state: Mapping[str, Any] | None) -> str:
    """Return a stable cache identity for an adapter state tree."""

    return hashlib.sha256(_canonical_json(state or {}).encode("utf-8")).hexdigest()


def _invoke_adapt(
    evaluator: Any,
    genome: LoopGenome,
    context: EvaluationContext,
    *,
    parent_state: Mapping[str, Any] | None,
    parent_optimizer_state: Mapping[str, Any] | None,
    steps: int,
    learning_rate: float,
    weight_decay: float,
    grad_clip: float,
    seed: int,
) -> Any:
    """Call an evaluator's optional adaptation hook with compatibility shims."""

    function = getattr(evaluator, "adapt", None)
    if function is None or not callable(function):
        raise TypeError(
            "Lamarckian search requires evaluator.adapt(genome, context, ...); "
            f"{type(evaluator).__name__} does not implement it"
        )
    kwargs = {
        "parent_state": parent_state,
        "parent_optimizer_state": parent_optimizer_state,
        "steps": int(steps),
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "grad_clip": float(grad_clip),
        "seed": int(seed),
    }
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return function(genome, context, **kwargs)
    parameters = signature.parameters
    if any(item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters.values()):
        return function(genome, context, **kwargs)
    accepted = {
        key: value for key, value in kwargs.items() if key in parameters
    }
    positional = [
        item
        for item in parameters.values()
        if item.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 2:
        return function(genome, context, **accepted)
    if "context" in parameters:
        return function(genome, context=context, **accepted)
    return function(genome, **accepted)


def _invoke_evaluator_with_state(
    evaluator: Any,
    genome: LoopGenome,
    context: EvaluationContext,
    state: Mapping[str, Any] | None,
) -> Any:
    """Evaluate a learned adapter state without requiring one exact method name."""

    function = getattr(evaluator, "evaluate_with_state", None)
    if callable(function):
        try:
            signature = inspect.signature(function)
        except (TypeError, ValueError):
            return function(genome, context, state)
        params = signature.parameters
        if any(item.kind == inspect.Parameter.VAR_KEYWORD for item in params.values()):
            return function(genome, context, state=state)
        positional = [
            item
            for item in params.values()
            if item.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(positional) >= 3:
            return function(genome, context, state)
        if "context" in params and "state" in params:
            return function(genome, context=context, state=state)
        if "learned_state" in params:
            return function(genome, context, learned_state=state)
        if "adapter_state" in params:
            return function(genome, context, adapter_state=state)
        return function(genome, context)

    # A small convenience for adapters whose existing ``evaluate`` accepts a
    # state keyword.  We inspect before invoking so legacy two-argument
    # evaluators continue to receive exactly their old call shape.
    evaluate = getattr(evaluator, "evaluate", evaluator)
    try:
        signature = inspect.signature(evaluate)
    except (TypeError, ValueError):
        raise TypeError(
            "Lamarckian search requires evaluator.evaluate_with_state() or an "
            "evaluate(..., state=...) hook"
        )
    params = signature.parameters
    if "state" in params or any(
        item.kind == inspect.Parameter.VAR_KEYWORD for item in params.values()
    ):
        return evaluate(genome, context, state=state)
    for name in ("learned_state", "adapter_state"):
        if name in params:
            return evaluate(genome, context, **{name: state})
    raise TypeError(
        "Lamarckian search requires evaluator.evaluate_with_state() or an "
        "evaluate(..., state=...) hook"
    )


#: Per-job seconds model used only to order pool queues (longest first):
#: scoring is a fixed cost per evaluation, generation and each 4-update round
#: grow with block calls.  Fitted on RAEv2 phase timers (2026-10-27); a wrong
#: constant only makes the order less useful, never changes a result.
_JOB_COST_EVAL_FIXED_S = 19.4
_JOB_COST_EVAL_PER_CALL_S = 0.035
_JOB_COST_ROUND_FIXED_S = 1.2
_JOB_COST_ROUND_PER_CALL_S = 0.0325


def _predicted_job_cost(genome: LoopGenome, context: Any, steps: int) -> float:
    """Predicted seconds of one adapt(``steps``) + score job, for ordering."""

    try:
        calls = _num_block_calls(genome, int(getattr(context, "denoising_steps", 1) or 1))
    except (TypeError, ValueError):
        calls = 0
    rounds = max(0, int(steps)) / 4.0
    return (
        _JOB_COST_EVAL_FIXED_S
        + _JOB_COST_EVAL_PER_CALL_S * calls
        + rounds * (_JOB_COST_ROUND_FIXED_S + _JOB_COST_ROUND_PER_CALL_S * calls)
    )


def _normalize_adaptation_result(
    value: Any,
    *,
    parent_state: Mapping[str, Any] | None,
) -> tuple[Mapping[str, Any] | None, Mapping[str, Any] | None, Mapping[str, Any]]:
    """Normalize an adapter's result while keeping the search state opaque."""

    if value is None:
        return parent_state, None, {"effective_steps": 0, "losses": []}
    if isinstance(value, Mapping):
        state = value.get("state", value.get("learned_state", parent_state))
        optimizer = value.get("optimizer_state", value.get("optimizer"))
        losses = value.get("losses", value.get("training_losses", ()))
        metadata = value.get("metadata", {})
        effective = value.get("effective_steps", value.get("steps", len(losses or ())))
    else:
        state = getattr(value, "state", getattr(value, "learned_state", parent_state))
        optimizer = getattr(value, "optimizer_state", getattr(value, "optimizer", None))
        losses = getattr(value, "losses", getattr(value, "training_losses", ()))
        metadata = getattr(value, "metadata", {})
        effective = getattr(value, "effective_steps", getattr(value, "steps", len(losses or ())))
    if state is not None and not isinstance(state, Mapping):
        raise TypeError("adapter state must be a mapping or None")
    if optimizer is not None and not isinstance(optimizer, Mapping):
        raise TypeError("adapter optimizer state must be a mapping or None")
    if not isinstance(metadata, Mapping):
        raise TypeError("adapter metadata must be a mapping")
    try:
        loss_values = [float(item) for item in (losses or ())]
    except (TypeError, ValueError) as exc:
        raise TypeError("adapter losses must be a sequence of numbers") from exc
    if not all(math.isfinite(item) for item in loss_values):
        raise ValueError("adapter returned a non-finite adaptation loss")
    normalized_metadata = dict(_json_safe(metadata))
    normalized_metadata.setdefault("effective_steps", int(effective))
    normalized_metadata.setdefault("losses", loss_values)
    return (
        None if state is None else dict(_json_safe(state)),
        None if optimizer is None else dict(_json_safe(optimizer)),
        normalized_metadata,
    )


def _batch_results(raw: Any, genomes: Sequence[LoopGenome]) -> tuple[Any, ...]:
    """Normalize an ``evaluate_many`` result to the requested genome order.

    The primary contract is a sequence with exactly one item per input.  A
    mapping keyed by canonical genome identity is accepted as a small
    convenience for adapters that collect worker results asynchronously, but
    the coordinator still decides ordering and cache insertion.
    """

    count = len(genomes)
    if count == 1 and isinstance(raw, Mapping) and any(
        key in raw for key in ("reward", "quality", "score", "compute", "block_calls", "cost")
    ):
        return (raw,)
    if count == 1 and (
        isinstance(raw, Evaluation)
        or any(hasattr(raw, key) for key in ("reward", "quality", "score"))
    ):
        return (raw,)
    if isinstance(raw, Mapping):
        values: list[Any] = []
        for index, genome in enumerate(genomes):
            identity = _genome_identity(genome)
            candidates: tuple[Any, ...] = (
                identity,
                getattr(genome, "fingerprint", None),
                genome,
                index,
            )
            found = False
            for key in candidates:
                if key is not None:
                    try:
                        if key in raw:
                            values.append(raw[key])
                            found = True
                            break
                    except TypeError:
                        continue
            if not found:
                raise ValueError(
                    "evaluate_many mapping is missing result for genome "
                    f"{identity}"
                )
        return tuple(values)
    if isinstance(raw, (str, bytes)):
        raise TypeError("evaluate_many must return a sequence of evaluations")
    try:
        values = tuple(raw)
    except TypeError as exc:
        raise TypeError("evaluate_many must return a sequence of evaluations") from exc
    if len(values) != count:
        raise ValueError(
            "evaluate_many returned "
            f"{len(values)} results for {count} genomes"
        )
    return values


def _objective(value: Evaluation | EvaluatedGenome) -> tuple[float, float]:
    evaluation = value.evaluation if isinstance(value, EvaluatedGenome) else value
    return evaluation.reward, evaluation.compute


def dominates(
    left: Evaluation | EvaluatedGenome,
    right: Evaluation | EvaluatedGenome,
) -> bool:
    """Return whether ``left`` Pareto-dominates ``right``.

    Reward is maximized and compute is minimized.  NaN values are rejected at
    evaluation time, but this helper still treats them as non-dominating for
    defensive use with hand-authored values.
    """

    left_reward, left_compute = _objective(left)
    right_reward, right_compute = _objective(right)
    if not all(
        math.isfinite(float(item))
        for item in (left_reward, left_compute, right_reward, right_compute)
    ):
        return False
    no_worse = left_reward >= right_reward and left_compute <= right_compute
    strictly_better = left_reward > right_reward or left_compute < right_compute
    return no_worse and strictly_better


def pareto_front(
    values: Iterable[Evaluation | EvaluatedGenome],
) -> tuple[Evaluation | EvaluatedGenome, ...]:
    """Return a deterministic non-dominated subset in canonical order."""

    values = tuple(values)
    result: list[Evaluation | EvaluatedGenome] = []
    for index, value in enumerate(values):
        if any(dominates(other, value) for other_index, other in enumerate(values) if other_index != index):
            continue
        result.append(value)
    result.sort(
        key=lambda item: (
            -_objective(item)[0],
            _objective(item)[1],
            _genome_identity(item.genome) if isinstance(item, EvaluatedGenome) else "",
        )
    )
    return tuple(result)


def _anchor_adjusted(
    record: EvaluatedGenome, offset: float, *, generation: int
) -> EvaluatedGenome:
    """A survivor's selection value carried to ``generation`` without a re-score."""

    metadata = dict(record.evaluation.metadata)
    metadata["anchor_adjusted"] = True
    metadata["anchor_offset"] = float(offset)
    metadata["anchor_generation"] = int(generation)
    metadata["reward_before_anchor_adjustment"] = float(record.evaluation.reward)
    evaluation = Evaluation(
        reward=float(record.evaluation.reward) + float(offset),
        compute=record.evaluation.compute,
        metadata=metadata,
        provenance=record.evaluation.provenance,
    )
    return EvaluatedGenome(
        record.genome,
        evaluation,
        int(generation),
        record.cache_hit,
        record.context,
        record.learned_state,
        record.optimizer_state,
        record.adaptation,
    )


def _compute_tally(records: Iterable[EvaluatedGenome | None]) -> dict[str, float]:
    """Work done by freshly scored records (cache hits and anchor-adjusted
    survivors cost nothing): outer evaluations, images the outer reward scored,
    adapter updates, and block calls generated for those images.  Block calls
    of the inner loop are ``adapter_updates`` x adaptation batch x calls per
    image, which depends on the evaluator's batch size and is left to reports.
    """

    tally = {
        "outer_evaluations": 0,
        "outer_images": 0,
        "adapter_updates": 0,
        "block_calls_generated": 0.0,
    }
    for record in records:
        if record is None or record.cache_hit:
            continue
        metadata = record.evaluation.metadata
        if metadata.get("anchor_adjusted"):
            continue
        images = metadata.get("num_images")
        images = int(images) if isinstance(images, (int, float)) else 0
        metrics = metadata.get("metrics")
        per_image = (
            metrics.get("total_block_calls") if isinstance(metrics, Mapping) else None
        )
        if not isinstance(per_image, (int, float)):
            per_image = float(record.evaluation.compute)
        tally["outer_evaluations"] += 1
        tally["outer_images"] += images
        tally["block_calls_generated"] += float(per_image) * images
        steps = (record.adaptation or {}).get("effective_steps")
        if isinstance(steps, (int, float)):
            tally["adapter_updates"] += int(steps)
    return tally


def _best_mean_with_draws(
    records: Iterable[EvaluatedGenome], min_draws: int
) -> float | None:
    """Protocol §6 training-side metric: best pooled mean HPSv3 among archive
    genomes scored on ``min_draws`` or more seed blocks."""

    best: float | None = None
    for record in records:
        draws = record.evaluation.metadata.get("seed_draw_rewards")
        count = len(draws) if isinstance(draws, (list, tuple)) else 1
        if count >= min_draws and (best is None or record.evaluation.reward > best):
            best = float(record.evaluation.reward)
    return best


def compute_ledger(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Per-generation compute of a checkpoint in the protocol §4 units.

    Rows recorded live (``record_compute``) are returned as they are.  Older
    checkpoints (T1, ``record_compute`` off) are reconstructed from the archive:
    every seed draw is one outer evaluation of ``num_images`` images at the
    genome's block calls per image; under ``shuffle_seeds`` with parent
    re-scoring the first ``population_size`` (previous generation) evaluations
    of a generation are survivor re-scores (``rescore_inner_steps`` updates) and
    the rest are children (``inner_steps``).  Generation 0 also scores the
    baseline.  Wall time is not in old checkpoints; take it from upload times.
    """

    history = list(payload.get("history") or ())
    if history and all("compute_ledger" in row for row in history):
        return [
            {"generation": int(row["generation"]), **dict(row["compute_ledger"])}
            for row in history
        ]
    config = SearchConfig.from_dict(payload.get("config") or {})
    rescore = bool(config.shuffle_seeds and config.reevaluate_parents)
    inner = int(config.inner_steps)
    rescore_steps = inner if config.rescore_inner_steps is None else int(config.rescore_inner_steps)
    population = {int(row["generation"]): int(row["population_size"]) for row in history}
    rows: dict[int, dict[str, Any]] = {}

    def row_for(generation: int) -> dict[str, Any]:
        return rows.setdefault(
            generation,
            {
                "generation": generation,
                "outer_evaluations": 0,
                "outer_images": 0,
                "adapter_updates": 0,
                "block_calls_generated": 0.0,
            },
        )

    for raw in payload.get("archive") or ():
        record = EvaluatedGenome.from_dict(raw)
        metadata = record.evaluation.metadata
        images = metadata.get("num_images")
        images = int(images) if isinstance(images, (int, float)) else 0
        metrics = metadata.get("metrics")
        per_image = metrics.get("total_block_calls") if isinstance(metrics, Mapping) else None
        if not isinstance(per_image, (int, float)):
            per_image = float(record.evaluation.compute)
        for generation in _draw_generations(record):
            row = row_for(int(generation))
            row["outer_evaluations"] += 1
            row["outer_images"] += images
            row["block_calls_generated"] += float(per_image) * images
    baseline = payload.get("baseline")
    if baseline:
        record = EvaluatedGenome.from_dict(baseline)
        images = record.evaluation.metadata.get("num_images")
        images = int(images) if isinstance(images, (int, float)) else 0
        row = row_for(0)
        row["outer_evaluations"] += 1
        row["outer_images"] += images
        row["block_calls_generated"] += float(record.evaluation.compute) * images
    for generation, row in rows.items():
        survivors = population.get(generation - 1, 0) if rescore and generation > 0 else 0
        children = row["outer_evaluations"] - survivors - (1 if generation == 0 and baseline else 0)
        row["adapter_updates"] = max(0, children) * inner + survivors * rescore_steps
    return [rows[key] for key in sorted(rows)]


def _draw_generations(record: EvaluatedGenome | None) -> list[int]:
    """Generation (seed block) of each pooled draw of an archive record."""

    if record is None:
        return []
    metadata = record.evaluation.metadata
    draws = metadata.get("seed_draw_rewards")
    count = len(draws) if isinstance(draws, (list, tuple)) and draws else 1
    stored = metadata.get("seed_draw_generations")
    if isinstance(stored, (list, tuple)) and len(stored) == count:
        return [int(item) for item in stored]
    # Checkpoints written before ``seed_draw_generations`` existed: a
    # survivor is re-scored every generation it lives, so its draws are the
    # ``count`` generations ending at its last one (wrong only for the rare
    # genome that died and was bred again).
    last = int(record.generation)
    return list(range(last - count + 1, last + 1))


def _solve_linear(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (small dense systems)."""

    size = len(rhs)
    rows = [list(row) + [value] for row, value in zip(matrix, rhs)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda index: abs(rows[index][column]))
        if abs(rows[pivot][column]) < 1e-300:
            raise ValueError("singular block-offset system")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        lead = rows[column][column]
        for index in range(column + 1, size):
            factor = rows[index][column] / lead
            if factor:
                for inner in range(column, size + 1):
                    rows[index][inner] -= factor * rows[column][inner]
    solution = [0.0] * size
    for index in range(size - 1, -1, -1):
        total = rows[index][size] - sum(
            rows[index][inner] * solution[inner] for inner in range(index + 1, size)
        )
        solution[index] = total / rows[index][index]
    return solution


def block_offsets(
    records: Iterable[EvaluatedGenome], *, min_draws: int = 2
) -> dict[int, float]:
    """Per-generation seed-block shift of the fitness reward.

    Under seed shuffling every candidate scored in generation ``g`` shares
    that generation's seed block, which moves all of their scores together
    (sd ~0.2 HPSv3 on RAEv2, three times the per-genome noise).  A genome's
    pooled archive mean therefore depends on which blocks it happened to see.
    The shift is estimated from survivors (genomes with ``min_draws`` or more
    draws, i.e. scored on several blocks) with the two-way fixed-effects model
    ``draw = genome effect + block effect + noise``, solved exactly by least
    squares and centred to a draw-weighted mean of zero, so adjusted rewards
    stay on the raw scale.  Generations no survivor was scored on get 0.
    """

    survivors: list[tuple[list[float], list[int]]] = []
    for record in records:
        draws = record.evaluation.metadata.get("seed_draw_rewards")
        if not isinstance(draws, (list, tuple)) or len(draws) < max(2, int(min_draws)):
            continue
        generations = _draw_generations(record)
        survivors.append(([float(value) for value in draws], generations))
    generations = sorted({item for _, gens in survivors for item in gens})
    if len(generations) < 2:
        return {}
    index = {generation: position for position, generation in enumerate(generations)}
    size = len(generations)
    # Normal equations for the block effects after eliminating the genome
    # effects: n_g b_g - sum_{c in g} sum_{h in c} b_h / n_c
    #            = sum_{c in g} (x_cg - mean_c).
    matrix = [[0.0] * size for _ in range(size)]
    rhs = [0.0] * size
    counts = [0.0] * size
    for values, gens in survivors:
        mean = sum(values) / len(values)
        weight = 1.0 / len(values)
        for value, generation in zip(values, gens):
            row = index[generation]
            counts[row] += 1.0
            matrix[row][row] += 1.0
            rhs[row] += value - mean
            for other in gens:
                matrix[row][index[other]] -= weight
    # The system is singular along the constant vector (and per disconnected
    # component); a vanishing ridge pins those directions without moving the
    # connected solution, and the centring row fixes the overall level.
    for row in range(size):
        matrix[row][row] += 1e-9 * max(1.0, counts[row])
    matrix[-1] = list(counts)
    rhs[-1] = 0.0
    solution = _solve_linear(matrix, rhs)
    return {generation: solution[index[generation]] for generation in generations}


def archive_at_generation(
    records: Iterable[EvaluatedGenome], generation: int
) -> tuple[tuple[EvaluatedGenome, ...], dict[str, Any]]:
    """The fitness archive as it stood when generation ``generation`` finished.

    Under seed shuffling each archive record pools a genome's draws; keeping the
    draws scored in generations ``<= generation`` (``seed_draw_generations``)
    and dropping genomes with none gives the archive ``_merge_archive_record``
    had built by then, so ``pareto_front`` / ``block_adjusted_archive`` of the
    result are the fronts a run stopped at ``generation`` would have reported.

    The learned state is the record's final one.  That is the state at the
    cutoff when re-scores do not adapt (``rescore_inner_steps: 0``) and the
    genome was not bred again after the cutoff.  A genome that died and was bred
    again carries the newer lineage's state, which no longer matches its first
    birth's ``state_fingerprint``; when such a genome also has draws after the
    cutoff its state may postdate it, and it is listed in the report under
    ``state_after_rebirth`` (conservatively: the rebirth may predate the cutoff).
    """

    out: list[EvaluatedGenome] = []
    reborn: list[str] = []
    for record in records:
        metadata = dict(record.evaluation.metadata)
        draws = metadata.get("seed_draw_rewards")
        values = (
            [float(value) for value in draws]
            if isinstance(draws, (list, tuple)) and draws
            else [float(record.evaluation.reward)]
        )
        generations = _draw_generations(record)
        kept = [(v, g) for v, g in zip(values, generations) if g <= int(generation)]
        if not kept:
            continue
        birth = record.adaptation.get("birth") or record.adaptation
        born_as = birth.get("state_fingerprint") if isinstance(birth, Mapping) else None
        if (
            len(kept) < len(values)
            and born_as is not None
            and born_as != _state_fingerprint(record.learned_state)
        ):
            reborn.append(_genome_identity(record.genome))
        metadata["seed_draw_rewards"] = [v for v, _ in kept]
        metadata["seed_draws"] = len(kept)
        metadata["seed_draw_generations"] = [g for _, g in kept]
        metadata["reward_last_draw"] = kept[-1][0]
        metadata["archive_at_generation"] = int(generation)
        evaluation = Evaluation(
            reward=sum(v for v, _ in kept) / len(kept),
            compute=record.evaluation.compute,
            metadata=metadata,
            provenance=record.evaluation.provenance,
        )
        out.append(
            EvaluatedGenome(
                record.genome,
                evaluation,
                kept[-1][1],
                record.cache_hit,
                record.context,
                record.learned_state,
                record.optimizer_state,
                record.adaptation,
            )
        )
    return tuple(out), {"records": len(out), "state_after_rebirth": reborn}


def block_adjusted_archive(
    records: Iterable[EvaluatedGenome], *, min_draws: int = 2
) -> tuple[tuple[EvaluatedGenome, ...], dict[int, float]]:
    """Archive records with each draw net of its generation's block offset.

    The pooled reward becomes the mean of ``draw - offset[generation]`` over
    the genome's draws; the raw pooled mean stays in ``reward_raw_pooled``.
    Compute, state and every other field are unchanged, so ``pareto_front``
    of the result is the block-adjusted front.
    """

    records = tuple(records)
    offsets = block_offsets(records, min_draws=min_draws)
    adjusted: list[EvaluatedGenome] = []
    for record in records:
        metadata = dict(record.evaluation.metadata)
        draws = metadata.get("seed_draw_rewards")
        values = (
            [float(value) for value in draws]
            if isinstance(draws, (list, tuple)) and draws
            else [float(record.evaluation.reward)]
        )
        generations = _draw_generations(record)
        net = [value - offsets.get(generation, 0.0) for value, generation in zip(values, generations)]
        metadata["reward_raw_pooled"] = float(record.evaluation.reward)
        metadata["reward_aggregation"] = "block_adjusted_mean_over_seed_draws"
        metadata["block_offsets_applied"] = [offsets.get(generation, 0.0) for generation in generations]
        evaluation = Evaluation(
            reward=sum(net) / len(net),
            compute=record.evaluation.compute,
            metadata=metadata,
            provenance=record.evaluation.provenance,
        )
        adjusted.append(
            EvaluatedGenome(
                record.genome,
                evaluation,
                record.generation,
                record.cache_hit,
                record.context,
                record.learned_state,
                record.optimizer_state,
                record.adaptation,
            )
        )
    return tuple(adjusted), offsets


def _epsilon_dominates(
    left: EvaluatedGenome, right: EvaluatedGenome, compute_epsilon: float
) -> bool:
    """``dominates`` with ``compute_epsilon`` of compute slack for ``left``.

    Every domination still needs a strictly higher reward, or an equal reward
    at strictly lower compute, so the relation stays acyclic and
    ``_non_dominated_sort`` always finds a non-empty front.
    """

    if not compute_epsilon:
        return dominates(left, right)
    left_reward, left_compute = _objective(left)
    right_reward, right_compute = _objective(right)
    if not all(
        math.isfinite(float(item))
        for item in (left_reward, left_compute, right_reward, right_compute)
    ):
        return False
    if left_compute > right_compute + compute_epsilon:
        return False
    return left_reward > right_reward or (
        left_reward == right_reward and left_compute < right_compute
    )


def _non_dominated_sort(
    values: Sequence[EvaluatedGenome], *, compute_epsilon: float = 0.0
) -> list[list[EvaluatedGenome]]:
    remaining = list(values)
    fronts: list[list[EvaluatedGenome]] = []
    while remaining:
        front = [
            value
            for value in remaining
            if not any(
                _epsilon_dominates(other, value, compute_epsilon)
                for other in remaining
                if other is not value
            )
        ]
        if not front:
            front = [remaining[0]]
        fronts.append(front)
        front_ids = {id(value) for value in front}
        remaining = [value for value in remaining if id(value) not in front_ids]
    return fronts


def _crowding_distance(front: Sequence[EvaluatedGenome]) -> dict[str, float]:
    distances = {_genome_identity(item.genome): 0.0 for item in front}
    if len(front) <= 2:
        return {key: float("inf") for key in distances}
    # Both objectives use the same positive normalized spacing.  Reward is
    # maximized during dominance checks, but spacing is independent of the
    # direction in which an objective is optimized.
    for attribute in ("reward", "compute"):
        ordered = sorted(front, key=lambda item: getattr(item.evaluation, attribute))
        low = getattr(ordered[0].evaluation, attribute)
        high = getattr(ordered[-1].evaluation, attribute)
        distances[_genome_identity(ordered[0].genome)] = float("inf")
        distances[_genome_identity(ordered[-1].genome)] = float("inf")
        span = high - low
        if span == 0:
            continue
        for index in range(1, len(ordered) - 1):
            if math.isinf(distances[_genome_identity(ordered[index].genome)]):
                continue
            before = getattr(ordered[index - 1].evaluation, attribute)
            after = getattr(ordered[index + 1].evaluation, attribute)
            distances[_genome_identity(ordered[index].genome)] += (after - before) / span
    return distances


def _select_next(
    values: Sequence[EvaluatedGenome],
    size: int,
    *,
    elite_size: int = 0,
    compute_epsilon: float = 0.0,
) -> tuple[EvaluatedGenome, ...]:
    unique: dict[str, EvaluatedGenome] = {}
    for value in values:
        unique.setdefault(_genome_identity(value.genome), value)
    fronts = _non_dominated_sort(
        tuple(unique.values()), compute_epsilon=compute_epsilon
    )
    selected: list[EvaluatedGenome] = []
    if elite_size:
        # Preserve explicit reward elites across generations.  NSGA-II front
        # filling below still supplies the compute-efficient alternatives.
        elites = sorted(
            unique.values(),
            key=lambda item: (-item.reward, item.compute, _genome_identity(item.genome)),
        )[: min(int(elite_size), size)]
        selected.extend(elites)
        elite_ids = {_genome_identity(item.genome) for item in elites}
        fronts = [
            [item for item in front if _genome_identity(item.genome) not in elite_ids]
            for front in fronts
        ]
        fronts = [front for front in fronts if front]
    for front in fronts:
        if len(selected) + len(front) <= size:
            selected.extend(
                sorted(front, key=lambda item: _genome_identity(item.genome))
            )
            continue
        distances = _crowding_distance(front)
        selected.extend(
            sorted(
                front,
                key=lambda item: (
                    -distances[_genome_identity(item.genome)],
                    _genome_identity(item.genome),
                ),
            )[: size - len(selected)]
        )
        break
    return tuple(selected[:size])


def _repair_loops(
    loops: Iterable[SegmentLoop],
    config: SearchConfig,
    *,
    rng: random.Random | None = None,
    num_steps: int | None = None,
) -> tuple[SegmentLoop, ...]:
    """Canonicalize and budget-repair an arbitrary operator output.

    ``num_steps`` selects the per-step budget under variable-K search: the
    global ceiling is shared by every step, so a longer schedule gets a
    proportionally smaller per-step allowance.  ``None`` keeps the historical
    fixed-K budget derived from ``config.denoising_steps``.

    A deterministic call (the default) visits candidates in canonical block
    order, which is useful for seed construction and checkpoint reproducibility.
    Genetic operators pass their generation RNG so conflicting candidates are
    considered in a shuffled order before the final canonical sort.  That
    avoids making the left side of the transformer win every overlap repair
    while preserving the exact repair-invariant seed contract.
    """

    candidates: list[SegmentLoop] = []
    for raw in loops:
        start = max(0, min(config.num_blocks - 1, int(raw.start)))
        end = max(0, min(config.num_blocks - 1, int(raw.end)))
        if start > end:
            start, end = end, start
        extra = max(0, min(config.max_traversals, int(raw.extra_repeats)))
        if not extra:
            continue
        if config.stage_ranges:
            # A loop crossing a stage boundary is not meaningful for a
            # multi-stream transformer.  Split it into contiguous stage-local
            # segments with the same repeat count; this preserves the exact
            # extra block-call budget while keeping every installed wrapper
            # valid for its stage.
            for stage_start, stage_end in config.stage_ranges:
                part_start = max(start, stage_start)
                part_end = min(end, stage_end)
                if part_start <= part_end:
                    candidates.append(SegmentLoop(part_start, part_end, extra))
        else:
            candidates.append(SegmentLoop(start, end, extra))
    candidates.sort(key=lambda item: (item.start, item.end, item.extra_repeats))
    if rng is not None and len(candidates) > 1:
        rng.shuffle(candidates)

    per_step_budget = (
        config.effective_max_block_calls_per_step
        if num_steps is None
        else config.max_block_calls_per_step_for(num_steps)
    )
    remaining_extra_calls = per_step_budget - config.num_blocks
    accepted: list[SegmentLoop] = []
    for candidate in candidates:
        if len(accepted) >= config.max_loops or remaining_extra_calls <= 0:
            break
        if any(
            candidate.start <= existing.end and candidate.end >= existing.start
            for existing in accepted
        ):
            continue
        max_extra = min(
            candidate.extra_repeats,
            remaining_extra_calls // candidate.length,
        )
        if max_extra <= 0:
            continue
        accepted.append(SegmentLoop(candidate.start, candidate.end, max_extra))
        remaining_extra_calls -= candidate.length * max_extra
    accepted.sort(key=lambda item: (item.start, item.end, item.extra_repeats))
    return tuple(accepted)


def _repair_genome(
    genome: Genome,
    config: SearchConfig,
    *,
    rng: random.Random | None = None,
) -> Genome:
    """Repair a variable-K candidate into the feasible search space.

    Repair is preferred over rejection so a useful loop program is not thrown
    away just because its K drifted out of range or its total cost crept over
    the global ceiling.  Three passes run in order, each deterministic given
    ``rng``:

    1. K is clamped into ``[min_num_steps, max_num_steps]`` by resampling, so
       the program's shape in normalized diffusion time is preserved.
    2. K is reduced further if even the no-loop cost at that K exceeds the
       global ceiling -- no amount of loop pruning could rescue it.
    3. Loops are pruned per step and then, if the aggregate still exceeds the
       ceiling, greedily from the most expensive loops (latest step first),
       which keeps the early, generally more consequential timesteps intact.
    """

    if not isinstance(genome, TimeSpecificLoopGenome):
        return genome
    if not config.evolve_num_steps:
        # Fixed K: per-step repair alone keeps the total within budget when
        # each step's allowance is its even share of the total.  A relaxed
        # per-step limit needs the aggregate pass as well.
        if config.max_extra_block_calls_per_step is None:
            return genome
        ceiling = config.effective_max_total_block_calls
        steps = genome.num_steps
        repair_steps = None
    else:
        genome = _clamp_num_steps(genome, config)
        ceiling = config.global_max_total_block_calls
        affordable_steps = max(config.min_num_steps, ceiling // max(1, config.num_blocks))
        if genome.num_steps > affordable_steps:
            genome = resample_genome(genome, min(config.max_num_steps, affordable_steps))
        steps = genome.num_steps
        repair_steps = steps

    schedules = [
        _make_genome(
            config.num_blocks,
            _repair_loops(_loops(schedule), config, rng=rng, num_steps=repair_steps),
        )
        for schedule in genome.step_genomes
    ]

    def total(values: Sequence[LoopGenome]) -> int:
        return sum(item.num_block_calls for item in values)

    # Greedy aggregate pruning.  Later steps and longer/heavier loops go
    # first; ties break on the loop's canonical position so the choice does
    # not depend on dictionary or float ordering.
    while total(schedules) > ceiling:
        best: tuple[tuple[int, int, int, int], int, int] | None = None
        for index in range(len(schedules) - 1, -1, -1):
            for loop_index, loop in enumerate(_loops(schedules[index])):
                key = (
                    loop.length * loop.extra_repeats,
                    index,
                    -loop.start,
                    -loop.end,
                )
                if best is None or key > best[0]:
                    best = (key, index, loop_index)
        if best is None:
            break
        _, step_index, loop_index = best
        loops = list(_loops(schedules[step_index]))
        del loops[loop_index]
        schedules[step_index] = _make_genome(config.num_blocks, loops)
    return _make_time_genome(schedules, config, num_steps=steps)


def _sample_num_steps(
    current: int, config: SearchConfig, rng: random.Random
) -> int:
    """Propose a new K for ``current`` under the configured K-mutation.

    A rare uniform re-draw provides long-range exploration; otherwise a small
    weighted DeltaK keeps the population walking the K axis.  Clamping can
    make the proposal a no-op at the range boundaries, which is intended: the
    alternative (resampling until K changes) would bias K away from 1 and 50.
    """

    if config.num_steps_random_reset_rate > 0.0 and (
        rng.random() < config.num_steps_random_reset_rate
    ):
        return rng.randint(config.min_num_steps, config.max_num_steps)
    weights = config.num_steps_delta_weights or SearchConfig._DEFAULT_NUM_STEPS_DELTA_WEIGHTS
    deltas = sorted(weights)
    delta = rng.choices(deltas, weights=[weights[key] for key in deltas], k=1)[0]
    return max(config.min_num_steps, min(config.max_num_steps, current + int(delta)))


def crossover_genomes(
    left: Genome,
    right: Genome,
    rng: random.Random | None = None,
    *,
    config: SearchConfig | None = None,
) -> tuple[Genome, Genome]:
    """Crossover two genomes.

    Static inputs retain the original segment-list crossover for compatibility.
    Time-specific inputs use one point over their C-order ``(step, block)``
    repeat chromosome, matching the flat GA representation in the rest of the
    repository.  Each resulting timestep is decoded and repaired independently.
    """

    if left.num_blocks != right.num_blocks:
        raise ValueError("cannot crossover genomes with different num_blocks")
    config = config or SearchConfig(num_blocks=left.num_blocks)
    rng = rng or random.Random()

    if isinstance(left, TimeSpecificLoopGenome) or isinstance(
        right, TimeSpecificLoopGenome
    ):
        if config.evolve_num_steps:
            # K is inherited whole from one parent, chosen 50/50.  Averaging
            # would invent a K neither parent was ever evaluated at and would
            # collapse the population's K diversity within a few generations.
            first_parent = _as_time_specific(left, config)
            second_parent = _as_time_specific(right, config)
            steps = rng.choice([first_parent.num_steps, second_parent.num_steps])
            # Both chromosomes must be on the same time grid before a flat
            # one-point cut is meaningful at all.
            first_parent = resample_genome(first_parent, steps)
            second_parent = resample_genome(second_parent, steps)
        elif isinstance(left, TimeSpecificLoopGenome) and isinstance(
            right, TimeSpecificLoopGenome
        ):
            if left.num_steps != right.num_steps:
                raise ValueError("cannot crossover genomes with different num_steps")
            steps = left.num_steps
            first_parent = left
            second_parent = right
        else:
            steps = config.denoising_steps
            first_parent = TimeSpecificLoopGenome(
                left,
                num_steps=steps,
                num_blocks=config.num_blocks,
            )
            second_parent = TimeSpecificLoopGenome(
                right,
                num_steps=steps,
                num_blocks=config.num_blocks,
            )
        if not config.evolve_num_steps and steps != config.denoising_steps:
            raise ValueError(
                f"time-specific genome has num_steps={steps}, expected "
                f"{config.denoising_steps}"
            )
        flat_left = first_parent.flat_repeats
        flat_right = second_parent.flat_repeats
        cut = rng.randrange(len(flat_left) + 1)
        raw_first = flat_left[:cut] + flat_right[cut:]
        raw_second = flat_right[:cut] + flat_left[cut:]

        def decode(values: tuple[int, ...]) -> TimeSpecificLoopGenome:
            rows = TimeSpecificLoopGenome._repeat_rows(
                values, num_steps=steps, num_blocks=config.num_blocks
            )
            repaired = tuple(
                _make_genome(
                    config.num_blocks,
                    _repair_loops(
                        TimeSpecificLoopGenome._loops_from_repeats(row),
                        config,
                        rng=rng,
                        num_steps=steps if config.evolve_num_steps else None,
                    ),
                )
                for row in rows
            )
            child = _make_time_genome(repaired, config, num_steps=steps)
            # Under fixed K this is a no-op unless the per-step limit is
            # relaxed (see ``max_extra_block_calls_per_step``).
            return _repair_genome(child, config, rng=rng)

        return decode(raw_first), decode(raw_second)

    left_loops = list(_loops(left))
    right_loops = list(_loops(right))
    left_cut = rng.randrange(len(left_loops) + 1)
    right_cut = rng.randrange(len(right_loops) + 1)
    first = _repair_loops(
        left_loops[:left_cut] + right_loops[right_cut:], config, rng=rng
    )
    second = _repair_loops(
        right_loops[:right_cut] + left_loops[left_cut:], config, rng=rng
    )
    return _make_genome(left.num_blocks, first), _make_genome(left.num_blocks, second)


def mutate_genome(
    genome: Genome,
    rng: random.Random | None = None,
    *,
    config: SearchConfig | None = None,
    num_steps: int | None = None,
) -> Genome:
    """Apply one feasible mutation and repair it into valid loop space.

    Each operation offers all of its locally meaningful directions before a
    direction is sampled.  In particular, ``resize`` includes one-block
    shrink and one-block expand variants on both boundaries.  The candidates
    are tried in a seeded-random order and compared with the parent after
    repair, so an overlap or budget clip cannot silently turn an otherwise
    feasible mutation into an identity.  Returning the parent is reserved for
    configurations whose search space contains no other genome (for example,
    an identity-only zero-extra-call budget).
    """

    config = config or SearchConfig(num_blocks=genome.num_blocks)
    rng = rng or random.Random()
    if genome.num_blocks != config.num_blocks:
        raise ValueError(
            f"genome has num_blocks={genome.num_blocks}, expected {config.num_blocks}"
        )
    if isinstance(genome, TimeSpecificLoopGenome):
        # Mutate one timestep's segment representation.  This is equivalent
        # to changing one local region of the flattened chromosome while
        # retaining the structural segment repair used by the static mode.
        if not config.evolve_num_steps and genome.num_steps != config.denoising_steps:
            raise ValueError(
                f"time-specific genome has num_steps={genome.num_steps}, expected "
                f"{config.denoising_steps}"
            )
        steps = genome.num_steps
        parent_identity = _genome_identity(genome)
        child: TimeSpecificLoopGenome = genome
        order = list(range(steps))
        rng.shuffle(order)
        for step in order:
            mutated = mutate_genome(
                genome.genome_at(step),
                rng,
                config=config,
                num_steps=steps if config.evolve_num_steps else None,
            )
            if _genome_identity(mutated) == genome.genome_at(step).identity:
                continue
            schedules = list(genome.step_genomes)
            schedules[step] = mutated
            candidate = _make_time_genome(schedules, config, num_steps=steps)
            if _genome_identity(candidate) != parent_identity:
                child = candidate
                break
        if not config.evolve_num_steps:
            # A no-op unless max_extra_block_calls_per_step relaxes the
            # per-step share, in which case the total still has to bind.
            return _repair_genome(child, config, rng=rng)
        # ORDER MATTERS: loop mutations act on the parent's own time grid
        # first, then K changes, then the child is resampled onto its new
        # grid, then repaired.  Mutating loops after a K change would apply
        # the loop operator to freshly duplicated (not yet differentiated)
        # timesteps, which wastes the mutation.
        if rng.random() < config.num_steps_mutation_rate:
            target = _sample_num_steps(steps, config, rng)
            if target != child.num_steps:
                # Resampling copies each new timestep from its nearest
                # neighbour rather than initializing it randomly; later
                # generations differentiate the duplicates.
                child = resample_genome(child, target)
        return _repair_genome(child, config, rng=rng)

    parent = _make_genome(genome.num_blocks, _loops(genome))
    parent_identity = _genome_identity(parent)
    loops = list(_loops(parent))
    # Under variable K the per-step allowance depends on the schedule length
    # the mutated step belongs to, so operator feasibility is decided against
    # that budget rather than the configured default.
    per_step_budget = (
        config.effective_max_block_calls_per_step
        if num_steps is None
        else config.max_block_calls_per_step_for(num_steps)
    )

    # Store raw operator outputs.  Repair is deliberately applied separately
    # to each candidate: a shuffled repair order should affect which
    # conflicting segment survives, never which candidate is attempted next.
    candidates: dict[str, list[list[SegmentLoop]]] = {
        "add": [],
        "remove": [],
        "move": [],
        "resize": [],
        "repeat": [],
    }

    if (
        loops
        and config.max_loops > len(loops)
        and config.max_traversals > 0
        and per_step_budget > config.num_blocks
    ):
        # A short random sample gives the usual broad mutation distribution.
        # The singleton fallback below guarantees that an add remains
        # discoverable even when most random segments overlap existing loops.
        add_draws = min(32, max(1, config.num_blocks * config.num_blocks))
        for _ in range(add_draws):
            start = rng.randrange(config.num_blocks)
            end = rng.randrange(start, config.num_blocks)
            extra = rng.randint(1, config.max_traversals)
            candidates["add"].append(loops + [SegmentLoop(start, end, extra)])
        positions = list(range(config.num_blocks))
        rng.shuffle(positions)
        for position in positions:
            candidates["add"].append(loops + [SegmentLoop(position, position, 1)])
    elif (
        not loops
        and config.max_loops > 0
        and config.max_traversals > 0
        and per_step_budget > config.num_blocks
    ):
        # Identity has no existing operation site, so add is its only direct
        # mutation.  Enumerating single blocks makes the feasible case
        # independent of a lucky random segment draw.
        positions = list(range(config.num_blocks))
        rng.shuffle(positions)
        for position in positions:
            candidates["add"].append([SegmentLoop(position, position, 1)])

    for index in range(len(loops)):
        removed = loops[:index] + loops[index + 1 :]
        candidates["remove"].append(removed)

        loop = loops[index]
        for shift in (-1, 1):
            start = loop.start + shift
            end = loop.end + shift
            if 0 <= start <= end < config.num_blocks:
                moved = list(loops)
                moved[index] = SegmentLoop(start, end, loop.extra_repeats)
                candidates["move"].append(moved)

        # Resize is symmetric: shrink either side when the segment has more
        # than one block, and expand either side when the block range allows
        # it.  Repair handles conflicts with neighbouring segments.
        if loop.start < loop.end:
            shrunk_left = list(loops)
            shrunk_left[index] = SegmentLoop(
                loop.start + 1, loop.end, loop.extra_repeats
            )
            candidates["resize"].append(shrunk_left)
            shrunk_right = list(loops)
            shrunk_right[index] = SegmentLoop(
                loop.start, loop.end - 1, loop.extra_repeats
            )
            candidates["resize"].append(shrunk_right)
        if loop.start > 0:
            expanded_left = list(loops)
            expanded_left[index] = SegmentLoop(
                loop.start - 1, loop.end, loop.extra_repeats
            )
            candidates["resize"].append(expanded_left)
        if loop.end + 1 < config.num_blocks:
            expanded_right = list(loops)
            expanded_right[index] = SegmentLoop(
                loop.start, loop.end + 1, loop.extra_repeats
            )
            candidates["resize"].append(expanded_right)

        for delta in (-1, 1):
            extra = loop.extra_repeats + delta
            if 0 <= extra <= config.max_traversals:
                repeated = list(loops)
                repeated[index] = SegmentLoop(loop.start, loop.end, extra)
                candidates["repeat"].append(repeated)

    operations = list(candidates)
    rng.shuffle(operations)
    for operation in operations:
        variants = candidates[operation]
        rng.shuffle(variants)
        for raw in variants:
            repaired = _repair_loops(raw, config, rng=rng, num_steps=num_steps)
            candidate = _make_genome(genome.num_blocks, repaired)
            if _genome_identity(candidate) != parent_identity:
                return candidate
    return parent


class DummyEvaluator:
    """Deterministic model-free evaluator for local search iteration.

    The score is a smooth proxy for ImageReward.  It rewards a configurable
    set of useful block positions while charging a small loop-length penalty,
    making it suitable for testing Pareto behavior without model weights.
    """

    def __init__(
        self,
        *,
        num_blocks: int = 28,
        baseline_steps: int = 50,
        target_blocks: Iterable[int] | None = None,
        seed: int = 0,
    ) -> None:
        self.num_blocks = int(num_blocks)
        self.baseline_steps = int(baseline_steps)
        self.seed = int(seed)
        self.target_blocks = frozenset(
            int(item)
            for item in (target_blocks if target_blocks is not None else (4, 8, 12, 16, 20, 24))
        )
        self.provenance = {
            "evaluator": "dummy-loop-v1",
            "num_blocks": self.num_blocks,
            "baseline_steps": self.baseline_steps,
            "target_blocks": sorted(self.target_blocks),
            "seed": self.seed,
        }

    def evaluate(self, genome: Genome, context: EvaluationContext) -> Evaluation:
        calls = _num_block_calls(genome, context.denoising_steps)
        gain = 0.0
        for schedule in _step_genomes(genome, context.denoising_steps):
            for loop in _loops(schedule):
                target_hits = sum(
                    block in self.target_blocks
                    for block in range(loop.start, loop.end + 1)
                )
                gain += 0.004 * target_hits * loop.extra_repeats
                gain -= 0.0005 * loop.length * loop.extra_repeats
        # A 50-step no-loop baseline has a modest advantage from denoising
        # time; loops can win when they spend the same block-call budget well.
        step_signal = 0.001 * math.log1p(context.denoising_steps)
        reward = 0.35 + step_signal + gain
        return Evaluation(
            reward=reward,
            compute=float(calls),
            metadata={"metric": "dummy_image_reward_proxy", "split": context.split},
            provenance=self.provenance,
        )


@dataclass
class _RunState:
    rng: random.Random
    cache: EvaluationCache
    generation: int
    population: tuple[LoopGenome, ...]
    population_records: tuple[EvaluatedGenome, ...]
    archive: dict[str, EvaluatedGenome]
    history: list[Mapping[str, Any]]
    baseline: EvaluatedGenome | None
    cache_hits: int = 0
    cache_misses: int = 0
    budget_exhausted: bool = False
    # Reference-delta mode: generation -> the unlooped reference's score on
    # that generation's seed block.  Persisted so a resumed run never rescored
    # a finished generation's reference.
    reference_rewards: dict[int, dict[str, Any]] = field(default_factory=dict)
    # Fixed-block (seed offset 0) reference score, for the baseline record.
    fixed_reference: dict[str, Any] | None = None
    # Compute ledger and stop-rule state (``record_compute`` / ``stop_*``),
    # persisted in the checkpoint so a resumed run keeps counting and stops at
    # the same boundary.  ``wall_seconds`` sums this process's and every earlier
    # attempt's time between generation boundaries (not the downtime between).
    economy: dict[str, Any] = field(default_factory=dict)
    # ``inheritance: shared``: the current backbone's state tree, its optimizer
    # snapshot, step/sample counters and the last generation's training summary.
    shared: dict[str, Any] = field(default_factory=dict)
    # Not persisted: records scored in the generation being recorded, extra
    # history columns for it, and the monotonic clock at the last boundary.
    generation_records: tuple[Any, ...] = ()
    history_extras: dict[str, Any] = field(default_factory=dict)
    clock: float | None = None


class EvolutionarySearch:
    """Seeded GA with NSGA-II-style Pareto selection and checkpoint resume."""

    CHECKPOINT_VERSION = 1

    def __init__(
        self,
        config: SearchConfig | Mapping[str, Any] | None = None,
        evaluator: Evaluator | Callable[..., Any] | None = None,
        *,
        holdout_evaluator: Evaluator | Callable[..., Any] | None = None,
        initial_population: Iterable[LoopGenome] | None = None,
        genome_factory: Callable[[random.Random, SearchConfig], LoopGenome] | None = None,
    ) -> None:
        if config is None:
            config = SearchConfig()
        elif isinstance(config, Mapping):
            config = SearchConfig.from_dict(config)
        if not isinstance(config, SearchConfig):
            raise TypeError("config must be SearchConfig or a mapping")
        if config.inheritance == "shared":
            from jello.search.shared_backbone import SharedSettings

            # Fail before generation 0's evaluations, not after them.
            SharedSettings.from_mapping(config.shared).resolved_state_dir()
        self.config = config
        self.evaluator = evaluator or DummyEvaluator(
            num_blocks=config.num_blocks,
            baseline_steps=config.baseline_steps,
            seed=config.seed,
        )
        self.holdout_evaluator = holdout_evaluator
        self.initial_population = tuple(initial_population or ())
        self.genome_factory = genome_factory
        # Wall seconds before ``run`` that the GPU-h stop rule also charges
        # (``count_setup_since``); zero unless a runner sets it.
        self._setup_seconds = 0.0

    def count_setup_since(self, epoch: float) -> None:
        """Charge the wall time since ``epoch`` (unix seconds, e.g. the run
        manifest's creation) to generation 0 of a fresh run, so the stop rule's
        GPU-h matches protocol §4's 8 x wall time from the run_manifest timestamps."""

        self._setup_seconds = max(0.0, time.time() - float(epoch))

    def _stateful_enabled(self) -> bool:
        """Whether this search should run the Lamarckian inner loop."""

        return self.config.inheritance != "reset" or self.config.inner_steps > 0

    def _shared_mode(self) -> bool:
        """``inheritance: shared``: one backbone for the population (:mod:`jello.search.shared_backbone`)."""

        return self.config.inheritance == "shared"

    def _parent_receipt(
        self, state: _RunState, parent: EvaluatedGenome | None, *, rescore: bool = False
    ) -> tuple[Mapping[str, Any] | None, Mapping[str, Any] | None]:
        """``(learned state, optimizer state)`` a candidate starts its inner loop from.

        ``rescore``: ``parent`` is the surviving individual itself, re-scored on a
        new seed block.  Under ``baldwinian`` it keeps its OWN learned state (that
        is not inheritance); only children start from the neutral init.  Without
        this a baldwinian re-score with ``rescore_inner_steps: 0`` would score the
        unadapted model.
        """

        if self._shared_mode():
            # Every genome gets the current backbone; generation 0 gets the warm
            # start's adapters, or the adapters' init.  Gates stay at 1.
            from jello.search.shared_backbone import backbone_state

            return state.shared.get("state") or backbone_state(self._warm_start(True)), None
        if rescore and parent is not None and self.config.inheritance == "baldwinian":
            return parent.learned_state, parent.optimizer_state
        inherit = self.config.inheritance == "lamarckian"
        parent_state = parent.learned_state if inherit and parent else self._warm_start(inherit)
        parent_optimizer = parent.optimizer_state if inherit and parent else None
        return parent_state, parent_optimizer

    def _archive_stateful(self, state: _RunState, record: EvaluatedGenome) -> None:
        identity = _genome_identity(record.genome)
        if self._shared_mode():
            # Draws under different backbones are not comparable; the latest
            # (most trained) one stands for the genome.
            state.archive[identity] = record
        elif self.config.shuffle_seeds:
            state.archive[identity] = self._merge_archive_record(
                state.archive.get(identity), record
            )
        else:
            state.archive.setdefault(identity, record)

    def _seed_offset(self, generation: int) -> int:
        """Seed-block shift for one generation of the fitness split.

        The block index is position ``generation`` of a deterministic
        permutation of ``range(seed_shuffle_pool)`` derived from
        ``config.seed``: sampling without replacement means a run walks
        ``seed_shuffle_pool`` distinct draws before any is reused, and
        deriving the permutation from the run seed keeps a resumed run on the
        same schedule of draws as the original.
        """

        if not self.config.shuffle_seeds:
            return 0
        pool = int(self.config.seed_shuffle_pool)
        index = int(generation)
        if index < 0:
            # Baseline records carry generation -1 and belong to the fixed
            # reference block.
            return 0
        cycle, position = divmod(index, pool)
        rng = random.Random(f"loop_dit_seed_shuffle:{int(self.config.seed)}:{cycle}")
        order = list(range(pool))
        rng.shuffle(order)
        return order[position] * int(self.config.seed_shuffle_stride)

    def _context(
        self, *, split: str, denoising_steps: int, generation: int | None = None
    ) -> EvaluationContext:
        # The concrete PixArt adapter uses train/heldout prompt names.  Keep
        # the search's baseline/fitness distinction in cache provenance while
        # passing the adapter-compatible split here.
        adapter_split = "heldout" if split in {"holdout", "heldout"} else "train"
        if split == "fitness" and self.config.evolve_num_steps:
            # The total ceiling is global (K-independent); the per-step
            # allowance is the share of that ceiling this K is entitled to.
            max_total = self.config.global_max_total_block_calls
            max_per_step = self.config.max_block_calls_per_step_for(denoising_steps)
        elif split == "fitness":
            max_total = self.config.effective_max_total_block_calls
            max_per_step = self.config.effective_max_block_calls_per_step
        else:
            max_total = None
            max_per_step = None
        # Only the fitness split shuffles: the baseline and the holdout are
        # comparison references and must stay on one fixed seed block.
        seed_offset = (
            self._seed_offset(generation)
            if split == "fitness" and generation is not None
            else 0
        )
        metadata: dict[str, Any] = {
            "cache_scope": self.config.cache_scope,
            "search_split": split,
        }
        if self.config.shuffle_seeds and split == "fitness":
            # Recorded so a frontier row says which draw it was scored on.
            metadata["seed_shuffle_generation"] = (
                None if generation is None else int(generation)
            )
        if (
            self.config.fitness_prompt_subset is not None
            and split == "fitness"
            and generation is not None
        ):
            # Positions into the evaluator's train split; the evaluator checks
            # the pool size against its own split.
            metadata["prompt_subset"] = self._prompt_subset(int(generation))
            metadata["prompt_pool"] = self.config.fitness_prompt_pool
        return EvaluationContext(
            denoising_steps=denoising_steps,
            split=adapter_split,
            baseline_steps=self.config.baseline_steps,
            batch_size=self.config.batch_size,
            cfg_rows=self.config.cfg_rows,
            max_block_calls_per_step=max_per_step,
            max_total_block_calls=max_total,
            seed_offset=seed_offset,
            metadata=metadata,
        )

    def _provenance(self, *, split: str) -> dict[str, Any]:
        return {
            "evaluator": _evaluator_provenance(
                self.evaluator if split == "fitness" else self.holdout_evaluator
            ),
            "split": split,
            "search_split": split,
            "batch_size": self.config.batch_size,
            "cfg_rows": self.config.cfg_rows,
        }

    def _new_cache(self, *, split: str) -> EvaluationCache:
        scope = self.config.cache_scope if split == "fitness" else f"{self.config.cache_scope}:holdout"
        return EvaluationCache(scope=scope, provenance=self._provenance(split=split))

    def _random_genome(self, rng: random.Random) -> Genome:
        if config_max_loops := self.config.max_loops:
            count = rng.randint(0, min(config_max_loops, self.config.num_blocks))
        else:
            count = 0
        loops: list[SegmentLoop] = []
        for _ in range(count * 4 + 1):
            if len(loops) >= count:
                break
            start = rng.randrange(self.config.num_blocks)
            end = rng.randrange(start, self.config.num_blocks)
            extra = rng.randint(1, self.config.max_traversals) if self.config.max_traversals else 0
            if extra:
                loops.append(SegmentLoop(start, end, extra))
        schedule = _make_genome(
            self.config.num_blocks,
            _repair_loops(loops, self.config, rng=rng),
        )
        if self.config.time_specific:
            # Sample each timestep independently.  Reusing the same draw at
            # every step would silently collapse the new search back to the
            # old static representation.
            steps = self._random_num_steps(rng)
            schedules = [schedule]
            for _ in range(1, steps):
                schedules.append(self._random_static_genome(rng))
            candidate = _make_time_genome(schedules, self.config, num_steps=steps)
            return _repair_genome(candidate, self.config, rng=rng)
        return schedule

    def _random_num_steps(self, rng: random.Random) -> int:
        """Draw K for a fresh individual.

        Variable-K runs initialize broadly across the whole K range instead
        of stacking the population at ``denoising_steps``: the K axis is a
        search dimension, and a population that starts at one K explores it
        only as fast as mutation can carry it.
        """

        if not self.config.evolve_num_steps:
            return self.config.denoising_steps
        return rng.randint(self.config.min_num_steps, self.config.max_num_steps)

    def _random_static_genome(self, rng: random.Random) -> LoopGenome:
        if config_max_loops := self.config.max_loops:
            count = rng.randint(0, min(config_max_loops, self.config.num_blocks))
        else:
            count = 0
        loops: list[SegmentLoop] = []
        for _ in range(count * 4 + 1):
            if len(loops) >= count:
                break
            start = rng.randrange(self.config.num_blocks)
            end = rng.randrange(start, self.config.num_blocks)
            extra = (
                rng.randint(1, self.config.max_traversals)
                if self.config.max_traversals
                else 0
            )
            if extra:
                loops.append(SegmentLoop(start, end, extra))
        return _make_genome(
            self.config.num_blocks,
            _repair_loops(loops, self.config, rng=rng),
        )

    def _spawn(self, rng: random.Random) -> Genome:
        """Return one filler genome, honoring a supplied ``genome_factory``.

        Both fill loops in :meth:`_initial_population` call this so a
        genome factory is used consistently; earlier, the dedup-recovery
        loop below silently fell back to :meth:`_random_genome` even when a
        factory was supplied, which is surprising rather than defensive with
        a real (non-degenerate) factory.
        """

        if self.genome_factory is None:
            return self._random_genome(rng)
        return self.genome_factory(rng, self.config)

    def _draw_initial_population(self, rng: random.Random) -> tuple[Genome, ...]:
        """Generation 0, drawn inside ``initial_num_steps_range`` when it is set;
        every later draw (mutation, breeding fill) uses the full K range."""

        initial = self.config.initial_config()
        if initial is self.config:
            return self._initial_population(rng)
        full, self.config = self.config, initial
        try:
            return self._initial_population(rng)
        finally:
            self.config = full

    def _initial_population(self, rng: random.Random) -> tuple[Genome, ...]:
        unique: dict[str, Genome] = {}

        def add(candidate: Genome) -> None:
            candidate = _as_time_specific(candidate, self.config)
            if self.config.max_extra_block_calls_per_step is not None:
                # A static seed lifted onto every step can outspend the total
                # once steps are no longer limited to an even share of it.
                candidate = _repair_genome(candidate, self.config)
            _validate_genome(candidate, self.config)
            unique.setdefault(_genome_identity(candidate), candidate)

        add(_make_genome(self.config.num_blocks, ()))
        for candidate in self.initial_population:
            add(candidate)
        # Variable-K seeding: a known-good schedule (e.g. the user's best
        # K=4 program) is worth more than one slot, because its K is almost
        # certainly not the best K for its loop structure.  Each seed
        # therefore also contributes ``seed_variants`` resampled+mutated
        # copies spread across the K range.  This reuses the existing
        # ``initial_population`` seeding path rather than adding a second one.
        if self.config.evolve_num_steps and self.config.seed_variants > 0:
            for candidate in self.initial_population:
                base = _as_time_specific(candidate, self.config)
                if not isinstance(base, TimeSpecificLoopGenome):
                    continue
                for _ in range(self.config.seed_variants):
                    if len(unique) >= self.config.population_size:
                        break
                    target = rng.randint(
                        self.config.min_num_steps, self.config.max_num_steps
                    )
                    variant = _repair_genome(
                        resample_genome(base, target), self.config, rng=rng
                    )
                    variant = mutate_genome(variant, rng, config=self.config)
                    add(variant)

        # Draw only until the number of *distinct* genomes is sufficient.  A
        # previous implementation filled a list first and deduplicated it
        # afterwards, which spent many factory draws on known duplicates.
        # Keep the bounded recovery pass so a deliberately degenerate factory
        # still produces a valid, undersized population instead of hanging.
        attempts = 0
        limit = max(1, self.config.population_size * 100)
        while len(unique) < self.config.population_size and attempts < limit:
            attempts += 1
            candidate = self._spawn(rng)
            add(candidate)
        return tuple(list(unique.values())[: self.config.population_size])

    def _within_budget(self, state: _RunState) -> bool:
        return self.config.evaluation_budget is None or state.cache_misses < self.config.evaluation_budget

    def _evaluate_one(
        self,
        state: _RunState,
        genome: LoopGenome,
        context: EvaluationContext,
        *,
        generation: int,
        evaluator: Any | None = None,
        cache: EvaluationCache | None = None,
        count_budget: bool | None = None,
        learned_state: Mapping[str, Any] | None = None,
        optimizer_state: Mapping[str, Any] | None = None,
        adaptation: Mapping[str, Any] | None = None,
        force_stateful: bool = False,
    ) -> EvaluatedGenome | None:
        evaluator = self.evaluator if evaluator is None else evaluator
        cache = state.cache if cache is None else cache
        # A learned adapter state changes the generated image even when the
        # chromosome is identical.  Keep the historical cache for frozen
        # evaluations, but never reuse a stateful score under a different
        # state tree.
        cached = None if learned_state is not None else cache.get(genome, context)
        if cached is not None:
            state.cache_hits += 1
            return EvaluatedGenome(
                genome,
                cached,
                generation,
                True,
                context,
                learned_state,
                optimizer_state,
                dict(adaptation or {}),
            )
        # Holdout calls are never limited by the fitness budget.  Callers may
        # override this when they intentionally use a separate cache object.
        if count_budget is None:
            count_budget = context.split not in {"heldout", "holdout", "validation", "test"}
        if count_budget and not self._within_budget(state):
            state.budget_exhausted = True
            return None
        raw = (
            _invoke_evaluator_with_state(evaluator, genome, context, learned_state)
            if learned_state is not None or force_stateful
            else _invoke_evaluator(evaluator, genome, context)
        )
        evaluation = _as_evaluation(
            raw,
            genome=genome,
            context=context,
            provenance=_evaluator_provenance(evaluator),
        )
        if learned_state is None:
            cache.put(genome, evaluation, context)
        if count_budget:
            state.cache_misses += 1
        return EvaluatedGenome(
            genome,
            evaluation,
            generation,
            False,
            context,
            learned_state,
            optimizer_state,
            dict(adaptation or {}),
        )

    def _evaluate_population(
        self,
        state: _RunState,
        genomes: Iterable[LoopGenome],
        *,
        generation: int,
        parent_records: Sequence[EvaluatedGenome] | None = None,
        parent_by_child: Mapping[str, EvaluatedGenome] | None = None,
        rescore: bool = False,
    ) -> tuple[EvaluatedGenome, ...]:
        """Evaluate a generation with cache-aware optional batching.

        Inputs are scanned once in order.  Cached records are materialized
        immediately, while each uncached identity is queued only once.  The
        first queued identities up to the remaining fitness budget are sent to
        ``evaluate_many`` when available; otherwise they use the ordinary
        ``evaluate`` method.  Results are then expanded back to input order,
        with duplicate inputs represented as cache hits.  This keeps archive,
        budget, and random-search behavior deterministic regardless of whether
        an adapter uses a batch worker implementation.
        """

        if self._stateful_enabled() and generation >= 0:
            return self._evaluate_lamarckian_population(
                state,
                tuple(genomes),
                generation=generation,
                parent_records=parent_records,
                parent_by_child=parent_by_child,
                rescore=rescore,
            )

        if self.config.evolve_num_steps and callable(
            getattr(self.evaluator, "evaluate_many_contexts", None)
        ):
            # A pool that accepts per-item contexts can score the whole
            # generation in one fan-out.  Grouping by K (below) dispatches
            # one or two genomes at a time on a 64-member population spread
            # over 35 step counts, which left 6 of 8 GPUs idle in practice.
            return self._evaluate_population_mixed_contexts(
                state, tuple(genomes), generation=generation
            )

        if self.config.evolve_num_steps:
            # Each genome has its own denoising horizon, so it needs its own
            # evaluation context (and cache key).  ``evaluate_many`` takes one
            # shared context, but that only forbids mixing *different* K in a
            # single call -- it does not force the whole generation to be
            # sequential.  Genomes are therefore partitioned by K and each
            # group is batched under its own context.  This matters a lot in
            # practice: ``ParallelEvaluator.evaluate_many`` is the multi-GPU
            # fan-out, so evaluating one genome at a time would strand every
            # device but one for the entire search.
            grouped: dict[int, list[tuple[int, LoopGenome]]] = {}
            for position, genome in enumerate(genomes):
                steps = _genome_num_steps(genome, self.config)
                grouped.setdefault(steps, []).append((position, genome))
            collected: list[tuple[int, EvaluatedGenome]] = []
            # Ascending K keeps group order deterministic and independent of
            # the population's incidental ordering.
            for steps in sorted(grouped):
                entries = grouped[steps]
                group_records = self._evaluate_population_with_context(
                    state,
                    tuple(genome for _, genome in entries),
                    self._context(
                        split="fitness",
                        denoising_steps=steps,
                        generation=generation,
                    ),
                    generation=generation,
                )
                collected.extend(
                    (position, record)
                    for (position, _), record in zip(entries, group_records)
                )
                if len(group_records) < len(entries):
                    # The budget stopped this group; later groups would only
                    # be rejected too.
                    break
            # Restore the caller's ordering so downstream selection does not
            # observe the K-major grouping.
            return tuple(record for _, record in sorted(collected, key=lambda item: item[0]))

        return self._evaluate_population_with_context(
            state,
            tuple(genomes),
            self._context(
                split="fitness",
                denoising_steps=self.config.denoising_steps,
                generation=generation,
            ),
            generation=generation,
        )

    def _dispatch_shared(self, jobs: Sequence[Mapping[str, Any]]) -> tuple[Any, ...]:
        """One shared step's shards on the pool (or in-process, one at a time)."""

        many = getattr(self.evaluator, "shared_gradient_many", None)
        if callable(many):
            extra: dict[str, Any] = {}
            if getattr(self.evaluator, "supports_priorities", False):
                # A rollout shard costs its genome's block calls per sample, a
                # fitness-latent shard about one forward and backward call.
                extra["priorities"] = [
                    float(job.get("rows") or len(job.get("latent_rows") or ()))
                    * (
                        2.0 * self.config.num_blocks
                        if "latent_path" in job
                        else float(_num_block_calls(job["genome"], int(job["context"].denoising_steps)))
                    )
                    for job in jobs
                ]
            return tuple(many(jobs, **extra))
        one = getattr(self.evaluator, "shared_gradient", None)
        if not callable(one):
            raise TypeError(
                "inheritance: shared needs evaluator.shared_gradient() or shared_gradient_many()"
            )
        return tuple(
            one(
                job["genome"],
                job["context"],
                **{key: value for key, value in job.items() if key not in {"genome", "context"}},
            )
            for job in jobs
        )

    def _train_shared(self, state: _RunState, *, generation: int) -> None:
        """Train the shared backbone on the population's schedules (``inheritance: shared``).

        ``steps_per_generation`` AdamW steps; each step's batch is split into
        shards over population genomes (:func:`jello.search.shared_backbone.plan_shards`),
        run on the pool, averaged by sample count and clipped here.  Every
        draw is seeded by ``(seed, generation, step)``, so a resumed generation
        repeats the same shards.  Leaves the new backbone in ``state.shared``.
        """

        from jello.search.shared_backbone import (
            SharedSettings,
            SharedTrainer,
            backbone_state,
            fitness_latents,
            latent_schedule,
            plan_shards,
            summarize,
        )

        settings = SharedSettings.from_mapping(self.config.shared)
        records = tuple(state.population_records)
        current = state.shared.get("state") or next(
            (tree for tree in (backbone_state(item.learned_state) for item in records) if tree),
            None,
        )
        if current is None:
            raise RuntimeError(
                "inheritance: shared found no adapters in the population's learned "
                "states; the backbone is the block adapters (set rae_adapter_rank)"
            )
        trainer = getattr(self, "_shared_trainer", None)
        if trainer is None or getattr(self, "_shared_trainer_sha", None) != current["adapter_sha256"]:
            # First generation of this process (or a resume): rebuild from the
            # checkpointed backbone and optimizer snapshot.
            trainer = SharedTrainer(
                current,
                learning_rate=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                grad_clip=self.config.grad_clip,
                optimizer_path=state.shared.get("optimizer_path"),
            )
            self._shared_trainer = trainer
        scratch = settings.resolved_scratch_dir()
        root = settings.resolved_state_dir()
        rng = random.Random(f"loop_dit_shared:{int(self.config.seed)}:{int(generation)}")
        latent_steps: list[Any] = []
        missing = 0
        consumed = sorted(
            {latents["path"] for latents in map(fitness_latents, records) if latents is not None}
        )
        if settings.reuse_fitness_latents:
            latent_steps, missing = latent_schedule(records, settings, rng=rng)
            if not latent_steps:
                print(
                    f"[shared] generation {generation}: no fitness latents on disk; "
                    "training on fresh rollouts (is evaluation.rae_fitness_latent_dir set?)",
                    flush=True,
                )
        started = time.monotonic()
        step_state = current
        rows: list[dict[str, float]] = []
        for step in range(settings.steps_per_generation):
            shards = plan_shards(
                records,
                settings,
                rng=rng,
                latent_rows=latent_steps[step] if latent_steps else (),
            )
            jobs: list[dict[str, Any]] = []
            for index, shard in enumerate(shards):
                genome = records[shard["record"]].genome
                job: dict[str, Any] = {
                    "genome": genome,
                    "context": self._context(
                        split="fitness",
                        denoising_steps=_genome_num_steps(genome, self.config),
                        generation=generation,
                    ),
                    "state": step_state,
                    "grad_path": str(scratch / "grads" / f"g{generation}_s{step}_j{index}.safetensors"),
                    "seed": rng.randrange(2**31),
                    "anchor": settings.anchor,
                }
                if "latent_path" in shard:
                    job["latent_path"] = shard["latent_path"]
                    job["latent_rows"] = list(shard["latent_rows"])
                else:
                    job["rows"] = int(shard["rows"])
                jobs.append(job)
            step_started = time.monotonic()
            results = self._dispatch_shared(jobs)
            if len(results) != len(jobs):
                raise RuntimeError(f"{len(results)} shared gradients for {len(jobs)} shards")
            row = {**summarize(results), **trainer.apply(results)}
            row["seconds"] = time.monotonic() - step_started
            rows.append(row)
            previous = step_state
            step_state = trainer.write_state(scratch / "steps")
            if previous is not current and previous["adapter_ref"] != step_state["adapter_ref"]:
                Path(previous["adapter_ref"]).unlink(missing_ok=True)
            print(
                f"[shared] generation {generation} step {step + 1}/{settings.steps_per_generation}: "
                f"{int(row['rows'])} samples ({int(row['fitness_latent_rows'])} reused), "
                f"loss {row.get('loss', float('nan')):.4g}, inner reward "
                f"{row.get('rollout_reward', float('nan')):.4f}, grad norm {row['grad_norm']:.3g}, "
                f"{row['seconds']:.1f} s",
                flush=True,
            )
        final = trainer.write_state(root)
        if step_state is not current:
            Path(step_state["adapter_ref"]).unlink(missing_ok=True)
        previous_optimizer = state.shared.get("optimizer_path")
        optimizer_path = trainer.write_optimizer(root)
        # Keep this snapshot and the one the last checkpoint names (a crash
        # before the next checkpoint resumes from that one).
        for stale in (root / "shared_optimizer").glob("step*.pt"):
            if str(stale) not in {optimizer_path, previous_optimizer}:
                stale.unlink(missing_ok=True)
        # Consumed (or unused without reuse_fitness_latents); this generation's
        # evaluations write fresh ones.  Also clears those of children that died.
        for directory in {Path(path).parent for path in consumed}:
            for stale in directory.glob("*.safetensors"):
                stale.unlink(missing_ok=True)
        self._shared_trainer_sha = final["adapter_sha256"]
        means = {
            key: sum(row[key] for row in rows) / len(rows)
            for key in sorted(set.intersection(*(set(row) for row in rows)))
        }
        state.shared = {
            "state": final,
            "optimizer_path": optimizer_path,
            "steps": trainer.steps,
            "samples": trainer.samples,
            "last": {
                **means,
                "generation": int(generation),
                "steps": len(rows),
                "samples": sum(int(row["rows"]) for row in rows),
                "fitness_latent_rows": sum(int(row["fitness_latent_rows"]) for row in rows),
                "genomes_missing_latents": int(missing),
                "first_step_loss": rows[0].get("loss"),
                "last_step_loss": rows[-1].get("loss"),
                "train_seconds": time.monotonic() - started,
                "total_steps": trainer.steps,
                "total_samples": trainer.samples,
            },
        }

    def _warm_start(self, inherit: bool) -> Mapping[str, Any] | None:
        """``search.warm_start_state`` (loaded once) for a genome without a parent."""

        path = self.config.warm_start_state
        if not inherit or not path:
            return None
        if getattr(self, "_warm_start_cache", None) is None:
            self._warm_start_cache = json.loads(Path(path).read_text(encoding="utf-8"))
        return self._warm_start_cache

    def _evaluate_lamarckian_population(
        self,
        state: _RunState,
        genomes: Sequence[LoopGenome],
        *,
        generation: int,
        parent_records: Sequence[EvaluatedGenome] | None = None,
        parent_by_child: Mapping[str, EvaluatedGenome] | None = None,
        rescore: bool = False,
    ) -> tuple[EvaluatedGenome, ...]:
        """Adapt and evaluate one candidate at a time with inherited state.

        The learned-state contract is intentionally layered on top of the
        existing genome GA.  A stateful adapter receives a compatible parent
        state, performs its bounded inner update, and returns a state used for
        the candidate's fitness evaluation.  The GA never interprets tensor
        names or mutates adapter state; that keeps this path usable by RAE and
        by small CPU test doubles alike.
        """

        if not genomes:
            return ()
        if not callable(getattr(self.evaluator, "adapt", None)):
            raise TypeError(
                "stateful search requires evaluator.adapt(); set "
                "search.inheritance=reset and search.inner_steps=0 for the "
                "historical frozen GA"
            )
        records: list[EvaluatedGenome] = []
        parent_records = tuple(parent_records or ())
        explicit_parent = dict(parent_by_child or {})
        adaptation_seed = (
            self.config.seed
            if self.config.adaptation_seed is None
            else self.config.adaptation_seed
        )
        inner_steps = int(self.config.inner_steps)
        if rescore and self.config.rescore_inner_steps is not None:
            inner_steps = int(self.config.rescore_inner_steps)
        if callable(getattr(self.evaluator, "adapt_many", None)) and callable(
            getattr(self.evaluator, "evaluate_many_with_state", None)
        ):
            return self._evaluate_lamarckian_population_parallel(
                state,
                genomes,
                generation=generation,
                parent_records=parent_records,
                explicit_parent=explicit_parent,
                adaptation_seed=int(adaptation_seed),
                inner_steps=inner_steps,
                rescore=rescore,
            )
        for index, genome in enumerate(genomes):
            _validate_genome(genome, self.config)
            context = self._context(
                split="fitness",
                denoising_steps=_genome_num_steps(genome, self.config),
                generation=generation,
            )
            parent = explicit_parent.get(_genome_identity(genome))
            if parent is None and parent_records:
                # This fallback is used only by callers that do not request
                # parent receipts (for example a custom _breed override).
                # Deterministic position matching keeps resume/replay stable.
                parent = parent_records[index % len(parent_records)]
            # Baldwinian adaptation starts each candidate from the adapter's
            # neutral state and uses the learned gates only for that
            # candidate's fitness.  Lamarckian adaptation is the sole policy
            # that transfers a parent's learned state to its child.
            parent_state, parent_optimizer = self._parent_receipt(state, parent, rescore=rescore)
            adapt_raw = _invoke_adapt(
                self.evaluator,
                genome,
                context,
                parent_state=parent_state,
                parent_optimizer_state=parent_optimizer,
                steps=inner_steps,
                learning_rate=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                grad_clip=self.config.grad_clip,
                seed=int(adaptation_seed) + int(generation) * 100_003 + index,
            )
            learned_state, optimizer_state, adaptation = _normalize_adaptation_result(
                adapt_raw,
                parent_state=parent_state,
            )
            # A reset policy still evaluates the state produced by this
            # candidate's own inner loop (Baldwinian learning).  Only the
            # parent-to-child transfer is disabled by the policy.
            record = self._evaluate_one(
                state,
                genome,
                context,
                generation=generation,
                learned_state=learned_state if learned_state is not None else {},
                optimizer_state=optimizer_state,
                adaptation={
                    **adaptation,
                    "inheritance": self.config.inheritance,
                    "parent": None if parent is None else _genome_identity(parent.genome),
                    "parent_state_fingerprint": (
                        None
                        if parent_state is None
                        else _state_fingerprint(parent_state)
                    ),
                    "state_fingerprint": _state_fingerprint(learned_state),
                    "candidate_index": index,
                },
                force_stateful=True,
            )
            if record is None:
                break
            records.append(record)
            self._archive_stateful(state, record)
        return tuple(records)

    def _evaluate_lamarckian_population_parallel(
        self,
        state: _RunState,
        genomes: Sequence[LoopGenome],
        *,
        generation: int,
        parent_records: Sequence[EvaluatedGenome],
        explicit_parent: Mapping[str, EvaluatedGenome],
        adaptation_seed: int,
        inner_steps: int | None = None,
        rescore: bool = False,
    ) -> tuple[EvaluatedGenome, ...]:
        """Fan a stateful generation out over a pool of resident models.

        Same semantics as the sequential loop above -- per-candidate parent
        receipt, adaptation seed, budget accounting, archive update -- but
        the two expensive phases are batched so a multi-GPU evaluator keeps
        every device busy: first every candidate's inner loop (``adapt_many``),
        then every candidate's fitness under its own learned state
        (``evaluate_many_with_state``).  Learned state trees stay opaque to
        the search; a Scale-RAE worker passes adapter tensors by
        content-addressed file reference, so both phases only ever move small
        JSON-compatible payloads between processes.
        """

        if inner_steps is None:
            inner_steps = int(self.config.inner_steps)
        jobs: list[dict[str, Any]] = []
        for index, genome in enumerate(genomes):
            _validate_genome(genome, self.config)
            context = self._context(
                split="fitness",
                denoising_steps=_genome_num_steps(genome, self.config),
                generation=generation,
            )
            parent = explicit_parent.get(_genome_identity(genome))
            if parent is None and parent_records:
                parent = parent_records[index % len(parent_records)]
            parent_state, parent_optimizer = self._parent_receipt(state, parent, rescore=rescore)
            jobs.append(
                {
                    "genome": genome,
                    "context": context,
                    "parent": parent,
                    "parent_state": parent_state,
                    "parent_optimizer_state": parent_optimizer,
                    "steps": int(inner_steps),
                    "learning_rate": float(self.config.learning_rate),
                    "weight_decay": float(self.config.weight_decay),
                    "grad_clip": float(self.config.grad_clip),
                    "seed": int(adaptation_seed) + int(generation) * 100_003 + index,
                    "index": index,
                }
            )
        # Fitness evaluations count against the budget exactly as in the
        # sequential path: candidates beyond the remaining budget are not
        # adapted or scored, and the run reports exhaustion.
        if self.config.evaluation_budget is not None:
            remaining = max(0, int(self.config.evaluation_budget) - int(state.cache_misses))
            if remaining < len(jobs):
                jobs = jobs[:remaining]
                state.budget_exhausted = True
        if not jobs:
            return ()
        payloads = [
            {key: value for key, value in job.items() if key not in {"parent", "index"}}
            for job in jobs
        ]
        # Longest-predicted-first hand-out shortens the barrier tail; it only
        # reorders the queue, results still come back in input order.
        extra: dict[str, Any] = {}
        if getattr(self.evaluator, "supports_priorities", False):
            extra["priorities"] = [
                _predicted_job_cost(job["genome"], job["context"], int(job["steps"]))
                for job in jobs
            ]
        fused = getattr(self.evaluator, "adapt_evaluate_many", None)
        if self.config.fused_dispatch and callable(fused):
            pairs = fused(payloads, **extra)
            if len(pairs) != len(jobs):
                raise RuntimeError(
                    f"adapt_evaluate_many returned {len(pairs)} results for {len(jobs)} candidates"
                )
            adapt_raw = [pair["adapt"] for pair in pairs]
            fused_eval: list[Any] | None = [pair["evaluate"] for pair in pairs]
        else:
            adapt_raw = self.evaluator.adapt_many(payloads, **extra)
            fused_eval = None
        if len(adapt_raw) != len(jobs):
            raise RuntimeError(
                f"adapt_many returned {len(adapt_raw)} results for {len(jobs)} candidates"
            )
        prepared: list[tuple[dict[str, Any], Any, Any, Mapping[str, Any]]] = []
        for job, raw in zip(jobs, adapt_raw):
            learned_state, optimizer_state, adaptation = _normalize_adaptation_result(
                raw, parent_state=job["parent_state"]
            )
            prepared.append((job, learned_state, optimizer_state, adaptation))
        if fused_eval is not None:
            eval_raw = fused_eval
        else:
            eval_raw = self.evaluator.evaluate_many_with_state(
                [
                    (job["genome"], job["context"], learned_state if learned_state is not None else {})
                    for job, learned_state, _, _ in prepared
                ],
                **extra,
            )
        if len(eval_raw) != len(prepared):
            raise RuntimeError(
                f"evaluate_many_with_state returned {len(eval_raw)} results for {len(prepared)} candidates"
            )
        provenance = _evaluator_provenance(self.evaluator)
        records: list[EvaluatedGenome] = []
        for (job, learned_state, optimizer_state, adaptation), raw in zip(prepared, eval_raw):
            genome = job["genome"]
            context = job["context"]
            parent = job["parent"]
            parent_state = job["parent_state"]
            evaluation = _as_evaluation(
                raw, genome=genome, context=context, provenance=provenance
            )
            state.cache_misses += 1
            record = EvaluatedGenome(
                genome,
                evaluation,
                generation,
                False,
                context,
                learned_state if learned_state is not None else {},
                optimizer_state,
                {
                    **adaptation,
                    "inheritance": self.config.inheritance,
                    "parent": None if parent is None else _genome_identity(parent.genome),
                    "parent_state_fingerprint": (
                        None if parent_state is None else _state_fingerprint(parent_state)
                    ),
                    "state_fingerprint": _state_fingerprint(learned_state),
                    "candidate_index": int(job["index"]),
                    "parallel": True,
                },
            )
            records.append(record)
            self._archive_stateful(state, record)
        return tuple(records)

    def _evaluate_population_with_context(
        self,
        state: _RunState,
        genomes: Iterable[LoopGenome],
        context: EvaluationContext,
        *,
        generation: int,
    ) -> tuple[EvaluatedGenome, ...]:
        """Evaluate genomes that all share one evaluation context.

        Split out of :meth:`_evaluate_population` so the variable-K path can
        reuse the cache-aware batching machinery once per K group instead of
        falling back to one-genome-at-a-time evaluation.
        """

        ordered: list[tuple[str, LoopGenome, bool]] = []
        pending: dict[str, LoopGenome] = {}
        for genome in genomes:
            _validate_genome(genome, self.config)
            identity = _genome_identity(genome)
            cached = state.cache.get(genome, context)
            if cached is not None:
                state.cache_hits += 1
                ordered.append((identity, genome, True))
                continue
            if identity not in pending:
                if not self._within_budget(state) or (
                    self.config.evaluation_budget is not None
                    and state.cache_misses + len(pending)
                    >= self.config.evaluation_budget
                ):
                    state.budget_exhausted = True
                    break
                pending[identity] = genome
                ordered.append((identity, genome, False))
                continue
            # A duplicate queued in this same batch will share the one model
            # result and is represented as a cache hit on reconstruction.
            state.cache_hits += 1
            ordered.append((identity, genome, True))

        if pending:
            pending_items = tuple(pending.items())
            pending_genomes = tuple(genome for _, genome in pending_items)
            batch_method = getattr(self.evaluator, "evaluate_many", None)
            if callable(batch_method):
                raw_values = _batch_results(
                    _invoke_evaluator_many(self.evaluator, pending_genomes, context),
                    pending_genomes,
                )
            else:
                raw_values = tuple(
                    _invoke_evaluator(self.evaluator, genome, context)
                    for genome in pending_genomes
                )
            # Normalize every result before changing cache or miss counters so
            # an invalid item cannot leave a partially populated batch cache.
            evaluations = tuple(
                _as_evaluation(
                    raw,
                    genome=genome,
                    context=context,
                    provenance=_evaluator_provenance(self.evaluator),
                )
                for raw, genome in zip(raw_values, pending_genomes)
            )
            for (identity, genome), evaluation in zip(pending_items, evaluations):
                state.cache.put(genome, evaluation, context)
                state.cache_misses += 1

        records: list[EvaluatedGenome] = []
        # If the budget stopped the scan, entries before the first rejected
        # identity remain valid and preserve the old sequential behavior.
        for identity, genome, was_cached in ordered:
            evaluation = state.cache.get(genome, context)
            if evaluation is None:
                # This can only happen for a duplicate queued after an
                # evaluator failure, but keeping the guard makes a malformed
                # custom cache impossible to turn into a false record.
                break
            record = EvaluatedGenome(
                genome,
                evaluation,
                generation,
                was_cached,
                context,
            )
            records.append(record)
            self._archive_write(state, identity, record)
        return tuple(records)

    def _evaluate_population_mixed_contexts(
        self,
        state: _RunState,
        genomes: Sequence[LoopGenome],
        *,
        generation: int,
    ) -> tuple[EvaluatedGenome, ...]:
        """Variable-K counterpart of :meth:`_evaluate_population_with_context`.

        Same cache, budget, duplicate and archive bookkeeping, but every
        genome carries its own context (its own K) and all uncached genomes
        are sent to ``evaluator.evaluate_many_contexts`` in one call.
        """

        ordered: list[tuple[str, LoopGenome, EvaluationContext, bool]] = []
        pending: dict[str, tuple[LoopGenome, EvaluationContext]] = {}
        for genome in genomes:
            _validate_genome(genome, self.config)
            identity = _genome_identity(genome)
            context = self._context(
                split="fitness",
                denoising_steps=_genome_num_steps(genome, self.config),
                generation=generation,
            )
            cached = state.cache.get(genome, context)
            if cached is not None:
                state.cache_hits += 1
                ordered.append((identity, genome, context, True))
                continue
            # Key by (identity, K): a schedule repeated unchanged at every step
            # has a K-independent identity, so e.g. a no-loop genome at K=16
            # and at K=25 share it yet need separate evaluations.
            pending_key = f"{identity}|K={context.denoising_steps}"
            if pending_key not in pending:
                if not self._within_budget(state) or (
                    self.config.evaluation_budget is not None
                    and state.cache_misses + len(pending)
                    >= self.config.evaluation_budget
                ):
                    state.budget_exhausted = True
                    break
                pending[pending_key] = (genome, context)
                ordered.append((identity, genome, context, False))
                continue
            state.cache_hits += 1
            ordered.append((identity, genome, context, True))

        if pending:
            pending_items = tuple(pending.items())
            raw_values = tuple(
                self.evaluator.evaluate_many_contexts(
                    [(genome, context) for _, (genome, context) in pending_items]
                )
            )
            if len(raw_values) != len(pending_items):
                raise RuntimeError(
                    f"evaluate_many_contexts returned {len(raw_values)} results "
                    f"for {len(pending_items)} genomes"
                )
            provenance = _evaluator_provenance(self.evaluator)
            evaluations = tuple(
                _as_evaluation(raw, genome=genome, context=context, provenance=provenance)
                for raw, (_, (genome, context)) in zip(raw_values, pending_items)
            )
            for (_, (genome, context)), evaluation in zip(pending_items, evaluations):
                state.cache.put(genome, evaluation, context)
                state.cache_misses += 1

        records: list[EvaluatedGenome] = []
        for identity, genome, context, was_cached in ordered:
            evaluation = state.cache.get(genome, context)
            if evaluation is None:
                break
            record = EvaluatedGenome(genome, evaluation, generation, was_cached, context)
            records.append(record)
            self._archive_write(state, identity, record)
        return tuple(records)

    def _archive_write(
        self, state: _RunState, identity: str, record: EvaluatedGenome
    ) -> None:
        """Record one frozen evaluation in the archive (historical rules)."""

        if getattr(self, "_defer_archive", False):
            # Reference-delta mode archives converted records itself.
            return
        if self.config.shuffle_seeds:
            state.archive[identity] = self._merge_archive_record(
                state.archive.get(identity), record
            )
        else:
            state.archive.setdefault(identity, record)

    # -- per-generation reference deltas (fitness_reference_steps) ----------

    @property
    def _reference_mode(self) -> bool:
        return self.config.fitness_reference_steps is not None

    def _reference_genome(self) -> TimeSpecificLoopGenome:
        """The fixed unlooped control: no loops, K = fitness_reference_steps."""

        steps = int(self.config.fitness_reference_steps)  # type: ignore[arg-type]
        return _make_time_genome(
            [_make_genome(self.config.num_blocks, ())] * steps,
            self.config,
            num_steps=steps,
        )

    def _delta_record(
        self,
        record: EvaluatedGenome,
        reference: Mapping[str, Any],
        *,
        generation: int,
    ) -> EvaluatedGenome:
        """Rewrite ``record`` so its reward is ``raw - reference`` (same block)."""

        raw = float(record.evaluation.reward)
        base = float(reference["reward"])
        metadata = dict(record.evaluation.metadata)
        metadata.update(
            {
                "reward_units": "delta_vs_unlooped_reference_same_block",
                "reward_raw": raw,
                "reward_reference": base,
                "reference_steps": int(self.config.fitness_reference_steps),  # type: ignore[arg-type]
                "reference_seed_offset": int(reference["seed_offset"]),
                "reference_generation": int(reference.get("generation", generation)),
                "fitness_seed_offset": int(
                    0 if record.context is None else record.context.seed_offset
                ),
            }
        )
        evaluation = Evaluation(
            reward=raw - base,
            compute=record.evaluation.compute,
            metadata=metadata,
            provenance=record.evaluation.provenance,
        )
        return EvaluatedGenome(
            record.genome,
            evaluation,
            record.generation,
            record.cache_hit,
            record.context,
            record.learned_state,
            record.optimizer_state,
            record.adaptation,
        )

    def _evaluate_with_reference(
        self,
        state: _RunState,
        genomes: Sequence[LoopGenome],
        *,
        generation: int,
    ) -> tuple[EvaluatedGenome, ...]:
        """Score ``genomes`` on generation ``generation``'s block as deltas.

        The unlooped reference rides in the same batch (first, so a finite
        evaluation budget never drops it) so the multi-GPU pool scores it in
        parallel with the children.  A reference already stored for this
        generation (resume) is reused rather than rescored.
        """

        genomes = tuple(genomes)
        reference_genome = self._reference_genome()
        reference_id = _genome_identity(reference_genome)
        stored = state.reference_rewards.get(int(generation))
        batch = genomes if stored is not None else (reference_genome,) + genomes
        self._defer_archive = True
        try:
            records = self._evaluate_population(state, batch, generation=generation)
        finally:
            self._defer_archive = False
        if stored is None:
            if not records:
                return ()
            ref_record, records = records[0], tuple(records[1:])
            stored = {
                "reward": float(ref_record.evaluation.reward),
                "compute": float(ref_record.evaluation.compute),
                "seed_offset": int(
                    0 if ref_record.context is None else ref_record.context.seed_offset
                ),
                "steps": int(self.config.fitness_reference_steps),  # type: ignore[arg-type]
                "generation": int(generation),
                "genome_id": reference_id,
            }
            state.reference_rewards[int(generation)] = stored
        converted: list[EvaluatedGenome] = []
        for record in records:
            delta = self._delta_record(record, stored, generation=generation)
            identity = _genome_identity(record.genome)
            state.archive[identity] = self._merge_archive_record(
                state.archive.get(identity), delta
            )
            converted.append(delta)
        return tuple(converted)

    @staticmethod
    def _merge_archive_record(
        previous: EvaluatedGenome | None, record: EvaluatedGenome
    ) -> EvaluatedGenome:
        """Pool a genome's rewards over every seed draw it was scored on.

        Under seed shuffling a surviving genome is re-scored once per
        generation on a fresh seed block.  Keeping only the first draw (the
        fixed-seed ``setdefault`` behaviour) would make the final Pareto front
        a comparison between candidates measured on *different* noise, which
        is the very failure mode shuffling exists to remove.  The archive
        therefore reports the mean reward over the draws seen so far, with the
        individual samples retained in metadata.  Compute is a deterministic
        function of the genome and is unaffected by the seed.
        """

        samples: list[float] = []
        if previous is not None:
            previous_samples = previous.evaluation.metadata.get("seed_draw_rewards")
            if isinstance(previous_samples, (list, tuple)) and previous_samples:
                samples.extend(float(value) for value in previous_samples)
            else:
                samples.append(float(previous.evaluation.reward))
        samples.append(float(record.evaluation.reward))
        mean_reward = sum(samples) / len(samples)
        metadata = dict(record.evaluation.metadata)
        metadata["seed_draw_rewards"] = samples
        metadata["seed_draws"] = len(samples)
        # The generation (seed block) of every draw, for block adjustment.  A
        # genome re-born after dying has non-consecutive draws, so this cannot
        # be inferred from the last generation and the draw count.
        metadata["seed_draw_generations"] = [
            *_draw_generations(previous),
            int(record.generation),
        ]
        metadata["reward_last_draw"] = float(record.evaluation.reward)
        metadata["reward_aggregation"] = "mean_over_seed_draws"
        evaluation = Evaluation(
            reward=mean_reward,
            compute=record.evaluation.compute,
            metadata=metadata,
            provenance=record.evaluation.provenance,
        )
        # A re-score's adaptation record (no updates) replaces the survivor's
        # birth-round one; keep the first under ``birth`` so loss / grad-norm
        # statistics over the archive are not limited to never-re-scored children.
        adaptation = dict(record.adaptation)
        if previous is not None:
            birth = previous.adaptation.get("birth") or previous.adaptation
            if birth:
                adaptation["birth"] = birth
        return EvaluatedGenome(
            record.genome,
            evaluation,
            record.generation,
            record.cache_hit,
            record.context,
            record.learned_state,
            record.optimizer_state,
            adaptation,
        )

    def _breed(
        self,
        population: Sequence[EvaluatedGenome],
        rng: random.Random,
        *,
        parent_pairs: list[tuple[LoopGenome, EvaluatedGenome]] | None = None,
    ) -> tuple[LoopGenome, ...]:
        if not population:
            return ()
        fronts = _non_dominated_sort(
            population, compute_epsilon=self.config.selection_compute_epsilon
        )
        rank: dict[str, int] = {}
        crowding: dict[str, float] = {}
        for index, front in enumerate(fronts):
            rank.update({_genome_identity(item.genome): index for item in front})
            crowding.update(_crowding_distance(front))

        def tournament() -> EvaluatedGenome:
            count = min(self.config.tournament_size, len(population))
            candidates = rng.sample(list(population), count)
            return min(
                candidates,
                key=lambda item: (
                    rank[_genome_identity(item.genome)],
                    -crowding[_genome_identity(item.genome)],
                    _genome_identity(item.genome),
                ),
            )

        children: list[LoopGenome] = []
        parent_ids = {_genome_identity(item.genome) for item in population}
        child_ids: set[str] = set()

        def add_child(
            child: Genome,
            *,
            allow_parent: bool = False,
            parent: EvaluatedGenome | None = None,
        ) -> bool:
            child = _as_time_specific(child, self.config)
            _validate_genome(child, self.config)
            identity = _genome_identity(child)
            if identity in child_ids or (not allow_parent and identity in parent_ids):
                return False
            child_ids.add(identity)
            children.append(child)
            if parent_pairs is not None:
                if parent is None and population:
                    parent = population[len(children) % len(population)]
                if parent is not None:
                    parent_pairs.append((child, parent))
            return True

        # The main path samples the configured NSGA-II parent tournament and
        # discards duplicate offspring before they reach the evaluator.  This
        # keeps a generation from spending its evaluation budget on copies of
        # its own parents or on repeated crossover points.
        attempts = 0
        attempt_limit = max(100, self.config.population_size * 100)
        while len(children) < self.config.population_size and attempts < attempt_limit:
            attempts += 1
            parent_a_record = tournament()
            parent_b_record = tournament()
            parent_a = parent_a_record.genome
            parent_b = parent_b_record.genome
            if rng.random() < self.config.crossover_rate:
                pair = crossover_genomes(parent_a, parent_b, rng, config=self.config)
            else:
                pair = (parent_a, parent_b)
            for child in pair:
                if rng.random() < self.config.mutation_rate:
                    child = mutate_genome(child, rng, config=self.config)
                add_child(child, parent=parent_a_record)
                if len(children) >= self.config.population_size:
                    break

        # A restricted search space, a user-supplied factory, or a low
        # mutation rate can make the random path repeat forever in practice.
        # Probe each parent with additional mutations and factory samples as a
        # bounded recovery pass before falling back to clones.
        if len(children) < self.config.population_size:
            for base_record in tuple(population):
                if len(children) >= self.config.population_size:
                    break
                base = base_record.genome
                for _ in range(max(2, self.config.population_size)):
                    candidate = mutate_genome(base, rng, config=self.config)
                    add_child(candidate, parent=base_record)
                    if len(children) >= self.config.population_size:
                        break
        while len(children) < self.config.population_size and attempts < attempt_limit * 2:
            attempts += 1
            candidate = self._spawn(rng)
            add_child(candidate)

        # There may genuinely be fewer valid genomes than the configured
        # population size (e.g. one block, zero extra-call budget).  Preserve
        # the requested generation width with deterministic parent clones;
        # the evaluator/cache deduplicates their expensive work.
        if len(children) < self.config.population_size:
            fallback = tuple(item.genome for item in population) or (
                _make_genome(self.config.num_blocks, ()),
            )
            fallback_records = tuple(population)
            index = 0
            while len(children) < self.config.population_size:
                candidate = fallback[index % len(fallback)]
                _validate_genome(candidate, self.config)
                children.append(candidate)
                if parent_pairs is not None:
                    if fallback_records:
                        parent_pairs.append(
                            (candidate, fallback_records[index % len(fallback_records)])
                        )
                index += 1
        return tuple(children)

    def _checkpoint_payload(self, state: _RunState) -> dict[str, Any]:
        return {
            "schema_version": self.CHECKPOINT_VERSION,
            "phase": "generation_complete",
            "config": self.config.to_dict(),
            "provenance": self._provenance(split="fitness"),
            "generation": state.generation,
            "population": [_genome_to_dict(item) for item in state.population],
            "population_records": [item.to_dict() for item in state.population_records],
            "archive": [item.to_dict() for item in state.archive.values()],
            "history": [_json_safe(item) for item in state.history],
            "baseline": None if state.baseline is None else state.baseline.to_dict(),
            "cache": state.cache.to_dict(),
            "rng_state": _json_safe(state.rng.getstate()),
            "cache_hits": state.cache_hits,
            "cache_misses": state.cache_misses,
            "budget_exhausted": state.budget_exhausted,
            **({"economy": _json_safe(state.economy)} if self._economy_enabled() else {}),
            **({"shared": _json_safe(state.shared)} if self._shared_mode() else {}),
            **(
                {
                    "reference_rewards": {
                        str(key): _json_safe(value)
                        for key, value in sorted(state.reference_rewards.items())
                    },
                    "fixed_reference": _json_safe(state.fixed_reference),
                }
                if self._reference_mode
                else {}
            ),
        }

    def _write_checkpoint(self, state: _RunState, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self._checkpoint_payload(state)
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=True, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _validate_resume(self, payload: Mapping[str, Any]) -> None:
        if payload.get("schema_version") != self.CHECKPOINT_VERSION:
            raise ValueError("unsupported loop-search checkpoint schema")
        if payload.get("phase") != "generation_complete":
            raise ValueError("checkpoint is not at a complete generation boundary")
        saved_config = SearchConfig.from_dict(payload.get("config", {})).to_dict()
        current_config = self.config.to_dict()
        saved_budget = saved_config.get("evaluation_budget")
        current_budget = current_config.get("evaluation_budget")
        if saved_budget is None and current_budget is not None:
            raise ValueError("cannot resume an unlimited-budget checkpoint with a finite budget")
        if (
            saved_budget is not None
            and current_budget is not None
            and int(current_budget) < int(saved_budget)
        ):
            raise ValueError("resume evaluation_budget cannot be reduced")
        # Lifecycle, dispatch and reporting switches never change a trajectory.
        for key in (
            "generations",
            "checkpoint_path",
            "checkpoint_every",
            "evaluation_budget",
            "fused_dispatch",
            "block_adjusted_pick",
            *SearchConfig._LIFECYCLE_FIELDS,
        ):
            saved_config.pop(key, None)
            current_config.pop(key, None)
        # A K window only acts from ``start_generation`` on, so a checkpoint at or
        # before it may resume under a window with a different end (and a lower
        # ``min_num_steps`` that only the window's end reaches).
        saved_window, current_window = saved_config.get("k_window"), current_config.get("k_window")
        if (
            saved_window
            and current_window
            and saved_window["start"] == current_window["start"]
            and saved_window["start_generation"] == current_window["start_generation"]
            and int(payload["generation"]) <= int(saved_window["start_generation"])
            and current_config["min_num_steps"] <= saved_config["min_num_steps"]
        ):
            for key in ("k_window", "min_num_steps"):
                saved_config.pop(key)
                current_config.pop(key)
        if saved_config != current_config:
            raise ValueError("checkpoint configuration does not match this search")
        if _resume_comparable(payload.get("provenance")) != _resume_comparable(
            self._provenance(split="fitness")
        ):
            raise ValueError("checkpoint evaluator provenance does not match")
        cache = EvaluationCache.from_dict(payload["cache"])
        expected = self._new_cache(split="fitness")
        if cache.scope != expected.scope or _resume_comparable(
            cache.provenance
        ) != _resume_comparable(expected.provenance):
            raise ValueError("checkpoint cache scope/provenance does not match")

    def _load_checkpoint(self, path: Path) -> _RunState:
        payload = json.loads(path.read_text(encoding="utf-8"))
        self._validate_resume(payload)
        cache = EvaluationCache.from_dict(payload["cache"])
        rng = random.Random()
        rng.setstate(_tupleify(payload["rng_state"]))
        population = tuple(_genome_from_dict(item) for item in payload["population"])
        records = tuple(EvaluatedGenome.from_dict(item) for item in payload["population_records"])
        archive = {
            _genome_identity(item.genome): item
            for item in (EvaluatedGenome.from_dict(raw) for raw in payload.get("archive", ()))
        }
        baseline_raw = payload.get("baseline")
        cache_misses = int(payload.get("cache_misses", 0))
        budget_exhausted = bool(payload.get("budget_exhausted", False))
        if (
            budget_exhausted
            and (
                self.config.evaluation_budget is None
                or cache_misses < self.config.evaluation_budget
            )
        ):
            budget_exhausted = False
        return _RunState(
            rng=rng,
            cache=cache,
            generation=int(payload["generation"]),
            population=population,
            population_records=records,
            archive=archive,
            history=list(payload.get("history", ())),
            baseline=None if baseline_raw is None else EvaluatedGenome.from_dict(baseline_raw),
            cache_hits=int(payload.get("cache_hits", 0)),
            cache_misses=cache_misses,
            budget_exhausted=budget_exhausted,
            reference_rewards={
                int(key): dict(value)
                for key, value in (payload.get("reference_rewards") or {}).items()
            },
            fixed_reference=payload.get("fixed_reference"),
            economy=dict(payload.get("economy") or {}),
            shared=dict(payload.get("shared") or {}),
        )

    def _new_state(self) -> _RunState:
        clock = time.monotonic() - self._setup_seconds
        rng = random.Random(self.config.seed)
        cache = self._new_cache(split="fitness")
        state = _RunState(
            rng=rng,
            cache=cache,
            generation=0,
            population=(),
            population_records=(),
            archive={},
            history=[],
            baseline=None,
            clock=clock,
        )
        state.population = self._draw_initial_population(rng)
        if self._reference_mode:
            state.population_records = self._evaluate_with_reference(
                state, state.population, generation=0
            )
        else:
            state.population_records = self._evaluate_population(state, state.population, generation=0)
        if self.config.evaluate_baseline and self._within_budget(state):
            baseline_context = self._context(split="baseline", denoising_steps=self.config.baseline_steps)
            baseline_genome = _make_genome(self.config.num_blocks, ())
            state.baseline = self._evaluate_one(
                state,
                baseline_genome,
                baseline_context,
                generation=-1,
            )
            if self._reference_mode and state.baseline is not None:
                # The baseline stays on the FIXED seed block; put it on the
                # same delta scale by scoring the K=fitness_reference_steps
                # control on that block too (one extra evaluation, run start).
                fixed_context = self._context(
                    split="baseline",
                    denoising_steps=int(self.config.fitness_reference_steps),  # type: ignore[arg-type]
                )
                fixed = self._evaluate_one(
                    state, baseline_genome, fixed_context, generation=-1
                )
                if fixed is not None:
                    state.fixed_reference = {
                        "reward": float(fixed.evaluation.reward),
                        "compute": float(fixed.evaluation.compute),
                        "seed_offset": 0,
                        "steps": int(self.config.fitness_reference_steps),  # type: ignore[arg-type]
                        "generation": -1,
                    }
                    state.baseline = self._delta_record(
                        state.baseline, state.fixed_reference, generation=-1
                    )
        state.generation_records = (
            *state.population_records,
            *(() if state.baseline is None else (state.baseline,)),
        )
        self._record_history(state)
        return state

    def _record_history(self, state: _RunState) -> None:
        front = pareto_front(tuple(state.archive.values()))
        state.history.append(
            {
                "generation": state.generation,
                "population_size": len(state.population_records),
                "archive_size": len(state.archive),
                "pareto_size": len(front),
                "best_reward": max((item.reward for item in front), default=None),
                "min_compute": min((item.compute for item in front), default=None),
                "cache_hits": state.cache_hits,
                "cache_misses": state.cache_misses,
                **(
                    {"shared": dict(state.shared.get("last") or {})}
                    if self._shared_mode()
                    else {}
                ),
                **self._reference_history(state),
                **self._population_diagnostics(state),
                **self._economy_history(state),
            }
        )

    def _economy_enabled(self) -> bool:
        return self.config.record_compute or self.config.stop_rules_enabled

    def _economy_history(self, state: _RunState) -> dict[str, Any]:
        """Compute-ledger, anchor and stop-rule columns of one history row.

        Empty unless ``record_compute`` or a ``stop_*`` rule is set (or an
        opt-in arm added ``history_extras``), so other runs' history is unchanged.
        """

        extras, state.history_extras = state.history_extras, {}
        records, state.generation_records = state.generation_records, ()
        if not self._economy_enabled():
            return extras
        now = time.monotonic()
        elapsed = 0.0 if state.clock is None else max(0.0, now - state.clock)
        state.clock = now
        ledger = state.economy.setdefault("cumulative", {})
        row = _compute_tally(records)
        row["wall_seconds"] = elapsed
        for key, value in row.items():
            ledger[key] = ledger.get(key, 0) + value
        gpu_hours = float(ledger["wall_seconds"]) * int(self.config.stop_gpu_count) / 3600.0
        metric = _best_mean_with_draws(
            state.archive.values(), int(self.config.stop_target_min_draws)
        )
        target = self.config.stop_target_reward
        if (
            target is not None
            and metric is not None
            and metric >= float(target)
            and state.economy.get("target_generation") is None
        ):
            state.economy["target_generation"] = int(state.generation)
        return {
            **extras,
            "compute_ledger": {
                **row,
                "gpu_hours": elapsed * int(self.config.stop_gpu_count) / 3600.0,
            },
            "compute_ledger_cumulative": {**ledger, "gpu_hours": gpu_hours},
            "training_metric": metric,
            "wall_time": time.time(),
        }

    def _stop_reason(self, state: _RunState) -> str | None:
        """Which T2 stop rule (if any) ends the run at this generation boundary."""

        if not self.config.stop_rules_enabled:
            return None
        cap = self.config.stop_gpu_hours
        seconds = float((state.economy.get("cumulative") or {}).get("wall_seconds", 0.0))
        if cap is not None and seconds * int(self.config.stop_gpu_count) / 3600.0 >= float(cap):
            return "gpu_hours"
        reached = state.economy.get("target_generation")
        if reached is not None and state.generation >= int(reached) + int(
            self.config.stop_target_patience
        ):
            return "target"
        return None

    def _prompt_subset(self, generation: int) -> list[int]:
        """Train-prompt positions every fitness evaluation of ``generation`` scores."""

        pool, size = self.config.fitness_prompt_pool, self.config.fitness_prompt_subset
        if pool is None or size is None:
            raise ValueError("prompt subsets need fitness_prompt_subset and fitness_prompt_pool")
        rng = random.Random(f"p40:{int(self.config.seed)}:{int(generation)}")
        return sorted(rng.sample(range(int(pool)), int(size)))

    def _anchor_positions(self, records: Sequence[EvaluatedGenome], generation: int) -> list[int]:
        """Positions in ``records`` of the anchors re-scored in ``generation``.

        Drawn from the survivors ordered by genome identity, so the choice is a
        function of (seed, generation) and the survivor set only, never of
        ``state.rng`` or of the population's order.
        """

        by_identity = sorted(
            range(len(records)), key=lambda index: _genome_identity(records[index].genome)
        )
        if self.config.anchor_rescore is None:
            raise ValueError("anchor positions need anchor_rescore")
        count = min(int(self.config.anchor_rescore), len(records))
        rng = random.Random(f"anc:{int(self.config.seed)}:{int(generation)}")
        return sorted(rng.sample(by_identity, count))

    def _rescore_anchors(self, state: _RunState, *, generation: int) -> tuple[EvaluatedGenome, ...]:
        """Anchor re-scoring (``anchor_rescore``): re-score the anchors on this
        generation's seed block; every other survivor keeps its previous value
        plus the anchors' mean change, in population order.

        The non-anchors are neither re-adapted nor scored, and their adjusted
        value is not a seed draw: the archive (pooled means, block adjustment,
        the training-side metric) only ever sees real draws.
        """

        records = tuple(state.population_records)
        positions = self._anchor_positions(records, generation)
        anchors = tuple(records[index] for index in positions)
        rescored = self._evaluate_population(
            state,
            tuple(item.genome for item in anchors),
            generation=generation,
            parent_records=anchors,
            rescore=True,
        )
        if not rescored:
            return ()
        scored = dict(zip(positions, rescored))
        offset = sum(
            float(new.evaluation.reward) - float(records[index].evaluation.reward)
            for index, new in scored.items()
        ) / len(scored)
        state.history_extras["anchor_rescore"] = {
            "anchors": len(scored),
            "adjusted": len(records) - len(scored),
            "offset": offset,
        }
        return tuple(
            scored[index]
            if index in scored
            else _anchor_adjusted(record, offset, generation=generation)
            for index, record in enumerate(records)
        )

    def _reference_history(self, state: _RunState) -> dict[str, Any]:
        """Extra convergence columns in reference-delta mode (else empty).

        ``best_reward`` keeps its name for plotting compatibility but is in
        DELTA units (score minus the same-block K=reference no-loop score);
        ``reward_units`` and ``best_reward_delta`` say so explicitly.
        """

        if not self._reference_mode:
            return {}
        front = pareto_front(tuple(state.archive.values()))
        reference = state.reference_rewards.get(int(state.generation)) or {}
        return {
            "reward_units": "delta_vs_unlooped_reference_same_block",
            "reference_steps": int(self.config.fitness_reference_steps),  # type: ignore[arg-type]
            "best_reward_delta": max((item.reward for item in front), default=None),
            "population_mean_reward_delta": (
                sum(item.reward for item in state.population_records)
                / len(state.population_records)
                if state.population_records
                else None
            ),
            "reference_reward_raw": reference.get("reward"),
            "reference_seed_offset": reference.get("seed_offset"),
        }

    def _population_diagnostics(self, state: _RunState) -> dict[str, Any]:
        """Per-generation distributions over K and the compute split.

        These extend the existing history record (and therefore the existing
        checkpoint) rather than introducing a parallel log: everything here
        is plain JSON via ``_json_safe``.
        """

        genomes = tuple(item.genome for item in state.population_records)
        diagnostics = [
            _genome_diagnostics(
                item.genome,
                None if item.context is None else item.context.denoising_steps,
            )
            for item in state.population_records
        ]
        histogram: dict[str, int] = {}
        for item in diagnostics:
            key = str(item["num_steps"])
            histogram[key] = histogram.get(key, 0) + 1
        return {
            "num_steps_histogram": {key: histogram[key] for key in sorted(histogram, key=int)},
            "num_steps": _summarize([item["num_steps"] for item in diagnostics]),
            "base_compute": _summarize([item["base_compute"] for item in diagnostics]),
            "loop_compute": _summarize([item["loop_compute"] for item in diagnostics]),
            "loop_compute_fraction": _summarize(
                [item["loop_compute_fraction"] for item in diagnostics]
            ),
            "loop_count": _summarize([item["loop_count"] for item in diagnostics]),
            "loop_density_by_normalized_time": _loop_density_profile(
                genomes, self.config.diagnostic_time_bins
            ),
        }

    def _result(self, state: _RunState, checkpoint_path: Path | None) -> SearchResult:
        front = tuple(item for item in pareto_front(tuple(state.archive.values())) if isinstance(item, EvaluatedGenome))
        holdout: tuple[EvaluatedGenome, ...] = ()
        adjusted, offsets = (
            block_adjusted_archive(state.archive.values())
            if self.config.shuffle_seeds
            else ((), {})
        )
        adjusted_front = tuple(
            item for item in pareto_front(adjusted) if isinstance(item, EvaluatedGenome)
        )
        return SearchResult(
            pareto_front=front,
            evaluations=tuple(state.archive.values()),
            population=state.population_records,
            history=tuple(state.history),
            generation=state.generation,
            baseline=state.baseline,
            holdout=holdout,
            cache_hits=state.cache_hits,
            cache_misses=state.cache_misses,
            budget_exhausted=state.budget_exhausted,
            checkpoint_path=None if checkpoint_path is None else str(checkpoint_path),
            block_adjusted_front=adjusted_front,
            block_offsets=offsets,
        )

    def run(
        self,
        *,
        resume_from: str | Path | None = None,
        generations: int | None = None,
        on_generation: Callable[[int, Path | None], None] | None = None,
    ) -> SearchResult:
        """Run to the requested generation, optionally resuming a checkpoint.

        ``on_generation``, when given, is called with ``(generation,
        checkpoint_path)`` immediately after every checkpoint write: once
        after generation 0's initial population/baseline is evaluated, once
        per checkpointed generation inside the loop, and once more after the
        final checkpoint.  Callers can use the callback to observe checkpoint progress.
        The callback must not raise; this method does not catch its
        exceptions, so a failing callback aborts the run exactly like any
        other caller error.
        """

        target = self.config.generations if generations is None else int(generations)
        if target < 0:
            raise ValueError("generations must be non-negative")
        # ``resume_from`` identifies the read source.  New writes follow the
        # configured checkpoint destination when one is supplied, which keeps
        # a resumed run from mutating the source artifact unexpectedly.
        checkpoint_path = (
            None
            if self.config.checkpoint_path is None and resume_from is None
            else Path(self.config.checkpoint_path)
            if self.config.checkpoint_path is not None
            else Path(resume_from)  # type: ignore[arg-type]
        )
        if resume_from is not None:
            state = self._load_checkpoint(Path(resume_from))
            state.clock = time.monotonic()
        else:
            state = self._new_state()
            # Generation 0 evaluates the whole initial population (and the
            # baseline) against the model/scorer -- the single most expensive
            # block of a real run.  Checkpoint it immediately so a crash
            # during generation 1 does not lose it.
            if checkpoint_path is not None:
                self._write_checkpoint(state, checkpoint_path)
                if on_generation is not None:
                    on_generation(state.generation, checkpoint_path)
        if state.generation > target:
            raise ValueError(
                f"checkpoint generation {state.generation} exceeds target {target}"
            )
        while (
            state.generation < target
            and not state.budget_exhausted
            and not state.economy.get("stopped")
        ):
            if len(state.population_records) < 1:
                state.budget_exhausted = True
                break
            parent_records = state.population_records
            if self._shared_mode():
                # The backbone trains on the surviving population's schedules
                # first; parents and children are then all scored with it.
                self._train_shared(state, generation=state.generation + 1)
            if (
                self.config.shuffle_seeds and self.config.reevaluate_parents
            ) or self._shared_mode():
                # Survivor selection compares parents against children, so
                # both sides have to be scored on this generation's seed
                # block.  Parents are re-scored before breeding so parent
                # selection and survivor selection both read the current
                # draw, and so a budget that runs out mid-generation leaves a
                # fully comparable (smaller) population rather than a mix of
                # two draws.
                if self._stateful_enabled() and self.config.anchor_rescore is not None:
                    parent_records = self._rescore_anchors(
                        state, generation=state.generation + 1
                    )
                elif self._stateful_enabled():
                    parent_records = self._evaluate_population(
                        state,
                        state.population,
                        generation=state.generation + 1,
                        parent_records=state.population_records,
                        rescore=True,
                    )
                else:
                    # Preserve the historical private-call shape for frozen
                    # callers that wrap/spy on _evaluate_population.
                    parent_records = self._evaluate_population(
                        state,
                        state.population,
                        generation=state.generation + 1,
                    )
                if not parent_records:
                    state.budget_exhausted = True
                    break
            parent_pairs: list[tuple[LoopGenome, EvaluatedGenome]] | None = (
                [] if self._stateful_enabled() else None
            )
            full_config = self.config
            self.config = full_config.window_config(state.generation + 1)
            try:
                children = self._breed(
                    parent_records,
                    state.rng,
                    parent_pairs=parent_pairs,
                )
            finally:
                self.config = full_config
            parent_by_child = (
                {
                    _genome_identity(child): parent
                    for child, parent in parent_pairs or ()
                }
                if parent_pairs is not None
                else None
            )
            if self._stateful_enabled():
                child_records = self._evaluate_population(
                    state,
                    children,
                    generation=state.generation + 1,
                    parent_records=parent_records,
                    parent_by_child=parent_by_child,
                )
            elif self._reference_mode:
                # Parents keep the delta of the generation that scored them;
                # children are scored against this generation's reference.
                child_records = self._evaluate_with_reference(
                    state, children, generation=state.generation + 1
                )
            else:
                # Keep frozen searches compatible with existing wrappers and
                # test doubles that implement the pre-stateful signature.
                child_records = self._evaluate_population(
                    state,
                    children,
                    generation=state.generation + 1,
                )
            if not child_records:
                state.budget_exhausted = True
                break
            combined = self._within_k_window(
                tuple(parent_records) + tuple(child_records), state.generation + 1
            )
            state.population_records = _select_next(
                combined,
                self.config.population_size,
                elite_size=self.config.elite_size,
                compute_epsilon=self.config.selection_compute_epsilon,
            )
            state.population = tuple(item.genome for item in state.population_records)
            state.generation += 1
            if self._economy_enabled():
                state.generation_records = (
                    *(
                        parent_records
                        if self.config.shuffle_seeds and self.config.reevaluate_parents
                        else ()
                    ),
                    *child_records,
                )
            self._record_history(state)
            stop = self._stop_reason(state)
            if stop is not None:
                state.economy["stopped"] = stop
                state.economy["stopped_at_generation"] = int(state.generation)
            if checkpoint_path is not None and state.generation % self.config.checkpoint_every == 0:
                self._write_checkpoint(state, checkpoint_path)
                if on_generation is not None:
                    on_generation(state.generation, checkpoint_path)
            if len(child_records) < len(children) or state.budget_exhausted or stop:
                break
        if checkpoint_path is not None:
            self._write_checkpoint(state, checkpoint_path)
            if on_generation is not None:
                on_generation(state.generation, checkpoint_path)
        result = self._result(state, checkpoint_path)
        if self.holdout_evaluator is not None and result.pareto_front:
            result.holdout = self.evaluate_holdout(result.pareto_front)
        return result

    def _within_k_window(
        self, records: tuple[EvaluatedGenome, ...], generation: int
    ) -> tuple[EvaluatedGenome, ...]:
        """Survivor candidates for ``generation``: those inside its K window.

        When fewer than ``population_size`` fit, the nearest out-of-window
        genomes fill the gap so the population never shrinks.
        """

        bounds = self.config.k_window_bounds(generation)
        if bounds is None:
            return records
        low, high = bounds

        def gap(item: EvaluatedGenome) -> int:
            k = _genome_num_steps(item.genome, self.config)
            return max(low - k, k - high, 0)

        inside = tuple(item for item in records if gap(item) == 0)
        if len(inside) >= self.config.population_size:
            return inside
        outside = sorted(
            (item for item in records if gap(item) > 0),
            key=lambda item: (gap(item), -item.reward),
        )
        return inside + tuple(outside[: self.config.population_size - len(inside)])

    def evaluate_holdout(
        self,
        schedules: Iterable[LoopGenome | EvaluatedGenome],
    ) -> tuple[EvaluatedGenome, ...]:
        """Evaluate selected schedules on an isolated holdout cache/split."""

        if self.holdout_evaluator is None:
            raise ValueError("holdout_evaluator was not configured")
        cache = self._new_cache(split="holdout")
        # This state is intentionally independent of the fitness budget and
        # cache; holdout scores must never influence parent selection.
        state = _RunState(
            rng=random.Random(self.config.seed),
            cache=cache,
            generation=0,
            population=(),
            population_records=(),
            archive={},
            history=[],
            baseline=None,
        )
        default_context = self._context(
            split="holdout", denoising_steps=self.config.denoising_steps
        )
        result: list[EvaluatedGenome] = []
        for item in schedules:
            genome = item.genome if isinstance(item, EvaluatedGenome) else item
            context = (
                self._context(
                    split="holdout",
                    denoising_steps=_genome_num_steps(genome, self.config),
                )
                if self.config.evolve_num_steps
                else default_context
            )
            record = self._evaluate_one(
                state,
                genome,
                context,
                generation=0,
                evaluator=self.holdout_evaluator,
                cache=cache,
                count_budget=False,
                learned_state=(
                    item.learned_state
                    if isinstance(item, EvaluatedGenome)
                    else None
                ),
                optimizer_state=(
                    item.optimizer_state
                    if isinstance(item, EvaluatedGenome)
                    else None
                ),
                adaptation=(
                    item.adaptation if isinstance(item, EvaluatedGenome) else None
                ),
                force_stateful=(
                    self._stateful_enabled()
                    and callable(getattr(self.holdout_evaluator, "evaluate_with_state", None))
                ),
            )
            if record is not None:
                result.append(record)
        return tuple(result)


GeneticSearch = EvolutionarySearch
SearchEngine = EvolutionarySearch
EvaluationResult = Evaluation
DummyLoopEvaluator = DummyEvaluator


def run_search(
    evaluator: Evaluator | Callable[..., Any] | None = None,
    config: SearchConfig | Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> SearchResult:
    """Convenience wrapper used by small scripts and notebook smoke tests."""

    return EvolutionarySearch(config, evaluator, **kwargs).run()


__all__ = [
    "DummyEvaluator",
    "DummyLoopEvaluator",
    "Evaluation",
    "EvaluationCache",
    "EvaluationContext",
    "EvaluationResult",
    "EvaluatedGenome",
    "Evaluator",
    "EvolutionarySearch",
    "GeneticSearch",
    "SearchConfig",
    "SearchEngine",
    "SearchResult",
    "crossover_genomes",
    "dominates",
    "mutate_genome",
    "pareto_front",
    "run_search",
]
