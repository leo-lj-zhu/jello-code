"""Structured population seeding for the static segment-loop search.

The default ``local`` strategy favors singleton and short segment loops,
with a small long-segment exploration tail.  The original tier-balanced
library remains available as ``strategy="balanced"`` for compatibility.

Three properties of the local prior were rebalanced after measuring the two
completed pilot searches (one with the balanced
prior at ``max_traversals=3`` and one with the
first local prior at ``max_traversals=10``).  Their optima sit in different
regimes -- repeats 1--3 at extra budget 9 for the first, repeats 4--9 at
extra budget 23 for the second -- and neither run's seeding covered the
other's regime, so the library now aims for coverage rather than committing
to either:

* **Budget coverage.**  ``_local_budget_order`` spreads budgets over the
  whole feasible range.  It previously emitted a fixed ``1--4`` prefix and
  then walked inward from both ends, which put 47% of the population on
  budgets 1--4 and 28% at the top of the range while leaving the middle --
  where both optima sit -- with one seed out of 72.
* **Repeat coverage.**  ``_local_singleton_candidates`` samples interior
  segment counts, not just the extremes.  Because the repeat count a budget
  implies is roughly ``budget / segment_count``, sampling only the extremes
  produced a bimodal repeat distribution pinned to ``1`` and
  ``max_traversals``.
* **Positional coverage.**  ``_build_seed_population_local`` covers interior
  block positions with a greedy set cover over multi-block genomes instead
  of reserving one single-block seed per position.  The old pass left 3.7
  blocks touched per seed against the balanced strategy's 12.1; crossover
  recombines whole segments, so single-block parents give it little to work
  with.

None of this encodes a model-specific block list: the rules are geometric
and derived from ``num_blocks``, ``max_loops`` and ``max_traversals``.

``EvolutionarySearch._random_genome`` samples ``start``/``end`` independently
and uniformly, which clumps the compute axis on a few long segments and
almost never reaches ``max_loops`` (measured: at the GPU config, 5 of 72
random draws have >=4 loops and ``max_loops=8`` is never reached at all; see
``search.py``'s ``_repair_loops``/``_random_genome`` and the README's seeding
section for the numbers). This module builds a *structured* seed library
instead.

The compute axis is discretized into "equivalent no-loop step" tiers between
the search's ``denoising_steps`` and its ``baseline_steps`` -- the same
quantity the README states the hypothesis in.  One equivalent step costs
exactly ``num_blocks / denoising_steps`` extra block calls per step, so a
tier's target is an exact integer extra-call budget for the checked-in
configs.  For each non-identity tier, a small library of purely geometric
families (anchored single/near-single segments, contiguous tiles, evenly
spread short segments) is constructed to spend that budget *exactly*, so
``_repair_loops`` never has to mutate a seed -- a seed that repair truncates
would silently collapse into a duplicate of another seed and waste a
population slot.

Two axes of diversity fall out of the family library on purpose: which tier a
seed targets (the compute axis), and, within a tier, how many segments it
uses and how repeats are distributed across them (the structural axis).
:func:`build_seed_population` selects across both so NSGA-II's crowding
distance has resolution along the compute axis without every seed sitting on
exactly the same handful of structural shapes.

Every family here is purely geometric: segment count, repeat count, and
packing direction.  ``DummyEvaluator`` (``search.py``) rewards a fixed set of
block positions for local iteration; nothing in this module reads or depends
on that set, so a CPU smoke run measures the seeding strategy rather than a
proxy it was implicitly tuned against.

:func:`stratified_random_genome` is the companion ``genome_factory``: a
budget-exact random walk used to fill any population slots left once the
structured library and the identity genome are placed (a small ``max_loops``
with a large ``population_size``, or a caller-restricted ``families`` list).
It replaces ``_random_genome``'s independent uniform ``start``/``end`` draw,
which is what causes the skew in the first place.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from numbers import Real
import random

from jello.genome.representation import LoopGenome, SegmentLoop, TimeSpecificLoopGenome
from jello.search.evolution import (
    SearchConfig,
    _default_num_steps,
    _make_genome,
    _make_time_genome,
    _repair_genome,
    _repair_loops,
    _validate_genome,
)


#: Number of compute tiers generated when the caller does not provide an
#: explicit ``equivalent_steps`` sequence.  The endpoints come from
#: ``SearchConfig.denoising_steps`` and ``SearchConfig.baseline_steps``;
#: this constant controls only resolution and carries no model-specific step
#: values.
DEFAULT_TIER_COUNT = 7

#: Kept as an import-compatible empty sentinel.  ``build_seed_population``
#: now derives its default grid from the supplied search configuration.
DEFAULT_EQUIVALENT_STEPS: tuple[int, ...] = ()

#: Segment lengths tried by the "spread" family (many short, evenly spaced
#: segments).  A budget only lands on this family exactly when ``length``
#: divides it, so a handful of small lengths is tried rather than one -- a
#: single fixed length would silently drop out of the pool for whichever
#: tiers do not happen to be one of its multiples.
_SPREAD_LENGTHS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)

#: No family is asked to place more segments than this, independent of
#: ``max_loops`` -- past this the per-tier pool stops growing meaningfully
#: and construction cost is better spent on more tiers/families.
_MAX_FAMILY_SEGMENTS = 8

# The local prior intentionally spends most of its population on the small
# segments that the pilot run made useful, while retaining a small long-segment
# tail so the search can still falsify that prior.  These are proportions,
# rather than fixed counts, so tiny configurations degrade gracefully.
_LOCAL_SINGLETON_SHARE = 0.65
_LOCAL_SHORT_SHARE = 0.25

# Candidate construction is geometric and cheap for the normal 28-block
# PixArt configuration.  Keep unusual large configurations bounded as well;
# a seed library should never dominate the cost of starting a search.
_MAX_LOCAL_SPATIAL_SAMPLES = 256
_MAX_LOCAL_PARTITIONS = 8

# Exponent applied to the normalized position when spreading seed budgets
# across the feasible range (see ``_local_budget_order``).  Below 1.0 the
# sample leans toward cheap budgets; 1.0 would be exactly uniform.  This
# replaces the former hard-coded ``1--4`` prefix plus both-ends walk.
_LOCAL_BUDGET_WARP = 0.75

# Interior segment counts sampled per budget by the singleton family, in
# addition to the min/max counts.  Controls how many distinct repeat regimes
# a single budget contributes to the pool (see ``_local_singleton_candidates``).
_LOCAL_COUNT_SAMPLES = 4

# Share of the population reserved for multi-block singleton genomes, taken
# out of the singleton quota.  Measured on the pilot runs, the previous
# per-position coverage pass emitted one-loop genomes, leaving the population
# with 3.7 blocks touched per seed against 12.1 for the balanced strategy
# (269 vs 869 total block-slots).  Crossover recombines whole segments, so a
# population of one-block parents gives it very little to work with: the
# best genome of the first run needs six specific positions to co-occur.
_LOCAL_COMBO_SHARE = 0.30

# Fewest singleton loops a genome must carry to count toward the multi-block
# class above.  Kept small so low budgets, which cannot afford many segments,
# still contribute to the class instead of leaving it empty.
_LOCAL_COMBO_MIN_LOOPS = 3


@dataclass(frozen=True)
class SeedRecord:
    """One structured seed genome and the tier/family that produced it.

    ``local`` and ``balanced`` seeds are static programs; ``gated`` seeds are
    time-specific and carry their own K.
    """

    genome: LoopGenome | TimeSpecificLoopGenome
    family: str
    equivalent_steps: int | float
    extra_block_calls: int


def default_equivalent_steps(
    config: SearchConfig,
    *,
    count: int = DEFAULT_TIER_COUNT,
) -> tuple[int, ...]:
    """Return an evenly spaced equivalent-step grid for ``config``.

    The first point is the configured candidate step count.  The last point is
    the largest uniformly feasible no-loop equivalent count, which includes
    the configured reference count when the compute cap permits it and also
    covers an explicitly larger cap.  Integer rounding can collapse
    neighboring points for a short range; duplicates are removed while the
    endpoints are retained.  A caller can pass an explicit grid to
    :func:`build_seed_population` when a different resolution is desired.
    """

    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")
    start = int(config.denoising_steps)
    # ``effective_max_block_calls_per_step`` is the actual uniform schedule
    # allowance after total/per-step cap intersection.  Convert it back to an
    # equivalent no-loop step count and floor it so the endpoint never maps to
    # a seed budget that repair would have to truncate.
    capacity = (
        config.effective_max_block_calls_per_step * config.denoising_steps
    ) // config.num_blocks
    stop = max(start, capacity)
    if count == 1 or start == stop:
        return (start,)
    if count == 2:
        return (start, stop)
    values = {
        int(round(start + (stop - start) * index / (count - 1)))
        for index in range(count)
    }
    values.add(start)
    values.add(stop)
    return tuple(sorted(values))


def _extra_calls_for_equivalent_steps(config: SearchConfig, equivalent_steps: int) -> int:
    """Extra block calls/step an "equivalent no-loop step" target implies.

    One equivalent no-loop step costs ``num_blocks / denoising_steps`` extra
    calls per step (the README's compute-comparison arithmetic).  Rounds to
    the nearest integer so a non-PixArt config still gets a usable grid.
    """

    numerator = config.num_blocks * (int(equivalent_steps) - config.denoising_steps)
    return round(numerator / config.denoising_steps)


def tile_slots(num_blocks: int, k: int) -> tuple[tuple[int, int], ...]:
    """Partition ``[0, num_blocks)`` into ``k`` contiguous, near-equal slots."""

    if k <= 0:
        raise ValueError("k must be positive")
    if k > num_blocks:
        raise ValueError("k cannot exceed num_blocks")
    base, remainder = divmod(num_blocks, k)
    slots: list[tuple[int, int]] = []
    cursor = 0
    for index in range(k):
        length = base + (1 if index < remainder else 0)
        slots.append((cursor, cursor + length - 1))
        cursor += length
    return tuple(slots)


def spread_slots(num_blocks: int, k: int, length: int) -> tuple[tuple[int, int], ...] | None:
    """``k`` equal-length segments with evenly spaced starts, or ``None``.

    Returns ``None`` when ``k`` segments of ``length`` blocks each would not
    fit in ``num_blocks`` without overlapping.
    """

    if k <= 0 or length <= 0:
        raise ValueError("k and length must be positive")
    total = k * length
    if total > num_blocks:
        return None
    gap_total = num_blocks - total
    base_gap, remainder = divmod(gap_total, k + 1)
    slots: list[tuple[int, int]] = []
    cursor = 0
    for index in range(k):
        cursor += base_gap + (1 if index < remainder else 0)
        slots.append((cursor, cursor + length - 1))
        cursor += length
    return tuple(slots)


def allocate(
    lengths: Sequence[int],
    budget: int,
    max_repeats: int,
    order: str,
) -> tuple[int, ...] | None:
    """Assign a per-segment repeat count that spends ``budget`` exactly.

    Every entry in ``lengths`` must be equal -- the only shape this allocator
    is asked to solve, since :func:`tile_slots` and :func:`spread_slots` both
    produce equal-length slots.  The total repeat *units* needed is
    ``budget // length``; if that does not divide evenly, the budget cannot be
    hit exactly with this family and ``None`` is returned rather than a
    genome that ``_repair_loops`` would have to truncate.

    ``order`` controls how the units are spread across segments:

    * ``"front"`` -- saturate the earliest segments to ``max_repeats`` first;
    * ``"back"`` -- saturate the latest segments to ``max_repeats`` first;
    * ``"even"`` -- round-robin the units so counts differ by at most one.

    ``front``/``back`` bias toward a few heavily repeated segments; ``even``
    biases toward many lightly repeated ones instead -- the structural axis
    :func:`build_seed_population` selects across within a tier.
    """

    if not lengths:
        return None
    length = lengths[0]
    if any(item != length for item in lengths):
        raise ValueError("allocate requires equal-length segments")
    if length <= 0 or max_repeats < 0 or budget < 0:
        raise ValueError("length must be positive; max_repeats/budget non-negative")
    units, remainder = divmod(budget, length)
    if remainder:
        return None
    count = len(lengths)
    if units > count * max_repeats:
        return None
    counts = [0] * count
    if order == "even":
        for index in range(units):
            counts[index % count] += 1
    elif order == "front":
        remaining = units
        for index in range(count):
            take = min(max_repeats, remaining)
            counts[index] = take
            remaining -= take
    elif order == "back":
        remaining = units
        for index in reversed(range(count)):
            take = min(max_repeats, remaining)
            counts[index] = take
            remaining -= take
    else:
        raise ValueError(f"unknown allocation order {order!r}")
    return tuple(counts)


def _anchored_exact(
    num_blocks: int,
    budget: int,
    max_repeats: int,
    *,
    anchor: str,
) -> tuple[SegmentLoop, ...] | None:
    """One or two segments that spend ``budget`` exactly, packed at ``anchor``.

    This is the family that guarantees every tier is reachable: for any
    ``0 < budget <= num_blocks * max_repeats`` it picks the largest per-block
    repeat count that still fits a single segment, then appends a
    single-traversal remainder segment that absorbs whatever the division
    left over.  Adjacent-but-distinct segments are legal in the
    representation, which is what makes this packing valid.
    """

    if budget <= 0 or max_repeats <= 0:
        return None
    if budget > num_blocks * max_repeats:
        return None
    repeats = min(max_repeats, max(1, math.ceil(budget / num_blocks)))
    main_length, remainder = divmod(budget, repeats)
    if main_length <= 0:
        return None
    span = main_length + remainder
    if span > num_blocks:
        return None
    if anchor == "front":
        base = 0
    elif anchor == "back":
        base = num_blocks - span
    elif anchor == "center":
        base = (num_blocks - span) // 2
    else:
        raise ValueError(f"unknown anchor {anchor!r}")
    segments = [SegmentLoop(base, base + main_length - 1, repeats)]
    if remainder:
        segments.append(SegmentLoop(base + main_length, base + span - 1, 1))
    return tuple(segments)


def _whole_stack(num_blocks: int, budget: int, max_repeats: int) -> tuple[SegmentLoop, ...] | None:
    """A single segment covering every block, or ``None`` if not exact."""

    if budget <= 0:
        return None
    repeats, remainder = divmod(budget, num_blocks)
    if remainder or repeats <= 0 or repeats > max_repeats:
        return None
    return (SegmentLoop(0, num_blocks - 1, repeats),)


def _anchor_candidates(config: SearchConfig, budget: int) -> list[tuple[str, tuple[SegmentLoop, ...]]]:
    out: list[tuple[str, tuple[SegmentLoop, ...]]] = []
    for name, anchor in (("head_block", "front"), ("tail_block", "back"), ("center_block", "center")):
        loops = _anchored_exact(config.num_blocks, budget, config.max_traversals, anchor=anchor)
        if loops:
            out.append((name, loops))
    whole = _whole_stack(config.num_blocks, budget, config.max_traversals)
    if whole:
        out.append(("whole_stack", whole))
    return out


def _tile_candidates(config: SearchConfig, budget: int) -> list[tuple[str, tuple[SegmentLoop, ...]]]:
    out: list[tuple[str, tuple[SegmentLoop, ...]]] = []
    max_k = min(config.max_loops, _MAX_FAMILY_SEGMENTS)
    for k in range(2, max_k + 1):
        if config.num_blocks % k:
            # Only equal-length tiles are attempted; see allocate()'s
            # equal-length requirement.
            continue
        slots = tile_slots(config.num_blocks, k)
        lengths = [end - start + 1 for start, end in slots]
        for order in ("even", "front", "back"):
            counts = allocate(lengths, budget, config.max_traversals, order)
            if counts is None:
                continue
            loops = tuple(
                SegmentLoop(start, end, repeats)
                for (start, end), repeats in zip(slots, counts)
                if repeats > 0
            )
            if loops:
                out.append((f"tile{k}_{order}", loops))
    return out


def _spread_candidates(config: SearchConfig, budget: int) -> list[tuple[str, tuple[SegmentLoop, ...]]]:
    out: list[tuple[str, tuple[SegmentLoop, ...]]] = []
    max_k = min(config.max_loops, _MAX_FAMILY_SEGMENTS)
    for k in range(2, max_k + 1):
        for length in _SPREAD_LENGTHS:
            slots = spread_slots(config.num_blocks, k, length)
            if slots is None:
                continue
            for order in ("even", "front", "back"):
                counts = allocate([length] * k, budget, config.max_traversals, order)
                if counts is None:
                    continue
                loops = tuple(
                    SegmentLoop(start, end, repeats)
                    for (start, end), repeats in zip(slots, counts)
                    if repeats > 0
                )
                if loops:
                    out.append((f"spread{k}_len{length}_{order}", loops))
    return out


def _family_candidates(config: SearchConfig, budget: int) -> list[tuple[str, tuple[SegmentLoop, ...]]]:
    """Every family's attempt at spending ``budget`` exactly, unfiltered."""

    candidates = (
        _anchor_candidates(config, budget)
        + _tile_candidates(config, budget)
        + _spread_candidates(config, budget)
    )
    return [
        (name, _stage_localize_loops(config, loops))
        for name, loops in candidates
        if 0 < len(_stage_localize_loops(config, loops)) <= config.max_loops
    ]


def _stage_localize_loops(
    config: SearchConfig, loops: Sequence[SegmentLoop]
) -> tuple[SegmentLoop, ...]:
    """Split candidate segments at configured multi-stream boundaries.

    Seed families are generated on a flat index range for model-agnostic
    reuse.  When a model declares stage ranges (Flux 2 is the first one), a
    crossing segment is represented by one loop per stage.  The split keeps
    the repeat count and therefore the exact extra-call budget unchanged;
    ``_repair_loops`` then provides the final canonical ordering.
    """

    if not config.stage_ranges:
        return tuple(loops)
    localized: list[SegmentLoop] = []
    for loop in loops:
        for stage_start, stage_end in config.stage_ranges:
            start = max(int(loop.start), stage_start)
            end = min(int(loop.end), stage_end)
            if start <= end:
                localized.append(SegmentLoop(start, end, loop.extra_repeats))
    return tuple(sorted(localized, key=lambda item: (item.start, item.end)))


def _mean_segment_length(genome: LoopGenome) -> float:
    lengths = [loop.length for loop in genome.loops]
    return sum(lengths) / len(lengths) if lengths else 0.0


def _build_seed_record(
    config: SearchConfig,
    family: str,
    loops: tuple[SegmentLoop, ...],
    equivalent_steps: int,
    extra_block_calls: int,
) -> SeedRecord:
    loops = _stage_localize_loops(config, loops)
    genome = LoopGenome(num_blocks=config.num_blocks, loops=loops)
    repaired = _repair_loops(genome.loops, config)
    if repaired != genome.loops:
        raise ValueError(
            f"seed family {family!r} at tier equivalent_steps={equivalent_steps} "
            f"(extra_block_calls={extra_block_calls}) is not repair-invariant; "
            "it would silently collapse into a different seed"
        )
    _validate_genome(genome, config)
    return SeedRecord(
        genome=genome,
        family=family,
        equivalent_steps=equivalent_steps,
        extra_block_calls=extra_block_calls,
    )


def _evenly_spaced(items: Sequence[SeedRecord], count: int) -> list[SeedRecord]:
    """Return ``count`` items spread across ``items``, without repeats.

    Spacing is applied to the structural axis (see
    :func:`build_seed_population`) rather than a compute axis, and nudged to
    guarantee ``count`` *distinct* entries rather than letting a rounding
    collision quietly return fewer.
    """

    total = len(items)
    if count <= 0:
        return []
    if count >= total:
        return list(items)
    if count == 1:
        return [items[total // 2]]
    used: set[int] = set()
    chosen: list[int] = []
    for index in range(count):
        target = round(index * (total - 1) / (count - 1))
        while target in used and target + 1 < total:
            target += 1
        used.add(target)
        chosen.append(target)
    return [items[index] for index in chosen]


def _build_seed_population_balanced(
    config: SearchConfig,
    *,
    seed: int | None = None,
    size: int | None = None,
    equivalent_steps: Sequence[int] | None = None,
    families: Sequence[str] | None = None,
) -> tuple[SeedRecord, ...]:
    """Build a structured, repair-invariant seed library.

    ``size`` defaults to ``config.population_size - 1``: the identity genome
    (0 loops) is not produced here because
    ``EvolutionarySearch._initial_population`` always prepends it itself, and
    a tier whose budget rounds to zero (an equivalent step equal to
    ``denoising_steps``) is dropped for the same reason -- it would just be a
    duplicate of identity.

    When ``equivalent_steps`` is omitted, a seven-point grid is derived from
    the configured candidate steps and the feasible compute-cap endpoint (the
    configured reference is included whenever the cap permits it).  The grid
    is rounded and deduplicated for short step ranges, so the same routine
    supports comparisons such as 10 versus 25 as well as wider ones.

    Selection is two-axis. Outer, across the remaining tiers: ``size`` is
    split as evenly as possible (``divmod``), so every tier gets within one
    seed of the others. Inner, within a tier: candidates from every family are
    sorted by ``(num_loops, mean_segment_length, family_name)`` for a
    deterministic structural ordering, then :func:`_evenly_spaced` picks a
    spread across that order -- selecting on compute alone would over-weight
    whichever family happens to be cheapest to construct at that budget.

    ``families``, when given, restricts the family library to names that
    equal or start with one of its entries (for example ``["tile"]`` keeps
    every ``tile{k}_*`` variant and drops the anchored/spread families).  Note
    that this can leave a tier with too small a pool to guarantee reachability
    -- the anchored families are what make every tier reachable by default.
    """

    if size is None:
        size = max(0, config.population_size - 1)
    if size <= 0:
        return ()

    if equivalent_steps is None:
        equivalent_steps = default_equivalent_steps(config)

    tiers: list[tuple[int, int]] = []
    seen_budgets: set[int] = set()
    max_budget = config.effective_max_block_calls_per_step - config.num_blocks
    for steps in equivalent_steps:
        extra = _extra_calls_for_equivalent_steps(config, steps)
        if extra <= 0 or extra > max_budget or extra in seen_budgets:
            continue
        seen_budgets.add(extra)
        tiers.append((int(steps), extra))
    if not tiers:
        return ()

    pools: list[list[SeedRecord]] = []
    for equivalent, extra in tiers:
        candidates = _family_candidates(config, extra)
        unique: dict[str, SeedRecord] = {}
        for family, loops in candidates:
            if families is not None and not any(
                family == item or family.startswith(item) for item in families
            ):
                continue
            record = _build_seed_record(config, family, loops, equivalent, extra)
            unique.setdefault(record.genome.identity, record)
        pool = sorted(
            unique.values(),
            key=lambda item: (len(item.genome.loops), _mean_segment_length(item.genome), item.family),
        )
        pools.append(pool)

    n_tiers = len(pools)
    base, extra_slots = divmod(size, n_tiers)
    quotas = [base + (1 if index < extra_slots else 0) for index in range(n_tiers)]

    # First pass: cap each tier's quota at its own pool depth.  A shortfall
    # here (an undersized pool) is redistributed one seed at a time to any
    # tier that still has spare pool capacity, in a seeded-shuffled visiting
    # order so it is not always the same neighbour absorbing it -- this is
    # what keeps every tier within one seed of the others even when one
    # tier's families cannot fill their fair share exactly.
    counts = [min(quota, len(pool)) for quota, pool in zip(quotas, pools)]
    deficit = size - sum(counts)
    rng = random.Random(config.seed if seed is None else seed)
    order = list(range(n_tiers))
    rng.shuffle(order)
    while deficit > 0:
        progressed = False
        for index in order:
            if counts[index] < len(pools[index]):
                counts[index] += 1
                deficit -= 1
                progressed = True
                if deficit == 0:
                    break
        if not progressed:
            break

    selected: list[SeedRecord] = []
    for index in range(n_tiers):
        selected.extend(_evenly_spaced(pools[index], counts[index]))
    return tuple(selected[:size])


def _normalise_strategy(strategy: str) -> str:
    """Validate and canonicalise the public seed strategy name."""

    if not isinstance(strategy, str):
        raise TypeError("strategy must be a string")
    value = strategy.strip().lower()
    if value not in {"local", "balanced", "gated"}:
        raise ValueError("strategy must be 'local', 'balanced' or 'gated'")
    return value


def _sample_positions(num_blocks: int, limit: int = _MAX_LOCAL_SPATIAL_SAMPLES) -> tuple[int, ...]:
    """Return a deterministic, evenly spread set of block positions."""

    if num_blocks <= 0:
        return ()
    if num_blocks <= limit:
        return tuple(range(num_blocks))
    # Include both endpoints and distribute the remaining samples over the
    # complete range.  This is deliberately derived from ``num_blocks`` and
    # has no model-specific preferred locations.
    count = max(2, limit)
    values = {
        round(index * (num_blocks - 1) / (count - 1))
        for index in range(count)
    }
    return tuple(sorted(values))


def _effective_boundary_width(config: SearchConfig, boundary_width: int) -> int:
    """Clamp the protected edge width so tiny models retain an interior."""

    if isinstance(boundary_width, bool) or not isinstance(boundary_width, int):
        raise TypeError("boundary_width must be a non-negative integer")
    if boundary_width < 0:
        raise ValueError("boundary_width must be a non-negative integer")
    return min(boundary_width, (config.num_blocks - 1) // 2)


def _touches_protected_boundary(
    loops: Sequence[SegmentLoop],
    num_blocks: int,
    boundary_width: int,
) -> bool:
    """Whether any loop block lies in the protected prefix or suffix."""

    if boundary_width <= 0:
        return False
    first_allowed = boundary_width
    last_allowed = num_blocks - boundary_width - 1
    return any(
        loop.start < first_allowed or loop.end > last_allowed
        for loop in loops
    )


def _interior_positions(
    num_blocks: int,
    boundary_width: int,
    limit: int = _MAX_LOCAL_SPATIAL_SAMPLES,
) -> tuple[int, ...]:
    """Return evenly spread positions outside the protected edge bands."""

    first = boundary_width
    last = num_blocks - boundary_width - 1
    if first > last:
        return ()
    return tuple(
        first + offset
        for offset in _sample_positions(last - first + 1, limit)
    )


def _local_budget_order(max_budget: int, size: int) -> tuple[int, ...]:
    """Choose integer budgets that cover the feasible range evenly.

    The previous ordering hard-coded a ``1--4`` prefix and then walked the
    remaining range from both ends inward.  Measured on the two completed
    pilot searches, that put 47% of the population on budgets 1--4 and 28% on
    the top of the range, leaving the middle -- where both runs' optima
    actually sit -- with almost no representation (1 of 72 seeds in the
    12--24 band).  Because the repeat count a budget implies is roughly
    ``budget / segment_count``, a bimodal budget distribution also forces a
    bimodal *repeat* distribution: budgets of 1--4 can only produce
    ``extra_repeats=1`` seeds, and top-of-range budgets saturate against
    ``max_traversals``.  Both regimes proved unproductive.

    The ordering here instead spreads budgets across ``[1, max_budget]``
    with a mild low-end warp (``_LOCAL_BUDGET_WARP``), so every part of the
    range -- including the middle -- is represented in proportion to the
    population size.  The sequence is emitted in :func:`_spread_order`, so
    that a consumer taking only a prefix still spans the whole range.
    """

    if max_budget <= 0 or size <= 0:
        return ()
    count = min(max_budget, max(1, size))
    if count >= max_budget:
        # Every feasible budget is represented; it still matters in which
        # order, because a pool whose quota is smaller than this list only
        # ever sees a prefix of it.
        return _spread_order(range(1, max_budget + 1))
    # Warp < 1 biases the sample toward the cheap end without abandoning the
    # middle or the tail the way an explicit low-budget prefix did.
    values: list[int] = []
    for index in range(count):
        fraction = (index / (count - 1)) ** _LOCAL_BUDGET_WARP if count > 1 else 0.0
        values.append(1 + int(round(fraction * (max_budget - 1))))
    # Rounding can collide; fill forward so the requested count is met and
    # the coverage stays monotone.
    ordered = sorted(dict.fromkeys(values))
    if len(ordered) < count:
        pool = [value for value in range(1, max_budget + 1) if value not in ordered]
        # Prefer filling the widest gaps first so the added budgets improve
        # coverage rather than clustering next to what is already present.
        pool.sort(key=lambda value: -min(abs(value - item) for item in ordered))
        ordered = sorted(ordered + pool[: count - len(ordered)])
    return _spread_order(ordered[:count])


def _spread_order(values: Sequence[int]) -> tuple[int, ...]:
    """Reorder ``values`` by recursive bisection so any prefix spans the range.

    The budget list is consumed by :func:`_interleaved_local_selection`, which
    round-robins across it.  When a pool's quota is smaller than the number of
    budgets -- the usual case for the short and long classes -- a plain
    ascending order silently truncates the compute axis to its cheapest
    prefix, which is how the previous ordering left the second pilot run with no
    seeds above its mid range.  Visiting the midpoint first, then the
    midpoints of each half, keeps every prefix spread across the whole range.
    """

    items = list(values)
    if len(items) <= 2:
        return tuple(items)
    out: list[int] = []
    segments: list[tuple[int, int]] = [(0, len(items) - 1)]
    # Always emit the endpoints first: the cheapest and most expensive
    # feasible budgets are both informative, and a bisection that never
    # reaches them would drop the range's edges.
    out.append(items[0])
    out.append(items[-1])
    while segments:
        next_segments: list[tuple[int, int]] = []
        for low, high in segments:
            if high - low < 2:
                continue
            middle = (low + high) // 2
            if items[middle] not in out:
                out.append(items[middle])
            next_segments.append((low, middle))
            next_segments.append((middle, high))
        segments = next_segments
    for item in items:
        if item not in out:
            out.append(item)
    return tuple(out)


def _repeat_patterns(
    budget: int,
    count: int,
    max_repeats: int,
) -> tuple[tuple[int, ...], ...]:
    """Return a few distinct positive repeat allocations for unit segments."""

    if budget <= 0 or count <= 0 or max_repeats <= 0:
        return ()
    if budget < count or budget > count * max_repeats:
        return ()
    patterns: list[tuple[int, ...]] = []

    def add(values: Sequence[int]) -> None:
        pattern = tuple(int(value) for value in values)
        if (
            len(pattern) == count
            and all(1 <= value <= max_repeats for value in pattern)
            and sum(pattern) == budget
            and pattern not in patterns
        ):
            patterns.append(pattern)

    even = allocate([1] * count, budget, max_repeats, "even")
    front = allocate([1] * count, budget, max_repeats, "front")
    back = allocate([1] * count, budget, max_repeats, "back")
    for pattern in (even, front, back):
        if pattern is not None:
            add(pattern)
    # For larger repeat caps, include a balanced allocation with the larger
    # entries at both ends.  This adds useful repeat diversity without
    # enumerating the full composition space.
    q, remainder = divmod(budget, count)
    balanced = [q] * count
    for index in range(remainder):
        balanced[index] += 1
    add(balanced)
    add(tuple(reversed(balanced)))
    return tuple(patterns)


def _place_parts(
    num_blocks: int,
    parts: Sequence[tuple[int, int]],
    *,
    start: int,
) -> tuple[SegmentLoop, ...] | None:
    """Pack weighted segments at ``start`` without overlap."""

    if not parts or start < 0:
        return None
    total_length = sum(length for length, _ in parts)
    if total_length <= 0 or start + total_length > num_blocks:
        return None
    loops: list[SegmentLoop] = []
    cursor = start
    for length, repeats in parts:
        if length <= 0 or repeats <= 0:
            return None
        loops.append(SegmentLoop(cursor, cursor + length - 1, repeats))
        cursor += length
    return tuple(loops)


def _local_singleton_candidates(
    config: SearchConfig,
    budget: int,
) -> list[tuple[str, tuple[SegmentLoop, ...]]]:
    """Generate exact-budget genomes whose segments are all single blocks."""

    if budget <= 0 or config.max_traversals <= 0 or config.max_loops <= 0:
        return []
    positions = _sample_positions(config.num_blocks)
    out: list[tuple[str, tuple[SegmentLoop, ...]]] = []
    min_count = max(1, math.ceil(budget / config.max_traversals))
    max_count = min(budget, config.max_loops, config.num_blocks)
    if min_count > max_count:
        return []
    count_values = {min_count, max_count}
    if min_count + 1 <= max_count:
        count_values.add(min_count + 1)
    if max_count - 1 >= min_count:
        count_values.add(max_count - 1)
    # Include interior segment counts, not just the two extremes.  For a
    # fixed budget the implied repeat count is roughly ``budget / count``,
    # so sampling only ``min_count``/``max_count`` samples only the highest
    # and lowest repeat regimes -- exactly the bimodal repeat distribution
    # measured on the second pilot run (34 of 72 seeds at ``extra_repeats=1``,
    # 13 at the ``max_traversals`` ceiling, 16 anywhere in between).  The
    # two completed searches found their optima at repeat 1--3 and 4--9
    # respectively, so neither extreme can be preferred a priori; the seed
    # library should span the range instead.
    if max_count - min_count >= 2:
        span = max_count - min_count
        for numerator in range(1, _LOCAL_COUNT_SAMPLES):
            interior = min_count + round(numerator * span / _LOCAL_COUNT_SAMPLES)
            if min_count < interior < max_count:
                count_values.add(interior)
    for count in sorted(count_values):
        patterns = _repeat_patterns(budget, count, config.max_traversals)
        for pattern_index, pattern in enumerate(patterns):
            for position_index, start in enumerate(positions):
                layouts = (
                    tuple(sorted((start + offset) % config.num_blocks for offset in range(count))),
                    tuple(
                        sorted(
                            (start + round(offset * config.num_blocks / count))
                            % config.num_blocks
                            for offset in range(count)
                        )
                    ),
                )
                for layout_index, starts in enumerate(dict.fromkeys(layouts)):
                    # Packed and evenly spread singleton layouts make both
                    # local clusters and separated block positions reachable.
                    if len(starts) != count:
                        continue
                    loops = tuple(
                        SegmentLoop(block, block, repeats)
                        for block, repeats in zip(starts, pattern)
                    )
                    if sum(loop.additional_block_calls for loop in loops) != budget:
                        continue
                    if position_index == 0 and pattern_index == 0 and layout_index == 0:
                        family = "head_block"
                    elif position_index == len(positions) - 1 and pattern_index == 0 and layout_index == 0:
                        family = "tail_block"
                    elif start == config.num_blocks // 2 and pattern_index == 0 and layout_index == 0:
                        family = "center_block"
                    else:
                        family = (
                            f"singleton_pos{start:04d}_k{count}_"
                            f"v{pattern_index}_l{layout_index}"
                        )
                    out.append((family, loops))
    return out


def _short_partitions(
    budget: int,
    max_parts: int,
    max_repeats: int,
    num_blocks: int,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Find a bounded set of exact partitions using lengths one through three."""

    if budget <= 0 or max_parts <= 0 or max_repeats <= 0:
        return ()
    results: list[tuple[tuple[int, int], ...]] = []
    seen: set[tuple[tuple[int, int], ...]] = set()

    def visit(remaining: int, parts: list[tuple[int, int]]) -> None:
        if len(results) >= _MAX_LOCAL_PARTITIONS:
            return
        if remaining == 0:
            if any(length >= 2 for length, _ in parts):
                canonical = tuple(sorted(parts))
                if canonical not in seen:
                    seen.add(canonical)
                    results.append(tuple(parts))
            return
        if len(parts) >= max_parts:
            return
        remaining_parts = max_parts - len(parts) - 1
        # Length two is tried first because it directly represents the
        # observed useful two-block loops.  Length one gives mixed short
        # shapes; length three and above belong to the exploration tail.
        for length in (2, 1):
            if length > num_blocks or length > remaining:
                continue
            for repeats in range(min(max_repeats, remaining // length), 0, -1):
                left = remaining - length * repeats
                if left > remaining_parts * max_repeats * 3:
                    continue
                visit(left, parts + [(length, repeats)])
                if len(results) >= _MAX_LOCAL_PARTITIONS:
                    return

    visit(budget, [])
    return tuple(results)


def _place_parts_spread(
    num_blocks: int,
    parts: Sequence[tuple[int, int]],
    *,
    leading_gap: int,
) -> tuple[SegmentLoop, ...] | None:
    """Pack parts while distributing free blocks between their segments."""

    if not parts:
        return None
    total_length = sum(length for length, _ in parts)
    gap_total = num_blocks - total_length
    if gap_total < 0 or leading_gap < 0 or leading_gap > gap_total:
        return None
    remaining_gap = gap_total - leading_gap
    between, trailing = divmod(remaining_gap, len(parts))
    loops: list[SegmentLoop] = []
    cursor = leading_gap
    for index, (length, repeats) in enumerate(parts):
        if length <= 0 or repeats <= 0:
            return None
        loops.append(SegmentLoop(cursor, cursor + length - 1, repeats))
        cursor += length
        if index + 1 < len(parts):
            cursor += between + (1 if index < trailing else 0)
    return tuple(loops)


def _short_local_candidates(
    config: SearchConfig,
    budget: int,
) -> list[tuple[str, tuple[SegmentLoop, ...]]]:
    """Generate exact-budget candidates with only short (length <= 2) loops."""

    partitions = _short_partitions(
        budget,
        min(config.max_loops, config.num_blocks),
        config.max_traversals,
        config.num_blocks,
    )
    if not partitions:
        return []
    out: list[tuple[str, tuple[SegmentLoop, ...]]] = []
    max_start_samples = _sample_positions(config.num_blocks)
    for partition_index, partition in enumerate(partitions):
        total_length = sum(length for length, _ in partition)
        if total_length > config.num_blocks:
            continue
        gap_total = config.num_blocks - total_length
        starts = range(config.num_blocks - total_length + 1)
        if config.num_blocks - total_length + 1 > _MAX_LOCAL_SPATIAL_SAMPLES:
            starts = max_start_samples
        spread_starts = _sample_positions(gap_total + 1)
        for start in starts:
            loops = _place_parts(config.num_blocks, partition, start=start)
            if loops is None:
                continue
            if sum(loop.additional_block_calls for loop in loops) != budget:
                continue
            lengths = {loop.length for loop in loops}
            if max(lengths) > 2:
                continue
            if len(lengths) == 1 and 2 in lengths:
                family = f"tile2_local_{start:04d}_v{partition_index}"
            else:
                family = f"mixed_short_{start:04d}_v{partition_index}"
            out.append((family, loops))
        for spread_index, leading_gap in enumerate(spread_starts):
            loops = _place_parts_spread(
                config.num_blocks,
                partition,
                leading_gap=leading_gap,
            )
            if loops is None or sum(loop.additional_block_calls for loop in loops) != budget:
                continue
            lengths = {loop.length for loop in loops}
            if max(lengths) > 2:
                continue
            family = f"spread_short_{spread_index:04d}_v{partition_index}"
            out.append((family, loops))
    return out


def _local_family_matches(
    family: str,
    requested: str,
    loops: Sequence[SegmentLoop],
) -> bool:
    """Match local categories while retaining the legacy family names."""

    item = str(requested).strip().lower()
    name = family.lower()
    if name == item or name.startswith(item):
        return True
    max_length = max((loop.length for loop in loops), default=0)
    if item in {"singleton", "single", "singles", "local_singleton"}:
        return max_length <= 1
    if item in {"short", "pair", "pairs", "two_block", "mixed_short", "local_short"}:
        return 2 <= max_length <= 2
    if item in {"long", "long_loop", "long_exploration", "exploration"}:
        return max_length >= 3
    if item in {"local", "local_loop", "all_local"}:
        return max_length <= 3
    return False


def _local_equivalent_steps(config: SearchConfig, budget: int) -> float:
    """Map an integer extra-call budget to its exact no-loop equivalent."""

    return float(config.denoising_steps) + (
        float(budget) * float(config.denoising_steps) / float(config.num_blocks)
    )


def _explicit_local_tiers(
    config: SearchConfig,
    equivalent_steps: Sequence[int] | None,
) -> list[tuple[int | float, int]]:
    """Resolve an explicit equivalent-step list to exact integer budgets."""

    if equivalent_steps is None:
        return []
    tiers: list[tuple[int | float, int]] = []
    seen: set[int] = set()
    max_budget = config.effective_max_block_calls_per_step - config.num_blocks
    for value in equivalent_steps:
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
            raise TypeError("equivalent_steps must contain finite numbers")
        raw = int(value) if isinstance(value, int) else float(value)
        extra = round(
            float(config.num_blocks)
            * (float(value) - float(config.denoising_steps))
            / float(config.denoising_steps)
        )
        if extra <= 0 or extra > max_budget or extra in seen:
            continue
        seen.add(extra)
        tiers.append((raw, extra))
    return tiers


def _interleaved_local_selection(
    records: Sequence[SeedRecord],
    count: int,
    budgets: Sequence[int],
    rng: random.Random,
    selected_ids: set[str],
) -> list[SeedRecord]:
    """Select records round-robin across budgets and seeded structural order."""

    if count <= 0:
        return []
    by_budget: dict[int, list[SeedRecord]] = {}
    for record in records:
        by_budget.setdefault(record.extra_block_calls, []).append(record)
    for values in by_budget.values():
        values.sort(key=lambda item: item.genome.identity)
        rng.shuffle(values)
    offsets = {budget: 0 for budget in by_budget}
    selected: list[SeedRecord] = []
    while len(selected) < count:
        progressed = False
        for budget in budgets:
            values = by_budget.get(budget, [])
            index = offsets.get(budget, 0)
            while index < len(values) and values[index].genome.identity in selected_ids:
                index += 1
            offsets[budget] = index
            if index >= len(values):
                continue
            record = values[index]
            offsets[budget] = index + 1
            selected_ids.add(record.genome.identity)
            selected.append(record)
            progressed = True
            if len(selected) >= count:
                break
        if not progressed:
            break
    return selected


def _build_seed_population_local(
    config: SearchConfig,
    *,
    seed: int | None = None,
    size: int | None = None,
    equivalent_steps: Sequence[int] | None = None,
    families: Sequence[str] | None = None,
    boundary_width: int = 2,
) -> tuple[SeedRecord, ...]:
    """Build a local-loop-prior seed population from exact integer budgets."""

    if size is None:
        size = max(0, config.population_size - 1)
    if size <= 0:
        return ()
    max_budget = config.effective_max_block_calls_per_step - config.num_blocks
    if max_budget <= 0 or config.max_loops <= 0 or config.max_traversals <= 0:
        return ()
    boundary_width = _effective_boundary_width(config, boundary_width)

    explicit = equivalent_steps is not None
    if explicit:
        tiers = _explicit_local_tiers(config, equivalent_steps)
        budgets = tuple(extra for _, extra in tiers)
    else:
        budgets = _local_budget_order(max_budget, size)
        tiers = [( _local_equivalent_steps(config, budget), budget) for budget in budgets]
    if not tiers:
        return ()

    rng = random.Random(config.seed if seed is None else seed)
    singleton_pool: list[SeedRecord] = []
    short_pool: list[SeedRecord] = []
    long_pool: list[SeedRecord] = []
    all_pool: list[SeedRecord] = []
    seen: set[str] = set()

    for equivalent, budget in tiers:
        candidates: list[tuple[str, tuple[SegmentLoop, ...]]] = []
        candidates.extend(_local_singleton_candidates(config, budget))
        candidates.extend(_short_local_candidates(config, budget))
        # Keep the original geometric families as a deliberately small long
        # exploration tail.  It also provides an exact-budget fallback for
        # budgets that a short partition cannot represent.
        candidates.extend(
            (family, loops)
            for family, loops in _family_candidates(config, budget)
            if max((loop.length for loop in loops), default=0) >= 3
        )
        for family, loops in candidates:
            max_length = max((loop.length for loop in loops), default=0)
            # ``_stratified_random_genome_local`` and ``_local_family_matches``
            # both treat "local" as ``max_length <= 3``; use the same cut here
            # so a three-block exploration seed cannot bypass the protected
            # endpoints that every other local seed respects.
            if max_length <= 3 and _touches_protected_boundary(
                loops, config.num_blocks, boundary_width
            ):
                continue
            if families is not None and not any(
                _local_family_matches(family, item, loops) for item in families
            ):
                continue
            record = _build_seed_record(config, family, loops, equivalent, budget)
            identity = record.genome.identity
            if identity in seen:
                continue
            seen.add(identity)
            all_pool.append(record)
            if max_length <= 1:
                singleton_pool.append(record)
            elif max_length <= 2:
                short_pool.append(record)
            else:
                long_pool.append(record)

    if not all_pool:
        return ()

    selected_ids: set[str] = set()
    selected: list[SeedRecord] = []
    singleton_quota = min(len(singleton_pool), max(0, round(size * _LOCAL_SINGLETON_SHARE)))
    short_quota = min(len(short_pool), max(0, round(size * _LOCAL_SHORT_SHARE)))
    long_quota = min(len(long_pool), max(0, size - singleton_quota - short_quota))

    # Cover every interior block position at least once *across* the
    # population rather than reserving one slot per position.  The previous
    # pass emitted one single-loop genome per position, always choosing the
    # cheapest candidate, which spent roughly a third of the population on
    # one-block genomes at ``extra_block_calls == 1``.  Measured on the two
    # completed pilot searches that left 3.7 blocks touched per seed against
    # 12.1 for the balanced strategy, and crossover recombines whole
    # segments -- one-block parents give it almost nothing to work with.
    # A greedy set cover reaches the same positional coverage with far
    # fewer slots, and prefers genomes carrying several positions at once.
    if singleton_quota:
        positions = _interior_positions(config.num_blocks, boundary_width)
        uncovered = set(positions)
        singleton_only = [
            record
            for record in singleton_pool
            if record.genome.loops
            and all(loop.length == 1 for loop in record.genome.loops)
        ]
        # Identity ordering makes the scan deterministic; the key below then
        # decides, so the result does not depend on pool construction order.
        singleton_only.sort(key=lambda record: record.genome.identity)
        budget_uses: dict[int, int] = {}

        def covered_positions(record: SeedRecord) -> set[int]:
            return {loop.start for loop in record.genome.loops}

        while uncovered and len(selected) < singleton_quota:
            best: SeedRecord | None = None
            best_key: tuple[int, int] | None = None
            for record in singleton_only:
                if record.genome.identity in selected_ids:
                    continue
                gain = len(covered_positions(record) & uncovered)
                if gain == 0:
                    continue
                # Most newly covered positions wins; ties go to the budget
                # used least so far, keeping the compute axis spread instead
                # of collapsing onto the cheapest budget.
                key = (gain, -budget_uses.get(record.extra_block_calls, 0))
                if best_key is None or key > best_key:
                    best_key = key
                    best = record
            if best is None:
                break
            selected_ids.add(best.genome.identity)
            selected.append(best)
            budget_uses[best.extra_block_calls] = (
                budget_uses.get(best.extra_block_calls, 0) + 1
            )
            uncovered -= covered_positions(best)

        # Spend part of what the cover left over on further multi-block
        # genomes, round-robined across budgets (see ``_LOCAL_COMBO_SHARE``).
        remaining_slots = max(0, singleton_quota - len(selected))
        combo_quota = max(0, round(remaining_slots * _LOCAL_COMBO_SHARE))
        if combo_quota:
            combos = [
                record
                for record in singleton_pool
                if len(record.genome.loops) >= _LOCAL_COMBO_MIN_LOOPS
                and record.genome.identity not in selected_ids
            ]
            combos.sort(
                key=lambda record: (
                    -len(record.genome.loops),
                    record.extra_block_calls,
                    record.genome.identity,
                )
            )
            selected.extend(
                _interleaved_local_selection(
                    combos, combo_quota, budgets, rng, selected_ids
                )
            )

        # Reserve a little structural resolution at the cheap end.  In
        # particular, a budget of four can be represented by four singleton
        # loops, or by three/four separated singletons with varied repeat
        # counts.  Keeping both shapes prevents the broad budget round-robin
        # from collapsing this informative small-budget slice to one packed
        # candidate.
        if len(selected) < singleton_quota:
            small_shapes = [
                record
                for record in singleton_pool
                if record.extra_block_calls == 4
                and len(record.genome.loops) >= 2
                and all(loop.length == 1 for loop in record.genome.loops)
                and any(
                    next_loop.start - loop.end > 1
                    for loop, next_loop in zip(
                        record.genome.loops, record.genome.loops[1:]
                    )
                )
            ]
            small_shapes.sort(
                key=lambda record: (
                    -len(record.genome.loops),
                    tuple(loop.extra_repeats for loop in record.genome.loops),
                    record.genome.identity,
                )
            )
            if small_shapes:
                selected_ids.add(small_shapes[0].genome.identity)
                selected.append(small_shapes[0])
            if len(selected) < singleton_quota:
                signatures = {
                    tuple(loop.extra_repeats for loop in record.genome.loops)
                    for record in selected
                    if record.extra_block_calls == 4
                }
                alternate = next(
                    (
                        record
                        for record in sorted(
                            singleton_pool,
                            key=lambda item: item.genome.identity,
                        )
                        if record.extra_block_calls == 4
                        and record.genome.identity not in selected_ids
                        and tuple(loop.extra_repeats for loop in record.genome.loops)
                        not in signatures
                    ),
                    None,
                )
                if alternate is not None:
                    selected_ids.add(alternate.genome.identity)
                    selected.append(alternate)
        remaining_singletons = singleton_quota - len(selected)
        if remaining_singletons > 0:
            selected.extend(
                _interleaved_local_selection(
                    singleton_pool,
                    remaining_singletons,
                    budgets,
                    rng,
                    selected_ids,
                )
            )

    selected.extend(
        _interleaved_local_selection(short_pool, short_quota, budgets, rng, selected_ids)
    )
    selected.extend(
        _interleaved_local_selection(long_pool, long_quota, budgets, rng, selected_ids)
    )

    # A restricted family list or a tiny configuration may not have enough
    # candidates in one class.  Fill the remaining slots from the same
    # exact-budget pool while preserving uniqueness and the caller's filter.
    if len(selected) < size:
        selected.extend(
            _interleaved_local_selection(
                all_pool,
                size - len(selected),
                budgets,
                rng,
                selected_ids,
            )
        )
    return tuple(selected[:size])


# ---------------------------------------------------------------------------
# ``gated``: an early progress window plus middle-to-late depth
# ---------------------------------------------------------------------------
#
# The local prior was fitted to PixArt.  On Scale-RAE, completed frozen-GA
# searches (fixed K=25 and variable K) moved away from it on every axis.  Their
# held-out frontiers spend most extra calls on the first 1-3 calls and almost
# none past progress 0.6 (the local seeds loop at every step), use one extra
# repeat, prefer wide middle-to-late segments over span 1-2, and recruit
# blocks 25 and 30, which ``boundary_width: 2`` excludes.  This matches the
# Loop Guidance paper's Sampling-Progress Gating window [0, 0.5] and its best
# layer range [12, 27] (arXiv 2608.29160).
#
# Every seed applies ONE loop program on the steps inside a prefix window of
# sampling progress and no loops elsewhere.  Crossover cuts the flattened
# (timestep, block) chromosome, so it can still join a wide-early parent to a
# long-window single-block parent.  All positions are fractions of
# ``num_blocks``; nothing here names a Scale-RAE block.

#: A seed loops only on steps whose progress ``i / (K - 1)`` is at most the
#: window end; 0 means the first (highest-noise) call only.
_GATED_WINDOWS: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5)

#: Share of seeds that loop on every step, so the search can still falsify
#: the window rule.
_GATED_EXPLORE_SHARE = 0.125

#: ``wide`` is one segment starting in the second quarter of the stack and
#: ending in its last 30%, followed by one span-1 loop after it when that
#: fits (the frontier's ``10-23`` + ``30`` shape: 90-98% of its genomes carry
#: a late span-1 loop).  ``single`` is one or two span-1 loops in the last
#: quarter.  Bounds are inclusive fractions of ``num_blocks``.
_GATED_FAMILIES: tuple[str, ...] = ("wide", "single")
_GATED_WIDE_START = (0.25, 0.5)
_GATED_WIDE_END = (0.7, 1.0)
_GATED_SINGLE_RANGE = (0.75, 1.0)

#: Selection keeps ``extra_repeats=1`` for 83-96% of extra calls, and its
#: few repeat-2 loops are all span-1 loops on blocks 28-31.  Wide segments
#: therefore always use 1; span-1 loops use 2 with this probability.
_GATED_REPEAT2_SHARE = 0.2


def _block_range(num_blocks: int, bounds: tuple[float, float]) -> tuple[int, int]:
    """Inclusive block range for fractional ``bounds``; 32 blocks: (0.25, 0.5) -> 8..16."""

    low = min(num_blocks - 1, max(0, int(round(bounds[0] * num_blocks))))
    high = min(num_blocks - 1, max(low, int(round(bounds[1] * num_blocks))))
    return low, high


def _gated_num_steps_grid(config: SearchConfig, size: int, k_spacing: str) -> tuple[int, ...]:
    """Per-slot K, matching ``run_search._spread_seeds_over_k``'s grid."""

    if not config.evolve_num_steps or k_spacing == "fixed" or size <= 1:
        return (_default_num_steps(config),) * size
    low, high = int(config.min_num_steps), int(config.max_num_steps)
    return tuple(
        int(round(low + (high - low) * index / (size - 1))) for index in range(size)
    )


def _gated_program(
    rng: random.Random, config: SearchConfig, family: str, num_steps: int
) -> tuple[SegmentLoop, ...]:
    """Draw one step program that fits the per-step allowance at ``num_steps``."""

    num_blocks = config.num_blocks
    budget = config.max_block_calls_per_step_for(num_steps) - num_blocks
    if budget < 1:
        return ()
    single_repeats = 2 if rng.random() < _GATED_REPEAT2_SHARE else 1
    single_repeats = max(1, min(single_repeats, int(config.max_traversals), budget))
    loops: list[SegmentLoop] = []
    if family == "wide":
        start = rng.randint(*_block_range(num_blocks, _GATED_WIDE_START))
        end_low, end_high = _block_range(num_blocks, _GATED_WIDE_END)
        end = rng.randint(max(start, end_low), end_high)
        # Keep the end when the step cannot afford the whole segment: the
        # frontier's late blocks are its most consistently selected ones.
        start = max(start, end - budget + 1)
        loops.append(SegmentLoop(start, end, 1))
        budget -= end - start + 1
        if end + 1 < num_blocks and budget >= single_repeats:
            block = rng.randint(end + 1, num_blocks - 1)
            loops.append(SegmentLoop(block, block, single_repeats))
    elif family == "single":
        low, high = _block_range(num_blocks, _GATED_SINGLE_RANGE)
        count = min(rng.choice((1, 2)), high - low + 1, budget // single_repeats)
        for block in sorted(rng.sample(range(low, high + 1), count)):
            loops.append(SegmentLoop(block, block, single_repeats))
    else:
        raise ValueError(f"unknown gated family {family!r}")
    return _repair_loops(
        loops, config, num_steps=num_steps if config.evolve_num_steps else None
    )


def _gated_genome(
    rng: random.Random, config: SearchConfig, family: str, window: float, num_steps: int
) -> TimeSpecificLoopGenome | None:
    """Apply one drawn program on the steps inside ``[0, window]``.

    Returns ``None`` when nothing fits, which only happens when ``num_steps``
    leaves no per-step allowance for any extra block call.
    """

    num_steps = max(1, int(num_steps))
    program = _gated_program(rng, config, family, num_steps)
    if not program:
        return None
    empty = _make_genome(config.num_blocks, ())
    looped = _make_genome(config.num_blocks, program)
    last = max(1, num_steps - 1)
    schedules = [looped if index / last <= window + 1e-9 else empty for index in range(num_steps)]
    genome = _make_time_genome(schedules, config, num_steps=num_steps)
    # Only the global ceiling can still bind; repair prunes late steps first,
    # which shrinks the window rather than distorting the program.
    genome = _repair_genome(genome, config)
    _validate_genome(genome, config)
    return genome


def _gated_record(genome: TimeSpecificLoopGenome, family: str, window: float, config: SearchConfig) -> SeedRecord:
    extra = int(genome.num_block_calls) - int(genome.num_steps) * config.num_blocks
    return SeedRecord(
        genome=genome,
        family=f"gated_{family}_s{window:g}",
        equivalent_steps=genome.num_block_calls / config.num_blocks,
        extra_block_calls=extra,
    )


def _require_time_specific(config: SearchConfig) -> None:
    if not config.time_specific:
        raise ValueError(
            "search.seeds.strategy 'gated' builds time-specific seeds; "
            "set search.time_specific: true"
        )


def _build_seed_population_gated(
    config: SearchConfig,
    *,
    seed: int | None,
    size: int | None,
    k_spacing: str,
) -> tuple[SeedRecord, ...]:
    """Stratify seeds over (family, window) cells and the K grid.

    Slots walk the K grid in ascending order while the cells cycle, so every
    cell is represented across the whole K range.  An evenly spaced
    ``_GATED_EXPLORE_SHARE`` of slots uses the full trajectory instead.
    """

    _require_time_specific(config)
    size = max(0, config.population_size - 1 if size is None else int(size))
    rng = random.Random(config.seed if seed is None else seed)
    steps_grid = _gated_num_steps_grid(config, size, k_spacing)
    explore_count = int(round(size * _GATED_EXPLORE_SHARE))
    explore = {
        int(round((index + 0.5) * size / explore_count)) for index in range(explore_count)
    } if explore_count else set()
    cells = [(family, window) for window in _GATED_WINDOWS for family in _GATED_FAMILIES]
    records: list[SeedRecord] = []
    seen: set[str] = set()
    cell_index = explore_index = 0
    for slot, num_steps in enumerate(steps_grid):
        if slot in explore:
            family, window = _GATED_FAMILIES[explore_index % len(_GATED_FAMILIES)], 1.0
            explore_index += 1
        else:
            family, window = cells[cell_index % len(cells)]
            cell_index += 1
        # A few redraws usually resolve a duplicate; a slot that stays
        # duplicated is left for the stratified random fill.
        for _ in range(16):
            genome = _gated_genome(rng, config, family, window, num_steps)
            if genome is None:
                break
            if genome.fingerprint not in seen:
                seen.add(genome.fingerprint)
                records.append(_gated_record(genome, family, window, config))
                break
    return tuple(records)


def _stratified_random_genome_gated(rng: random.Random, config: SearchConfig) -> TimeSpecificLoopGenome:
    """Fill genome from the same prior, with K drawn uniformly."""

    _require_time_specific(config)
    for _ in range(64):
        num_steps = (
            rng.randint(int(config.min_num_steps), int(config.max_num_steps))
            if config.evolve_num_steps
            else _default_num_steps(config)
        )
        window = 1.0 if rng.random() < _GATED_EXPLORE_SHARE else rng.choice(_GATED_WINDOWS)
        genome = _gated_genome(rng, config, rng.choice(_GATED_FAMILIES), window, num_steps)
        if genome is not None:
            return genome
    empty = _make_genome(config.num_blocks, ())
    num_steps = _default_num_steps(config)
    return _make_time_genome([empty] * num_steps, config, num_steps=num_steps)


def build_seed_population(
    config: SearchConfig,
    *,
    seed: int | None = None,
    size: int | None = None,
    equivalent_steps: Sequence[int] | None = None,
    families: Sequence[str] | None = None,
    strategy: str = "local",
    boundary_width: int = 2,
    k_spacing: str = "uniform",
) -> tuple[SeedRecord, ...]:
    """Build initial genomes using the local-loop prior by default.

    ``strategy="local"`` spends roughly 65% of the available slots on
    singleton loops, 25% on two-block mixtures, and the remainder on longer
    geometric exploration.  When ``equivalent_steps`` is omitted it
    samples direct integer extra-call budgets, with budgets 1--4 explicitly
    represented before spreading across the feasible range.  The legacy
    tier-balanced library remains available with ``strategy="balanced"``.
    Local singleton and short candidates avoid the first and last
    ``boundary_width`` blocks; the balanced strategy ignores this option.

    ``strategy="gated"`` builds time-specific seeds that loop only inside an
    early progress window (see the ``gated`` section above).  It ignores
    ``boundary_width``, rejects ``equivalent_steps``/``families``, and places
    each seed at its own K following ``k_spacing``.
    """

    resolved = _normalise_strategy(strategy)
    if resolved == "gated":
        if equivalent_steps is not None or families is not None:
            raise ValueError(
                "search.seeds.equivalent_steps and families do not apply to the 'gated' strategy"
            )
        return _build_seed_population_gated(config, seed=seed, size=size, k_spacing=k_spacing)
    if resolved == "balanced":
        return _build_seed_population_balanced(
            config,
            seed=seed,
            size=size,
            equivalent_steps=equivalent_steps,
            families=families,
        )
    return _build_seed_population_local(
        config,
        seed=seed,
        size=size,
        equivalent_steps=equivalent_steps,
        families=families,
        boundary_width=boundary_width,
    )


def _stratified_random_genome_balanced(rng: random.Random, config: SearchConfig) -> LoopGenome:
    """Budget-exact random genome; the ``genome_factory`` fill companion.

    Draws a target extra-call budget uniformly from the reachable range, then
    lays out segments left to right, each with an independently drawn length
    and repeat count, tracking the remaining budget as it goes so the total
    never exceeds what was drawn. Because every step keeps the running total
    inside budget and every segment ends before the next starts, the result
    never needs ``_repair_loops`` to intervene, unlike ``_random_genome``'s
    independent uniform ``start``/``end`` draw (which is what produces the
    skew described in this module's docstring).
    """

    max_budget = config.effective_max_block_calls_per_step - config.num_blocks
    if max_budget <= 0 or config.max_traversals <= 0 or config.max_loops <= 0:
        return LoopGenome(num_blocks=config.num_blocks, loops=())

    remaining = rng.randint(0, max_budget)
    cursor = 0
    segments: list[SegmentLoop] = []
    num_blocks = config.num_blocks
    max_repeats = config.max_traversals
    while remaining > 0 and cursor < num_blocks and len(segments) < config.max_loops:
        room = num_blocks - cursor
        repeats = rng.randint(1, max(1, min(max_repeats, remaining)))
        max_length = remaining // repeats
        if max_length < 1:
            break
        length = rng.randint(1, max(1, min(room, max_length)))
        # Blocks are as scarce as budget here.  A gap drawn over the whole
        # remaining room can strand the calls still to be placed, which is what
        # starves the expensive tiers; reserve the blocks the rest of the
        # budget needs at its densest (``max_repeats`` traversals each) before
        # deciding how far to skip ahead.
        reserved = -(-max(0, remaining - length * repeats) // max_repeats)
        gap = rng.randint(0, max(0, room - length - reserved))
        start = cursor + gap
        end = start + length - 1
        segments.append(SegmentLoop(start, end, repeats))
        remaining -= length * repeats
        cursor = end + 1

    # The walk spends blocks as well as budget, so a large target can run out
    # of room -- gaps and a filled `max_loops` both strand calls that were
    # drawn but never placed.  Left alone that biases realized cost below the
    # drawn target (measured: 4.1 of 21 calls unspent on average, and only 54%
    # of draws spending their target in full), which reintroduces exactly the
    # cheap-end skew this function exists to remove.  Spend the remainder on
    # the segments already placed, shortest first because a short segment buys
    # the finest granularity per extra traversal.  Positions never move and the
    # total only ever decreases toward the drawn target, so the result stays
    # within budget and repair-invariant.
    if remaining > 0 and segments:
        by_length = sorted(range(len(segments)), key=lambda i: (segments[i].length, i))
        progress = True
        while remaining > 0 and progress:
            progress = False
            for index in by_length:
                loop = segments[index]
                if loop.extra_repeats >= max_repeats or loop.length > remaining:
                    continue
                segments[index] = SegmentLoop(loop.start, loop.end, loop.extra_repeats + 1)
                remaining -= loop.length
                progress = True
                if remaining <= 0:
                    break

    return LoopGenome(num_blocks=num_blocks, loops=tuple(segments))


def _stratified_random_genome_local(
    rng: random.Random,
    config: SearchConfig,
    boundary_width: int = 2,
) -> LoopGenome:
    """Draw a repair-invariant genome from the local-loop prior."""

    max_budget = config.effective_max_block_calls_per_step - config.num_blocks
    if max_budget <= 0 or config.max_traversals <= 0 or config.max_loops <= 0:
        return LoopGenome(num_blocks=config.num_blocks, loops=())
    boundary_width = _effective_boundary_width(config, boundary_width)
    interior_blocks = max(0, config.num_blocks - 2 * boundary_width)

    def draw_budget(capacity: int) -> int:
        """Bias a category toward local low-cost budgets but retain its tail."""

        capacity = min(max_budget, max(0, capacity))
        if capacity <= 0 or rng.random() < 0.04:
            return 0
        # Most draws favor the cheap end; the uniform mixture keeps the
        # expensive end represented for exploration.
        fraction = rng.random() ** (2 if rng.random() < 0.82 else 1)
        return min(capacity, int(round(fraction * capacity)))

    singleton_capacity = min(
        max_budget,
        config.max_loops * config.max_traversals,
        interior_blocks * config.max_traversals,
    )
    short_capacity = min(
        max_budget,
        config.max_loops * 2 * config.max_traversals,
        interior_blocks * config.max_traversals,
    )
    category_draw = rng.random()
    if category_draw < _LOCAL_SINGLETON_SHARE:
        categories = ("singleton", "short", "long")
    elif category_draw < _LOCAL_SINGLETON_SHARE + _LOCAL_SHORT_SHARE:
        categories = ("short", "singleton", "long")
    else:
        categories = ("long", "short", "singleton")

    for category in categories:
        if category == "singleton":
            budget = draw_budget(singleton_capacity)
            candidates = [
                (family, loops)
                for family, loops in _local_singleton_candidates(config, budget)
                if not _touches_protected_boundary(
                    loops, config.num_blocks, boundary_width
                )
            ]
        elif category == "short":
            budget = draw_budget(short_capacity)
            candidates = [
                (family, loops)
                for family, loops in _short_local_candidates(config, budget)
                if not _touches_protected_boundary(
                    loops, config.num_blocks, boundary_width
                )
            ]
        else:
            budget = draw_budget(max_budget)
            candidates = [
                (family, loops)
                for family, loops in _family_candidates(config, budget)
                if max((loop.length for loop in loops), default=0) >= 3
                and (
                    max((loop.length for loop in loops), default=0) >= 4
                    or not _touches_protected_boundary(
                        loops, config.num_blocks, boundary_width
                    )
                )
            ]
        if not candidates:
            continue
        _, loops = rng.choice(candidates)
        genome = LoopGenome(num_blocks=config.num_blocks, loops=loops)
        if genome.num_block_calls - genome.num_blocks == budget:
            return genome

    # An unusually large cap can exceed what the short geometry can express.
    # The old exact family library is the bounded fallback; if it also has no
    # representation, identity is the only valid answer.
    budget = draw_budget(max_budget)
    for _, loops in _family_candidates(config, budget):
        genome = LoopGenome(num_blocks=config.num_blocks, loops=loops)
        if max((loop.length for loop in loops), default=0) <= 3 and _touches_protected_boundary(
            loops, config.num_blocks, boundary_width
        ):
            continue
        if genome.num_block_calls - genome.num_blocks == budget:
            return genome
    return LoopGenome(num_blocks=config.num_blocks, loops=())


def stratified_random_genome(
    rng: random.Random,
    config: SearchConfig,
    *,
    strategy: str = "local",
    boundary_width: int = 2,
) -> LoopGenome | TimeSpecificLoopGenome:
    """Draw a bounded random fill genome using the requested prior."""

    resolved = _normalise_strategy(strategy)
    if resolved == "gated":
        return _stratified_random_genome_gated(rng, config)
    if resolved == "balanced":
        return _stratified_random_genome_balanced(rng, config)
    return _stratified_random_genome_local(rng, config, boundary_width)


__all__ = [
    "DEFAULT_EQUIVALENT_STEPS",
    "DEFAULT_TIER_COUNT",
    "SeedRecord",
    "allocate",
    "build_seed_population",
    "default_equivalent_steps",
    "spread_slots",
    "stratified_random_genome",
    "tile_slots",
]
