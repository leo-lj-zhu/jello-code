"""Model-agnostic representations for DiT segment loops.

The first loop-search experiment only needs one graph operation: execute a
contiguous segment of blocks one or more additional times.  This module keeps
that representation independent of PyTorch and of any particular diffusion
model.  Model-specific graph compilation lives in :mod:`jello.models.families`.

Block indices are inclusive.  For example, ``SegmentLoop(2, 4, 1)`` expands
the ordinary block order ``0, 1, 2, 3, 4, 5`` to
``0, 1, 2, 3, 4, 2, 3, 4, 5``.  The same block objects are called on every
traversal; a loop therefore models shared weights rather than a copied block.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, TypeVar

# ``jello.genome.damping`` is pure stdlib and ``jello``/``jello.genome`` import no
# framework, so this keeps the representation free of PyTorch as documented
# above while letting the graph builders and this module share one definition
# of what a damping mode is.
from jello.genome.damping import (
    BLOCK as _DAMPING_BLOCK,
    NONE as _DAMPING_NONE,
    SEGMENT as _DAMPING_SEGMENT,
    normalize_loop_damping,
)


_ValueT = TypeVar("_ValueT")
_Block = Callable[..., _ValueT]


def _check_int(name: str, value: object, *, minimum: int | None = None) -> int:
    """Validate an integer field without accepting booleans as integers."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True, slots=True, order=True)
class SegmentLoop:
    """One contiguous loop in a transformer block sequence.

    ``start`` and ``end`` are inclusive block indices.  ``extra_repeats`` is
    the number of *additional* traversals after the first ordinary traversal,
    so ``1`` means that the segment is executed twice in total.  The default
    makes ``SegmentLoop(start, end)`` represent one extra traversal while
    allowing genetic operators to use ``extra_repeats=0`` as a no-op allele.
    """

    start: int
    end: int
    extra_repeats: int = 1

    def __post_init__(self) -> None:
        _check_int("start", self.start, minimum=0)
        _check_int("end", self.end, minimum=0)
        _check_int("extra_repeats", self.extra_repeats, minimum=0)
        if self.end < self.start:
            raise ValueError(
                f"end must be >= start for a segment loop, got "
                f"start={self.start}, end={self.end}"
            )

    @property
    def length(self) -> int:
        """Number of distinct block positions in the segment."""

        return self.end - self.start + 1

    @property
    def traversals(self) -> int:
        """Total traversals of the segment, including its first traversal."""

        return 1 + self.extra_repeats

    @property
    def additional_block_calls(self) -> int:
        """Additional block calls introduced by this loop."""

        return self.length * self.extra_repeats

    def to_dict(self) -> dict[str, int]:
        """Return the stable, storage-friendly representation."""

        return {
            "start": self.start,
            "end": self.end,
            "extra_repeats": self.extra_repeats,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SegmentLoop":
        """Construct a segment from a serialized mapping."""

        if not isinstance(data, Mapping):
            raise TypeError(
                f"segment loop must be a mapping, got {type(data).__name__}"
            )
        try:
            start = data["start"]
            end = data["end"]
        except KeyError as exc:
            raise ValueError(f"segment loop is missing {exc.args[0]!r}") from exc
        return cls(
            start=start,
            end=end,
            extra_repeats=data.get("extra_repeats", 1),
        )


@dataclass(frozen=True, slots=True)
class LoopGenome:
    """A canonical, non-nested collection of static segment loops.

    Segments are inclusive and must be supplied in ascending ``start`` order.
    Distinct segments may be adjacent (for example ``[0, 1]`` followed by
    ``[2, 3]``), but they may not overlap or contain one another.  This keeps
    the initial GA search space simple while leaving room for richer graph
    operations in a future representation.
    """

    num_blocks: int
    loops: tuple[SegmentLoop, ...] = ()

    def __post_init__(self) -> None:
        _check_int("num_blocks", self.num_blocks, minimum=1)

        try:
            raw_loops = tuple(self.loops)
        except TypeError as exc:
            raise TypeError("loops must be an iterable of SegmentLoop values") from exc

        parsed: list[SegmentLoop] = []
        for loop in raw_loops:
            if isinstance(loop, SegmentLoop):
                parsed.append(loop)
            elif isinstance(loop, Mapping):
                # Accepting mappings is useful when a GA population is read
                # straight from JSON, while the in-memory representation
                # remains strongly typed and immutable.
                parsed.append(SegmentLoop.from_dict(loop))
            else:
                raise TypeError(
                    "loops must contain SegmentLoop values, got "
                    f"{type(loop).__name__}"
                )

        # A zero-repeat allele is a useful mutation intermediate, but is a
        # semantic no-op.  Removing it here makes equality and canonical JSON
        # suitable for population deduplication.
        parsed = [loop for loop in parsed if loop.extra_repeats > 0]

        previous: SegmentLoop | None = None
        for loop in parsed:
            if loop.end >= self.num_blocks:
                raise ValueError(
                    f"loop [{loop.start}, {loop.end}] exceeds num_blocks="
                    f"{self.num_blocks}"
                )
            if previous is not None:
                if loop.start <= previous.start:
                    raise ValueError(
                        "loops must be supplied in strictly increasing start "
                        f"order: {previous} then {loop}"
                    )
                if loop.start <= previous.end:
                    raise ValueError(
                        "segment loops may not overlap or nest: "
                        f"{previous} and {loop}"
                    )
            previous = loop

        object.__setattr__(self, "loops", tuple(parsed))

    @property
    def segments(self) -> tuple[SegmentLoop, ...]:
        """Alias used by callers that call loops ``segments``."""

        return self.loops

    @property
    def is_identity(self) -> bool:
        """Whether this genome executes each block exactly once."""

        return not self.loops

    def expanded_block_order(self) -> tuple[int, ...]:
        """Return block indices in the exact execution order.

        The returned tuple has one entry per block call.  It is deliberately
        model agnostic and makes a small deterministic oracle for CPU tests,
        cost accounting, and future non-PyTorch backends.
        """

        order: list[int] = []
        cursor = 0
        for loop in self.loops:
            order.extend(range(cursor, loop.start))
            segment = range(loop.start, loop.end + 1)
            for _ in range(loop.traversals):
                order.extend(segment)
            cursor = loop.end + 1
        order.extend(range(cursor, self.num_blocks))
        return tuple(order)

    @property
    def expanded_order(self) -> tuple[int, ...]:
        """Read-only alias for :meth:`expanded_block_order`."""

        return self.expanded_block_order()

    @property
    def num_block_calls(self) -> int:
        """Number of block invocations for one denoising step."""

        return self.num_blocks + sum(
            loop.additional_block_calls for loop in self.loops
        )

    def block_calls(self, num_steps: int = 1) -> int:
        """Return total block calls over ``num_steps`` denoising steps."""

        _check_int("num_steps", num_steps, minimum=0)
        return self.num_block_calls * num_steps

    def compute_cost(self, num_steps: int = 1) -> int:
        """Alias for :meth:`block_calls`, useful to fitness functions."""

        return self.block_calls(num_steps)

    def execute(
        self,
        blocks: Sequence[_Block[_ValueT]],
        value: _ValueT,
        *args: Any,
        loop_damping: str | None = None,
        damped: bool | None = None,
        **kwargs: Any,
    ) -> _ValueT:
        """Execute shared block callables in the expanded order.

        This method intentionally knows nothing about tensors.  A block can be
        a plain Python callable in a CPU test, an ``nn.Module`` in a model
        adapter, or another compatible backend object.  ``args`` and ``kwargs``
        are passed to every call, matching the common static-graph case where
        conditioning arguments are constant across a denoising step.

        ``loop_damping`` selects how the traversals of a looped segment
        combine; see :mod:`jello.genome.damping` for the three modes and why
        ``"block"`` is the default.  ``damped`` is the legacy bool spelling
        (``True`` means ``"segment"``).  The block order and the number of
        block calls are identical under every mode; only the value flowing
        between traversals differs.
        """

        mode = normalize_loop_damping(loop_damping, damped=damped)

        if len(blocks) != self.num_blocks:
            raise ValueError(
                f"expected {self.num_blocks} blocks, got {len(blocks)}"
            )

        def _run(indices: Iterable[int], state: _ValueT) -> _ValueT:
            for block_index in indices:
                state = blocks[block_index](state, *args, **kwargs)
            return state

        state = value
        cursor = 0
        for loop in self.loops:
            state = _run(range(cursor, loop.start), state)
            segment = range(loop.start, loop.end + 1)
            traversals = loop.traversals
            # At one traversal every mode reduces to the ordinary forward pass
            # (alpha would be 1.0), so skip the arithmetic rather than emit a
            # blend that is algebraically the identity.
            if mode == _DAMPING_NONE or traversals <= 1:
                for _ in range(traversals):
                    state = _run(segment, state)
            elif mode == _DAMPING_SEGMENT:
                alpha = 1.0 / traversals
                for _ in range(traversals):
                    state = state + alpha * (_run(segment, state) - state)
            elif mode == _DAMPING_BLOCK:
                alpha = 1.0 / traversals
                for _ in range(traversals):
                    for block_index in segment:
                        state = state + alpha * (
                            blocks[block_index](state, *args, **kwargs) - state
                        )
            else:  # pragma: no cover - normalize_loop_damping rejects others
                raise ValueError(f"unhandled loop damping mode {mode!r}")
            cursor = loop.end + 1
        return _run(range(cursor, self.num_blocks), state)

    def apply(
        self,
        blocks: Sequence[_Block[_ValueT]],
        value: _ValueT,
        *args: Any,
        loop_damping: str | None = None,
        damped: bool | None = None,
        **kwargs: Any,
    ) -> _ValueT:
        """Alias for :meth:`execute` used by simple model adapters."""

        return self.execute(
            blocks,
            value,
            *args,
            loop_damping=loop_damping,
            damped=damped,
            **kwargs,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return canonical JSON-compatible data."""

        return {
            "num_blocks": self.num_blocks,
            "loops": [loop.to_dict() for loop in self.loops],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LoopGenome":
        """Construct a genome from JSON-compatible data."""

        if not isinstance(data, Mapping):
            raise TypeError(
                f"loop genome must be a mapping, got {type(data).__name__}"
            )
        if "num_blocks" not in data:
            raise ValueError("loop genome is missing 'num_blocks'")
        return cls(
            num_blocks=data["num_blocks"],
            loops=tuple(data.get("loops", ())),
        )

    def canonical_json(self) -> str:
        """Return a stable compact JSON identity for this genome."""

        return json.dumps(
            self.to_dict(),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )

    @property
    def identity(self) -> str:
        """Canonical JSON identity suitable for exact population deduplication."""

        return self.canonical_json()

    @property
    def fingerprint(self) -> str:
        """Short-independent SHA-256 fingerprint of :attr:`canonical_json`."""

        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    @property
    def canonical_id(self) -> str:
        """Alias for :attr:`fingerprint` when a fixed-width key is needed."""

        return self.fingerprint

    def to_json(self, *, indent: int | None = None) -> str:
        """Serialize this genome to JSON.

        With the default ``indent=None`` this is the same compact string used
        as :attr:`identity`.  ``indent`` is available for human-readable run
        artifacts while retaining the same data model.
        """

        if indent is None:
            return self.canonical_json()
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, payload: str | bytes | Path) -> "LoopGenome":
        """Deserialize a genome from JSON text or a filesystem path."""

        if isinstance(payload, Path):
            data = json.loads(payload.read_text())
        elif isinstance(payload, bytes):
            data = json.loads(payload.decode("utf-8"))
        elif isinstance(payload, str):
            text = payload.strip()
            if text.startswith("{"):
                data = json.loads(text)
            else:
                data = json.loads(Path(payload).read_text())
        else:
            raise TypeError(
                f"JSON payload must be text, bytes, or Path, got "
                f"{type(payload).__name__}"
            )
        return cls.from_dict(data)


@dataclass(frozen=True, slots=True, init=False)
class TimeSpecificLoopGenome:
    """A loop genome with an independent schedule at every denoising step.

    ``LoopGenome`` is deliberately retained as the compact static
    representation.  This wrapper lifts it to a fixed ``(T, B)`` search
    chromosome: ``step_genomes[t]`` describes the loops at timestep ``t`` and
    :attr:`flat_repeats` exposes one integer allele per ``(timestep, block)``
    in C order.  The latter is the same geometry used by the repository's GA
    schedules, so a one-dimensional crossover can span a timestep boundary
    without requiring a special temporal crossover operator.

    The constructor accepts the canonical ``step_genomes`` spelling and the
    compatibility aliases ``genomes``/``schedules``.  ``loops`` may be a
    nested ``(timestep, SegmentLoop)`` collection, and ``repeats``/``alleles``
    may be a flat or nested integer repeat-count array.  Repeat counts are
    *additional* traversals, matching :class:`SegmentLoop.extra_repeats`.
    """

    step_genomes: tuple[LoopGenome, ...]
    num_steps: int
    num_blocks: int

    def __init__(
        self,
        step_genomes: Iterable[LoopGenome] | LoopGenome | None = None,
        *,
        num_steps: int | None = None,
        num_blocks: int | None = None,
        genomes: Iterable[LoopGenome] | LoopGenome | None = None,
        schedules: Iterable[LoopGenome] | LoopGenome | None = None,
        loops: Iterable[Any] | None = None,
        repeats: Iterable[Any] | None = None,
        alleles: Iterable[Any] | None = None,
    ) -> None:
        supplied = [
            value
            for value in (step_genomes, genomes, schedules, loops, repeats, alleles)
            if value is not None
        ]
        if len(supplied) > 1:
            raise TypeError(
                "provide only one of step_genomes, genomes, schedules, loops, "
                "repeats, or alleles"
            )
        source = supplied[0] if supplied else None
        if repeats is not None:
            source_kind = "repeats"
        elif alleles is not None:
            source_kind = "repeats"
        elif loops is not None:
            source_kind = "loops"
        else:
            source_kind = "genomes"

        if source_kind == "repeats":
            rows = self._repeat_rows(source, num_steps=num_steps, num_blocks=num_blocks)
            parsed = tuple(
                LoopGenome(
                    num_blocks=len(row),
                    loops=self._loops_from_repeats(row),
                )
                for row in rows
            )
            inferred_blocks = len(rows[0]) if rows else num_blocks
        elif source_kind == "loops":
            rows = self._loop_rows(source)
            parsed = tuple(
                item
                if isinstance(item, LoopGenome)
                else LoopGenome(
                    num_blocks=(
                        int(num_blocks)
                        if num_blocks is not None
                        else self._infer_num_blocks(item)
                    ),
                    loops=tuple(item),
                )
                for item in rows
            )
            inferred_blocks = (
                int(num_blocks)
                if num_blocks is not None
                else (parsed[0].num_blocks if parsed else None)
            )
        else:
            if source is None:
                if num_steps is None or num_blocks is None:
                    raise ValueError(
                        "time-specific genome needs step_genomes or both "
                        "num_steps and num_blocks"
                    )
                parsed = tuple(
                    LoopGenome(num_blocks=int(num_blocks))
                    for _ in range(int(num_steps))
                )
            elif isinstance(source, LoopGenome):
                parsed = (source,)
                if num_steps is not None and int(num_steps) > 1:
                    parsed = parsed * int(num_steps)
            else:
                raw = tuple(source)
                parsed = tuple(self._coerce_genome(item, num_blocks) for item in raw)
            inferred_blocks = (
                int(num_blocks)
                if num_blocks is not None
                else (parsed[0].num_blocks if parsed else None)
            )

        if not parsed:
            raise ValueError("time-specific genome must contain at least one step")
        resolved_steps = len(parsed) if num_steps is None else int(num_steps)
        _check_int("num_steps", resolved_steps, minimum=1)
        if len(parsed) != resolved_steps:
            raise ValueError(
                f"step genome count {len(parsed)} does not match num_steps="
                f"{resolved_steps}"
            )
        if inferred_blocks is None:
            raise ValueError("time-specific genome needs num_blocks")
        resolved_blocks = int(inferred_blocks)
        _check_int("num_blocks", resolved_blocks, minimum=1)
        for index, genome in enumerate(parsed):
            if genome.num_blocks != resolved_blocks:
                raise ValueError(
                    f"step genome {index} has num_blocks={genome.num_blocks}, "
                    f"expected {resolved_blocks}"
                )
        object.__setattr__(self, "step_genomes", tuple(parsed))
        object.__setattr__(self, "num_steps", resolved_steps)
        object.__setattr__(self, "num_blocks", resolved_blocks)

    @staticmethod
    def _coerce_genome(value: Any, num_blocks: int | None) -> LoopGenome:
        if isinstance(value, LoopGenome):
            return value
        if isinstance(value, Mapping):
            if "num_blocks" in value or "loops" in value:
                data = dict(value)
                if "num_blocks" not in data:
                    if num_blocks is None:
                        raise ValueError("step genome mapping is missing num_blocks")
                    data["num_blocks"] = num_blocks
                return LoopGenome.from_dict(data)
            # A mapping of block -> repeat count is a convenient JSON form.
            if num_blocks is None:
                num_blocks = len(value)
            row = [value.get(str(index), value.get(index, 0)) for index in range(num_blocks)]
            return LoopGenome(
                num_blocks=num_blocks,
                loops=TimeSpecificLoopGenome._loops_from_repeats(row),
            )
        if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
            raw = tuple(value)
            if raw and all(isinstance(item, SegmentLoop) or isinstance(item, Mapping) for item in raw):
                if num_blocks is None:
                    num_blocks = TimeSpecificLoopGenome._infer_num_blocks(raw)
                return LoopGenome(num_blocks=num_blocks, loops=raw)
        raise TypeError(f"step genome must be a LoopGenome or loop collection, got {type(value).__name__}")

    @staticmethod
    def _infer_num_blocks(values: Iterable[Any]) -> int:
        maximum = -1
        for value in values:
            loop = value if isinstance(value, SegmentLoop) else SegmentLoop.from_dict(value)
            maximum = max(maximum, loop.end)
        if maximum < 0:
            raise ValueError("cannot infer num_blocks from an empty loop collection")
        return maximum + 1

    @classmethod
    def _loop_rows(cls, source: Any) -> tuple[Any, ...]:
        if source is None:
            return ()
        if isinstance(source, LoopGenome):
            return (source,)
        raw = tuple(source)
        # A flat loop list means one schedule; a nested list means one per
        # timestep.  Empty rows are valid identity schedules when dimensions
        # are supplied explicitly.
        if not raw:
            return ((),)
        if all(isinstance(item, SegmentLoop) or isinstance(item, Mapping) for item in raw):
            return (raw,)
        return raw

    @classmethod
    def _repeat_rows(
        cls,
        source: Any,
        *,
        num_steps: int | None,
        num_blocks: int | None,
    ) -> tuple[tuple[int, ...], ...]:
        if source is None:
            raise ValueError("repeats/alleles cannot be None")
        raw = tuple(source)
        if not raw:
            if num_steps is None or num_blocks is None:
                raise ValueError("empty repeats need num_steps and num_blocks")
            return tuple((0,) * int(num_blocks) for _ in range(int(num_steps)))
        nested = not all(
            isinstance(item, (int, float)) and not isinstance(item, bool)
            for item in raw
        )
        if nested:
            rows = tuple(tuple(int(item) for item in row) for row in raw)
            width = int(num_blocks) if num_blocks is not None else len(rows[0])
            if any(len(row) != width for row in rows):
                raise ValueError("repeat rows must have equal num_blocks widths")
            if num_steps is not None and len(rows) != int(num_steps):
                raise ValueError("repeat rows do not match num_steps")
            return rows
        if num_steps is None or num_blocks is None:
            raise ValueError("flat repeats need num_steps and num_blocks")
        expected = int(num_steps) * int(num_blocks)
        if len(raw) != expected:
            raise ValueError(f"flat repeats have {len(raw)} values; expected {expected}")
        return tuple(
            tuple(int(value) for value in raw[start : start + int(num_blocks)])
            for start in range(0, expected, int(num_blocks))
        )

    @staticmethod
    def _loops_from_repeats(row: Iterable[int]) -> tuple[SegmentLoop, ...]:
        values = tuple(int(value) for value in row)
        result: list[SegmentLoop] = []
        start: int | None = None
        current = 0
        for index, value in enumerate((*values, 0)):
            if value < 0:
                raise ValueError("repeat counts must be non-negative")
            if value and start is None:
                start, current = index, value
            elif value and value != current:
                result.append(SegmentLoop(start, index - 1, current))
                start, current = index, value
            elif not value and start is not None:
                result.append(SegmentLoop(start, index - 1, current))
                start = None
        return tuple(result)

    @property
    def genomes(self) -> tuple[LoopGenome, ...]:
        """Alias for :attr:`step_genomes`."""

        return self.step_genomes

    @property
    def schedules(self) -> tuple[LoopGenome, ...]:
        """Alias for :attr:`step_genomes`."""

        return self.step_genomes

    @property
    def loops(self) -> tuple[SegmentLoop, ...]:
        """First-step loop list, retained for static-genome compatibility.

        A time-specific genome has no single global segment list.  The
        unqualified ``loops`` spelling follows the historical static API and
        therefore means the first step; use :attr:`step_loops` or
        :attr:`all_loops` when timestep boundaries matter.
        """

        return self.step_genomes[0].loops

    @property
    def per_step_loops(self) -> tuple[tuple[SegmentLoop, ...], ...]:
        return self.step_loops

    @property
    def step_loops(self) -> tuple[tuple[SegmentLoop, ...], ...]:
        """The structural loops at each timestep."""

        return tuple(genome.loops for genome in self.step_genomes)

    @property
    def loops_by_step(self) -> tuple[tuple[SegmentLoop, ...], ...]:
        return self.step_loops

    @property
    def all_loops(self) -> tuple[SegmentLoop, ...]:
        return tuple(loop for genome in self.step_genomes for loop in genome.loops)

    @property
    def num_inference_steps(self) -> int:
        """Compatibility alias used by repository schedule code."""

        return self.num_steps

    def genome_at(self, step: int) -> LoopGenome:
        _check_int("step", step, minimum=0)
        if step >= self.num_steps:
            raise IndexError(f"step {step} outside [0, {self.num_steps})")
        return self.step_genomes[step]

    def for_step(self, step: int) -> LoopGenome:
        return self.genome_at(step)

    @property
    def expanded_orders(self) -> tuple[tuple[int, ...], ...]:
        return tuple(genome.expanded_block_order() for genome in self.step_genomes)

    @property
    def expanded_order(self) -> tuple[tuple[int, ...], ...]:
        return self.expanded_orders

    def expanded_block_order(self, step: int = 0) -> tuple[int, ...]:
        return self.genome_at(step).expanded_block_order()

    @property
    def num_block_calls_per_step(self) -> tuple[int, ...]:
        return tuple(genome.num_block_calls for genome in self.step_genomes)

    @property
    def num_block_calls(self) -> int:
        """Total block calls over all timesteps represented by this genome."""

        return sum(self.num_block_calls_per_step)

    @property
    def total_block_calls(self) -> int:
        return self.num_block_calls

    def block_calls(self, num_steps: int | None = None) -> int:
        """Count calls for the represented prefix of the denoising horizon."""

        if num_steps is None:
            return self.num_block_calls
        _check_int("num_steps", num_steps, minimum=0)
        if num_steps > self.num_steps:
            raise ValueError(
                f"cannot count {num_steps} steps for a {self.num_steps}-step genome"
            )
        return sum(self.num_block_calls_per_step[:num_steps])

    def compute_cost(self, num_steps: int | None = None) -> int:
        return self.block_calls(num_steps)

    @property
    def flat_repeats(self) -> tuple[int, ...]:
        """Flatten repeat-count alleles in ``(step, block)`` C order."""

        rows: list[int] = []
        for genome in self.step_genomes:
            repeats = [0] * self.num_blocks
            for loop in genome.loops:
                for block in range(loop.start, loop.end + 1):
                    repeats[block] = loop.extra_repeats
            rows.extend(repeats)
        return tuple(rows)

    @property
    def flattened(self) -> tuple[int, ...]:
        return self.flat_repeats

    @property
    def flat_genome(self) -> tuple[int, ...]:
        return self.flat_repeats

    @property
    def alleles(self) -> tuple[int, ...]:
        return self.flat_repeats

    @property
    def n_var(self) -> int:
        return self.num_steps * self.num_blocks

    def __len__(self) -> int:
        return self.n_var

    def __getitem__(self, index: int) -> int:
        return self.flat_repeats[index]

    def execute(
        self,
        blocks: Sequence[_Block[_ValueT]],
        value: _ValueT,
        *args: Any,
        step: int = 0,
        loop_damping: str | None = None,
        damped: bool | None = None,
        **kwargs: Any,
    ) -> _ValueT:
        return self.genome_at(step).execute(
            blocks,
            value,
            *args,
            loop_damping=loop_damping,
            damped=damped,
            **kwargs,
        )

    def apply(
        self,
        blocks: Sequence[_Block[_ValueT]],
        value: _ValueT,
        *args: Any,
        step: int = 0,
        loop_damping: str | None = None,
        damped: bool | None = None,
        **kwargs: Any,
    ) -> _ValueT:
        return self.execute(
            blocks,
            value,
            *args,
            step=step,
            loop_damping=loop_damping,
            damped=damped,
            **kwargs,
        )

    @property
    def is_identity(self) -> bool:
        return all(genome.is_identity for genome in self.step_genomes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_blocks": self.num_blocks,
            "num_steps": self.num_steps,
            "step_genomes": [genome.to_dict() for genome in self.step_genomes],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TimeSpecificLoopGenome":
        if not isinstance(data, Mapping):
            raise TypeError(
                f"time-specific genome must be a mapping, got {type(data).__name__}"
            )
        num_steps = data.get("num_steps", data.get("num_inference_steps"))
        num_blocks = data.get("num_blocks")
        raw = data.get(
            "step_genomes",
            data.get("genomes", data.get("schedules", data.get("loops"))),
        )
        if raw is None and "repeats" in data:
            return cls(
                repeats=data["repeats"],
                num_steps=num_steps,
                num_blocks=num_blocks,
            )
        return cls(
            raw,
            num_steps=num_steps,
            num_blocks=num_blocks,
        )

    def canonical_json(self) -> str:
        return json.dumps(
            self.to_dict(), ensure_ascii=True, sort_keys=True, separators=(",", ":")
        )

    @property
    def identity(self) -> str:
        # A schedule repeated unchanged at every timestep is semantically the
        # old static genome.  Reusing its identity keeps checkpoints/cache
        # entries made from structured static seeds compatible after the
        # search lifts those seeds into this wrapper.
        if self.step_genomes and all(item == self.step_genomes[0] for item in self.step_genomes[1:]):
            return self.step_genomes[0].identity
        return self.canonical_json()

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    @property
    def canonical_id(self) -> str:
        return self.fingerprint

    def to_json(self, *, indent: int | None = None) -> str:
        if indent is None:
            return self.canonical_json()
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, payload: str | bytes | Path) -> "TimeSpecificLoopGenome":
        if isinstance(payload, Path):
            data = json.loads(payload.read_text())
        elif isinstance(payload, bytes):
            data = json.loads(payload.decode("utf-8"))
        elif isinstance(payload, str):
            text = payload.strip()
            data = json.loads(text) if text.startswith("{") else json.loads(Path(payload).read_text())
        else:
            raise TypeError(
                f"JSON payload must be text, bytes, or Path, got {type(payload).__name__}"
            )
        return cls.from_dict(data)


# Spelling aliases keep callers from having to guess whether ``timestep`` is
# written as one or two words.  They intentionally point to the same class so
# serialization, isinstance checks, and cache identities remain identical.
TimestepLoopGenome = TimeSpecificLoopGenome
TimeStepLoopGenome = TimeSpecificLoopGenome


# ---------------------------------------------------------------------------
# Variable-K support: canonical time coordinates and schedule resampling
# ---------------------------------------------------------------------------
#
# Once the number of denoising steps ``K`` is itself an evolvable gene, two
# genomes no longer share a chromosome geometry: ``L_3`` of a 10-step schedule
# and ``L_3`` of a 40-step schedule describe completely different points of
# the denoising trajectory.  Crossover, mutation, and transfer therefore need
# a *canonical* coordinate in which "the same place in the trajectory" is well
# defined regardless of K.  Everything below is deliberately pure Python and
# free of model/scheduler state so the search operators stay testable.

#: Absolute tolerance used when comparing two normalized-time distances.
#: Coordinates are produced by floating-point division, so a mathematically
#: exact tie (for example ``0.5`` sitting midway between ``1/3`` and ``2/3``)
#: differs in the last few ULPs.  Without a tolerance the tie-break rule below
#: would silently depend on rounding direction, which is exactly the kind of
#: nondeterminism an evolutionary search must not inherit.
_TIME_TIE_TOLERANCE = 1e-9


def normalized_times(num_steps: int) -> tuple[float, ...]:
    """Return the canonical normalized time coordinate of a ``K``-step schedule.

    The default coordinate is the simplest one that makes schedules of
    different lengths comparable: ``tau_i = i / (K - 1)``, so the first step is
    always ``0.0`` and the last is always ``1.0``.  A single-step schedule has
    no interval to normalize over and is defined as ``(0.0,)`` -- placing the
    lone step at the *start* of the trajectory, which is where a one-step
    sampler actually evaluates the network.

    This function is the single pluggable definition of "where in the
    trajectory step ``i`` lives".  A later experiment may want a coordinate
    that reflects the sampler's actual noise level (log-SNR, sigma, or the
    scheduler's timestep grid) rather than a uniform index grid; swapping the
    body of this function -- or dispatching on a coordinate name here -- is
    then the only change required, because :func:`resample_program` and
    :func:`resample_genome` consume coordinates exclusively through it.

    The result is deterministic and depends on nothing but ``num_steps``.
    """

    _check_int("num_steps", num_steps, minimum=1)
    if num_steps == 1:
        return (0.0,)
    last = num_steps - 1
    return tuple(index / last for index in range(num_steps))


def _resolve_times(name: str, value: "int | Sequence[float]") -> tuple[float, ...]:
    """Accept either a step count or an explicit coordinate sequence.

    Callers overwhelmingly want ``normalized_times(K)``; spelling that out at
    every call site is noise.  Passing an explicit sequence stays supported so
    a non-uniform coordinate can be injected without touching this module.
    """

    if isinstance(value, bool):
        raise TypeError(f"{name} must be an int or a sequence of floats, got bool")
    if isinstance(value, int):
        return normalized_times(value)
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(
            f"{name} must be an int or a sequence of floats, got "
            f"{type(value).__name__}"
        )
    times: list[float] = []
    for position, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError(
                f"{name}[{position}] must be a real number, got "
                f"{type(item).__name__}"
            )
        times.append(float(item))
    if not times:
        raise ValueError(f"{name} must contain at least one time coordinate")
    return tuple(times)


def _nearest_index(times: Sequence[float], target: float) -> int:
    """Index of the coordinate closest to ``target``, ties going to the lower.

    Scanning with a strict "must beat the incumbent by more than the
    tolerance" test gives both properties in one pass: the first (lowest)
    index wins any tie, and near-ties caused by floating-point division are
    treated as ties rather than as arbitrary wins.
    """

    best_index = 0
    best_distance = abs(times[0] - target)
    for index in range(1, len(times)):
        distance = abs(times[index] - target)
        if distance < best_distance - _TIME_TIE_TOLERANCE:
            best_index, best_distance = index, distance
    return best_index


def resample_program(
    program: Sequence[Any],
    source_times: "int | Sequence[float]",
    target_times: "int | Sequence[float]",
) -> tuple[Any, ...]:
    """Project a per-timestep program onto a different time grid.

    ``program`` is any sequence with one entry per source timestep -- usually
    :class:`LoopGenome` objects, but nothing about the entries is inspected,
    so plain markers work equally well and tests can use strings.  The time
    arguments are either explicit normalized coordinates or a plain ``int``
    meaning ``normalized_times(int)``.

    Entry ``j`` of the result is ``program[argmin_i |tau_i - tau'_j|]``: pure
    nearest-neighbour lookup, never interpolation.  Loop programs are discrete
    structures (which contiguous block ranges repeat, and how often); blending
    two of them has no meaning, whereas "reuse the program from the nearest
    point of the trajectory" is exactly the inductive bias variable-K search
    needs -- upsampling duplicates neighbours, downsampling drops them, and
    both directions preserve the *shape* of the schedule over time.

    Ties are broken toward the **lower source index**, deterministically, so
    that repeated calls, and calls on differently-rounded but mathematically
    identical coordinates, always agree.

    Raises:
        ValueError: if ``program`` is empty or its length does not match
            ``source_times``.
    """

    entries = tuple(program)
    sources = _resolve_times("source_times", source_times)
    targets = _resolve_times("target_times", target_times)
    if not entries:
        raise ValueError("program must contain at least one entry")
    if len(entries) != len(sources):
        raise ValueError(
            f"program has {len(entries)} entries but source_times has "
            f"{len(sources)} coordinates; they must match"
        )
    return tuple(entries[_nearest_index(sources, target)] for target in targets)


def resample_genome(
    genome: "TimeSpecificLoopGenome", num_steps: int
) -> "TimeSpecificLoopGenome":
    """Project a time-specific genome onto a ``num_steps``-step schedule.

    This is :func:`resample_program` applied to :attr:`~TimeSpecificLoopGenome.step_genomes`
    under the canonical coordinate of both lengths.  ``num_blocks`` is carried
    over unchanged: resampling moves along the *time* axis only.

    When ``num_steps`` already equals the genome's own step count the genome
    itself is returned, not a copy.  Identity here is worth guaranteeing: the
    search calls this on every candidate, and returning the same object keeps
    fitness-cache identities and ``is`` comparisons stable for the common
    no-op case.
    """

    if not isinstance(genome, TimeSpecificLoopGenome):
        raise TypeError(
            "genome must be a TimeSpecificLoopGenome, got "
            f"{type(genome).__name__}"
        )
    _check_int("num_steps", num_steps, minimum=1)
    if num_steps == genome.num_steps:
        return genome
    projected = resample_program(genome.step_genomes, genome.num_steps, num_steps)
    return TimeSpecificLoopGenome(
        projected,
        num_steps=num_steps,
        num_blocks=genome.num_blocks,
    )


__all__ = [
    "LoopGenome",
    "SegmentLoop",
    "TimeSpecificLoopGenome",
    "TimestepLoopGenome",
    "TimeStepLoopGenome",
    "normalized_times",
    "resample_genome",
    "resample_program",
]
