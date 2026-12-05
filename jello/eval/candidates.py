"""Load loop candidates (frontiers, held-out results or single genomes) saved by a search run."""

from __future__ import annotations

import gzip
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from jello.genome.representation import LoopGenome, TimeSpecificLoopGenome


NUM_BLOCKS = 32


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _as_int(value: Any, *, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    if isinstance(value, float) and parsed != value:
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if minimum is not None and parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {parsed}")
    return parsed


def _read_json(path: Path) -> Any:
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_artifact(path: Path) -> Path:
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(path)
    for name in (
        "frontier.json.gz",
        "frontier.json",
        "heldout_results.json",
        "best_genome.json",
    ):
        candidate = path / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"no frontier.json[.gz], heldout_results.json, or best_genome.json in {path}"
    )


def _parse_genome(raw: Mapping[str, Any]) -> LoopGenome | TimeSpecificLoopGenome:
    if not isinstance(raw, Mapping):
        raise TypeError(f"genome must be a mapping, got {type(raw).__name__}")
    if (
        raw.get("time_specific") is True
        or "step_genomes" in raw
        or "genomes" in raw
        or "schedules" in raw
        or "repeats" in raw
        or "alleles" in raw
        or "num_steps" in raw
        or "num_inference_steps" in raw
    ):
        return TimeSpecificLoopGenome.from_dict(raw)
    return LoopGenome.from_dict(raw)


def _genome_from_row(row: Mapping[str, Any]) -> Mapping[str, Any] | None:
    for key in ("genome", "loop_genome", "candidate_genome", "source_genome"):
        value = row.get(key)
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                continue
        if isinstance(value, Mapping):
            return value
    # A best_genome.json is itself the genome mapping.  Avoid treating an
    # ordinary result row as a genome unless it has the canonical fields.
    if "num_blocks" in row and (
        "loops" in row
        or "step_genomes" in row
        or "genomes" in row
        or "schedules" in row
        or "repeats" in row
        or "alleles" in row
    ):
        return row
    return None


def _section_rows(payload: Any, split: str) -> list[Mapping[str, Any]]:
    """Extract candidate rows from all saved frontier spellings."""

    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, Mapping)]
    if not isinstance(payload, Mapping):
        raise ValueError("candidate artifact must contain a mapping or list")

    # The run_search schema is {train: {points, frontier}, heldout: ...}.
    if split in {"train", "heldout"} and isinstance(payload.get(split), Mapping):
        section = payload[split]
        for key in ("frontier", "points", "candidates"):
            rows = section.get(key)
            if isinstance(rows, list):
                return [row for row in rows if isinstance(row, Mapping)]

    for key in ("candidates", "frontier", "points", "results"):
        rows = payload.get(key)
        if isinstance(rows, list):
            return [row for row in rows if isinstance(row, Mapping)]

    for key in ("best_genome", "genome", "loop_genome"):
        value = payload.get(key)
        if isinstance(value, Mapping):
            return [{"genome": value}]
    # A standalone variable-K best_genome.json is itself the canonical
    # TimeSpecificLoopGenome (num_steps + step_genomes), so it has no top-level
    # ``loops`` key to trigger the static spelling above.
    if "num_blocks" in payload and (
        "step_genomes" in payload
        or "genomes" in payload
        or "schedules" in payload
        or "repeats" in payload
        or "alleles" in payload
    ):
        return [payload]
    if "loops" in payload and "num_blocks" in payload:
        return [payload]
    raise ValueError("candidate artifact contains no candidate rows")


def _row_is_candidate(row: Mapping[str, Any], split: str) -> bool:
    method = str(row.get("method", "")).lower()
    scope = str(row.get("scope", "")).lower()
    if "reference" in method or "baseline" in method:
        return False
    if "reference" in scope or "baseline" in scope:
        return False
    if method and method not in {
        "loop",
        "loop_candidate",
        "candidate",
        "transferred",
        "transfer",
    }:
        return False
    if split == "all":
        return True
    # Prefer evaluation_split because Scale-RAE frontiers carry
    # selection_split=train on both the train and held-out rows.
    for key in ("evaluation_split", "split"):
        if row.get(key) is not None:
            value = str(row[key]).lower()
            if value in {"train", "heldout", "holdout", "test", "validation"}:
                if split == "heldout":
                    return value in {"heldout", "holdout", "test", "validation"}
                return value == "train"
    return True


def _row_horizon(
    row: Mapping[str, Any],
    parsed: LoopGenome | TimeSpecificLoopGenome,
    *,
    default_steps: int,
    artifact_steps: int | None = None,
    min_horizon: int = 2,
) -> int:
    """Resolve configured flow points while rejecting metadata drift.

    ``min_horizon`` is 2 for Scale-RAE (K flow points make K-1 denoiser
    calls, so K=1 would run none) and 1 for a sampler with no dead last entry.
    """

    explicit_values: list[tuple[str, int]] = []
    for key in (
        "configured_flow_points",
        "K",
        "num_inference_steps",
        "num_steps",
    ):
        if row.get(key) is not None:
            explicit_values.append((key, _as_int(row[key], name=key, minimum=1)))
    # ``candidate_steps`` predates variable-K search and is the configured
    # *default* K in archived sweep rows.  The real Scale-RAE variable-K
    # frontier therefore carries candidate_steps=25 beside genomes whose
    # authoritative num_steps ranges from 2 to 50.  Treat it as horizon
    # metadata only for static genomes; rejecting it for a TimeSpecific genome
    # makes the repository unable to consume its own saved sweep.
    if row.get("candidate_steps") is not None and not isinstance(
        parsed, TimeSpecificLoopGenome
    ):
        explicit_values.append(
            (
                "candidate_steps",
                _as_int(row["candidate_steps"], name="candidate_steps", minimum=1),
            )
        )
    # Older artifacts call the configured flow-point count denoising_steps.
    # It is only a fallback: an explicit actual_denoising_calls field wins.
    if not explicit_values and row.get("denoising_steps") is not None:
        explicit_values.append(
            (
                "denoising_steps",
                _as_int(row["denoising_steps"], name="denoising_steps", minimum=1),
            )
        )
    # Variable-K genomes carry their authoritative K in the genome itself;
    # the artifact-level selection candidate_steps is only the old static
    # search default and must not reject a valid K-specific row.
    if (
        not explicit_values
        and artifact_steps is not None
        and isinstance(parsed, LoopGenome)
    ):
        explicit_values.append(("artifact candidate_steps", int(artifact_steps)))

    if isinstance(parsed, TimeSpecificLoopGenome):
        horizon = int(parsed.num_steps)
        for key, value in explicit_values:
            if value != horizon:
                raise ValueError(
                    f"time-specific genome K={horizon} disagrees with row {key}={value}"
                )
    else:
        horizon = explicit_values[0][1] if explicit_values else int(default_steps)
        # A static genome does not encode K, but conflicting metadata still
        # indicates that the row and its schedule are from different runs.
        if len({value for _, value in explicit_values}) > 1:
            raise ValueError(f"candidate horizon metadata disagrees: {explicit_values}")
    if horizon < min_horizon:
        raise ValueError(
            f"Scale-RAE requires at least two flow points (one denoiser call); got K={horizon}"
            if min_horizon == 2
            else f"candidate K={horizon} is below the sampler minimum {min_horizon}"
        )
    return horizon


def _reward_of(row: Mapping[str, Any]) -> float:
    for key in (
        "reward",
        "full100_reward",
        "archived_reward",
        "source_gain_vs_no_loop",
        "gain_vs_no_loop",
        "quality",
        "image_reward_mean",
    ):
        if _finite(row.get(key)):
            return float(row[key])
    return float("-inf")


def _compute_of(row: Mapping[str, Any]) -> float | None:
    for key in (
        "transformer_tmacs_per_image",
        "compute_value",
        "compute",
        "compute_proxy",
        "total_tmacs",
        "archived_compute_value",
    ):
        if _finite(row.get(key)):
            return float(row[key])
    return None


def _artifact_candidate_steps(payload: Any) -> int | None:
    if not isinstance(payload, Mapping):
        return None
    selection = payload.get("selection")
    if isinstance(selection, Mapping) and _finite(selection.get("candidate_steps")):
        return int(selection["candidate_steps"])
    for key in ("candidate_steps", "configured_flow_points", "denoising_steps"):
        if _finite(payload.get(key)):
            return int(payload[key])
    return None


def load_loop_candidates(
    path: Path,
    *,
    top_k: int,
    default_steps: int = 25,
    candidate_split: str = "train",
    num_blocks: int = NUM_BLOCKS,
    dead_last_entry: bool = True,
) -> list[dict[str, Any]]:
    """Load selected loop candidates and prepend a no-loop anchor.

    ``num_blocks`` and ``dead_last_entry`` default to Scale-RAE's (32 blocks,
    K-1 denoiser calls for K flow points).  A family whose sampler makes K
    calls for K steps (PixelUMM: 36 blocks) passes its own.

    ``candidate_split=train`` is deliberate: a saved run's held-out rewards
    must not decide which schedules are re-evaluated.  A ``heldout`` or
    ``all`` split can be requested explicitly for diagnostics.
    """

    if top_k < 1:
        raise ValueError("top_k must be positive")
    split = str(candidate_split).lower()
    if split not in {"train", "heldout", "all"}:
        raise ValueError("candidate_split must be train, heldout, or all")
    source = _resolve_artifact(Path(path))
    payload = _read_json(source)
    artifact_steps = _artifact_candidate_steps(payload)
    rows = _section_rows(payload, split)
    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not _row_is_candidate(row, split):
            continue
        raw_genome = _genome_from_row(row)
        if raw_genome is None:
            continue
        try:
            parsed = _parse_genome(raw_genome)
            horizon = _row_horizon(
                row,
                parsed,
                default_steps=default_steps,
                artifact_steps=artifact_steps,
                min_horizon=2 if dead_last_entry else 1,
            )
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(f"invalid Scale-RAE candidate row: {exc}") from exc
        if parsed.num_blocks != int(num_blocks):
            raise ValueError(
                f"Scale-RAE candidate has num_blocks={parsed.num_blocks}; expected {int(num_blocks)}"
            )
        if parsed.is_identity:
            # Identity rows are references/anchors and never consume a loop
            # candidate slot.  The driver makes its own anchor for each K.
            continue
        genome_dict = parsed.to_dict()
        key = _canonical({"K": horizon, "genome": genome_dict})
        candidate = {
            "genome": genome_dict,
            "label": str(
                row.get("genome_id")
                or row.get("source_genome_id")
                or row.get("archived_genome_id")
                or key[:16]
            ),
            "reward": _reward_of(row),
            "compute_value": _compute_of(row),
            "configured_flow_points": horizon,
            "actual_denoising_calls": horizon - 1 if dead_last_entry else horizon,
            "time_specific": isinstance(parsed, TimeSpecificLoopGenome),
            "source_split": str(row.get("evaluation_split", row.get("split", split))),
            "source_genome_id": row.get("genome_id") or row.get("source_genome_id"),
        }
        old = unique.get(key)
        if old is None or (
            candidate["reward"],
            -(candidate["compute_value"] or float("inf")),
        ) > (
            old["reward"],
            -(old["compute_value"] or float("inf")),
        ):
            unique[key] = candidate

    ranked = sorted(
        unique.values(),
        key=lambda item: (
            -float(item["reward"]),
            (
                float(item["compute_value"])
                if item["compute_value"] is not None
                else float("inf")
            ),
            str(item["label"]),
        ),
    )[:top_k]
    return [
        {
            "genome": {"loops": [], "num_blocks": int(num_blocks)},
            "label": "no_loop",
            "reward": None,
            "compute_value": None,
            "configured_flow_points": int(default_steps),
            "actual_denoising_calls": (
                int(default_steps) - 1 if dead_last_entry else int(default_steps)
            ),
            "time_specific": False,
            "source_split": "anchor",
        },
        *ranked,
    ]
