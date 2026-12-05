#!/usr/bin/env python3
"""Re-score a loop_dit Lamarckian frontier on every prompt at an unseen seed block.

The search's own held-out pass scores its final frontier on the held-out
prompts only (20 of 100 at ``heldout_seed_offset``).  This driver scores every
final-frontier candidate, with the learned gates/adapters it was selected
with, on *all* prompts of the run's prompt file at a fresh seed block, beside
no-loop references at a grid of K on exactly the same prompt/seed pairs.

The seed block is checked against every seed offset the search recorded in
its checkpoint (per-generation fitness blocks, inner-update seeds, held-out
and baseline blocks), so no evaluated image reuses a noise draw the search
selected or trained on.  Candidates and references go through the same
``DiffusionEvaluator.evaluate`` path the search used.

    python scripts/eval_frontier.py --run-dir RUN --output-dir OUT \\
        --seed-offset 7654321 --devices 0 1 2 3 4 5 6 7

Each arm writes ``OUT/arms/<slug>.json`` when done, so an interrupted run
resumes by re-running the same command; ``OUT/summary.{json,csv}`` pairs every
candidate with its same-K reference and with the no-loop curve at equal compute.

Optional extensions (all off by default; the default path is unchanged):

``--dual-scorers``
    Score every image with BOTH ImageReward-v1.0 and HPSv3 (the latter through
    the isolated ``--hpsv3-python`` runtime, as the search's own HPSv3 outer
    scorer does).  ``summary.csv`` then has ``ir`` and ``hpsv3`` columns with
    paired deltas (mean, t, win rate) against the same-K and the
    compute-matched no-loop reference for each.
``--pickscore``
    Also score every image with PickScore_v1 (pinned Hub revisions), adding a
    ``pickscore`` column beside ``ir`` and ``hpsv3``.  Implies ``--dual-scorers``.
``--save-images``
    Keep every PNG under ``OUT/images/<slug>/p<prompt>_i<image>.png`` with a
    ``manifest.jsonl`` (file, prompt index, image index, seed, prompt) so the
    arm can be rescored later without regenerating.
``--extra-arm NAME=SCHEDULE.json[:STATE.json][:lg=G][#RUN]``
    Add an arm exported by another run (e.g. the previous run's picks), scored
    on the very same prompts/seeds.  Repeatable.  ``:lg=G`` runs the arm with
    Loop Guidance coefficient ``G`` (``v_plain + G (v_loop - v_plain)`` on every
    call whose genome step loops); ``G = 1`` is the ordinary loop path.  The same
    schedule (and state) may appear under several names with different ``G``.
    ``block_calls`` then includes the plain pass (``num_blocks`` per looped
    call); ``loop_block_calls`` / ``lg_plain_block_calls`` split it.  A stateless
    schedule with no loops (e.g. ``no_loop_K26.schedule.json``) becomes a no-loop
    reference, so ``--only-extra-arms`` runs keep their same-K pairings.
``--matched-references``
    Add a no-loop reference at K = round(block_calls / num_blocks) for every
    candidate so each has a compute-matched untrained arm to pair with.
``--from-checkpoint`` (with ``--plan-only``)
    Dry-run planning from a running search's ``checkpoint.json`` (front of its
    archive) when ``search_result.json`` does not exist yet.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_REFERENCE_STEPS = (5, 10, 15, 20, 25, 30, 35, 50)


# ---------------------------------------------------------------------------
# Seed-block safety


def recorded_seed_offsets(
    run_dir: Path,
    search_result: Mapping[str, Any] | None = None,
    extra_run_dirs: Iterable[Path] = (),
) -> set[int]:
    """Every seed offset the search used, from independent sources.

    * the checkpoint's evaluation cache (frozen searches; Lamarckian searches
      bypass the cache, so it can be empty),
    * the checkpoint's archive records and per-generation reference blocks
      (``reference_rewards``, reference-delta searches),
    * the ``context.seed_offset`` of every evaluation record in
      ``search_result.json`` (children, re-scored survivors, holdout, baseline),
    * the search's own per-generation shuffle schedule for every generation,
    * the run's fixed baseline (0) and held-out (``heldout_seed_offset``) blocks.

    ``extra_run_dirs`` adds the same set for other GA runs (each needs a
    ``config.json``; checkpoint / search_result are used when present).
    """

    offsets = _run_seed_offsets(run_dir, search_result)
    for extra in extra_run_dirs:
        offsets |= _run_seed_offsets(Path(extra), None)
    return offsets


def _run_seed_offsets(run_dir: Path, search_result: Mapping[str, Any] | None) -> set[int]:
    from types import SimpleNamespace

    from jello.search.evolution import EvolutionarySearch

    offsets: set[int] = set()
    checkpoint = run_dir / "checkpoint.json"
    records: list[Any] = []
    if checkpoint.exists():
        payload = json.loads(checkpoint.read_text(encoding="utf-8"))
        for key in (payload.get("cache") or {}).get("values", {}):
            offsets.add(int(json.loads(key)["context"].get("seed_offset", 0) or 0))
        records.extend(payload.get("archive") or [])
        for reference in (payload.get("reference_rewards") or {}).values():
            for name in ("seed_offset", "fitness_seed_offset", "reference_seed_offset"):
                if isinstance(reference, Mapping) and reference.get(name) is not None:
                    offsets.add(int(reference[name]))
        del payload
    if search_result is None and (run_dir / "search_result.json").is_file():
        search_result = json.loads((run_dir / "search_result.json").read_text(encoding="utf-8"))
    result = search_result or {}
    for name in ("evaluations", "pareto_front", "population", "holdout"):
        records.extend(result.get(name) or [])
    for name in ("baseline", "best"):
        if isinstance(result.get(name), Mapping):
            records.append(result[name])
    for record in records:
        context = (record.get("context") if isinstance(record, Mapping) else None) or {}
        offsets.add(int(context.get("seed_offset", 0) or 0))
    run_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    search = run_config["search"]
    offsets.add(int((run_config.get("evaluation") or {}).get("heldout_seed_offset") or 0))
    offsets.add(0)
    proxy = SimpleNamespace(
        config=SimpleNamespace(
            shuffle_seeds=bool(search.get("shuffle_seeds", False)),
            seed_shuffle_pool=int(search.get("seed_shuffle_pool", 1024)),
            seed_shuffle_stride=int(search.get("seed_shuffle_stride", 100000)),
            seed=int(search.get("seed", 0)),
        )
    )
    for generation in range(int(search.get("generations", 0)) + 2):
        offsets.add(int(EvolutionarySearch._seed_offset(proxy, generation)))
    return offsets


def check_seed_block(
    offset: int,
    used_offsets: Iterable[int],
    *,
    num_prompts: int,
    images_per_prompt: int,
    inner_steps: int,
    used_num_prompts: int | None = None,
) -> None:
    """Refuse an ``offset`` whose seeds overlap any block the search used.

    A block at offset ``o`` covers ``o + index * n (+ update)`` for every
    prompt index and inner update, i.e. ``[o, o + num_prompts * n + inner_steps]``.
    """

    # ``used_num_prompts``: prompts per block of the searches being checked against (their
    # blocks may be wider than the rescore's); the wider of the two is used.
    width = max(num_prompts, used_num_prompts or 0) * images_per_prompt + inner_steps + 1
    lo, hi = offset, offset + num_prompts * images_per_prompt
    for used in used_offsets:
        if lo < used + width and used < hi:
            raise ValueError(
                f"seed offset {offset} overlaps the search's block at offset {used}"
            )


# ---------------------------------------------------------------------------
# Arms


def _genome_id(genome: Mapping[str, Any]) -> str:
    import hashlib

    return hashlib.sha256(json.dumps(genome, sort_keys=True).encode()).hexdigest()


def build_arms(
    search_result: Mapping[str, Any],
    *,
    reference_steps: Sequence[int],
    num_blocks: int,
) -> list[dict[str, Any]]:
    """Final-frontier candidates (with learned state) plus no-loop references."""

    front = list(search_result.get("pareto_front") or [])
    if not front:
        raise ValueError("search_result.json has no pareto_front")
    arms: list[dict[str, Any]] = []
    candidate_steps = set()
    for rank, record in enumerate(
        sorted(front, key=lambda r: float(r["evaluation"]["compute"])), start=1
    ):
        genome = record["genome"]
        steps = int(genome.get("num_steps") or record["context"]["denoising_steps"])
        if not any(step.get("loops") for step in genome.get("step_genomes", [genome])):
            continue  # identity genomes are covered by the references
        candidate_steps.add(steps)
        gid = _genome_id(genome)
        arms.append(
            {
                "slug": f"candidate_{rank:02d}_K{steps}_{gid[:10]}",
                "kind": "candidate",
                "steps": steps,
                "genome": genome,
                "learned_state": record.get("learned_state"),
                "genome_id": gid,
                "source": {
                    "generation": record.get("generation"),
                    "train_reward": record["evaluation"].get("reward"),
                    "train_compute": record["evaluation"].get("compute"),
                },
            }
        )
    for steps in sorted(set(reference_steps) | candidate_steps):
        arms.append(
            {
                "slug": f"no_loop_K{steps}",
                "kind": "reference",
                "steps": int(steps),
                "genome": {"num_blocks": int(num_blocks), "loops": []},
                "learned_state": None,
                "genome_id": None,
                "source": {},
            }
        )
    return arms


def genome_block_calls(genome: Mapping[str, Any], num_blocks: int | None = None) -> int:
    """Total block traversals of a genome dict (per-step or flat), one CFG branch."""

    blocks = int(genome.get("num_blocks") or num_blocks or 0)
    if blocks <= 0:
        raise ValueError("genome has no num_blocks")
    steps = genome.get("step_genomes")
    if steps is None:
        steps = [genome] * int(genome["num_steps"])
    total = 0
    for step in steps:
        total += blocks + sum(
            int(loop["extra_repeats"]) * (int(loop["end"]) - int(loop["start"]) + 1)
            for loop in step.get("loops") or []
        )
    return total


def normalize_loop_guidance(value: Any) -> float | None:
    """Loop Guidance coefficient, or ``None`` for the ordinary loop path (unset or ``g = 1``)."""

    if value is None:
        return None
    g = float(value)
    if not math.isfinite(g) or g <= 0:
        raise ValueError(f"loop guidance must be a positive finite number, got {value!r}")
    return None if g == 1.0 else g


def arm_loop_guidance(arm: Mapping[str, Any], default: Any = None) -> float | None:
    """An arm's effective coefficient: its own ``loop_guidance`` field when it has one, else
    ``default`` (the run config's ``rae_loop_guidance``, normally unset)."""

    return normalize_loop_guidance(arm["loop_guidance"] if "loop_guidance" in arm else default)


def block_call_accounting(
    genome: Mapping[str, Any],
    *,
    num_blocks: int,
    executed_calls: int,
    loop_guidance: Any = None,
) -> dict[str, int]:
    """Block traversals of the denoiser calls that actually run, one CFG branch.

    Call ``c`` runs genome step ``c`` (``call_index`` dispatch), so only the first
    ``executed_calls`` steps count (the upstream Scale-RAE sampler makes K-1 calls for K
    flow points).  With Loop Guidance every call whose step loops also runs one plain,
    no-loop pass over all ``num_blocks`` blocks (Scale-RAE 32, RAEv2 30, PixelUMM 36) -- what
    ``RaeLoopSchedule.apply_to_model``'s dispatcher does; ``g = 1``/``None`` adds nothing.
    """

    blocks = int(genome.get("num_blocks") or num_blocks)
    calls = int(executed_calls)
    if blocks <= 0 or calls <= 0:
        raise ValueError("num_blocks and executed_calls must be positive")
    steps = genome.get("step_genomes")
    if steps is None:
        steps = [genome] * calls
    elif len(steps) < calls:
        raise ValueError(f"genome has {len(steps)} step genomes for {calls} executed calls")
    executed = steps[:calls]
    ordinary = sum(
        blocks + sum(
            int(loop["extra_repeats"]) * (int(loop["end"]) - int(loop["start"]) + 1)
            for loop in step.get("loops") or []
        )
        for step in executed
    )
    plain = 0
    if normalize_loop_guidance(loop_guidance) is not None:
        plain = blocks * sum(bool(step.get("loops")) for step in executed)
    return {"loop_block_calls": ordinary, "lg_plain_block_calls": plain, "block_calls": ordinary + plain}


def planned_lg_plain_calls(arm: Mapping[str, Any], num_blocks: int, default_loop_guidance: Any = None) -> int:
    """Plan-time Loop Guidance plain-pass calls over all K configured steps (the run may
    execute one call fewer; this is for balancing and matched references only)."""

    guidance = arm_loop_guidance(arm, default_loop_guidance)
    if guidance is None:
        return 0
    genome = arm["genome"]
    calls = len(genome.get("step_genomes") or [genome] * int(arm["steps"]))
    return block_call_accounting(
        genome, num_blocks=num_blocks, executed_calls=calls, loop_guidance=guidance
    )["lg_plain_block_calls"]


def parse_extra_arm(spec: str, *, run: str = "previous") -> dict[str, Any]:
    """``NAME=SCHEDULE.json[:STATE.json][:lg=G][#RUN]`` -> an arm dict like :func:`build_arms` makes.

    ``:lg=G`` (anywhere after the schedule) sets the arm's Loop Guidance coefficient; without
    it the arm has no ``loop_guidance`` field and follows the run config (normally off).
    """

    # Optional ``#LABEL`` suffix names the originating run in the summary's ``run`` column.
    spec, hash_sep, label = spec.partition("#")
    if hash_sep:
        run = label
    name, sep, paths = spec.partition("=")
    if not sep or not name or not paths:
        raise ValueError(
            f"--extra-arm expects NAME=SCHEDULE.json[:STATE.json][:lg=G][#RUN], got {spec!r}"
        )
    schedule_path, *options = paths.split(":")
    state_path = ""
    guidance: Any = ...
    for option in options:
        key, eq, value = option.partition("=")
        if eq and key.strip().lower() in ("lg", "loop_guidance"):
            if guidance is not ...:
                raise ValueError(f"--extra-arm {name}: loop guidance given twice")
            guidance = normalize_loop_guidance(value)
        elif option and not state_path:
            state_path = option
        else:
            raise ValueError(f"--extra-arm {name}: cannot parse option {option!r} in {spec!r}")
    genome = json.loads(Path(schedule_path).read_text(encoding="utf-8"))
    steps = int(genome.get("num_steps") or genome.get("num_inference_steps"))
    state = json.loads(Path(state_path).read_text(encoding="utf-8")) if state_path else None
    # A stateless schedule without any loop is a no-loop reference (so ``--only-extra-arms``
    # can still pair candidates with same-K / compute-matched references).
    loops = any(step.get("loops") for step in genome.get("step_genomes") or [genome])
    arm = {
        "slug": name,
        "kind": "prev_candidate" if loops or state is not None else "reference",
        "steps": steps,
        "genome": genome,
        "learned_state": state,
        "genome_id": _genome_id(genome),
        "source": {"run": run, "schedule": schedule_path, "state": state_path or None},
    }
    if guidance is not ...:
        arm["loop_guidance"] = guidance
    return arm


def add_matched_references(
    arms: Sequence[Mapping[str, Any]],
    *,
    num_blocks: int,
    min_steps: int = 2,
    max_steps: int = 64,
    default_loop_guidance: Any = None,
) -> list[dict[str, Any]]:
    """Append a no-loop reference at K = round(block_calls / num_blocks) per candidate
    (Loop Guidance arms count their plain passes)."""

    arms = [dict(a) for a in arms]
    have = {a["steps"] for a in arms if a["kind"] == "reference"}
    for arm in list(arms):
        if arm["kind"] == "reference":
            continue
        plain = planned_lg_plain_calls(arm, num_blocks, default_loop_guidance)
        k_eq = int(round((genome_block_calls(arm["genome"], num_blocks) + plain) / num_blocks))
        k_eq = max(min_steps, min(max_steps, k_eq))
        if k_eq not in have:
            have.add(k_eq)
            arms.append(
                {
                    "slug": f"no_loop_K{k_eq}",
                    "kind": "reference",
                    "steps": k_eq,
                    "genome": {"num_blocks": int(num_blocks), "loops": []},
                    "learned_state": None,
                    "genome_id": None,
                    "source": {},
                }
            )
    return arms


def front_from_archive(archive: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Non-dominated archive records (reward up, compute down), as the search computes them."""

    points = []
    for record in archive:
        evaluation = record.get("evaluation") or {}
        reward, compute = evaluation.get("reward"), evaluation.get("compute")
        if reward is None or compute is None or not (math.isfinite(reward) and math.isfinite(compute)):
            continue
        points.append((float(reward), float(compute), record))
    front = []
    for reward, compute, record in points:
        if not any(
            r >= reward and c <= compute and (r > reward or c < compute) for r, c, _ in points
        ):
            front.append((reward, compute, record))
    front.sort(key=lambda item: (-item[0], item[1]))
    return [record for _, _, record in front]


def search_result_from_checkpoint(path: Path) -> dict[str, Any]:
    """A search_result-shaped dict from a running search's checkpoint (dry runs only)."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    archive = list(payload.get("archive") or [])
    return {
        "pareto_front": front_from_archive(archive),
        "evaluations": archive,
        "population": list(payload.get("population_records") or []),
        "generation": payload.get("generation"),
        "provisional_from_checkpoint": str(path),
    }


# ---------------------------------------------------------------------------
# Worker


#: Generation-wide Scale-RAE settings that are not part of an adapter spec.  Loop Guidance
#: is one of them: a stateless arm (references, the paper's Dense genome + ``g``) keeps it.
SAMPLER_KEYS = ("rae_sampler_schedule", "rae_step_dispatch", "rae_loop_guidance")


def evaluation_values(
    run_config: Mapping[str, Any],
    *,
    adapter_mode: str = "run",
    adapter_run_config: Mapping[str, Any] | None = None,
    prompts: str | None = None,
    num_prompts: int | None = None,
) -> dict[str, Any]:
    """The evaluation block a worker builds its evaluator from.

    ``adapter_mode`` decides the adapter machinery of the generator:

    * ``run``    -- whatever the run's own config says (the default; unchanged behaviour),
    * ``none``   -- no adapters at all (every ``rae_*`` key dropped): stateless arms never
      install LoRA/NoRA, so no basis is built or loaded and the model stays untouched,
    * ``config`` -- the ``rae_*`` adapter spec of ``adapter_run_config`` (another run's
      config.json), for arms whose learned state was trained under it.
    """

    values = dict(run_config["evaluation"])
    if adapter_mode not in ("run", "none", "config"):
        raise ValueError(f"unknown adapter_mode {adapter_mode!r}")
    if adapter_mode in ("none", "config"):
        # The sampler keys are not adapter settings: every arm of a run must use the run's
        # sampler and step dispatch, with or without a learned state.
        values = {k: v for k, v in values.items() if not k.startswith("rae_") or k in SAMPLER_KEYS}
    if adapter_mode == "config":
        if adapter_run_config is None:
            raise ValueError("adapter_mode='config' needs adapter_run_config")
        values.update({k: v for k, v in adapter_run_config["evaluation"].items() if k.startswith("rae_")})
    if prompts is not None:
        values["prompts"] = prompts
    if num_prompts is not None:
        values["num_prompts"] = int(num_prompts)
    return values


def _evaluation_config(
    run_config: Mapping[str, Any], num_prompts: int, *, save_images: bool | None = None,
    eval_overrides: Mapping[str, Any] | None = None, resolution: int | None = None, **overrides: Any
):
    from jello.search.evaluator import EvaluationConfig

    values = evaluation_values(run_config, num_prompts=num_prompts, **overrides)
    # Host-specific memory knobs (``--eval-override``), e.g. batch_size / rae_offload_llm on 32 GB
    # cards.  Never sampler or adapter settings: those define the arm.
    for key, value in dict(eval_overrides or {}).items():
        if key not in EVAL_OVERRIDE_KEYS:
            raise ValueError(f"--eval-override {key} is not allowed (allowed: {sorted(EVAL_OVERRIDE_KEYS)})")
        values[key] = value
    # ``--resolution``: square generation size, e.g. 512 for a 256-px-trained run.  It changes the
    # images, so it is recorded in plan.json, unlike the memory knobs above.
    if resolution is not None:
        values.update(height=int(resolution), width=int(resolution))
    values.update(
        devices=None,
        device="cuda:0",
        num_prompts=int(num_prompts),
        train_fraction=1.0,
    )
    if save_images is not None:
        values["save_images"] = bool(save_images)
    # The rescore only ever generates the train split (every prompt, at --seed-offset), so the
    # run's held-out block is unused here.  A run searched on fewer prompts than are rescored can
    # carry a ``heldout_seed_offset`` that the config check rejects as overlapping train; it is
    # dropped (the seed-block check in ``main`` still avoids the run's real held-out block).
    offset = int(values.get("heldout_seed_offset") or 0)
    span = int(num_prompts) * max(1, int(values.get("images_per_prompt", 1) or 1)) * int(
        values.get("seed_step", 1) or 1)
    if offset and abs(offset) < span:
        print(f"[worker] heldout_seed_offset {offset} < {span} rescored seeds; unused by the rescore, "
              "dropped", flush=True)
        values["heldout_seed_offset"] = 0
    return EvaluationConfig.from_mapping(values)


def generator_supports_loop_guidance(generator: Any) -> bool:
    """Whether a generator (instance or class) applies ``loop_guidance`` when installing a schedule.

    A class may declare ``supports_loop_guidance``.  Otherwise Scale-RAE generators that keep
    ``RaeImageGenerator.set_loop_schedule`` qualify, as do generators exposing the RAEv2
    DiffusionBench generator's ``loop_guidance_plain_block_calls``.  Any other subclass that
    overrides the schedule install inherits ``loop_guidance`` but would silently ignore it.
    """

    flag = getattr(generator, "supports_loop_guidance", None)
    if flag is not None:
        return bool(flag)
    from jello.models.scale_rae import RaeImageGenerator

    cls = generator if isinstance(generator, type) else type(generator)
    if callable(getattr(cls, "loop_guidance_plain_block_calls", None)):
        return True
    return issubclass(cls, RaeImageGenerator) and cls.set_loop_schedule is RaeImageGenerator.set_loop_schedule


def model_supports_loop_guidance(model_name: str) -> bool:
    """Plan-time version of :func:`generator_supports_loop_guidance` from a config's model name."""

    name = str(model_name).strip().lower()
    if name.startswith("scale_rae"):
        from jello.models.scale_rae import RaeImageGenerator

        return generator_supports_loop_guidance(RaeImageGenerator)
    if name.startswith("raev2"):
        from jello.models.raev2 import DiffusionBenchRaeImageGenerator

        return generator_supports_loop_guidance(DiffusionBenchRaeImageGenerator)
    if name.startswith("pixelumm"):
        from jello.models.pixelumm import PixelUMMImageGenerator

        return generator_supports_loop_guidance(PixelUMMImageGenerator)
    return False


IMAGE_REWARD_NAME = "ImageReward-v1.0"


@contextlib.contextmanager
def highest_matmul_precision():
    """Score in full fp32: the Scale-RAE generator turns TF32 on process-wide for sampling,
    which would otherwise leak into the in-process reward models.  Restored afterwards."""

    try:
        import torch
    except ImportError:  # pragma: no cover - torch is always present on a worker
        yield
        return
    saved = (
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(saved[0])
        torch.backends.cuda.matmul.allow_tf32 = saved[1]
        torch.backends.cudnn.allow_tf32 = saved[2]


class DualScorer:
    """Score every image with several scorers; return the primary's scores.

    The evaluator treats it as its (single) outer scorer, so the primary scorer's
    values are exactly what the search path would have produced; the others are
    kept in :attr:`last` for the caller to read right after ``evaluate``.
    """

    def __init__(self, scorers: Mapping[str, Any], primary: str) -> None:
        if primary not in scorers:
            raise ValueError(f"primary scorer {primary!r} not in {sorted(scorers)}")
        self.scorers = dict(scorers)
        self.primary = primary
        self.last: dict[str, list[float]] = {}

    def score_many(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        with highest_matmul_precision():
            out = {name: [float(x) for x in scorer.score_many(pairs)] for name, scorer in self.scorers.items()}
        for name, values in out.items():
            if len(values) != len(pairs):
                raise ValueError(f"{name} returned {len(values)} scores for {len(pairs)} images")
        self.last = out
        return out[self.primary]

    def provenance(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, scorer in self.scorers.items():
            provenance = getattr(scorer, "provenance", None)
            out[name] = provenance() if callable(provenance) else {"class": type(scorer).__name__}
        return out

    def close(self) -> None:
        for scorer in self.scorers.values():
            close = getattr(scorer, "close", None)
            if callable(close):
                close()


#: Keys ``--eval-override`` may change: memory/throughput only, never what an arm computes.
EVAL_OVERRIDE_KEYS = frozenset({
    "batch_size", "rae_offload_llm", "score_batch_size", "pickscore_batch_size", "hpsv3_batch_size",
})


def parse_eval_overrides(specs: Sequence[str]) -> dict[str, Any]:
    """``KEY=VALUE`` pairs; VALUE is parsed as JSON when it can be (``8``, ``true``), else a string."""

    out: dict[str, Any] = {}
    for spec in specs:
        key, sep, raw = str(spec).partition("=")
        if not sep or not key:
            raise ValueError(f"--eval-override wants KEY=VALUE, got {spec!r}")
        try:
            out[key] = json.loads(raw)
        except json.JSONDecodeError:
            out[key] = raw
        if key not in EVAL_OVERRIDE_KEYS:
            raise ValueError(f"--eval-override {key} is not allowed (allowed: {sorted(EVAL_OVERRIDE_KEYS)})")
    return out


def build_dual_scorer(
    config: Any, hpsv3_python: str | None, *, pickscore: bool = False, defer_hpsv3: bool = False,
    soft_tifa: bool = False,
) -> DualScorer:
    """ImageReward-v1.0 in-process plus HPSv3 in its isolated runtime (plus PickScore_v1).

    ``defer_hpsv3`` leaves HPSv3 out (ImageReward becomes the primary scorer); the saved PNGs are
    scored later by ``scripts/eval_frontier_hpsv3.py``, so the ~17 GB Qwen2-VL-7B scorer is
    never co-resident with the generator (32 GB cards).
    """

    from jello.rewards.imagereward_compat import load_image_reward
    from jello.rewards.pickscore import is_pickscore
    from jello.rewards.imagereward_batched import BatchedImageReward
    from jello.rewards.hpsv3_reward import BatchedHPSv3, SubprocessHPSv3, is_hpsv3

    model = load_image_reward().load(IMAGE_REWARD_NAME, device=config.device)
    model.eval()
    settings = {
        "device": config.hpsv3_device or config.device,
        "batch_size": config.hpsv3_batch_size,
        "config_path": config.hpsv3_config_path,
        "checkpoint_path": config.hpsv3_checkpoint_path,
    }
    scorers: dict[str, Any] = {"imagereward": BatchedImageReward(model, batch_size=config.score_batch_size)}
    if not defer_hpsv3:
        python = hpsv3_python or config.hpsv3_python
        scorers["hpsv3"] = SubprocessHPSv3(python, **settings) if python else BatchedHPSv3(**settings)
    primary = "hpsv3" if is_hpsv3(config.scorer) and not defer_hpsv3 else "imagereward"
    if pickscore or is_pickscore(config.scorer):
        from jello.rewards.pickscore import BatchedPickScore

        scorers["pickscore"] = BatchedPickScore(device=config.device, batch_size=config.pickscore_batch_size)
        if is_pickscore(config.scorer):
            primary = "pickscore"
    if soft_tifa:
        # GenEval 2 Soft-TIFA judge on the (GenEval 2-format) prompt file being rescored; its
        # questions come from ``soft_tifa_data`` or, by default, that prompts file.
        from jello.rewards.soft_tifa_reward import (
            SoftTIFAScorer,
            SubprocessSoftTIFA,
            settings_from_config,
        )

        tifa = settings_from_config(config, config.soft_tifa_data or config.prompts)
        scorers["soft_tifa"] = (
            SubprocessSoftTIFA(config.soft_tifa_python, **tifa)
            if config.soft_tifa_python else SoftTIFAScorer(**tifa)
        )
    return DualScorer(scorers, primary=primary)


def reusable_row(
    target: Path,
    arm: Mapping[str, Any],
    *,
    seed_offset: int,
    loop_guidance: float | None,
    required_scores: Iterable[str] = (),
    save_images: bool = False,
) -> bool:
    """Whether a finished ``arms/<slug>.json`` satisfies this request (resume).

    A row for a *different* arm under the same slug (genome, K, seed block or Loop Guidance
    differ) is an error, never silently reused or overwritten.  A row of the same arm that
    lacks a requested scorer (e.g. ``pickscore``) or the requested saved images is re-run.
    """

    if not target.exists():
        return False
    row = json.loads(target.read_text(encoding="utf-8"))
    mismatches = []
    if row.get("genome_id") != arm.get("genome_id"):
        mismatches.append("genome")
    if int(row.get("steps", -1)) != int(arm["steps"]):
        mismatches.append("K")
    if int(row.get("seed_offset", -1)) != int(seed_offset):
        mismatches.append("seed offset")
    if normalize_loop_guidance(row.get("loop_guidance")) != loop_guidance:
        mismatches.append(f"loop guidance {row.get('loop_guidance')} vs {loop_guidance}")
    if mismatches:
        raise ValueError(
            f"{target} holds a different arm ({', '.join(mismatches)}); give this arm another name "
            "or use another --output-dir"
        )
    missing = set(required_scores) - set(row.get("scores") or {})
    if missing:
        print(f"[worker] {arm['slug']}: cached row lacks {sorted(missing)}; re-running", flush=True)
        return False
    if save_images:
        manifest = target.parent.parent / str(row.get("images_dir") or "-") / "manifest.jsonl"
        if not row.get("images_dir") or not manifest.is_file() or sum(
                1 for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()
        ) != int(row.get("num_images", -1)):
            print(f"[worker] {arm['slug']}: cached row has no saved images; re-running", flush=True)
            return False
    return True


def output_lock(output_dir: Path) -> Any:
    """Hold an exclusive non-blocking ``flock`` on ``<output_dir>/.frontier.lock`` (process lifetime)."""

    import fcntl

    handle = open(Path(output_dir) / ".frontier.lock", "a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise SystemExit(f"another eval_frontier run holds {output_dir}/.frontier.lock; "
                         "refusing to run two launchers on one output dir")
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


def collect_images(
    evaluator: Any,
    genome: Any,
    steps: int,
    pair_keys: Sequence[Mapping[str, int]],
    prompts: Mapping[int, str],
    destination: Path,
    *,
    images_per_prompt: int,
) -> list[dict[str, Any]]:
    """Move one arm's PNGs out of the evaluator's genome-keyed image dir (shared by arms that
    differ only in Loop Guidance or state) to ``destination`` and write its manifest.

    The evaluator saves pair ``j`` as ``<j // n:04d>_<image_index:03d>.png`` under
    ``<output_dir>/images/<genome_id>/<K>steps/train``; ``pair_keys`` is in the same order.
    """

    from jello.search.evaluator import genome_id as evaluator_genome_id

    source = Path(evaluator.output_dir) / "images" / evaluator_genome_id(genome) / f"{int(steps)}steps" / "train"
    destination.mkdir(parents=True, exist_ok=True)
    entries = []
    for j, key in enumerate(pair_keys):
        prompt_index, image_index = int(key["prompt_index"]), int(key["image_index"])
        name = f"p{prompt_index:05d}_i{image_index:02d}.png"
        os.replace(source / f"{j // int(images_per_prompt):04d}_{image_index:03d}.png", destination / name)
        entries.append({"file": name, "prompt_index": prompt_index, "image_index": image_index,
                        "seed": int(key["seed"]), "prompt": prompts[prompt_index]})
    temporary = destination / "manifest.jsonl.part"
    temporary.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    os.replace(temporary, destination / "manifest.jsonl")
    return entries


def run_worker(
    run_dir: Path,
    output_dir: Path,
    assignment: Path,
    seed_offset: int,
    *,
    dual_scorers: bool = False,
    hpsv3_python: str | None = None,
    prompts: str | None = None,
    num_prompts: int | None = None,
    adapter_mode: str = "run",
    adapter_run_config: Path | None = None,
    pickscore: bool = False,
    save_images: bool = False,
    defer_hpsv3: bool = False,
    eval_overrides: Mapping[str, Any] | None = None,
    resolution: int | None = None,
    soft_tifa: bool = False,
) -> None:
    from dataclasses import replace

    from jello.search.evaluator import (
        DiffusionEvaluator,
        EvaluationContext,
        build_prompt_split,
    )
    from jello.search.evolution import _genome_from_dict

    run_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    arms = json.loads(assignment.read_text(encoding="utf-8"))
    num_prompts = int(num_prompts if num_prompts is not None else run_config["evaluation"]["num_prompts"])
    adapter_cfg = (
        json.loads(Path(adapter_run_config).read_text(encoding="utf-8")) if adapter_run_config else None
    )
    if adapter_mode == "none" and any(a.get("learned_state") for a in arms):
        raise RuntimeError("adapter_mode=none worker was handed an arm with a learned state")
    dual_scorers = dual_scorers or pickscore or soft_tifa
    config = _evaluation_config(
        run_config, num_prompts, adapter_mode=adapter_mode, adapter_run_config=adapter_cfg, prompts=prompts,
        save_images=True if save_images else None, eval_overrides=eval_overrides,
        resolution=resolution,
    )
    split = build_prompt_split(
        config.prompts,
        train_fraction=1.0,
        num_prompts=config.num_prompts,
        split_seed=config.split_seed,
        start_seed=config.start_seed,
        seed_step=config.seed_step,
    )
    prompt_text = {record.index: record.prompt for record in split.records("train")}
    # One scratch dir per worker: the evaluator's temporary images live under
    # work/images/<schedule hash>/<K>steps/, which does not include the learned
    # state, so two concurrent workers scoring arms with the same schedule (an
    # adapters-only state and its no-loop reference, or two adaptation seeds)
    # would otherwise overwrite and score each other's PNGs.
    evaluator = DiffusionEvaluator(config, prompt_split=split, output_dir=output_dir / "work" / assignment.stem)
    dual = None
    if dual_scorers:
        dual = build_dual_scorer(config, hpsv3_python, pickscore=pickscore,
                                 **({"defer_hpsv3": True} if defer_hpsv3 else {}),
                                 **({"soft_tifa": True} if soft_tifa else {}))
        evaluator.scorer = dual  # evaluate() uses a preset scorer as-is
    required = set(dual.scorers) if dual is not None else set()
    try:
        for arm in arms:
            target = output_dir / "arms" / f"{arm['slug']}.json"
            guidance = arm_loop_guidance(arm, config.rae_loop_guidance)
            if reusable_row(target, arm, seed_offset=seed_offset, loop_guidance=guidance,
                            required_scores=required, save_images=save_images):
                continue
            # Per-arm Loop Guidance: the generator reads ``loop_guidance`` when the schedule is
            # installed (every evaluate), and the evaluator's result cache keys on it.
            evaluator.config = replace(config, rae_loop_guidance=guidance)
            generator = evaluator._load_generator()
            if guidance is not None and not generator_supports_loop_guidance(generator):
                raise RuntimeError(
                    f"{arm['slug']}: {type(generator).__name__} does not implement Loop Guidance"
                )
            if guidance is not None or hasattr(generator, "loop_guidance"):
                generator.loop_guidance = guidance
            genome = _genome_from_dict(arm["genome"])
            context = EvaluationContext(
                denoising_steps=int(arm["steps"]), split="train", seed_offset=int(seed_offset)
            )
            start = time.perf_counter()
            result = evaluator.evaluate(genome, context, learned_state=arm["learned_state"])
            details = result.details
            executed = int(getattr(generator, "actual_denoising_calls", None) or arm["steps"])
            accounting = block_call_accounting(
                arm["genome"], num_blocks=int(config.num_blocks), executed_calls=executed, loop_guidance=guidance
            )
            loop_calls = float(result.compute_proxy)
            plain_calls = float(accounting["lg_plain_block_calls"])
            row = {
                "slug": arm["slug"],
                "kind": arm["kind"],
                "steps": int(arm["steps"]),
                "genome_id": arm["genome_id"],
                "source": arm["source"],
                "seed_offset": int(seed_offset),
                "loop_guidance": guidance,
                "reward": float(result.reward),
                # Every block traversal, including Loop Guidance's plain passes ...
                "block_calls": loop_calls + plain_calls,
                # ... split into the looped passes (the search's compute proxy) and the plain ones.
                "loop_block_calls": loop_calls,
                "lg_plain_block_calls": plain_calls,
                "denoising_calls": executed,
                "num_images": int(result.num_images),
                "per_image": [float(x) for x in details["pair_scores"]],
                "pair_keys": details["pair_keys"],
                "seconds": round(time.perf_counter() - start, 1),
            }
            if dual is not None:
                if dual.last[dual.primary] != row["per_image"]:
                    raise RuntimeError(f"{arm['slug']}: primary scores differ from the evaluator's")
                row["scores"] = {name: list(values) for name, values in dual.last.items()}
                row["primary_scorer"] = dual.primary
                row["scorer_provenance"] = dual.provenance()
                if defer_hpsv3:
                    row["hpsv3_deferred"] = True
            if save_images:
                images_dir = Path("images") / arm["slug"]
                collect_images(evaluator, genome, int(arm["steps"]), row["pair_keys"], prompt_text,
                               output_dir / images_dir, images_per_prompt=int(config.images_per_prompt))
                row["images_dir"] = str(images_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".json.part")
            temporary.write_text(json.dumps(row), encoding="utf-8")
            os.replace(temporary, target)
            extra = ""
            if dual is not None:
                extra = " " + " ".join(f"{n}={statistics.fmean(v):+.4f}" for n, v in row["scores"].items())
            lg = "" if guidance is None else f" lg={guidance:g}"
            print(f"[worker] {arm['slug']}{lg}: reward {row['reward']:+.4f}{extra} "
                  f"({row['block_calls']:.0f} calls, {row['seconds']} s)", flush=True)
    finally:
        evaluator.close()


# ---------------------------------------------------------------------------
# Aggregation


def paired(candidate: Sequence[float], reference: Sequence[float]) -> dict[str, float]:
    diffs = [c - r for c, r in zip(candidate, reference)]
    mean = statistics.fmean(diffs)
    sd = statistics.stdev(diffs) if len(diffs) > 1 else float("nan")
    t = mean / (sd / math.sqrt(len(diffs))) if sd and sd == sd and sd > 0 else float("nan")
    return {"delta": mean, "t": t, "win_rate": sum(d > 0 for d in diffs) / len(diffs)}


def interpolate_curve(curve: Sequence[tuple[float, float]], calls: float) -> float | None:
    """Piecewise-linear value at ``calls`` (linear extrapolation past the ends)."""

    if len(curve) < 2:
        return None
    points = curve
    if calls <= points[0][0]:
        (x0, y0), (x1, y1) = points[0], points[1]
    elif calls >= points[-1][0]:
        (x0, y0), (x1, y1) = points[-2], points[-1]
    else:
        (x0, y0), (x1, y1) = next((a, b) for a, b in zip(points, points[1:]) if a[0] <= calls <= b[0])
    return y0 + (y1 - y0) * (calls - x0) / (x1 - x0)


DUAL_METRICS = {"ir": "imagereward", "hpsv3": "hpsv3", "pickscore": "pickscore", "soft_tifa": "soft_tifa"}
CANDIDATE_KINDS = ("candidate", "prev_candidate")
#: Per-arm accounting columns copied into the summaries when a row has them.
ACCOUNTING_FIELDS = ("loop_guidance", "loop_block_calls", "lg_plain_block_calls")


def available_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """The ``DUAL_METRICS`` every row was scored with (``pickscore`` only with ``--pickscore``)."""

    return {
        short: name for short, name in DUAL_METRICS.items()
        if rows and all(name in (row.get("scores") or {}) for row in rows)
    }


def _accounting(row: Mapping[str, Any]) -> dict[str, Any]:
    return {name: row[name] for name in ACCOUNTING_FIELDS if name in row}


def summarize_dual(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Per-arm ImageReward, HPSv3 (and PickScore) means, each paired against the same-K and the
    compute-matched (nearest block calls) no-loop reference on identical prompt/seed pairs."""

    metrics = available_metrics(rows)
    references = {row["steps"]: row for row in rows if row["kind"] == "reference"}
    ref_list = sorted(references.values(), key=lambda r: r["block_calls"])
    curves = {
        short: sorted((r["block_calls"], statistics.fmean(r["scores"][name])) for r in ref_list)
        for short, name in metrics.items()
    }
    summary = []
    for row in sorted(rows, key=lambda r: (r["kind"] != "reference", r["block_calls"])):
        entry: dict[str, Any] = {
            "slug": row["slug"],
            "kind": row["kind"],
            "run": "reference" if row["kind"] == "reference"
            else (row.get("source") or {}).get("run", "new"),
            "K": row["steps"],
            "block_calls": row["block_calls"],
            **_accounting(row),
            "train_reward": (row.get("source") or {}).get("train_reward"),
        }
        for short, name in metrics.items():
            entry[short] = statistics.fmean(row["scores"][name])
        if row["kind"] in CANDIDATE_KINDS:
            same_k = references.get(row["steps"])
            matched = (
                min(ref_list, key=lambda r: (abs(r["block_calls"] - row["block_calls"]), r["steps"]))
                if ref_list
                else None
            )
            if matched is not None:
                entry["matched_ref"] = matched["slug"]
                entry["matched_ref_calls"] = matched["block_calls"]
            for label, ref in (("same_K", same_k), ("matched", matched)):
                if ref is None:
                    continue
                if ref["pair_keys"] != row["pair_keys"]:
                    raise ValueError(f"{row['slug']} and {ref['slug']} are not paired")
                for short, name in metrics.items():
                    stats = paired(row["scores"][name], ref["scores"][name])
                    entry.update({f"vs_{label}_{short}_{k}": v for k, v in stats.items()})
            for short in metrics:
                at = interpolate_curve(curves[short], row["block_calls"])
                entry[f"gain_vs_noloop_curve_{short}"] = None if at is None else entry[short] - at
        summary.append(entry)
    return summary


def csv_fields(summary: Sequence[Mapping[str, Any]], dual: bool) -> list[str]:
    keys = {key for entry in summary for key in entry}
    if not dual:
        return sorted(keys, key=lambda k: (k != "slug", k))
    lead = ["slug", "run", "kind", "K", "loop_guidance", "block_calls", "ir", "hpsv3", "pickscore", "soft_tifa"]
    return [k for k in lead if k in keys] + sorted(keys - set(lead))


def summarize(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    references = {row["steps"]: row for row in rows if row["kind"] == "reference"}
    curve = sorted((row["block_calls"], row["reward"]) for row in references.values())

    def on_curve(calls: float) -> float | None:
        return interpolate_curve(curve, calls)

    summary = []
    for row in sorted(rows, key=lambda r: (r["kind"] != "reference", r["block_calls"])):
        entry = {
            "slug": row["slug"],
            "kind": row["kind"],
            "K": row["steps"],
            "block_calls": row["block_calls"],
            **_accounting(row),
            "reward": row["reward"],
            "train_reward": (row.get("source") or {}).get("train_reward"),
        }
        if row["kind"] == "candidate":
            same_k = references.get(row["steps"])
            if same_k is not None:
                if same_k["pair_keys"] != row["pair_keys"]:
                    raise ValueError(f"{row['slug']} and {same_k['slug']} are not paired")
                stats = paired(row["per_image"], same_k["per_image"])
                entry.update({f"vs_same_K_{k}": v for k, v in stats.items()})
            curve_value = on_curve(row["block_calls"])
            entry["gain_vs_noloop_curve"] = None if curve_value is None else row["reward"] - curve_value
        summary.append(entry)
    return summary


def write_per_image_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Long-form per-image scores (slug, kind, K, pair key, ir, hpsv3[, pickscore]) so any two
    arms can be paired later."""

    metrics = available_metrics(rows)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["slug", "kind", "K", "pair_key", *metrics])
        for row in sorted(rows, key=lambda r: r["slug"]):
            columns = [row["scores"][name] for name in metrics.values()]
            for key, *values in zip(row["pair_keys"], *columns):
                writer.writerow([row["slug"], row["kind"], row["steps"], key, *(f"{v:.6f}" for v in values)])


def check_states_match_adapters(arms: Sequence[Mapping[str, Any]], adapter_run_config: Path) -> None:
    """Refuse an arm whose learned state was trained under a different adapter spec, or whose
    adapter tensor file is missing -- the check ``set_loop_schedule`` would make on a GPU, done at
    plan time on the CPU."""

    from jello.search.evaluator import EvaluationConfig
    from jello.adapters.lora import AdapterSpec

    config = json.loads(Path(adapter_run_config).read_text(encoding="utf-8"))
    values = evaluation_values(config, adapter_mode="run")
    values.update(devices=None, device="cuda:0", train_fraction=1.0)
    ours = AdapterSpec.from_config(EvaluationConfig.from_mapping(values))

    def identity(spec: Any) -> tuple[Any, ...]:
        return (spec.rank, spec.scaling, tuple(spec.targets), spec.lora_init, spec.nora_rank, spec.nora_method)

    for arm in arms:
        state = arm.get("learned_state")
        if not state:
            continue
        ref = state.get("adapter_ref")
        if ref and not Path(ref).is_file():
            raise FileNotFoundError(f"{arm['slug']}: adapter tensors {ref} missing")
        recorded = state.get("adapter")
        if recorded and identity(AdapterSpec(**dict(recorded))) != identity(ours):
            raise ValueError(f"{arm['slug']}: state adapter spec differs from {adapter_run_config}")


# ---------------------------------------------------------------------------
# Driver


def _pickscore_provenance() -> dict[str, str]:
    from jello.rewards import pickscore

    return {"model_id": pickscore.MODEL_ID, "model_revision": pickscore.MODEL_REVISION,
            "processor_id": pickscore.PROCESSOR_ID, "processor_revision": pickscore.PROCESSOR_REVISION}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed-offset", type=int, required=True)
    parser.add_argument("--devices", nargs="+", default=["0"], help="CUDA device indices")
    parser.add_argument("--reference-steps", type=int, nargs="+", default=list(DEFAULT_REFERENCE_STEPS))
    parser.add_argument("--plan-only", action="store_true", help="write arms/assignments and stop")
    parser.add_argument("--dual-scorers", action="store_true", help="score with ImageReward AND HPSv3")
    parser.add_argument("--hpsv3-python", default=None, help="isolated HPSv3 venv python (default: the run config's)")
    parser.add_argument("--soft-tifa", action="store_true",
                        help="also score GenEval 2 Soft-TIFA (AM) with the run's judge settings; the prompt "
                             "file must be GenEval 2-format JSONL (vqa_list per prompt). Implies --dual-scorers")
    parser.add_argument("--pickscore", action="store_true",
                        help="also score with PickScore_v1 (pinned revisions); implies --dual-scorers")
    parser.add_argument("--save-images", action="store_true",
                        help="keep every PNG under OUT/images/<slug>/ with a manifest.jsonl for rescoring")
    parser.add_argument("--extra-arm", action="append", default=[], metavar="NAME=SCHEDULE[:STATE][:lg=G][#RUN]",
                        help="add an arm exported by another run (repeatable); :lg=G runs it with Loop "
                             "Guidance coefficient G (G=1: ordinary loops)")
    parser.add_argument("--only-extra-arms", action="store_true",
                        help="score only the --extra-arm arms (no run-front candidates, no references); the "
                             "run dir still supplies the config and the seed-block check")
    parser.add_argument("--matched-references", action="store_true",
                        help="add a no-loop reference at K=round(block_calls/num_blocks) per candidate")
    parser.add_argument("--from-checkpoint", action="store_true",
                        help="(with --plan-only) take the front from checkpoint.json when there is no search_result.json")
    parser.add_argument("--prompts", default=None,
                        help="prompt file overriding the run config's (repo-relative or absolute); needs --num-prompts")
    parser.add_argument("--num-prompts", type=int, default=None,
                        help="number of prompts to score (default: the run config's)")
    parser.add_argument("--adapter-run-config", type=Path, default=None,
                        help="config.json whose rae_* adapter spec the learned states were trained under. "
                             "With it, stateless arms (references, frozen candidates) run in workers with NO "
                             "adapter machinery and only arms with a learned state load this spec")
    parser.add_argument("--also-check-run-dir", type=Path, action="append", default=[],
                        help="another GA run dir whose seed offsets the block must also avoid (repeatable)")
    parser.add_argument("--worker-assignment", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--defer-hpsv3", action="store_true",
                        help="score ImageReward (+PickScore) only; HPSv3 is added later from the saved PNGs "
                             "by scripts/eval_frontier_hpsv3.py (needs --save-images; for 32 GB cards)")
    parser.add_argument("--eval-override", action="append", default=[], metavar="KEY=VALUE",
                        help=f"memory knobs only: {sorted(EVAL_OVERRIDE_KEYS)}")
    parser.add_argument("--resolution", type=int, default=None,
                        help="square generation size in px (default: the run config's height/width)")
    parser.add_argument("--adapter-mode", default="run", choices=("run", "none", "config"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if (args.prompts is None) != (args.num_prompts is None):
        parser.error("--prompts and --num-prompts go together")
    if args.defer_hpsv3 and not (args.save_images and (args.dual_scorers or args.pickscore)):
        parser.error("--defer-hpsv3 needs --save-images and --dual-scorers/--pickscore")
    try:
        eval_overrides = parse_eval_overrides(args.eval_override)
    except ValueError as exc:
        parser.error(str(exc))

    run_dir, output_dir = args.run_dir.resolve(), args.output_dir.resolve()
    if args.worker_assignment is not None:
        run_worker(run_dir, output_dir, args.worker_assignment, args.seed_offset,
                   dual_scorers=args.dual_scorers, hpsv3_python=args.hpsv3_python,
                   prompts=args.prompts, num_prompts=args.num_prompts,
                   adapter_mode=args.adapter_mode, adapter_run_config=args.adapter_run_config,
                   pickscore=args.pickscore, save_images=args.save_images,
                   defer_hpsv3=args.defer_hpsv3, eval_overrides=eval_overrides,
                   resolution=args.resolution, soft_tifa=args.soft_tifa)
        return 0
    args.dual_scorers = args.dual_scorers or args.pickscore or args.soft_tifa
    if args.from_checkpoint and not args.plan_only:
        parser.error("--from-checkpoint is only for --plan-only dry runs")

    run_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    evaluation, search = run_config["evaluation"], run_config["search"]
    run_num_prompts = int(evaluation["num_prompts"])
    num_prompts = int(args.num_prompts if args.num_prompts is not None else run_num_prompts)
    if args.from_checkpoint:
        search_result = search_result_from_checkpoint(run_dir / "checkpoint.json")
    else:
        search_result = json.loads((run_dir / "search_result.json").read_text(encoding="utf-8"))
    used = recorded_seed_offsets(run_dir, search_result, args.also_check_run_dir) | {
        int(evaluation.get("heldout_seed_offset") or 0), 0}
    inner = max([int(search.get("inner_steps", 0) or 0)] + [
        int(json.loads((d / "config.json").read_text(encoding="utf-8"))["search"].get("inner_steps", 0) or 0)
        for d in args.also_check_run_dir])
    check_seed_block(
        args.seed_offset,
        used,
        num_prompts=num_prompts,
        images_per_prompt=int(evaluation.get("images_per_prompt", 1)),
        inner_steps=inner,
        used_num_prompts=run_num_prompts,
    )
    num_blocks = int(evaluation["num_blocks"])
    arms = [] if args.only_extra_arms else build_arms(
        search_result, reference_steps=args.reference_steps, num_blocks=num_blocks)
    if args.only_extra_arms and not args.extra_arm:
        parser.error("--only-extra-arms needs at least one --extra-arm")
    if args.extra_arm:
        extra = []
        have_refs = {a["steps"] for a in arms if a["kind"] == "reference"}
        for arm in (parse_extra_arm(spec) for spec in args.extra_arm):
            if arm["kind"] == "reference" and arm["steps"] in have_refs:
                print(f"{arm['slug']}: a no-loop K={arm['steps']} reference is already planned; skipped", flush=True)
                continue
            have_refs |= {arm["steps"]} if arm["kind"] == "reference" else set()
            extra.append(arm)
        extra_steps = {a["steps"] for a in extra}
        arms += extra + ([] if args.only_extra_arms else [
            {"slug": f"no_loop_K{k}", "kind": "reference", "steps": k, "genome_id": None, "source": {},
             "genome": {"num_blocks": num_blocks, "loops": []}, "learned_state": None}
            for k in sorted(extra_steps - have_refs)
        ])
        for arm in arms:
            if arm["kind"] == "prev_candidate":
                arm["source"]["train_compute"] = float(genome_block_calls(arm["genome"], num_blocks))
    if args.adapter_run_config is not None:
        check_states_match_adapters(arms, args.adapter_run_config)
    default_lg = evaluation.get("rae_loop_guidance")
    if args.matched_references:
        arms = add_matched_references(arms, num_blocks=num_blocks, default_loop_guidance=default_lg)
    slugs = [a["slug"] for a in arms]
    if len(set(slugs)) != len(slugs):
        raise ValueError(f"duplicate arm slugs: {sorted({s for s in slugs if slugs.count(s) > 1})}")
    guided = [a["slug"] for a in arms if arm_loop_guidance(a, default_lg) is not None]
    model_name = str(evaluation.get("model_name", ""))
    if guided and not model_supports_loop_guidance(model_name):
        raise ValueError(f"arms {guided} ask for Loop Guidance, which the {model_name!r} generator "
                         "does not implement")

    def cost(arm: Mapping[str, Any]) -> float:
        # Loop Guidance arms pay one plain pass per looped call on top of the looped one.
        ordinary = float(arm["source"].get("train_compute") or arm["steps"] * num_blocks)
        return ordinary + planned_lg_plain_calls(arm, num_blocks, default_lg)

    output_dir.mkdir(parents=True, exist_ok=True)
    # One launcher per output dir: two concurrent runs share work/images/<genome>/ and move each
    # other's PNGs away (collect_images FileNotFoundError) and double the GPU load (OOM).
    lock = output_lock(output_dir)
    (output_dir / "arms").mkdir(exist_ok=True)
    plan = {
        "run_dir": str(run_dir),
        "seed_offset": args.seed_offset,
        "num_prompts": num_prompts,
        "prompts": args.prompts or evaluation.get("prompts"),
        "adapter_run_config": None if args.adapter_run_config is None else str(args.adapter_run_config),
        "also_checked_run_dirs": [str(d) for d in args.also_check_run_dir],
        "seed_offsets_checked": len(used),
        "dual_scorers": bool(args.dual_scorers),
        "pickscore": _pickscore_provenance() if args.pickscore else None,
        "soft_tifa": bool(args.soft_tifa),
        "save_images": bool(args.save_images),
        "hpsv3_deferred": bool(args.defer_hpsv3),
        "eval_overrides": eval_overrides,
        "resolution": args.resolution,
        "provisional_from_checkpoint": bool(args.from_checkpoint),
        "arms": [{**{k: a[k] for k in ("slug", "kind", "steps", "genome_id")},
                  "loop_guidance": arm_loop_guidance(a, default_lg),
                  "planned_block_calls": cost(a)} for a in arms],
    }
    (output_dir / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    # Deal arms most-expensive-first (block calls) so the GPUs finish together.  With
    # --adapter-run-config the arms split into a stateless group (no adapter machinery) and a
    # stateful group (adapters of that config); each device runs its stateless worker, then its
    # stateful one (separate processes: adapters, once installed, residualise the base weights).
    ordered = sorted(arms, key=lambda a: -cost(a))
    if args.adapter_run_config is None:
        groups = [("all", "run", ordered)]
    else:
        groups = [("stateful", "config", [a for a in ordered if a.get("learned_state")]),
                  ("stateless", "none", [a for a in ordered if not a.get("learned_state")])]
    loads = [0.0 for _ in args.devices]
    jobs: list[list[tuple[str, Path]]] = [[] for _ in args.devices]
    for group, mode, members in groups:
        shards: list[list[dict[str, Any]]] = [[] for _ in args.devices]
        for index, arm in enumerate(members):
            slot = index % len(shards) if len(groups) == 1 else min(range(len(shards)), key=lambda i: loads[i])
            shards[slot].append(arm)
            loads[slot] += cost(arm) * (1.5 if mode == "config" else 1.0)
        for slot, (device, shard) in enumerate(zip(args.devices, shards)):
            if not shard:
                continue
            suffix = "" if group == "all" else f"_{group}"
            path = output_dir / f"assignment_gpu{device}{suffix}.json"
            path.write_text(json.dumps(shard), encoding="utf-8")
            jobs[slot].append((mode, path))
    print(f"{len(arms)} arms ({sum(a['kind'] in CANDIDATE_KINDS for a in arms)} candidates, "
          f"{sum(1 for a in arms if a.get('learned_state'))} with learned state) over {len(args.devices)} GPU(s); "
          f"seed offset {args.seed_offset} clear of {len(used)} recorded offsets", flush=True)
    if args.plan_only:
        return 0

    import threading

    failed: list[str] = []

    def run_device(device: str, device_jobs: Sequence[tuple[str, Path]]) -> None:
        for mode, path in device_jobs:
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(device), "PYTHONPATH": str(REPO_ROOT)}
            command = [sys.executable, str(Path(__file__).resolve()), "--run-dir", str(run_dir),
                       "--output-dir", str(output_dir), "--seed-offset", str(args.seed_offset),
                       "--worker-assignment", str(path), "--adapter-mode", mode]
            if args.prompts is not None:
                command += ["--prompts", args.prompts, "--num-prompts", str(args.num_prompts)]
            if args.adapter_run_config is not None:
                command += ["--adapter-run-config", str(args.adapter_run_config)]
            if args.dual_scorers:
                command.append("--dual-scorers")
                if args.hpsv3_python:
                    command += ["--hpsv3-python", args.hpsv3_python]
            if args.pickscore:
                command.append("--pickscore")
            if args.soft_tifa:
                command.append("--soft-tifa")
            if args.save_images:
                command.append("--save-images")
            if args.defer_hpsv3:
                command.append("--defer-hpsv3")
            for spec in args.eval_override:
                command += ["--eval-override", spec]
            if args.resolution is not None:
                command += ["--resolution", str(args.resolution)]
            with open(output_dir / f"worker_gpu{device}.log", "a", encoding="utf-8") as log:
                code = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT).wait()
            if code != 0:
                failed.append(f"{device}:{mode}")
                return

    threads = [threading.Thread(target=run_device, args=(device, device_jobs))
               for device, device_jobs in zip(args.devices, jobs)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failed:
        print(f"workers {failed} failed; see worker_gpu*.log (re-run to resume)", flush=True)
        return 1
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((output_dir / "arms").glob("*.json"))]
    dual = all("scores" in row for row in rows)
    summary = summarize_dual(rows) if dual else summarize(rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    with open(output_dir / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        fields = csv_fields(summary, dual)
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    if dual:
        write_per_image_csv(output_dir / "per_image.csv", rows)
    print(f"wrote {output_dir / 'summary.csv'} ({len(summary)} arms)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
