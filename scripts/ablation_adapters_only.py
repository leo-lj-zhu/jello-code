#!/usr/bin/env python3
"""Inner-loop ablations for the Scale-RAE Lamarckian search, outside the GA.

A Lamarckian lineage is a chain of short reward-gradient updates on one
genome's learned state, each started with a fresh AdamW (``evaluation.adapt``),
with the result inherited by the next generation.  This driver replays that
chain on a *fixed* frontier genome for each arm of a spec -- adapter init
(NoRA / gaussian LoRA / PiSSA / TaRA / gates only), learning rate, prompts per
update, inner steps per round -- and scores the learned state at a fixed list
of cumulative update counts on a seed block no update ever saw:

* adaptation round ``r`` draws noise from ``adapt_seed_offset + r * 10000``
  and its prompts from ``Random(adapt_seed * 1000003 + r)`` on the 80 train
  prompts, so every arm with the same batch size and steps per round sees the
  same data (the GA's own adaptation reuses its fitness noise; this does not);
* every checkpoint is scored on the 80 train prompts *and* the 20 held-out
  prompts at ``eval_seed_offset`` with ``eval_images_per_prompt`` images each,
  identical across arms, so all comparisons are paired per image.

An arm with ``noloop_K: <K>`` trains the plain K-step sampler instead of the
stage genome (LoRA without looping); it is paired with the ``noloop_K<K>``
reference of the same stage, so one stage can sweep K.  A stage made only of
such arms may omit ``genome``.

    python scripts/ablation_adapters_only.py \\
        --spec configs/baselines/adapters_only/raev2.yaml \\
        --stage main --output-dir runs/raev2_adapters_only \\
        --basis-dir runs/raev2/learned_states/nora_basis --devices 0 1

Each job writes ``<out>/<stage>/<job>/result.json`` when done; ``progress.json``
lets an interrupted arm resume at its last finished round.  Re-running the same
command resumes.  ``--summarize`` rebuilds ``summary.{csv,json,md}`` and the
learning-curve figure from whatever has finished.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jello.config import is_auto_devices, load_yaml, visible_cuda_devices  # noqa: E402

ROUND_SEED_STRIDE = 10_000


# ---------------------------------------------------------------------------
# Spec


def load_spec(path: Path) -> dict[str, Any]:
    spec = load_yaml(path)
    # ``search_config``: the backbone's search config, whose ``evaluation``
    # section every job starts from (``base_config`` is the older spelling).
    if "search_config" in spec:
        spec["base_config"] = spec.pop("search_config")
    for key in ("base_config", "protocol", "defaults", "stages"):
        if key not in spec:
            raise ValueError(f"spec {path} is missing {key!r}")
    return spec


def _resolve(path: str | os.PathLike[str]) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPO_ROOT / value


def program_geometry(spec: Mapping[str, Any]):
    """``(num_blocks, calls_for)`` of the spec's model family.

    ``calls_for(K)`` is the number of denoiser calls of every block that a
    K-step sampler makes, taken from the model adapter's capability flags of
    the *base config's* ``evaluation.model_name``: Scale-RAE runs K-1 (its last
    flow point is never executed), PixelUMM's DPM-Solver++ runs exactly K.  A
    spec's explicit ``num_blocks`` wins; otherwise the base config's, then 32.
    A base config that cannot be read keeps the historical Scale-RAE
    behaviour (32 blocks, K-1 calls).
    """

    base_path = _resolve(spec["base_config"])
    evaluation: Mapping[str, Any] = {}
    if base_path.exists():
        evaluation = load_yaml(base_path).get("evaluation") or {}
    model_name = evaluation.get("model_name")
    if model_name:
        from jello.models.families import get_model_adapter

        calls_for = get_model_adapter(str(model_name), require_loops=False).denoising_calls_for
    else:
        def calls_for(k: int) -> int:
            return int(k) - 1

    num_blocks = spec.get("num_blocks") or evaluation.get("num_blocks") or 32
    return int(num_blocks), calls_for


def build_jobs(spec: Mapping[str, Any], stage: str) -> list[dict[str, Any]]:
    """Expand one stage into reference, calibration and adaptation jobs."""

    if stage not in spec["stages"]:
        raise KeyError(f"unknown stage {stage!r}; spec has {sorted(spec['stages'])}")
    body = spec["stages"][stage]
    num_blocks, calls_for = program_geometry(spec)
    defaults = dict(spec["defaults"])
    defaults.update(body.get("defaults") or {})
    jobs: list[dict[str, Any]] = []
    genome_name = genome_entry = steps = None
    if body.get("genome") is not None:
        genomes = json.loads(_resolve(spec["genomes_file"]).read_text(encoding="utf-8"))
        genome_name = str(body["genome"])
        genome_entry = genomes[genome_name]
        steps = int(genome_entry["genome"]["num_steps"])
        jobs.append(
            {
                "name": "noadapt",
                "kind": "reference",
                "genome_name": genome_name,
                "genome": genome_entry["genome"],
                "steps": steps,
                "calls": float(genome_entry["source"]["block_calls"]),
            }
        )

    def noloop(k: int) -> dict[str, Any]:
        # Scale-RAE: K flow points give K-1 denoiser calls of every block;
        # PixelUMM: K.  The adapter's capability flags decide.
        return {
            "genome_name": f"noloop_K{int(k)}",
            "genome": {"num_blocks": num_blocks, "loops": []},
            "steps": int(k),
            "calls": float(num_blocks * calls_for(int(k))),
        }

    for k in body.get("noloop_steps") or ():
        jobs.append({"name": f"noloop_K{int(k)}", "kind": "reference", **noloop(k)})
    for name, calib in (body.get("tara_calibrations") or {}).items():
        if genome_entry is None:
            raise ValueError(f"stage {stage!r}: TaRA calibrations need a stage genome")
        merged = dict(spec.get("tara") or {})
        merged.update(calib or {})
        jobs.append(
            {
                "name": f"calib_{name}",
                "kind": "tara_calibration",
                "genome_name": genome_name,
                "genome": genome_entry["genome"],
                "steps": steps,
                "rank": int(merged.get("rank", defaults["rank"])),
                "alpha": float(merged.get("alpha", defaults["alpha"])),
                "tara": merged,
            }
        )
    seen = {job["name"] for job in jobs}
    for arm in body["arms"]:
        params = dict(defaults)
        params.update({k: v for k, v in arm.items() if k not in ("name", "noloop_K")})
        name = str(arm["name"])
        if name in seen:
            raise ValueError(f"duplicate job name {name!r} in stage {stage!r}")
        seen.add(name)
        total, per_round = int(params["total_updates"]), int(params["steps_per_round"])
        if total % per_round:
            raise ValueError(f"{name}: total_updates must be a multiple of steps_per_round")
        if arm.get("noloop_K") is not None:
            program = noloop(int(arm["noloop_K"]))
        elif genome_entry is None:
            raise ValueError(f"{name}: stage {stage!r} has no genome; set noloop_K")
        else:
            program = {
                "genome_name": genome_name,
                "genome": genome_entry["genome"],
                "steps": steps,
                "calls": float(genome_entry["source"]["block_calls"]),
            }
        job = {"name": name, "kind": "adapt", **program, "params": params, "depends": []}
        if params.get("init") == "tara" and not params.get("tara_init_path"):
            calib = str(params.get("tara_init") or "default")
            job["depends"].append(f"calib_{calib}")
        jobs.append(job)
    return jobs


def job_cost(job: Mapping[str, Any], calls: float) -> float:
    calls = float(job.get("calls", calls))
    if job["kind"] == "reference":
        return calls * 0.5
    if job["kind"] == "tara_calibration":
        return 1e12  # dependencies first
    params = job["params"]
    return calls * float(params["total_updates"]) * float(params["batch_size"]) * 3.0


# ---------------------------------------------------------------------------
# Worker


def _evaluation_config(spec: Mapping[str, Any], job: Mapping[str, Any], job_dir: Path, basis_dir: Path):
    from jello.search.evaluator import EvaluationConfig

    base = load_yaml(_resolve(spec["base_config"]))
    values = dict(base["evaluation"])
    values.update(spec.get("evaluation_overrides") or {})
    protocol = spec["protocol"]
    state_dir = job_dir / "states"
    state_dir.mkdir(parents=True, exist_ok=True)
    link = state_dir / "nora_basis"
    if not link.exists():
        link.symlink_to(basis_dir.resolve(), target_is_directory=True)
    values.update(
        devices=None,
        device="cuda:0",
        images_per_prompt=int(protocol.get("eval_images_per_prompt", 1)),
        rae_state_dir=str(state_dir),
        rae_adapter_lora_init="gaussian",
        rae_adapter_nora_rank=0,
        rae_adapter_init_path=None,
        rae_adapt_micro_batch_size=None,
    )
    if job["kind"] == "reference":
        values.update(rae_adapter_rank=0, rae_adapter_adaln_offsets=False)
    elif job["kind"] == "tara_calibration":
        values.update(
            rae_adapter_rank=int(job["rank"]),
            rae_adapter_alpha=float(job["alpha"]),
            rae_adapter_adaln_offsets=False,
            rae_adapt_grad_checkpoint=True,
        )
    else:
        params = job["params"]
        init = str(params["init"])
        values.update(
            rae_adapter_rank=0 if init == "gates" else int(params["rank"]),
            rae_adapter_alpha=float(params["alpha"]),
            rae_adapter_adaln_offsets=bool(params["adaln_offsets"]) and init != "gates",
            rae_adapt_batch_size=int(params["batch_size"]),
            # Unset in the spec, the base run's memory settings carry over.
            rae_adapt_micro_batch_size=params.get("micro_batch_size", base["evaluation"].get("rae_adapt_micro_batch_size")),
            rae_adapt_micro_batch_call_budget=params.get(
                "micro_batch_call_budget", base["evaluation"].get("rae_adapt_micro_batch_call_budget")
            ),
            rae_gate_lr=float(params["gate_lr"]),
            rae_gate_regularizer=float(params.get("gate_regularizer", values.get("rae_gate_regularizer", 1e-4))),
            # Inner optimizer arms (unset: the base run's recipe, i.e. a fresh
            # AdamW every round and no EMA tracks).
            rae_inner_optimizer=str(params.get("inner_optimizer", values.get("rae_inner_optimizer", "adamw"))),
            rae_carry_optimizer_state=bool(
                params.get("carry_optimizer_state", values.get("rae_carry_optimizer_state", False))
            ),
            rae_ema_sigma_rels=params.get("ema_sigma_rels", values.get("rae_ema_sigma_rels") or ()),
        )
        if init in ("nora", "pissa", "tara"):
            values["rae_adapter_lora_init"] = init
        if init in ("nora", "pissa"):
            values["rae_adapter_nora_rank"] = int(params["nora_rank"])
        if init == "tara":
            # ``tara_init_path`` reuses a factor file from another stage (one
            # init for every genome, as the GA would use it).
            explicit = params.get("tara_init_path")
            calib = str(params.get("tara_init") or "default")
            values["rae_adapter_init_path"] = str(
                _resolve(explicit) if explicit else job_dir.parent / f"calib_{calib}" / "tara_init.safetensors"
            )
    return EvaluationConfig.from_mapping(values)


def _score(evaluator, genome, steps: int, seed_offset: int, state) -> dict[str, Any]:
    from jello.search.evaluator import EvaluationContext

    out: dict[str, Any] = {}
    for split in ("train", "heldout"):
        start = time.perf_counter()
        result = evaluator.evaluate(
            genome,
            EvaluationContext(denoising_steps=int(steps), split=split, seed_offset=int(seed_offset)),
            learned_state=state,
        )
        # The base config's outer scorer: HPSv3 / PickScore runs report their
        # own per-image key, ImageReward runs the historical one.
        metric = next(
            key
            for key in ("hpsv3_per_image", "pickscore_per_image", "image_reward_per_image")
            if key in result.details
        )
        out[split] = {
            "reward": float(result.reward),
            "metric": metric.removesuffix("_per_image"),
            "per_image": [float(x) for x in result.details[metric]],
            "pair_keys": result.details["pair_keys"],
            "block_calls": float(result.compute_proxy),
            "seconds": round(time.perf_counter() - start, 1),
        }
    return out


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(temporary, path)


def _peak_gib() -> float:
    import torch

    return round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0


def run_reference(spec, job, job_dir: Path, basis_dir: Path) -> dict[str, Any]:
    from jello.search.evaluator import DiffusionEvaluator
    from jello.search.evolution import _genome_from_dict

    config = _evaluation_config(spec, job, job_dir, basis_dir)
    evaluator = DiffusionEvaluator(config, output_dir=job_dir / "work")
    genome = _genome_from_dict(job["genome"])
    scores = _score(evaluator, genome, job["steps"], spec["protocol"]["eval_seed_offset"], None)
    return {"checkpoints": {"0": scores}, "peak_gib": _peak_gib()}


def run_calibration(spec, job, job_dir: Path, basis_dir: Path) -> dict[str, Any]:
    """Collect K-FAC statistics on reward-gradient trajectories; write TaRA factors."""

    import torch

    from jello.adapters import lora
    from jello.search.evaluator import DiffusionEvaluator, _differentiable_image_reward
    from jello.genome.representation import LoopGenome
    from jello.search.evolution import _genome_from_dict

    tara = dict(job["tara"])
    config = _evaluation_config(spec, job, job_dir, basis_dir)
    evaluator = DiffusionEvaluator(config, output_dir=job_dir / "work")
    program = str(tara.get("program", "noloop"))
    if program == "genome":
        genome = _genome_from_dict(job["genome"])
    else:
        genome = LoopGenome(num_blocks=int(config.num_blocks), loops=())
    evaluator._ensure_embeddings()
    generator = evaluator._ensure_diffusion()
    evaluator._apply_genome(genome, int(job["steps"]), learned_state=None, trainable=True)
    handle = generator._adapter_handle
    scorer = evaluator._load_scorer()
    embeddings, records = evaluator._embeddings("train")
    conditionings = generator._conditioning_from_embeddings(embeddings, len(records))
    samples = int(tara.get("samples", 32))
    rng = random.Random(int(tara.get("seed", 0)))
    chosen = [rng.randrange(len(records)) for _ in range(samples)]
    seed_base = int(spec["protocol"]["calibration_seed_offset"])
    generator.model.eval()
    start = time.perf_counter()
    rewards = []
    with lora.tara_calibration(handle) as collected:
        for i, index in enumerate(chosen):
            with torch.enable_grad():
                image = generator.generate_image_tensor_batch(conditionings[[index]], [seed_base + i])
                reward = _differentiable_image_reward(scorer, image, [records[index].prompt]).sum()
                (-reward).backward()
            rewards.append(float(reward.detach().cpu()))
            for parameter in handle.parameters():
                parameter.grad = None
            del image, reward
            print(f"[calib] sample {i + 1}/{samples} reward {rewards[-1]:+.3f}", flush=True)
        collect_seconds = time.perf_counter() - start
        tokens = {key: int(value.get("tokens", 0)) for key, value in collected.items()}
        start = time.perf_counter()
        tensors = lora.compute_tara_init(
            handle,
            collected,
            damping=float(tara.get("damping", 1e-2)),
            shrinkage=float(tara.get("shrinkage", 0.0)),
        )
    factor_seconds = time.perf_counter() - start
    target = job_dir / "tara_init.safetensors"
    sha = lora.save_tara_init(
        tensors,
        target,
        {"tara": tara, "steps": job["steps"], "program": program, "prompts": chosen, "rank": job["rank"], "alpha": job["alpha"]},
    )
    norms = {key: float(value.norm()) for key, value in tensors.items() if key.endswith(":B0")}
    return {
        "init_path": str(target),
        "init_sha256": sha,
        "samples": samples,
        "rewards": rewards,
        "tokens_per_layer": tokens,
        "b0_norms": norms,
        "collect_seconds": round(collect_seconds, 1),
        "factor_seconds": round(factor_seconds, 1),
        "peak_gib": _peak_gib(),
    }


def run_adapt(spec, job, job_dir: Path, basis_dir: Path) -> dict[str, Any]:
    import torch

    from jello.search.evaluator import DiffusionEvaluator, EvaluationContext
    from jello.search.evolution import _genome_from_dict

    params = job["params"]
    protocol = spec["protocol"]
    config = _evaluation_config(spec, job, job_dir, basis_dir)
    evaluator = DiffusionEvaluator(config, output_dir=job_dir / "work")
    genome = _genome_from_dict(job["genome"])
    per_round = int(params["steps_per_round"])
    rounds = int(params["total_updates"]) // per_round
    checkpoints = params.get("eval_at") or protocol["eval_at"]
    eval_at = {int(x) for x in checkpoints if int(x) > 0} | {int(params["total_updates"])}
    progress_path = job_dir / "progress.json"
    progress: dict[str, Any] = {"rounds": [], "checkpoints": {}, "state": None}
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
    state = progress["state"]
    optimizer_state = progress.get("optimizer_state")
    keep = {Path(p) for p in progress.get("kept_states", [])}
    for r in range(len(progress["rounds"]), rounds):
        torch.cuda.reset_peak_memory_stats()
        context = EvaluationContext(
            denoising_steps=int(job["steps"]),
            split="train",
            seed_offset=int(protocol["adapt_seed_offset"]) + r * ROUND_SEED_STRIDE,
        )
        start = time.perf_counter()
        result = evaluator.adapt(
            genome,
            context,
            parent_state=state,
            parent_optimizer_state=optimizer_state,
            steps=per_round,
            learning_rate=float(params["learning_rate"]),
            weight_decay=float(params.get("weight_decay", 0.0)),
            grad_clip=float(params.get("grad_clip", 1.0)),
            seed=int(params.get("adapt_seed", 0)) * 1000003 + r,
        )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        previous = state
        state = result["state"]
        previous_optimizer_ref = (optimizer_state or {}).get("optimizer_ref")
        optimizer_state = result.get("optimizer_state")
        meta = result.get("metadata") or {}
        updates = (r + 1) * per_round
        progress["rounds"].append(
            {
                "round": r,
                "updates": updates,
                "seconds": round(seconds, 2),
                "peak_gib": _peak_gib(),
                "losses": result.get("losses"),
                "surrogate_rewards": meta.get("surrogate_rewards"),
                "grad_norms": meta.get("grad_norms"),
                "trainable_parameters": meta.get("trainable_parameters"),
            }
        )
        print(
            f"[adapt] {job['name']} round {r + 1}/{rounds} ({updates} updates): "
            f"{seconds:.1f}s, surrogate {statistics.fmean(meta.get('surrogate_rewards') or [float('nan')]):+.3f}, "
            f"peak {progress['rounds'][-1]['peak_gib']} GiB",
            flush=True,
        )
        if updates in eval_at:
            scores = _score(evaluator, genome, job["steps"], protocol["eval_seed_offset"], state)
            progress["checkpoints"][str(updates)] = scores
            # The learned state at this checkpoint (gates + adapter_ref, whose
            # tensor file is kept below) so a later job can generate with it.
            _write_json(job_dir / f"state_at_{updates}.json", state)
            ref = (state or {}).get("adapter_ref") if isinstance(state, Mapping) else None
            if ref:
                keep.add(Path(ref))
            print(
                f"[eval] {job['name']} @ {updates}: train {scores['train']['reward']:+.4f} "
                f"heldout {scores['heldout']['reward']:+.4f}",
                flush=True,
            )
        # Only checkpointed states are kept on disk; intermediate ones are
        # content-addressed files nobody else references.
        old_ref = (previous or {}).get("adapter_ref") if isinstance(previous, Mapping) else None
        new_ref = (state or {}).get("adapter_ref") if isinstance(state, Mapping) else None
        if old_ref and old_ref != new_ref and Path(old_ref) not in keep:
            Path(old_ref).unlink(missing_ok=True)
        # Optimizer slots are only needed by the next round; EMA snapshots are
        # kept (one per round) for post-hoc EMA reconstruction.
        new_optimizer_ref = (optimizer_state or {}).get("optimizer_ref")
        if previous_optimizer_ref and previous_optimizer_ref != new_optimizer_ref:
            Path(previous_optimizer_ref).unlink(missing_ok=True)
        progress["state"] = state
        progress["optimizer_state"] = optimizer_state
        progress["kept_states"] = sorted(str(p) for p in keep)
        _write_json(progress_path, progress)
    total_seconds = sum(r["seconds"] for r in progress["rounds"])
    return {
        "params": params,
        "rounds": progress["rounds"],
        "checkpoints": progress["checkpoints"],
        "final_state": state,
        "adapt_seconds": round(total_seconds, 1),
        "peak_gib": max((r["peak_gib"] for r in progress["rounds"]), default=0.0),
    }


def run_worker(spec_path: Path, job_path: Path, output_dir: Path, basis_dir: Path) -> None:
    spec = load_spec(spec_path)
    job = json.loads(job_path.read_text(encoding="utf-8"))
    job_dir = job_path.parent
    start = time.perf_counter()
    runner = {"reference": run_reference, "tara_calibration": run_calibration, "adapt": run_adapt}[job["kind"]]
    payload = runner(spec, job, job_dir, basis_dir)
    payload.update(
        {
            "name": job["name"],
            "kind": job["kind"],
            "genome_name": job["genome_name"],
            "steps": job["steps"],
            "wall_seconds": round(time.perf_counter() - start, 1),
        }
    )
    _write_json(job_dir / "result.json", payload)
    print(f"[done] {job['name']} in {payload['wall_seconds']} s", flush=True)


# ---------------------------------------------------------------------------
# Summary


def paired(a: Sequence[float], b: Sequence[float]) -> dict[str, float]:
    diffs = [x - y for x, y in zip(a, b)]
    mean = statistics.fmean(diffs)
    sd = statistics.stdev(diffs) if len(diffs) > 1 else float("nan")
    t = mean / (sd / math.sqrt(len(diffs))) if sd and sd == sd and sd > 0 else float("nan")
    return {"delta": mean, "t": t, "win_rate": sum(d > 0 for d in diffs) / len(diffs)}


def _both(scores: Mapping[str, Any]) -> tuple[list[float], list]:
    values = list(scores["train"]["per_image"]) + list(scores["heldout"]["per_image"])
    keys = list(scores["train"]["pair_keys"]) + list(scores["heldout"]["pair_keys"])
    return values, keys


def summarize(stage_dir: Path, control: str | None) -> list[dict[str, Any]]:
    results = {}
    for path in sorted(stage_dir.glob("*/result.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        results[payload["name"]] = payload
    references = {
        payload["genome_name"]: payload
        for payload in results.values()
        if payload["kind"] == "reference"
    }
    rows: list[dict[str, Any]] = []
    for name, payload in sorted(results.items()):
        if payload["kind"] == "tara_calibration":
            continue
        for updates, scores in sorted(payload.get("checkpoints", {}).items(), key=lambda kv: int(kv[0])):
            values, keys = _both(scores)
            params = payload.get("params") or {}
            row: dict[str, Any] = {
                "job": name,
                "kind": payload["kind"],
                "program": payload["genome_name"],
                "init": params.get("init", "none"),
                "lr": params.get("learning_rate"),
                "batch": params.get("batch_size"),
                "steps_per_round": params.get("steps_per_round"),
                "updates": int(updates),
                "samples": int(updates) * int(params.get("batch_size") or 0),
                "K": payload["steps"],
                "block_calls": scores["train"]["block_calls"],
                "metric": scores["train"].get("metric", "image_reward"),
                "reward_all": statistics.fmean(values),
                "reward_train_prompts": scores["train"]["reward"],
                "reward_heldout_prompts": scores["heldout"]["reward"],
                "adapt_seconds_to_here": round(
                    sum(r["seconds"] for r in payload.get("rounds", []) if r["updates"] <= int(updates)), 1
                ),
                "peak_gib": payload.get("peak_gib"),
            }
            base = references.get(payload["genome_name"])
            if base is not None:
                ref_values, ref_keys = _both(base["checkpoints"]["0"])
                if ref_keys == keys:
                    row.update({f"vs_noadapt_{k}": v for k, v in paired(values, ref_values).items()})
                    ho = paired(scores["heldout"]["per_image"], base["checkpoints"]["0"]["heldout"]["per_image"])
                    row.update({f"heldout_vs_noadapt_{k}": v for k, v in ho.items()})
            ctrl = results.get(control) if control else None
            if ctrl is not None and name != control and str(updates) in ctrl.get("checkpoints", {}):
                c_values, c_keys = _both(ctrl["checkpoints"][str(updates)])
                if c_keys == keys:
                    row.update({f"vs_control_{k}": v for k, v in paired(values, c_values).items()})
            rows.append(row)
    return rows


def write_summary(stage_dir: Path, rows: list[dict[str, Any]], control: str | None) -> None:
    _write_json(stage_dir / "summary.json", rows)
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        fields.extend(k for k in row if k not in fields)
    with open(stage_dir / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    def fmt(value: Any, spec: str = "+.3f") -> str:
        return "" if value is None or (isinstance(value, float) and value != value) else format(value, spec)

    lines = [
        f"control: `{control}`",
        "",
        "| job | upd | reward (all) | held-out prompts | vs noadapt (t, win) | vs control (t, win) | adapt s |",
        "|-|-|-|-|-|-|-|",
    ]
    for row in sorted(rows, key=lambda r: (r["kind"] != "reference", r["job"], r["updates"])):
        lines.append(
            f"| {row['job']} | {row['updates']} | {fmt(row['reward_all'])} | {fmt(row['reward_heldout_prompts'])} | "
            f"{fmt(row.get('vs_noadapt_delta'))} ({fmt(row.get('vs_noadapt_t'), '.1f')}, {fmt(row.get('vs_noadapt_win_rate'), '.2f')}) | "
            f"{fmt(row.get('vs_control_delta'))} ({fmt(row.get('vs_control_t'), '.1f')}, {fmt(row.get('vs_control_win_rate'), '.2f')}) | "
            f"{fmt(row['adapt_seconds_to_here'], '.0f')} |"
        )
    (stage_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    adapt = [r for r in rows if r["kind"] == "adapt"]
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in adapt:
        groups.setdefault(row["job"], []).append(row)
    reference_rows = {r["program"]: r for r in rows if r["kind"] == "reference" and r["updates"] == 0}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    for ax, key, title in (
        (axes[0], "reward_all", "all 100 prompts (fresh seeds)"),
        (axes[1], "reward_heldout_prompts", "20 held-out prompts"),
    ):
        for name, series in sorted(groups.items()):
            series = sorted(series, key=lambda r: r["updates"])
            ref = reference_rows.get(series[0]["program"])
            xs = [0] + [r["updates"] for r in series]
            ys = ([ref[key]] if ref else [float("nan")]) + [r[key] for r in series]
            ax.plot(xs, ys, marker="o", ms=3, lw=1.2, label=name)
        ax.set_xlabel("cumulative inner updates")
        ax.set_ylabel(rows[0].get("metric") or "reward")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(stage_dir / "learning_curves.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Scheduler


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--basis-dir", type=Path, default=None, help="shared NoRA/PiSSA SVD cache (default <out>/nora_basis)")
    parser.add_argument("--devices", nargs="+", default=["0"])
    parser.add_argument(
        "--devices-from-config",
        action="store_true",
        help="use the base config's evaluation.devices (cuda:N -> N) instead of --devices; one job runs per device",
    )
    parser.add_argument("--only", nargs="*", default=None, help="run only these job names")
    parser.add_argument("--warm-first", action="store_true", help="run the first job alone to warm model caches")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--worker-job", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    spec_path = args.spec.resolve()
    output_dir = args.output_dir.resolve()
    basis_dir = (args.basis_dir or output_dir / "nora_basis").resolve()
    basis_dir.mkdir(parents=True, exist_ok=True)
    if args.worker_job is not None:
        run_worker(spec_path, args.worker_job.resolve(), output_dir, basis_dir)
        return 0

    spec = load_spec(spec_path)
    stage_dir = output_dir / args.stage
    control = spec["stages"][args.stage].get("control")
    if args.summarize:
        rows = summarize(stage_dir, control)
        write_summary(stage_dir, rows, control)
        print(f"wrote {stage_dir / 'summary.md'} ({len(rows)} rows)")
        return 0

    if args.devices_from_config:

        listed = load_yaml(_resolve(spec["base_config"])).get("evaluation", {}).get("devices")
        if is_auto_devices(listed):
            listed = visible_cuda_devices()
        args.devices = [str(d).split(":")[-1] for d in listed or ["cuda:0"]]
    jobs = build_jobs(spec, args.stage)
    if args.only:
        wanted = set(args.only)
        jobs = [job for job in jobs if job["name"] in wanted]
    calls = max((float(job.get("calls", 0.0)) for job in jobs), default=0.0)
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / "spec.snapshot.yaml").write_text(spec_path.read_text(encoding="utf-8"), encoding="utf-8")
    for job in jobs:
        job_dir = stage_dir / job["name"]
        job_dir.mkdir(parents=True, exist_ok=True)
        _write_json(job_dir / "job.json", job)
    # Most expensive first so the GPUs finish together; calibrations lead
    # because TaRA arms wait on them.  --warm-first puts noadapt alone first.
    order = sorted(jobs, key=lambda j: -job_cost(j, calls))
    if args.warm_first:
        order.sort(key=lambda j: j["name"] != "noadapt")
    print(f"stage {args.stage}: {len(jobs)} jobs on {len(args.devices)} GPU(s)", flush=True)
    for job in order:
        print(f"  {job['name']:32s} {job['kind']:16s} deps={job.get('depends', [])}", flush=True)
    if args.plan_only:
        return 0

    def done(name: str) -> bool:
        return (stage_dir / name / "result.json").exists()

    failed: set[str] = set()
    pending = [job for job in order if not done(job["name"])]
    running: dict[str, tuple[dict[str, Any], subprocess.Popen]] = {}
    warm_pending = bool(args.warm_first and pending)
    while pending or running:
        for device, (job, process) in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            del running[device]
            if code != 0 or not done(job["name"]):
                failed.add(job["name"])
                print(f"[sched] {job['name']} FAILED (exit {code}); see {stage_dir / job['name'] / 'worker.log'}", flush=True)
            else:
                print(f"[sched] {job['name']} done", flush=True)
            warm_pending = False
        for job in list(pending):
            if any(dep in failed for dep in job.get("depends", [])):
                pending.remove(job)
                failed.add(job["name"])
                print(f"[sched] {job['name']} skipped: dependency failed", flush=True)
        free = [d for d in args.devices if d not in running]
        if warm_pending and running:
            free = []
        for device in free:
            ready = next(
                (j for j in pending if all(done(dep) for dep in j.get("depends", []))),
                None,
            )
            if ready is None:
                break
            pending.remove(ready)
            job_dir = stage_dir / ready["name"]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(device), "PYTHONPATH": str(REPO_ROOT)}
            log = open(job_dir / "worker.log", "a", encoding="utf-8")
            command = [
                sys.executable, str(Path(__file__).resolve()),
                "--spec", str(spec_path), "--stage", args.stage,
                "--output-dir", str(output_dir), "--basis-dir", str(basis_dir),
                "--worker-job", str(job_dir / "job.json"),
            ]
            running[device] = (ready, subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT)))
            print(f"[sched] {ready['name']} -> GPU {device}", flush=True)
            if warm_pending:
                break
        time.sleep(5)
    rows = summarize(stage_dir, control)
    write_summary(stage_dir, rows, control)
    print(f"stage {args.stage} finished; {len(failed)} failed: {sorted(failed)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
