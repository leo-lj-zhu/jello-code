#!/usr/bin/env python3
"""Best-of-N / PSP / GLASS+FKS on GenEval, GenEval 2, DPG-Bench, IR-100 and HPDv3 (family-generic).

Families (``comparison.model_name`` of the config): PixelUMM, Scale-RAE 2.4B /
9.8B, RAEv2 SigLIP2-B and MiniT2I B/16, each on its native stepwise sampler
(``jello/tts/native_samplers.py``). The default uses the frozen,
adapter-free checkpoint; ``--jello-arm NAME=SCHEDULE[:STATE][:lg=G]`` composes
each method with an exported JELLO schedule, gates and adapter weights.
``check_protocol`` refuses a config that departs from the
table's sampler protocol (Scale-RAE: upstream schedule + call_index, CFG 1.0,
"Generate an image of {prompt}", 224 px, fp32 diffusion; RAEv2: CFG off, 256 px).

One process per GPU (``CUDA_VISIBLE_DEVICES``), records sharded by prompt
index, resumable: a record is done when its PNG (written via ``.part`` +
rename) and its ``records/<key>.json`` both exist.  After generation:

* ``geneval`` / ``geneval2`` / ``dpg`` repack into exactly the layouts
  ``eval_compositional.py`` produces
  (``<out>/<bench>/<arm>/geneval/<prompt:05d>/samples`` and
  ``<out>/<bench>/<arm>/dpg_bench/<stem>.png`` 2x2 grids,
  ``<out>/geneval2/<arm>/images/<prompt:04d>_<j>.png`` for ``eval_geneval2.py``) and write the same
  ``run_official_evaluators.sh``;
* ``ir100`` / ``hpdv3``: each worker frees its generator and scores its own
  images with ImageReward, HPSv3 (isolated runtime via ``--hpsv3-python``)
  and PickScore into ``scores/<key>.json``; finalize writes ``scores.csv``.

Seeds: record ``(p, j)`` has the compositional runner's no-loop seed
``start_seed + (p*n + j)*seed_step`` (IR-100: ``7654321 + p``; HPDv3 part
``FILE:OFFSET``: ``OFFSET + line index``, e.g. Scale-RAE shard s at
``7654321 + 5000 s``, RAEv2 slice s at ``7654321 + 750 s``); its candidate
``c`` uses ``seed + c*CANDIDATE_SEED_STRIDE``, so candidate 0 is the no-loop
image.  Block calls are per image and per CFG branch (model rows x num_blocks;
Scale-RAE rows are executed calls, K-1 for K flow points).

    python scripts/baseline_tts.py \\
        --config configs/baselines/tts/pixelumm.yaml \\
        --method bon --benchmark geneval --budget main \\
        --output-dir ./runs/pixelumm_tts --devices 0 1 2 3 4 5 6 7
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

METHODS = ("bon", "psp", "glass_fks")
BENCHMARKS = ("geneval", "geneval2", "dpg", "ir100", "hpdv3")
POSTHOC_BENCHMARKS = ("ir100", "hpdv3")
FAMILIES = ("pixelumm", "scale_rae_dit2_4b", "scale_rae_dit9_8b", "raev2_siglip2_b", "minit2i_b16")
FAMILY_BLOCKS = {
    "pixelumm": 36, "scale_rae_dit2_4b": 32, "scale_rae_dit9_8b": 32, "raev2_siglip2_b": 30, "minit2i_b16": 17,
}
#: Families whose table rows run CFG; their block calls count one CFG branch.
CFG_FAMILIES = ("pixelumm", "minit2i_b16")
SCALE_RAE_TEMPLATE = "Generate an image of {prompt}"
NATIVE_SAMPLER = {
    "pixelumm": "DPM-Solver++(2M), shift 3, CFG 3.5, K calls",
    "scale_rae_dit2_4b": "upstream schedule (K of 50 used points), call_index, Euler transport, K-1 calls, CFG off",
    "scale_rae_dit9_8b": "upstream schedule (K of 50 used points), call_index, Euler transport, K-1 calls, CFG off",
    "raev2_siglip2_b": "shifted Euler (shift sqrt 48), K calls, CFG off",
    "minit2i_b16": "Euler 0->1 (x-prediction), CFG 2.5 inside cfg_interval, K calls",
}
MF_SAMPLER = "MiniT2I-B/16-MF: 4 Mean Flow steps t 1->0, omega 12 inside [0.2, 0.8] as a model input, 1 call per step"
IR100_SEED_OFFSET = 7654321
#: Distributed-launch variables PixelUMM's loader (and HPSv3) would inherit.
DIST_ENV_VARS = (
    "MASTER_ADDR",
    "MASTER_PORT",
    "RANK",
    "WORLD_SIZE",
    "LOCAL_RANK",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
    "NODE_RANK",
)


@dataclass(frozen=True)
class BenchRecord:
    key: int
    prompt_index: int
    image_index: int
    prompt: str
    seed: int
    images_per_prompt: int
    prompt_seed: int

    def to_search(self):
        from jello.tts.bridges import SearchRecord

        return SearchRecord(self.key, self.prompt, self.seed)


# -- configuration -----------------------------------------------------------


def load_config(path: Path) -> dict[str, Any]:
    from jello.config import load_yaml

    values = load_yaml(path)
    if not isinstance(values, Mapping) or "tts" not in values:
        raise ValueError(f"{path} needs a tts: section with budgets")
    return dict(values)


def load_run_config(args: argparse.Namespace) -> dict[str, Any]:
    """Optionally compose an exported JELLO arm with the existing TTS budgets."""
    values = load_config(Path(args.config))
    if not getattr(args, "jello_arm", None):
        return values
    from scripts.eval_frontier import parse_extra_arm
    from jello.tts.runner import default_psp_schedule

    arm = parse_extra_arm(args.jello_arm)
    comparison = values["comparison"]
    comparison.update(scaling_backbone="jello", loop_genome=arm["genome"], learned_state=arm["learned_state"])
    if "loop_guidance" in arm:
        comparison.setdefault("runtime", {})["loop_guidance"] = arm["loop_guidance"]
    calls = arm["steps"] - int(config_family(values).startswith("scale_rae"))
    comparison["denoising_steps"] = calls
    # The budget retains its particle multiplier. Its trajectories now execute
    # the exported JELLO horizon; never truncate/retime the learned gate keys.
    for methods in values["tts"]["budgets"].values():
        for method, settings in methods.items():
            settings["num_steps"] = calls
            if method == "psp" and settings.get("jello_schedule"):
                # Opt-in explicit schedule for horizons the exact 2N -> N -> N/2 split cannot fit (e.g. T=3); it
                # spends its own compute, recorded as target_multiplier instead of claiming Best-of-N's.
                explicit = settings["jello_schedule"]
                if int(explicit["total_steps"]) != calls:
                    raise ValueError(f"psp jello_schedule is for {explicit['total_steps']} steps, the JELLO arm runs {calls}")
                counts = [int(explicit["initial_candidates"]), *map(int, explicit["keep_counts"])]
                bounds = [0, *map(int, explicit["prune_steps"]), calls]
                settings.update(initial_candidates=counts[0], prune_steps=list(explicit["prune_steps"]),
                                keep_counts=list(explicit["keep_counts"]),
                                target_multiplier=sum(c * (b - a) for c, a, b in zip(counts, bounds, bounds[1:])) / calls)
            elif method == "psp" and calls == 3 and int(settings["num_candidates"]) >= 2:
                particles = int(settings["num_candidates"])
                settings.update(initial_candidates=2 * particles, prune_steps=[1, 2],
                                keep_counts=[particles, particles // 2], target_multiplier=3.5 * particles / calls)
            elif method == "psp":
                schedule = default_psp_schedule(calls, bon_samples=int(settings["num_candidates"]))
                settings.update(initial_candidates=schedule.initial_candidates,
                                prune_steps=list(schedule.prune_steps), keep_counts=list(schedule.keep_counts))
            elif method in ("glass", "fks", "glass_fks"):
                k = min(calls, int(settings["num_transitions"]))
                settings["num_transitions"] = k
                settings["boundary_steps"] = [round(i * calls / k) for i in range(1, k)]
    values["tts"]["jello_source"] = arm["source"]
    values["tts"]["jello_slug"] = arm["slug"]
    selected = values["tts"]["budgets"][args.budget]
    if "glass_fks" in selected:
        comparison["transition"] = dict(selected["glass_fks"])
    if "psp" in selected:
        comparison["psp"] = {**selected["psp"],
                             "target_multiplier": selected["psp"].get("target_multiplier", selected["psp"]["num_candidates"])}
        comparison["psp"].pop("jello_schedule", None)
    return values


def comparison_config(values):
    from jello.tts.runner import ComparisonConfig

    return ComparisonConfig.from_mapping({k: v for k, v in values.items() if k != "tts"})


def expected_block_calls(values, method, settings):
    from jello.tts.sampling_backbone import block_calls

    return block_calls(comparison_config(values), method, settings)


def run_plan(args, values):
    import hashlib

    settings = method_settings(values, args.method, args.budget)
    config = comparison_config(values)
    records = [(r.key, r.prompt, r.seed) for r in expand_records(args)]
    return {"family": config_family(values), "method": args.method, "budget": args.budget,
            "benchmark": args.benchmark, "num_images": len(records),
            "records_sha256": hashlib.sha256(json.dumps(records).encode()).hexdigest(),
            "settings": settings, "scaling_backbone": config.scaling_backbone,
            "model_rows_per_image": expected_model_rows(args.method, settings),
            "block_calls_per_image": expected_block_calls(values, args.method, settings),
            "verifier_calls_per_image": expected_verifier_calls(args.method, settings),
            "comparison": config.to_dict(), "jello_source": values["tts"].get("jello_source")}


def ensure_run_identity(args, values):
    """Do not resume one learned JELLO arm using another arm's cached PNGs."""
    if values["comparison"].get("scaling_backbone", "dense") != "jello":
        return
    path = arm_dir(args) / "tts_plan.json"
    plan = run_plan(args, values)
    # JSON normalizes tuples and lists before comparing a saved plan.
    plan = json.loads(json.dumps(plan))
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError(f"{path}: JELLO config/state changed; use a new output directory")
    else:
        if (path.parent / "records").exists():
            raise ValueError(f"{path.parent}: existing records have no JELLO identity; use a new output directory")
        _write_json_atomic(path, plan)


def config_family(values: Mapping[str, Any]) -> str:
    from jello.genome.topology import canonical_model_id

    family = canonical_model_id(values["comparison"]["model_name"])
    if family not in FAMILIES:
        raise ValueError(f"no native TTS sampler for {family!r}")
    return family


def num_blocks(values: Mapping[str, Any]) -> int:
    family = config_family(values)
    blocks = int(values["comparison"].get("runtime", {}).get("num_blocks", FAMILY_BLOCKS[family]))
    if blocks != FAMILY_BLOCKS[family]:
        raise ValueError(f"{family} has {FAMILY_BLOCKS[family]} blocks, config says {blocks}")
    return blocks


def check_protocol(values: Mapping[str, Any]) -> str:
    """The table rows' sampler protocol, per family; returns the family."""

    family = config_family(values)
    comparison = values["comparison"]
    runtime = dict(comparison.get("runtime") or {})
    num_blocks(values)
    problems = []
    jello = comparison.get("scaling_backbone", "dense") == "jello"
    if jello:
        from jello.tts.sampling_backbone import sampling_runtime

        sampling_runtime(comparison_config(values))
    if not jello and any(str(key).startswith("rae_adapter") for key in runtime):
        problems.append("baselines run the frozen checkpoint: no rae_adapter_* keys")
    if not jello and comparison.get("loop_genome"):
        problems.append("baselines run the dense backbone: loop_genome must be null")
    if family.startswith("scale_rae"):
        want = {
            "rae_sampler_schedule": "upstream",
            "rae_step_dispatch": "call_index",
            "rae_prompt_template": SCALE_RAE_TEMPLATE,
            "dtype": "float32",
            "rae_diffusion_fp32": True,
        }
        problems += [f"runtime.{k} must be {v!r}" for k, v in want.items() if runtime.get(k) != v]
        if float(runtime.get("guidance_scale", 1.0)) != 1.0:
            problems.append("Scale-RAE rows run CFG off (guidance_scale 1.0)")
        if (comparison.get("height"), comparison.get("width")) != (224, 224):
            problems.append("Scale-RAE runs at 224 px")
    elif family == "raev2_siglip2_b":
        if float(runtime.get("guidance_scale", 1.0)) != 1.0:
            problems.append("RAEv2 rows run CFG off (guidance_scale 1.0)")
        if (comparison.get("height"), comparison.get("width")) != (256, 256):
            problems.append("RAEv2 runs at 256 px")
    elif family == "minit2i_b16" and runtime.get("minit2i_variant") == "mf":
        # MiniT2I-B/16-MF (upstream eval_distill_config_b16): 4 Mean Flow steps, omega 12
        # inside [0.2, 0.8] as a model input, float32 (verified against JAX, minit2i_mf_parity).
        want = {"minit2i_attention": "sdpa", "dtype": "float32", "guidance_scale": 12.0}
        problems += [f"runtime.{k} must be {v!r}" for k, v in want.items() if runtime.get(k) != v]
        steps = {int(m["num_steps"]) for b in values.get("tts", {}).get("budgets", {}).values() for m in b.values()}
        # A JELLO arm runs its own evolved horizon (load_run_config retimes every budget to it).
        horizon = int(comparison.get("denoising_steps", 0)) if jello else 4
        if int(comparison.get("denoising_steps", 0)) != horizon or steps - {horizon}:
            problems.append(f"MiniT2I-B/16-MF samples {horizon} steps (comparison and every budget)")
        if (comparison.get("height"), comparison.get("width")) != (512, 512):
            problems.append("MiniT2I runs at 512 px")
    elif family == "minit2i_b16":
        # The JELLO rows' sampler: the run's sdpa attention, bf16, CFG 2.5, 512 px.
        want = {"minit2i_attention": "sdpa", "dtype": "bfloat16", "guidance_scale": 2.5}
        problems += [f"runtime.{k} must be {v!r}" for k, v in want.items() if runtime.get(k) != v]
        if (comparison.get("height"), comparison.get("width")) != (512, 512):
            problems.append("MiniT2I runs at 512 px")
    if problems:
        raise ValueError(f"{family} TTS config departs from the table protocol: " + "; ".join(problems))
    return family


def method_settings(values: Mapping[str, Any], method: str, budget: str) -> dict[str, Any]:
    budgets = values["tts"]["budgets"]
    if budget not in budgets or method not in budgets[budget]:
        raise ValueError(f"budget {budget!r} has no {method!r} settings")
    return dict(budgets[budget][method])


def psp_schedule(settings: Mapping[str, Any]):
    from jello.tts.runner import PruningSchedule, default_psp_schedule

    steps = int(settings["num_steps"])
    if "prune_steps" in settings:
        return PruningSchedule(
            total_steps=steps,
            initial_candidates=int(settings["initial_candidates"]),
            prune_steps=tuple(int(v) for v in settings["prune_steps"]),
            keep_counts=tuple(int(v) for v in settings["keep_counts"]),
            target_multiplier=float(settings.get("target_multiplier", settings["num_candidates"])),
        )
    return default_psp_schedule(steps, bon_samples=int(settings["num_candidates"]))


def transition_config(settings: Mapping[str, Any]):
    from jello.tts.fks import TransitionConfig

    values = dict(settings)
    if values.get("boundary_steps") is not None:
        values["boundary_steps"] = tuple(int(v) for v in values["boundary_steps"])
    return TransitionConfig(**values)


def expected_model_rows(method: str, settings: Mapping[str, Any]) -> int:
    """Model rows per image and CFG branch, from the settings alone."""

    if method == "bon":
        return int(settings["num_candidates"]) * int(settings["num_steps"])
    if method == "psp":
        return int(psp_schedule(settings).compute_evaluations)
    config = transition_config(settings)
    previews = 0 if config.reuse_preview else config.num_particles * (config.num_transitions - 1)
    return config.num_particles * config.num_steps + previews


def expected_verifier_calls(method: str, settings: Mapping[str, Any]) -> int:
    if method == "bon":
        return int(settings["num_candidates"])
    if method == "psp":
        schedule = psp_schedule(settings)
        return schedule.initial_candidates + sum(schedule.keep_counts)
    config = transition_config(settings)
    return config.num_particles * config.num_transitions


def pool_size(method: str, settings: Mapping[str, Any]) -> int:
    if method == "bon":
        return int(settings["num_candidates"])
    if method == "psp":
        return int(psp_schedule(settings).initial_candidates)
    return int(settings["num_particles"])


def arm_slug(method: str, budget: str) -> str:
    return f"{method}_{budget}"


# -- records -----------------------------------------------------------------


def _load_prompts(path: Path) -> list[str]:
    prompts = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    prompts = [prompt for prompt in prompts if prompt]
    if not prompts:
        raise ValueError(f"no prompts found in {path}")
    return prompts


def benchmark_spec(args: argparse.Namespace):
    from scripts.eval_compositional import BenchmarkSpec

    if args.benchmark == "geneval":
        return BenchmarkSpec("geneval", Path(args.geneval_prompts), Path(args.geneval_metadata), 4)
    if args.benchmark == "geneval2":
        return BenchmarkSpec("geneval2", Path(args.geneval2_prompts), Path(args.geneval2_data),
                             int(args.geneval2_images_per_prompt))
    if args.benchmark == "dpg":
        n = int(getattr(args, "dpg_images_per_prompt", 4))
        if n not in (1, 4):
            raise ValueError("DPG-Bench packs 1 image or a 2x2 grid per prompt")
        return BenchmarkSpec("dpg", Path(args.dpg_prompts), Path(args.dpg_mapping), n)
    return None


def hpdv3_parts(args: argparse.Namespace) -> list[tuple[Path, int]]:
    parts = []
    for spec in args.hpdv3_part or ():
        path, sep, offset = str(spec).rpartition(":")
        if not sep or not path:
            raise ValueError(f"--hpdv3-part wants FILE:SEED_OFFSET, got {spec!r}")
        parts.append((Path(path), int(offset)))
    if not parts:
        raise ValueError("--benchmark hpdv3 needs at least one --hpdv3-part FILE:SEED_OFFSET")
    return parts


def expand_records(args: argparse.Namespace) -> list[BenchRecord]:
    if args.benchmark == "hpdv3":
        records = []
        for path, offset in hpdv3_parts(args):
            for local, prompt in enumerate(_load_prompts(path)):
                key = len(records)
                records.append(BenchRecord(key, key, 0, prompt, offset + local, 1, offset + local))
        return records
    if args.benchmark == "ir100":
        prompts = _load_prompts(Path(args.ir_prompts))[: int(args.ir_num_prompts)]
        if getattr(args, "ir_seeds", None):  # explicit per-row seeds (one per prompt line) override the offset
            seeds = [int(s) for s in Path(args.ir_seeds).read_text().split()]
            if len(seeds) != len(prompts):
                raise ValueError(f"--ir-seeds has {len(seeds)} seeds for {len(prompts)} prompts")
            return [BenchRecord(p, p, 0, prompt, s, 1, s) for p, (prompt, s) in enumerate(zip(prompts, seeds))]
        return [
            BenchRecord(p, p, 0, prompt, int(args.ir_seed_offset) + p, 1, int(args.ir_seed_offset) + p)
            for p, prompt in enumerate(prompts)
        ]
    spec = benchmark_spec(args)
    prompts = _load_prompts(spec.prompts_path)
    if not args.skip_benchmark_validation:
        from scripts.eval_compositional import _validate_benchmark_inputs

        _validate_benchmark_inputs(spec, prompts)
    n, start, step = spec.images_per_prompt, int(args.start_seed), int(args.seed_step)
    return [
        BenchRecord(
            key=p * n + j,
            prompt_index=p,
            image_index=j,
            prompt=prompt,
            seed=start + (p * n + j) * step,
            images_per_prompt=n,
            prompt_seed=start + p * n * step,
        )
        for p, prompt in enumerate(prompts)
        for j in range(n)
    ]


def check_seed_pools(records: Sequence[BenchRecord], pool_size: int) -> None:
    from jello.tts.bridges import candidate_seed_pool

    seen: set[int] = set()
    for record in records:
        for seed in candidate_seed_pool(record.seed, pool_size):
            if seed in seen:
                raise ValueError(f"candidate seed {seed} is shared by two records")
            seen.add(seed)


def shard(records: Sequence[BenchRecord], index: int, count: int) -> list[BenchRecord]:
    """Whole prompts per worker, so a prompt's images share conditioning."""

    return [record for record in records if record.prompt_index % count == index]


def arm_dir(args: argparse.Namespace) -> Path:
    cached = getattr(args, "_tts_arm_dir", None)
    if cached is not None:
        return cached
    slug = arm_slug(args.method, args.budget)
    if getattr(args, "jello_arm", None):
        from scripts.eval_frontier import parse_extra_arm

        slug = "jello_" + parse_extra_arm(args.jello_arm)["slug"] + "_" + slug
    elif load_config(Path(args.config))["comparison"].get("scaling_backbone") == "jello":
        slug = "jello_" + slug
    path = Path(args.output_dir) / args.benchmark / slug
    args._tts_arm_dir = path
    return path


def image_path(arm: Path, record: BenchRecord) -> Path:
    from scripts.eval_compositional import _image_path

    return _image_path(arm / "flat", record.prompt_index, record.prompt_seed, record.image_index)


def meta_path(arm: Path, record: BenchRecord) -> Path:
    return arm / "records" / f"{record.key:05d}.json"


def record_done(arm: Path, record: BenchRecord) -> bool:
    from scripts.eval_compositional import _valid_png

    return meta_path(arm, record).is_file() and _valid_png(image_path(arm, record))


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(payload, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def save_result(arm: Path, record: BenchRecord, result: Mapping[str, Any], extra: Mapping[str, Any]) -> None:
    from scripts.eval_compositional import _save_png

    _save_png(result["_image"], image_path(arm, record))
    payload = {key: value for key, value in result.items() if key != "_image"}
    payload.update(
        prompt_index=record.prompt_index,
        image_index=record.image_index,
        image=str(image_path(arm, record).relative_to(arm)),
        **extra,
    )
    _write_json_atomic(meta_path(arm, record), payload)


# -- generation ----------------------------------------------------------------


def run_method(adapter: Any, method: str, settings: Mapping[str, Any], records: Sequence[Any]):
    if method == "bon":
        return adapter.seed_search(
            records, num_steps=int(settings["num_steps"]), initial=int(settings["num_candidates"])
        )
    if method == "psp":
        schedule = psp_schedule(settings)
        return adapter.seed_search(
            records,
            num_steps=schedule.total_steps,
            initial=schedule.initial_candidates,
            prune_after=schedule.prune_steps,
            keep=schedule.keep_counts,
        )
    return adapter.transition_search(records, transition_config(settings), method="glass_fks")


def build_adapter(values: Mapping[str, Any]):
    from jello.tts.runner import ComparisonConfig
    from jello.tts.bridges import GeneratorTransitionAdapter

    check_protocol(values)
    config = ComparisonConfig.from_mapping({k: v for k, v in values.items() if k != "tts"})
    return GeneratorTransitionAdapter(config)


def worker(args: argparse.Namespace, *, adapter: Any = None) -> int:
    values = load_run_config(args)
    ensure_run_identity(args, values)
    settings = method_settings(values, args.method, args.budget)
    records = shard(expand_records(args), int(args.worker_index), int(args.worker_count))
    arm = arm_dir(args)
    pending = [record for record in records if not record_done(arm, record)]
    print(
        f"[worker {args.worker_index}/{args.worker_count}] {args.benchmark} {arm.name}: "
        f"{len(pending)}/{len(records)} records pending",
        flush=True,
    )
    if not pending:
        return 0
    adapter = adapter or build_adapter(values)
    expected_blocks = expected_block_calls(values, args.method, settings)
    expected_rows = expected_model_rows(args.method, settings)
    expected_verifier = expected_verifier_calls(args.method, settings)
    extra = {"method": args.method, "budget": args.budget, "benchmark": args.benchmark,
             "scaling_backbone": values["comparison"].get("scaling_backbone", "dense")}
    chunk = max(1, int(args.chunk_records))
    for start in range(0, len(pending), chunk):
        group = pending[start : start + chunk]
        began = time.perf_counter()
        results = run_method(adapter, args.method, settings, [r.to_search() for r in group])
        elapsed = time.perf_counter() - began
        for record, result in zip(group, results, strict=True):
            if result["key"] != record.key:
                raise RuntimeError(f"result order mismatch at record {record.key}")
            if result["model_rows_per_image"] != expected_rows:
                raise RuntimeError(
                    f"record {record.key} ran {result['model_rows_per_image']} rows, "
                    f"expected {expected_rows}"
                )
            if result["verifier_calls_per_image"] != expected_verifier:
                raise RuntimeError(
                    f"record {record.key} made {result['verifier_calls_per_image']} verifier "
                    f"calls, expected {expected_verifier}"
                )
            if result["block_calls_per_image"] != expected_blocks:
                raise RuntimeError(
                    f"record {record.key} ran {result['block_calls_per_image']} block calls, "
                    f"expected {expected_blocks}"
                )
            save_result(arm, record, result, {**extra, "chunk_seconds_per_image": elapsed / len(group)})
        release = getattr(adapter, "release_prompts", None)
        if callable(release):
            release(sorted({r.prompt for r in group}))
        print(
            f"[worker {args.worker_index}] {start + len(group)}/{len(pending)} "
            f"({elapsed / len(group):.2f} s/image)",
            flush=True,
        )
    return 0


def worker_posthoc(args: argparse.Namespace, *, scorers: Mapping[str, Any] | None = None) -> int:
    """Score this worker's finished images (IR-100 / HPDv3) on its own GPU, generator freed."""

    if not posthoc_enabled(args):
        return 0
    records = shard(expand_records(args), int(args.worker_index), int(args.worker_count))
    arm = arm_dir(args)
    missing = [r for r in records if record_done(arm, r) and not scores_done(arm, r, args)]
    if missing:
        print(f"[worker {args.worker_index}] post-hoc scoring {len(missing)} images", flush=True)
        score_records(args, arm, missing, scorers)
    return 0


def worker_command(args: argparse.Namespace, index: int, count: int) -> list[str]:
    command = [sys.executable, "-u", str(Path(__file__).resolve())]
    for name, value in sorted(vars(args).items()):
        if name.startswith("_") or name in {"devices", "worker_index", "worker_count", "pack_only", "posthoc_worker"} or value is None:
            continue
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            if value:
                command.append(flag)
            continue
        if isinstance(value, (list, tuple)):  # append-style options: one flag per item
            for item in value:
                command.extend([flag, str(item)])
            continue
        command.extend([flag, str(value)])
    command.extend(["--worker-index", str(index), "--worker-count", str(count)])
    return command


def worker_env(device: str) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key not in DIST_ENV_VARS}
    env["CUDA_VISIBLE_DEVICES"] = str(device)
    return env


def launch(args: argparse.Namespace) -> None:
    devices = [str(device) for device in args.devices]
    logs = arm_dir(args) / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def run_device(index: int, device: str) -> int:
        # Generation, then post-hoc scoring, as two processes in turn on this GPU: the generator's
        # process has exited (all of its CUDA memory released) before HPSv3 + IR + PickScore load.
        command = worker_command(args, index, len(devices))
        stages = [command] + ([command + ["--posthoc-worker"]] if posthoc_enabled(args) else [])
        with (logs / f"worker_{index}.log").open("a", encoding="utf-8") as log:
            for stage in stages:
                code = subprocess.run(stage, env=worker_env(device), stdout=log, stderr=subprocess.STDOUT,
                                      cwd=str(REPO_ROOT)).returncode
                if code != 0:
                    return code
        return 0

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        codes = list(pool.map(run_device, range(len(devices)), devices))
    failures = [f"worker {index} exited {code} (see {logs}/worker_{index}.log)"
                for index, code in enumerate(codes) if code != 0]
    if failures:
        raise RuntimeError("; ".join(failures))


# -- finalisation ----------------------------------------------------------------


def evaluator_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        geneval_root=args.geneval_root,
        geneval_model_path=args.geneval_model_path,
        geneval_python=args.geneval_python,
        dpg_bench_root=args.dpg_bench_root,
        resolution=int(args.dpg_resolution),
    )


def pack(args: argparse.Namespace, records: Sequence[BenchRecord]) -> dict[str, Any]:
    from scripts.eval_compositional import (
        evaluator_commands,
        pack_dpg,
        pack_geneval,
        pack_geneval2,
        write_evaluator_script,
    )

    arm = arm_dir(args)
    missing = [record.key for record in records if not record_done(arm, record)]
    if missing:
        raise RuntimeError(f"{len(missing)} records incomplete, e.g. {missing[:5]}")
    spec = benchmark_spec(args)
    packer = {"geneval": pack_geneval, "geneval2": pack_geneval2, "dpg": pack_dpg}[spec.name]
    packed = packer(spec, arm)
    root = Path(args.output_dir) / args.benchmark
    commands = evaluator_commands([spec], [SimpleNamespace(slug=arm.name)], root.parent, evaluator_args(args))
    script = write_evaluator_script(commands, arm)
    return {"packed": str(packed), "evaluator_script": str(script)}


def posthoc_enabled(args: argparse.Namespace) -> bool:
    return args.benchmark in POSTHOC_BENCHMARKS and not args.no_posthoc


def posthoc_names(args: argparse.Namespace) -> list[str]:
    names = ["imagereward"]
    if not args.no_pickscore:
        names.append("pickscore")
    if not args.no_hpsv3:
        names.append("hpsv3")
    return names


def score_path(arm: Path, record: BenchRecord) -> Path:
    return arm / "scores" / f"{record.key:05d}.json"


def scores_done(arm: Path, record: BenchRecord, args: argparse.Namespace) -> bool:
    path = score_path(arm, record)
    if not path.is_file():
        return False
    return set(posthoc_names(args)) <= set(json.loads(path.read_text(encoding="utf-8")))


def score_records(
    args: argparse.Namespace, arm: Path, records: Sequence[BenchRecord], scorers: Mapping[str, Any] | None = None
) -> None:
    """IR / PickScore / HPSv3 of the saved PNGs -> ``scores/<key>.json`` (one file per image)."""

    if not records:
        return
    pairs = [(record.prompt, str(image_path(arm, record))) for record in records]
    scorers = dict(scorers) if scorers is not None else load_posthoc_scorers(args)
    columns: dict[str, list[float]] = {}
    try:
        for name, scorer in scorers.items():
            values = [float(value) for value in scorer.score_many(pairs)]
            if len(values) != len(pairs):
                raise RuntimeError(f"{name} returned {len(values)} scores for {len(pairs)} images")
            columns[name] = values
    finally:
        for scorer in scorers.values():
            close = getattr(scorer, "close", None)
            if callable(close):
                close()
    for index, record in enumerate(records):
        _write_json_atomic(score_path(arm, record), {name: values[index] for name, values in columns.items()})


def score_posthoc(
    args: argparse.Namespace, records: Sequence[BenchRecord], scorers: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Score whatever the workers left unscored, then write ``scores.csv`` and the means."""

    arm = arm_dir(args)
    missing = [record.key for record in records if not record_done(arm, record)]
    if missing:
        raise RuntimeError(f"{len(missing)} records incomplete, e.g. {missing[:5]}")
    unscored = [record for record in records if not scores_done(arm, record, args)]
    if unscored or scorers is not None:
        score_records(args, arm, unscored, scorers)
    rows = []
    columns: dict[str, list[float]] = {}
    for record in records:
        meta = json.loads(meta_path(arm, record).read_text(encoding="utf-8"))
        values = json.loads(score_path(arm, record).read_text(encoding="utf-8"))
        for name, value in values.items():
            columns.setdefault(name, []).append(float(value))
        rows.append(
            {
                "key": record.key,
                "prompt_index": record.prompt_index,
                "prompt": record.prompt,
                "seed": record.seed,
                "winner_seed": meta["winner_seed"],
                "winner_index": meta["winner_index"],
                "block_calls": meta["block_calls_per_image"],
                "verifier_calls": meta["verifier_calls_per_image"],
                "verifier_reward": meta["final_reward"],
                **values,
                "image": meta["image"],
            }
        )
    if any(len(values) != len(rows) for values in columns.values()):
        raise RuntimeError("post-hoc scores are not complete for every image")
    path = arm / "scores.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    means = {name: sum(values) / len(values) for name, values in columns.items()}
    return {"scores_csv": str(path), "means": means, "num_images": len(rows)}


def score_ir100(args: argparse.Namespace, records: Sequence[BenchRecord], scorers: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return score_posthoc(args, records, scorers)


def load_posthoc_scorers(args: argparse.Namespace) -> dict[str, Any]:
    device = args.score_device
    scorers: dict[str, Any] = {}
    from jello.rewards.imagereward_compat import load_image_reward
    from jello.rewards.imagereward_batched import BatchedImageReward

    scorers["imagereward"] = BatchedImageReward(
        load_image_reward().load("ImageReward-v1.0", device=device), batch_size=64
    )
    if not args.no_pickscore:
        from jello.rewards.pickscore import BatchedPickScore

        scorers["pickscore"] = BatchedPickScore(device=device, batch_size=32)
    if not args.no_hpsv3:
        from jello.rewards.hpsv3_reward import BatchedHPSv3, SubprocessHPSv3

        settings = {"device": device, "batch_size": 1}
        # SubprocessHPSv3 strips MASTER_*/RANK from the child's environment.
        scorers["hpsv3"] = (
            SubprocessHPSv3(args.hpsv3_python, **settings)
            if args.hpsv3_python
            else BatchedHPSv3(**settings)
        )
    return scorers


def summarize(args: argparse.Namespace, records: Sequence[BenchRecord]) -> dict[str, Any]:
    arm = arm_dir(args)
    metas = [json.loads(meta_path(arm, record).read_text(encoding="utf-8")) for record in records]
    block_calls = sorted({meta["block_calls_per_image"] for meta in metas})
    verifier = sorted({meta["verifier_calls_per_image"] for meta in metas})
    winners = [meta["winner_index"] for meta in metas]
    return {
        "num_images": len(metas),
        "block_calls_per_image": block_calls,
        "verifier_calls_per_image": verifier,
        "mean_verifier_reward": sum(meta["final_reward"] for meta in metas) / len(metas),
        "winner_is_candidate0": sum(1 for w in winners if w == 0) / len(winners),
    }


def finalize(args: argparse.Namespace) -> dict[str, Any]:
    values = load_run_config(args)
    ensure_run_identity(args, values)
    settings = method_settings(values, args.method, args.budget)
    records = expand_records(args)
    arm = arm_dir(args)
    rows = expected_model_rows(args.method, settings)
    family = config_family(values)
    blocks = num_blocks(values)
    expected_blocks = expected_block_calls(values, args.method, settings)
    if args.benchmark == "ir100":
        seeds = f"ir100: {args.ir_seed_offset}+prompt_index"
    elif args.benchmark == "hpdv3":
        seeds = "hpdv3: part offset + line index (" + ", ".join(args.hpdv3_part) + ")"
    else:
        n = benchmark_spec(args).images_per_prompt
        seeds = f"{args.start_seed}+(prompt_index*{n}+image_index)*{args.seed_step}"
    manifest: dict[str, Any] = {
        "status": "complete",
        "family": family,
        "benchmark": args.benchmark,
        "method": args.method,
        "budget": args.budget,
        "settings": settings,
        "model_rows_per_image": rows,
        "block_calls_per_image": expected_blocks,
        "expected_block_calls_per_image": expected_blocks,
        "scaling_backbone": values["comparison"].get("scaling_backbone", "dense"),
        "loop_genome": values["comparison"].get("loop_genome"),
        "learned_state": values["comparison"].get("learned_state"),
        "jello_source": values["tts"].get("jello_source"),
        "num_blocks": blocks,
        "expected_images": len(records),
        "sampler": (MF_SAMPLER if values["comparison"].get("runtime", {}).get("minit2i_variant") == "mf"
                    else NATIVE_SAMPLER[family]),
        "block_calls_unit": (
            "block traversals per image (all particles), one CFG branch"
            if family in CFG_FAMILIES
            else "block traversals per image (all particles), CFG off"
        ),
        "reference_block_calls": values["tts"].get("reference_block_calls"),
        "verifier": values["comparison"].get("reward_name"),
        "verifier_calls_per_image": expected_verifier_calls(args.method, settings),
        "seed_convention": seeds + "; candidate c: seed + c*CANDIDATE_SEED_STRIDE",
        "config": str(Path(args.config).resolve()),
    }
    manifest["summary"] = summarize(args, records)
    if manifest["summary"]["block_calls_per_image"] != [expected_blocks]:
        raise RuntimeError(f"records ran {manifest['summary']['block_calls_per_image']} block calls, "
                           f"expected {expected_blocks}")
    if manifest["summary"]["num_images"] != len(records):
        raise RuntimeError("record count differs from the benchmark")
    if args.benchmark in POSTHOC_BENCHMARKS:
        if posthoc_enabled(args):
            manifest["posthoc"] = score_posthoc(args, records)
            if args.benchmark == "ir100":
                manifest["ir100"] = manifest["posthoc"]
    else:
        manifest.update(pack(args, records))
    _write_json_atomic(arm / "tts_manifest.json", manifest)
    return manifest


# -- CLI ------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--jello-arm", metavar="NAME=SCHEDULE[:STATE][:lg=G]",
                        help="run every candidate through this exported JELLO schedule/state; retains the budget's particle counts")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--budget", default="main")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--devices", nargs="+", default=None, help="GPU ids; one worker each")
    parser.add_argument("--worker-index", type=int, default=None)
    parser.add_argument("--worker-count", type=int, default=None)
    parser.add_argument("--chunk-records", type=int, default=64)
    parser.add_argument("--pack-only", action="store_true", help="skip generation, only finalize")
    parser.add_argument("--plan-only", action="store_true", help="validate and save sampler/JELLO cost plan without loading weights")
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--seed-step", type=int, default=1)
    parser.add_argument("--geneval-prompts", default=str(REPO_ROOT / "prompts/geneval_prompts.txt"))
    parser.add_argument("--geneval-metadata", default=str(REPO_ROOT / "prompts/geneval_prompts.jsonl"))
    parser.add_argument("--geneval2-prompts", default=str(REPO_ROOT / "prompts/geneval2_prompts.txt"))
    parser.add_argument("--geneval2-data", default=str(REPO_ROOT / "prompts/geneval2_data.jsonl"),
                        help="official geneval2_data.jsonl (prompt order and VQA questions)")
    parser.add_argument("--geneval2-images-per-prompt", type=int, default=1)
    parser.add_argument("--dpg-prompts", default=str(REPO_ROOT / "prompts/dpg_bench_prompts.txt"))
    parser.add_argument("--dpg-mapping", default=str(REPO_ROOT / "prompts/dpg_bench_prompts_map.json"))
    parser.add_argument("--skip-benchmark-validation", action="store_true")
    parser.add_argument("--ir-prompts", default=str(REPO_ROOT / "prompts/ImageRewardPrompts.txt"))
    parser.add_argument("--ir-num-prompts", type=int, default=100)
    parser.add_argument("--ir-seed-offset", type=int, default=IR100_SEED_OFFSET)
    parser.add_argument("--ir-seeds", default=None, help="file of per-row seeds for ir100 (overrides the offset)")
    parser.add_argument("--hpsv3-python", default=None, help="isolated HPSv3 venv python")
    parser.add_argument("--no-hpsv3", action="store_true")
    parser.add_argument("--no-pickscore", action="store_true")
    parser.add_argument("--score-device", default="cuda")
    parser.add_argument("--geneval-root", default=None)
    parser.add_argument("--geneval-model-path", default=None)
    parser.add_argument("--geneval-python", default=sys.executable)
    parser.add_argument("--dpg-bench-root", default=None)
    parser.add_argument("--dpg-resolution", type=int, default=256, help="per-image size in the DPG 2x2 grid")
    parser.add_argument("--dpg-images-per-prompt", type=int, default=4, choices=(1, 4),
                        help="4 = official 2x2 grid; 1 = one image per prompt (cheaper, noisier)")
    parser.add_argument("--hpdv3-part", action="append", default=None, metavar="FILE:SEED_OFFSET",
                        help="HPDv3 prompt file and the seed of its first line (repeatable, in order)")
    parser.add_argument("--no-posthoc", action="store_true", help="skip IR/PickScore/HPSv3 of ir100/hpdv3 images")
    parser.add_argument("--posthoc-worker", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    values = load_run_config(args)
    settings = method_settings(values, args.method, args.budget)
    records = expand_records(args)
    check_seed_pools(records, pool_size(args.method, settings))
    check_protocol(values)
    if args.plan_only:
        plan = run_plan(args, values)
        ensure_run_identity(args, values)
        path = arm_dir(args) / "tts_plan.json"
        _write_json_atomic(path, plan)
        print(json.dumps(plan, indent=2))
        return 0
    ensure_run_identity(args, values)
    if args.worker_index is not None:
        if args.posthoc_worker:
            return worker_posthoc(args)
        worker(args)  # post-hoc scoring runs as a separate process after this one exits (launch)
        return 0
    if not args.pack_only:
        if not args.devices:
            raise SystemExit("--devices is required to generate")
        launch(args)
    manifest = finalize(args)
    print(json.dumps({k: manifest[k] for k in ("benchmark", "method", "budget", "block_calls_per_image", "summary")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
