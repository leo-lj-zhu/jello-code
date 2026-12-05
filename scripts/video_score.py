#!/usr/bin/env python3
"""Score generated videos with VBench (16 dimensions) and aggregate official scores.

Run with the *VBench* venv's python (kept separate from the project venv: it pins
transformers 4.33.2 / numpy<2 / detectron2) and the pinned checkout on PYTHONPATH::

    export VBENCH_CACHE_DIR=./vbench/cache PYTHONPATH=./vbench/VBench \
           TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
    ./vbench/venv/bin/python scripts/video_score.py launch \
        --videos-root <gen out> --results-dir <gen out>/vbench --gpus 6,7
    ./vbench/venv/bin/python scripts/video_score.py aggregate \
        --results-dir <gen out>/vbench

``launch`` starts one detached worker per GPU (PID files in ``<results>/pids``); jobs are
(arm, dimension) pairs, run through ``vbench.VBench.evaluate(mode="vbench_standard")`` on
``<videos-root>/<arm>/videos`` and skipped when ``<results>/<arm>/<dim>_eval_results.json``
exists.  A dimension none of whose prompts has a video (a tiny smoke subset) is recorded
as skipped instead of crashing VBench.  ``aggregate`` reads those files and applies
VBench's own ``scripts/constant.py`` (min/max normalisation, dimension weights, quality
weight 4 : semantic weight 1); with all 16 dimensions present this equals
``scripts/cal_final_score.py``; with fewer it averages over the dimensions present and
flags the row ``partial``.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

DIMENSIONS = [
    "subject_consistency", "background_consistency", "temporal_flickering", "motion_smoothness",
    "dynamic_degree", "aesthetic_quality", "imaging_quality", "object_class", "multiple_objects",
    "human_action", "color", "spatial_relationship", "scene", "appearance_style", "temporal_style",
    "overall_consistency",
]
DEFAULT_VBENCH_DIR = "./vbench/VBench"


def list_arms(videos_root: Path, only: str | None) -> list[str]:
    arms = sorted(p.name for p in videos_root.iterdir() if (p / "videos").is_dir())
    if only:
        wanted = [a for a in only.split(",") if a]
        arms = [a for a in arms if a in wanted]
    return arms


def videos_per_dimension(vbench_dir: Path, videos_dir: Path) -> dict[str, int]:
    """Number of present videos (index 0..4) for each dimension's prompts."""

    info = json.loads((vbench_dir / "vbench" / "VBench_full_info.json").read_text())
    names = {p.name for p in videos_dir.glob("*.mp4") if ".tmp." not in p.name}
    counts = {d: 0 for d in DIMENSIONS}
    for entry in info:
        present = sum(f"{entry['prompt_en']}-{i}.mp4" in names for i in range(5))
        for dim in entry["dimension"]:
            if dim in counts:
                counts[dim] += present
    return counts


def jobs(args: argparse.Namespace) -> list[tuple[str, str]]:
    root = Path(args.videos_root)
    dims = [d for d in (args.dims.split(",") if args.dims else DIMENSIONS)]
    # dimension-major so every GPU sees a mix of heavy (GRiT, tag2text) and light dimensions
    return [(arm, dim) for dim in dims for arm in list_arms(root, args.arms)]


def result_path(results: Path, arm: str, dim: str) -> Path:
    return results / arm / f"{dim}_eval_results.json"


def run_worker(args: argparse.Namespace) -> int:
    import torch
    from vbench import VBench

    root, results = Path(args.videos_root), Path(args.results_dir)
    vbench_dir = Path(args.vbench_dir)
    mine = [job for pos, job in enumerate(jobs(args)) if pos % args.num_shards == args.shard]
    device = torch.device("cuda")
    failures = 0
    for arm, dim in mine:
        target = result_path(results, arm, dim)
        if target.exists():
            continue
        videos_dir = root / arm / "videos"
        count = videos_per_dimension(vbench_dir, videos_dir)[dim]
        target.parent.mkdir(parents=True, exist_ok=True)
        if count == 0:
            target.with_suffix(".skipped").write_text("no videos for this dimension's prompts")
            print(f"[{arm}/{dim}] skipped: no videos", flush=True)
            continue
        t0 = time.time()
        try:
            runner = VBench(device, str(vbench_dir / "vbench" / "VBench_full_info.json"), str(results / arm))
            runner.evaluate(
                videos_path=str(videos_dir), name=dim, dimension_list=[dim], local=True,
                read_frame=False, mode="vbench_standard",
            )
            # VBench wrote <results>/<arm>/<dim>_eval_results.json
            if not target.exists():
                raise RuntimeError("VBench produced no result file")
            print(f"[{arm}/{dim}] done in {time.time() - t0:.0f}s ({count} videos)", flush=True)
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"[{arm}/{dim}] FAILED: {exc!r}", flush=True)
            import traceback

            traceback.print_exc()
    print(f"EVAL_WORKER_DONE shard={args.shard} failures={failures}", flush=True)
    return 1 if failures else 0


def run_launch(args: argparse.Namespace) -> int:
    results = Path(args.results_dir)
    (results / "pids").mkdir(parents=True, exist_ok=True)
    (results / "logs").mkdir(parents=True, exist_ok=True)
    gpus = [g for g in str(args.gpus).split(",") if g]
    for shard, gpu in enumerate(gpus):
        cmd = [sys.executable, str(Path(__file__).resolve()), "worker", "--videos-root", str(args.videos_root),
               "--results-dir", str(results), "--shard", str(shard), "--num-shards", str(len(gpus)),
               "--vbench-dir", str(args.vbench_dir)]
        for flag in ("arms", "dims"):
            if getattr(args, flag, None):
                cmd += [f"--{flag}", getattr(args, flag)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
        env.setdefault("VBENCH_CACHE_DIR", "./vbench/cache")
        env["PYTHONPATH"] = f"{args.vbench_dir}{os.pathsep}{env.get('PYTHONPATH', '')}"
        log = open(results / "logs" / f"eval{shard}.log", "a")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        (results / "pids" / f"eval{shard}.pid").write_text(str(proc.pid))
        print(f"eval worker {shard} on GPU {gpu}: pid {proc.pid}")
    return 0


def run_stop(args: argparse.Namespace) -> int:
    for pid_file in sorted((Path(args.results_dir) / "pids").glob("eval*.pid")):
        try:
            os.killpg(os.getpgid(int(pid_file.read_text())), signal.SIGTERM)
        except (ProcessLookupError, ValueError, PermissionError) as exc:
            print(f"{pid_file.name}: {exc}")
    return 0


# ---------------------------------------------------------------------------
# aggregation (VBench scripts/constant.py)
# ---------------------------------------------------------------------------


def load_constants(vbench_dir: Path):
    sys.path.insert(0, str(Path(vbench_dir) / "scripts"))
    import constant  # type: ignore

    return constant


def aggregate_arm(arm_dir: Path, constant) -> dict:
    raw: dict[str, float] = {}
    for dim in DIMENSIONS:
        path = result_path(arm_dir.parent, arm_dir.name, dim)
        if path.exists():
            raw[dim.replace("_", " ")] = float(json.loads(path.read_text())[dim][0])
    normalized = {}
    for key in constant.TASK_INFO:
        if key in raw:
            lo, hi = constant.NORMALIZE_DIC[key]["Min"], constant.NORMALIZE_DIC[key]["Max"]
            normalized[key] = (raw[key] - lo) / (hi - lo) * constant.DIM_WEIGHT[key]

    def group(keys):
        present = [k for k in keys if k in normalized]
        if not present:
            return None
        return sum(normalized[k] for k in present) / sum(constant.DIM_WEIGHT[k] for k in present)

    quality, semantic = group(constant.QUALITY_LIST), group(constant.SEMANTIC_LIST)
    total = None
    if quality is not None and semantic is not None:
        total = (quality * constant.QUALITY_WEIGHT + semantic * constant.SEMANTIC_WEIGHT) / (
            constant.QUALITY_WEIGHT + constant.SEMANTIC_WEIGHT
        )
    return {
        "arm": arm_dir.name, "dimensions": raw, "num_dimensions": len(raw),
        "partial": len(raw) < len(constant.TASK_INFO),
        "quality_score": quality, "semantic_score": semantic, "total_score": total,
    }


def run_aggregate(args: argparse.Namespace) -> int:
    results = Path(args.results_dir)
    constant = load_constants(Path(args.vbench_dir))
    rows = [aggregate_arm(p, constant) for p in sorted(results.iterdir()) if p.is_dir() and p.name not in ("pids", "logs")]
    rows = [r for r in rows if r["num_dimensions"]]
    (results / "summary.json").write_text(json.dumps(rows, indent=2))
    header = ["arm", "total", "quality", "semantic"] + [d.replace("_", " ") for d in DIMENSIONS]
    lines = ["\t".join(header)]
    fmt = lambda v: "-" if v is None else f"{v:.4f}"  # noqa: E731
    for r in rows:
        lines.append("\t".join(
            [r["arm"] + (" (partial)" if r["partial"] else ""), fmt(r["total_score"]), fmt(r["quality_score"]),
             fmt(r["semantic_score"])] + [fmt(r["dimensions"].get(d.replace("_", " "))) for d in DIMENSIONS]
        ))
    (results / "summary.tsv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("launch", "worker", "aggregate", "stop"):
        p = sub.add_parser(name)
        p.add_argument("--results-dir", type=Path, required=True)
        p.add_argument("--vbench-dir", default=DEFAULT_VBENCH_DIR)
        if name in ("launch", "worker"):
            p.add_argument("--videos-root", type=Path, required=True)
            p.add_argument("--arms")
            p.add_argument("--dims")
        if name == "launch":
            p.add_argument("--gpus", required=True)
        if name == "worker":
            p.add_argument("--shard", type=int, required=True)
            p.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()
    return {"launch": run_launch, "worker": run_worker, "aggregate": run_aggregate, "stop": run_stop}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
