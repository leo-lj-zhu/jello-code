#!/usr/bin/env python3
"""Generate VBench videos for the PixelUMM T2V arms (resumable, sharded over GPUs).

Reads an arms YAML (``configs/video/pixelumm.yaml``) and the
prompt manifest from ``scripts/video_prepare_prompts.py``.  For every arm and every
prompt it writes ``<out>/<arm>/videos/<original prompt>-<k>.mp4`` -- VBench's
``$prompt-$index.mp4`` convention, with the *original* prompt as the file name and the
GPT-enhanced prompt as the model input.  A video that already exists is skipped, writes
go through a temp file + rename, so a killed run resumes exactly.

DEVIATION from VBench: ``videos_per_prompt`` defaults to 1 (the official protocol
samples 5 per prompt, 25 for temporal_flickering); VBench scores whatever indices
0..4 exist and warns about the missing ones.  The seed of (prompt index i, sample k) is
``seed_base + 1000 * i + k``, identical for every arm, so arms are paired on the
initial noise.

Launch (detached; one worker per listed GPU, PID files under ``<out>/pids``)::

    python scripts/video_generate.py launch --config <arms.yaml> --out <dir> --gpus 6,7
    python scripts/video_generate.py status --config <arms.yaml> --out <dir>
    python scripts/video_generate.py stop --out <dir>

Arms without adapters run in a generator that never installed any (NoRA residualises
the base weights, so the untrained arms must not share a process-state with adapted
ones); a worker therefore handles the plain arms first, frees the model and reloads it
with adapters for the adapted arms.  Each video appends a JSON line (seconds, peak
VRAM, model calls) to ``<out>/timing/<arm>.shard<i>.jsonl``.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def load_config(path: Path) -> dict[str, Any]:
    from jello.config import load_yaml

    return load_yaml(path)


def load_prompts(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    manifest = json.loads(Path(cfg["prompts_manifest"]).read_text())
    return manifest["prompts"]


def smoke_subset(prompts: list[dict[str, Any]], n: int) -> list[int]:
    """``n`` prompt indices that greedily cover the most VBench dimensions."""

    covered: set[str] = set()
    chosen: list[int] = []
    for _ in range(n):
        best = max(
            (p for p in prompts if p["index"] not in chosen),
            key=lambda p: (len(set(p["dimensions"]) - covered), -p["index"]),
        )
        chosen.append(best["index"])
        covered |= set(best["dimensions"])
    return sorted(chosen)


def select_indices(cfg: dict[str, Any], prompts: list[dict[str, Any]], args: argparse.Namespace) -> list[int]:
    if getattr(args, "indices", None):
        return sorted({int(i) for i in str(args.indices).split(",") if i})
    if getattr(args, "smoke", None):
        return smoke_subset(prompts, int(args.smoke))
    if getattr(args, "limit", None):
        return [p["index"] for p in prompts[: int(args.limit)]]
    return [p["index"] for p in prompts]


def video_name(prompt: dict[str, Any], k: int) -> str:
    return f"{prompt['original']}-{k}.mp4"


def video_seed(cfg: dict[str, Any], prompt: dict[str, Any], k: int) -> int:
    return int(cfg["seed_base"]) + 1000 * int(prompt["index"]) + int(k)


def arm_names(cfg: dict[str, Any], only: str | None = None) -> list[str]:
    names = list(cfg["arms"])
    if only:
        wanted = [a for a in only.split(",") if a]
        unknown = set(wanted) - set(names)
        if unknown:
            raise SystemExit(f"unknown arms {sorted(unknown)}; have {names}")
        names = [a for a in names if a in wanted]
    return names


# ---------------------------------------------------------------------------
# worker
# ---------------------------------------------------------------------------


def build_generator(cfg: dict[str, Any], adapters: bool) -> Any:
    from jello.models import pixelumm as pu
    model = cfg["model"]
    video = cfg["video"]
    values: dict[str, Any] = dict(
        device="cuda", dtype="bf16", transformer_weights=model["checkpoint"],
        pixelumm_code_path=model["code_path"], pixelumm_llm_path=model["llm_path"],
        guidance_scale=float(video["cfg"]), pixelumm_timestep_shift=float(video["shift"]),
        pixelumm_split_cfg=bool(video.get("split_cfg", False)),
        denoising_steps=int(video.get("default_steps", 25)),
    )
    if adapters:
        ga = json.loads(Path(cfg["adapters"]["config"]).read_text())["evaluation"]
        values.update({k: v for k, v in ga.items() if k.startswith("rae_adapter_")})
        values["rae_state_dir"] = cfg["adapters"].get("state_dir") or ga["rae_state_dir"]
        values["rae_gate_lr"] = ga.get("rae_gate_lr")
    return pu.PixelUMMImageGenerator(SimpleNamespace(**values))


def install_arm(generator: Any, spec: dict[str, Any]) -> tuple[int, Any]:
    """Install the arm's schedule/state; returns ``(num_steps, learned_state)``."""

    from jello.models import pixelumm as pu
    from jello.genome.representation import LoopGenome

    state = json.loads(Path(spec["state"]).read_text()) if spec.get("state") else None
    if spec.get("schedule"):
        encoded = json.loads(Path(spec["schedule"]).read_text())
        steps = int(encoded.get("num_inference_steps", encoded.get("num_steps")))
        schedule = pu.compile_schedule(
            encoded, steps, num_blocks=pu.DEFAULT_NUM_BLOCKS,
            loop_damping=encoded.get("loop_damping", "block"),
        )
    else:
        steps = int(spec["steps"])
        schedule = pu.compile_schedule(LoopGenome(num_blocks=pu.DEFAULT_NUM_BLOCKS), steps)
    generator.set_loop_schedule(schedule, learned_state=state)
    return steps, schedule


def run_worker(args: argparse.Namespace) -> int:
    import torch

    from jello.models import pixelumm_video as pv
    cfg = load_config(args.config)
    prompts = load_prompts(cfg)
    indices = select_indices(cfg, prompts, args)
    mine = [i for pos, i in enumerate(indices) if pos % args.num_shards == args.shard]
    out = Path(args.out)
    video = cfg["video"]
    negative = pv.read_negative_prompt(path=video.get("negative_prompt_file"), code_path=cfg["model"]["code_path"])
    per_prompt = int(cfg.get("videos_per_prompt", 1))
    names = arm_names(cfg, args.arms)
    (out / "timing").mkdir(parents=True, exist_ok=True)
    failures = 0
    device = torch.device("cuda")
    for adapted in (False, True):
        group = [a for a in names if bool(cfg["arms"][a].get("adapters", False)) == adapted]
        if not group:
            continue
        pending_any = any(
            not (out / arm / "videos" / video_name(prompts[i], k)).exists()
            for arm in group for i in mine for k in range(per_prompt)
        )
        if not pending_any:
            continue
        generator = build_generator(cfg, adapters=adapted)
        for arm in group:
            spec = cfg["arms"][arm]
            todo = [
                (prompts[i], k) for i in mine for k in range(per_prompt)
                if not (out / arm / "videos" / video_name(prompts[i], k)).exists()
            ]
            if not todo:
                continue
            steps, schedule = install_arm(generator, spec)
            sampler = spec["sampler"]
            videos_dir = out / arm / "videos"
            videos_dir.mkdir(parents=True, exist_ok=True)
            log = out / "timing" / f"{arm}.shard{args.shard}.jsonl"
            print(f"[{arm}] {len(todo)} videos, K={steps}, sampler={sampler}, "
                  f"block calls={schedule.total_block_calls}", flush=True)
            for prompt, k in todo:
                target = videos_dir / video_name(prompt, k)
                try:
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    t0 = time.time()
                    embeddings = generator.encode_video_prompts(
                        [prompt["enhanced"]], negative_prompt=negative
                    )
                    frames = generator.generate_videos(
                        embeddings, seeds=[video_seed(cfg, prompt, k)], frames=int(video["frames"]),
                        height=int(video["height"]), width=int(video["width"]), fps=float(video["fps"]),
                        sampler=sampler, num_steps=steps,
                    )[0]
                    torch.cuda.synchronize(device)
                    t_gen = time.time() - t0
                    generator.clear_prompt_cache()
                    temp = target.with_name(target.stem + ".tmp.mp4")
                    pv.save_mp4(frames, temp, fps=float(video["fps"]))
                    temp.replace(target)
                    row = {
                        "arm": arm, "prompt_index": prompt["index"], "k": k, "steps": steps,
                        "sampler": sampler, "block_calls": schedule.total_block_calls,
                        "gen_seconds": round(t_gen, 3), "total_seconds": round(time.time() - t0, 3),
                        "peak_vram_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
                        "seed": video_seed(cfg, prompt, k), "shard": args.shard,
                    }
                    with log.open("a") as handle:
                        handle.write(json.dumps(row) + "\n")
                    print(json.dumps(row), flush=True)
                except Exception as exc:  # noqa: BLE001 - keep the shard going, report at the end
                    failures += 1
                    print(f"FAILED {arm} prompt {prompt['index']}: {exc!r}", flush=True)
                    with (out / "failures.jsonl").open("a") as handle:
                        handle.write(json.dumps({"arm": arm, "prompt_index": prompt["index"], "error": repr(exc)}) + "\n")
                    generator.clear_prompt_cache()
        del generator
        gc.collect()
        torch.cuda.empty_cache()
    print(f"WORKER_DONE shard={args.shard} failures={failures}", flush=True)
    return 1 if failures else 0


# ---------------------------------------------------------------------------
# launcher / status
# ---------------------------------------------------------------------------


def run_launch(args: argparse.Namespace) -> int:
    gpus = [g for g in str(args.gpus).split(",") if g != ""]
    out = Path(args.out)
    (out / "pids").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    for shard, gpu in enumerate(gpus):
        pid_file = out / "pids" / f"worker{shard}.pid"
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text()), 0)
                print(f"worker {shard} already running (pid {pid_file.read_text().strip()})")
                continue
            except (ProcessLookupError, ValueError):
                pass
        cmd = [sys.executable, str(Path(__file__).resolve()), "worker", "--config", str(args.config),
               "--out", str(out), "--shard", str(shard), "--num-shards", str(len(gpus))]
        for flag in ("smoke", "limit", "arms", "indices"):
            value = getattr(args, flag, None)
            if value:
                cmd += [f"--{flag}", str(value)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONPATH=str(REPO_ROOT))
        log = open(out / "logs" / f"worker{shard}.log", "a")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=REPO_ROOT,
                                start_new_session=True)
        pid_file.write_text(str(proc.pid))
        print(f"worker {shard} on GPU {gpu}: pid {proc.pid}, log {out / 'logs' / f'worker{shard}.log'}")
    return 0


def run_stop(args: argparse.Namespace) -> int:
    for pid_file in sorted((Path(args.out) / "pids").glob("worker*.pid")):
        try:
            pid = int(pid_file.read_text())
            os.killpg(os.getpgid(pid), signal.SIGTERM)
            print(f"sent SIGTERM to worker group {pid}")
        except (ProcessLookupError, ValueError, PermissionError) as exc:
            print(f"{pid_file.name}: {exc}")
    return 0


def run_status(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    prompts = load_prompts(cfg)
    indices = select_indices(cfg, prompts, args)
    per_prompt = int(cfg.get("videos_per_prompt", 1))
    out = Path(args.out)
    total = len(indices) * per_prompt
    for arm in arm_names(cfg, args.arms):
        done = sum(
            (out / arm / "videos" / video_name(prompts[i], k)).exists()
            for i in indices for k in range(per_prompt)
        )
        rows = [json.loads(line) for f in (out / "timing").glob(f"{arm}.shard*.jsonl") for line in f.open()]
        mean = sum(r["gen_seconds"] for r in rows) / len(rows) if rows else float("nan")
        print(f"{arm:14s} {done:5d}/{total}  mean gen {mean:7.1f}s")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("launch", "worker", "status", "stop"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, required=True)
        if name != "stop":
            p.add_argument("--config", type=Path, required=True)
            p.add_argument("--smoke", type=int, help="N dimension-covering prompts instead of all")
            p.add_argument("--limit", type=int, help="first N prompts")
            p.add_argument("--indices", help="explicit comma-separated prompt indices")
            p.add_argument("--arms", help="comma-separated arm subset")
        if name == "launch":
            p.add_argument("--gpus", required=True, help="comma-separated physical GPU ids, e.g. 6,7")
        if name == "worker":
            p.add_argument("--shard", type=int, required=True)
            p.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()
    return {"launch": run_launch, "worker": run_worker, "status": run_status, "stop": run_stop}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
