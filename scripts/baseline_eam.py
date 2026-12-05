#!/usr/bin/env python3
"""No-loop EAM baseline on any shared-EAM family: data-parallel EAM on one fixed sampler.

The search's shared step without the GA: every optimizer step's ``--batch`` fresh on-policy rollouts
of a fixed no-loop K genome are split into ``--shard``-sample jobs on the worker pool
(``DiffusionEvaluator.shared_gradient``, anchor on), averaged, clipped and applied by
``shared_backbone.SharedTrainer`` -- the RAEv2 no-loop EAM baseline's recipe (batch 512, lr 1e-4,
weight decay 1e-4, clip 1).  Every ``--eval-every`` steps the backbone is saved as
``state_at_<step>.json`` and scored on the held-out prompts (seed offset 1000) at each ``--eval-k``.
Stops after ``--hours`` of wall time; resumable from ``progress.json``.

    python scripts/baseline_eam.py --config <yaml> --out runs/eam \\
        --k 21 --eval-k 21 35 --hours 21.3
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from jello.config import load_yaml  # noqa: E402

from jello.search.evaluator import EvaluationConfig  # noqa: E402
from jello.search.parallel import MultiGPUEvaluator  # noqa: E402
from jello.genome.representation import LoopGenome, TimeSpecificLoopGenome  # noqa: E402
from jello.search.evolution import EvaluationContext  # noqa: E402
from jello.search.shared_backbone import SharedTrainer, backbone_state  # noqa: E402


def no_loop(blocks: int, k: int) -> TimeSpecificLoopGenome:
    return TimeSpecificLoopGenome([LoopGenome(blocks, ())] * k, num_steps=k, num_blocks=blocks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--k", type=int, default=21)
    parser.add_argument("--eval-k", type=int, nargs="+", default=[21, 35])
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--shard", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--hours", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--basis", type=Path, default=None)
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()

    invoked = time.monotonic()
    out = args.out
    (out / "learned_states").mkdir(parents=True, exist_ok=True)
    if args.basis is not None and not (out / "learned_states" / "nora_basis").exists():
        # The reference run's NoRA basis: bit-identical adapter init.
        (out / "learned_states" / "nora_basis").symlink_to(args.basis.resolve())
    raw = load_yaml(args.config)["evaluation"]
    raw.update(rae_state_dir=str(out / "learned_states"), rae_fitness_latent_dir=None)
    config = EvaluationConfig.from_mapping(raw)
    per_device = int(raw.get("workers_per_device") or 1)
    devices = [d for d in (config.devices or [config.device]) for _ in range(per_device)]
    pool = MultiGPUEvaluator(config, devices, output_dir=out, allow_shared_devices=per_device > 1)
    blocks = int(raw["num_blocks"])
    genome = no_loop(blocks, args.k)
    train = EvaluationContext(denoising_steps=args.k, split="train")
    progress_path = out / "progress.json"
    log_path = out / "log.jsonl"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {
        "step": 0, "seconds": 0.0, "state": None, "optimizer_path": None, "checkpoints": {},
    }
    state = progress["state"] or backbone_state(pool.adapt(genome, train, steps=0)["state"])
    trainer = SharedTrainer(
        state, learning_rate=args.lr, weight_decay=args.weight_decay, grad_clip=args.grad_clip,
        optimizer_path=progress["optimizer_path"],
    )

    def log(row: dict) -> None:
        print(json.dumps(row), flush=True)
        with log_path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")

    def checkpoint(step: int) -> None:
        saved = trainer.write_state(out / "learned_states")
        (out / f"state_at_{step}.json").write_text(json.dumps(saved))
        scores = {}
        for k in args.eval_k:
            context = EvaluationContext(denoising_steps=k, split="heldout", seed_offset=1000)
            result = pool.evaluate_many_with_state([(no_loop(blocks, k), context, saved)])[0]
            scores[f"K{k}:heldout"] = float(result.reward)
        progress["checkpoints"][str(step)] = scores
        progress.update(
            step=step, state=saved, optimizer_path=trainer.write_optimizer(out),
            seconds=progress["seconds"],
        )
        progress["seconds"] = time.monotonic() - started
        temporary = progress_path.with_suffix(".part")
        temporary.write_text(json.dumps(progress, indent=1))
        temporary.replace(progress_path)
        log({"step": step, "samples": step * args.batch, **scores})

    started = invoked - progress["seconds"]
    if progress["step"] == 0 and "0" not in progress["checkpoints"]:
        checkpoint(0)
    step = progress["step"]
    tree = progress["state"] or state
    scratch = out / "scratch"
    while time.monotonic() - started < args.hours * 3600 and (args.max_steps is None or step < args.max_steps):
        rng = random.Random(f"eam_fixed:{args.seed}:{step}")
        jobs = [
            {
                "genome": genome, "context": train, "state": tree, "anchor": True,
                "grad_path": str(scratch / f"s{step}_j{j}.safetensors"),
                "seed": rng.randrange(2**31), "rows": min(args.shard, args.batch - j * args.shard),
            }
            for j in range((args.batch + args.shard - 1) // args.shard)
        ]
        results = pool.shared_gradient_many(jobs)
        stats = trainer.apply(results)
        previous, tree = tree, trainer.write_state(scratch / "steps")
        if previous.get("adapter_ref", "").startswith(str(scratch)) and previous["adapter_ref"] != tree["adapter_ref"]:
            Path(previous["adapter_ref"]).unlink(missing_ok=True)
        step += 1
        progress["seconds"] = time.monotonic() - started
        reward = sum(r["rows"] * r["rollout_reward"] for r in results) / sum(r["rows"] for r in results)
        log({"step": step, "rollout_reward": reward, "grad_norm": stats["grad_norm"], "elapsed_h": progress["seconds"] / 3600})
        if step % args.eval_every == 0:
            checkpoint(step)
    checkpoint(step)
    pool.close()
    print("EAM_FIXED_DONE", flush=True)


if __name__ == "__main__":
    main()
