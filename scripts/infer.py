#!/usr/bin/env python3
"""Generate images with a JELLO model (released checkpoint, training run, or custom weights).

Examples
--------
1. Released checkpoint (auto-downloads learned weights from Hugging Face if missing):

    python scripts/infer.py --checkpoint raev2 --download \\
        --prompt "a red bicycle leaning against a stone wall" --output out.png

2. Released checkpoint already downloaded into ``checkpoints/<model>/``:

    python scripts/infer.py --checkpoint checkpoints/raev2 \\
        --prompt "a red bicycle leaning against a stone wall" --output out.png

3. Loop Guidance or EAM + JELLO variant:

    python scripts/infer.py --checkpoint scale_rae_2_4b --variant loop_guidance \\
        --prompt "a red bicycle leaning against a stone wall" --output out.png

4. Candidate from your own ``scripts/train.py`` output directory:

    python scripts/infer.py --run-dir runs/raev2 \\
        --prompt "a red bicycle leaning against a stone wall" --output out.png

5. Explicit config + any folder downloaded from Hugging Face (or ``--no-loop`` baseline):

    python scripts/infer.py --config configs/train/raev2.yaml \\
        --schedule path/to/schedule.json --state path/to/state.json \\
        --prompt "a red bicycle leaning against a stone wall" --output out.png

6. Validate config, schedule, block calls, and weight files without a GPU:

    python scripts/infer.py --checkpoint raev2 --plan
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jello.inference import JelloInference  # noqa: E402


def _load_prompts(args: argparse.Namespace) -> list[str]:
    prompts: list[str] = list(args.prompt or [])
    if args.prompt_file is not None:
        lines = [
            line.strip()
            for line in args.prompt_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if args.max_prompts is not None:
            lines = lines[: args.max_prompts]
        prompts.extend(lines)
    return prompts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run JELLO inference from a released checkpoint, training run, or custom schedule + weights.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--checkpoint",
        help="Released checkpoint short name (e.g. raev2), directory (checkpoints/raev2), YAML path, or HF repo ID.",
    )
    source.add_argument(
        "--run-dir",
        type=Path,
        help="Finished scripts/train.py output directory (reads config.json + search_result.json).",
    )
    source.add_argument(
        "--config",
        type=Path,
        help="Model/training config YAML or JSON (pair with --schedule/--state/--weights or --no-loop).",
    )

    # Checkpoint / run selection options
    parser.add_argument(
        "--variant",
        default=None,
        help="Checkpoint variant YAML stem when --checkpoint is a directory/name (e.g. curriculum, loop_guidance).",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download missing weights & NoRA basis from Hugging Face into checkpoints/<model>/ before running.",
    )
    parser.add_argument("--hf-token", default=None, help="Optional Hugging Face token (defaults to HF_TOKEN / hf login).")
    parser.add_argument("--hf-revision", default=None, help="Optional Hugging Face git revision for --download.")
    parser.add_argument(
        "--candidate-index",
        type=int,
        default=None,
        help="0-based index on the compute-sorted frontier when using --run-dir (default: highest reward).",
    )
    parser.add_argument(
        "--candidate-id",
        default=None,
        help="Genome SHA-256 prefix to select when using --run-dir.",
    )

    # Explicit schedule & weight options
    parser.add_argument("--schedule", type=Path, default=None, help="Loop schedule JSON file.")
    parser.add_argument("--state", type=Path, default=None, help="Learned state JSON (gates + adapter spec).")
    parser.add_argument("--weights", type=Path, default=None, help="Adapter .safetensors file (overrides adapter_ref).")
    parser.add_argument("--basis-dir", type=Path, default=None, help="Directory holding the frozen NoRA basis (nora_basis/).")
    parser.add_argument("--state-dir", type=Path, default=None, help="Learned-states root containing nora_basis/ and weights.")
    parser.add_argument("--no-loop", action="store_true", help="Run the unlooped pretrained baseline (with --config).")

    # Prompts & seeds
    parser.add_argument("--prompt", action="append", default=None, help="Text prompt (repeatable).")
    parser.add_argument("--prompt-file", type=Path, default=None, help="Text file with one prompt per line.")
    parser.add_argument("--max-prompts", type=int, default=None, help="Limit prompts read from --prompt-file.")
    parser.add_argument("--seed", type=int, default=None, help="Single random seed (default: 0).")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="List of random seeds per prompt.")

    # Runtime / sampling overrides
    parser.add_argument("--device", default="cuda", help="Torch device (default: cuda).")
    parser.add_argument("--dtype", default=None, help="Override compute dtype (e.g. bfloat16, float32).")
    parser.add_argument("--steps", type=int, default=None, help="Override denoising steps (for --no-loop / static genomes).")
    parser.add_argument("--height", type=int, default=None, help="Override output image height.")
    parser.add_argument("--width", type=int, default=None, help="Override output image width.")
    parser.add_argument("--guidance-scale", type=float, default=None, help="Override CFG guidance scale.")
    parser.add_argument("--loop-guidance", type=float, default=None, help="Override Loop Guidance strength g.")
    parser.add_argument("--batch-size", type=int, default=None, help="Max images generated per forward call.")
    parser.add_argument("--fp8-weights", type=Path, default=None, help="Optional ComfyUI *_fp8_scaled.safetensors (HiDream-O1).")
    parser.add_argument("--no-verify-sha", action="store_true", help="Skip SHA-256 verification of adapter weights.")

    # Output / dry-run
    parser.add_argument("--output", type=Path, default=None, help="Output PNG path for a single prompt x seed.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for multiple images + manifest.json.")
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Validate config, schedule, block calls, and weight paths without loading models.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    overrides: dict[str, object] = {}
    if args.dtype is not None:
        overrides["dtype"] = args.dtype
    if args.height is not None:
        overrides["height"] = args.height
    if args.width is not None:
        overrides["width"] = args.width
    if args.guidance_scale is not None:
        overrides["guidance_scale"] = args.guidance_scale
    if args.loop_guidance is not None:
        overrides["rae_loop_guidance"] = args.loop_guidance
    if args.fp8_weights is not None:
        overrides["hidream_fp8_weights"] = str(args.fp8_weights)

    try:
        if args.checkpoint is not None:
            pipe = JelloInference.from_checkpoint(
                args.checkpoint,
                variant=args.variant,
                device=args.device,
                weights=args.weights,
                basis_dir=args.basis_dir,
                state_dir=args.state_dir,
                overrides=overrides or None,
            )
            if args.download and not pipe.spec.ready:
                pipe.download(token=args.hf_token, revision=args.hf_revision)
        elif args.run_dir is not None:
            pipe = JelloInference.from_run(
                args.run_dir,
                candidate_index=args.candidate_index,
                candidate_id=args.candidate_id,
                device=args.device,
                state_dir=args.state_dir,
                overrides=overrides or None,
            )
        else:
            pipe = JelloInference.from_files(
                args.config,
                schedule=args.schedule,
                state=args.state,
                weights=args.weights,
                basis_dir=args.basis_dir,
                state_dir=args.state_dir,
                no_loop=args.no_loop,
                steps=args.steps,
                device=args.device,
                overrides=overrides or None,
            )
    except (FileNotFoundError, ValueError, KeyError, IndexError) as exc:
        parser.error(str(exc))

    if args.plan:
        print(json.dumps(pipe.plan(), indent=2))
        return 0

    prompts = _load_prompts(args)
    if not prompts:
        parser.error("provide at least one --prompt or --prompt-file (or pass --plan)")

    if args.seeds is not None:
        seeds = list(args.seeds)
    elif args.seed is not None:
        seeds = [args.seed]
    else:
        seeds = [0]

    total = len(prompts) * len(seeds)
    if total == 1 and args.output_dir is None:
        out_path = args.output or Path("runs/samples/sample.png")
        try:
            images = pipe.generate(
                prompts,
                seeds=seeds,
                batch_size=args.batch_size,
                verify_sha=not args.no_verify_sha,
            )
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        images[0][0].save(out_path)
        print(out_path)
        return 0

    if args.output is not None and args.output_dir is None:
        parser.error("use --output-dir when generating more than one image")
    out_dir = args.output_dir or Path("runs/samples")
    try:
        images = pipe.generate(
            prompts,
            seeds=seeds,
            batch_size=args.batch_size,
            verify_sha=not args.no_verify_sha,
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for p_idx, (prompt, row) in enumerate(zip(prompts, images)):
        for seed, img in zip(seeds, row):
            filename = f"{p_idx:04d}_seed{seed}.png"
            dest = out_dir / filename
            img.save(dest)
            records.append(
                {
                    "prompt_index": p_idx,
                    "prompt": prompt,
                    "seed": seed,
                    "image": filename,
                }
            )
    manifest = {
        "plan": pipe.plan(),
        "samples": records,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(records)} images to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
