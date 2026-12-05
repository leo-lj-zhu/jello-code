#!/usr/bin/env python3
"""Download released JELLO adapter weights and NoRA bases from Hugging Face.

Each ``checkpoints/<model>/`` folder in this repository already contains the
learned loop schedule (``schedule.json``), learned loop gates & adapter metadata
(``state.json``), and inference config (``config.yaml``). This script downloads
the corresponding ``learned_states/`` directory (trained NoRA weights + frozen
SVD basis) from ``https://huggingface.co/jello-diffusion``.

Examples
--------
    python scripts/download_checkpoints.py --list
    python scripts/download_checkpoints.py raev2
    python scripts/download_checkpoints.py raev2 minit2i pixelumm
    python scripts/download_checkpoints.py --all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jello.inference import (  # noqa: E402
    CHECKPOINT_HF_REPOS,
    DEFAULT_CHECKPOINTS_DIR,
    download_checkpoint,
    resolve_checkpoint,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download JELLO learned weights and NoRA bases from jello-diffusion on Hugging Face.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "models",
        nargs="*",
        metavar="MODEL",
        help=f"One or more checkpoint names to download ({', '.join(sorted(CHECKPOINT_HF_REPOS))}).",
    )
    parser.add_argument("--all", action="store_true", help="Download all released checkpoints.")
    parser.add_argument("--list", action="store_true", help="List available checkpoints, HF repos, and local status.")
    parser.add_argument("--dry-run", action="store_true", help="Print the hf download commands without downloading.")
    parser.add_argument("--token", default=None, help="Optional Hugging Face token (defaults to HF_TOKEN / hf login).")
    parser.add_argument("--revision", default=None, help="Optional Hugging Face git revision.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list or (not args.models and not args.all):
        print(f"{'Checkpoint':<18} {'Status':<10} {'Hugging Face Repo'}")
        print("-" * 74)
        for name, repo in CHECKPOINT_HF_REPOS.items():
            try:
                spec = resolve_checkpoint(name, device="cpu")
                status = "ready" if spec.ready else "missing"
            except Exception:
                status = "unknown"
            print(f"{name:<18} {status:<10} https://huggingface.co/{repo}")
        if not args.list:
            print("\nPass a checkpoint name (e.g. `raev2`) or `--all` to download.")
        return 0

    invalid = [m for m in args.models if m not in CHECKPOINT_HF_REPOS]
    if invalid:
        parser.error(
            f"unknown checkpoint(s): {', '.join(invalid)} "
            f"(choose from: {', '.join(sorted(CHECKPOINT_HF_REPOS))})"
        )

    targets = list(CHECKPOINT_HF_REPOS) if args.all else list(dict.fromkeys(args.models))
    for name in targets:
        repo = CHECKPOINT_HF_REPOS[name]
        dest = DEFAULT_CHECKPOINTS_DIR / name
        if args.dry_run:
            print(f'hf download {repo} --include "learned_states/*" --local-dir checkpoints/{name}')
            continue
        print(f"Downloading {repo} -> {dest} ...", flush=True)
        download_checkpoint(name, dest=dest, hf_repo=repo, token=args.token, revision=args.revision)
        spec = resolve_checkpoint(name, device="cpu")
        if spec.ready:
            print(f"  OK: {name} ready ({spec.steps} steps, {spec.block_calls} block calls)")
        else:
            print(f"  WARNING: {name} still missing: {', '.join(spec.missing_learned_files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
