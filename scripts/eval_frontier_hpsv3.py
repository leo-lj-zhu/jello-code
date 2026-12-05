#!/usr/bin/env python3
"""Add HPSv3 scores to ``eval_frontier.py --defer-hpsv3 --save-images`` outputs.

On 32 GB cards (RTX 5090) the generator, ImageReward, PickScore and the HPSv3 scorer
(Qwen2-VL-7B, ~17 GB) do not fit on one GPU together.  The frontier eval then runs with
``--defer-hpsv3`` (ImageReward + PickScore only, PNGs saved), and this script scores every
saved PNG with HPSv3 alone, in the isolated HPSv3 runtime, writing ``scores["hpsv3"]`` into
each ``arms/<slug>.json`` in ``pair_keys`` order.  PNG is lossless, so the score equals the
co-resident one.  Resumable: arms that already have ``hpsv3`` are skipped.  Torch-free.

    CUDA_VISIBLE_DEVICES=3 python3 scripts/eval_frontier_hpsv3.py OUT_DIR [OUT_DIR ...] \\
        --hpsv3-python .venv-hpsv3/bin/python
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def arm_pairs(out_dir: Path, row: dict[str, Any]) -> list[tuple[str, str]]:
    """(prompt, absolute PNG path) per pair key, checked against the arm's manifest."""

    if not row.get("images_dir"):
        raise SystemExit(f"{out_dir}: arm {row['slug']} has no saved images (run with --save-images)")
    images = out_dir / row["images_dir"]
    entries = [json.loads(line) for line in (images / "manifest.jsonl").read_text().splitlines() if line.strip()]
    keys = row["pair_keys"]
    if len(entries) != len(keys):
        raise SystemExit(f"{images}: {len(entries)} manifest entries for {len(keys)} pair keys")
    pairs = []
    for entry, key in zip(entries, keys):
        if (int(entry["prompt_index"]), int(entry["image_index"]), int(entry["seed"])) != (
            int(key["prompt_index"]), int(key["image_index"]), int(key["seed"])
        ):
            raise SystemExit(f"{images}: manifest order differs from pair_keys at {entry['file']}")
        path = images / entry["file"]
        if not path.is_file():
            raise SystemExit(f"missing {path}")
        pairs.append((str(entry["prompt"]), str(path.resolve())))
    return pairs


def pending_arms(out_dir: Path, force: bool = False) -> list[Path]:
    rows = sorted((out_dir / "arms").glob("*.json"))
    if not rows:
        raise SystemExit(f"{out_dir}: no arms/*.json")
    return [p for p in rows if force or "hpsv3" not in (json.loads(p.read_text()).get("scores") or {})]


def write_scores(path: Path, values: list[float], provenance: dict[str, Any]) -> None:
    row = json.loads(path.read_text())
    if len(values) != len(row["pair_keys"]):
        raise SystemExit(f"{path}: {len(values)} HPSv3 scores for {len(row['pair_keys'])} images")
    row.setdefault("scores", {})["hpsv3"] = [float(v) for v in values]
    row["hpsv3_rescored"] = provenance
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(row), encoding="utf-8")
    os.replace(tmp, path)


def refresh_summary(out_dir: Path) -> None:
    """Rewrite the frontier's summary.json with the now-complete scores (best effort)."""

    try:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        from scripts.eval_frontier import summarize_dual
    except Exception as exc:  # noqa: BLE001 - the per-arm JSONs are what downstream reads
        print(f"[rescore] summary not refreshed ({exc})", flush=True)
        return
    rows = [json.loads(p.read_text()) for p in sorted((out_dir / "arms").glob("*.json"))]
    (out_dir / "summary.json").write_text(json.dumps(summarize_dual(rows), indent=1), encoding="utf-8")


def main(argv: list[str] | None = None, *, scorer: Any = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dirs", type=Path, nargs="+")
    ap.add_argument("--hpsv3-python", default=os.environ.get("PY_HPS"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="re-score arms that already have hpsv3")
    a = ap.parse_args(argv)
    work = [(d, p) for d in a.out_dirs for p in pending_arms(d, a.force)]
    print(f"[rescore] {len(work)} arms to score in {len(a.out_dirs)} dir(s)", flush=True)
    if not work:
        return 0
    own = scorer is None
    if own:
        from jello.rewards.hpsv3_reward import SubprocessHPSv3

        if not a.hpsv3_python:
            raise SystemExit("--hpsv3-python (or $PY_HPS) is required")
        scorer = SubprocessHPSv3(a.hpsv3_python, device=a.device, batch_size=a.batch_size,
                                 config_path=None, checkpoint_path=None)
    provenance = {"scorer": "hpsv3", "mode": "deferred_png_rescore", "batch_size": a.batch_size}
    try:
        for out_dir, path in work:
            row = json.loads(path.read_text())
            values = list(scorer.score_many(arm_pairs(out_dir, row)))
            write_scores(path, values, provenance)
            print(f"[rescore] {out_dir.name}/{row['slug']}: hpsv3 mean {sum(values) / len(values):+.4f} "
                  f"({len(values)} images)", flush=True)
        for out_dir in dict.fromkeys(d for d, _ in work):
            refresh_summary(out_dir)
    finally:
        if own:
            scorer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
