#!/usr/bin/env python3
"""Fetch the VBench GPT-enhanced prompt suite and build the generation manifest.

Official leaderboard protocol (VBench ``prompts/augmented_prompts/gpt_enhanced_prompts/README.md``):
sample videos from the GPT-4o *enhanced* prompts
(``all_dimension_longer.txt``, line-aligned with ``prompts/all_dimension.txt``) but
save them under the *original* prompt, ``<original prompt>-<index>.mp4``, because the
evaluation code looks videos up by the original ``prompt_en`` of
``vbench/VBench_full_info.json``.

Everything is pinned to one VBench commit and every input file's sha256 is recorded.
The manifest has one entry per *unique original prompt* (all_dimension.txt repeats
prompts that appear in several dimensions; one video serves all of them):

  {"index", "original", "enhanced", "dimensions", "line_numbers"}

``dimensions`` are the VBench dimensions the prompt takes part in (from
``VBench_full_info.json``), used to pick dimension-covering smoke subsets.

  python scripts/video_prepare_prompts.py --out ./vbench/prompts
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

VBENCH_COMMIT = "fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490"
RAW = f"https://raw.githubusercontent.com/Vchitect/VBench/{VBENCH_COMMIT}/"
FILES = {
    "all_dimension.txt": "prompts/all_dimension.txt",
    "all_dimension_longer.txt": "prompts/augmented_prompts/gpt_enhanced_prompts/all_dimension_longer.txt",
    "VBench_full_info.json": "vbench/VBench_full_info.json",
}


def fetch(out: Path) -> dict[str, dict]:
    out.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name, rel in FILES.items():
        target = out / name
        if not target.exists():
            with urllib.request.urlopen(RAW + rel, timeout=120) as response:
                target.write_bytes(response.read())
        data = target.read_bytes()
        meta[name] = {"url": RAW + rel, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    return meta


def build(out: Path) -> dict:
    meta = fetch(out)
    original = (out / "all_dimension.txt").read_text(encoding="utf-8").splitlines()
    enhanced = (out / "all_dimension_longer.txt").read_text(encoding="utf-8").splitlines()
    original = [line.strip() for line in original]
    enhanced = [line.strip() for line in enhanced]
    if len(original) != len(enhanced):
        raise SystemExit(f"all_dimension.txt has {len(original)} lines, longer file {len(enhanced)}")
    info = json.loads((out / "VBench_full_info.json").read_text(encoding="utf-8"))
    dims: dict[str, set[str]] = {}
    for entry in info:
        dims.setdefault(entry["prompt_en"], set()).update(entry["dimension"])
    entries: dict[str, dict] = {}
    for line_no, (orig, enh) in enumerate(zip(original, enhanced), start=1):
        if not orig:
            continue
        if not enh:
            raise SystemExit(f"line {line_no}: empty enhanced prompt for {orig!r}")
        if orig in entries:
            entries[orig]["line_numbers"].append(line_no)
            continue
        entries[orig] = {"original": orig, "enhanced": enh, "line_numbers": [line_no]}
    missing = sorted(set(dims) - set(entries))
    extra = sorted(set(entries) - set(dims))
    prompts = []
    for index, entry in enumerate(entries.values()):
        entry["index"] = index
        entry["dimensions"] = sorted(dims.get(entry["original"], ()))
        prompts.append(entry)
    manifest = {
        "schema": "vbench_gpt_enhanced_v1",
        "vbench_commit": VBENCH_COMMIT,
        "files": meta,
        "num_lines": len(original),
        "num_unique_prompts": len(prompts),
        "full_info_prompts": len(dims),
        "full_info_prompts_missing_from_all_dimension": missing,
        "all_dimension_prompts_missing_from_full_info": extra,
        "max_filename_bytes": max(len(f"{p['original']}-0.mp4".encode()) for p in prompts),
        "prompts": prompts,
    }
    (out / "vbench_gpt_enhanced.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=Path("./vbench/prompts"))
    args = parser.parse_args()
    manifest = build(args.out)
    print(json.dumps({k: v for k, v in manifest.items() if k != "prompts"}, indent=1)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
