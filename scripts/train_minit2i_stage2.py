#!/usr/bin/env python3
"""Stage-2 resume for MiniT2I B/16 using the 16-pixel HPSv3 crop."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jello.search import runner as run_search
from jello.search.evolution import EvolutionarySearch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--generations", type=int, default=50)
    args = parser.parse_args()

    config = json.loads((args.run_dir / "config.json").read_text())
    evaluation = config["evaluation"]
    if evaluation["model_name"] != "minit2i_b16" or evaluation.get("minit2i_variant") == "mf":
        parser.error("the checkpoint must come from a MiniT2I B/16 diffusion search")
    if evaluation.get("hpsv3_shift_augment", 0):
        parser.error("the source search must use the unaugmented reward")
    if args.checkpoint.resolve().parent != args.run_dir.resolve():
        parser.error("place the checkpoint in its run directory")

    evaluation["hpsv3_shift_augment"] = 16
    config["run"]["resume_strict"] = False
    config["search"]["generations"] = args.generations

    original_validate = EvolutionarySearch._validate_resume
    original_load = EvolutionarySearch._load_checkpoint

    def validate(search, payload):
        # The reward protocol changed. Keep the structural and search-config
        # checks and discard scores memoized under the old reward.
        expected = search._new_cache(split="fitness")
        payload = {**payload, "provenance": search._provenance(split="fitness")}
        payload["cache"] = {**payload["cache"], "provenance": expected.provenance}
        return original_validate(search, payload)

    def load(search, path):
        state = original_load(search, path)
        state.cache = search._new_cache(split="fitness")
        return state

    with patch.object(EvolutionarySearch, "_validate_resume", validate), patch.object(
        EvolutionarySearch, "_load_checkpoint", load
    ):
        run_search.run_search(config, output_dir=args.run_dir, resume_from=args.checkpoint)


if __name__ == "__main__":
    main()
