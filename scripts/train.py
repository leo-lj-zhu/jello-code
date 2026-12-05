#!/usr/bin/env python3
"""Train JELLO (evolutionary loop search + Lamarckian adapter adaptation).

Examples
--------
    # Train on any backbone with our paper hyperparameters:
    python scripts/train.py --config configs/train/raev2.yaml --output-dir runs/raev2
    python scripts/train.py --config configs/train/scale_rae_2_4b.yaml --output-dir runs/scale_rae_2_4b
    python scripts/train.py --config configs/train/pixelumm.yaml --output-dir runs/pixelumm
    python scripts/train.py --config configs/train/hidream_o1_fp8.yaml --output-dir runs/hidream_o1_fp8

    # Dry-run any config without loading models:
    python scripts/train.py --config configs/train/raev2.yaml --output-dir runs/check --dry-run

    # Fast CPU smoke run (synthetic reward, no GPU or weights):
    python scripts/train.py --config configs/train/smoke.yaml --output-dir runs/smoke

See ``jello/search/runner.py`` for all CLI flags.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jello.search.runner import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
