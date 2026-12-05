"""CPU smoke test for ``scripts/train.py`` and ``--dry-run`` on every training config."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train.py"
TRAIN_CONFIGS = sorted((REPO_ROOT / "configs" / "train").glob("*.yaml"))


def test_cpu_smoke_training_run(tmp_path):
    out_dir = tmp_path / "smoke_run"
    subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--config",
            str(REPO_ROOT / "configs" / "train" / "smoke.yaml"),
            "--output-dir",
            str(out_dir),
            "--generations",
            "2",
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "search_result.json").is_file()
    assert (out_dir / "summary.json").is_file()
    result = json.loads((out_dir / "search_result.json").read_text(encoding="utf-8"))
    assert result["pareto_front"]


@pytest.mark.parametrize("config_path", TRAIN_CONFIGS, ids=lambda p: p.name)
def test_all_train_configs_dry_run(config_path: Path, tmp_path):
    out_dir = tmp_path / config_path.stem
    subprocess.run(
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--config",
            str(config_path),
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "run_manifest.json").is_file()
