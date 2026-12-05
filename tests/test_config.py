"""CPU tests for YAML config inheritance and all shipped JELLO configs."""

from __future__ import annotations

from pathlib import Path

import pytest

from jello.config import is_auto_devices, load_yaml, merge
from jello.search.evaluator import EvaluationConfig


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_CONFIGS = sorted((REPO_ROOT / "configs" / "train").glob("*.yaml"))
BASELINE_CONFIGS = sorted((REPO_ROOT / "configs" / "baselines").rglob("*.yaml"))
VIDEO_CONFIGS = sorted((REPO_ROOT / "configs" / "video").glob("*.yaml"))


def test_merge_and_base_inheritance(tmp_path):
    base = tmp_path / "base.yaml"
    child = tmp_path / "child.yaml"
    base.write_text("a: 1\nnested:\n  x: 10\n  y: 20\nitems: [1, 2]\n", encoding="utf-8")
    child.write_text("base: base.yaml\nnested:\n  y: 99\nitems: [3]\n", encoding="utf-8")

    loaded = load_yaml(child)
    assert loaded == {"a": 1, "nested": {"x": 10, "y": 99}, "items": [3]}
    assert merge({"k": {"a": 1}}, {"k": {"b": 2}}) == {"k": {"a": 1, "b": 2}}


def test_inheritance_cycle_rejected(tmp_path):
    a = tmp_path / "a.yaml"
    b = tmp_path / "b.yaml"
    a.write_text("base: b.yaml\n", encoding="utf-8")
    b.write_text("base: a.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cycle"):
        load_yaml(a)


def test_is_auto_devices():
    assert is_auto_devices("auto")
    assert is_auto_devices(["auto"])
    assert is_auto_devices(("AUTO",))
    assert not is_auto_devices(["cuda:0"])
    assert not is_auto_devices(None)


@pytest.mark.parametrize("config_path", TRAIN_CONFIGS, ids=lambda p: p.name)
def test_all_train_configs_parse_and_validate(config_path: Path):
    data = load_yaml(config_path)
    assert "evaluation" in data and "search" in data
    eval_cfg = EvaluationConfig.from_mapping(data)
    assert eval_cfg.num_blocks > 0
    assert eval_cfg.denoising_steps > 0
    if config_path.name == "hidream_o1_fp8.yaml":
        assert eval_cfg.model_name == "hidream_o1"
        assert eval_cfg.hidream_fp8_weights is not None
        assert eval_cfg.hpsv3_shift_augment == 32


@pytest.mark.parametrize("config_path", BASELINE_CONFIGS + VIDEO_CONFIGS, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_all_baseline_and_video_configs_parse(config_path: Path):
    data = load_yaml(config_path)
    assert isinstance(data, dict) and data
