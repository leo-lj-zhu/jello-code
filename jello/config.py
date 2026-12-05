"""YAML config loading with single inheritance.

A config may name another config it starts from::

    base: raev2.yaml          # resolved relative to this file
    search:
      inheritance: baldwinian

Mappings are merged key by key (recursively); any other value, lists included,
replaces the base value.  A base may itself have a base.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

BASE_KEY = "base"


def merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """``override`` deep-merged onto ``base``; neither input is modified."""

    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_yaml(path: str | Path, _seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Load a YAML mapping, resolving its ``base:`` chain."""

    import yaml

    path = Path(path).resolve()
    if path in _seen:
        raise ValueError(f"config inheritance cycle: {' -> '.join(map(str, _seen + (path,)))}")
    values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(values, Mapping):
        raise ValueError(f"config must contain a mapping: {path}")
    values = dict(values)
    base = values.pop(BASE_KEY, None)
    if base is None:
        return values
    return merge(load_yaml(path.parent / str(base), _seen + (path,)), values)


def visible_cuda_devices() -> list[str]:
    """``["cuda:0", ...]`` for every GPU this process can see (empty without CUDA).

    A config's ``devices: auto`` resolves to this list, so the same config runs
    on one GPU or eight; ``CUDA_VISIBLE_DEVICES`` restricts it as usual.
    """

    try:
        import torch

        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except ImportError:
        count = 0
    return [f"cuda:{index}" for index in range(count)]


def is_auto_devices(value: object) -> bool:
    """True for ``devices: auto`` (also after it was wrapped in a 1-tuple)."""

    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    return isinstance(value, str) and value.strip().lower() == "auto"
