"""Shared-backbone search: one adapter set trained by EAM across the GA's population.

``SearchConfig.inheritance: shared``.  The Lamarckian search gives every genome its
own adapters, and most inner updates go to lineages that die: a 50-generation R* run
makes ~12.8k updates and its pick's lineage holds ~180, while EAM-inner was still
depth-limited at that length (batch 128 beat batch 32 by +0.7 train HPSv3 early but
only +0.26 by depth ~150).  Here the whole population shares one set of block
adapters -- the backbone -- trained between generations by Efficient Adjoint Matching
(:mod:`jello.adapters.eam`).  Each step's batch is split into shards; a shard is rolled out (or
read back from the previous generation's fitness rollouts) and regressed under one
population genome's loop schedule on a worker, the shard gradients are averaged by
sample count, clipped, and applied by one AdamW in the search process.  Every genome
of a generation is then scored with the same backbone, so fitness differences are the
schedule's alone.  Loop gates stay per genome, frozen at 1.

Off-policy latents are only sound because the anchor is negligible at our reward
scales: with ``reward_to_base`` ~1e4 the EAM update is the re-noised one-step reward
gradient, which needs ``x1`` and ``d r / d x1`` but not samples of the current model.

The search process holds the backbone and its optimizer (CPU, fp32); workers only
ever read content-addressed adapter files and write gradient files, the same
file-reference protocol the Lamarckian learned states use.
"""

from __future__ import annotations

import hashlib
import math
import os
import random
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from jello.adapters import lora
@dataclass(frozen=True)
class SharedSettings:
    """``search.shared``: how the backbone is trained between generations.

    The defaults spend EAM-inner's per-generation sample budget (64 children x 4
    updates x 32 samples = 8192) as 32 sequential steps of 256, near the measured
    critical batch (~180), instead of 256 short independent lineages.
    """

    steps_per_generation: int = 32
    batch_size: int = 256
    # Samples per worker job.  Several jobs per worker keep the shared queue
    # balanced when one step mixes K8 and K32 genomes.
    shard_size: int = 8
    # EAM's base-model term (``eam.eam_target``).  False drops it and its forward.
    anchor: bool = True
    # Train on the population's latest fitness rollouts (``evaluation.
    # rae_fitness_latent_dir``) instead of drawing fresh ones.  A genome whose
    # latent file is missing is skipped for that generation; with none on disk
    # (e.g. right after a resume on a new box) the generation rolls out fresh.
    reuse_fitness_latents: bool = False
    # Content-addressed per-generation backbones and optimizer snapshots
    # (synced with the run); ``run_search`` defaults it to
    # ``<evaluation.rae_state_dir>/shared``.
    state_dir: str | None = None
    # Per-step gradients and backbones, deleted as soon as they are consumed.
    # Must be outside any synced directory; defaults to a per-run temp dir.
    scratch_dir: str | None = None

    def __post_init__(self) -> None:
        for name in ("steps_per_generation", "batch_size", "shard_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"shared.{name} must be a positive integer")
        for name in ("anchor", "reuse_fitness_latents"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"shared.{name} must be a boolean")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> "SharedSettings":
        values = dict(values or {})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"search.shared has unknown keys {sorted(unknown)}")
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def resolved_state_dir(self) -> Path:
        if not self.state_dir:
            raise ValueError("search.shared.state_dir is not set")
        return Path(self.state_dir)

    def resolved_scratch_dir(self) -> Path:
        if self.scratch_dir:
            return Path(self.scratch_dir)
        tag = hashlib.sha256(str(self.state_dir).encode("utf-8")).hexdigest()[:12]
        return Path(tempfile.gettempdir()) / "loop_dit_shared" / tag


def backbone_state(state: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """A learned-state tree's adapters without its gates (``None`` without adapters)."""

    _, path, sha = lora.split_state(state)
    if path is None:
        return None
    return {
        "schema": lora.STATE_SCHEMA,
        "gates": {},
        "adapter_ref": str(path),
        "adapter_sha256": str(sha),
        "adapter": dict((state or {}).get("adapter") or {}),
    }


def fitness_latents(record: Any) -> dict[str, Any] | None:
    """The fitness-latent reference an evaluation recorded, if its file still exists."""

    metadata = dict(getattr(getattr(record, "evaluation", None), "metadata", None) or {})
    value = metadata.get("fitness_latents") or dict(metadata.get("details") or {}).get("fitness_latents")
    if not isinstance(value, Mapping) or not Path(str(value.get("path", ""))).is_file():
        return None
    return {"path": str(value["path"]), "rows": int(value["rows"])}


def plan_shards(
    records: Sequence[Any],
    settings: SharedSettings,
    *,
    rng: random.Random,
    latent_rows: Sequence[tuple[int, str, int]] = (),
) -> list[dict[str, Any]]:
    """One step's shards: ``{"record", "rows"}`` or ``{"record", "latent_path", "latent_rows"}``.

    Fresh shards pick a population genome uniformly each, so every schedule is
    trained in proportion to its share of the population.  ``latent_rows`` --
    ``(record, path, row)`` triples, already in this step's order -- are grouped
    by genome into shards of at most ``shard_size``.
    """

    if not records:
        raise ValueError("the shared backbone needs a nonempty population")
    shards: list[dict[str, Any]] = []
    if latent_rows:
        grouped: dict[tuple[int, str], list[int]] = {}
        for index, path, row in latent_rows:
            grouped.setdefault((int(index), str(path)), []).append(int(row))
        for (index, path), rows in sorted(grouped.items()):
            for start in range(0, len(rows), settings.shard_size):
                shards.append(
                    {
                        "record": index,
                        "latent_path": path,
                        "latent_rows": rows[start : start + settings.shard_size],
                    }
                )
        return shards
    remaining = settings.batch_size
    while remaining > 0:
        size = min(settings.shard_size, remaining)
        shards.append({"record": rng.randrange(len(records)), "rows": size})
        remaining -= size
    return shards


def latent_schedule(
    records: Sequence[Any], settings: SharedSettings, *, rng: random.Random
) -> tuple[list[list[tuple[int, str, int]]], int]:
    """Per-step ``(record, path, row)`` lists over the population's fitness latents.

    Rows are drawn without replacement in shuffled epochs, so a generation sees
    every stored latent before any repeats.  Returns the steps and the number
    of genomes whose latents were missing (they are not trained this
    generation; with none available the caller falls back to fresh rollouts).
    """

    pool: list[tuple[int, str, int]] = []
    missing = 0
    for index, record in enumerate(records):
        latents = fitness_latents(record)
        if latents is None:
            missing += 1
            continue
        pool.extend((index, latents["path"], row) for row in range(latents["rows"]))
    if not pool:
        return [], missing
    needed = settings.steps_per_generation * settings.batch_size
    order: list[tuple[int, str, int]] = []
    while len(order) < needed:
        epoch = list(pool)
        rng.shuffle(epoch)
        order.extend(epoch)
    steps = [
        order[step * settings.batch_size : (step + 1) * settings.batch_size]
        for step in range(settings.steps_per_generation)
    ]
    return steps, missing


def _atomic_torch_save(value: Any, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".tmp-", suffix=path.suffix, dir=path.parent)
    os.close(handle)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class SharedTrainer:
    """The backbone (fp32 CPU adapter tensors) and its AdamW, in the search process."""

    def __init__(
        self,
        state: Mapping[str, Any],
        *,
        learning_rate: float,
        weight_decay: float,
        grad_clip: float,
        optimizer_path: str | None = None,
    ) -> None:
        import torch

        tree = backbone_state(state)
        if tree is None:
            raise ValueError("the shared backbone needs a learned state with adapters")
        tensors = lora.load_state_file(tree["adapter_ref"])
        if lora._tensor_digest(tensors) != tree["adapter_sha256"]:
            raise ValueError(f"backbone file {tree['adapter_ref']} does not match its recorded digest")
        self.spec = dict(tree["adapter"])
        self.keys = sorted(tensors)
        self.parameters = {
            key: tensors[key].detach().to(torch.float32).clone().requires_grad_(True)
            for key in self.keys
        }
        self.grad_clip = float(grad_clip)
        self.optimizer = torch.optim.AdamW(
            [self.parameters[key] for key in self.keys],
            lr=float(learning_rate),
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=float(weight_decay),
        )
        self.steps = 0
        self.samples = 0
        if optimizer_path:
            saved = torch.load(optimizer_path, map_location="cpu", weights_only=False)
            if list(saved["keys"]) != self.keys:
                raise ValueError(f"optimizer {optimizer_path} was saved for other adapter tensors")
            self.optimizer.load_state_dict(saved["optimizer"])
            self.steps = int(saved["steps"])
            self.samples = int(saved["samples"])

    def apply(self, results: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        """Average the shards' gradients by sample count, clip, step; delete the files."""

        import torch

        total = sum(int(result["rows"]) for result in results)
        if total < 1:
            raise ValueError("a shared step needs at least one sample")
        summed = {key: torch.zeros_like(value) for key, value in self.parameters.items()}
        for result in results:
            gradients = lora.load_state_file(result["grad_path"])
            if sorted(gradients) != self.keys:
                raise ValueError(f"gradient {result['grad_path']} does not match the backbone's tensors")
            weight = int(result["rows"]) / total
            for key in self.keys:
                summed[key].add_(gradients[key].to(torch.float32), alpha=weight)
        for key, parameter in self.parameters.items():
            parameter.grad = summed[key]
        norm = torch.nn.utils.clip_grad_norm_(
            list(self.parameters.values()), self.grad_clip, error_if_nonfinite=True
        )
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        for result in results:
            Path(result["grad_path"]).unlink(missing_ok=True)
        self.steps += 1
        self.samples += total
        return {"grad_norm": float(norm), "rows": float(total)}

    def write_state(self, root: Path) -> dict[str, Any]:
        """Save the current backbone content-addressed under ``root``; return its state tree."""

        path, sha = lora.save_state_file(
            {key: value.detach() for key, value in self.parameters.items()}, root
        )
        return {
            "schema": lora.STATE_SCHEMA,
            "gates": {},
            "adapter_ref": path,
            "adapter_sha256": sha,
            "adapter": dict(self.spec),
        }

    def write_optimizer(self, root: Path) -> str:
        path = root / "shared_optimizer" / f"step{self.steps:06d}.pt"
        _atomic_torch_save(
            {
                "keys": self.keys,
                "optimizer": self.optimizer.state_dict(),
                "steps": self.steps,
                "samples": self.samples,
            },
            path,
        )
        return str(path)


def summarize(results: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Sample-weighted means of the shards' scalar diagnostics."""

    total = sum(int(result["rows"]) for result in results)
    keys = sorted(
        {
            key
            for result in results
            for key, value in result.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool) and key not in {"rows", "K"}
        }
    )
    summary: dict[str, float] = {}
    for key in keys:
        weighted = [
            (int(result["rows"]), float(result[key]))
            for result in results
            if key in result and math.isfinite(float(result[key]))
        ]
        if weighted:
            summary[key] = sum(rows * value for rows, value in weighted) / sum(rows for rows, _ in weighted)
    summary["rows"] = float(total)
    summary["fitness_latent_rows"] = float(
        sum(int(result["rows"]) for result in results if result.get("source") == "fitness_latents")
    )
    return summary


__all__ = [
    "SharedSettings",
    "SharedTrainer",
    "backbone_state",
    "fitness_latents",
    "latent_schedule",
    "plan_shards",
    "summarize",
]
