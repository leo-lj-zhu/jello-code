"""Clean inference API for running any JELLO model given a schedule and weights.

Supports three ways of constructing a pipeline:

1. **Released checkpoint** (short name, directory, YAML, or Hugging Face repo ID):

       from jello import JelloInference

       pipe = JelloInference.from_checkpoint("raev2", device="cuda")
       pipe.download()  # downloads learned_states/ from jello-diffusion if missing
       images = pipe.generate(["a red bicycle leaning against a stone wall"], seeds=[0])

2. **Finished training run directory** (e.g. ``runs/raev2`` from ``scripts/train.py``):

       pipe = JelloInference.from_run("runs/raev2", device="cuda")

3. **Explicit config, schedule, state, and adapter weights** (or ``no_loop=True``):

       pipe = JelloInference.from_files(
           config="configs/train/raev2.yaml",
           schedule="path/to/schedule.json",
           state="path/to/state.json",
           device="cuda",
       )

All planning and validation (``pipe.plan()``) run without importing PyTorch or
loading model weights, so configs, schedules, and weight paths can be verified
on any CPU machine before running on GPU.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jello.adapters import lora
from jello.config import load_yaml
from jello.genome.representation import LoopGenome, TimeSpecificLoopGenome
from jello.models.families import ModelAdapter, get_model_adapter, resolve_num_steps
from jello.search.evaluator import EvaluationConfig


Genome = LoopGenome | TimeSpecificLoopGenome

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"

#: Official Hugging Face model repositories for the released JELLO checkpoints.
CHECKPOINT_HF_REPOS: dict[str, str] = {
    "scale_rae_2_4b": "jello-diffusion/jello-scale-rae-dit-2.4b",
    "scale_rae_9_8b": "jello-diffusion/jello-scale-rae-dit-9.8b",
    "raev2": "jello-diffusion/jello-raev2-siglip2-b",
    "minit2i": "jello-diffusion/jello-minit2i-b16",
    "minit2i_mf": "jello-diffusion/jello-minit2i-meanflow",
    "pixelumm": "jello-diffusion/jello-pixelumm",
}
# Also accept repository IDs copied from the initial release.
_HF_REPO_TO_CHECKPOINT: dict[str, str] = {
    repo_id: name
    for name, repo in CHECKPOINT_HF_REPOS.items()
    for repo_id in (repo.lower(), f"jello-loop-dits/{repo.split('/', 1)[1]}")
}


def _load_mapping(path: Path) -> dict[str, Any]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise ValueError(f"config must contain a mapping: {path}")
        return dict(data)
    return load_yaml(path)


def _parse_genome_file(path: Path) -> Genome:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return _parse_genome_mapping(raw)


def _parse_genome_mapping(raw: Mapping[str, Any]) -> Genome:
    if not isinstance(raw, Mapping):
        raise TypeError(f"schedule must be a JSON object, got {type(raw).__name__}")
    if (
        raw.get("time_specific") is True
        or "step_genomes" in raw
        or "genomes" in raw
        or "schedules" in raw
        or "repeats" in raw
        or "alleles" in raw
        or "num_steps" in raw
        or "num_inference_steps" in raw
    ):
        return TimeSpecificLoopGenome.from_dict(raw)
    return LoopGenome.from_dict(raw)


def _resolve_state_dir(
    *,
    state_dir: Path | None,
    basis_dir: Path | None,
    fallback_dir: Path | None,
    learned_state: Mapping[str, Any] | None = None,
) -> tuple[Path | None, Path | None]:
    """Return ``(resolved_state_dir, resolved_basis_dir)``.

    Every backbone looks up its NoRA basis under ``<rae_state_dir>/nora_basis``.
    This helper accepts:

    * explicit ``basis_dir`` (``.../nora_basis`` or a folder containing ``nora_basis/``),
    * explicit ``state_dir`` (e.g. ``checkpoints/raev2/learned_states``),
    * automatic detection of Hugging Face's ``<folder>/learned_states/`` layout
      (with fallback to a flat ``<folder>/nora_basis/`` if present).
    """

    if basis_dir is not None:
        basis_path = Path(basis_dir).resolve()
        if basis_path.name == "nora_basis":
            return basis_path.parent, basis_path
        if (basis_path / "nora_basis").is_dir():
            return basis_path, basis_path / "nora_basis"
        if (basis_path / lora.NORA_MANIFEST).is_file():
            raise ValueError(
                f"--basis-dir must be named 'nora_basis' (got {basis_path}); "
                "pass the parent folder via --state-dir or rename/symlink the directory to 'nora_basis'"
            )
        return basis_path.parent, basis_path
    if state_dir is not None:
        root = Path(state_dir).resolve()
        if (root / "learned_states" / "nora_basis").is_dir() and not (root / "nora_basis").is_dir():
            root = root / "learned_states"
        return root, root / "nora_basis"
    if fallback_dir is not None:
        root = Path(fallback_dir).resolve()
        ls_dir = root / "learned_states"
        ref = str((learned_state or {}).get("adapter_ref") or "")
        # Prefer Hugging Face's ``learned_states/`` layout whenever it exists,
        # or when ``adapter_ref`` points into ``learned_states/`` (unless a flat
        # ``nora_basis/`` is already populated directly under ``root``).
        if (ls_dir / "nora_basis").is_dir():
            return ls_dir, ls_dir / "nora_basis"
        if (root / "nora_basis").is_dir():
            return root, root / "nora_basis"
        if ref.startswith("learned_states/") or ls_dir.is_dir():
            return ls_dir, ls_dir / "nora_basis"
        return root, root / "nora_basis"
    return None, None


def _resolve_weights_path(
    learned_state: Mapping[str, Any] | None,
    *,
    explicit_weights: Path | None,
    search_roots: Sequence[Path],
) -> Path | None:
    if explicit_weights is not None:
        return Path(explicit_weights).resolve()
    if not learned_state:
        return None
    ref = learned_state.get("adapter_ref")
    if not ref:
        return None
    ref_path = Path(str(ref))
    if ref_path.is_absolute():
        return ref_path
    candidates: list[Path] = []
    for root in search_roots:
        candidates.append((root / ref_path).resolve())
        # Support both Hugging Face's ``learned_states/<sha>.safetensors`` and
        # flat / ``weights/<sha>.safetensors`` layouts seamlessly.
        candidates.append((root / "learned_states" / ref_path.name).resolve())
        candidates.append((root / "weights" / ref_path.name).resolve())
        candidates.append((root / ref_path.name).resolve())
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    if search_roots:
        return (search_roots[0] / ref_path).resolve()
    return ref_path.resolve()


def _missing_learned_files(
    *,
    spec: lora.AdapterSpec,
    learned_state: Mapping[str, Any] | None,
    weights_path: Path | None,
    basis_dir: Path | None,
    display_root: Path | None,
) -> list[str]:
    if not learned_state and not spec.enabled:
        return []

    def _fmt(path: Path) -> str:
        if display_root is not None:
            try:
                return str(path.relative_to(display_root))
            except ValueError:
                pass
        return str(path)

    missing: list[str] = []
    if weights_path is not None and not weights_path.is_file():
        missing.append(_fmt(weights_path))
    if spec.enabled and spec.lora_init == "nora" and learned_state is not None:
        if basis_dir is None:
            missing.append(f"learned_states/nora_basis/{lora.NORA_MANIFEST}")
        else:
            manifest = basis_dir / lora.NORA_MANIFEST
            if not manifest.is_file():
                missing.append(_fmt(manifest))
            else:
                payload = json.loads(manifest.read_text(encoding="utf-8"))
                files = payload.get("files") or {}
                if not files or any(Path(name).name != name for name in files.values()):
                    raise ValueError(
                        f"NoRA basis manifest must list local tensor files: {manifest}"
                    )
                for name in sorted(set(files.values())):
                    tensor_file = basis_dir / name
                    if not tensor_file.is_file():
                        missing.append(_fmt(tensor_file))
    return missing


def _count_block_calls(
    adapter: ModelAdapter,
    config: EvaluationConfig,
    compiled: Any,
    steps: int,
) -> int:
    calls = sum(compiled.num_block_calls_per_step[:steps])
    if config.rae_loop_guidance is not None and float(config.rae_loop_guidance) != 1.0:
        calls += config.num_blocks * sum(
            bool(step.loops) for step in compiled.step_genomes[:steps]
        )
    return int(calls)


def _resolve_checkpoint_target(checkpoint: str | Path) -> Path:
    """Resolve a path, checkpoint short name (``raev2``), or HF repo ID."""

    raw = str(checkpoint).strip()
    path = Path(raw)
    if path.exists():
        return path.resolve()
    # Shorthand name under checkpoints/ (e.g. "raev2")
    short = DEFAULT_CHECKPOINTS_DIR / raw
    if short.exists():
        return short.resolve()
    # Official Hugging Face repo ID (e.g. "jello-diffusion/jello-raev2-siglip2-b")
    mapped = _HF_REPO_TO_CHECKPOINT.get(raw.lower())
    if mapped is not None:
        candidate = DEFAULT_CHECKPOINTS_DIR / mapped
        if candidate.exists():
            return candidate.resolve()
    return path.resolve()


def download_checkpoint(
    checkpoint: str | Path,
    *,
    dest: str | Path | None = None,
    hf_repo: str | None = None,
    token: str | None = None,
    revision: str | None = None,
    include_metadata: bool = False,
) -> Path:
    """Download a released JELLO checkpoint's ``learned_states/`` from Hugging Face.

    Parameters
    ----------
    checkpoint:
        Checkpoint short name (e.g. ``"raev2"``), local checkpoint folder
        (``"checkpoints/raev2"``), or Hugging Face repo ID
        (``"jello-diffusion/jello-raev2-siglip2-b"``).
    dest:
        Destination directory. Defaults to ``checkpoints/<name>``.
    hf_repo:
        Explicit Hugging Face repo ID override.
    include_metadata:
        When ``False`` (default), downloads only ``learned_states/**`` so the
        tracked ``config.yaml``, ``schedule.json``, and ``state.json`` in
        ``checkpoints/<name>/`` stay clean. Set ``True`` when downloading to a
        standalone folder outside ``checkpoints/``.
    """

    from huggingface_hub import snapshot_download

    raw = str(checkpoint).strip()
    repo_id = hf_repo
    local_dir: Path | None = Path(dest).resolve() if dest is not None else None

    if raw.lower() in _HF_REPO_TO_CHECKPOINT:
        name = _HF_REPO_TO_CHECKPOINT[raw.lower()]
        repo_id = repo_id or CHECKPOINT_HF_REPOS[name]
        local_dir = local_dir or (DEFAULT_CHECKPOINTS_DIR / name)
    elif raw in CHECKPOINT_HF_REPOS:
        repo_id = repo_id or CHECKPOINT_HF_REPOS[raw]
        local_dir = local_dir or (DEFAULT_CHECKPOINTS_DIR / raw)
    else:
        target = _resolve_checkpoint_target(checkpoint)
        folder = target if target.is_dir() else target.parent
        local_dir = local_dir or folder
        if repo_id is None:
            cfg_path = target if target.is_file() else folder / "config.yaml"
            if cfg_path.is_file():
                meta = load_yaml(cfg_path).get("paper") or {}
                if isinstance(meta, Mapping) and meta.get("hf_repo"):
                    repo_id = str(meta["hf_repo"])
            if repo_id is None and folder.name in CHECKPOINT_HF_REPOS:
                repo_id = CHECKPOINT_HF_REPOS[folder.name]

    if not repo_id:
        raise ValueError(
            f"Cannot determine Hugging Face repo for {checkpoint!r}. "
            f"Known checkpoints: {sorted(CHECKPOINT_HF_REPOS)}"
        )

    assert local_dir is not None
    local_dir.mkdir(parents=True, exist_ok=True)
    allow_patterns = None if include_metadata else ["learned_states/**"]
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
        token=token,
    )
    return local_dir


@dataclass(frozen=True)
class InferenceSpec:
    """Validated inference specification (safe to build and inspect on CPU)."""

    name: str
    config: EvaluationConfig
    adapter: ModelAdapter
    genome: Genome
    compiled_schedule: Any
    steps: int
    configured_steps: int
    block_calls: int
    learned_state: dict[str, Any] | None
    weights_path: Path | None
    state_dir: Path | None
    basis_dir: Path | None
    missing_learned_files: tuple[str, ...]
    paper_metadata: dict[str, Any] | None = None
    checkpoint_dir: Path | None = None

    @property
    def hf_repo(self) -> str | None:
        if self.paper_metadata and self.paper_metadata.get("hf_repo"):
            return str(self.paper_metadata["hf_repo"])
        return None

    @property
    def ready(self) -> bool:
        return not self.missing_learned_files

    def to_plan_dict(self) -> dict[str, Any]:
        plan: dict[str, Any] = {
            "name": self.name,
            "model": self.config.model_name,
            "family": self.adapter.family,
            "resolution": [self.config.height, self.config.width],
            "guidance_scale": self.config.guidance_scale,
            "dtype": self.config.dtype,
            "steps": self.steps,
            "configured_steps": self.configured_steps,
            "block_calls": self.block_calls,
            "loop_guidance": self.config.rae_loop_guidance,
            "is_no_loop": bool(self.genome.is_identity),
            "genome_sha256": self.genome.fingerprint,
            "adapter_sha256": (self.learned_state or {}).get("adapter_sha256"),
            "hf_repo": self.hf_repo,
            "weights_path": str(self.weights_path) if self.weights_path else None,
            "basis_dir": str(self.basis_dir) if self.basis_dir else None,
            "missing_learned_files": list(self.missing_learned_files),
            "ready": self.ready,
        }
        if self.config.hidream_fp8_weights:
            plan["fp8_weights"] = self.config.hidream_fp8_weights
        return plan


def _apply_eval_overrides(
    values: dict[str, Any],
    *,
    device: str | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    out = dict(values)
    evaluation = dict(out.get("evaluation") or {})
    if device is not None:
        evaluation["device"] = device
    if overrides:
        for key, value in overrides.items():
            if value is not None:
                evaluation[key] = value
    out["evaluation"] = evaluation
    return out


def resolve_checkpoint(
    checkpoint: str | Path,
    *,
    variant: str | None = None,
    device: str = "cuda",
    weights: str | Path | None = None,
    basis_dir: str | Path | None = None,
    state_dir: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> InferenceSpec:
    """Resolve a released JELLO checkpoint (short name, directory, YAML, or HF repo ID).

    Examples: ``"raev2"``, ``"checkpoints/raev2"``,
    ``"checkpoints/scale_rae_2_4b/loop_guidance.yaml"``, or
    ``"jello-diffusion/jello-raev2-siglip2-b"``.
    When a directory (or short name) is given, ``variant`` selects
    ``<variant>.yaml`` (default ``config.yaml``).
    """

    target = _resolve_checkpoint_target(checkpoint)
    if target.is_dir():
        filename = "config.yaml" if not variant else (
            variant if variant.endswith(".yaml") else f"{variant}.yaml"
        )
        config_path = target / filename
    else:
        config_path = target
    if not config_path.is_file():
        raise FileNotFoundError(
            f"checkpoint config not found: {config_path} "
            f"(known checkpoints: {', '.join(sorted(CHECKPOINT_HF_REPOS))})"
        )

    folder = config_path.parent
    raw = load_yaml(config_path)
    pick = raw.get("paper")
    if not isinstance(pick, Mapping):
        raise ValueError(
            f"{config_path} has no 'paper' checkpoint metadata; use resolve_from_files() instead"
        )

    state_path = folder / pick["state"]
    learned_state = json.loads(state_path.read_text(encoding="utf-8"))

    resolved_state_dir, resolved_basis_dir = _resolve_state_dir(
        state_dir=Path(state_dir) if state_dir is not None else None,
        basis_dir=Path(basis_dir) if basis_dir is not None else None,
        fallback_dir=folder,
        learned_state=learned_state,
    )
    eval_overrides = dict(overrides or {})
    if resolved_state_dir is not None:
        eval_overrides.setdefault("rae_state_dir", str(resolved_state_dir))
    merged = _apply_eval_overrides(raw, device=device, overrides=eval_overrides)
    config = EvaluationConfig.from_mapping(merged)
    adapter = get_model_adapter(config.model_name)

    schedule_path = folder / pick["schedule"]
    genome = _parse_genome_file(schedule_path)
    if genome.fingerprint != pick["genome_sha256"]:
        raise ValueError(
            f"schedule digest mismatch in {schedule_path}: "
            f"got {genome.fingerprint}, expected {pick['genome_sha256']}"
        )
    if isinstance(genome, TimeSpecificLoopGenome) and genome.num_steps != config.denoising_steps:
        raise ValueError(
            f"schedule has {genome.num_steps} steps, config expects {config.denoising_steps}"
        )

    spec = lora.AdapterSpec.from_config(config)
    if learned_state.get("adapter") != spec.to_dict():
        raise ValueError(
            f"learned-state adapter spec in {state_path} does not match {config_path}"
        )

    configured_steps = resolve_num_steps(genome, config.denoising_steps)
    compiled = adapter.compile_schedule(
        genome,
        configured_steps,
        num_blocks=config.num_blocks,
        loop_damping=config.loop_damping,
    )
    steps = adapter.denoising_calls_for(configured_steps)
    calls = _count_block_calls(adapter, config, compiled, steps)
    if overrides is None or (
        "rae_loop_guidance" not in overrides and "denoising_steps" not in overrides
    ):
        expected_calls = pick.get("block_calls")
        if expected_calls is not None and calls != int(expected_calls):
            raise ValueError(
                f"schedule gives {calls} block calls, checkpoint expects {expected_calls}"
            )

    search_roots = [folder]
    if resolved_state_dir is not None and resolved_state_dir != folder:
        search_roots.append(resolved_state_dir)
    weights_path = _resolve_weights_path(
        learned_state,
        explicit_weights=Path(weights) if weights is not None else None,
        search_roots=search_roots,
    )
    missing = _missing_learned_files(
        spec=spec,
        learned_state=learned_state,
        weights_path=weights_path,
        basis_dir=resolved_basis_dir,
        display_root=folder,
    )
    name = f"{folder.name}" if config_path.stem == "config" else f"{folder.name}_{config_path.stem}"
    return InferenceSpec(
        name=name,
        config=config,
        adapter=adapter,
        genome=genome,
        compiled_schedule=compiled,
        steps=steps,
        configured_steps=configured_steps,
        block_calls=calls,
        learned_state=learned_state,
        weights_path=weights_path,
        state_dir=resolved_state_dir,
        basis_dir=resolved_basis_dir,
        missing_learned_files=tuple(missing),
        paper_metadata=dict(pick),
        checkpoint_dir=folder,
    )


def resolve_from_run(
    run_dir: str | Path,
    *,
    candidate_index: int | None = None,
    candidate_id: str | None = None,
    split: str = "auto",
    device: str = "cuda",
    state_dir: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> InferenceSpec:
    """Resolve a candidate from a finished ``scripts/train.py`` output directory."""

    root = Path(run_dir).resolve()
    config_path = root / "config.json"
    result_path = root / "search_result.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"run config not found: {config_path}")
    if not result_path.is_file():
        raise FileNotFoundError(f"search result not found: {result_path}")

    raw = json.loads(config_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))

    records: list[Mapping[str, Any]] = []
    if split in {"auto", "heldout"} and result.get("holdout"):
        records = list(result["holdout"])
    elif result.get("pareto_front"):
        records = list(result["pareto_front"])
    elif isinstance(result.get("best"), Mapping):
        records = [result["best"]]
    if not records:
        raise ValueError(f"no candidates found in {result_path}")

    chosen: Mapping[str, Any] | None = None
    if candidate_id is not None:
        for rec in records:
            genome = _parse_genome_mapping(rec["genome"])
            if genome.fingerprint.startswith(candidate_id):
                chosen = rec
                break
        if chosen is None:
            raise ValueError(f"no candidate with fingerprint prefix {candidate_id!r} in {result_path}")
    elif candidate_index is not None:
        ordered = sorted(records, key=lambda r: float(r["evaluation"]["compute"]))
        if not (0 <= candidate_index < len(ordered)):
            raise IndexError(
                f"candidate_index {candidate_index} out of range (0..{len(ordered) - 1})"
            )
        chosen = ordered[candidate_index]
    else:
        chosen = max(
            records,
            key=lambda r: (
                float(r["evaluation"]["reward"]),
                -float(r["evaluation"]["compute"]),
            ),
        )

    genome = _parse_genome_mapping(chosen["genome"])
    learned_state = chosen.get("learned_state")
    learned_state_dict = dict(learned_state) if isinstance(learned_state, Mapping) else None
    configured_steps = resolve_num_steps(
        genome,
        (chosen.get("context") or {}).get("denoising_steps")
        or (raw.get("evaluation") or {}).get("denoising_steps"),
    )

    fallback_state_dir = root / "learned_states"
    resolved_state_dir, resolved_basis_dir = _resolve_state_dir(
        state_dir=Path(state_dir) if state_dir is not None else (
            fallback_state_dir if fallback_state_dir.is_dir() else None
        ),
        basis_dir=None,
        fallback_dir=root,
        learned_state=learned_state_dict,
    )
    eval_overrides = dict(overrides or {})
    eval_overrides.setdefault("denoising_steps", configured_steps)
    if resolved_state_dir is not None:
        eval_overrides.setdefault("rae_state_dir", str(resolved_state_dir))
    merged = _apply_eval_overrides(raw, device=device, overrides=eval_overrides)
    config = EvaluationConfig.from_mapping(merged)
    adapter = get_model_adapter(config.model_name)

    compiled = adapter.compile_schedule(
        genome,
        configured_steps,
        num_blocks=config.num_blocks,
        loop_damping=config.loop_damping,
    )
    steps = adapter.denoising_calls_for(configured_steps)
    calls = _count_block_calls(adapter, config, compiled, steps)
    spec = lora.AdapterSpec.from_config(config)
    roots = [p for p in (resolved_state_dir, root) if p is not None]
    weights_path = _resolve_weights_path(
        learned_state_dict, explicit_weights=None, search_roots=roots
    )
    missing = _missing_learned_files(
        spec=spec,
        learned_state=learned_state_dict,
        weights_path=weights_path,
        basis_dir=resolved_basis_dir,
        display_root=root,
    )
    return InferenceSpec(
        name=f"{root.name}_{genome.fingerprint[:10]}",
        config=config,
        adapter=adapter,
        genome=genome,
        compiled_schedule=compiled,
        steps=steps,
        configured_steps=configured_steps,
        block_calls=calls,
        learned_state=learned_state_dict,
        weights_path=weights_path,
        state_dir=resolved_state_dir,
        basis_dir=resolved_basis_dir,
        missing_learned_files=tuple(missing),
    )


def resolve_from_files(
    config_path: str | Path,
    *,
    schedule: str | Path | None = None,
    state: str | Path | None = None,
    weights: str | Path | None = None,
    basis_dir: str | Path | None = None,
    state_dir: str | Path | None = None,
    no_loop: bool = False,
    steps: int | None = None,
    device: str = "cuda",
    overrides: Mapping[str, Any] | None = None,
) -> InferenceSpec:
    """Resolve inference from an arbitrary config plus optional schedule/state/weights."""

    cfg_path = Path(config_path).resolve()
    raw = _load_mapping(cfg_path)
    if no_loop and schedule is not None:
        raise ValueError("pass either schedule or no_loop=True, not both")

    learned_state: dict[str, Any] | None = None
    state_folder: Path | None = None
    if state is not None:
        state_path = Path(state).resolve()
        state_folder = state_path.parent
        learned_state = json.loads(state_path.read_text(encoding="utf-8"))

    eval_overrides = dict(overrides or {})
    if no_loop and learned_state is None and weights is None:
        eval_overrides.setdefault("rae_adapter_rank", 0)
        eval_overrides.setdefault("rae_adapter_adaln_offsets", False)
        eval_overrides.setdefault("rae_adapter_lora_init", "gaussian")
        eval_overrides.setdefault("rae_adapter_nora_rank", 0)
    elif eval_overrides.get("rae_adapter_rank") == 0:
        eval_overrides.setdefault("rae_adapter_lora_init", "gaussian")
        eval_overrides.setdefault("rae_adapter_nora_rank", 0)
    elif learned_state and isinstance(learned_state.get("adapter"), Mapping):
        ad = learned_state["adapter"]
        for dst, src in (
            ("rae_adapter_rank", "rank"),
            ("rae_adapter_alpha", "alpha"),
            ("rae_adapter_lora_init", "lora_init"),
            ("rae_adapter_nora_rank", "nora_rank"),
            ("rae_adapter_nora_method", "nora_method"),
            ("rae_adapter_init_seed", "init_seed"),
            ("rae_adapter_init_scale", "init_scale"),
            ("rae_adapter_adaln_offsets", "adaln_offsets"),
            ("rae_adapter_targets", "targets"),
        ):
            if src in ad and dst not in eval_overrides:
                eval_overrides[dst] = ad[src]

    fallback_dir = (
        state_folder
        or (Path(weights).resolve().parent if weights is not None else None)
        or cfg_path.parent
    )
    resolved_state_dir, resolved_basis_dir = _resolve_state_dir(
        state_dir=Path(state_dir) if state_dir is not None else None,
        basis_dir=Path(basis_dir) if basis_dir is not None else None,
        fallback_dir=fallback_dir,
        learned_state=learned_state,
    )
    if resolved_state_dir is not None:
        eval_overrides.setdefault("rae_state_dir", str(resolved_state_dir))
    if steps is not None:
        eval_overrides["denoising_steps"] = int(steps)

    merged = _apply_eval_overrides(raw, device=device, overrides=eval_overrides)
    config = EvaluationConfig.from_mapping(merged)
    adapter = get_model_adapter(config.model_name)

    if schedule is not None:
        genome = _parse_genome_file(Path(schedule).resolve())
    else:
        genome = LoopGenome(num_blocks=config.num_blocks)

    configured_steps = resolve_num_steps(genome, steps if steps is not None else config.denoising_steps)
    if configured_steps != config.denoising_steps:
        merged["evaluation"]["denoising_steps"] = configured_steps
        config = EvaluationConfig.from_mapping(merged)

    compiled = adapter.compile_schedule(
        genome,
        configured_steps,
        num_blocks=config.num_blocks,
        loop_damping=config.loop_damping,
    )
    exec_steps = adapter.denoising_calls_for(configured_steps)
    calls = _count_block_calls(adapter, config, compiled, exec_steps)

    if weights is not None and learned_state is None:
        learned_state = {
            "gates": {},
            "adapter_ref": str(Path(weights).resolve()),
            "adapter": lora.AdapterSpec.from_config(config).to_dict(),
        }

    search_roots = [
        p
        for p in (state_folder, resolved_state_dir, cfg_path.parent)
        if p is not None
    ]
    weights_path = _resolve_weights_path(
        learned_state,
        explicit_weights=Path(weights) if weights is not None else None,
        search_roots=search_roots,
    )
    spec = lora.AdapterSpec.from_config(config)
    missing = _missing_learned_files(
        spec=spec,
        learned_state=learned_state,
        weights_path=weights_path,
        basis_dir=resolved_basis_dir,
        display_root=None,
    )
    return InferenceSpec(
        name=cfg_path.stem,
        config=config,
        adapter=adapter,
        genome=genome,
        compiled_schedule=compiled,
        steps=exec_steps,
        configured_steps=configured_steps,
        block_calls=calls,
        learned_state=learned_state,
        weights_path=weights_path,
        state_dir=resolved_state_dir,
        basis_dir=resolved_basis_dir,
        missing_learned_files=tuple(missing),
    )


class JelloInference:
    """High-level inference handle for any JELLO backbone, schedule, and adapter weights."""

    def __init__(self, spec: InferenceSpec, *, _reloader: Any = None) -> None:
        self.spec = spec
        self._reloader = _reloader
        self._generator: Any | None = None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        *,
        variant: str | None = None,
        device: str = "cuda",
        weights: str | Path | None = None,
        basis_dir: str | Path | None = None,
        state_dir: str | Path | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> "JelloInference":
        def _reload() -> InferenceSpec:
            return resolve_checkpoint(
                checkpoint,
                variant=variant,
                device=device,
                weights=weights,
                basis_dir=basis_dir,
                state_dir=state_dir,
                overrides=overrides,
            )

        return cls(_reload(), _reloader=_reload)

    @classmethod
    def from_run(
        cls,
        run_dir: str | Path,
        *,
        candidate_index: int | None = None,
        candidate_id: str | None = None,
        split: str = "auto",
        device: str = "cuda",
        state_dir: str | Path | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> "JelloInference":
        return cls(
            resolve_from_run(
                run_dir,
                candidate_index=candidate_index,
                candidate_id=candidate_id,
                split=split,
                device=device,
                state_dir=state_dir,
                overrides=overrides,
            )
        )

    @classmethod
    def from_files(
        cls,
        config_path: str | Path,
        *,
        schedule: str | Path | None = None,
        state: str | Path | None = None,
        weights: str | Path | None = None,
        basis_dir: str | Path | None = None,
        state_dir: str | Path | None = None,
        no_loop: bool = False,
        steps: int | None = None,
        device: str = "cuda",
        overrides: Mapping[str, Any] | None = None,
    ) -> "JelloInference":
        return cls(
            resolve_from_files(
                config_path,
                schedule=schedule,
                state=state,
                weights=weights,
                basis_dir=basis_dir,
                state_dir=state_dir,
                no_loop=no_loop,
                steps=steps,
                device=device,
                overrides=overrides,
            )
        )

    def download(self, *, token: str | None = None, revision: str | None = None) -> Path:
        """Download missing checkpoint weights from Hugging Face and refresh the spec."""

        if not self.spec.hf_repo or self.spec.checkpoint_dir is None:
            raise ValueError(
                f"checkpoint {self.spec.name!r} has no Hugging Face repo configured for automatic download"
            )
        dest = download_checkpoint(
            self.spec.checkpoint_dir,
            dest=self.spec.checkpoint_dir,
            hf_repo=self.spec.hf_repo,
            token=token,
            revision=revision,
            include_metadata=False,
        )
        if self._reloader is not None:
            self.spec = self._reloader()
        return dest

    def plan(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this inference setup (no GPU needed)."""

        return self.spec.to_plan_dict()

    def load(self, *, verify_sha: bool = True) -> Any:
        """Load the pretrained backbone, compile the loop schedule, and attach weights."""

        if self._generator is not None:
            return self._generator
        if self.spec.missing_learned_files:
            missing_str = ", ".join(self.spec.missing_learned_files)
            hint_lines = [f"Missing JELLO learned weight files: {missing_str}"]
            if self.spec.hf_repo and self.spec.checkpoint_dir is not None:
                folder_name = self.spec.checkpoint_dir.name
                hint_lines.extend(
                    [
                        "Download them from Hugging Face with either:",
                        f"  python scripts/download_checkpoints.py {folder_name}",
                        f'  hf download {self.spec.hf_repo} --include "learned_states/*" --local-dir checkpoints/{folder_name}',
                        "Or re-run scripts/infer.py with --download to fetch them automatically.",
                    ]
                )
            else:
                hint_lines.append(
                    "Pass --weights / --state-dir / --basis-dir, or run with --plan to inspect requirements."
                )
            raise FileNotFoundError("\n".join(hint_lines))

        import torch

        learned = self.spec.learned_state
        if (
            verify_sha
            and learned is not None
            and self.spec.weights_path is not None
            and learned.get("adapter_sha256")
        ):
            digest = lora._tensor_digest(lora.load_state_file(self.spec.weights_path))
            if digest != learned["adapter_sha256"]:
                raise ValueError(
                    f"Adapter weights digest mismatch for {self.spec.weights_path}: "
                    f"got {digest}, expected {learned['adapter_sha256']}"
                )

        torch.set_float32_matmul_precision(self.spec.config.matmul_precision)
        generator = self.spec.adapter.build_generator(self.spec.config)
        apply_state = None
        if learned is not None:
            apply_state = dict(learned)
            if self.spec.weights_path is not None:
                apply_state["adapter_ref"] = str(self.spec.weights_path)
        self.spec.adapter.apply_genome(
            generator,
            self.spec.genome,
            steps=self.spec.configured_steps,
            num_blocks=self.spec.config.num_blocks,
            genome_name=self.spec.name,
            loop_damping=self.spec.config.loop_damping,
            learned_state=apply_state,
        )
        self._generator = generator
        return generator

    def generate(
        self,
        prompts: Sequence[str],
        *,
        seeds: Sequence[int] = (0,),
        batch_size: int | None = None,
        height: int | None = None,
        width: int | None = None,
        verify_sha: bool = True,
    ) -> list[list[Any]]:
        """Generate PIL images for ``prompts`` across ``seeds`` (returns ``[prompt][seed]``)."""

        prompt_list = [str(p) for p in prompts]
        seed_list = [int(s) for s in seeds]
        if not prompt_list:
            return []
        if not seed_list:
            raise ValueError("seeds must be non-empty")

        generator = self.load(verify_sha=verify_sha)
        embeddings = generator.encode_prompts(prompt_list)
        row_seeds = [seed for _ in prompt_list for seed in seed_list]
        return generator.generate_images(
            embeddings,
            images_per_prompt=len(seed_list),
            height=height if height is not None else self.spec.config.height,
            width=width if width is not None else self.spec.config.width,
            row_seeds=row_seeds,
            max_rows_per_call=batch_size if batch_size is not None else self.spec.config.batch_size,
        )


__all__ = [
    "CHECKPOINT_HF_REPOS",
    "InferenceSpec",
    "JelloInference",
    "download_checkpoint",
    "resolve_checkpoint",
    "resolve_from_files",
    "resolve_from_run",
]
