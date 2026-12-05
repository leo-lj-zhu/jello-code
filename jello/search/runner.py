"""Command-line runner for evolutionary static segment-loop search.

The runner owns experiment provenance and evaluation lifecycle; the search
implementation owns genomes and genetic operators.  It can therefore run on a
CPU-only machine with ``DummyEvaluator`` while producing the same manifest shape a GPU
run will use later.

Example CPU smoke run::

    python scripts/train.py \
      --config configs/train/smoke.yaml \
      --output-dir runs/smoke

The training configs under ``configs/train/`` select a backbone and need a CUDA
machine with its weights and reward models.  The default smoke path never
imports a model or downloads weights.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import functools
import hashlib
import inspect
import json
import os
import platform
import random
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from jello.search.evaluator import (
    DummyEvaluator,
    EvaluationConfig,
    EvaluationContext,
    PixArtEvaluator,
    build_prompt_split,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "train" / "smoke.yaml"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "runs" / "latest"

# Bump this whenever the units used by search caches/frontiers change.  It is
# deliberately part of the runner fingerprint so a checkpoint produced by the
# old block-call-only accounting cannot be resumed as if it contained TMAC
# measurements.
COMPUTE_ACCOUNTING_VERSION = "loop_dit_compute_v2"

# Population initialization is part of the experiment definition: changing it
# changes generation zero even when every model/evaluation setting is the
# same.  Keep a separate version marker so manifests created before the local
# short-loop prior was introduced cannot be resumed accidentally.
#
# v3 rebalances the local prior's coverage after analysing pilot searches:
# budgets now span the feasible range instead of clustering at both ends,
# segment counts sample interior values so seed repeat counts are not
# bimodal, and positional coverage is a set cover over multi-block genomes
# rather than one single-block seed per position.
INITIALIZATION_STRATEGY_VERSION = "loop_dit_initialization_v3"
_SEED_STRATEGIES = frozenset({"local", "balanced", "gated"})


DEFAULT_CONFIG: dict[str, Any] = {
    "name": "pixart_alpha_loop_search",
    "evaluation": {
        "model_name": "pixart_alpha",
        "transformer_weights": "PixArt-alpha/PixArt-XL-2-256x256",
        "pipeline_weights": "PixArt-alpha/PixArt-XL-2-1024-MS",
        "pipeline_name": "pixart_alpha",
        "num_blocks": 28,
        "denoising_steps": 20,
        "reference_steps": [20, 50],
        "height": 256,
        "width": 256,
        "dtype": "float16",
        "device": "cpu",
        "devices": None,
        "batch_size": 100,
        "images_per_prompt": 1,
        "guidance_scale": 4.5,
        "prompts": "prompts/ImageRewardPrompts.txt",
        "num_prompts": 100,
        "train_fraction": 0.8,
        "split_seed": 0,
        "start_seed": 0,
        "seed_step": 1,
        "scorer": "ImageReward-v1.0",
        "score_batch_size": 256,
        "evaluator": "dummy",
        "save_images": False,
        "warmup_runs": 0,
        # How the traversals of a looped segment combine: "block" damps each
        # block's own residual by 1/K, "segment" damps the whole traversal's
        # chord once (every run before 2026-09-12 used this), "none" is the
        # naive g(x)^K.  All three cost the same number of block calls.  See
        # jello/genome/damping.py.
        "loop_damping": "block",
    },
    "search": {
        "population_size": 12,
        "generations": 5,
        "mutation_rate": 0.30,
        "crossover_rate": 0.70,
        "max_loops": 4,
        "max_traversals": 3,
        # Search independent loop schedules at every denoising timestep.
        # Set false for the original static-across-time ablation.
        "time_specific": True,
        "seed": 0,
        "evaluation_budget": 0,
        "cache_scope": "run",
        # Redraw the paired prompt/seed block once per generation so a long
        # search cannot overfit one noise draw.  Off by default; see
        # SearchConfig.shuffle_seeds for the cost (parents are re-evaluated
        # on the new draw each generation).
        "shuffle_seeds": False,
        "seed_shuffle_stride": 100000,
        "seed_shuffle_pool": 1024,
        # Learned-state controls.  The generic runner remains
        # frozen by default; model configs opt in only when their evaluator
        # exposes a differentiable inner-loop objective.
        "inheritance": "reset",
        "inner_steps": 0,
        "learning_rate": 1.0e-3,
        "weight_decay": 0.0,
        "grad_clip": 1.0,
        "adaptation_seed": None,
        # A traversal bound is resolved from the candidate/reference step
        # counts at run time.  Keep this unset so a 10-vs-25 experiment cannot
        # accidentally inherit the old 20-vs-50 (28*50) cap.
        "compute_cap": None,
        "checkpoint_path": "checkpoint.json",
        "seeds": {
            "enabled": True,
            "seed": None,
            # The local prior concentrates generation zero on short loops.
            # Set this to ``balanced`` for the former equivalent-step grid.
            "strategy": "local",
            # ``balanced`` derives this from evaluation.denoising_steps and
            # reference_steps unless the caller supplies an explicit tier
            # list. ``local`` leaves this unset and chooses direct extra-call
            # budgets in ``seeds.py``.
            "equivalent_steps": None,
            "families": None,
            # Local dominant pools avoid this many blocks at either endpoint;
            # the exploration tail still covers endpoint positions.
            "boundary_width": 2,
            "stratified_random_fill": True,
            # Under variable-K search, spread the library over
            # [min_num_steps, max_num_steps] instead of lifting every seed at
            # one step count.  "fixed" restores the old behaviour.
            "k_spacing": "uniform",
        },
    },
    "run": {
        "evaluate_baselines": True,
        "resume_strict": True,
    },
}


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` onto ``base``, aliasing nothing.

    """

    merged: dict[str, Any] = {}
    for key in base:
        base_value = base[key]
        if key in override:
            override_value = override[key]
            if isinstance(override_value, Mapping) and isinstance(base_value, Mapping):
                merged[key] = _deep_merge(base_value, override_value)  # type: ignore[arg-type]
            else:
                merged[key] = override_value
        else:
            merged[key] = _deep_merge(base_value, {}) if isinstance(base_value, Mapping) else base_value
    for key, value in override.items():
        if key not in base:
            merged[key] = value
    return merged


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML/JSON config over the checked-in smoke defaults."""

    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        from jello.config import load_yaml

        parsed = load_yaml(path)
    else:
        parsed = json.loads(path.read_text())
    if not isinstance(parsed, Mapping):
        raise ValueError(f"Config must contain a mapping: {path}")
    output = _deep_merge(DEFAULT_CONFIG, parsed)
    output["_config_path"] = str(path)
    return output


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def config_fingerprint(
    config: Mapping[str, Any], *, prompt_source_sha256: str
) -> str:
    """Fingerprint all state that can change candidate scores.

    Output paths and host details are excluded.  Model/runtime versions are
    included in the manifest separately so a resumed run can be audited even
    when a future runtime chooses not to reject the resume.
    """

    from jello.search.evolution import LATENCY_ONLY_CONFIG_KEYS

    def immutable(value: Any, path: tuple[str, ...] = ()) -> Any:
        if isinstance(value, Mapping):
            result: dict[str, Any] = {}
            for key, item in value.items():
                key = str(key)
                if key in {"_config_path", "output_dir"} or path == ("run",):
                    continue
                # These are lifecycle controls: extending a run's generation
                # count or evaluation budget is a valid resume operation and
                # must not invalidate the population checkpoint.
                if path == ("search",) and key in {
                    "generations",
                    "evaluation_budget",
                    "checkpoint_path",
                }:
                    continue
                # Compilation is a pure latency choice: an eager and a compiled
                # worker execute the same arithmetic, so toggling it (or moving
                # the cache directory between hosts) must not invalidate a
                # population checkpoint.  Same rationale as the worker thread
                # caps in ``parallel_evaluation``, which stay out of the config
                # entirely for this reason.
                # PixelUMM / RAE memory and latency switches run the same
                # arithmetic either way (see EvaluationConfig); the search's
                # resume check ignores the same keys.
                if path == ("evaluation",) and key in LATENCY_ONLY_CONFIG_KEYS:
                    continue
                result[key] = immutable(item, path + (key,))
            return result
        if isinstance(value, (tuple, list)):
            return [immutable(item, path) for item in value]
        return value

    payload = {
        "config": immutable(config),
        "prompt_source_sha256": prompt_source_sha256,
        "compute_accounting_version": COMPUTE_ACCOUNTING_VERSION,
        "initialization_strategy_version": INITIALIZATION_STRATEGY_VERSION,
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {key: _jsonable(item) for key, item in dataclasses.asdict(value).items()}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except Exception:
            pass
    if hasattr(value, "to_dict") and callable(value.to_dict):
        try:
            return _jsonable(value.to_dict())
        except Exception:
            pass
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(value), indent=2, sort_keys=True, default=str) + "\n")


def _runtime_metadata() -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pid": os.getpid(),
    }
    try:
        import torch

        metadata["torch"] = torch.__version__
        metadata["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            metadata["cuda_device"] = torch.cuda.get_device_name(0)
    except Exception as exc:
        metadata["torch_error"] = repr(exc)
    return metadata


def _normalized_devices(evaluation_config: Any) -> list[str] | None:
    """The explicit worker device list on a config, as a list of strings."""

    devices = getattr(evaluation_config, "devices", None)
    if devices is None:
        return None
    if isinstance(devices, str):
        return [devices]
    return [str(device) for device in devices]


def build_evaluator(
    evaluation_config: EvaluationConfig,
    *,
    prompt_split: Any,
    output_dir: Path,
    stateful_search: bool = False,
) -> Any:
    from jello.models.families import registered_adapters
    from jello.search.evaluator_specs import (
        EvaluatorSpecFactory,
        evaluator_spec,
        is_dummy_kind,
    )
    from jello.genome.topology import canonical_model_id

    kind = str(evaluation_config.evaluator).lower()
    if is_dummy_kind(kind):
        return DummyEvaluator(evaluation_config, prompt_split=prompt_split)
    # An out-of-tree evaluator (any ``module:callable`` spec)
    # owns its own model loading, scoring, and multi-device placement rules.
    # It is still dispatched through MultiGPUEvaluator for a device list, so
    # a non-diffusion experiment gets process-isolated multi-GPU search for
    # free.
    spec = evaluator_spec(kind)
    if spec is not None:
        devices = _normalized_devices(evaluation_config)
        if devices and len(devices) > 1:
            from jello.search.parallel import MultiGPUEvaluator

            return MultiGPUEvaluator(
                evaluation_config,
                tuple(devices),
                prompt_split=prompt_split,
                output_dir=output_dir,
                evaluator_factory=EvaluatorSpecFactory(spec),
            )
        if devices:
            requested_device = str(devices[0])
            if requested_device != str(evaluation_config.device):
                evaluation_config = dataclasses.replace(
                    evaluation_config, device=requested_device
                )
        return EvaluatorSpecFactory(spec)(
            evaluation_config, prompt_split, output_dir
        )
    # ``real``/``diffusion`` select the model-backed evaluator and let
    # ``model_name`` choose the family; a family name is also accepted
    # directly so existing ``evaluator: pixart`` configs keep working and a
    # new family needs no change here.
    if kind in {"real", "diffusion", "model"} or canonical_model_id(
        kind
    ) in registered_adapters():
        devices = _normalized_devices(evaluation_config)
        per_device = int(getattr(evaluation_config, "workers_per_device", 1) or 1)
        devices = [device for device in devices or () for _ in range(per_device)]
        if devices and len(devices) > 1:
            # Keep process/worker construction in the dedicated adapter.  A
            # direct import makes the configured worker contract explicit and
            # avoids silently accepting a stale compatibility factory.
            from jello.search.parallel import MultiGPUEvaluator

            pool = MultiGPUEvaluator(
                evaluation_config,
                tuple(devices),
                prompt_split=prompt_split,
                output_dir=output_dir,
                allow_shared_devices=per_device > 1,
            )
            if stateful_search and not getattr(pool, "supports_learned_state", False):
                raise ValueError(
                    "Lamarckian/Baldwinian RAE adaptation requires an evaluator "
                    "that can transfer candidate-specific learned state; this "
                    "multi-device evaluator cannot. Set evaluation.devices to "
                    "one CUDA device or disable search inheritance."
                )
            return pool
        if devices:
            # A one-device list is still an explicit placement request.  Use
            # the ordinary evaluator, but ensure its model/scorer load on the
            # requested device rather than the scalar default in ``device``.
            requested_device = str(devices[0])
            if requested_device != str(evaluation_config.device):
                evaluation_config = dataclasses.replace(
                    evaluation_config, device=requested_device
                )
        return PixArtEvaluator(
            evaluation_config,
            prompt_split=prompt_split,
            output_dir=output_dir,
        )
    raise ValueError(
        f"Unknown evaluator {evaluation_config.evaluator!r}; expected 'dummy', "
        f"'real', or one of {registered_adapters()}"
    )


def _derived_equivalent_steps(
    evaluation: EvaluationConfig,
    search_values: Mapping[str, Any] | None = None,
) -> list[int]:
    """Return the default compute tiers for this candidate/reference setup.

    A tier is expressed in equivalent no-loop denoising steps.  The candidate
    step count is always present (and becomes the identity tier); reference
    counts below the candidate cannot be reached by adding loop traversals and
    are therefore omitted from the seed grid.  References are still evaluated
    and reported at the end of the run.
    """

    # Keep the seed grid in one place: ``seeds.default_equivalent_steps``
    # converts the effective SearchConfig cap into a feasible equivalent-step
    # endpoint and allocates its seven tiers.  Reimplementing that arithmetic
    # here caused explicit caps larger than the reference list to be ignored.
    from jello.search.evolution import SearchConfig
    from jello.search.seeds import default_equivalent_steps

    values = dict(search_values or {})
    values.setdefault("num_blocks", int(evaluation.num_blocks))
    values.setdefault("denoising_steps", int(evaluation.denoising_steps))
    values.setdefault(
        "baseline_steps",
        max(int(evaluation.denoising_steps), *(int(step) for step in evaluation.reference_steps)),
    )
    if not any(
        key in values and values[key] is not None
        for key in (
            "compute_cap",
            "max_compute",
            "max_total_block_calls",
            "max_block_calls_per_step",
        )
    ):
        values["compute_cap"] = int(evaluation.num_blocks) * max(
            int(evaluation.denoising_steps),
            *(int(step) for step in evaluation.reference_steps),
        )
    config = SearchConfig.from_dict(values)
    derived = list(default_equivalent_steps(config))
    candidate_steps = int(evaluation.denoising_steps)
    cap_steps = max(derived, default=candidate_steps)
    # Reference points add useful resolution when they fit the actual search
    # cap.  A reference beyond that cap is still evaluated as a final report
    # baseline, but cannot describe a feasible seed budget.
    return sorted(
        {
            *derived,
            *(
                int(step)
                for step in evaluation.reference_steps
                if candidate_steps <= int(step) <= cap_steps
            ),
        }
    )


def _seed_strategy(seed_options: Mapping[str, Any] | None) -> str:
    """Return the normalized initial-population strategy.

    ``local`` is intentionally the runner default.  Keeping the normalization
    in the runner means all entry points (config files, direct ``run_search``
    calls, and the dry-run artifact) record the same explicit value instead of
    relying on a default hidden inside ``seeds.py``.
    """

    raw = seed_options.get("strategy", "local") if seed_options else "local"
    strategy = "local" if raw is None else str(raw).strip().lower()
    if strategy not in _SEED_STRATEGIES:
        allowed = ", ".join(sorted(_SEED_STRATEGIES))
        raise ValueError(f"search.seeds.strategy must be one of: {allowed}")
    return strategy


def _seed_boundary_width(seed_options: Mapping[str, Any] | None) -> int:
    """Return the validated endpoint exclusion width for local seeding."""

    raw = seed_options.get("boundary_width", 2) if seed_options else 2
    if raw is None:
        raw = 2
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError("search.seeds.boundary_width must be a non-negative integer")
    return int(raw)


def _seed_k_spacing(seed_options: Mapping[str, Any] | None) -> str:
    """Return how the seed library is distributed over the K axis.

    ``uniform`` (the default under variable-K search) spreads the library
    across ``[min_num_steps, max_num_steps]``.  ``fixed`` reproduces the
    historical behaviour of lifting every seed at ``seed_num_steps``.
    """

    raw = seed_options.get("k_spacing", "uniform") if seed_options else "uniform"
    if raw is None:
        raw = "uniform"
    spacing = str(raw).lower()
    if spacing not in {"uniform", "fixed"}:
        raise ValueError("search.seeds.k_spacing must be 'uniform' or 'fixed'")
    return spacing


def _resolve_run_defaults(
    loaded: dict[str, Any], evaluation: EvaluationConfig
) -> tuple[dict[str, Any], list[int]]:
    """Resolve step-dependent defaults before fingerprinting or searching.

    The checked-in configs intentionally leave the traversal cap and seed
    tiers unset.  Resolving them here prevents a run such as 10-vs-25 from
    inheriting values derived from the historical 20-vs-50 experiment.  Any
    explicitly supplied cap/tier remains authoritative.
    """

    search = loaded.get("search")
    if not isinstance(search, dict):
        search = dict(search or {}) if isinstance(search, Mapping) else {}
        loaded["search"] = search

    candidate_steps = int(evaluation.denoising_steps)
    reference_steps = tuple(int(step) for step in evaluation.reference_steps)
    comparison_steps = (candidate_steps, *reference_steps)
    max_reference_steps = max(comparison_steps)

    # SearchConfig accepts several historical spellings for an explicit
    # traversal budget.  Derive ``compute_cap`` only when none is present.
    cap_keys = (
        "compute_cap",
        "max_compute",
        "max_total_block_calls",
        "max_block_calls_per_step",
    )
    if not any(key in search and search[key] is not None for key in cap_keys):
        search["compute_cap"] = int(evaluation.num_blocks) * max_reference_steps
    if search.get("baseline_steps") is None:
        search["baseline_steps"] = max_reference_steps

    raw_seeds = search.get("seeds")
    if raw_seeds is None:
        seed_options: dict[str, Any] = {}
    elif isinstance(raw_seeds, Mapping):
        seed_options = dict(raw_seeds)
    else:
        raise ValueError("search.seeds must be a mapping when provided")
    strategy = _seed_strategy(seed_options)
    # ``balanced`` retains the historical equivalent-step grid.  ``local``
    # deliberately leaves an omitted tier list unset: the seed library then
    # works directly in extra block-call budgets, including the cheap 1--4
    # call region where the pilot frontier has its strongest signal.
    seed_options["strategy"] = strategy
    seed_options["boundary_width"] = _seed_boundary_width(seed_options)
    tiers = _derived_equivalent_steps(evaluation, search) if strategy == "balanced" else []
    if (
        strategy == "balanced"
        and seed_options.get("enabled", True)
        and seed_options.get("equivalent_steps") is None
    ):
        seed_options["equivalent_steps"] = list(tiers)
    search["seeds"] = seed_options

    # Normalise a scalar device into the same shape used by the multi-GPU
    # evaluator.  An explicit list is kept intact so it participates in the
    # run fingerprint and manifest provenance.
    evaluation_values = loaded.get("evaluation")
    if isinstance(evaluation_values, Mapping):
        evaluation_values = dict(evaluation_values)
        devices = evaluation_values.get("devices")
        if devices is not None:
            if isinstance(devices, str):
                devices = [devices]
            else:
                devices = [str(device) for device in devices]
            if not devices:
                raise ValueError("evaluation.devices must contain at least one device")
            evaluation_values["devices"] = devices
            loaded["evaluation"] = evaluation_values
    return loaded, tiers


def _make_search_config(
    search_values: Mapping[str, Any], *, output_dir: Path, evaluation: EvaluationConfig
) -> tuple[Any, dict[str, Any] | None]:
    """Instantiate the concrete search configuration used by this runner.

    Returns ``(search_config, seed_options)``.  ``seeds`` is popped off the
    mapping before construction: ``SearchConfig`` has no ``seeds`` field, and
    keeping it out of ``to_dict``/the checkpoint payload means the seed
    library never has to round-trip through checkpoint resume validation.
    """

    from jello.search.evolution import SearchConfig

    values = dict(search_values)
    seed_options = values.pop("seeds", None)
    values.setdefault("num_blocks", evaluation.num_blocks)
    values.setdefault("denoising_steps", evaluation.denoising_steps)
    values.setdefault("baseline_steps", max(evaluation.denoising_steps, *evaluation.reference_steps))
    values.setdefault("batch_size", evaluation.batch_size)
    values.setdefault("cfg_rows", 2 * evaluation.batch_size)
    if not any(
        key in values and values[key] is not None
        for key in (
            "compute_cap",
            "max_compute",
            "max_total_block_calls",
            "max_block_calls_per_step",
        )
    ):
        values["compute_cap"] = evaluation.num_blocks * max(
            evaluation.denoising_steps, *evaluation.reference_steps
        )
    if isinstance(seed_options, Mapping):
        seed_options = dict(seed_options)
        strategy = _seed_strategy(seed_options)
        seed_options["strategy"] = strategy
        seed_options["boundary_width"] = _seed_boundary_width(seed_options)
        seed_options["k_spacing"] = _seed_k_spacing(seed_options)
    else:
        strategy = "local"
    if (
        isinstance(seed_options, Mapping)
        and strategy == "balanced"
        and seed_options.get("enabled", True)
        and seed_options.get("equivalent_steps") is None
    ):
        seed_options["equivalent_steps"] = _derived_equivalent_steps(evaluation, values)
    if str(values.get("inheritance", "")).strip().lower() == "shared":
        # The shared backbone's per-generation adapters and optimizer snapshots
        # live beside the learned states, so they are synced with them.
        shared = dict(values.get("shared") or {})
        if not shared.get("state_dir"):
            root = getattr(evaluation, "rae_state_dir", None) or output_dir / "learned_states"
            shared["state_dir"] = str(Path(root) / "shared")
        values["shared"] = shared
    checkpoint = values.get("checkpoint_path")
    if checkpoint:
        checkpoint_path = Path(str(checkpoint))
        if not checkpoint_path.is_absolute():
            checkpoint_path = output_dir / checkpoint_path
        values["checkpoint_path"] = checkpoint_path
    # ``from_dict`` filters unknown keys, so a future ``search.*`` block needs
    # no popping here beyond ``seeds`` (which has no place in SearchConfig at
    # all -- see the docstring above).
    return SearchConfig.from_dict(values), seed_options


def _initial_search_config(search_config: Any) -> Any:
    """``SearchConfig.initial_config()`` (generation 0's K range) when available."""

    initial = getattr(search_config, "initial_config", None)
    return initial() if callable(initial) else search_config


def _seed_records(search_config: Any, seed_options: Mapping[str, Any] | None) -> tuple[Any, ...]:
    """Build the structured seed library described by ``search.seeds``.

    A thin wrapper around :func:`jello.search.seeds.build_seed_population`
    so both the manifest/``seed_population.json`` provenance (written even on
    a ``--dry-run``) and :func:`_construct_search` derive the same library
    from the same options.
    """

    if not seed_options or not seed_options.get("enabled", True):
        return ()
    from jello.search.seeds import build_seed_population

    kwargs: dict[str, Any] = {"size": max(0, search_config.population_size - 1)}
    if seed_options.get("seed") is not None:
        kwargs["seed"] = seed_options["seed"]
    if seed_options.get("equivalent_steps") is not None:
        kwargs["equivalent_steps"] = seed_options["equivalent_steps"]
    if seed_options.get("families") is not None:
        kwargs["families"] = seed_options["families"]
    kwargs["strategy"] = _seed_strategy(seed_options)
    kwargs["boundary_width"] = _seed_boundary_width(seed_options)
    if kwargs["strategy"] == "gated":
        # Gated seeds are sized to their own K, so the K grid is chosen here
        # rather than by _spread_seeds_over_k.
        kwargs["k_spacing"] = _seed_k_spacing(seed_options)
    # Generation 0 is drawn inside ``search.initial_num_steps_range`` when set.
    return build_seed_population(_initial_search_config(search_config), **kwargs)


def _uniform_k_grid(count: int, low: int, high: int) -> tuple[int, ...]:
    """``count`` step counts spread evenly over the inclusive ``[low, high]``.

    Both endpoints are covered when ``count >= 2``; interior points are
    rounded onto the integer grid.  Duplicates are kept rather than collapsed:
    removing them would silently shrink the population and bias coverage
    toward whichever end of the range happens to round apart.
    """

    if count <= 0:
        return ()
    if count == 1 or high <= low:
        return (low,) * count
    span = high - low
    return tuple(
        int(round(low + span * index / (count - 1))) for index in range(count)
    )


def _spread_seeds_over_k(
    genomes: Sequence[Any], search_config: Any, *, seed: int
) -> tuple[Any, ...]:
    """Lift a static seed population onto a uniform grid of step counts.

    The seed library is a prior over *loop programs*; it carries no K.  Lifting
    every member at ``_default_num_steps`` puts the whole population on one
    step count, and because a K mutation moves by only one or two steps the
    search then explores the K axis at the speed of a random walk from a
    single point.  Spreading the same library over an even grid across
    ``[min_num_steps, max_num_steps]`` keeps the loop-structure prior exactly
    as it is while making K a genuinely initialized dimension.
    """

    from jello.genome.representation import TimeSpecificLoopGenome, resample_genome
    from jello.search.evolution import _as_time_specific, _repair_genome

    if not genomes:
        return ()
    grid = _uniform_k_grid(
        len(genomes),
        int(search_config.min_num_steps),
        int(search_config.max_num_steps),
    )
    rng = random.Random(int(seed))
    lifted: list[Any] = []
    for genome, steps in zip(genomes, grid):
        if isinstance(genome, TimeSpecificLoopGenome):
            # Time-specific seeds (``gated``) already carry a K they were
            # sized for; resampling would overflow that K's per-step budget.
            lifted.append(genome)
            continue
        base = _as_time_specific(genome, search_config)
        candidate = resample_genome(base, int(steps))
        lifted.append(_repair_genome(candidate, search_config, rng=rng))
    return tuple(lifted)


def _construct_search(
    search_config: Any,
    evaluator: Any,
    output_dir: Path,
    *,
    seed_options: Mapping[str, Any] | None = None,
) -> Any:
    from jello.search.evolution import EvolutionarySearch

    records = _seed_records(search_config, seed_options)
    initial_population = tuple(record.genome for record in records)
    # Under variable K the seed library has to be spread over the K axis or
    # generation zero starts at one step count; see _spread_seeds_over_k.
    if (
        search_config.evolve_num_steps
        and initial_population
        and _seed_k_spacing(seed_options) == "uniform"
    ):
        initial_population = _spread_seeds_over_k(
            initial_population, _initial_search_config(search_config), seed=search_config.seed
        )
    genome_factory = None
    if (
        seed_options
        and seed_options.get("enabled", True)
        and seed_options.get("stratified_random_fill", True)
    ):
        from jello.search.seeds import stratified_random_genome

        # Search calls factories with ``(rng, config)``.  Bind the strategy
        # here so filler genomes follow the same prior as the deterministic
        # seed library, while keeping SearchConfig's factory protocol intact.
        genome_factory = functools.partial(
            stratified_random_genome,
            strategy=_seed_strategy(seed_options),
            boundary_width=_seed_boundary_width(seed_options),
        )
    # Both are passed, not either/or: initial_population carries the
    # deterministic, auditable seed library, while genome_factory
    # (stratified_random_genome) covers any slots left when the library is
    # smaller than population_size -- a small max_loops with a large
    # population_size, or a caller-restricted seed families list.
    return EvolutionarySearch(
        config=search_config,
        evaluator=evaluator,
        initial_population=initial_population,
        genome_factory=genome_factory,
    )


def _result_payload(result: Any) -> dict[str, Any]:
    if isinstance(result, Mapping):
        return dict(result)
    payload: dict[str, Any] = {"type": type(result).__name__}
    for name in (
        "best",
        "best_genome",
        "history",
        "records",
        "population",
        "generations",
        "evaluations",
        "pareto_front",
        "frontier",
        "baseline",
        "holdout",
        "generation",
        "cache_hits",
        "cache_misses",
        "budget_exhausted",
        "checkpoint_path",
    ):
        if hasattr(result, name):
            payload[name] = getattr(result, name)
    if not payload or len(payload) == 1:
        payload["value"] = result
    return payload


def _collect_genomes(value: Any, *, _seen: set[int] | None = None) -> list[Any]:
    """Collect unique loop genomes from a search result object.

    Search implementations commonly wrap a genome in an evaluation record or
    a Pareto-front point.  This small traversal keeps the runner independent
    of those reporting classes while preferring the compact genome protocol.
    """

    from jello.genome.representation import LoopGenome

    seen = _seen if _seen is not None else set()
    if value is None:
        return []
    identity = id(value)
    if identity in seen:
        return []
    seen.add(identity)
    if isinstance(value, LoopGenome):
        return [value]
    if isinstance(value, Mapping):
        if "num_blocks" in value and "loops" in value:
            try:
                return [LoopGenome.from_dict(value)]
            except (TypeError, ValueError):
                pass
        output: list[Any] = []
        for item in value.values():
            output.extend(_collect_genomes(item, _seen=seen))
        return output
    if isinstance(value, (list, tuple, set)):
        output = []
        for item in value:
            output.extend(_collect_genomes(item, _seen=seen))
        return output
    output: list[Any] = []
    for name in ("genome", "best_genome", "best", "pareto_front", "frontier", "population", "history"):
        if hasattr(value, name):
            output.extend(_collect_genomes(getattr(value, name), _seen=seen))
    return output


def _unique_genomes(genomes: list[Any]) -> list[Any]:
    output: list[Any] = []
    seen: set[str] = set()
    for genome in genomes:
        fingerprint = getattr(genome, "fingerprint", None)
        if fingerprint is None:
            identity = getattr(genome, "identity", repr(genome))
            fingerprint = str(identity)
        if str(fingerprint) in seen:
            continue
        seen.add(str(fingerprint))
        output.append(genome)
    return output


def _to_json_writes_a_file(to_json: Callable[..., Any]) -> bool:
    """Whether ``to_json`` is the PixArt-style ``to_json(file_path)``.

    A schedule that serializes to a string instead (``to_json(*, indent=None)``,
    like ``LoopGenome`` and the PixelUMM schedule) cannot be handed a path; it
    is written from its ``to_dict`` payload.  An uninspectable callable keeps
    the legacy file-writing assumption.
    """

    try:
        parameters = inspect.signature(to_json).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(
        parameter.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        )
        for parameter in parameters
    )


def _write_genome_artifacts(
    output_dir: Path,
    genomes: list[Any],
    steps: int,
    *,
    model_name: str = "pixart_alpha",
) -> None:
    if not genomes:
        return
    # Resolve the compiler from the model adapter: each backbone family has
    # its own block API and schedule object.
    from jello.models.families import get_model_adapter

    adapter = get_model_adapter(model_name, require_loops=True)
    genome_dir = output_dir / "genomes"
    schedule_dir = output_dir / "schedules"
    genome_dir.mkdir(parents=True, exist_ok=True)
    schedule_dir.mkdir(parents=True, exist_ok=True)
    for genome in genomes:
        fingerprint = str(getattr(genome, "fingerprint", hashlib.sha256(repr(genome).encode()).hexdigest()))
        genome_path = genome_dir / f"{fingerprint[:16]}.json"
        _write_json(genome_path, genome.to_dict() if hasattr(genome, "to_dict") else genome)
        schedule_path = schedule_dir / f"{fingerprint[:16]}_{steps}steps.json"
        schedule = adapter.compile_schedule(
            genome,
            num_inference_steps=int(steps),
            name=f"loop_{fingerprint[:16]}_{steps}steps",
            attributes={
                "artifact_kind": "candidate_graph_schedule",
                "weights_embedded": False,
            },
        )
        to_json = getattr(schedule, "to_json", None)
        if callable(to_json) and _to_json_writes_a_file(to_json):
            to_json(schedule_path)
        else:
            to_dict = getattr(schedule, "to_dict", None)
            if not callable(to_dict):
                raise TypeError(
                    f"{type(schedule).__name__} must expose to_json() or to_dict()"
                )
            payload = to_dict()
            if isinstance(payload, Mapping):
                payload = dict(payload)
                payload.setdefault("artifact_kind", "candidate_loop_schedule")
                payload.setdefault("compile_status", "ok")
                payload.setdefault("model_name", model_name)
            _write_json(schedule_path, payload)


def _write_result_rows(path: Path, rows: list[Mapping[str, Any]]) -> None:
    if not rows:
        return
    columns = sorted({str(key) for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _jsonable(row.get(key)) for key in columns})


def _write_search_artifacts(output_dir: Path, result: Any) -> None:
    payload = _result_payload(result)
    _write_json(output_dir / "search_result.json", payload)
    history = payload.get("history", payload.get("records"))
    if isinstance(history, (list, tuple)) and history:
        rows = []
        for item in history:
            if isinstance(item, Mapping):
                rows.append(dict(item))
            else:
                rows.append({"value": _jsonable(item)})
        columns = sorted({key for row in rows for key in row})
        with (output_dir / "convergence.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows({key: _jsonable(row.get(key)) for key in columns} for row in rows)

    best = payload.get("best_genome", payload.get("best"))
    if best is not None:
        if hasattr(best, "genome"):
            genome = best.genome
            best = genome.to_dict() if hasattr(genome, "to_dict") else genome
        elif hasattr(best, "to_dict"):
            best = best.to_dict()
        _write_json(output_dir / "best_genome.json", best)


def _resume_manifest(resume_from: Path) -> Path:
    if resume_from.is_dir():
        return resume_from / "run_manifest.json"
    if resume_from.name == "run_manifest.json":
        return resume_from
    return resume_from.parent / "run_manifest.json"


def _check_resume(
    resume_from: Path,
    *,
    fingerprint: str,
    strict: bool,
) -> dict[str, Any]:
    manifest_path = _resume_manifest(resume_from)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Resume manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    previous = manifest.get("fingerprint")
    if strict and previous != fingerprint:
        raise ValueError(
            "Resume fingerprint mismatch. The prompt file, seeds, model, "
            "dtype, steps, scorer, or search settings changed. Use a fresh "
            "output directory or set run.resume_strict=false."
        )
    return manifest


def _resolve_resume_checkpoint(
    resume_from: Path,
    *,
    output_dir: Path,
    config: Mapping[str, Any],
) -> Path:
    """Resolve ``--resume`` directory/manifest/checkpoint to a JSON file."""

    if resume_from.is_file() and resume_from.name != "run_manifest.json":
        return resume_from
    if resume_from.name == "run_manifest.json":
        resume_root = resume_from.parent
    elif resume_from.is_dir():
        resume_root = resume_from
    else:
        resume_root = output_dir
    search_values = config.get("search", {})
    checkpoint_name = (
        search_values.get("checkpoint_path", "checkpoint.json")
        if isinstance(search_values, Mapping)
        else "checkpoint.json"
    )
    checkpoint = Path(str(checkpoint_name))
    if not checkpoint.is_absolute():
        checkpoint = resume_root / checkpoint
    if not checkpoint.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint}")
    return checkpoint


def _as_result_row(value: Any) -> dict[str, Any]:
    """Serialize an evaluator/search record without losing nested metrics."""

    source = value
    if hasattr(value, "evaluation") and not hasattr(value, "metrics"):
        source = getattr(value, "evaluation")
    if isinstance(source, Mapping):
        row = dict(_jsonable(source))
    elif hasattr(source, "to_dict") and callable(source.to_dict):
        serialized = source.to_dict()
        row = dict(_jsonable(serialized)) if isinstance(serialized, Mapping) else {}
    else:
        serialized = _jsonable(source)
        row = dict(serialized) if isinstance(serialized, Mapping) else {}

    # Search.Evaluation stores the adapter's detailed EvaluationResult in
    # metadata.  Hoist its fields for CSV/frontier consumers while retaining
    # the original metadata object for provenance.
    metadata = row.get("metadata")
    if isinstance(metadata, Mapping):
        for key in (
            "metrics",
            "compute_proxy",
            "compute_unit",
            "compute_metric",
            "compute_tmacs",
            "tmacs",
            "total_tmacs",
            "reward_name",
            "reward_valid",
            "synthetic",
            "evidence_status",
            "latency_s_per_image",
            "latency_kind",
            "num_prompts",
            "num_images",
            "details",
            "genome_id",
            "split",
            "denoising_steps",
        ):
            if key in metadata and key not in row:
                row[key] = metadata[key]
    if hasattr(value, "generation"):
        row.setdefault("generation", int(getattr(value, "generation")))
    return row


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def _compute_annotation(value: Any, row: Mapping[str, Any]) -> tuple[float | None, str, bool]:
    """Return a common compute value/unit for a result or search record.

    Real evaluators expose TMAC accounting in the metrics/result payload.  A
    synthetic evaluator only has the model-independent block traversal proxy;
    that proxy is retained but explicitly marked as an estimate so a report
    cannot silently mix the units.
    """

    metrics = row.get("metrics")
    if isinstance(metrics, Mapping):
        tmac = _finite_float(metrics.get("transformer_tmacs_per_image"))
        if tmac is not None:
            # TMACs come from a shape/profile accounting pass.  They are a
            # compute estimate even when the source is calflops; only the
            # ImageReward score is a measured quality value.
            return tmac, "TMACs", True
        block = _finite_float(metrics.get("total_block_calls"))
        if block is not None:
            return block, "block_calls", True

    proxy = _finite_float(row.get("compute_proxy"))
    if proxy is not None:
        return proxy, "block_calls", True

    number = _finite_float(row.get("compute"))
    if number is not None:
        # Search.Evaluation's compact ``compute`` field is a TMAC value in a
        # TMAC-aware evaluator only when an explicit unit marker is present;
        # otherwise the safest interpretation is the legacy traversal proxy.
        return number, "block_calls", True
    return None, "unknown", True


def _reward_from_row(row: Mapping[str, Any]) -> float | None:
    for key in ("reward", "quality", "score"):
        number = _finite_float(row.get(key))
        if number is not None:
            return number
    return None


def _genome_from_record(value: Any) -> Any | None:
    if hasattr(value, "genome"):
        return getattr(value, "genome")
    from jello.genome.representation import LoopGenome

    return value if isinstance(value, LoopGenome) else None


def _genome_key(genome: Any) -> str:
    fingerprint = getattr(genome, "fingerprint", None)
    if fingerprint is not None:
        return str(fingerprint)
    identity = getattr(genome, "identity", None)
    if identity is not None:
        return str(identity() if callable(identity) else identity)
    return hashlib.sha256(repr(genome).encode("utf-8")).hexdigest()[:16]


def heldout_candidates(result: Any, search_config: Any) -> list[Any]:
    """The archive records the final held-out evaluation scores: the pooled-mean
    Pareto front, plus the block-adjusted front when ``block_adjusted_pick`` is on."""

    front_value = (
        result.get("pareto_front", result.get("front"))
        if isinstance(result, Mapping)
        else getattr(result, "pareto_front", None)
    )
    candidate_records = _unique_candidate_records(front_value)
    adjusted_front = tuple(getattr(result, "block_adjusted_front", ()) or ())
    if adjusted_front and bool(getattr(search_config, "block_adjusted_pick", False)):
        # Hold out both fronts so the pooled-mean and the block-adjusted
        # pick can be reported side by side.
        candidate_records = _unique_candidate_records([*candidate_records, *adjusted_front])
    return list(candidate_records)


def heldout_genomes(candidate_records: Sequence[Any]) -> list[Any]:
    return _unique_genomes(
        [
            genome
            for record in candidate_records
            if (genome := _genome_from_record(record)) is not None
        ]
    )


def _write_block_adjusted_frontier(output_dir: Path, result: Any) -> None:
    """``frontier_block_adjusted.json``: the archive front net of seed-block shifts."""

    rows = []
    for record in getattr(result, "block_adjusted_front", ()) or ():
        metadata = record.evaluation.metadata
        rows.append(
            {
                "genome_id": _genome_key(record.genome),
                "genome": _jsonable(record.genome.to_dict() if hasattr(record.genome, "to_dict") else record.genome),
                "compute": float(record.evaluation.compute),
                "reward_block_adjusted": float(record.evaluation.reward),
                "reward_raw_pooled": metadata.get("reward_raw_pooled"),
                "seed_draws": metadata.get("seed_draws", 1),
                "adapter_sha256": (record.learned_state or {}).get("adapter_sha256"),
            }
        )
    raw_ids = {
        _genome_key(item.genome) for item in getattr(result, "pareto_front", ()) or ()
    }
    _write_json(
        output_dir / "frontier_block_adjusted.json",
        {
            "rule": "pooled seed-draw mean net of per-generation block offsets "
            "(two-way fixed effects on survivors; search.block_adjusted_archive)",
            "block_offsets": {
                str(key): value for key, value in sorted((getattr(result, "block_offsets", {}) or {}).items())
            },
            "frontier": rows,
            "not_on_pooled_mean_front": [row["genome_id"] for row in rows if row["genome_id"] not in raw_ids],
        },
    )


def _unique_candidate_records(value: Any) -> list[Any]:
    """Keep one evaluated record per genome from a search Pareto front."""

    if value is None:
        return []
    if isinstance(value, Mapping):
        items = list(value.values())
    elif isinstance(value, (tuple, list, set)):
        items = list(value)
    else:
        items = [value]
    output: list[Any] = []
    seen: set[str] = set()
    for item in items:
        genome = _genome_from_record(item)
        if genome is None:
            continue
        key = _genome_key(genome)
        if key in seen:
            continue
        seen.add(key)
        output.append(item)
    return output


def _decorate_frontier_row(
    value: Any,
    *,
    scope: str,
    method: str,
    split: str,
    evaluation: EvaluationConfig,
    reference_steps: int | None = None,
    selected_for_holdout: bool = False,
    genome: Any | None = None,
) -> dict[str, Any]:
    row = _as_result_row(value)
    compute_value, compute_unit, estimate = _compute_annotation(value, row)
    row.update(
        {
            "scope": scope,
            "evaluation_split": split,
            "method": method,
            "candidate_steps": int(evaluation.denoising_steps),
            "reference_steps": reference_steps,
            "selected_for_holdout": bool(selected_for_holdout),
            "selection_split": "train" if selected_for_holdout else None,
            "compute_value": compute_value,
            "compute_unit": compute_unit,
            "compute_is_estimate": bool(estimate),
            "compute_accounting_version": COMPUTE_ACCOUNTING_VERSION,
        }
    )
    metrics = row.get("metrics")
    if isinstance(metrics, Mapping):
        # Keep the exact evaluator accounting fields easy to query in CSV
        # rows while retaining the complete nested metrics object above.
        for key in (
            "transformer_tmacs_per_image",
            "tmacs_source",
            "tmacs_scope",
            "tmacs_accounting_version",
            "cfg_rows_per_image",
            "tmacs_details",
        ):
            if key in metrics:
                row.setdefault(key, metrics[key])
    if genome is None:
        genome = _genome_from_record(value)
    if genome is not None:
        row["genome_id"] = _genome_key(genome)
        if hasattr(genome, "to_dict") and callable(genome.to_dict):
            row["genome"] = genome.to_dict()
    return row


def _pareto_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Mark the nondominated rows within one evaluation split and unit."""

    output = [dict(row) for row in rows]
    values = [_reward_from_row(row) for row in output]
    computes = [_finite_float(row.get("compute_value")) for row in output]
    units = {str(row.get("compute_unit")) for row in output if row.get("compute_value") is not None}
    comparable = len(units) <= 1
    for index, row in enumerate(output):
        reward = values[index]
        compute = computes[index]
        nondominated = bool(comparable and reward is not None and compute is not None)
        if nondominated:
            for other_index, other in enumerate(output):
                if index == other_index:
                    continue
                other_reward = values[other_index]
                other_compute = computes[other_index]
                if (
                    other_reward is not None
                    and other_compute is not None
                    and other_reward >= reward
                    and other_compute <= compute
                    and (other_reward > reward or other_compute < compute)
                ):
                    nondominated = False
                    break
        row["is_pareto_frontier"] = nondominated
    return output


def _make_heldout_context(evaluation: EvaluationConfig) -> Any:
    """Construct an evaluator context across old/new adapter field names."""

    fields = {field.name for field in dataclasses.fields(EvaluationContext)}
    refs = tuple(int(step) for step in evaluation.reference_steps)
    max_steps = max((int(evaluation.denoising_steps), *refs))
    kwargs: dict[str, Any] = {
        "denoising_steps": int(evaluation.denoising_steps),
        "split": "heldout",
    }
    if "seed_offset" in fields:
        kwargs["seed_offset"] = int(getattr(evaluation, "heldout_seed_offset", 0))
    if "baseline_steps" in fields:
        kwargs["baseline_steps"] = refs
    if "reference_steps" in fields:
        kwargs["reference_steps"] = refs
    cap = int(evaluation.num_blocks) * max_steps
    for name in ("compute_cap", "max_total_block_calls"):
        if name in fields:
            kwargs[name] = cap
    if "metadata" in fields:
        kwargs["metadata"] = {
            "reference_steps": list(refs),
            "compute_cap_kind": "derived_block_traversal_bound",
        }
    return EvaluationContext(**kwargs)


def _evaluate_selected_genomes(
    evaluator: Any, genomes: Sequence[Any], context: Any
) -> list[Any]:
    """Evaluate selected held-out genomes, using the evaluator's batch API."""

    if not genomes:
        return []
    evaluate_many = getattr(evaluator, "evaluate_many", None)
    if callable(evaluate_many):
        values = evaluate_many(tuple(genomes), context)
        if isinstance(values, Mapping):
            by_key = {str(key): value for key, value in values.items()}
            return [
                by_key.get(_genome_key(genome))
                for genome in genomes
                if _genome_key(genome) in by_key
            ]
        return list(values)
    return [evaluator.evaluate(genome, context) for genome in genomes]


def _evaluate_selected_records(
    evaluator: Any, records: Sequence[Any], context: Any
) -> list[Any]:
    """Evaluate held-out candidates while retaining learned adapter state.

    The training front stores :class:`EvaluatedGenome` receipts, not just
    chromosomes.  Passing only ``record.genome`` here silently discarded a
    Lamarckian RAE gate tree and made the held-out score measure a fresh gate
    instead of the selected candidate.  Stateful records are deliberately
    evaluated one at a time because their state trees are candidate-specific;
    the historical batch path remains available for frozen records.
    """

    if not records:
        return []
    genomes = [
        genome
        for record in records
        if (genome := _genome_from_record(record)) is not None
    ]
    if len(genomes) != len(records):
        raise TypeError("held-out candidates must expose a genome")
    if not any(getattr(record, "learned_state", None) is not None for record in records):
        return _evaluate_selected_genomes(evaluator, genomes, context)
    evaluate_with_state = getattr(evaluator, "evaluate_with_state", None)
    if not callable(evaluate_with_state):
        raise TypeError(
            "held-out Lamarckian records require evaluator.evaluate_with_state(); "
            "use a single-device evaluator or disable search inheritance"
        )
    batched = getattr(evaluator, "evaluate_many_with_state", None)
    if callable(batched):
        # A multi-GPU pool scores every selected candidate under its own
        # learned state in one fan-out instead of one device at a time.
        return list(
            batched(
                [
                    (genome, context, getattr(record, "learned_state", None) or {})
                    for record, genome in zip(records, genomes)
                ]
            )
        )
    return [
        evaluate_with_state(
            genome,
            context,
            getattr(record, "learned_state", None) or {},
        )
        for record, genome in zip(records, genomes)
    ]


def _to_reference_delta(
    row: dict[str, Any], base: float | None, steps: int, *, split: str
) -> None:
    """Rewrite a fixed-block row's reward as ``raw - same-block K=steps reference``.

    Used when the search ran with ``fitness_reference_steps`` so baselines and
    held-out candidates share the units of the search's fitness (deltas).  The
    raw reward is kept as ``reward_raw``.  ``base`` is the K=``steps`` no-loop
    reference scored on the SAME fixed block (train block / held-out block).
    """

    raw = _reward_from_row(row)
    row["reward_units"] = "delta_vs_unlooped_reference_same_block"
    row["reward_reference_steps"] = int(steps)
    row["reward_raw"] = raw
    row["reward_reference"] = base
    row["reward_reference_split"] = split
    if raw is None or base is None:
        return
    delta = float(raw) - float(base)
    for key in ("reward", "quality", "score"):
        if key in row:
            row[key] = delta
    row.setdefault("reward", delta)


def _evaluate_baselines_and_heldout(
    output_dir: Path,
    *,
    evaluator: Any,
    evaluation: EvaluationConfig,
    genomes: list[Any] | None = None,
    candidate_records: Sequence[Any] | None = None,
    reference_delta_steps: int | None = None,
) -> dict[str, Any]:
    """Write paired references and a split-scoped final frontier report.

    ``candidate_records`` must come from the training Pareto front.  They are
    the only candidates sent to the held-out evaluator, which keeps holdout
    rewards out of parent selection and out of the choice of schedules.
    """

    if candidate_records is None:
        candidate_records = tuple(genomes or ())
    # Deduplicate receipts, not only chromosomes, so the learned state that
    # belongs to each selected frontier point remains available below.
    selected_records = _unique_candidate_records(candidate_records)
    selected_genomes = [
        genome
        for item in selected_records
        if (genome := _genome_from_record(item)) is not None
    ]

    if not hasattr(evaluator, "evaluate_reference"):
        return {"references": {}, "train_rows": [], "heldout_rows": [], "frontier": None}
    baseline_rows: list[dict[str, Any]] = []
    references: dict[tuple[str, int], Any] = {}
    for split in ("train", "heldout"):
        for steps in evaluation.reference_steps:
            # Baselines must sit in the same seed block as the candidates they
            # are compared against on that split.
            reference_offset = (
                int(getattr(evaluation, "heldout_seed_offset", 0))
                if split == "heldout"
                else 0
            )
            try:
                result = evaluator.evaluate_reference(
                    int(steps), split=split, seed_offset=reference_offset
                )
            except TypeError:
                # Older evaluator adapters have no seed_offset parameter.
                if reference_offset:
                    raise
                result = evaluator.evaluate_reference(int(steps), split=split)
            references[(split, int(steps))] = result
            baseline_rows.append(
                _decorate_frontier_row(
                    result,
                    scope=f"{split}_reference",
                    method="no_loop_reference",
                    split=split,
                    evaluation=evaluation,
                    reference_steps=int(steps),
                )
            )
    reference_base: dict[str, float | None] = {}
    if reference_delta_steps is not None:
        # Fitness was a delta against a K=reference_delta_steps no-loop run on
        # each generation's block.  Put every fixed-block reference on that
        # scale using the same K scored on the same fixed block.
        if (("train", int(reference_delta_steps)) not in references) or (
            ("heldout", int(reference_delta_steps)) not in references
        ):
            raise ValueError(
                "search.fitness_reference_steps must be one of "
                "evaluation.reference_steps so fixed-block deltas can be formed"
            )
        for split in ("train", "heldout"):
            reference_base[split] = _reward_from_row(
                _as_result_row(references[(split, int(reference_delta_steps))])
            )
        for row in baseline_rows:
            _to_reference_delta(
                row,
                reference_base[row["evaluation_split"]],
                int(reference_delta_steps),
                split=row["evaluation_split"],
            )
    _write_json(output_dir / "baselines.json", baseline_rows)

    train_rows = [
        _decorate_frontier_row(
            record,
            scope="train_candidate",
            method="loop_candidate",
            split="train",
            evaluation=evaluation,
            selected_for_holdout=True,
            genome=_genome_from_record(record),
        )
        for record in candidate_records
    ]
    heldout_rows: list[dict[str, Any]] = []
    heldout_results = _evaluate_selected_records(
        evaluator, selected_records, _make_heldout_context(evaluation)
    )
    for genome, result in zip(selected_genomes, heldout_results):
        row = _decorate_frontier_row(
            result,
            scope="heldout_candidate",
            method="loop_candidate",
            split="heldout",
            evaluation=evaluation,
            selected_for_holdout=True,
            genome=genome,
        )
        if not row:
            continue
        reward = _reward_from_row(row)
        for steps in evaluation.reference_steps:
            reference = references.get(("heldout", int(steps)))
            reference_row = _as_result_row(reference) if reference is not None else {}
            baseline_reward = _reward_from_row(reference_row)
            row[f"paired_delta_vs_no_loop_{int(steps)}steps"] = (
                float(reward) - float(baseline_reward)
                if reward is not None and baseline_reward is not None
                else None
            )
        if reference_delta_steps is not None:
            _to_reference_delta(
                row,
                reference_base.get("heldout"),
                int(reference_delta_steps),
                split="heldout",
            )
        heldout_rows.append(row)
    if heldout_rows:
        _write_json(output_dir / "heldout_results.json", heldout_rows)
        _write_result_rows(output_dir / "heldout_results.csv", heldout_rows)

    train_reference_rows = [row for row in baseline_rows if row["evaluation_split"] == "train"]
    heldout_reference_rows = [row for row in baseline_rows if row["evaluation_split"] == "heldout"]
    train_points = _pareto_rows(train_rows + train_reference_rows)
    heldout_points = _pareto_rows(heldout_rows + heldout_reference_rows)
    all_points = train_points + heldout_points
    units = sorted(
        {
            str(row["compute_unit"])
            for row in all_points
            if row.get("compute_value") is not None
        }
    )
    frontier_payload = {
        "schema_version": 2,
        "compute_accounting_version": COMPUTE_ACCOUNTING_VERSION,
        "compute_units": units,
        "compute_metric": units[0] if len(units) == 1 else "split_or_evaluator_specific",
        "selection": {
            "split": "train",
            "candidate_source": "training_pareto_front",
            "heldout_used_for_selection": False,
            "candidate_steps": int(evaluation.denoising_steps),
            "reference_steps": [int(step) for step in evaluation.reference_steps],
        },
        "train": {
            "points": train_points,
            "frontier": [row for row in train_points if row.get("is_pareto_frontier")],
        },
        "heldout": {
            "points": heldout_points,
            "frontier": [row for row in heldout_points if row.get("is_pareto_frontier")],
        },
        "points": all_points,
    }
    _write_json(output_dir / "frontier.json", frontier_payload)
    _write_result_rows(output_dir / "frontier.csv", all_points)
    return {
        "references": references,
        "train_rows": train_rows,
        "heldout_rows": heldout_rows,
        "frontier": frontier_payload,
    }


def _seed_population_payload(
    seed_options: Mapping[str, Any] | None, records: Sequence[Any]
) -> dict[str, Any]:
    """Serialize the structured seed library next to ``prompts.json``.

    Written whether or not seeding is enabled (and on ``--dry-run``) so a
    resumed run can always be audited for where generation 0 came from.
    """

    return {
        "schema_version": 2,
        "enabled": bool(seed_options.get("enabled", True)) if seed_options else False,
        "strategy": _seed_strategy(seed_options) if seed_options else None,
        "strategy_version": INITIALIZATION_STRATEGY_VERSION,
        "boundary_width": _seed_boundary_width(seed_options) if seed_options else None,
        "equivalent_steps": list(seed_options.get("equivalent_steps") or []) if seed_options else [],
        "families": seed_options.get("families") if seed_options else None,
        "stratified_random_fill": bool(seed_options.get("stratified_random_fill", True)) if seed_options else False,
        "seed": seed_options.get("seed") if seed_options else None,
        "count": len(records),
        "seeds": [
            {
                "family": record.family,
                "equivalent_steps": record.equivalent_steps,
                "extra_block_calls": record.extra_block_calls,
                "genome_id": record.genome.fingerprint,
                "genome": record.genome.to_dict(),
            }
            for record in records
        ],
    }


def _close_resource(resource: Any, closed: set[int]) -> None:
    """Close an evaluator/worker pool exactly once when the run exits."""

    if resource is None or id(resource) in closed:
        return
    for method_name in ("close", "shutdown"):
        method = getattr(resource, method_name, None)
        if callable(method):
            try:
                method()
            finally:
                closed.add(id(resource))
            return
    closed.add(id(resource))


def run_search(
    config: Mapping[str, Any] | str | Path | None = None,
    *,
    output_dir: str | Path | None = None,
    evaluator: Any | None = None,
    search_factory: Callable[[Any, Any, Path], Any] | None = None,
    resume_from: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run one evolutionary search and write resumable provenance artifacts."""

    if config is None or isinstance(config, (str, Path)):
        loaded = load_config(config)
    else:
        loaded = _deep_merge(DEFAULT_CONFIG, config)
    evaluation = EvaluationConfig.from_mapping(loaded)
    loaded, _resolved_tiers = _resolve_run_defaults(loaded, evaluation)
    if output_dir is None and resume_from is not None:
        resume_location = Path(resume_from)
        output = resume_location if resume_location.is_dir() else resume_location.parent
    else:
        output = Path(output_dir or loaded.get("output_dir") or DEFAULT_OUTPUT_DIR)
    existing_manifest = output / "run_manifest.json"
    if existing_manifest.exists() and resume_from is None:
        raise FileExistsError(
            f"Output directory already contains a run manifest: {output}. "
            "Pass --resume with this run (or choose a fresh output directory) "
            "to avoid overwriting prior experiment artifacts."
        )
    output.mkdir(parents=True, exist_ok=True)
    if evaluation.rae_adapter_rank and not evaluation.rae_state_dir:
        state_dir = str(output / "learned_states")
        loaded.setdefault("evaluation", {})["rae_state_dir"] = state_dir
        evaluation = EvaluationConfig.from_mapping(loaded)

    run_options = loaded.get("run", {})
    prompt_split = build_prompt_split(
        evaluation.prompts,
        train_fraction=evaluation.train_fraction,
        num_prompts=evaluation.num_prompts,
        split_seed=evaluation.split_seed,
        start_seed=evaluation.start_seed,
        seed_step=evaluation.seed_step,
    )
    fingerprint = config_fingerprint(loaded, prompt_source_sha256=prompt_split.source_sha256)
    strict_resume = bool(run_options.get("resume_strict", True)) if isinstance(run_options, Mapping) else True
    resume_manifest: dict[str, Any] | None = None
    resume_checkpoint: Path | None = None
    if resume_from is not None:
        resume_location = Path(resume_from)
        resume_manifest = _check_resume(
            resume_location,
            fingerprint=fingerprint,
            strict=strict_resume,
        )
        resume_checkpoint = _resolve_resume_checkpoint(
            resume_location,
            output_dir=output,
            config=loaded,
        )

    # Computed above the manifest block (rather than only once evaluation
    # starts) so a ``dry_run`` manifest already reports the planned seed set;
    # this only depends on ``loaded``/``output``/``evaluation``, all already
    # resolved.
    search_config, seed_options = _make_search_config(
        loaded.get("search", {}), output_dir=output, evaluation=evaluation
    )
    seed_records = _seed_records(search_config, seed_options)

    manifest = {
        "schema_version": 1,
        "experiment": "loop_dit",
        "name": loaded.get("name", "pixart_alpha_loop_search"),
        "fingerprint": fingerprint,
        "initialization_strategy_version": INITIALIZATION_STRATEGY_VERSION,
        "config": _jsonable(loaded),
        "evaluation": evaluation.to_dict(),
        "prompts": prompt_split.to_dict(),
        "comparison": {
            "hypothesis": (
                "static segment loops at "
                f"{int(evaluation.denoising_steps)} denoising steps can match or "
                "exceed no-loop quality at comparable compute"
            ),
            "candidate_steps": int(evaluation.denoising_steps),
            "reference_steps": [int(step) for step in evaluation.reference_steps],
            "compute_metric": (
                "accounted transformer TMACs when the evaluator provides them; "
                "otherwise an explicitly estimated block-traversal bound"
            ),
            "compute_accounting_version": COMPUTE_ACCOUNTING_VERSION,
            "paired_seeds": True,
        },
        "evidence_status": "synthetic_proxy" if evaluation.evaluator in {"dummy", "synthetic", "smoke", "proxy"} else "pending_gpu_evaluation",
        "synthetic": evaluation.evaluator in {"dummy", "synthetic", "smoke", "proxy"},
        "runtime": _runtime_metadata(),
        "seed_population": {
            "enabled": bool(seed_options.get("enabled", True)) if seed_options else False,
            "strategy": _seed_strategy(seed_options) if seed_options else None,
            "strategy_version": INITIALIZATION_STRATEGY_VERSION,
            "boundary_width": _seed_boundary_width(seed_options) if seed_options else None,
            "count": len(seed_records),
            "artifact": "seed_population.json",
        },
        "created_at_unix": (
            resume_manifest.get("created_at_unix", time.time())
            if resume_manifest is not None
            else time.time()
        ),
    }
    if resume_manifest is not None:
        manifest["resumed_from"] = str(resume_checkpoint)
        manifest["resume_count"] = int(resume_manifest.get("resume_count", 0)) + 1
    if resume_checkpoint is None:
        _write_json(output / "config.json", loaded)
        _write_json(output / "prompts.json", prompt_split.to_dict())
        _write_json(output / "seed_population.json", _seed_population_payload(seed_options, seed_records))
        _write_json(output / "run_manifest.json", manifest)
    if dry_run:
        return manifest

    search: Any | None = None
    closed_resources: set[int] = set()
    if evaluator is None:
        evaluator = build_evaluator(
            evaluation,
            prompt_split=prompt_split,
            output_dir=output,
            stateful_search=(
                str(getattr(search_config, "inheritance", "reset")).lower()
                != "reset"
                or int(getattr(search_config, "inner_steps", 0)) > 0
            ),
        )
    search = (
        search_factory(search_config, evaluator, output)
        if search_factory is not None
        else _construct_search(search_config, evaluator, output, seed_options=seed_options)
    )

    try:
        count_setup = getattr(search, "count_setup_since", None)
        search_config_obj = getattr(search, "config", None)
        if (
            resume_checkpoint is None
            and callable(count_setup)
            and (
                getattr(search_config_obj, "record_compute", False)
                or getattr(search_config_obj, "stop_rules_enabled", False)
            )
        ):
            # GPU-h for the T2 stop rule counts from the manifest, like the cap.
            count_setup(float(manifest["created_at_unix"]))
        if resume_checkpoint is None:
            result = search.run()
        else:
            result = search.run(resume_from=resume_checkpoint)
        # A resumed run only replaces its provenance after the checkpoint has
        # passed the search implementation's own configuration/provenance
        # checks.
        if resume_checkpoint is not None:
            _write_json(output / "config.json", loaded)
            _write_json(output / "prompts.json", prompt_split.to_dict())
            _write_json(
                output / "seed_population.json",
                _seed_population_payload(seed_options, seed_records),
            )
            _write_json(output / "run_manifest.json", manifest)
        _write_search_artifacts(output, result)
        genomes = _unique_genomes(_collect_genomes(result))
        _write_genome_artifacts(
            output,
            genomes,
            evaluation.denoising_steps,
            model_name=evaluation.model_name,
        )
        candidate_records = heldout_candidates(result, search_config)
        if tuple(getattr(result, "block_adjusted_front", ()) or ()):
            _write_block_adjusted_frontier(output, result)
        frontier_genomes = heldout_genomes(candidate_records)
        frontier_report: dict[str, Any] | None = None
        if bool(run_options.get("evaluate_baselines", True)):
            report = _evaluate_baselines_and_heldout(
                output,
                evaluator=evaluator,
                evaluation=evaluation,
                genomes=frontier_genomes,
                candidate_records=candidate_records,
                reference_delta_steps=getattr(
                    search_config, "fitness_reference_steps", None
                ),
            )
            frontier_report = report.get("frontier")

        manifest["completed_at_unix"] = time.time()
        manifest["result_artifact"] = "search_result.json"
        result_obj = result
        pareto_value = (
            result_obj.get("pareto_front", result_obj.get("front", ()))
            if isinstance(result_obj, Mapping)
            else getattr(result_obj, "pareto_front", ())
        )
        pareto_count = len(pareto_value or ())
        _write_json(
            output / "summary.json",
            {
                "schema_version": 1,
                "experiment": "loop_dit",
                "evidence_status": manifest["evidence_status"],
                "synthetic": bool(manifest["synthetic"]),
                "scientific_result": False
                if manifest["synthetic"]
                else "requires_gpu_heldout_review",
                "quality_claim_allowed": not bool(manifest["synthetic"]),
                "search_generation": getattr(result_obj, "generation", None),
                "pareto_front_size": pareto_count,
                "candidate_genomes_exported": len(genomes),
                "heldout_candidates_evaluated": len(frontier_genomes),
                "train_frontier_candidates": len(candidate_records),
                "references_evaluated": len(evaluation.reference_steps) * 2
                if frontier_report is not None
                else 0,
                "compute_note": (
                    "frontier rows use accounted transformer TMACs when available; "
                    "the search cap is a conservative block-traversal bound and "
                    "synchronized CUDA latency is reported separately"
                ),
                "artifacts": {
                    "manifest": "run_manifest.json",
                    "result": "search_result.json",
                    "summary": "summary.json",
                    "seed_population": "seed_population.json",
                    "baselines": "baselines.json" if (output / "baselines.json").exists() else None,
                    "heldout": "heldout_results.json" if (output / "heldout_results.json").exists() else None,
                    "frontier": "frontier.json" if (output / "frontier.json").exists() else None,
                    "frontier_csv": "frontier.csv" if (output / "frontier.csv").exists() else None,
                },
            },
        )
        _write_json(output / "run_manifest.json", manifest)
        return {"manifest": manifest, "result": result, "output_dir": str(output)}
    finally:
        # Always attempt both sides of the lifecycle.  A custom search close
        # hook must not prevent the evaluator/worker pool from being closed.
        try:
            _close_resource(search, closed_resources)
        finally:
            _close_resource(evaluator, closed_resources)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--evaluator",
        choices=[
            "dummy",
            "scale_rae",
            "scale_rae_dit2_4b",
            "scale_rae_dit9_8b",
            "pixelumm",
            "pixelumm_8b",
            "hidream_o1",
            "minit2i",
            "minit2i_b16",
            "minit2i_l16",
            "raev2_siglip2_b",
        ],
        default=None,
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--scorer", default=None, help="Outer scorer: ImageReward-v1.0, HPSv3, PickScore, or DynEval-4B")
    parser.add_argument("--inner-scorer", default=None, help="ImageReward model for differentiable adapter updates")
    parser.add_argument("--dyneval-code-path", default=None)
    parser.add_argument("--dyneval-checkpoint-path", default=None)
    parser.add_argument("--dyneval-device", default=None)
    parser.add_argument("--dyneval-python", default=None)
    parser.add_argument("--rae-adapt-prompt-count", type=int, default=None)
    parser.add_argument("--rae-adapt-prompt-seed", type=int, default=None)
    parser.add_argument("--hpsv3-python", default=None, help="Python executable in an isolated HPSv3 environment")
    parser.add_argument("--hpsv3-device", default=None, help="Scorer device (default: evaluator worker device)")
    parser.add_argument("--hpsv3-batch-size", type=int, default=None)
    parser.add_argument("--hpsv3-config-path", default=None)
    parser.add_argument("--hpsv3-checkpoint-path", default=None)
    parser.add_argument(
        "--devices",
        nargs="+",
        default=None,
        help="Explicit device list for process-isolated candidate evaluation",
    )
    parser.add_argument("--denoising-steps", type=int, default=None)
    parser.add_argument(
        "--reference-steps",
        type=int,
        nargs="+",
        default=None,
        help="No-loop reference step counts to compare against",
    )
    parser.add_argument("--generations", type=int, default=None)
    shuffle_group = parser.add_mutually_exclusive_group()
    shuffle_group.add_argument(
        "--shuffle-seeds",
        dest="shuffle_seeds",
        action="store_true",
        default=None,
        help=(
            "redraw the paired prompt/seed block every generation (parents are "
            "re-evaluated on the new draw, so this roughly doubles the "
            "per-generation evaluation cost)"
        ),
    )
    shuffle_group.add_argument(
        "--no-shuffle-seeds", dest="shuffle_seeds", action="store_false"
    )
    parser.add_argument("--population-size", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    config.setdefault("evaluation", {})
    config.setdefault("search", {})
    config.setdefault("run", {})
    if args.evaluator is not None:
        config["evaluation"]["evaluator"] = args.evaluator
    if args.device is not None:
        config["evaluation"]["device"] = args.device
    for name in (
        "dyneval_code_path", "dyneval_checkpoint_path", "dyneval_device", "dyneval_python",
        "rae_adapt_prompt_count", "rae_adapt_prompt_seed",
        "scorer", "inner_scorer", "hpsv3_python", "hpsv3_device", "hpsv3_batch_size",
        "hpsv3_config_path", "hpsv3_checkpoint_path",
    ):
        value = getattr(args, name)
        if value is not None:
            config["evaluation"][name] = value
    if args.devices is not None:
        config["evaluation"]["devices"] = args.devices
    if args.denoising_steps is not None:
        config["evaluation"]["denoising_steps"] = args.denoising_steps
    if args.reference_steps is not None:
        config["evaluation"]["reference_steps"] = args.reference_steps
    if args.generations is not None:
        config["search"]["generations"] = args.generations
    if args.population_size is not None:
        config["search"]["population_size"] = args.population_size
    if getattr(args, "shuffle_seeds", None) is not None:
        config["search"]["shuffle_seeds"] = bool(args.shuffle_seeds)
    run_search(
        config,
        output_dir=args.output_dir,
        resume_from=args.resume,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "DEFAULT_CONFIG",
    "DEFAULT_CONFIG_PATH",
    "INITIALIZATION_STRATEGY_VERSION",
    "build_evaluator",
    "build_parser",
    "config_fingerprint",
    "load_config",
    "main",
    "run_search",
]
