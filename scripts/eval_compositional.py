#!/usr/bin/env python3
"""Generate and optionally score Scale-RAE / PixelUMM loop candidates on GenEval/DPG-Bench/GenEval 2.

The repository already contains the canonical prompt sets and the two format
repackers, but the generic benchmark generator only understands the older
Diffusers image-generator interface.  This driver connects those assets to the
loop-aware Scale-RAE runtime and to variable-K frontier artifacts.  Passing
``--model-name pixelumm`` runs the same pipeline on the PixelUMM backend (36
blocks, 256 px, CFG 3.5, K denoiser calls for K steps); every Scale-RAE
default is unchanged.

Candidate selection always defaults to the search/train split.  Each selected
candidate is accompanied by one no-loop reference at the same K, making the
benchmark comparison compute-interpretable without using benchmark labels to
select schedules.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jello.models.families import get_model_adapter
from jello.search.evaluator import EvaluationConfig
from jello.eval.dpg_repack import (
    load_reverse_mapping,
    make_grid_image,
)
from jello.eval.candidates import NUM_BLOCKS, load_loop_candidates
from scripts.eval_geneval2 import (
    GENEVAL2_COMMIT,
    GENEVAL2_REPO,
    IMAGES_DIRNAME as GENEVAL2_IMAGES_DIRNAME,
    VQA_MODEL as GENEVAL2_VQA_MODEL,
    image_filename as geneval2_image_filename,
    mapping_filename as geneval2_mapping_filename,
)

DEFAULT_CANDIDATES = "runs/search/frontier.json"
DEFAULT_OUTPUT = Path("runs/compositional")
DEFAULT_MODEL = "scale_rae_dit2_4b"
DEFAULT_WEIGHTS = "nyu-visionx/Scale-RAE-Qwen1.5B_DiT2.4B"
#: Scale-RAE checkpoints by model name.  Both sizes share the ``scale_rae``
#: family, so the family default alone would silently run the 2.4B weights for a
#: ``scale_rae_dit9_8b`` request (seen 2026-10-23: a "9.8B" DPG job generated with
#: the 2.4B model).
SCALE_RAE_WEIGHTS = {
    "scale_rae_dit2_4b": DEFAULT_WEIGHTS,
    "scale_rae_dit9_8b": "nyu-visionx/Scale-RAE-Qwen7B_DiT9.8B",
}
DEFAULT_DECODER = "nyu-visionx/siglip2_decoder"
DEFAULT_PIXELUMM_WEIGHTS = "./models/PixelUMM/S8-F22-R05"
DEFAULT_PIXELUMM_CODE_PATH = "./PixelUMM"
DEFAULT_PIXELUMM_LLM_PATH = "./models/qwen3-8b-config-tokenizer"
DEFAULT_DIFFUSIONBENCH_WEIGHTS = "diffusion-bench/diffusion-bench"
#: Generation resolution used when a frontier is re-generated for GenEval/DPG.
DEFAULT_RESOLUTION = 224

#: Per-family run defaults.  ``None``-defaulted CLI options (``--resolution``,
#: ``--dtype``, ``--transformer-weights``) resolve to these in
#: :func:`_resolve_model_defaults`; the Scale-RAE row is exactly what the
#: options defaulted to before PixelUMM was supported.
_FAMILY_RUN_DEFAULTS: dict[str, dict[str, Any]] = {
    "scale_rae": {
        "resolution": DEFAULT_RESOLUTION,
        "dtype": "float32",
        "transformer_weights": DEFAULT_WEIGHTS,
    },
    "pixelumm": {
        "resolution": 256,
        "dtype": "bfloat16",
        "transformer_weights": DEFAULT_PIXELUMM_WEIGHTS,
    },
    # RAEv2 SigLIP2-B (DiffusionBench T2I proxy): fixed 256 px checkpoint,
    # BF16 autocast, weights resolved from the pinned Hugging Face repo.
    "diffusionbench_rae": {
        "resolution": 256,
        "dtype": "bfloat16",
        "transformer_weights": DEFAULT_DIFFUSIONBENCH_WEIGHTS,
    },
    # MiniT2I B/16 and L/16: the released checkpoints are 512 px only.
    "minit2i": {
        "resolution": 512,
        "dtype": "bfloat16",
        "transformer_weights": "MiniT2I/MiniT2I",
    },
}


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    prompts_path: Path
    metadata_path: Path
    images_per_prompt: int


@dataclass(frozen=True)
class Arm:
    label: str
    slug: str
    kind: str
    configured_flow_points: int
    actual_denoising_calls: int
    genome: Mapping[str, Any]
    source_reward: float | None = None
    source_compute_value: float | None = None
    source_genome_id: str | None = None
    # Lamarckian candidates carry their learned gates/adapters (the search's
    # ``learned_state`` record); frozen candidates and baselines leave it None.
    learned_state: Mapping[str, Any] | None = None
    # Per-arm Loop Guidance g (overrides ``--rae-loop-guidance``; 1 = plain
    # loop path, no extra pass).  None inherits the run-level setting.
    loop_guidance: float | None = None


def load_arms_json(path: Path) -> list[Arm]:
    """Explicit arms (e.g. chosen from a Lamarckian frontier) from a JSON list."""

    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    fields = set(Arm.__dataclass_fields__)
    arms = []
    for row in rows:
        unknown = set(row) - fields
        if unknown:
            raise ValueError(f"arm {row.get('slug')!r} has unknown fields {sorted(unknown)}")
        arms.append(Arm(**row))
    if len({arm.slug for arm in arms}) != len(arms):
        raise ValueError("arm slugs must be unique")
    return arms


#: Run-config fields that define the per-block adapters a learned state
#: needs; copied from ``--adapter-config-json`` into the generator config.
ADAPTER_CONFIG_FIELDS = (
    "rae_adapter_rank",
    "rae_adapter_alpha",
    "rae_adapter_targets",
    "rae_adapter_adaln_offsets",
    "rae_adapter_init_seed",
    "rae_adapter_init_scale",
    "rae_adapter_lora_init",
    "rae_adapter_nora_rank",
    "rae_adapter_nora_method",
    "rae_adapter_init_path",
    "rae_state_dir",
    # PixelUMM backend options (ignored by Scale-RAE): where the upstream
    # checkout / Qwen3 config live, the sampler's timestep shift, and the
    # memory switches the adapters were trained under.
    "pixelumm_code_path",
    "pixelumm_llm_path",
    "pixelumm_release_config",
    "pixelumm_timestep_shift",
    "pixelumm_offload_und",
    "pixelumm_grad_checkpoint",
    # DiffusionBench RAE backend options: the sampler shift and pinned
    # checkpoint revision the adapters were trained under, and the upstream
    # checkout the run used on this host.
    "diffusionbench_code_path",
    "diffusionbench_revision",
    "diffusionbench_timestep_shift",
    # MiniT2I backend options: the pinned checkpoint revision and the
    # attention path (``sdpa`` images are not bit-identical to upstream's).
    "minit2i_revision",
    "minit2i_attention",
    # ``mf`` selects the four-step Mean Flow student (its own guidance; see _resolve_model_defaults).
    "minit2i_variant",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _slug(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return normalized[:80] or "candidate"


def _candidate_object_uri(source: str) -> str:
    value = source.rstrip("/")
    if value.endswith((".json", ".json.gz")):
        return value
    return value + "/frontier.json.gz"


def materialize_candidates(source: str, directory: Path) -> tuple[Path, str]:
    """Return a local candidate artifact and its user-facing provenance URI."""

    path = Path(source).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path, str(path)


def select_arms(
    artifact: Path,
    *,
    top_k: int,
    candidate_split: str,
    default_steps: int,
    include_baselines: bool,
    genome_ids: Sequence[str] = (),
    extra_baseline_steps: Sequence[int] = (),
    num_blocks: int = NUM_BLOCKS,
    dead_last_entry: bool = True,
) -> list[Arm]:
    """Pick candidate arms (plus a matched no-loop baseline per K).

    ``num_blocks`` / ``dead_last_entry`` default to Scale-RAE's (32 blocks, K
    flow points make K-1 denoiser calls); PixelUMM passes 36 and ``False``.
    """

    def _calls(K: int) -> int:
        return K - 1 if dead_last_entry else K

    loaded = load_loop_candidates(
        artifact,
        # Explicit IDs choose from every split candidate, not just the top-k.
        top_k=sys.maxsize if genome_ids else top_k,
        default_steps=default_steps,
        candidate_split=candidate_split,
        num_blocks=num_blocks,
        dead_last_entry=dead_last_entry,
    )
    candidates = [row for row in loaded if row["label"] != "no_loop"]
    if genome_ids:
        chosen = []
        for prefix in genome_ids:
            matches = [
                row
                for row in candidates
                if str(row.get("source_genome_id") or "").startswith(prefix)
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"genome id {prefix!r} matched {len(matches)} candidates"
                )
            chosen.append(matches[0])
        candidates = chosen
    arms: list[Arm] = []
    if include_baselines:
        baseline_steps = {int(row["configured_flow_points"]) for row in candidates}
        baseline_steps.update(int(K) for K in extra_baseline_steps)
        for K in sorted(baseline_steps):
            arms.append(
                Arm(
                    label=f"no_loop_K{K}",
                    slug=f"no_loop_K{K}",
                    kind="baseline",
                    configured_flow_points=K,
                    actual_denoising_calls=_calls(K),
                    genome={"loops": [], "num_blocks": int(num_blocks)},
                )
            )
    for rank, row in enumerate(candidates, start=1):
        K = int(row["configured_flow_points"])
        short_id = str(row.get("source_genome_id") or row["label"])[:12]
        arms.append(
            Arm(
                label=str(row["label"]),
                slug=_slug(f"candidate_{rank:02d}_K{K}_{short_id}"),
                kind="candidate",
                configured_flow_points=K,
                actual_denoising_calls=_calls(K),
                genome=row["genome"],
                source_reward=(
                    float(row["reward"]) if row.get("reward") is not None else None
                ),
                source_compute_value=(
                    float(row["compute_value"])
                    if row.get("compute_value") is not None
                    else None
                ),
                source_genome_id=row.get("source_genome_id"),
            )
        )
    if not candidates:
        raise ValueError("candidate artifact yielded no non-identity loop candidates")
    return arms


def _load_prompts(path: Path) -> list[str]:
    prompts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    prompts = [prompt for prompt in prompts if prompt]
    if not prompts:
        raise ValueError(f"no prompts found in {path}")
    return prompts


def benchmark_specs(args: argparse.Namespace) -> list[BenchmarkSpec]:
    requested = set(args.benchmarks)
    specs: list[BenchmarkSpec] = []
    if "geneval" in requested:
        specs.append(
            BenchmarkSpec(
                name="geneval",
                prompts_path=Path(args.geneval_prompts),
                metadata_path=Path(args.geneval_metadata),
                images_per_prompt=int(args.geneval_images_per_prompt),
            )
        )
    if "dpg" in requested:
        specs.append(
            BenchmarkSpec(
                name="dpg",
                prompts_path=Path(args.dpg_prompts),
                metadata_path=Path(args.dpg_mapping),
                images_per_prompt=int(args.dpg_images_per_prompt),
            )
        )
    if "geneval2" in requested:
        specs.append(
            BenchmarkSpec(
                name="geneval2",
                prompts_path=Path(args.geneval2_prompts),
                metadata_path=Path(args.geneval2_data),
                images_per_prompt=int(args.geneval2_images_per_prompt),
            )
        )
    for spec in specs:
        if not spec.prompts_path.is_file():
            raise FileNotFoundError(spec.prompts_path)
        if not spec.metadata_path.is_file():
            raise FileNotFoundError(spec.metadata_path)
        if spec.images_per_prompt < 1:
            raise ValueError(f"{spec.name} images_per_prompt must be positive")
        if spec.name == "dpg" and spec.images_per_prompt not in {1, 4}:
            raise ValueError("DPG-Bench packaging supports 1 image or a 4-image grid")
    return specs


def _validate_benchmark_inputs(spec: BenchmarkSpec, prompts: Sequence[str]) -> None:
    if spec.name == "geneval":
        metadata = [
            json.loads(line)
            for line in spec.metadata_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(metadata) != len(prompts):
            raise ValueError(
                f"GenEval prompt/metadata count mismatch: {len(prompts)} != {len(metadata)}"
            )
        for index, (prompt, row) in enumerate(zip(prompts, metadata)):
            if str(row.get("prompt", "")) != prompt:
                raise ValueError(f"GenEval prompt mismatch at row {index}")
    elif spec.name == "dpg":
        reverse = load_reverse_mapping(spec.metadata_path)
        expected = set(range(len(prompts)))
        if set(reverse) != expected:
            raise ValueError(
                "DPG-Bench mapping indices must cover every prompt exactly once"
            )
    elif spec.name == "geneval2":
        rows = [
            json.loads(line)
            for line in spec.metadata_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        # The scorer gets the ORIGINAL prompt from this file (the generator's
        # --rae-prompt-template wrapping is never seen by the VQA model), keyed
        # by prompt text, so the plain list must follow it exactly.
        if [str(row.get("prompt", "")) for row in rows] != list(prompts):
            raise ValueError("GenEval 2 prompts must match geneval2_data.jsonl in order")
        if len(set(prompts)) != len(prompts):
            raise ValueError("GenEval 2 prompts must be unique")


def _image_path(
    flat_dir: Path, prompt_index: int, prompt_seed: int, image_index: int
) -> Path:
    return flat_dir / (
        f"{prompt_index:03d}__prompt_seed:{prompt_seed:03d}__"
        f"image_seed:{image_index:03d}.png"
    )


def _valid_png(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except (OSError, SyntaxError, ValueError):
        return False


def _save_png(image: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    image.save(temporary, format="PNG")
    os.replace(temporary, path)


def _arm_complete_for_chunk(
    flat_dir: Path,
    indices: Sequence[int],
    *,
    images_per_prompt: int,
    start_seed: int,
    seed_step: int,
    seed_stride: int | None = None,
) -> bool:
    stride = images_per_prompt if seed_stride is None else int(seed_stride)
    for prompt_index in indices:
        prompt_seed = start_seed + prompt_index * stride * seed_step
        for image_index in range(images_per_prompt):
            if not _valid_png(
                _image_path(flat_dir, prompt_index, prompt_seed, image_index)
            ):
                return False
    return True


def _apply_arm(
    generator: Any,
    adapter: Any,
    arm: Arm,
    loop_damping: str,
    *,
    num_blocks: int = NUM_BLOCKS,
) -> None:
    extra = {} if arm.learned_state is None else {"learned_state": arm.learned_state}
    adapter.apply_genome(
        generator,
        arm.genome,
        steps=arm.configured_flow_points,
        num_blocks=int(num_blocks),
        genome_name=arm.slug,
        loop_damping=loop_damping,
        **extra,
    )


def _family_label(family: str) -> str:
    return {
        "scale_rae": "Scale-RAE",
        "pixelumm": "PixelUMM",
        "diffusionbench_rae": "RAEv2 SigLIP2-B",
        "minit2i": "MiniT2I",
    }.get(str(family), str(family))


def generate_benchmark(
    generator: Any,
    adapter: Any,
    spec: BenchmarkSpec,
    arms: Sequence[Arm],
    output_dir: Path,
    args: argparse.Namespace,
) -> None:
    prompts = _load_prompts(spec.prompts_path)
    _validate_benchmark_inputs(spec, prompts)
    worker_index = int(getattr(args, "worker_index", 0))
    worker_count = int(getattr(args, "worker_count", 1))
    assigned_indices = list(range(worker_index, len(prompts), worker_count))
    benchmark_dir = output_dir / spec.name
    # ``_resolve_model_defaults`` sets these from the model family; a bare
    # Namespace (tests, older callers) keeps the Scale-RAE values.
    resolution = int(getattr(args, "resolution", None) or DEFAULT_RESOLUTION)
    num_blocks = int(getattr(args, "num_blocks", None) or NUM_BLOCKS)
    label = _family_label(getattr(args, "model_family", "scale_rae"))
    default_guidance = getattr(generator, "loop_guidance", None)
    try:
        _generate_chunks(
            generator, adapter, spec, arms, args, prompts, assigned_indices,
            benchmark_dir, resolution, num_blocks, label, default_guidance,
        )
    finally:
        if hasattr(generator, "loop_guidance"):
            generator.loop_guidance = default_guidance


def _arm_loop_guidance(arm: Arm, default: float | None) -> float | None:
    """The generator's ``loop_guidance`` for ``arm`` (g = 1 is the plain path)."""

    if arm.loop_guidance is None:
        return default
    value = float(arm.loop_guidance)
    return None if value == 1.0 else value


def _seed_stride(args: argparse.Namespace, images_per_prompt: int) -> int:
    """Seeds reserved per prompt: image ``j`` of prompt ``i`` uses
    ``start_seed + (i * stride + j) * seed_step``.

    ``--seed-images-per-prompt S`` (default: the benchmark's images per prompt)
    lets a 2-image run reuse exactly images ``j < 2`` of a 4-image run's seeds.
    """

    stride = getattr(args, "seed_images_per_prompt", None)
    stride = int(images_per_prompt) if stride is None else int(stride)
    if stride < int(images_per_prompt):
        raise ValueError(
            f"seed_images_per_prompt {stride} < images_per_prompt {images_per_prompt}"
        )
    return stride


def _generate_chunks(
    generator, adapter, spec, arms, args, prompts, assigned_indices,
    benchmark_dir, resolution, num_blocks, label, default_guidance,
) -> None:
    n = spec.images_per_prompt
    stride = _seed_stride(args, n)
    chunk_size = int(args.prompt_chunk_size)
    worker_index = int(getattr(args, "worker_index", 0))
    for chunk_start in range(0, len(assigned_indices), chunk_size):
        indices = assigned_indices[chunk_start : chunk_start + chunk_size]
        if not indices:
            continue
        span = f"{indices[0]}..{indices[-1]}"
        pending = [
            arm
            for arm in arms
            if not _arm_complete_for_chunk(
                benchmark_dir / arm.slug / "flat",
                indices,
                images_per_prompt=n,
                start_seed=args.start_seed,
                seed_step=args.seed_step,
                seed_stride=stride,
            )
        ]
        if not pending:
            print(
                f"[{spec.name}] worker {worker_index}: prompts {span} already complete",
                flush=True,
            )
            continue

        encoded = generator.encode_prompts(
            [prompts[index] for index in indices],
            batch_size=int(args.encode_batch_size),
        )
        row_seeds = [
            args.start_seed + (prompt_index * stride + image_index) * args.seed_step
            for prompt_index in indices
            for image_index in range(n)
        ]
        for arm in pending:
            print(
                f"[{spec.name}] worker {worker_index} {arm.slug}: prompts {span}, "
                f"K={arm.configured_flow_points}",
                flush=True,
            )
            if arm.loop_guidance is not None and not hasattr(generator, "loop_guidance"):
                raise ValueError(f"{label} does not support per-arm loop_guidance")
            if hasattr(generator, "loop_guidance"):
                # Set before the schedule install: Scale-RAE reads it there.
                generator.loop_guidance = _arm_loop_guidance(arm, default_guidance)
            _apply_arm(generator, adapter, arm, args.loop_damping, num_blocks=num_blocks)
            images = generator.generate_images(
                encoded,
                images_per_prompt=n,
                height=resolution,
                width=resolution,
                batch_images_per_prompt=True,
                max_rows_per_call=int(args.batch_size),
                row_seeds=row_seeds,
            )
            if len(images) != len(indices):
                raise RuntimeError(
                    f"{label} returned {len(images)} prompt rows for {len(indices)} prompts"
                )
            flat_dir = benchmark_dir / arm.slug / "flat"
            for prompt_index, row in zip(indices, images):
                if len(row) != n:
                    raise RuntimeError(
                        f"{label} returned {len(row)} images for prompt {prompt_index}; expected {n}"
                    )
                prompt_seed = args.start_seed + prompt_index * stride * args.seed_step
                for image_index, image in enumerate(row):
                    _save_png(
                        image,
                        _image_path(flat_dir, prompt_index, prompt_seed, image_index),
                    )


def pack_geneval(spec: BenchmarkSpec, arm_dir: Path) -> Path:
    flat_dir = arm_dir / "flat"
    flat_index = _flat_index(flat_dir)
    packed_dir = arm_dir / "geneval"
    metadata_lines = spec.metadata_path.read_text(encoding="utf-8").splitlines()
    for prompt_index in range(len(metadata_lines)):
        matches = flat_index.get(f"{prompt_index:03d}", [])
        if len(matches) != spec.images_per_prompt:
            raise RuntimeError(
                f"GenEval prompt {prompt_index} has {len(matches)} images; "
                f"expected {spec.images_per_prompt}"
            )
        prompt_dir = packed_dir / f"{prompt_index:05d}"
        samples_dir = prompt_dir / "samples"
        samples_dir.mkdir(parents=True, exist_ok=True)
        (prompt_dir / "metadata.jsonl").write_text(
            metadata_lines[prompt_index] + "\n", encoding="utf-8"
        )
        for image_index, source in enumerate(matches):
            shutil.copy2(source, samples_dir / f"{image_index:04d}.png")
    return packed_dir


def _flat_index(flat_dir: Path) -> dict[str, list[Path]]:
    """``{prompt prefix: sorted image paths}`` of ``flat/`` from ONE directory listing.

    Equivalent to ``sorted(flat_dir.glob(f"{i:03d}__*.png"))`` per prompt, which re-lists a directory of
    thousands of files for every prompt (hours per DPG arm at 4 images x 1065 prompts).
    """

    index: dict[str, list[Path]] = {}
    for path in flat_dir.iterdir():
        name = path.name
        if name.endswith(".png") and "__" in name:
            index.setdefault(name.split("__", 1)[0], []).append(path)
    for paths in index.values():
        paths.sort()
    return index


def pack_dpg(spec: BenchmarkSpec, arm_dir: Path) -> Path:
    flat_dir = arm_dir / "flat"
    flat_index = _flat_index(flat_dir)
    packed_dir = arm_dir / "dpg_bench"
    packed_dir.mkdir(parents=True, exist_ok=True)
    reverse = load_reverse_mapping(spec.metadata_path)
    for prompt_index, stem in sorted(reverse.items()):
        matches = flat_index.get(f"{prompt_index:03d}", [])
        if len(matches) != spec.images_per_prompt:
            raise RuntimeError(
                f"DPG-Bench prompt {prompt_index} has {len(matches)} images; "
                f"expected {spec.images_per_prompt}"
            )
        destination = packed_dir / f"{stem}.png"
        if spec.images_per_prompt == 1:
            shutil.copy2(matches[0], destination)
        else:
            make_grid_image(matches, destination)
    return packed_dir


def pack_geneval2(spec: BenchmarkSpec, arm_dir: Path) -> Path:
    """``images/<prompt:04d>_<image>.png`` plus one official map per image index.

    GenEval 2's ``evaluation.py`` scores one image per prompt from a
    ``{prompt: image_filepath}`` JSON, so image index ``j`` gets its own
    ``image_paths_<j>.json`` (absolute paths, valid on the generating host;
    ``eval_geneval2.py`` rebuilds them from ``images/`` wherever it runs).
    """

    flat_dir = arm_dir / "flat"
    flat_index = _flat_index(flat_dir)
    images_dir = arm_dir / GENEVAL2_IMAGES_DIRNAME
    images_dir.mkdir(parents=True, exist_ok=True)
    prompts = _load_prompts(spec.prompts_path)
    mappings: list[dict[str, str]] = [{} for _ in range(spec.images_per_prompt)]
    for prompt_index, prompt in enumerate(prompts):
        matches = flat_index.get(f"{prompt_index:03d}", [])
        if len(matches) != spec.images_per_prompt:
            raise RuntimeError(
                f"GenEval 2 prompt {prompt_index} has {len(matches)} images; "
                f"expected {spec.images_per_prompt}"
            )
        for image_index, source in enumerate(matches):
            destination = images_dir / geneval2_image_filename(prompt_index, image_index)
            shutil.copy2(source, destination)
            mappings[image_index][prompt] = str(destination.resolve())
    for image_index, mapping in enumerate(mappings):
        (arm_dir / geneval2_mapping_filename(image_index)).write_text(
            json.dumps(mapping, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return images_dir


def pack_outputs(
    specs: Sequence[BenchmarkSpec], arms: Sequence[Arm], output_dir: Path
) -> dict[str, dict[str, str]]:
    packers = {"geneval": pack_geneval, "dpg": pack_dpg, "geneval2": pack_geneval2}
    packed: dict[str, dict[str, str]] = {}
    for spec in specs:
        packed[spec.name] = {}
        for arm in arms:
            arm_dir = output_dir / spec.name / arm.slug
            path = packers[spec.name](spec, arm_dir)
            packed[spec.name][arm.slug] = str(path.resolve())
    return packed


def _dpg_eval_script(root: Path) -> Path:
    for candidate in (root / "dpg_bench" / "dist_eval.sh", root / "dist_eval.sh"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"could not find DPG-Bench dist_eval.sh under {root}")


def evaluator_commands(
    specs: Sequence[BenchmarkSpec],
    arms: Sequence[Arm],
    output_dir: Path,
    args: argparse.Namespace,
) -> list[tuple[str, list[str], Path | None, Path]]:
    commands: list[tuple[str, list[str], Path | None, Path]] = []
    for spec in specs:
        for arm in arms:
            arm_dir = output_dir / spec.name / arm.slug
            if spec.name == "geneval":
                if args.geneval_root is None:
                    continue
                if args.geneval_model_path is None:
                    raise ValueError(
                        "--geneval-model-path is required with --geneval-root"
                    )
                root = Path(args.geneval_root).resolve()
                script = root / "evaluation" / "evaluate_images.py"
                summary_script = root / "evaluation" / "summary_scores.py"
                if not script.is_file():
                    raise FileNotFoundError(script)
                if not summary_script.is_file():
                    raise FileNotFoundError(summary_script)
                scores = arm_dir / "geneval_scores.jsonl"
                commands.append(
                    (
                        f"geneval:{arm.slug}",
                        [
                            str(args.geneval_python),
                            str(script),
                            str((arm_dir / "geneval").resolve()),
                            "--outfile",
                            str(scores.resolve()),
                            "--model-path",
                            str(Path(args.geneval_model_path).resolve()),
                        ],
                        root,
                        arm_dir / "geneval_evaluator.log",
                    )
                )
                commands.append(
                    (
                        f"geneval-summary:{arm.slug}",
                        [
                            str(args.geneval_python),
                            str(summary_script),
                            str(scores.resolve()),
                        ],
                        root,
                        arm_dir / "geneval_summary.txt",
                    )
                )
            elif spec.name == "geneval2":
                if getattr(args, "geneval2_root", None) is None:
                    continue
                devices = args.geneval2_devices or [
                    str(device) for device in (args.devices or [args.device])
                ]
                commands.append(
                    (
                        f"geneval2:{arm.slug}",
                        [
                            sys.executable,
                            str(REPO_ROOT / "scripts" / "eval_geneval2.py"),
                            str(arm_dir.resolve()),
                            "--geneval2-root",
                            str(Path(args.geneval2_root).resolve()),
                            "--python",
                            str(args.geneval2_python),
                            "--images-per-prompt",
                            str(spec.images_per_prompt),
                            "--devices",
                            *devices,
                        ],
                        None,
                        arm_dir / "geneval2_evaluator.log",
                    )
                )
            else:
                if args.dpg_bench_root is None:
                    continue
                root = Path(args.dpg_bench_root).resolve()
                script = _dpg_eval_script(root)
                commands.append(
                    (
                        f"dpg:{arm.slug}",
                        [
                            "bash",
                            str(script),
                            str((arm_dir / "dpg_bench").resolve()),
                            # DPG-Bench's resolution argument is the size the
                            # images were generated at.
                            str(int(getattr(args, "resolution", None) or DEFAULT_RESOLUTION)),
                        ],
                        root,
                        arm_dir / "dpg_evaluator.log",
                    )
                )
    return commands


def write_evaluator_script(
    commands: Sequence[tuple[str, list[str], Path | None, Path]], output_dir: Path
) -> Path:
    path = output_dir / "run_official_evaluators.sh"
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", ""]
    for label, command, cwd, log_path in commands:
        lines.append(f"# {label}")
        prefix = f"cd {shlex.quote(str(cwd))} && " if cwd is not None else ""
        lines.append(
            prefix
            + shlex.join(command)
            + " 2>&1 | tee "
            + shlex.quote(str(log_path.resolve()))
        )
        lines.append("")
    if not commands:
        lines.append(
            "# Pass --geneval-root and/or --dpg-bench-root to populate this file."
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def run_evaluators(
    commands: Sequence[tuple[str, list[str], Path | None, Path]],
) -> None:
    if not commands:
        raise ValueError(
            "--run-evaluators requires --geneval-root, --dpg-bench-root "
            "and/or --geneval2-root"
        )
    for label, command, cwd, log_path in commands:
        print(f"[score] {label}", flush=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as log:
            subprocess.run(
                command,
                cwd=cwd,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                text=True,
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", default=DEFAULT_CANDIDATES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--candidate-split", choices=("train", "heldout", "all"), default="train"
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--arms-json",
        type=Path,
        default=None,
        help="explicit arms (a JSON list of Arm fields, learned_state allowed); "
        "replaces candidate selection from --candidates",
    )
    parser.add_argument(
        "--adapter-config-json",
        type=Path,
        default=None,
        help="run config.json whose rae_adapter_*/rae_state_dir fields define "
        "the adapters that arms' learned states load into",
    )
    parser.add_argument(
        "--genome-ids",
        nargs="+",
        default=None,
        help="select these candidates (unique ID prefixes, in order) instead of top-k",
    )
    parser.add_argument(
        "--extra-baseline-steps",
        type=int,
        nargs="+",
        default=None,
        help="additional no-loop reference K values beyond each candidate's own K",
    )
    parser.add_argument(
        "--selection-note",
        default=None,
        help="free-text rationale for the candidate choice, recorded in the manifest",
    )
    parser.add_argument("--default-steps", type=int, default=25)
    parser.add_argument(
        "--no-baselines", dest="include_baselines", action="store_false", default=True
    )
    parser.add_argument(
        "--benchmarks",
        choices=("geneval", "dpg", "geneval2"),
        nargs="+",
        default=["geneval", "dpg"],
    )
    parser.add_argument(
        "--geneval-prompts",
        type=Path,
        default=REPO_ROOT / "prompts/geneval_prompts.txt",
    )
    parser.add_argument(
        "--geneval-metadata",
        type=Path,
        default=REPO_ROOT / "prompts/geneval_prompts.jsonl",
    )
    parser.add_argument("--geneval-images-per-prompt", type=int, default=4)
    parser.add_argument(
        "--dpg-prompts", type=Path, default=REPO_ROOT / "prompts/dpg_bench_prompts.txt"
    )
    parser.add_argument(
        "--dpg-mapping",
        type=Path,
        default=REPO_ROOT / "prompts/dpg_bench_prompts_map.json",
    )
    parser.add_argument("--dpg-images-per-prompt", type=int, default=4)
    parser.add_argument(
        "--geneval2-prompts",
        type=Path,
        default=REPO_ROOT / "prompts/geneval2_prompts.txt",
    )
    parser.add_argument(
        "--geneval2-data",
        type=Path,
        default=REPO_ROOT / "prompts/geneval2_data.jsonl",
        help="official geneval2_data.jsonl (prompt order and VQA questions)",
    )
    parser.add_argument(
        "--geneval2-images-per-prompt",
        type=int,
        default=1,
        help="1 is the official protocol; >1 scores each image index separately",
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL,
        help="scale_rae_dit2_4b, scale_rae_dit9_8b, pixelumm, or raev2_siglip2_b",
    )
    parser.add_argument(
        "--transformer-weights",
        default=None,
        help=f"default: {DEFAULT_WEIGHTS} (Scale-RAE) or {DEFAULT_PIXELUMM_WEIGHTS} (PixelUMM)",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=None,
        help=f"square generation size in px (default {DEFAULT_RESOLUTION} for Scale-RAE, 256 for PixelUMM)",
    )
    parser.add_argument("--pixelumm-code-path", default=DEFAULT_PIXELUMM_CODE_PATH)
    parser.add_argument("--pixelumm-llm-path", default=DEFAULT_PIXELUMM_LLM_PATH)
    parser.add_argument("--pixelumm-release-config", default=None)
    parser.add_argument("--pixelumm-timestep-shift", type=float, default=3.0)
    parser.add_argument("--pixelumm-offload-und", action="store_true", default=False)
    parser.add_argument("--pixelumm-grad-checkpoint", action="store_true", default=False)
    parser.add_argument("--rae-code-path", default="./Scale-RAE")
    parser.add_argument("--rae-decoder-repo", default=DEFAULT_DECODER)
    parser.add_argument(
        "--rae-prompt-template", default="Generate an image of {prompt}"
    )
    parser.add_argument(
        "--rae-prompt-cache-dir", default=None
    )
    parser.add_argument("--rae-max-new-tokens", type=int, default=512)
    # Park Scale-RAE's Qwen LLM on the host between prompt encodes (images are
    # unchanged); lets the fp32 9.8B fit 80 GB cards.
    parser.add_argument("--rae-offload-llm", action="store_true", default=False)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--devices",
        nargs="+",
        default=None,
        help="optional GPU list; prompts are deterministically sharded across processes",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        help="default: float32 for Scale-RAE, bfloat16 for PixelUMM",
    )
    parser.add_argument(
        "--batch-size", type=int, default=8, help="maximum diffusion rows per call"
    )
    parser.add_argument("--encode-batch-size", type=int, default=1)
    parser.add_argument("--prompt-chunk-size", type=int, default=8)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--seed-step", type=int, default=1)
    parser.add_argument(
        "--seed-images-per-prompt",
        type=int,
        default=None,
        help="seeds reserved per prompt (default: images per prompt); image j of prompt i "
        "uses start_seed + (i * this + j) * seed_step, so e.g. 2 images can reuse the "
        "first 2 seeds of a 4-image run",
    )
    parser.add_argument(
        "--loop-damping", choices=("none", "segment", "block"), default="block"
    )
    parser.add_argument(
        "--rae-loop-guidance",
        type=float,
        default=None,
        help="Loop Guidance g (arXiv 2608.29160): v_base + g * (v_loop - v_base) on looped steps",
    )
    parser.add_argument(
        "--rae-sampler-schedule",
        choices=("rebuild", "upstream"),
        default=None,
        help="K flow points as a rebuilt K-point grid (historical) or K of upstream's 50 (paper)",
    )
    parser.add_argument(
        "--rae-step-dispatch",
        choices=("sigma_linear", "call_index", "legacy_transfer"),
        default=None,
        help="call -> genome-step map; see jello.models.scale_rae.STEP_DISPATCHES",
    )
    parser.add_argument(
        "--matmul-precision", choices=("highest", "high", "medium"), default="high"
    )
    parser.add_argument("--torch-compile", action="store_true", default=False)
    parser.add_argument("--torch-compile-mode", default="max-autotune-no-cudagraphs")
    parser.add_argument(
        "--torch-compile-cache-dir", default=None
    )
    parser.add_argument("--geneval-root", type=Path, default=None)
    parser.add_argument("--geneval-model-path", type=Path, default=None)
    parser.add_argument("--geneval-python", default=sys.executable)
    parser.add_argument("--dpg-bench-root", type=Path, default=None)
    parser.add_argument(
        "--geneval2-root",
        type=Path,
        default=None,
        help=f"clone of {GENEVAL2_REPO} at {GENEVAL2_COMMIT[:12]}",
    )
    parser.add_argument(
        "--geneval2-python",
        default="./.venv-geneval2/bin/python",
        help="interpreter of the separate GenEval 2 env (transformers==4.57.0)",
    )
    parser.add_argument(
        "--geneval2-devices",
        nargs="+",
        default=None,
        help="GPU indices for the GenEval 2 scorer (default: --devices)",
    )
    parser.add_argument("--run-evaluators", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    for name in (
        "top_k",
        "default_steps",
        "batch_size",
        "encode_batch_size",
        "prompt_chunk_size",
    ):
        if int(getattr(args, name)) < 1:
            raise ValueError(f"{name} must be positive")
    if int(args.seed_step) == 0 and any(
        int(getattr(args, f"{name}_images_per_prompt")) != 1
        for name in ("geneval", "dpg", "geneval2")
        if name in args.benchmarks
    ):
        # seed_step 0 gives every image the same seed, which is only meaningful
        # with one image per prompt: the "seed 42 for every prompt" protocol of
        # single-sample evaluations (e.g. arXiv 2608.29160).
        raise ValueError("seed_step 0 requires one image per prompt for every benchmark")
    _resolve_model_defaults(args)


def _resolve_model_defaults(args: argparse.Namespace) -> None:
    """Fill the family-dependent run settings from the model's adapter.

    Scale-RAE keeps every historical default (224 px, float32, CFG 1.0, 32
    blocks, K-1 denoiser calls).  PixelUMM resolves to 256 px, bfloat16, CFG
    3.5, 36 blocks and K calls, all read from its adapter/topology so the
    runner never restates the model's facts.
    """

    try:
        adapter = get_model_adapter(args.model_name)
    except KeyError:
        adapter = None
    if adapter is None or adapter.family not in _FAMILY_RUN_DEFAULTS:
        raise ValueError(
            "this runner supports Scale-RAE DiT-2.4B or DiT-9.8B, PixelUMM, raev2_siglip2_b, "
            "or MiniT2I; "
            f"got {args.model_name!r}"
        )
    defaults = _FAMILY_RUN_DEFAULTS[adapter.family]
    args.model_family = adapter.family
    if adapter.family == "scale_rae" and args.model_name in SCALE_RAE_WEIGHTS:
        expected = SCALE_RAE_WEIGHTS[args.model_name]
        if args.transformer_weights is None:
            args.transformer_weights = expected
        elif str(args.transformer_weights) in SCALE_RAE_WEIGHTS.values() and args.transformer_weights != expected:
            raise ValueError(
                f"--transformer-weights {args.transformer_weights} is not the {args.model_name} checkpoint ({expected})"
            )
    for name in ("resolution", "dtype", "transformer_weights"):
        if getattr(args, name, None) is None:
            setattr(args, name, defaults[name])
    if int(args.resolution) < 1:
        raise ValueError("resolution must be positive")
    args.num_blocks = int(adapter.topology(model_id=args.model_name).num_blocks)
    args.dead_last_entry = bool(adapter.dead_last_entry)
    args.guidance_scale = float(adapter.guidance_scale_for(args.model_name))
    if _adapter_config(args).get("minit2i_variant") == "mf":
        from jello.models.minit2i_mf import GUIDANCE_SCALE

        args.guidance_scale = float(GUIDANCE_SCALE)


def _adapter_config(args: argparse.Namespace) -> dict[str, Any]:
    path = getattr(args, "adapter_config_json", None)
    if not path:
        return {}
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    values = values.get("evaluation", values)
    config = {key: values[key] for key in ADAPTER_CONFIG_FIELDS if key in values}
    if "rae_adapter_targets" in config:
        config["rae_adapter_targets"] = tuple(config["rae_adapter_targets"])
    return config


def _build_generator(
    args: argparse.Namespace, specs: Sequence[BenchmarkSpec]
) -> tuple[Any, Any]:
    family = getattr(args, "model_family", "scale_rae")
    resolution = int(getattr(args, "resolution", None) or DEFAULT_RESOLUTION)
    values: dict[str, Any] = dict(
        evaluator=family,
        model_name=args.model_name,
        transformer_weights=args.transformer_weights,
        pipeline_weights=args.rae_decoder_repo,
        pipeline_name=family,
        rae_code_path=args.rae_code_path,
        rae_decoder_repo=args.rae_decoder_repo,
        rae_max_new_tokens=args.rae_max_new_tokens,
        rae_offload_llm=bool(getattr(args, "rae_offload_llm", False)),
        rae_prompt_template=args.rae_prompt_template,
        rae_prompt_cache_dir=args.rae_prompt_cache_dir,
        rae_diffusion_fp32=True,
        torch_compile=args.torch_compile,
        torch_compile_mode=args.torch_compile_mode,
        torch_compile_cache_dir=args.torch_compile_cache_dir,
        matmul_precision=args.matmul_precision,
        num_blocks=int(getattr(args, "num_blocks", None) or NUM_BLOCKS),
        denoising_steps=args.default_steps,
        reference_steps=(args.default_steps,),
        height=resolution,
        width=resolution,
        dtype=args.dtype,
        device=args.device,
        batch_size=args.batch_size,
        images_per_prompt=max(spec.images_per_prompt for spec in specs),
        guidance_scale=float(getattr(args, "guidance_scale", None) or 1.0),
        prompts=str(specs[0].prompts_path),
        num_prompts=len(_load_prompts(specs[0].prompts_path)),
        train_fraction=1.0,
        start_seed=args.start_seed,
        seed_step=args.seed_step,
        loop_damping=args.loop_damping,
        rae_loop_guidance=getattr(args, "rae_loop_guidance", None),
        rae_sampler_schedule=getattr(args, "rae_sampler_schedule", None),
        rae_step_dispatch=getattr(args, "rae_step_dispatch", None),
        measure_tmacs=False,
    )
    if family in ("pixelumm", "diffusionbench_rae", "minit2i"):
        # The model is the released checkpoint itself; the Scale-RAE decoder
        # repo does not apply.
        values["pipeline_weights"] = args.transformer_weights
    if family == "minit2i":
        from jello.models.minit2i import ADAPTER_TARGETS as MINIT2I_ADAPTER_TARGETS

        # Scale-RAE's fp32 diffusion switch does not apply; keep the config
        # default the search ran with.  The joint-block adapter targets are
        # MiniT2I's model defaults (``EvaluationConfig.from_dict`` fills them;
        # run configs do not restate them), so a learned state finds its
        # modules; a run config that does name targets still wins below.
        values.pop("rae_diffusion_fp32")
        values.update(rae_adapter_targets=tuple(MINIT2I_ADAPTER_TARGETS), rae_adapter_adaln_offsets=False)
    if family == "pixelumm":
        values.update(
            pixelumm_code_path=args.pixelumm_code_path,
            pixelumm_llm_path=args.pixelumm_llm_path,
            pixelumm_release_config=args.pixelumm_release_config,
            pixelumm_timestep_shift=float(args.pixelumm_timestep_shift),
            pixelumm_offload_und=bool(args.pixelumm_offload_und),
            pixelumm_grad_checkpoint=bool(args.pixelumm_grad_checkpoint),
        )
    # The run config's adapter fields (``--adapter-config-json``) win over the
    # CLI options above, so a learned state loads into the adapters it was
    # trained with.  The two PixelUMM checkout/tokenizer *paths* are the
    # exception: they describe this host, not the trained model.
    adapter_values = _adapter_config(args)
    if family == "pixelumm":
        adapter_values.pop("pixelumm_code_path", None)
        adapter_values.pop("pixelumm_llm_path", None)
    values.update(adapter_values)
    config = EvaluationConfig(**values)
    adapter = get_model_adapter(args.model_name)
    return adapter.build_generator(config), adapter


def _generation_worker(
    args_values: Mapping[str, Any],
    specs: Sequence[BenchmarkSpec],
    arms: Sequence[Arm],
    output_dir: Path,
    worker_index: int,
    worker_count: int,
    device: str,
) -> None:
    worker_args = argparse.Namespace(**dict(args_values))
    worker_args.device = device
    worker_args.worker_index = worker_index
    worker_args.worker_count = worker_count
    generator, adapter = _build_generator(worker_args, specs)
    for spec in specs:
        generate_benchmark(generator, adapter, spec, arms, output_dir, worker_args)


def generate_all(
    args: argparse.Namespace,
    specs: Sequence[BenchmarkSpec],
    arms: Sequence[Arm],
    output_dir: Path,
) -> None:
    devices = tuple(str(device) for device in (args.devices or (args.device,)))
    if len(devices) == 1:
        _generation_worker(vars(args), specs, arms, output_dir, 0, 1, devices[0])
        return

    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(
            target=_generation_worker,
            args=(
                vars(args),
                specs,
                arms,
                output_dir,
                worker_index,
                len(devices),
                device,
            ),
            name=f"scale-rae-benchmark-{worker_index}",
        )
        for worker_index, device in enumerate(devices)
    ]
    for process in processes:
        process.start()
    failures: list[str] = []
    for process in processes:
        process.join()
        if process.exitcode != 0:
            failures.append(f"{process.name} exited with code {process.exitcode}")
    if failures:
        raise RuntimeError("; ".join(failures))


def run(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    specs = benchmark_specs(args)
    args.output_dir = Path(args.output_dir).resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="scale-rae-bench-") as temporary:
        artifact, provenance = materialize_candidates(
            str(args.candidates), Path(temporary)
        )
        if getattr(args, "arms_json", None):
            arms = load_arms_json(Path(args.arms_json))
        else:
            arms = select_arms(
                artifact,
                top_k=int(args.top_k),
                candidate_split=str(args.candidate_split),
                default_steps=int(args.default_steps),
                include_baselines=bool(args.include_baselines),
                genome_ids=tuple(args.genome_ids or ()),
                extra_baseline_steps=tuple(args.extra_baseline_steps or ()),
                num_blocks=int(args.num_blocks),
                dead_last_entry=bool(args.dead_last_entry),
            )
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "status": "planned" if args.dry_run else "running",
            "created_at_unix": time.time(),
            "candidate_source": provenance,
            "candidate_source_sha256": _sha256(artifact),
            "candidate_split": args.candidate_split,
            "candidate_genome_ids": list(args.genome_ids or []),
            "selection_note": args.selection_note,
            "selection_uses_benchmark_scores": False,
            "arms": [asdict(arm) for arm in arms],
            "benchmarks": [
                {
                    **asdict(spec),
                    "prompts_path": str(spec.prompts_path.resolve()),
                    "metadata_path": str(spec.metadata_path.resolve()),
                    "num_prompts": len(_load_prompts(spec.prompts_path)),
                    "prompts_sha256": _sha256(spec.prompts_path),
                    "metadata_sha256": _sha256(spec.metadata_path),
                }
                for spec in specs
            ],
            "generation": {
                "model_name": args.model_name,
                "transformer_weights": args.transformer_weights,
                "decoder_repo": (
                    args.rae_decoder_repo if args.model_family == "scale_rae" else None
                ),
                "resolution": [int(args.resolution), int(args.resolution)],
                "guidance_scale": float(args.guidance_scale),
                "prompt_template": args.rae_prompt_template,
                "start_seed": args.start_seed,
                "seed_step": args.seed_step,
                "seed_images_per_prompt": getattr(args, "seed_images_per_prompt", None),
                "loop_damping": args.loop_damping,
                "loop_guidance": getattr(args, "rae_loop_guidance", None),
                "sampler_schedule": getattr(args, "rae_sampler_schedule", None),
                "step_dispatch": getattr(args, "rae_step_dispatch", None),
                "matmul_precision": args.matmul_precision,
                "torch_compile": args.torch_compile,
                "devices": list(args.devices or [args.device]),
            },
        }
        if args.model_family != "scale_rae":
            # Scale-RAE manifests keep their historical shape; other families
            # record what a reader needs to interpret the arms' call counts.
            manifest["generation"].update(
                {
                    "model_family": args.model_family,
                    "num_blocks": int(args.num_blocks),
                    "dtype": args.dtype,
                    "actual_denoising_calls": (
                        "K_minus_1" if args.dead_last_entry else "K"
                    ),
                    "pixelumm_code_path": getattr(args, "pixelumm_code_path", None),
                    "pixelumm_timestep_shift": getattr(
                        args, "pixelumm_timestep_shift", None
                    ),
                }
            )
        if any(spec.name == "geneval2" for spec in specs):
            manifest["geneval2_protocol"] = {
                "official_repo": GENEVAL2_REPO,
                "official_commit": GENEVAL2_COMMIT,
                "vqa_model": GENEVAL2_VQA_MODEL,
                "method": "soft_tifa_gm",
                # Generation sees rae_prompt_template.format(prompt=...); the
                # VQA scorer sees the untemplated prompt from geneval2_data.
                "scorer_prompt": "original geneval2_data.jsonl prompt (untemplated)",
                "layout": "geneval2/<arm>/images/<prompt:04d>_<image>.png, "
                "geneval2/<arm>/image_paths_<image>.json",
            }
        manifest_path = args.output_dir / "benchmark_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        if args.dry_run:
            print(
                json.dumps(
                    {"status": "planned", "arms": [arm.slug for arm in arms]}, indent=2
                )
            )
            return manifest

        generate_all(args, specs, arms, args.output_dir)
        manifest["packed_outputs"] = pack_outputs(specs, arms, args.output_dir)
        commands = evaluator_commands(specs, arms, args.output_dir, args)
        manifest["evaluator_script"] = str(
            write_evaluator_script(commands, args.output_dir)
        )
        if args.run_evaluators:
            run_evaluators(commands)
            manifest["official_evaluators_ran"] = True
        else:
            manifest["official_evaluators_ran"] = False
        manifest["status"] = "complete"
        manifest["completed_at_unix"] = time.time()
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        return manifest


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = run(args)
    print(
        json.dumps(
            {"status": manifest["status"], "output_dir": str(args.output_dir)},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
