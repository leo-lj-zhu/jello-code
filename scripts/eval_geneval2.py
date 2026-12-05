#!/usr/bin/env python3
"""Score GenEval 2 images with the official Soft-TIFA ``evaluation.py``.

GenEval 2 (Kamath et al., arXiv:2512.16853, github.com/facebookresearch/GenEval2)
scores one image per prompt: ``evaluation.py`` takes a ``{prompt: image_path}``
JSON, asks Qwen3-VL-8B-Instruct every question of the prompt's ``vqa_list``,
and keeps the probability of the correct answer as that atom's soft score.
This wrapper does not reimplement any of that.  It

1. builds, for each image index ``j`` of an arm (``images/<prompt:04d>_<j>.png``,
   written by ``eval_compositional.py --benchmarks
   geneval2``), the official ``{prompt: image_path}`` mapping;
2. shards the 800 prompts round-robin over the given GPUs (the data file is
   sorted by atom count, so round-robin balances the work) and runs the
   official CLI once per (image index, shard), each process pinned to one GPU
   with ``CUDA_VISIBLE_DEVICES`` in the scorer's own interpreter
   (``--python``; transformers 4.57, unlike the generation environment);
3. merges the per-atom soft-score lists back into benchmark order and writes
   ``<arm>/geneval2_scores.json``.

By default every official process runs with
``jello/rewards/geneval2_sitecustomize`` first on its ``PYTHONPATH``, which
swaps Qwen3-VL's bf16 Conv3d patch embed for the identical matmul
(``jello/rewards/qwen3vl_fast_patch_embed.py``: 14-70x faster on 5090 / A100 /
H100, scores differ by bf16 rounding only).  ``evaluation.py`` itself is unmodified.
``--official-patch-embed`` runs the stock Conv3d; the choice is recorded as
``vqa_patch_embed`` in the output, and a scorer log without the patch's marker
line is reported.

The official script is not multi-GPU aware: it loads the model with
``device_map="auto"``, which on a 2-GPU box would *split* one model across both
cards rather than run two copies.  Hence the per-GPU shards.

``soft_tifa_gm`` and ``soft_tifa_am`` run the same ``soft_tifa`` function and
save identical per-atom lists; they differ only in the number printed at the
end.  One ``soft_tifa_gm`` pass therefore yields both aggregates, which this
wrapper recomputes from the saved lists exactly as the official code does
(GM: ``scipy.stats.gmean`` == ``exp(mean(log s))``; AM: ``sum(s) / len(s)``;
both then averaged over prompts), and cross-checks the GM (or AM) against the
score the official script printed for every shard.

Normalised output (all scores in [0, 1]; the official printout is x100)::

    {"schema": "geneval2_scores_v1", ..., "summary": {"soft_tifa_gm": ...,
     "soft_tifa_am": ..., "skills_am": {...}, "atom_count_gm": {...},
     "per_image_index": [...]},
     "prompts": [{"prompt_index", "prompt", "atom_count", "skills",
                  "questions", "answers",
                  "images": [{"image_index", "image", "atom_scores",
                              "soft_tifa_gm", "soft_tifa_am"}]}]}

Usage (with GenEval 2 cloned at a6e82d2 and its own venv)::

    python scripts/eval_geneval2.py <run>/geneval2/<arm> [<arm> ...] \\
        --geneval2-root ./GenEval2 \\
        --python ./.venv-geneval2/bin/python --devices 0 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
#: Prepended to the scorer processes' PYTHONPATH unless --official-patch-embed.
FAST_PATCH_DIR = REPO_ROOT / "jello" / "rewards" / "geneval2_sitecustomize"
#: Must match ``qwen3vl_fast_patch_embed.MARKER`` (that module is not imported here:
#: this wrapper needs only the standard library).
FAST_PATCH_MARKER = "[qwen3vl-fast-patch-embed] installed"

GENEVAL2_REPO = "https://github.com/facebookresearch/GenEval2"
#: The commit whose ``evaluation.py`` / ``geneval2_data.jsonl`` this wrapper
#: was written against (HEAD of ``main`` on 2026-09-25).
GENEVAL2_COMMIT = "a6e82d2289e8d418f27f0adee77908b07060eea3"
GENEVAL2_DATA_SHA256 = (
    "09233adbc9f877fba205f1a20efa4a8640e7e62a91dfd55893562bed8a928e43"
)
VQA_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
VENDORED_DATA = REPO_ROOT / "prompts/geneval2_data.jsonl"
SKILLS = ("object", "attribute", "count", "position", "verb")
ATOM_COUNTS = tuple(range(3, 11))
METHODS = ("soft_tifa_gm", "soft_tifa_am")

SCORES_FILENAME = "geneval2_scores.json"
IMAGES_DIRNAME = "images"
RAW_DIRNAME = "geneval2_raw"
_IMAGE_NAME = re.compile(r"^(\d{4,})_(\d+)\.png$")
_SCORE_LINE = re.compile(r"^Score: (\S+)\s*$", re.MULTILINE)


def image_filename(prompt_index: int, image_index: int) -> str:
    return f"{prompt_index:04d}_{image_index}.png"


def mapping_filename(image_index: int) -> str:
    """The official ``{prompt: image_filepath}`` JSON for one image index."""

    return f"image_paths_{image_index}.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_benchmark_lines(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """Raw lines (reused verbatim for shards) and parsed rows, in file order."""

    lines = [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [json.loads(line) for line in lines]
    prompts = [row["prompt"] for row in rows]
    if len(set(prompts)) != len(prompts):
        raise ValueError(f"{path}: GenEval 2 prompts must be unique (they key the image map)")
    for row in rows:
        if len(row["skills"]) != len(row["vqa_list"]):
            raise ValueError(f"{path}: skills/vqa_list length mismatch for {row['prompt']!r}")
    return lines, rows


def discover_images(arm_dir: Path, num_prompts: int) -> int:
    """Images per prompt of a complete arm (every prompt has indices 0..n-1)."""

    found: dict[int, set[int]] = {}
    for path in (Path(arm_dir) / IMAGES_DIRNAME).iterdir():
        match = _IMAGE_NAME.match(path.name)  # skips macOS ._* files, *.part
        if match:
            found.setdefault(int(match.group(1)), set()).add(int(match.group(2)))
    if not found:
        raise FileNotFoundError(f"no GenEval 2 images under {arm_dir / IMAGES_DIRNAME}")
    n = max(len(v) for v in found.values())
    expected = set(range(n))
    bad = [i for i in range(num_prompts) if found.get(i) != expected]
    extra = sorted(set(found) - set(range(num_prompts)))
    if bad or extra:
        raise RuntimeError(
            f"{arm_dir}: incomplete GenEval 2 images (expected {n} per prompt for "
            f"{num_prompts} prompts; bad prompts {bad[:5]}, unknown {extra[:5]})"
        )
    return n


def check_packed_mapping(
    arm_dir: Path, image_index: int, rows: Sequence[Mapping[str, Any]]
) -> None:
    """If the generator's official mapping is present, it must agree with the data."""

    path = Path(arm_dir) / mapping_filename(image_index)
    if not path.is_file():
        return
    mapping = json.loads(path.read_text(encoding="utf-8"))
    if set(mapping) != {row["prompt"] for row in rows}:
        raise ValueError(f"{path}: prompts differ from the GenEval 2 benchmark data")
    for index, row in enumerate(rows):
        if Path(mapping[row["prompt"]]).name != image_filename(index, image_index):
            raise ValueError(
                f"{path}: prompt {index} maps to {mapping[row['prompt']]!r}, "
                f"expected {image_filename(index, image_index)}"
            )


def shard_indices(num_prompts: int, num_shards: int) -> list[list[int]]:
    return [list(range(shard, num_prompts, num_shards)) for shard in range(num_shards)]


@dataclass(frozen=True)
class Job:
    arm_dir: Path
    image_index: int
    shard: int
    num_shards: int
    prompt_indices: tuple[int, ...]

    def _stem(self) -> str:
        return f"img{self.image_index}_shard{self.shard}of{self.num_shards}"

    @property
    def raw_dir(self) -> Path:
        return self.arm_dir / RAW_DIRNAME

    @property
    def data_path(self) -> Path:
        return self.raw_dir / f"{self._stem()}.data.jsonl"

    @property
    def mapping_path(self) -> Path:
        return self.raw_dir / f"{self._stem()}.image_paths.json"

    @property
    def output_path(self) -> Path:
        return self.raw_dir / f"{self._stem()}.score_lists.json"

    @property
    def log_path(self) -> Path:
        return self.raw_dir / f"{self._stem()}.log"


def plan_jobs(arm_dir: Path, images_per_prompt: int, num_prompts: int, num_shards: int) -> list[Job]:
    return [
        Job(Path(arm_dir).resolve(), j, s, num_shards, tuple(indices))
        for j in range(images_per_prompt)
        for s, indices in enumerate(shard_indices(num_prompts, num_shards))
        if indices
    ]


def prepare_job(job: Job, lines: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    job.raw_dir.mkdir(parents=True, exist_ok=True)
    job.data_path.write_text("".join(lines[i] + "\n" for i in job.prompt_indices), encoding="utf-8")
    images = job.arm_dir / IMAGES_DIRNAME
    mapping = {
        rows[i]["prompt"]: str((images / image_filename(i, job.image_index)).resolve())
        for i in job.prompt_indices
    }
    job.mapping_path.write_text(json.dumps(mapping, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def evaluation_command(python: str, root: Path, job: Job, method: str) -> list[str]:
    return [
        str(python),
        str(Path(root) / "evaluation.py"),
        "--benchmark_data", str(job.data_path),
        "--image_filepath_data", str(job.mapping_path),
        "--method", method,
        "--output_file", str(job.output_path),
    ]


def parse_reported_score(log_text: str) -> float | None:
    """The last ``Score: <x100 value>`` line the official script printed."""

    matches = _SCORE_LINE.findall(log_text)
    return float(matches[-1]) if matches else None


def load_job_output(job: Job, rows: Sequence[Mapping[str, Any]]) -> list[list[float]] | None:
    """The shard's per-atom score lists if it finished, else None."""

    if not job.output_path.is_file() or not job.log_path.is_file():
        return None
    try:
        lists = json.loads(job.output_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(lists, list) or len(lists) != len(job.prompt_indices):
        return None
    for index, scores in zip(job.prompt_indices, lists):
        if not isinstance(scores, list) or len(scores) != len(rows[index]["vqa_list"]):
            return None
    if parse_reported_score(job.log_path.read_text(encoding="utf-8", errors="replace")) is None:
        return None
    return [[float(value) for value in scores] for scores in lists]


def scorer_env(base: Mapping[str, str], device: str, *, omp_threads: int,
               fast_patch_embed: bool) -> dict[str, str]:
    """Environment of one official scorer process."""

    env = dict(base)
    env["CUDA_VISIBLE_DEVICES"] = _cuda_index(device)
    env.setdefault("OMP_NUM_THREADS", str(omp_threads))
    env.setdefault("PYTHONUNBUFFERED", "1")
    if fast_patch_embed:
        if not (FAST_PATCH_DIR / "sitecustomize.py").is_file():
            raise FileNotFoundError(f"fast patch-embed hook missing: {FAST_PATCH_DIR}; pass --official-patch-embed to skip it")
        env["PYTHONPATH"] = os.pathsep.join(
            [str(FAST_PATCH_DIR)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
        )
    return env


def _cuda_index(device: str) -> str:
    value = str(device)
    return value.split(":", 1)[1] if value.startswith("cuda:") else value


def run_jobs(
    jobs: Sequence[Job],
    *,
    python: str,
    root: Path,
    method: str,
    devices: Sequence[str],
    omp_threads: int,
    fast_patch_embed: bool = True,
) -> None:
    """Run each shard's jobs sequentially on its own GPU; shards in parallel."""

    by_device: dict[int, list[Job]] = {}
    for job in jobs:
        by_device.setdefault(job.shard % len(devices), []).append(job)
    failures: list[str] = []
    lock = threading.Lock()

    def worker(slot: int, queue: Sequence[Job]) -> None:
        env = scorer_env(os.environ, devices[slot], omp_threads=omp_threads,
                         fast_patch_embed=fast_patch_embed)
        for job in queue:
            command = evaluation_command(python, root, job, method)
            started = time.time()
            print(f"[geneval2] gpu {env['CUDA_VISIBLE_DEVICES']}: {job.arm_dir.name} "
                  f"image {job.image_index} shard {job.shard}/{job.num_shards}", flush=True)
            with job.log_path.open("w", encoding="utf-8") as log:
                result = subprocess.run(command, cwd=root, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, text=True)
            if result.returncode != 0:
                with lock:
                    failures.append(f"{job.log_path} (exit {result.returncode})")
                return
            print(f"[geneval2] done {job.log_path.name} in {time.time() - started:.0f}s", flush=True)
            if fast_patch_embed and FAST_PATCH_MARKER not in job.log_path.read_text(errors="replace"):
                print(f"[geneval2] WARNING: {job.log_path} lacks {FAST_PATCH_MARKER!r}: the fast "
                      "patch embed did not load (slow Conv3d path; see the log)", flush=True)

    threads = [threading.Thread(target=worker, args=(slot, queue)) for slot, queue in sorted(by_device.items())]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failures:
        raise RuntimeError("official GenEval 2 evaluation failed: " + "; ".join(failures))


def gmean(values: Sequence[float]) -> float:
    """``scipy.stats.gmean`` for non-negative input (0 if any value is 0)."""

    if any(value <= 0.0 for value in values):
        return 0.0
    return math.exp(sum(math.log(value) for value in values) / len(values))


def amean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def normalize_arm(
    arm_dir: Path,
    jobs: Sequence[Job],
    rows: Sequence[Mapping[str, Any]],
    outputs: Mapping[Job, list[list[float]]],
    *,
    method: str,
    benchmark_data: Path,
    official_commit: str | None,
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    arm_dir = Path(arm_dir).resolve()
    images_per_prompt = 1 + max(job.image_index for job in jobs)
    scores: dict[tuple[int, int], list[float]] = {}
    reported: dict[int, list[tuple[float, int]]] = {}
    for job in jobs:
        for index, values in zip(job.prompt_indices, outputs[job]):
            scores[(index, job.image_index)] = values
        value = parse_reported_score(job.log_path.read_text(encoding="utf-8", errors="replace"))
        reported.setdefault(job.image_index, []).append((float(value), len(job.prompt_indices)))

    prompts = []
    for index, row in enumerate(rows):
        images = []
        for j in range(images_per_prompt):
            values = scores[(index, j)]
            images.append({
                "image_index": j,
                "image": f"{IMAGES_DIRNAME}/{image_filename(index, j)}",
                "atom_scores": values,
                "soft_tifa_gm": gmean(values),
                "soft_tifa_am": amean(values),
            })
        prompts.append({
            "prompt_index": index,
            "prompt": row["prompt"],
            "atom_count": int(row["atom_count"]),
            "skills": list(row["skills"]),
            "questions": [question for question, _ in row["vqa_list"]],
            "answers": [answer for _, answer in row["vqa_list"]],
            "images": images,
        })

    per_image = []
    for j in range(images_per_prompt):
        gm = amean([p["images"][j]["soft_tifa_gm"] for p in prompts])
        am = amean([p["images"][j]["soft_tifa_am"] for p in prompts])
        shards = reported[j]
        official = sum(v * n for v, n in shards) / sum(n for _, n in shards)
        ours = 100.0 * (gm if method == "soft_tifa_gm" else am)
        if abs(official - ours) > tolerance * max(1.0, abs(ours)):
            raise RuntimeError(
                f"{arm_dir}: image {j} recomputed {method} x100 = {ours:.8f} but the "
                f"official script printed {official:.8f}; outputs are misaligned"
            )
        per_image.append({"image_index": j, "soft_tifa_gm": gm, "soft_tifa_am": am,
                          "official_reported_score_x100": official})

    summary = summarize(prompts)
    summary["per_image_index"] = per_image
    return {
        "schema": "geneval2_scores_v1",
        "arm_dir": str(arm_dir),
        "official_repo": GENEVAL2_REPO,
        "official_commit": official_commit,
        "pinned_commit": GENEVAL2_COMMIT,
        "vqa_model": VQA_MODEL,
        "method": method,
        "benchmark_data": str(Path(benchmark_data).resolve()),
        "benchmark_data_sha256": sha256_file(benchmark_data),
        "num_shards": max(job.num_shards for job in jobs),
        "images_per_prompt": images_per_prompt,
        "created_at_unix": time.time(),
        "summary": summary,
        "prompts": prompts,
    }


def summarize(prompts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Benchmark aggregates as in the official ``evaluation.py`` / ``soft_tifa_analysis.py``.

    Overall GM/AM: mean over prompts (x images) of the per-image GM/AM.  Skills:
    Soft-TIFA AM pooled over every atom of that skill.  Atom counts: mean GM
    over the prompts of that atomicity.
    """

    images = [(p, image) for p in prompts for image in p["images"]]
    skill_values: dict[str, list[float]] = {}
    atom_values: dict[int, list[float]] = {}
    for prompt, image in images:
        for skill, value in zip(prompt["skills"], image["atom_scores"]):
            skill_values.setdefault(skill, []).append(value)
        atom_values.setdefault(int(prompt["atom_count"]), []).append(image["soft_tifa_gm"])
    return {
        "num_prompts": len(prompts),
        "num_images": len(images),
        "soft_tifa_gm": amean([image["soft_tifa_gm"] for _, image in images]),
        "soft_tifa_am": amean([image["soft_tifa_am"] for _, image in images]),
        "skills_am": {s: amean(skill_values[s]) for s in SKILLS if s in skill_values},
        "atom_count_gm": {str(k): amean(atom_values[k]) for k in sorted(atom_values)},
    }


def _git_head(root: Path) -> str | None:
    try:
        result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def score_arms(args: argparse.Namespace) -> list[Path]:
    root = Path(args.geneval2_root).resolve()
    if not (root / "evaluation.py").is_file():
        raise FileNotFoundError(root / "evaluation.py")
    commit = _git_head(root)
    if commit != GENEVAL2_COMMIT and not args.allow_unpinned:
        raise RuntimeError(
            f"{root} is at {commit!r}, not the pinned GenEval 2 commit {GENEVAL2_COMMIT}; "
            "check it out or pass --allow-unpinned"
        )
    data_path = Path(args.benchmark_data or root / "geneval2_data.jsonl").resolve()
    if sha256_file(data_path) != GENEVAL2_DATA_SHA256 and not args.allow_unpinned:
        raise RuntimeError(f"{data_path} differs from the pinned geneval2_data.jsonl")
    lines, rows = load_benchmark_lines(data_path)
    devices = list(args.devices)
    num_shards = int(args.shards or len(devices))

    plans: list[tuple[Path, list[Job]]] = []
    for arm_dir in args.arm_dirs:
        arm_dir = Path(arm_dir).resolve()
        n = discover_images(arm_dir, len(rows))
        if args.images_per_prompt is not None and n != args.images_per_prompt:
            raise RuntimeError(f"{arm_dir} has {n} images per prompt, not {args.images_per_prompt}")
        for j in range(n):
            check_packed_mapping(arm_dir, j, rows)
        plans.append((arm_dir, plan_jobs(arm_dir, n, len(rows), num_shards)))

    pending = []
    for arm_dir, jobs in plans:
        for job in jobs:
            if args.force or load_job_output(job, rows) is None:
                prepare_job(job, lines, rows)
                pending.append(job)
    print(f"[geneval2] {sum(len(j) for _, j in plans)} jobs, {len(pending)} to run on "
          f"devices {devices}", flush=True)
    if args.dry_run:
        fast = not args.official_patch_embed
        for job in pending:
            prefix = f"PYTHONPATH={FAST_PATCH_DIR}:$PYTHONPATH " if fast else ""
            print(f"{prefix}CUDA_VISIBLE_DEVICES={_cuda_index(devices[job.shard % len(devices)])} "
                  + " ".join(evaluation_command(args.python, root, job, args.method)))
        return []
    run_jobs(pending, python=args.python, root=root, method=args.method,
             devices=devices, omp_threads=int(args.omp_threads),
             fast_patch_embed=not args.official_patch_embed)

    written = []
    for arm_dir, jobs in plans:
        outputs = {}
        for job in jobs:
            values = load_job_output(job, rows)
            if values is None:
                raise RuntimeError(f"{job.output_path} is missing or incomplete; see {job.log_path}")
            outputs[job] = values
        result = normalize_arm(arm_dir, jobs, rows, outputs, method=args.method,
                               benchmark_data=data_path, official_commit=commit)
        # Shards resumed from an earlier invocation keep whatever path they ran with.
        result["vqa_patch_embed"] = "conv3d_official" if args.official_patch_embed else "linear_matmul"
        path = arm_dir / SCORES_FILENAME
        temporary = path.with_suffix(".json.part")
        temporary.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        os.replace(temporary, path)
        s = result["summary"]
        print(f"[geneval2] {arm_dir.name}: Soft-TIFA GM {100 * s['soft_tifa_gm']:.2f}, "
              f"AM {100 * s['soft_tifa_am']:.2f} -> {path}", flush=True)
        written.append(path)
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("arm_dirs", type=Path, nargs="+",
                        help="arm directories (<run>/geneval2/<arm>) holding images/")
    parser.add_argument("--geneval2-root", type=Path, required=True,
                        help=f"clone of {GENEVAL2_REPO} at {GENEVAL2_COMMIT[:12]}")
    parser.add_argument("--python", default=sys.executable,
                        help="interpreter of the GenEval 2 env (transformers==4.57.0)")
    parser.add_argument("--devices", nargs="+", default=["0"],
                        help="GPU indices (or cuda:N); one official process per GPU")
    parser.add_argument("--shards", type=int, default=None,
                        help="prompt shards per image index (default: one per device)")
    parser.add_argument("--method", choices=METHODS, default="soft_tifa_gm")
    parser.add_argument("--benchmark-data", type=Path, default=None,
                        help="defaults to <geneval2-root>/geneval2_data.jsonl")
    parser.add_argument("--images-per-prompt", type=int, default=None,
                        help="assert this many images per prompt (default: detect)")
    parser.add_argument("--omp-threads", type=int, default=8)
    parser.add_argument("--allow-unpinned", action="store_true",
                        help="accept a checkout/data file other than the pinned commit")
    parser.add_argument("--official-patch-embed", action="store_true",
                        help="run Qwen3-VL's stock bf16 Conv3d patch embed (slow on 5090/A100/H100) "
                             "instead of the identical matmul")
    parser.add_argument("--force", action="store_true", help="re-run finished shards")
    parser.add_argument("--dry-run", action="store_true", help="print the official commands only")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.shards is not None and args.shards < 1:
        raise SystemExit("--shards must be positive")
    score_arms(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
