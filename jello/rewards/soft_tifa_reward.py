"""Frozen Soft-TIFA (GenEval 2) outer fitness with the official scoring rule.

GenEval 2 (Kamath et al., arXiv:2512.16853) asks Qwen3-VL-8B-Instruct every
atomic question of a prompt's ``vqa_list`` and keeps the softmax probability
of the correct one-word answer as that atom's soft score.  This module
reproduces ``soft_tifa`` from the official ``evaluation.py`` (commit
``a6e82d2``): the same question template, answer variants (summed without
de-duplication, first token of each), first-token scores from greedy
``generate(max_new_tokens=1)``, and the same per-prompt aggregates.  The only
change is that all questions of one image run as one left-padded batch.

Per-image fitness is the atom mean (Soft-TIFA AM) by default; ``gm`` selects
the geometric mean that GenEval 2 headlines.  Both, and the atom scores, are
recorded.  Questions come from a GenEval 2-format JSONL keyed by exact prompt
text, so every scored prompt must have a ``vqa_list``.

No model/runtime imports occur until construction.  Inner updates use ImageReward.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import subprocess
import sys
import weakref
from collections.abc import Sequence
from pathlib import Path
from typing import Any

VQA_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
# Official evaluation.py loads the hub head; pin it so a resume cannot drift.
VQA_MODEL_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
OFFICIAL_COMMIT = "a6e82d2289e8d418f27f0adee77908b07060eea3"
AGGREGATES = ("am", "gm")
_NUMBERS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}
_YES = ["Yes", "yes", " yes", " Yes"]


def is_soft_tifa(name: str) -> bool:
    return str(name).strip().lower() in {"soft-tifa", "soft_tifa", "softtifa"}


def answer_variants(question: str, answer: str) -> list[str]:
    """Official ``soft_tifa`` answer list (duplicates are kept on purpose)."""

    if question.startswith("How many"):
        numeric = _NUMBERS.get(answer, "other")
        return [answer, answer.capitalize(), " " + answer, " " + answer.capitalize(),
                numeric, " " + numeric]
    return list(_YES)


def aggregate(atom_scores: Sequence[float], method: str) -> float:
    if not atom_scores:
        raise ValueError("Soft-TIFA needs at least one atom score")
    if method == "am":
        return sum(atom_scores) / len(atom_scores)
    # scipy.stats.gmean == exp(mean(log s)); a zero atom zeroes the prompt.
    if min(atom_scores) <= 0:
        return 0.0
    return math.exp(sum(math.log(s) for s in atom_scores) / len(atom_scores))


def load_questions(path: str | Path) -> dict[str, list[tuple[str, str]]]:
    questions: dict[str, list[tuple[str, str]]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        vqa = row.get("vqa_list")
        if not isinstance(vqa, list) or not vqa:
            raise ValueError(f"Soft-TIFA data row has no vqa_list: {row.get('prompt')!r}")
        questions[str(row["prompt"]).strip()] = [(str(q), str(a)) for q, a in vqa]
    return questions


def data_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _linear_patch_embed(model: Any) -> None:
    """Run the vision patch embed as the equivalent matmul.

    Same computation as ``scripts/eval_geneval2.py`` applies to the official
    scorer (``qwen3vl_fast_patch_embed``); results differ from the bf16 Conv3d
    only by rounding.
    """

    # Loaded by path: this file also runs as a standalone ``--worker`` script in
    # the scorer's own venv, where the ``experiments`` package is not importable.
    import importlib.util

    name = "_jello_qwen3vl_fast_patch_embed"
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).resolve().with_name("qwen3vl_fast_patch_embed.py")
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    linear_patch_embed = module.linear_patch_embed

    embed = model.model.visual.patch_embed

    def forward(hidden_states):
        return linear_patch_embed(embed.proj, hidden_states)

    embed.forward = forward


class SoftTIFAScorer:
    """Persistent Qwen3-VL judge; images are scored serially in input order."""

    def __init__(
        self,
        *,
        data_path: str,
        aggregate_method: str = "am",
        device: str = "cuda",
        model_path: str | None = None,
        revision: str = VQA_MODEL_REVISION,
        fast_patch_embed: bool = True,
        backend: Any = None,
    ) -> None:
        if aggregate_method not in AGGREGATES:
            raise ValueError(f"soft_tifa_aggregate must be one of {AGGREGATES}")
        self.aggregate_method = aggregate_method
        self.fast_patch_embed = bool(fast_patch_embed)
        self.questions = load_questions(data_path)
        self.last_components: list[dict[str, Any]] = []
        self.model = None
        if backend is None:
            backend = self._load(model_path, revision, device)
        # backend(image_path, questions, answer_lists) -> list of soft scores
        self.backend = backend

    def _load(self, model_path: str | None, revision: str, device: str) -> Any:
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        ref = model_path or VQA_MODEL
        kwargs = {} if model_path else {"revision": revision}
        processor = AutoProcessor.from_pretrained(ref, **kwargs)
        processor.tokenizer.padding_side = "left"
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            ref, dtype=torch.bfloat16, device_map=device, **kwargs
        ).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        if self.fast_patch_embed:
            _linear_patch_embed(model)
        self.model = model
        encode = processor.tokenizer.encode

        def backend(image_path: str, questions: list[str], answer_lists: list[list[str]]) -> list[float]:
            messages = [
                [{"role": "user", "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": f"{q} Answer in one word."},
                ]}]
                for q in questions
            ]
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt", padding=True,
            ).to(model.device)
            with torch.inference_mode():
                out = model.generate(
                    **inputs, max_new_tokens=1, do_sample=False,
                    output_scores=True, return_dict_in_generate=True,
                )
            probs = torch.softmax(out.scores[0].float(), dim=-1)
            scores = []
            for row, answers in enumerate(answer_lists):
                ids = [encode(a)[0] for a in answers]
                scores.append(float(sum(probs[row, i].item() for i in ids)))
            return scores

        return backend

    def score_many(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        self.last_components = []
        components = []
        for prompt, path in pairs:
            vqa = self.questions.get(str(prompt).strip())
            if vqa is None:
                raise KeyError(f"Soft-TIFA has no questions for prompt {prompt!r}")
            atoms = self.backend(
                str(path), [q for q, _ in vqa], [answer_variants(q, a) for q, a in vqa]
            )
            if len(atoms) != len(vqa) or not all(math.isfinite(s) and s >= 0 for s in atoms):
                raise ValueError("Soft-TIFA returned invalid atom scores")
            components.append({
                "atom_scores": [float(s) for s in atoms],
                "am": aggregate(atoms, "am"),
                "gm": aggregate(atoms, "gm"),
            })
        self.last_components = components
        return [row[self.aggregate_method] for row in components]


_DIST_ENV_VARS = frozenset({
    "MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE", "LOCAL_RANK",
    "LOCAL_WORLD_SIZE", "GROUP_RANK", "NODE_RANK",
})


def _close_process(process: subprocess.Popen[str]) -> None:
    if process.stdin is not None:
        process.stdin.close()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    if process.stdout is not None:
        process.stdout.close()


class SubprocessSoftTIFA:
    """One persistent judge process per evaluator, in an isolated runtime.

    Same JSON-lines protocol as ``SubprocessDynEval``: only prompts, paths and
    scores cross the pipe, and model logs go to stderr.
    """

    def __init__(self, python: str, **settings: Any) -> None:
        self.last_components = []
        env = {k: v for k, v in os.environ.items() if k not in _DIST_ENV_VARS}
        self.process = subprocess.Popen(
            [str(python), "-u", str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env,
        )
        self._finalizer = weakref.finalize(self, _close_process, self.process)
        try:
            if self._request(settings).get("ready") is not True:
                raise RuntimeError("Soft-TIFA worker did not confirm model initialization")
        except BaseException:
            self.close()
            raise

    def _request(self, request: Any) -> dict[str, Any]:
        if not self._finalizer.alive:
            raise RuntimeError("Soft-TIFA worker is closed")
        assert self.process.stdin is not None and self.process.stdout is not None
        try:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError("Soft-TIFA worker exited; see its stderr diagnostics") from exc
        if not line:
            raise RuntimeError("Soft-TIFA worker exited; see its stderr diagnostics")
        response = json.loads(line)
        if not isinstance(response, dict):
            raise TypeError("Soft-TIFA worker returned an invalid response")
        if "error" in response:
            raise RuntimeError(f"Soft-TIFA worker failed: {response['error']}")
        return response

    def score_many(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            self.last_components = []
            return []
        response = self._request({"pairs": list(pairs)})
        scores = response.get("scores")
        self.last_components = response.get("components", [])
        if not isinstance(scores, list) or len(scores) != len(pairs):
            raise ValueError("Soft-TIFA worker returned the wrong number of scores")
        if not all(math.isfinite(float(score)) for score in scores):
            raise ValueError("Soft-TIFA worker returned non-finite scores")
        return [float(score) for score in scores]

    def close(self) -> None:
        self._finalizer()


def _worker() -> None:
    try:
        settings = json.loads(sys.stdin.readline())
        with contextlib.redirect_stdout(sys.stderr):
            scorer = SoftTIFAScorer(**settings)
        print(json.dumps({"ready": True}), flush=True)
    except Exception as exc:  # noqa: BLE001 - transport arbitrary initialization errors
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), flush=True)
        return
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                scores = scorer.score_many(request["pairs"])
            response = {"scores": scores, "components": scorer.last_components}
        except Exception as exc:  # noqa: BLE001 - transport arbitrary inference errors
            response = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(response, allow_nan=False), flush=True)



def settings_from_config(config: Any, data_path: str) -> dict[str, Any]:
    return {
        "data_path": data_path,
        "aggregate_method": config.soft_tifa_aggregate,
        "device": config.soft_tifa_device or config.device,
        "model_path": config.soft_tifa_model_path,
    }


def provenance(config: Any, data_path: str) -> dict[str, Any]:
    return {
        "outer_objective": f"soft_tifa_{config.soft_tifa_aggregate}_mean",
        "inner_scorer": config.resolved_inner_scorer,
        "reward_model": config.soft_tifa_model_path or f"{VQA_MODEL}@{VQA_MODEL_REVISION}",
        "reward_paper": "https://arxiv.org/abs/2512.16853",
        "reward_code_revision": f"facebookresearch/GenEval2@{OFFICIAL_COMMIT} (soft_tifa, batched per image)",
        "reward_questions": data_path,
        "reward_questions_sha256": data_sha256(data_path),
        "reward_normalization": f"per-image {config.soft_tifa_aggregate.upper()} of atom probabilities in [0, 1]",
        "reward_runtime": "subprocess" if config.soft_tifa_python else "in_process",
        "reward_device": config.soft_tifa_device or config.device,
    }


__all__ = [
    "AGGREGATES", "SoftTIFAScorer", "SubprocessSoftTIFA", "aggregate",
    "answer_variants", "is_soft_tifa", "load_questions", "provenance",
    "settings_from_config",
]


if __name__ == "__main__":
    if sys.argv[1:] != ["--worker"]:
        raise SystemExit("Usage: soft_tifa_reward.py --worker")
    _worker()
