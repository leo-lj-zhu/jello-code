"""Frozen DynEval-4B outer fitness using the authors' pinned inference code.

No model/runtime imports occur until construction. Inner updates use ImageReward.
Scores are an equal-weight mean of the two branches, linearly mapped 1..5 to 0..1.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import weakref
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

UPSTREAM_REVISION = "54f5e492eb4b68235dac58ec9247d003158a9c20"
SOURCE_SHA256 = "8187b7ef95709bd0dcc2edc722548d37fe5e0a4ca36fb6e2a35df9be55dfa377"


def is_dyneval(name: str) -> bool:
    return str(name).strip().lower() in {"dyneval", "dyneval-4b", "dyneval_4b"}


def aggregate_result(result: Mapping[str, Any]) -> dict[str, float]:
    """Reject incomplete/invalid evaluations instead of averaging surviving scores."""

    def branch(rows: Any, name: str) -> float:
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"DynEval {name} has no scored questions")
        scores = []
        for row in rows:
            value = row.get("score") if isinstance(row, Mapping) else None
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"DynEval {name} has an invalid question score")  # noqa: TRY004 - malformed model output
            score = float(value)
            if not math.isfinite(score) or not 1 <= score <= 5:
                raise ValueError(
                    f"DynEval {name} question score must be finite and in [1, 5]"
                )
            scores.append(score)
        return sum(scores) / len(scores)

    answers = result.get("answers")
    questions = result.get("questions")
    if (
        not isinstance(questions, list)
        or not questions
        or not isinstance(answers, list)
        or len(answers) != len(questions)
    ):
        raise ValueError("DynEval T2IA question/answer coverage is incomplete")
    t2ia = branch(answers, "T2IA")
    iqa = result.get("iqa")
    if not isinstance(iqa, Mapping):
        raise ValueError("DynEval is missing IQA")  # noqa: TRY004 - malformed model output
    generated = iqa.get("iqa_questions")
    evaluated = iqa.get("questions")
    if (
        not isinstance(generated, list)
        or not generated
        or not isinstance(evaluated, list)
        or len(generated) != len(evaluated)
    ):
        raise ValueError("DynEval IQA question/answer coverage is incomplete")
    # Confirm each expected question is actually scored (counts alone are insufficient).
    for expected, actual, name in (
        (questions, answers, "T2IA"),
        (generated, evaluated, "IQA"),
    ):
        if any(
            not isinstance(r, Mapping)
            or not isinstance(r.get("question"), str)
            or not r["question"].strip()
            for r in expected + actual
        ):
            raise ValueError(f"DynEval {name} returned invalid questions")
        if [r.get("question") for r in expected] != [r.get("question") for r in actual]:
            raise ValueError(f"DynEval {name} returned mismatched questions")
    quality = branch(evaluated, "IQA")
    raw = 0.5 * t2ia + 0.5 * quality
    return {"t2ia": t2ia, "iqa": quality, "raw": raw, "score": (raw - 1.0) / 4.0}


class DynEvalScorer:
    """Persistent official runner; pairs are scored serially in input order."""

    def __init__(
        self,
        *,
        code_path: str | None = None,
        checkpoint_path: str | None = None,
        device: str = "cuda",
        runner: Any = None,
    ) -> None:
        self.args = SimpleNamespace(
            checkpoint=checkpoint_path,
            repo_id="vcl-iisc/DynEval-Evaluator",
            variant="4b",
            dtype="bfloat16",
            device_map=device,
            score_type="both",
            hide_elements=False,
            include_raw=False,
            max_new_tokens_elements=256,
            max_new_tokens_questions=256,
            max_new_tokens_answers=768,
            max_new_tokens_iqa_scene_graph=1024,
            max_new_tokens_iqa_questions=1024,
            max_new_tokens_iqa_final=2048,
        )
        if runner is None:
            if not code_path:
                raise ValueError(
                    "DynEval requires dyneval_code_path (a checkout of the official DynEval code)"
                )
            source = Path(code_path).expanduser().resolve() / "run_inference.py"
            if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
                raise ValueError(
                    f"DynEval inference source differs from pinned revision {UPSTREAM_REVISION}"
                )
            spec = importlib.util.spec_from_file_location(
                "_jello_official_dyneval", source
            )
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(module)
            except ImportError as exc:
                raise RuntimeError(
                    "DynEval needs the official Qwen3-VL dependencies; use dyneval_python for an isolated runtime"
                ) from exc
            runner = module.DynEvalRunner(self.args)
        self.runner = runner
        self.model = getattr(runner, "model", None)
        if self.model is not None:
            self.model.eval()
            for parameter in self.model.parameters():
                parameter.requires_grad_(False)
        self.last_components: list[dict[str, float]] = []

    def score_many(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        import torch

        self.last_components = []
        components = []
        with torch.inference_mode():
            for prompt, path in pairs:
                components.append(
                    aggregate_result(self.runner.run(prompt, Path(path), self.args))
                )
        self.last_components = components
        return [row["score"] for row in components]


_DIST_ENV_VARS = frozenset(
    {
        "MASTER_ADDR",
        "MASTER_PORT",
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
        "GROUP_RANK",
        "NODE_RANK",
    }
)


def _close_process(process: subprocess.Popen[str]) -> None:
    # Closing stdin lets an idle worker leave its request loop, also when its
    # owning multiprocessing worker dies.  Bound the wait during normal exit.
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


class SubprocessDynEval:
    """One persistent scorer process per evaluator, with an isolated runtime.

    Only paths and prompts cross the pipe; adapter tensors and generator
    gradients stay in the parent.  Upstream model logs go to stderr so stdout
    is exclusively the JSON protocol.  The model loads once, before timing.
    """

    def __init__(self, python: str, **settings: Any) -> None:
        self.last_components = []
        # Keep the scorer independent of the generator worker's distributed group.
        env = {k: v for k, v in os.environ.items() if k not in _DIST_ENV_VARS}
        self.process = subprocess.Popen(
            [str(python), "-u", str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self._finalizer = weakref.finalize(self, _close_process, self.process)
        try:
            response = self._request(settings)
            if response.get("ready") is not True:
                raise RuntimeError(
                    "DynEval worker did not confirm model initialization"
                )
        except BaseException:
            self.close()
            raise

    def _request(self, request: Any) -> dict[str, Any]:
        if not self._finalizer.alive:
            raise RuntimeError("DynEval worker is closed")
        assert self.process.stdin is not None and self.process.stdout is not None
        try:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError(
                "DynEval worker exited; see its stderr diagnostics"
            ) from exc
        if not line:
            raise RuntimeError("DynEval worker exited; see its stderr diagnostics")
        try:
            response = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError("DynEval worker returned invalid JSON") from exc
        if not isinstance(response, dict):
            raise TypeError("DynEval worker returned an invalid response")
        if "error" in response:
            raise RuntimeError(f"DynEval worker failed: {response['error']}")
        return response

    def score_many(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            self.last_components = []
            return []
        response = self._request({"pairs": list(pairs)})
        scores = response.get("scores")
        self.last_components = response.get("components", [])
        if not isinstance(scores, list) or len(scores) != len(pairs):
            raise ValueError("DynEval worker returned the wrong number of scores")
        if not all(math.isfinite(float(score)) for score in scores):
            raise ValueError("DynEval worker returned non-finite scores")
        return [float(score) for score in scores]

    def close(self) -> None:
        self._finalizer()


def _worker() -> None:
    """Serve JSON requests without importing the repository/model runtime."""

    try:
        settings = json.loads(sys.stdin.readline())
        with contextlib.redirect_stdout(sys.stderr):
            scorer = DynEvalScorer(**settings)
        print(json.dumps({"ready": True}), flush=True)
    except Exception as exc:  # noqa: BLE001 - transport arbitrary SDK initialization errors
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), flush=True)
        return
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                scores = scorer.score_many(request["pairs"])
            response = {"scores": scores, "components": scorer.last_components}
        except Exception as exc:  # noqa: BLE001 - transport arbitrary SDK inference errors
            response = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(response, allow_nan=False), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["--worker"]:
        raise SystemExit("Usage: dyneval_reward.py --worker")
    _worker()
