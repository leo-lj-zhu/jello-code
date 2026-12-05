"""Frozen HPSv3 inference for the evolutionary outer objective.

The released inferencer returns (mu, uncertainty) per prompt/image.  As in
the authors' benchmark, selection uses mu and averages over paired samples.
The ranking loss trains the reward model; it is not a generator loss here.

Imports are lazy.  ``python --worker`` also works as a standalone file in an
isolated HPSv3 environment (its Transformers pin predates PixelUMM/Qwen3).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import subprocess
import sys
import weakref
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def is_hpsv3(name: str) -> bool:
    return str(name).strip().lower() in {
        "hpsv3",
        "hps-v3",
        "hps_v3",
        "mizzenai/hpsv3",
    }


class BatchedHPSv3:
    """Adapt the official SDK to ``score_many([(prompt, path), ...])``."""

    def __init__(
        self,
        *,
        device: str = "cuda",
        batch_size: int = 1,
        config_path: str | None = None,
        checkpoint_path: str | None = None,
        inferencer: Any = None,
        shift_augment: int = 0,
    ) -> None:
        if (
            isinstance(batch_size, bool)
            or int(batch_size) != batch_size
            or batch_size < 1
        ):
            raise ValueError("hpsv3_batch_size must be a positive integer")
        self.batch_size = int(batch_size)
        if isinstance(shift_augment, bool) or int(shift_augment) != shift_augment or shift_augment < 0:
            raise ValueError("hpsv3_shift_augment must be a non-negative integer")
        self.shift_augment = int(shift_augment)
        self._augment_dir: Any = None
        if inferencer is None:
            try:
                from hpsv3 import HPSv3RewardInferencer
            except ImportError as exc:
                raise RuntimeError(
                    "HPSv3 runtime is unavailable. Install hpsv3==1.0.0 in a "
                    "separate environment and set evaluation.hpsv3_python to "
                    "its Python executable (see README.md)."
                ) from exc
            inferencer = HPSv3RewardInferencer(
                config_path=config_path,
                checkpoint_path=checkpoint_path,
                device=device,
                differentiable=False,
            )
        self.inferencer = inferencer
        self.model = getattr(inferencer, "model", None)
        if self.model is not None:
            self.model.eval()
            for parameter in self.model.parameters():
                parameter.requires_grad_(False)

    def _augmented_path(self, prompt: str, path: str) -> str:
        """Crop off a random 0..S-1 px border offset and a random 0..2S px of extra size before scoring.

        HPSv3 resizes every image to 448x448 and patches it at 14 px, so a 512 px image from a 16-px-patch
        generator lands exactly one generator patch per HPSv3 patch (16 * 448/512 = 14).  A per-patch pattern
        then reads as a coherent signal to HPSv3's patch embedding: a cheap reward hack.  Shifting the crop
        origin and rescaling by a non-integer factor breaks that alignment.  The crop is a deterministic
        function of the prompt only, so every genome is scored under the same transform for the same prompt
        (paired comparisons stay paired).
        """
        import hashlib
        import tempfile

        from PIL import Image

        if self._augment_dir is None:
            self._augment_dir = tempfile.TemporaryDirectory(prefix="hpsv3_shift_")
        s = self.shift_augment
        rng = int.from_bytes(hashlib.sha256(prompt.encode("utf-8")).digest()[:8], "big")
        ox, oy, extra = rng % s, (rng // s) % s, (rng // (s * s)) % (2 * s + 1)
        with Image.open(path) as image:
            image = image.convert("RGB")
            w, h = image.size
            side_w = w - s - extra
            side_h = round(h * side_w / w)
            box = (ox, oy, ox + side_w, oy + side_h)
            if box[2] > w or box[3] > h or side_w < w // 2:
                raise ValueError(f"shift_augment {s} too large for a {w}x{h} image")
            out = Path(self._augment_dir.name) / (hashlib.sha1(f"{path}|{prompt}".encode()).hexdigest() + ".png")
            image.crop(box).save(out)
        return str(out)

    def score_many(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        import torch

        if self.shift_augment:
            pairs = [(prompt, self._augmented_path(prompt, str(path))) for prompt, path in pairs]
        scores: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(pairs), self.batch_size):
                batch = pairs[start : start + self.batch_size]
                rewards = self.inferencer.reward(
                    prompts=[prompt for prompt, _ in batch],
                    image_paths=[str(path) for _, path in batch],
                )
                if len(rewards) != len(batch):
                    raise ValueError(
                        f"HPSv3 returned {len(rewards)} scores for {len(batch)} images"
                    )
                for row in rewards:
                    if len(row) != 2:
                        raise ValueError(
                            "HPSv3 must return (mu, uncertainty) per image"
                        )
                    mu = float(row[0])
                    if not math.isfinite(mu):
                        raise ValueError("HPSv3 returned a non-finite mu score")
                    scores.append(mu)
        return scores


_DIST_ENV_VARS = frozenset(
    {"MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK", "NODE_RANK"}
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


class SubprocessHPSv3:
    """One persistent scorer process per evaluator, with an isolated runtime.

    Only paths and prompts cross the pipe; adapter tensors and generator
    gradients stay in the parent.  Upstream model logs go to stderr so stdout
    is exclusively the JSON protocol.  The model loads once, before timing.
    """

    def __init__(self, python: str, **settings: Any) -> None:
        # The parent (PixelUMM) initializes a single-rank torch.distributed
        # group through these variables.  Inherited, they make HPSv3's
        # HF TrainingArguments try to join/bind that group (EADDRINUSE).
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
                raise RuntimeError("HPSv3 worker did not confirm model initialization")
        except BaseException:
            self.close()
            raise

    def _request(self, request: Any) -> dict[str, Any]:
        if not self._finalizer.alive:
            raise RuntimeError("HPSv3 worker is closed")
        assert self.process.stdin is not None and self.process.stdout is not None
        try:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError(
                "HPSv3 worker exited; see its stderr diagnostics"
            ) from exc
        if not line:
            raise RuntimeError("HPSv3 worker exited; see its stderr diagnostics")
        try:
            response = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError("HPSv3 worker returned invalid JSON") from exc
        if not isinstance(response, dict):
            raise TypeError("HPSv3 worker returned an invalid response")
        if "error" in response:
            raise RuntimeError(f"HPSv3 worker failed: {response['error']}")
        return response

    def score_many(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        scores = self._request({"pairs": list(pairs)}).get("scores")
        if not isinstance(scores, list) or len(scores) != len(pairs):
            raise ValueError("HPSv3 worker returned the wrong number of scores")
        if not all(math.isfinite(float(score)) for score in scores):
            raise ValueError("HPSv3 worker returned non-finite scores")
        return [float(score) for score in scores]

    def close(self) -> None:
        self._finalizer()


def _worker() -> None:
    """Serve JSON requests without importing the repository/model runtime."""

    try:
        settings = json.loads(sys.stdin.readline())
        with contextlib.redirect_stdout(sys.stderr):
            scorer = BatchedHPSv3(**settings)
        print(json.dumps({"ready": True}), flush=True)
    except Exception as exc:  # noqa: BLE001 - transport arbitrary SDK initialization errors
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), flush=True)
        return
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                scores = scorer.score_many(request["pairs"])
            response = {"scores": scores}
        except Exception as exc:  # noqa: BLE001 - transport arbitrary SDK inference errors
            response = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(response, allow_nan=False), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["--worker"]:
        raise SystemExit("Usage: hpsv3_reward.py --worker")
    _worker()
