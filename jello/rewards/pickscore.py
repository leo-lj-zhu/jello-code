"""PickScore v1 raw, temperature-scaled text/image similarity.

Follows https://huggingface.co/yuvalkirstain/PickScore_v1. Scores are
independent per pair: no softmax over unrelated images or scoring batches.
Model weights and Transformers are loaded only when constructing a scorer.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from PIL import Image

MODEL_ID = "yuvalkirstain/PickScore_v1"
PROCESSOR_ID = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
# Hub commits the scores were validated against; a moving ``main`` could
# silently change every score, so loads are pinned unless a caller overrides.
MODEL_REVISION = "a4e4367c6dfa7288a00c550414478f865b875800"
PROCESSOR_REVISION = "1c2b8495b28150b8a4922ee1c8edee224c284c0c"


def is_pickscore(name: str) -> bool:
    return str(name).lower().replace("-", "").replace("_", "") in {
        "pickscore", "pickscorev1", "yuvalkirstain/pickscorev1",
    }


class BatchedPickScore:
    """Score aligned (prompt, image path) pairs, preserving input order."""

    def __init__(
        self,
        device: str | None = None,
        batch_size: int = 32,
        *,
        model: Any = None,
        processor: Any = None,
        model_revision: str | None = MODEL_REVISION,
        processor_revision: str | None = PROCESSOR_REVISION,
    ) -> None:
        import torch

        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("PickScore batch_size must be a positive integer")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        # Injected objects carry no Hub revision; record ``None`` for them.
        self.model_revision = model_revision if model is None else None
        self.processor_revision = processor_revision if processor is None else None
        if model is None or processor is None:
            from transformers import AutoModel, AutoProcessor

            if processor is None:
                processor = AutoProcessor.from_pretrained(PROCESSOR_ID, revision=processor_revision)
            if model is None:
                model = AutoModel.from_pretrained(MODEL_ID, revision=model_revision)
        self.processor = processor
        self.model = model.eval().to(self.device)
        self.model.requires_grad_(False)

    def provenance(self) -> dict[str, Any]:
        return {
            "model_id": MODEL_ID,
            "model_revision": self.model_revision,
            "processor_id": PROCESSOR_ID,
            "processor_revision": self.processor_revision,
            "batch_size": self.batch_size,
        }

    def score(self, prompt: str, image_path: str | Path) -> float:
        return self.score_many([(prompt, str(image_path))])[0]

    def score_many(self, pairs: list[tuple[str, str]]) -> list[float]:
        import torch
        import torch.nn.functional as F

        scores: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(pairs), self.batch_size):
                chunk = pairs[start:start + self.batch_size]
                images = []
                try:
                    for _, path in chunk:
                        with Image.open(path) as image:
                            images.append(image.convert("RGB"))
                    image_inputs = self.processor(
                        images=images, return_tensors="pt",
                    ).to(self.device)
                finally:
                    for image in images:
                        image.close()
                text_inputs = self.processor(
                    text=[prompt for prompt, _ in chunk], padding=True,
                    truncation=True, max_length=77, return_tensors="pt",
                ).to(self.device)
                image_features = self.model.get_image_features(**image_inputs)
                text_features = self.model.get_text_features(**text_inputs)
                # Only aligned pairs are needed, avoiding a quadratic batch matrix.
                values = self.model.logit_scale.exp() * (
                    F.normalize(text_features.float(), dim=-1)
                    * F.normalize(image_features.float(), dim=-1)
                ).sum(dim=-1)
                batch_scores = values.cpu().tolist()
                if len(batch_scores) != len(chunk) or not all(math.isfinite(v) for v in batch_scores):
                    raise ValueError("PickScore returned invalid or non-finite scores")
                scores.extend(float(value) for value in batch_scores)
        return scores
