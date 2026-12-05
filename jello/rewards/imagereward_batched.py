import re
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from PIL import Image

if TYPE_CHECKING:
    import ImageReward as RM

DEFAULT_SCORE_BATCH_SIZE = 256


class BatchedImageReward:
    """Batched wrapper around ImageReward-v1.0 for throughput on H100.

    The shipped `RM.ImageReward.score(prompt, image_path)` API calls the
    visual encoder + BLIP text encoder once per image, which leaves the
    GPU severely underused when scoring the thousands of images produced
    by one NSGA-II generation. This class preserves the scalar-score
    semantics but runs the visual encoder and text encoder on a batch of
    (prompt, image) pairs at a time.

    Reuse an instance across many directories: the BLIP visual + text
    encoders and the MLP head stay resident on GPU.
    """

    def __init__(
        self,
        model: "RM.ImageReward",
        batch_size: int = DEFAULT_SCORE_BATCH_SIZE,
    ) -> None:
        # If the model was wrapped with torch.compile, grab the raw module
        # so that we can read `.blip`, `.mlp`, `.mean`, `.std`, etc. without
        # going through the dynamo dispatcher.
        raw = getattr(model, "_orig_mod", model)
        self.model = raw
        self.batch_size = batch_size
        self.device = raw.device

    @torch.inference_mode()
    def score_many(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Return per-pair rewards for `[(prompt, image_path), ...]`.

        Order of returned scores matches the input order.
        """
        if not pairs:
            return []
        out: list[float] = [0.0] * len(pairs)
        blip = self.model.blip
        preprocess = self.model.preprocess
        device = self.device
        bs = self.batch_size

        for start in range(0, len(pairs), bs):
            chunk = pairs[start : start + bs]
            prompts = [p for p, _ in chunk]
            images = []
            for _, path in chunk:
                images.append(preprocess(Image.open(path)))
            image_tensor = torch.stack(images, dim=0).to(device)

            text_input = blip.tokenizer(
                prompts,
                padding="max_length",
                truncation=True,
                max_length=35,
                return_tensors="pt",
            ).to(device)

            image_embeds = blip.visual_encoder(image_tensor)
            image_atts = torch.ones(
                image_embeds.size()[:-1], dtype=torch.long, device=device
            )

            text_output = blip.text_encoder(
                text_input.input_ids,
                attention_mask=text_input.attention_mask,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_atts,
                return_dict=True,
            )
            txt_features = text_output.last_hidden_state[:, 0, :].float()
            rewards = self.model.mlp(txt_features)
            rewards = (rewards - self.model.mean) / self.model.std
            rewards = rewards.squeeze(-1).detach().cpu().tolist()
            if isinstance(rewards, float):
                rewards = [rewards]
            for i, r in enumerate(rewards):
                out[start + i] = float(r)
        return out


DEFAULT_BENCHMARK_DIR = Path(__file__).parent / "../../results/benchmark/"
DEFAULT_BENCHMARK_PROMPTS = DEFAULT_BENCHMARK_DIR / "benchmark-prompts.json"
DEFAULT_IMAGE_DIR = DEFAULT_BENCHMARK_DIR / "full-benchmark" / "images"

# Pattern to extract prompt id and image seed from filenames.
# Full pattern: 000__prompt_id:prompt_0000__prompt_seed:000__image_seed:000
FILENAME_PATTERN = re.compile(
    r".*__prompt_id:(?P<prompt_id>.+?)__.*?__image_seed:(?P<image_seed>\d+)"
)
# Text-mode (generate_embeddings.py): 000__prompt_seed:000__image_seed:000
FILENAME_PATTERN_TXT = re.compile(
    r"(?P<prompt_id>\d+)__prompt_seed:\d+__image_seed:(?P<image_seed>\d+)"
)
# Simple fallback: prompt_0000__image_seed:000
FILENAME_PATTERN_SIMPLE = re.compile(
    r"(?P<prompt_id>.+?)__image_seed:(?P<image_seed>\d+)"
)
FILENAME_PATTERN_PARTI = re.compile(
    r"(?P<prompt_num>\d+)__prompt_seed:(?P<prompt_seed>.+?)__image_seed:(?P<image_seed>\d+)"
)
FILENAME_PATTERN_TOCA = re.compile(r"(?P<prompt_num>\d+)__.*")
FILENAME_PATTERN_TOCA_SEEDED = re.compile(
    r"(?P<prompt_num>\d+)__.*?image_seed:(?P<image_seed>\d+)"
)


# Define a protocol for scorers
