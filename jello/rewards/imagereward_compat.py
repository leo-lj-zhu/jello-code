"""Compatibility helpers for the unmaintained ImageReward 1.5 package.

ImageReward vendors an old BLIP/BERT implementation that imports
``apply_chunking_to_forward`` from ``transformers.modeling_utils``.  Recent
Transformers releases moved that helper to ``transformers.pytorch_utils``.
Keep the small, process-local alias here so model-backed runners can use a
modern Transformers version required by newer diffusion pipelines without
editing either third-party package in the environment.
"""

from __future__ import annotations

from typing import Any


def patch_transformers_for_image_reward() -> bool:
    """Install ImageReward's removed Transformers import compatibility alias.

    Returns ``True`` when the alias is already present or was installed and
    ``False`` when Transformers is not installed (or no compatible helper is
    available).  The latter is intentionally non-fatal so the subsequent
    ImageReward import can produce the normal missing-dependency error.
    """

    try:
        import transformers.modeling_utils as modeling_utils
    except ImportError:
        return False

    try:
        from transformers import pytorch_utils
    except ImportError:
        return False

    # ImageReward imports these symbols directly from modeling_utils at
    # module import time.  Assigning the canonical implementations preserves
    # the expected old signatures and does not mutate any model behavior.
    names = (
        "apply_chunking_to_forward",
        "find_pruneable_heads_and_indices",
        "prune_linear_layer",
    )
    for name in names:
        if not hasattr(modeling_utils, name) and hasattr(pytorch_utils, name):
            setattr(modeling_utils, name, getattr(pytorch_utils, name))
    return all(hasattr(modeling_utils, name) for name in names)


def load_image_reward() -> Any:
    """Patch the legacy import path and lazily import ImageReward."""

    patch_transformers_for_image_reward()
    import ImageReward as reward

    return reward
