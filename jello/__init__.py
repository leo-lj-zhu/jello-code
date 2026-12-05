"""JELLO: Jointly Evolving Loops via Lamarckian Optimization.

Subpackages & modules
---------------------
inference   high-level inference API & Hugging Face checkpoint downloader
config      YAML config loading with ``base:`` inheritance and GPU auto-discovery
genome      loop schedules (which blocks repeat, at which steps), damping, and topologies
search      Lamarckian NSGA-II evolution, evaluator, and multi-GPU worker pool
models      backbone adapters: Scale-RAE, RAEv2, MiniT2I (+ MeanFlow), PixelUMM (+ video), HiDream-O1 (+ FP8)
adapters    inner-loop trainable weights: NoRA / LoRA / PiSSA / TaRA and EAM
rewards     ImageReward, HPSv3, PickScore, Soft-TIFA, and DynEval scorers
tts         test-time scaling samplers: Best-of-N, PSP, and GLASS + FKS
eval        frontier selection and benchmark helpers
"""

from .inference import CHECKPOINT_HF_REPOS, JelloInference, download_checkpoint

__all__ = ["CHECKPOINT_HF_REPOS", "JelloInference", "download_checkpoint"]
