"""Evaluation adapters for the looped-DiT experiment.

The CPU smoke path intentionally has no model weights.  ``DummyEvaluator``
is therefore the default and produces a deterministic *synthetic proxy* for
search plumbing tests.  It never labels that proxy as ImageReward.  GPU runs
can opt into ``PixArtEvaluator``; imports, model construction, and ImageReward
loading are all lazy so importing this module remains cheap and CPU-safe.

The evolutionary search calls ``evaluate(genome, context)``.  The context is
kept as a small dataclass here, but evaluators also accept a structurally
compatible context object from ``search.py``.  This avoids tying the model
adapter to a particular search implementation while preserving a strict
callable contract.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Mapping, Protocol, Sequence

from jello.rewards.pickscore import is_pickscore
from jello.genome.damping import DEFAULT_LOOP_DAMPING, normalize_loop_damping

from jello.search.compute_accounting import ACCOUNTING_VERSION
from jello.rewards.dyneval_reward import is_dyneval
from jello.rewards.hpsv3_reward import is_hpsv3
from jello.rewards.soft_tifa_reward import is_soft_tifa
from jello.rewards.composite_reward import is_hpsv3_soft_tifa


DEFAULT_MODEL_WEIGHTS = "PixArt-alpha/PixArt-XL-2-256x256"
DEFAULT_PIPELINE_WEIGHTS = "PixArt-alpha/PixArt-XL-2-1024-MS"
DEFAULT_PIPELINE_NAME = "pixart_alpha"
DEFAULT_PROMPTS = Path("prompts/ImageRewardPrompts.txt")
DEFAULT_NUM_BLOCKS = 28
DEFAULT_NUM_STEPS = 20
DEFAULT_REFERENCE_STEPS = (20, 50)
DEFAULT_BATCH_SIZE = 100
DEFAULT_GUIDANCE_SCALE = 4.5
DEFAULT_DTYPE = "float16"
DEFAULT_SCORER = "ImageReward-v1.0"
ACCOUNTING_UNAVAILABLE = "unavailable"
DEFAULT_RAE_DECODER_REPO = "nyu-visionx/siglip2_decoder"
DEFAULT_RAE_MAC_PROFILE = Path("jello/search/scale_rae_mac_profile.json")
# PixelUMM-only options and their defaults.  A field still at its default is
# omitted from ``EvaluationConfig.to_dict`` so the provenance (and therefore
# the resume fingerprint) of every run that predates the PixelUMM backend is
# unchanged.
DEFAULT_PIXELUMM_TIMESTEP_SHIFT = 3.0
#: LoRA targets of the Scale-RAE LightningDiT block.  Meaningless for any other
#: backbone, so a PixelUMM adapter run must name its own (gen-expert) targets.
DEFAULT_RAE_ADAPTER_TARGETS = ("attn.qkv", "attn.proj", "mlp.w12", "mlp.w3")
_PIXELUMM_FIELD_DEFAULTS: dict[str, Any] = {
    "pixelumm_code_path": None,
    "pixelumm_llm_path": None,
    "pixelumm_release_config": None,
    "pixelumm_timestep_shift": DEFAULT_PIXELUMM_TIMESTEP_SHIFT,
    "pixelumm_offload_und": False,
    "pixelumm_grad_checkpoint": False,
    # How the NoRA SVD basis is computed (``lora.NORA_METHODS``); the
    # default is the original Scale-RAE host float64 SVD.  Added with the
    # PixelUMM adapters, whose 252 matrices need a GPU method.
    "rae_adapter_nora_method": "cpu_float64",
}
# HiDream-O1-Image (``hidream_o1``) options; omitted from ``to_dict`` at their
# defaults for the same reason as the PixelUMM keys.
_HIDREAM_FIELD_DEFAULTS: dict[str, Any] = {
    "hidream_code_path": None,
    "hidream_scheduler": "unipc",
    "hidream_timestep_shift": 3.0,
    "hidream_noise_scale": 8.0,
    "hidream_grad_checkpoint": False,
    "hidream_split_cfg": False,
    "hidream_fp32_state": False,
    "hidream_fp8_weights": None,
    "hidream_fp8_matmul": True,
}
_REWARD_FIELD_DEFAULTS: dict[str, Any] = {
    "dyneval_code_path": None,
    "dyneval_checkpoint_path": None,
    "dyneval_device": None,
    "dyneval_python": None,
    "soft_tifa_data": None,
    "soft_tifa_aggregate": "am",
    "soft_tifa_device": None,
    "soft_tifa_python": None,
    "soft_tifa_model_path": None,
    "composite_soft_tifa_weight": None,
    "rae_adapt_prompt_count": None,
    "rae_adapt_prompt_seed": 0,
    "inner_scorer": None,
    "pickscore_batch_size": 32,
    "hpsv3_batch_size": 1,
    "hpsv3_config_path": None,
    "hpsv3_checkpoint_path": None,
    "hpsv3_device": None,
    "hpsv3_python": None,
    "hpsv3_shift_augment": 0,
}


class _PersistentDirectory:
    """Context-manager adapter for an artifact directory we keep on disk."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __enter__(self) -> str:
        return str(self.path)

    def __exit__(self, *_: Any) -> None:
        return None


@dataclass(frozen=True)
class PromptRecord:
    """One prompt/seed pair used by every candidate and baseline."""

    index: int
    prompt: str
    seed: int
    split: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PromptSplit:
    """Deterministic, disjoint train/held-out prompt partition."""

    train: tuple[PromptRecord, ...]
    heldout: tuple[PromptRecord, ...]
    source: str
    source_sha256: str
    split_rule: str
    seed: int
    start_seed: int
    seed_step: int

    @property
    def all_records(self) -> tuple[PromptRecord, ...]:
        seen: set[int] = set()
        unique: list[PromptRecord] = []
        for record in self.train + self.heldout:
            if record.index not in seen:
                seen.add(record.index)
                unique.append(record)
        return tuple(unique)

    @property
    def prompt_count(self) -> int:
        return len(self.all_records)

    def records(self, split: str) -> tuple[PromptRecord, ...]:
        split = str(split).lower()
        if split in {"train", "calibration", "search", "fitness", "baseline"}:
            return self.train
        if split in {"heldout", "holdout", "validation", "eval", "test"}:
            return self.heldout
        if split in {"all", "full"}:
            return self.all_records
        raise ValueError(f"Unknown prompt split {split!r}; use train or heldout.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "source_sha256": self.source_sha256,
            "split_rule": self.split_rule,
            "seed": self.seed,
            "start_seed": self.start_seed,
            "seed_step": self.seed_step,
            "train": [record.to_dict() for record in self.train],
            "heldout": [record.to_dict() for record in self.heldout],
        }


@dataclass(frozen=True)
class EvaluationConfig:
    """Model/evaluation settings shared by dummy and GPU evaluators.

    ``batch_size`` counts generated sample rows before classifier-free
    guidance.  PixArt's pipeline expands those rows to ``2 * batch_size``
    transformer rows internally, so the default is 100 sample rows / 200 CFG
    rows as requested by the experiment.
    """

    model_name: str = "pixart_alpha"
    transformer_weights: str = DEFAULT_MODEL_WEIGHTS
    pipeline_weights: str = DEFAULT_PIPELINE_WEIGHTS
    pipeline_name: str = DEFAULT_PIPELINE_NAME
    diffusionbench_code_path: str | None = None
    diffusionbench_revision: str = "a4a0f5c22e70f7f253f47a5250b478ae5084acd7"
    diffusionbench_timestep_shift: float = 48 ** 0.5
    # Scale-RAE is an external, non-Diffusers runtime.  These options are
    # ignored by PixArt/Flux adapters and kept here so a single immutable
    # config can still be fingerprinted and handed to worker processes.
    rae_code_path: str | None = None
    rae_decoder_repo: str = DEFAULT_RAE_DECODER_REPO
    rae_max_new_tokens: int = 512
    rae_diffusion_fp32: bool = True
    # Scale-RAE is an instruction-tuned MLLM, not a bare text-to-image model:
    # handed a raw keyword prompt it frequently answers with *text* and emits
    # no image tokens at all, which surfaces as "generated no decodable image
    # embedding".  Upstream's own examples are all phrased as requests ("Can
    # you generate a photo of ..."), so the generation call wraps the prompt.
    # This affects only what the model is asked; ImageReward still scores the
    # original prompt, and "{prompt}" alone restores the raw behaviour.
    rae_prompt_template: str = "Generate an image of {prompt}"
    # Optional process-safe, disk-backed cache for Scale-RAE's autoregressive
    # prompt conditionings.  Workers sharing this directory pay the Qwen
    # prefix cost once per unique prompt, even across resumed runs.
    rae_prompt_cache_dir: str | None = None
    # One-time eager calibration for Scale-RAE's LightningDiT.  Candidate
    # accounting uses the measured per-block and fixed-per-call constants;
    # calflops never has to trace a torch.compile wrapper during the GA.
    rae_mac_profile_path: str | None = None
    # PixelUMM (NVIDIA unified multimodal model; 36-layer gen-expert decoder).
    # Like the ``rae_*`` block above these are ignored by every other family,
    # and the ``rae_adapter_*`` / ``rae_adapt_*`` keys are shared with it for
    # the Lamarckian adapters.  ``pixelumm_code_path`` is the upstream
    # checkout, ``pixelumm_llm_path`` the Qwen3 config+tokenizer directory and
    # ``pixelumm_release_config`` the release YAML (None: the checkout's
    # default).  ``transformer_weights`` is the released checkpoint.
    # ``pixelumm_timestep_shift`` changes the sampler's sigma schedule, hence
    # what is generated, so it is fingerprinted; ``pixelumm_offload_und``
    # (park the understanding expert off-GPU) and ``pixelumm_grad_checkpoint``
    # (activation checkpointing of the differentiable trajectory) change only
    # memory and latency, so ``run_search.config_fingerprint`` excludes them.
    # Pin MiniT2I runtime code and weights together; part of run provenance.
    minit2i_revision: str = "5b4da2870d1554992670d1005567e9d55b1b37bb"
    # "sdpa" swaps upstream's einsum + softmax attention for fused
    # scaled_dot_product_attention: the same function (fp32 softmax inside, no
    # materialised score matrix), 1.5x faster sampling on a 4090, but not
    # bit-identical bf16 images.  "upstream" keeps the released code path.
    minit2i_attention: str = "upstream"
    # "mf" samples the released four-step Mean Flow student (MiniT2I-B/16-MF,
    # ``minit2i_mf``) from converted weights in ``transformer_weights``;
    # "diffusion" is the released diffusion model.
    minit2i_variant: str = "diffusion"
    pixelumm_code_path: str | None = None
    pixelumm_llm_path: str | None = None
    pixelumm_release_config: str | None = None
    pixelumm_timestep_shift: float = DEFAULT_PIXELUMM_TIMESTEP_SHIFT
    pixelumm_offload_und: bool = False
    pixelumm_grad_checkpoint: bool = False
    # HiDream-O1-Image (Qwen3-VL-8B pixel DiT; see ``jello.models.hidream_o1``).
    # The scheduler, shift and noise scale change what is generated and are
    # fingerprinted; ``hidream_grad_checkpoint`` / ``hidream_split_cfg`` only
    # change memory, latency and bf16 tiling.  ``hidream_fp32_state`` keeps the
    # sampler state in float32 instead of upstream's per-step bf16 rounding.
    hidream_code_path: str | None = None
    hidream_scheduler: str = "unipc"
    hidream_timestep_shift: float = 3.0
    hidream_noise_scale: float = 8.0
    hidream_grad_checkpoint: bool = False
    hidream_split_cfg: bool = False
    hidream_fp32_state: bool = False
    # ComfyUI ``*_fp8_scaled.safetensors`` (e4m3 x per-tensor scale): every
    # linear it quantizes becomes a frozen ``fp8_linear.Fp8Linear``; the
    # ``full_precision_matrix_mult: false`` ones (MLP gate/up) also run fp8
    # matmuls unless ``hidream_fp8_matmul`` is false (weight-only fp8).
    hidream_fp8_weights: str | None = None
    hidream_fp8_matmul: bool = True
    # ``torch.compile`` controls.  These change only how fast a candidate is
    # evaluated, never what it computes, so ``run_search.config_fingerprint``
    # excludes them and toggling compilation keeps a resume valid.
    torch_compile: bool = False
    torch_compile_mode: str = "default"
    torch_compile_cache_dir: str | None = None
    # TF32 matmuls on an fp32 head are a large speedup, but unlike compilation
    # they *change the numbers*.  This one therefore stays inside the run
    # fingerprint: a TF32 frontier is not comparable to a strict-fp32 one, and
    # a resume must not silently switch between them.  "highest" is fp32.
    matmul_precision: str = "highest"
    # --- full Lamarckian per-block adapters (Scale-RAE; PixelUMM shares the
    # ``rae_adapter_*`` / ``rae_adapt_*`` / ``rae_state_dir`` keys and names its
    # own ``rae_adapter_targets``) --------------------------------------------
    # ``rae_adapter_rank`` > 0 installs rank-r LoRA on the listed linear
    # layers of every LightningDiT block; ``rae_adapter_adaln_offsets`` adds a
    # learned bias on each block's AdaLN modulation output.  Both are keyed by
    # base block index, so a child inherits them regardless of its loop
    # topology.  Rank 0 with offsets off is gate-only inner loop.
    rae_adapter_rank: int = 0
    rae_adapter_alpha: float | None = None
    rae_adapter_targets: tuple[str, ...] = DEFAULT_RAE_ADAPTER_TARGETS
    rae_adapter_adaln_offsets: bool = False
    rae_adapter_init_seed: int = 0
    rae_adapter_init_scale: float = 1.0
    # ``nora`` replaces the gaussian-A / zero-B LoRA start with NoRA (see
    # ``lora.AdapterSpec``); ``rae_adapter_nora_rank`` is its frozen
    # outer rank.  Left at their defaults they are omitted from ``to_dict`` so
    # the evaluator provenance of older runs, and therefore resume, is unchanged.
    rae_adapter_lora_init: str = "gaussian"
    rae_adapter_nora_rank: int = 0
    # ``cpu_float64`` (host full SVD, the Scale-RAE default), ``device_float32``
    # (full float32 SVD on the weight's device) or ``device_lowrank`` (seeded
    # randomized SVD there).  Part of the run fingerprint when non-default: it
    # defines the basis a learned state lives in.
    rae_adapter_nora_method: str = "cpu_float64"
    # Precomputed ``tara`` factors (``lora.save_tara_init``); omitted
    # from ``to_dict`` when unset.
    rae_adapter_init_path: str | None = None
    # Inner-loop execution: prompts per reward update, a separate learning
    # rate for the loop gates (the LoRA/AdaLN rate is search.learning_rate),
    # and activation checkpointing of every block call in the differentiable
    # trajectory (24 calls x 32 blocks x loops does not fit otherwise).
    rae_adapt_batch_size: int = 1
    # Gradient accumulation within one update: the batch is generated and
    # back-propagated in slices of this many prompts before the single AdamW
    # step, so the update is the same and only peak memory changes.  A
    # checkpointed trajectory stores every block call's input, which at the
    # 1600-call cap is ~3.2 GB per image at 224 px.  None: one slice.
    rae_adapt_micro_batch_size: int | None = None
    # Per-genome slicing: cap each slice at this many (images x executed block
    # calls per image), so short genomes batch several prompts and only
    # near-cap genomes fall back to one.  Peak memory is close to linear in
    # that product: on DiT-2.4B at 224 px with NoRA, ~19 GiB resident plus
    # ~4.3-5.7 MiB per image-call (README, "Per-genome micro-batch").  The
    # update is the same as with any other slicing; only the float summation
    # order changes.  Combined with ``rae_adapt_micro_batch_size`` the smaller
    # limit wins.  None: off.
    rae_adapt_micro_batch_call_budget: int | None = None
    rae_gate_lr: float | None = None
    # Inner-loop optimizer.  "adamw" is the historical recipe; "muon" runs
    # torch.optim.Muon (RMS-matched to AdamW) on the 2-D adapter factors and
    # keeps AdamW for gates and any other tensor.
    rae_inner_optimizer: str = "adamw"
    # Carry the inner optimizer's slots (AdamW moments and step, Muon momentum)
    # from parent to child.  False is the historical behaviour: a fresh
    # optimizer every round, so each 4-update round starts with cold,
    # sign-like Adam steps.  Slots are matched by parameter name, so adapter
    # factors always carry and a loop gate carries only while its loop exists.
    rae_carry_optimizer_state: bool = False
    # EDM2 power-function EMA tracks (Karras et al. 2024) of the learned state,
    # one per relative width, updated after every inner update over the whole
    # lineage and snapshotted once per round, so any other sigma_rel can be
    # reconstructed post hoc from a lineage's snapshots.  () disables them.
    rae_ema_sigma_rels: tuple[float, ...] = ()
    # Resident workers per listed device.  Each worker generates and then scores
    # (HPSv3 in its own process) strictly in sequence, so on a 96 GB card two
    # workers keep the GPU busy through the other's scoring.  Every job still runs
    # whole on one worker, so results are unchanged; latency-only, and therefore
    # excluded from the resume fingerprint (``run_search.config_fingerprint``).
    workers_per_device: int = 1
    rae_adapt_grad_checkpoint: bool = True
    # How much of the inner loop to checkpoint when ``rae_adapt_grad_checkpoint``
    # is on.  "always" checkpoints every block call (historical).  "auto"
    # checkpoints only the share of block calls needed for the estimated
    # activations (calls per image x micro-batch x
    # ``rae_adapt_activation_mib_per_call``) to fit in
    # ``rae_adapt_checkpoint_budget_gib``; generators that read
    # ``grad_checkpoint_fraction`` (RAEv2) support it.  Recomputing a block gives
    # the same activations, so the gradients do not change: memory/latency only,
    # and excluded from the resume fingerprint like ``workers_per_device``.
    rae_adapt_checkpoint_policy: str = "always"
    rae_adapt_checkpoint_budget_gib: float | None = None
    rae_adapt_activation_mib_per_call: float | None = None
    # Inner-loop objective.  None: back-propagate the inner reward through the
    # whole sampled trajectory.  A mapping: Efficient Adjoint Matching
    # (``eam.EamObjective`` fields plus ``t_grid_size``) -- no-grad rollouts
    # of the genome's sampler, the reward gradient at the final latent, and a
    # one-call regression at a random time t, run through the loop config of
    # the deployed call whose interval holds t (``eam.call_indices``).
    rae_adapt_eam: dict[str, float] | None = None
    # Shared-backbone search (``SearchConfig.inheritance: shared``) with
    # ``shared.reuse_fitness_latents``: every train-split evaluation also writes
    # its images' final latents (fp16) under this directory and returns the file
    # in ``details["fitness_latents"]``, so the next generation's EAM steps can
    # train on them instead of drawing fresh rollouts.  DiffusionBench RAE only.
    rae_fitness_latent_dir: str | None = None
    # Park Scale-RAE's Qwen backbone (``model.model`` + ``lm_head``) on the
    # host between prompt encodings.  The checkpoint loads in fp32, and the
    # Qwen7B backbone of DiT-9.8B (~30 GB) is idle once prompt conditioning is
    # cached, which leaves no room for the adaptation trajectory on a 96 GB
    # card.  Memory-only, like ``pixelumm_offload_und``: the same arithmetic
    # runs, so ``run_search.config_fingerprint`` excludes it.
    rae_offload_llm: bool = False
    # Loop Guidance (Yan et al., arXiv 2608.29160): on every call whose step genome
    # loops, the velocity is ``v_base + g * (v_loop - v_base)`` from one plain and one
    # looped pass (g = 1 is the plain loop).  None: off.  Changes what is generated,
    # so it is fingerprinted when set.
    rae_loop_guidance: float | None = None
    # Outer sampler and call -> genome-step dispatch (see rae.SAMPLER_SCHEDULES /
    # rae.STEP_DISPATCHES).  None keeps the historical "rebuild" / "sigma_linear"
    # behaviour and fingerprint.
    rae_sampler_schedule: str | None = None
    rae_step_dispatch: str | None = None
    rae_gate_regularizer: float = 1e-4
    # Where content-addressed adapter tensors are written.  Defaults to
    # ``<output_dir>/learned_states``; must be shared by all GPU workers.
    rae_state_dir: str | None = None
    num_blocks: int = DEFAULT_NUM_BLOCKS
    denoising_steps: int = DEFAULT_NUM_STEPS
    reference_steps: tuple[int, ...] = DEFAULT_REFERENCE_STEPS
    height: int = 256
    width: int = 256
    dtype: str = DEFAULT_DTYPE
    device: str = "cpu"
    # ``device`` selects the device for a single evaluator.  ``devices`` is
    # an optional explicit worker list consumed by the process-isolated
    # multi-GPU adapter; keeping it on the immutable evaluation config makes
    # the selection visible in the run manifest and resume fingerprint.
    devices: tuple[str, ...] | None = None
    batch_size: int = DEFAULT_BATCH_SIZE
    images_per_prompt: int = 1
    guidance_scale: float = DEFAULT_GUIDANCE_SCALE
    prompts: str = str(DEFAULT_PROMPTS)
    num_prompts: int = 100
    train_fraction: float = 0.8
    split_seed: int = 0
    # Seed block for the held-out split.  With ``train_fraction: 1.0`` both
    # splits contain every prompt, and this offset is the only thing keeping
    # held-out from re-scoring the exact images train already saw.  It must
    # exceed ``num_prompts * images_per_prompt * seed_step`` so the two blocks
    # cannot overlap.  It changes what is generated, so it is fingerprinted.
    heldout_seed_offset: int = 0
    start_seed: int = 0
    seed_step: int = 1
    scorer: str = DEFAULT_SCORER
    score_batch_size: int = 256
    # ``scorer`` selects the evolutionary outer objective. HPSv3 uses mean mu;
    # PickScore uses mean scaled similarity. Adapter updates retain an
    # ImageReward tensor surrogate. None preserves legacy scorer reuse and resolves to
    # ImageReward-v1.0 when the outer scorer is HPSv3, PickScore, or DynEval.
    inner_scorer: str | None = None
    pickscore_batch_size: int = 32
    hpsv3_batch_size: int = 1
    hpsv3_config_path: str | None = None
    hpsv3_checkpoint_path: str | None = None
    # None follows the evaluator's device, including per-GPU worker placement.
    hpsv3_device: str | None = None
    # Separate interpreter for the released SDK's older Transformers stack.
    hpsv3_python: str | None = None
    # >0: score a crop shifted by 0..S-1 px and shrunk by 0..2S px (per prompt, deterministic) so a 16-px
    # generator patch grid no longer maps onto HPSv3's 14-px patches at 448 px (see hpsv3_reward.py).
    hpsv3_shift_augment: int = 0
    # Official DynEval-4B runner, loaded lazily from a pinned checkout.
    dyneval_code_path: str | None = None
    dyneval_checkpoint_path: str | None = None
    dyneval_device: str | None = None
    dyneval_python: str | None = None
    # GenEval 2 Soft-TIFA judge (Qwen3-VL-8B).  Questions default to the
    # ``prompts`` file, which must then be GenEval 2-format JSONL.
    soft_tifa_data: str | None = None
    soft_tifa_aggregate: str = "am"
    soft_tifa_device: str | None = None
    soft_tifa_python: str | None = None
    soft_tifa_model_path: str | None = None
    # ``scorer: HPSv3+Soft-TIFA`` only: per-image reward is
    # ``HPSv3 + composite_soft_tifa_weight * Soft-TIFA`` (both judges use the
    # hpsv3_* and soft_tifa_* settings above).
    composite_soft_tifa_weight: float | None = None
    # Fixed subset of training records used for every candidate's adaptation.
    rae_adapt_prompt_count: int | None = None
    rae_adapt_prompt_seed: int = 0
    evaluator: str = "dummy"
    save_images: bool = False
    warmup_runs: int = 0
    # How a looped segment's traversals combine; see ``jello.genome.damping``.
    # This changes what every candidate computes, so it is part of the config
    # that the runner fingerprints: a resume cannot silently switch modes.
    loop_damping: str = DEFAULT_LOOP_DAMPING
    # Real PixArt evaluation measures the active transformer graph through
    # calflops by default.  ``False`` is useful for latency-only diagnostics,
    # but the resulting records cannot be used as a TMAC frontier.
    measure_tmacs: bool = True

    def __post_init__(self) -> None:
        if is_dyneval(self.scorer):
            object.__setattr__(self, "scorer", "DynEval-4B")
        if is_soft_tifa(self.scorer):
            object.__setattr__(self, "scorer", "Soft-TIFA")
        if is_hpsv3_soft_tifa(self.scorer):
            object.__setattr__(self, "scorer", "HPSv3+Soft-TIFA")
            weight = self.composite_soft_tifa_weight
            if (
                isinstance(weight, bool) or not isinstance(weight, (int, float))
                or not math.isfinite(float(weight)) or float(weight) <= 0
            ):
                raise ValueError(
                    "scorer HPSv3+Soft-TIFA needs a positive composite_soft_tifa_weight"
                )
        elif self.composite_soft_tifa_weight is not None:
            raise ValueError("composite_soft_tifa_weight applies only to scorer HPSv3+Soft-TIFA")
        if self.soft_tifa_aggregate not in ("am", "gm"):
            raise ValueError("soft_tifa_aggregate must be 'am' or 'gm'")
        if self.rae_adapt_prompt_count is not None and (
            type(self.rae_adapt_prompt_count) is not int or self.rae_adapt_prompt_count < 1
        ):
            raise ValueError("rae_adapt_prompt_count must be a positive integer")
        if type(self.rae_adapt_prompt_seed) is not int:
            raise ValueError("rae_adapt_prompt_seed must be an integer")
        for name in ("dyneval_code_path", "dyneval_checkpoint_path", "dyneval_device", "dyneval_python"):
            value = getattr(self, name)
            if value is not None and not str(value).strip():
                raise ValueError(f"{name} must not be empty when set")
        if is_pickscore(self.scorer):
            object.__setattr__(self, "scorer", "PickScore")
        if (
            isinstance(self.pickscore_batch_size, bool)
            or not isinstance(self.pickscore_batch_size, int)
            or self.pickscore_batch_size < 1
        ):
            raise ValueError("pickscore_batch_size must be a positive integer")
        if is_hpsv3(self.scorer):
            object.__setattr__(self, "scorer", "HPSv3")
        if (
            isinstance(self.hpsv3_batch_size, bool)
            or int(self.hpsv3_batch_size) != self.hpsv3_batch_size
            or self.hpsv3_batch_size < 1
        ):
            raise ValueError("hpsv3_batch_size must be a positive integer")
        if self.inner_scorer is not None and not str(self.inner_scorer).startswith("ImageReward-"):
            raise ValueError("inner_scorer must name an ImageReward model for the differentiable surrogate")
        for name in ("hpsv3_config_path", "hpsv3_checkpoint_path", "hpsv3_device", "hpsv3_python"):
            value = getattr(self, name)
            if value is not None and not str(value).strip():
                raise ValueError(f"{name} must not be empty when set")
        dtype_aliases = {
            "fp16": "float16",
            "fp32": "float32",
            "bf16": "bfloat16",
        }
        normalized_dtype = dtype_aliases.get(str(self.dtype).lower(), str(self.dtype).lower())
        if normalized_dtype not in {"float16", "float32", "bfloat16"}:
            raise ValueError(
                "dtype must be one of float16/fp16, bfloat16/bf16, or float32/fp32"
            )
        object.__setattr__(self, "dtype", normalized_dtype)
        object.__setattr__(
            self, "loop_damping", normalize_loop_damping(self.loop_damping)
        )
        from jello.config import is_auto_devices, visible_cuda_devices

        if is_auto_devices(self.devices):
            # ``devices: auto``: every visible GPU, or the single ``device``
            # evaluator when none is visible (CPU dry runs).
            object.__setattr__(self, "devices", tuple(visible_cuda_devices()) or None)
        if self.devices is not None:
            raw_devices = self.devices
            if isinstance(raw_devices, str):
                normalized_devices = (raw_devices,)
            else:
                normalized_devices = tuple(str(device) for device in raw_devices)
            if not normalized_devices:
                raise ValueError("devices must contain at least one device when provided")
            object.__setattr__(self, "devices", normalized_devices)
        raw_reference_steps = self.reference_steps
        if raw_reference_steps is None:
            normalized_reference_steps = ()
        elif isinstance(raw_reference_steps, bool):
            raise ValueError("reference_steps must contain positive integers")
        elif isinstance(raw_reference_steps, (str, int, float)):
            normalized_reference_steps = (int(raw_reference_steps),)
        else:
            normalized_reference_steps = tuple(int(step) for step in raw_reference_steps)
        object.__setattr__(self, "reference_steps", normalized_reference_steps)
        from jello.genome.topology import canonical_model_id
        if canonical_model_id(self.model_name) in {"minit2i_b16", "minit2i_l16"}:
            from jello.models.minit2i import BLOCK_COUNTS
            if not str(self.minit2i_revision or "").strip():
                raise ValueError("minit2i_revision must not be empty")
            if self.minit2i_attention not in {"upstream", "sdpa"}:
                raise ValueError("minit2i_attention must be 'upstream' or 'sdpa'")
            if self.minit2i_variant not in {"diffusion", "mf"}:
                raise ValueError("minit2i_variant must be 'diffusion' or 'mf'")
            if self.num_blocks != BLOCK_COUNTS[canonical_model_id(self.model_name)]:
                raise ValueError("MiniT2I num_blocks must match its joint-block stack")
            if (self.height, self.width) != (512, 512):
                raise ValueError("released MiniT2I checkpoints require 512x512 images")
            if self.dtype not in {"float32", "bfloat16"}:
                raise ValueError("MiniT2I requires float32 or bfloat16")
            if self.rae_adapter_adaln_offsets:
                raise ValueError("MiniT2I has no AdaLN; use linear adapters")
            if self.rae_loop_guidance not in (None, 1.0):
                raise ValueError("MiniT2I does not support rae_loop_guidance")
        if self.num_blocks < 1 or self.denoising_steps < 1:
            raise ValueError("num_blocks and denoising_steps must be positive")
        if self.rae_inner_optimizer not in INNER_OPTIMIZERS:
            raise ValueError(f"rae_inner_optimizer must be one of {INNER_OPTIMIZERS}")
        if int(self.workers_per_device) < 1:
            raise ValueError("workers_per_device must be >= 1")
        if self.rae_adapt_checkpoint_policy not in ("always", "auto"):
            raise ValueError("rae_adapt_checkpoint_policy must be 'always' or 'auto'")
        if self.rae_adapt_checkpoint_policy == "auto" and (
            self.rae_adapt_checkpoint_budget_gib is None
            or self.rae_adapt_activation_mib_per_call is None
            or float(self.rae_adapt_checkpoint_budget_gib) < 0
            or float(self.rae_adapt_activation_mib_per_call) <= 0
        ):
            raise ValueError(
                "rae_adapt_checkpoint_policy 'auto' needs rae_adapt_checkpoint_budget_gib >= 0 "
                "and rae_adapt_activation_mib_per_call > 0"
            )
        if any(not 0.0 < float(sigma) < 0.28 for sigma in self.rae_ema_sigma_rels):
            raise ValueError("rae_ema_sigma_rels must lie in (0, 0.28)")
        if self.batch_size < 1 or self.images_per_prompt < 1:
            raise ValueError("batch_size and images_per_prompt must be positive")
        if self.rae_max_new_tokens < 1:
            raise ValueError("rae_max_new_tokens must be positive")
        if "{prompt}" not in self.rae_prompt_template:
            raise ValueError(
                "rae_prompt_template must contain '{prompt}'; got "
                f"{self.rae_prompt_template!r}"
            )
        # Catch a typo here rather than many minutes into a GPU run, when the
        # first compile finally raises from inside Inductor.
        valid_compile_modes = {
            "default",
            "reduce-overhead",
            "max-autotune",
            "max-autotune-no-cudagraphs",
        }
        if self.torch_compile_mode not in valid_compile_modes:
            raise ValueError(
                f"torch_compile_mode must be one of {sorted(valid_compile_modes)}, "
                f"got {self.torch_compile_mode!r}"
            )
        if self.matmul_precision not in {"highest", "high", "medium"}:
            raise ValueError(
                "matmul_precision must be one of ['high', 'highest', 'medium'], "
                f"got {self.matmul_precision!r}"
            )
        if self.warmup_runs < 0:
            raise ValueError("warmup_runs must be non-negative")
        if self.rae_adapt_micro_batch_call_budget is not None and int(
            self.rae_adapt_micro_batch_call_budget
        ) < 1:
            raise ValueError("rae_adapt_micro_batch_call_budget must be a positive integer")
        if self.rae_adapt_eam is not None:
            from jello.adapters.eam import eam_settings

            eam_settings(self.rae_adapt_eam)  # raises on unknown keys or c <= 1/2
        # A held-out block that overlaps train silently re-scores images train
        # already saw, which looks like a held-out result but is not one.
        if self.heldout_seed_offset != 0:
            train_span = (
                self.num_prompts * max(1, self.images_per_prompt) * self.seed_step
            )
            if abs(self.heldout_seed_offset) < train_span:
                raise ValueError(
                    "heldout_seed_offset must not overlap the train seed block: "
                    f"need |offset| >= {train_span} for num_prompts="
                    f"{self.num_prompts}, images_per_prompt="
                    f"{self.images_per_prompt}, seed_step={self.seed_step}; "
                    f"got {self.heldout_seed_offset}"
                )
        if not self.reference_steps or any(step < 1 for step in self.reference_steps):
            raise ValueError("reference_steps must contain positive integers")
        if int(self.rae_adapter_rank) > 0 and tuple(
            self.rae_adapter_targets
        ) == DEFAULT_RAE_ADAPTER_TARGETS:
            from jello.genome.topology import canonical_model_id

            if canonical_model_id(self.model_name) == "pixelumm":
                raise ValueError(
                    "rae_adapter_rank > 0 on pixelumm needs explicit "
                    "rae_adapter_targets naming the gen-expert linears of one "
                    "decoder layer (for example self_attn.q_proj_moe_gen, "
                    "mlp_moe_gen.gate_proj); the Scale-RAE defaults do not exist "
                    "in PixelUMM"
                )
        from jello.adapters.lora import NORA_METHODS

        method = str(self.rae_adapter_nora_method).strip().lower()
        if method not in NORA_METHODS:
            raise ValueError(
                f"rae_adapter_nora_method must be one of {NORA_METHODS}, "
                f"got {self.rae_adapter_nora_method!r}"
            )
        object.__setattr__(self, "rae_adapter_nora_method", method)
        if self.hidream_scheduler not in ("unipc", "flow_match"):
            raise ValueError(
                f"hidream_scheduler must be 'unipc' or 'flow_match', got {self.hidream_scheduler!r}"
            )
        for name in ("hidream_timestep_shift", "hidream_noise_scale"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite, got {value!r}")
        shift = float(self.pixelumm_timestep_shift)
        if not math.isfinite(self.diffusionbench_timestep_shift) or self.diffusionbench_timestep_shift <= 0:
            raise ValueError("diffusionbench_timestep_shift must be positive and finite")
        if not math.isfinite(shift) or shift <= 0:
            raise ValueError(
                f"pixelumm_timestep_shift must be positive and finite, got {shift!r}"
            )
        if self.pixelumm_release_config is not None and not str(
            self.pixelumm_release_config
        ).strip():
            raise ValueError("pixelumm_release_config must not be empty when set")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "EvaluationConfig":
        """Build a config from flat or ``model``/``evaluation`` mappings."""

        merged: dict[str, Any] = {}
        for section in ("model", "evaluation"):
            section_value = values.get(section)
            if isinstance(section_value, Mapping):
                merged.update(section_value)
        merged.update(
            {
                key: value
                for key, value in values.items()
                if key not in {"model", "evaluation", "search"}
            }
        )

        aliases = {
            "weights_name": "transformer_weights",
            "model_weights": "transformer_weights",
            "num_inference_steps": "denoising_steps",
            "steps": "denoising_steps",
            "prompt_path": "prompts",
            "prompt_file": "prompts",
            "torch_dtype": "dtype",
            "score_device": "device",
        }
        for old, new in aliases.items():
            if old in merged and new not in merged:
                merged[new] = merged[old]

        allowed = {field_name for field_name in cls.__dataclass_fields__}
        kwargs = {key: value for key, value in merged.items() if key in allowed}
        if "reference_steps" in kwargs:
            raw_reference_steps = kwargs["reference_steps"]
            if raw_reference_steps is None:
                kwargs["reference_steps"] = ()
            elif isinstance(raw_reference_steps, (str, int, float)) and not isinstance(
                raw_reference_steps, bool
            ):
                kwargs["reference_steps"] = (int(raw_reference_steps),)
            else:
                kwargs["reference_steps"] = tuple(int(value) for value in raw_reference_steps)
        if "device" in kwargs:
            kwargs["device"] = str(kwargs["device"])
        if "rae_adapter_targets" in kwargs and kwargs["rae_adapter_targets"] is not None:
            raw_targets = kwargs["rae_adapter_targets"]
            if isinstance(raw_targets, str):
                raw_targets = [part.strip() for part in raw_targets.split(",") if part.strip()]
            kwargs["rae_adapter_targets"] = tuple(str(value) for value in raw_targets)
        if kwargs.get("rae_ema_sigma_rels") is not None:
            raw_sigmas = kwargs["rae_ema_sigma_rels"]
            if isinstance(raw_sigmas, (int, float)):
                raw_sigmas = (raw_sigmas,)
            kwargs["rae_ema_sigma_rels"] = tuple(float(value) for value in raw_sigmas)
        if "devices" in kwargs and kwargs["devices"] is not None:
            raw_devices = kwargs["devices"]
            kwargs["devices"] = (
                (str(raw_devices),)
                if isinstance(raw_devices, str)
                else tuple(str(device) for device in raw_devices)
            )
        # Keep model-specific block defaults discoverable in compact configs.
        # PixArt/Flux retain the historical 28-block default; Scale-RAE's
        # query-conditioned LightningDiT head has 32 blocks.
        if "num_blocks" not in merged:
            try:
                from jello.genome.topology import canonical_model_id

                model_key = canonical_model_id(
                    kwargs.get("model_name", cls.model_name)
                )
                if model_key in {"scale_rae_dit2_4b", "scale_rae_dit9_8b"}:
                    kwargs["num_blocks"] = 32
                elif model_key == "pixelumm":
                    # PixelUMM's 36-layer gen-expert decoder.
                    kwargs["num_blocks"] = 36
                elif model_key == "raev2_siglip2_b":
                    kwargs["num_blocks"] = 30
            except ImportError:  # pragma: no cover - package-local import
                pass
        from jello.genome.topology import canonical_model_id
        model_key = canonical_model_id(kwargs.get("model_name", cls.model_name))
        if model_key in {"minit2i_b16", "minit2i_l16"}:
            from jello.models.minit2i import ADAPTER_TARGETS, BLOCK_COUNTS, HF_REPO
            kwargs["model_name"] = model_key
            for key, value in {
                "num_blocks": BLOCK_COUNTS[model_key],
                "guidance_scale": 2.5 if model_key == "minit2i_b16" else 6.0,
                "denoising_steps": 100, "reference_steps": (25, 50, 100),
                "dtype": "bfloat16", "height": 512, "width": 512,
                "transformer_weights": HF_REPO, "pipeline_weights": HF_REPO,
                "pipeline_name": "minit2i", "rae_adapter_targets": ADAPTER_TARGETS,
                "rae_adapter_adaln_offsets": False,
            }.items():
                kwargs.setdefault(key, value)
        if model_key == "hidream_o1":
            from jello.models.hidream_o1 import DEFAULT_ADAPTER_TARGETS as _HIDREAM_TARGETS

            kwargs["model_name"] = model_key
            for key, value in {
                "num_blocks": 36,
                "guidance_scale": 5.0,
                "dtype": "bfloat16",
                "pipeline_name": "hidream_o1",
                "rae_adapter_targets": _HIDREAM_TARGETS,
                "rae_adapter_adaln_offsets": False,
            }.items():
                kwargs.setdefault(key, value)
        if kwargs.get("model_name") == "raev2_siglip2_b":
            for key, value in {
                "guidance_scale": 1.0, "denoising_steps": 50,
                "dtype": "bfloat16", "height": 256, "width": 256,
                "transformer_weights": "diffusion-bench/diffusion-bench",
                "pipeline_weights": "diffusion-bench/diffusion-bench",
                "pipeline_name": "diffusionbench_rae",
                "rae_adapter_targets": ("attn.q", "attn.k", "attn.v", "attn.proj", "mlp.w1", "mlp.w2", "mlp.w3"),
            }.items():
                kwargs.setdefault(key, value)
        # PixelUMM's wrapper is fixed to CFG 3.5 (``adapters.PIXELUMM_ADAPTER``),
        # so a compact config need not repeat it.  Every other family keeps the
        # explicit-or-class-default behaviour.
        if "guidance_scale" not in kwargs:
            try:
                from jello.genome.topology import canonical_model_id

                if (
                    canonical_model_id(kwargs.get("model_name", cls.model_name))
                    == "pixelumm"
                ):
                    kwargs["guidance_scale"] = 3.5
            except ImportError:  # pragma: no cover - package-local import
                pass
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        output = asdict(self)
        if not str(self.model_name).startswith("minit2i"):
            output.pop("minit2i_revision", None)
            output.pop("minit2i_attention", None)
            output.pop("minit2i_variant", None)
        if self.model_name != "raev2_siglip2_b":
            for key in ("diffusionbench_code_path", "diffusionbench_revision", "diffusionbench_timestep_shift"):
                output.pop(key, None)
        output["reference_steps"] = list(self.reference_steps)
        if self.devices is not None:
            output["devices"] = list(self.devices)
        if output.get("rae_adapter_lora_init") == "gaussian":
            output.pop("rae_adapter_lora_init")
        if not output.get("rae_adapter_nora_rank"):
            output.pop("rae_adapter_nora_rank", None)
        if not output.get("rae_adapter_init_path"):
            output.pop("rae_adapter_init_path", None)
        if output.get("rae_adapt_micro_batch_size") is None:
            output.pop("rae_adapt_micro_batch_size", None)
        if output.get("rae_adapt_micro_batch_call_budget") is None:
            output.pop("rae_adapt_micro_batch_call_budget", None)
        if output.get("rae_adapt_eam") is None:
            output.pop("rae_adapt_eam", None)
        if not output.get("rae_fitness_latent_dir"):
            output.pop("rae_fitness_latent_dir", None)
        if not output.get("rae_offload_llm"):
            output.pop("rae_offload_llm", None)
        if output.get("rae_adapt_checkpoint_policy") == "always":
            output.pop("rae_adapt_checkpoint_policy", None)
        for name in ("rae_adapt_checkpoint_budget_gib", "rae_adapt_activation_mib_per_call"):
            if output.get(name) is None:
                output.pop(name, None)
        if output.get("rae_loop_guidance") is None:
            output.pop("rae_loop_guidance", None)
        for name in ("rae_sampler_schedule", "rae_step_dispatch"):
            if output.get(name) is None:
                output.pop(name, None)
        for name, default in {**_PIXELUMM_FIELD_DEFAULTS, **_HIDREAM_FIELD_DEFAULTS}.items():
            if output.get(name) == default:
                output.pop(name, None)
        for name, default in _REWARD_FIELD_DEFAULTS.items():
            if output.get(name) == default:
                output.pop(name, None)
        return output

    @property
    def resolved_inner_scorer(self) -> str:
        return self.inner_scorer or (
            DEFAULT_SCORER
            if is_hpsv3(self.scorer) or is_pickscore(self.scorer) or is_dyneval(self.scorer)
            or is_soft_tifa(self.scorer) or is_hpsv3_soft_tifa(self.scorer)
            else self.scorer
        )


@dataclass(frozen=True)
class EvaluationContext:
    """Search-time evaluation request.

    ``compute_cap`` is an optional proxy budget in block calls.  A search can
    use it to compare a 20-step loop against a 50-step no-loop baseline while
    keeping the distinction between measured latency and estimated compute.
    """

    denoising_steps: int = DEFAULT_NUM_STEPS
    split: str = "train"
    baseline_steps: tuple[int, ...] = DEFAULT_REFERENCE_STEPS
    compute_cap: float | None = None
    # Shifts every generated row's seed.  With ``train_fraction: 1.0`` the two
    # splits hold the *same* prompts, so this is what makes the held-out split
    # an independent sample rather than a byte-identical rerun of train.
    seed_offset: int = 0

    def to_dict(self) -> dict[str, Any]:
        output = asdict(self)
        output["baseline_steps"] = list(self.baseline_steps)
        return output


@dataclass(frozen=True)
class BlockCallMetrics:
    """Estimated transformer traversal cost for one candidate request."""

    num_blocks: int
    denoising_steps: int
    block_calls_per_step: int
    total_block_calls: int
    equivalent_no_loop_steps: float
    extra_block_calls: int
    compute_kind: str = "estimated_block_traversals"
    # Measured transformer cost for one generated image.  ``None`` means no
    # model-backed MAC measurement was available; callers must not substitute
    # ``total_block_calls`` and label it as TMACs.
    transformer_tmacs_per_image: float | None = None
    tmacs_source: str = ACCOUNTING_UNAVAILABLE
    tmacs_scope: str = "unavailable"
    tmacs_accounting_version: str | None = None
    cfg_rows_per_image: int | None = None
    tmacs_details: dict[str, Any] = field(default_factory=dict)
    # Exact C(g) = C_base(K) + C_loops(L) decomposition.  ``None`` means no
    # identity-schedule baseline step was measured for this candidate; a
    # consumer must not read that as "no loop cost".
    num_steps: int | None = None
    base_tmacs_per_image: float | None = None
    loop_tmacs_per_image: float | None = None
    total_tmacs_per_image_decomposed: float | None = None
    decomposition_source: str = ACCOUNTING_UNAVAILABLE

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        # Short aliases the frontier/report code and the paper tables use.
        value["K"] = self.num_steps if self.num_steps is not None else self.denoising_steps
        value["base_tmacs"] = self.base_tmacs_per_image
        value["loop_tmacs"] = self.loop_tmacs_per_image
        value["total_tmacs"] = (
            self.total_tmacs_per_image_decomposed
            if self.total_tmacs_per_image_decomposed is not None
            else self.transformer_tmacs_per_image
        )
        return value

    @property
    def tmacs_per_image(self) -> float | None:
        """Compatibility alias for the measured transformer TMAC objective."""

        return self.transformer_tmacs_per_image


@dataclass
class EvaluationResult:
    """A candidate score plus explicit evidence/provenance metadata."""

    genome_id: str
    split: str
    denoising_steps: int
    reward: float | None
    reward_name: str
    reward_valid: bool
    synthetic: bool
    metrics: BlockCallMetrics
    num_prompts: int = 0
    num_images: int = 0
    latency_s_per_image: float | None = None
    latency_kind: str = "unmeasured"
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def quality(self) -> float | None:
        """Compatibility alias used by older search/reporting code."""

        return self.reward

    @property
    def score(self) -> float | None:
        return self.reward

    @property
    def compute_proxy(self) -> float:
        return float(self.metrics.total_block_calls)

    @property
    def compute(self) -> float:
        # Preserve the model-free block-call objective for DummyEvaluator, but
        # expose measured TMACs to NSGA-II when a real PixArt trace is present.
        if self.metrics.transformer_tmacs_per_image is not None:
            return float(self.metrics.transformer_tmacs_per_image)
        return self.compute_proxy

    def to_dict(self) -> dict[str, Any]:
        output = asdict(self)
        output["metrics"] = self.metrics.to_dict()
        output["compute_proxy"] = self.compute_proxy
        output["evidence_status"] = (
            "synthetic_proxy" if self.synthetic
            else "measured_dyneval" if is_dyneval(self.reward_name)
            else "measured_soft_tifa" if is_soft_tifa(self.reward_name)
            else "measured_hpsv3_soft_tifa" if is_hpsv3_soft_tifa(self.reward_name)
            else "measured_image_reward"
        )
        return output


class Evaluator(Protocol):
    def evaluate(self, genome: Any, context: Any) -> EvaluationResult:
        ...

    def evaluate_many(
        self, genomes: Sequence[Any], context: Any
    ) -> Sequence[EvaluationResult]:
        ...


def _read_prompt_values(path: Path) -> tuple[list[str], bytes]:
    raw = path.read_bytes()
    suffix = path.suffix.lower()
    if suffix in {".json", ".jsonl"}:
        if suffix == ".jsonl":
            values = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        else:
            values = json.loads(raw.decode("utf-8"))
        if isinstance(values, Mapping):
            # Common prompt JSON forms are either an object of IDs to captions
            # or an object with a top-level ``prompts`` list.
            values = values.get("prompts", list(values.values()))
        if not isinstance(values, list):
            raise ValueError(f"Expected a list of prompts in {path}")
        prompts: list[str] = []
        for value in values:
            if isinstance(value, str):
                prompt = value
            elif isinstance(value, Mapping):
                prompt = value.get("prompt", value.get("caption", value.get("text", "")))
            else:
                prompt = str(value)
            if str(prompt).strip():
                prompts.append(str(prompt).strip())
        return prompts, raw

    prompts = [line.strip() for line in raw.decode("utf-8").splitlines() if line.strip()]
    return prompts, raw


def build_prompt_split(
    path: str | Path = DEFAULT_PROMPTS,
    *,
    train_fraction: float = 0.8,
    num_prompts: int = 100,
    split_seed: int = 0,
    start_seed: int = 0,
    seed_step: int = 1,
) -> PromptSplit:
    """Read prompts and return a deterministic paired 80/20-style split.

    The default rule preserves source order: the first 80% are calibration
    prompts and the remaining 20% are held out.  ``split_seed`` is recorded in
    the manifest and is reserved for future stratified splitting; keeping the
    ordering stable makes prompt/seed provenance easy to inspect today.
    """

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    prompts, raw = _read_prompt_values(path)
    if num_prompts > 0:
        prompts = prompts[: int(num_prompts)]
    if not prompts:
        raise ValueError(f"No prompts found in {path}")
    if not 0.0 < float(train_fraction) <= 1.0:
        raise ValueError("train_fraction must be in (0, 1]")

    source_hash = hashlib.sha256(raw).hexdigest()
    if float(train_fraction) >= 1.0:
        train_records = tuple(
            PromptRecord(
                index=i,
                prompt=prompt,
                seed=int(start_seed) + i * int(seed_step),
                split="train",
            )
            for i, prompt in enumerate(prompts)
        )
        heldout_records = tuple(
            PromptRecord(
                index=i,
                prompt=prompt,
                seed=int(start_seed) + i * int(seed_step),
                split="heldout",
            )
            for i, prompt in enumerate(prompts)
        )
        return PromptSplit(
            train=train_records,
            heldout=heldout_records,
            source=str(path),
            source_sha256=source_hash,
            split_rule=f"all_{len(prompts)}_shared_train_heldout",
            seed=int(split_seed),
            start_seed=int(start_seed),
            seed_step=int(seed_step),
        )

    n_train = int(math.floor(len(prompts) * float(train_fraction)))
    if len(prompts) > 1:
        n_train = min(max(n_train, 1), len(prompts) - 1)
    else:
        n_train = 1

    records = [
        PromptRecord(index=i, prompt=prompt, seed=int(start_seed) + i * int(seed_step), split="train" if i < n_train else "heldout")
        for i, prompt in enumerate(prompts)
    ]
    return PromptSplit(
        train=tuple(records[:n_train]),
        heldout=tuple(records[n_train:]),
        source=str(path),
        source_sha256=source_hash,
        split_rule=f"source_order_first_{n_train}_of_{len(records)}_train",
        seed=int(split_seed),
        start_seed=int(start_seed),
        seed_step=int(seed_step),
    )


def adaptation_prompt_indices(records: Sequence[PromptRecord], config: EvaluationConfig) -> list[int]:
    """Stable subset positions; never draw from the held-out split."""
    import random

    count = config.rae_adapt_prompt_count
    if count is None:
        return list(range(len(records)))
    if any(record.split != "train" for record in records):
        raise ValueError("adaptation prompt subset must contain only train records")
    if count > len(records):
        raise ValueError(f"rae_adapt_prompt_count={count} exceeds {len(records)} train records")
    return sorted(random.Random(config.rae_adapt_prompt_seed).sample(range(len(records)), count))


def _context_value(context: Any, name: str, default: Any) -> Any:
    if isinstance(context, Mapping):
        return context.get(name, default)
    return getattr(context, name, default)


def _context_prompt_subset(context: Any) -> tuple[int, ...] | None:
    """Train-prompt positions a fitness evaluation scores (``SearchConfig.
    fitness_prompt_subset``), or ``None`` for every prompt of the split."""

    metadata = _context_value(context, "metadata", None)
    raw = metadata.get("prompt_subset") if isinstance(metadata, Mapping) else None
    return None if raw is None else tuple(int(index) for index in raw)


def _subset_prompts(
    embeddings: Any,
    records: Sequence[PromptRecord],
    subset: Sequence[int],
    context: Any,
) -> tuple[Any, tuple[PromptRecord, ...]]:
    """The cached embeddings and records of the prompts at ``subset`` positions.

    Per-image seeds stay keyed by ``record.index``, so a prompt keeps the seeds it
    has in a full evaluation.  Embeddings are sliced row-wise: a mapping of
    per-prompt sequences / indexable batches (the RAEv2 layout), or one such batch.
    """

    metadata = _context_value(context, "metadata", None) or {}
    pool = metadata.get("prompt_pool") if isinstance(metadata, Mapping) else None
    if pool is not None and int(pool) != len(records):
        raise ValueError(
            f"prompt_subset was drawn from {pool} prompts but the split has {len(records)}"
        )
    rows = list(subset)
    if not rows or rows != sorted(set(rows)) or rows[-1] >= len(records) or rows[0] < 0:
        raise ValueError(f"invalid prompt_subset {rows} for {len(records)} prompts")

    def take(value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            return type(value)(value[row] for row in rows)
        if hasattr(value, "__getitem__") and hasattr(value, "__len__") and len(value) == len(records):
            return value[rows]
        raise TypeError(
            f"prompt_subset cannot slice embeddings of type {type(value).__name__}"
        )

    if isinstance(embeddings, Mapping):
        sliced = {key: take(value) for key, value in embeddings.items()}
    else:
        sliced = take(embeddings)
    return sliced, tuple(records[row] for row in rows)


def resolve_denoising_steps(genome: Any, context: Any, default: Any) -> int:
    """Resolve K for one candidate: the genome wins, then context, then config.

    With ``SearchConfig.evolve_num_steps`` on, ``config.denoising_steps`` is
    only a seed and the authoritative K is ``genome.num_steps``.  A static
    :class:`~jello.genome.representation.LoopGenome` has no K of its
    own, so legacy runs keep reading the context/config value exactly as
    before.
    """

    from jello.models.families import genome_num_steps

    steps = genome_num_steps(genome)
    if steps is None:
        steps = int(_context_value(context, "denoising_steps", default))
    if steps <= 0:
        raise ValueError(f"denoising steps must be positive, got {steps}")
    return int(steps)


def loop_operations_by_timestep(
    genome: Any, num_steps: int
) -> list[dict[str, Any]]:
    """Break a candidate's loop operations out per denoising timestep.

    A variable-K frontier record has to say *where* the extra traversals were
    spent, not merely how many there were: two candidates with the same loop
    count and different K are different experiments.  The output is plain
    JSON types so it can be written straight into a run manifest.
    """

    steps = int(num_steps)
    if steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    rows: list[dict[str, Any]] = []
    genome_at = getattr(genome, "genome_at", None)
    for step in range(steps):
        per_step = genome
        if callable(genome_at):
            try:
                per_step = genome_at(step)
            except (IndexError, TypeError, ValueError):
                per_step = genome
        loops = []
        for loop in getattr(per_step, "loops", ()) or ():
            loops.append(
                {
                    "start": int(getattr(loop, "start", getattr(loop, "a", 0))),
                    "end": int(getattr(loop, "end", getattr(loop, "b", 0))),
                    "extra_repeats": int(
                        getattr(loop, "extra_repeats", getattr(loop, "repeats", 0))
                    ),
                }
            )
        calls = getattr(per_step, "num_block_calls", None)
        rows.append(
            {
                "step": step,
                "num_loops": len(loops),
                "loops": loops,
                "block_calls": (
                    int(calls) if isinstance(calls, (int, float)) and not isinstance(calls, bool) else None
                ),
            }
        )
    return rows


def total_loop_count(genome: Any, num_steps: int) -> int:
    """Total loop operations across all timesteps of one candidate."""

    return sum(row["num_loops"] for row in loop_operations_by_timestep(genome, num_steps))


def _canonical_split(split: Any) -> str:
    value = str(split).lower()
    if value in {"train", "calibration", "search", "fitness", "baseline"}:
        return "train"
    if value in {"heldout", "holdout", "validation", "eval", "test"}:
        return "heldout"
    if value in {"all", "full"}:
        return "all"
    raise ValueError(f"Unknown prompt split {split!r}; use train or heldout.")


def _genome_identity(genome: Any) -> str:
    for attr in ("identity", "canonical_json"):
        value = getattr(genome, attr, None)
        if value is not None:
            try:
                value = value() if callable(value) else value
            except TypeError:
                value = None
            if value is not None:
                return str(value)
    to_dict = getattr(genome, "to_dict", None)
    if callable(to_dict):
        return json.dumps(to_dict(), sort_keys=True, separators=(",", ":"), default=str)
    return repr(genome)


def genome_id(genome: Any) -> str:
    """Return a short stable ID suitable for output filenames."""

    return hashlib.sha256(_genome_identity(genome).encode("utf-8")).hexdigest()[:16]


def _save_fitness_latents(
    root: Path,
    chunks: Sequence[Any],
    prompt_indices: Sequence[int],
    seeds: Sequence[int],
    *,
    identity: str,
) -> dict[str, Any]:
    """Write one evaluation's final latents (``rae_fitness_latent_dir``); return its reference."""

    import os
    import tempfile

    import torch
    from safetensors.torch import save_file

    latents = torch.cat(list(chunks))
    if len(latents) != len(prompt_indices) or len(latents) != len(seeds):
        raise ValueError(
            f"{len(latents)} latents for {len(prompt_indices)} prompt rows and {len(seeds)} seeds"
        )
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:24]}.safetensors"
    handle, temporary = tempfile.mkstemp(prefix=".tmp-", suffix=".safetensors", dir=root)
    os.close(handle)
    try:
        save_file(
            {
                "latents": latents.contiguous(),
                "prompt_index": torch.tensor(list(prompt_indices), dtype=torch.int64),
                "seed": torch.tensor(list(seeds), dtype=torch.int64),
            },
            temporary,
        )
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return {"path": str(path), "rows": len(latents)}


def _state_identity(state: Mapping[str, Any] | None) -> str:
    """Hash a JSON-compatible learned-state tree for result-cache keys."""

    if state is None:
        return ""

    def normalize(value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if hasattr(value, "detach") and callable(value.detach):
            value = value.detach()
            if hasattr(value, "cpu"):
                value = value.cpu()
            if hasattr(value, "tolist"):
                return normalize(value.tolist())
        if isinstance(value, Mapping):
            return {str(key): normalize(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [normalize(item) for item in value]
        return repr(value)

    payload = json.dumps(normalize(state), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


INNER_OPTIMIZERS = ("adamw", "muon")
OPTIMIZER_STATE_SCHEMA = "loop_dit_inner_optimizer/v1"


def _named_learned_parameters(generator: Any, parameters: Sequence[Any]) -> dict[int, str]:
    """``id(parameter) -> stable name`` for the learned state being trained.

    Optimizer slots outlive one round only if they can be found again after
    the child's loop topology is installed, so they are keyed by the same
    names the learned state uses: ``gate:<loop key>`` for loop gates (Scale-RAE
    keeps them on modules, the other families in ``_gates``) and the adapter
    handle's tensor keys for the adapter factors.
    """

    names: dict[int, str] = {}
    gates = getattr(generator, "_gates", None)
    if isinstance(gates, Mapping):
        for key in sorted(gates):
            names.setdefault(id(gates[key]), f"gate:{key}")
    else:
        model = getattr(getattr(getattr(generator, "model", None), "diff_head", None), "model", None)
        for module in () if model is None else model.modules():
            key = getattr(module, "loop_key", None)
            parameter = getattr(module, "loop_strength", None)
            if key is not None and parameter is not None:
                names.setdefault(id(parameter), f"gate:{key}")
    handle = getattr(generator, "_adapter_handle", None)
    if handle is not None:
        for key in sorted(handle.lora):
            names.setdefault(id(handle.lora[key].lora_A), f"{key}:A")
            names.setdefault(id(handle.lora[key].lora_B), f"{key}:B")
        for key in sorted(handle.adaln):
            names.setdefault(id(handle.adaln[key].offset), str(key))
    wanted = {id(parameter) for parameter in parameters}
    return {pid: name for pid, name in names.items() if pid in wanted}


def _build_inner_optimizers(groups: Sequence[Mapping[str, Any]], kind: str) -> list[Any]:
    import torch

    if kind == "adamw":
        return [torch.optim.AdamW([dict(group) for group in groups])]
    matrices: list[dict[str, Any]] = []
    others: list[dict[str, Any]] = []
    for group in groups:
        two_d = [parameter for parameter in group["params"] if parameter.ndim == 2]
        rest = [parameter for parameter in group["params"] if parameter.ndim != 2]
        if two_d:
            matrices.append({**group, "params": two_d})
        if rest:
            others.append({**group, "params": rest})
    optimizers: list[Any] = []
    if matrices:
        optimizers.append(torch.optim.Muon(matrices, adjust_lr_fn="match_rms_adamw"))
    if others:
        optimizers.append(torch.optim.AdamW(others))
    return optimizers


def _load_optimizer_slots(
    optimizers: Sequence[Any],
    names: Mapping[int, str],
    saved: Mapping[str, Any] | None,
    kind: str,
) -> tuple[int, int]:
    """Install a parent's slots by parameter name; return ``(carried, fresh)``."""

    import torch

    from jello.adapters import lora
    params = [parameter for optimizer in optimizers for group in optimizer.param_groups for parameter in group["params"]]
    if not saved or saved.get("optimizer") != kind or not saved.get("optimizer_ref"):
        return 0, len(params)
    tensors = lora.load_state_file(saved["optimizer_ref"])
    carried = 0
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                prefix = f"{names.get(id(parameter))}|"
                slot = {
                    key[len(prefix):]: value
                    for key, value in tensors.items()
                    if key.startswith(prefix)
                }
                moments = {key: value for key, value in slot.items() if key != "step"}
                if not slot or any(tuple(value.shape) != tuple(parameter.shape) for value in moments.values()):
                    continue
                state = {
                    key: value.to(parameter.device, parameter.dtype)
                    for key, value in moments.items()
                }
                if "step" in slot:
                    state["step"] = torch.tensor(float(slot["step"]), dtype=torch.float32)
                optimizer.state[parameter] = state
                carried += 1
    return carried, len(params) - carried


def _save_optimizer_slots(
    optimizers: Sequence[Any],
    names: Mapping[int, str],
    state_dir: Path,
    kind: str,
) -> dict[str, Any]:
    import torch

    from jello.adapters import lora
    tensors: dict[str, Any] = {}
    for optimizer in optimizers:
        for parameter, slot in optimizer.state.items():
            name = names.get(id(parameter))
            if name is None:
                continue
            for key, value in slot.items():
                if torch.is_tensor(value):
                    tensors[f"{name}|{key}"] = value.detach().to("cpu", torch.float32).reshape(
                        () if key == "step" else value.shape
                    )
    path, sha = lora.save_state_file(tensors, state_dir)
    return {
        "schema": OPTIMIZER_STATE_SCHEMA,
        "optimizer": kind,
        "optimizer_ref": path,
        "optimizer_sha256": sha,
    }


def power_ema_gamma(sigma_rel: float) -> float:
    """EDM2's exponent ``gamma`` for a power-function EMA of width ``sigma_rel``."""

    import numpy as np

    t = float(sigma_rel) ** -2
    return float(np.roots([1.0, 7.0, 16.0 - t, 12.0 - t]).real.max())


class _LineageEma:
    """Power-function EMA tracks of named parameters across a whole lineage.

    ``updates`` is the lineage's cumulative inner-update count, inherited from
    the parent, so a child continues its parent's averages exactly as one
    uninterrupted training run would: after update ``t`` each track is
    ``beta * track + (1 - beta) * theta`` with ``beta = (1 - 1/t)**(gamma + 1)``.
    A parameter with no inherited track (a new loop gate, the first round)
    starts its track at its current value.
    """

    def __init__(
        self,
        sigma_rels: Sequence[float],
        named: Mapping[str, Any],
        saved: Mapping[str, Any] | None,
        updates: int,
    ) -> None:
        import torch

        from jello.adapters import lora
        self.sigma_rels = tuple(float(sigma) for sigma in sigma_rels)
        self.gammas = {sigma: power_ema_gamma(sigma) for sigma in self.sigma_rels}
        self.named = dict(named)
        self.updates = int(updates)
        inherited = (
            lora.load_state_file(saved["ema_ref"])
            if saved and saved.get("ema_ref")
            else {}
        )
        self.tracks: dict[float, dict[str, Any]] = {}
        for sigma in self.sigma_rels:
            track: dict[str, Any] = {}
            for name, parameter in self.named.items():
                value = inherited.get(f"{sigma:g}|{name}")
                if value is None or tuple(value.shape) != tuple(parameter.shape):
                    value = parameter.detach()
                track[name] = value.to(parameter.device, torch.float32).clone()
            self.tracks[sigma] = track

    def update(self) -> None:
        self.updates += 1
        for sigma, track in self.tracks.items():
            beta = (1.0 - 1.0 / self.updates) ** (self.gammas[sigma] + 1.0)
            for name, parameter in self.named.items():
                track[name].mul_(beta).add_(parameter.detach().float(), alpha=1.0 - beta)

    def save(self, state_dir: Path) -> tuple[str, str]:
        from jello.adapters import lora
        tensors = {
            f"{sigma:g}|{name}": value.detach().cpu()
            for sigma, track in self.tracks.items()
            for name, value in track.items()
        }
        return lora.save_state_file(tensors, state_dir)


def plan_grad_checkpoint(config: Any, calls_per_image: int, micro_batch: int) -> dict[str, Any]:
    """Share of inner-loop block calls to checkpoint (``rae_adapt_checkpoint_policy``).

    "auto" estimates the activations of one micro-batch's trajectory as
    calls/image x images x MiB/call and, if that exceeds the budget,
    checkpoints the smallest multiple of 1/8 of the block calls that brings
    the stored activations under it (a checkpointed call keeps only its
    input, which is treated as free).
    """

    enabled = bool(getattr(config, "rae_adapt_grad_checkpoint", True))
    policy = str(getattr(config, "rae_adapt_checkpoint_policy", "always") or "always")
    if not enabled:
        return {"policy": policy, "fraction": 0.0}
    if policy != "auto":
        return {"policy": policy, "fraction": 1.0}
    per_call = float(config.rae_adapt_activation_mib_per_call) / 1024.0
    need = float(calls_per_image) * float(micro_batch) * per_call
    budget = float(config.rae_adapt_checkpoint_budget_gib)
    fraction = 0.0 if need <= budget else min(1.0, math.ceil(8.0 * (need - budget) / need) / 8.0)
    return {
        "policy": policy,
        "fraction": fraction,
        "estimated_activation_gib": need,
        "budget_gib": budget,
    }


def _differentiable_image_reward(
    scorer: Any,
    images: Any,
    prompts: Sequence[str],
) -> Any:
    """Evaluate ImageReward's tensor path while retaining image gradients.

    The configured outer scorer supplies the selection metric.  This helper
    is the bounded ImageReward inner-loop surrogate: resize
    and normalize with tensor operations, then call the frozen BLIP reward
    head.  It intentionally imports torchvision only when a RAE adaptation is
    requested.
    """

    import torch
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as TF

    if not torch.is_tensor(images) or images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("differentiable ImageReward expects BCHW RGB images")
    if len(prompts) != int(images.shape[0]):
        raise ValueError("one prompt is required for every differentiable image")
    raw = getattr(scorer, "model", scorer)
    values = images.float()
    # Keep the scorer's canonical 224px crop; on deterministic CUDA runs the
    # CPU interpolation path avoids the known nondeterministic bicubic
    # backward while preserving gradients through the device copy.
    if values.is_cuda and torch.are_deterministic_algorithms_enabled():
        values = values.cpu()
    values = TF.center_crop(
        TF.resize(values, 224, InterpolationMode.BICUBIC, antialias=True),
        [224, 224],
    ).to(images.device)
    values = TF.normalize(
        values,
        (0.48145466, 0.4578275, 0.40821073),
        (0.26862954, 0.26130258, 0.27577711),
    )
    blip = getattr(raw, "blip", None)
    if blip is None:
        raise TypeError("ImageReward scorer does not expose a BLIP encoder")
    tokens = blip.tokenizer(
        list(prompts),
        padding="max_length",
        truncation=True,
        max_length=35,
        return_tensors="pt",
    ).to(values.device)
    if callable(getattr(raw, "score_gard", None)):
        scores = raw.score_gard(
            tokens.input_ids,
            tokens.attention_mask,
            values,
        ).flatten()
    else:
        image_embeds = blip.visual_encoder(values)
        image_atts = torch.ones(
            image_embeds.size()[:-1], dtype=torch.long, device=values.device
        )
        text_output = blip.text_encoder(
            tokens.input_ids,
            attention_mask=tokens.attention_mask,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        txt_features = text_output.last_hidden_state[:, 0, :].float()
        scores = raw.mlp(txt_features)
        scores = (scores - raw.mean) / raw.std
        scores = scores.squeeze(-1)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("non-finite differentiable ImageReward")
    return scores


def _freeze_module(value: Any) -> Any:
    """Freeze/eval a model while leaving gradients through its inputs on."""

    if hasattr(value, "requires_grad_") and callable(value.requires_grad_):
        value.requires_grad_(False)
    if hasattr(value, "eval") and callable(value.eval):
        value.eval()
    return value


def _integer_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return None


def _per_step_block_calls(genome: Any, num_blocks: int) -> int | float:
    """Read the representation's per-step cost without coupling to internals."""

    # Time-specific genomes expose one exact cost for every denoising step.
    # Metrics retain the historical scalar field by reporting the arithmetic
    # mean; ``total_block_calls`` below is reconstructed from the exact vector.
    values = getattr(genome, "num_block_calls_per_step", None)
    if values is not None and not callable(values):
        try:
            values = tuple(int(item) for item in values)
        except (TypeError, ValueError):
            values = ()
        if values:
            return float(sum(values)) / len(values)

    value = getattr(genome, "num_block_calls", None)
    if callable(value):
        try:
            value = value()
        except TypeError:
            value = None
    parsed = _integer_or_none(value)
    if parsed is not None:
        return parsed

    cost = getattr(genome, "compute_cost", None)
    if callable(cost):
        try:
            value = cost()
        except TypeError:
            value = None
        parsed = _integer_or_none(value)
        if parsed is not None:
            return parsed

    # Compatibility with simple dataclass stubs used by CPU tests.
    loops = getattr(genome, "loops", ()) or ()
    extra = 0
    for loop in loops:
        start = int(getattr(loop, "start", getattr(loop, "a", 0)))
        end = int(getattr(loop, "end", getattr(loop, "b", start + 1)))
        repeats = getattr(loop, "extra_repeats", getattr(loop, "repeats", 1))
        extra += max(0, end - start + 1) * max(0, int(repeats))
    return int(num_blocks) + extra


def compute_block_call_metrics(
    genome: Any,
    *,
    denoising_steps: int,
    num_blocks: int | None = None,
) -> BlockCallMetrics:
    """Compute the explicit traversal proxy used for frontier comparisons.

    A segment ``[a, b]`` with ``r`` additional traversals contributes
    ``r * (b-a+1)`` calls per denoising step.  The proxy is model independent;
    it is not a latency measurement and is labelled accordingly in artifacts.
    """

    blocks = int(num_blocks if num_blocks is not None else getattr(genome, "num_blocks", DEFAULT_NUM_BLOCKS))
    steps = int(denoising_steps)
    if blocks <= 0 or steps <= 0:
        raise ValueError("num_blocks and denoising_steps must be positive")
    calls_per_step = _per_step_block_calls(genome, blocks)
    if calls_per_step < blocks:
        raise ValueError(f"genome cost {calls_per_step} is below dense baseline {blocks}")
    per_step_values = getattr(genome, "num_block_calls_per_step", None)
    if per_step_values is not None and not callable(per_step_values):
        try:
            raw_values = tuple(int(item) for item in per_step_values)
        except (TypeError, ValueError):
            raw_values = ()
    else:
        raw_values = ()
    if raw_values:
        if len(raw_values) < steps:
            raise ValueError(
                f"genome exposes {len(raw_values)} timestep costs, "
                f"but {steps} denoising steps were requested"
            )
        # Time-specific genomes can be compiled for a configured flow-point
        # horizon while an upstream sampler executes only a prefix of those
        # points.  Account the calls that actually run, not the unused tail.
        total = sum(raw_values[:steps])
    else:
        total = int(round(calls_per_step * steps))
    calls_per_step = float(total) / float(steps)
    return BlockCallMetrics(
        num_blocks=blocks,
        denoising_steps=steps,
        block_calls_per_step=calls_per_step,
        total_block_calls=total,
        equivalent_no_loop_steps=float(total) / float(blocks),
        extra_block_calls=(calls_per_step - blocks) * steps,
        num_steps=steps,
    )


class DummyEvaluator:
    """CPU-only evaluator for search/orchestration smoke runs.

    The reward is a deterministic shape/complexity proxy so that GA plumbing
    can be exercised without downloading PixArt or ImageReward.  It is marked
    ``synthetic=True`` and ``reward_valid=False`` in every result; consumers
    must never report it as ImageReward evidence.
    """

    synthetic = True
    reward_name = "synthetic_loop_proxy"

    @property
    def provenance(self) -> dict[str, Any]:
        return {
            "backend": "dummy",
            "synthetic": True,
            "reward_name": self.reward_name,
            "compute_kind": "synthetic_block_traversals",
        }

    def __init__(
        self,
        config: EvaluationConfig | None = None,
        *,
        prompt_split: PromptSplit | None = None,
    ) -> None:
        self.config = config or EvaluationConfig()
        self.prompt_split = prompt_split

    def evaluate(self, genome: Any, context: Any) -> EvaluationResult:
        steps = resolve_denoising_steps(genome, context, self.config.denoising_steps)
        split = _canonical_split(_context_value(context, "split", "train"))
        metrics = compute_block_call_metrics(
            genome, denoising_steps=steps, num_blocks=self.config.num_blocks
        )
        identity = _genome_identity(genome)
        digest = hashlib.sha256(f"{identity}|{split}|{steps}".encode()).digest()
        jitter = (int.from_bytes(digest[:4], "big") / 2**32 - 0.5) * 0.004
        extra_ratio = metrics.block_calls_per_step / self.config.num_blocks - 1.0
        # This monotone term lets a smoke search explore the frontier while
        # retaining a small deterministic tie-breaker.  It is deliberately
        # not calibrated to ImageReward's numeric range.
        reward = 0.80 + 0.045 * min(extra_ratio, 3.0) + jitter
        if split.lower() in {"heldout", "holdout", "test", "validation"}:
            reward -= 0.002
        records = self.prompt_split.records(split) if self.prompt_split else ()
        return EvaluationResult(
            genome_id=genome_id(genome),
            split=split,
            denoising_steps=steps,
            reward=float(reward),
            reward_name=self.reward_name,
            reward_valid=False,
            synthetic=True,
            metrics=metrics,
            num_prompts=len(records),
            num_images=len(records) * self.config.images_per_prompt,
            details={
                "synthetic_reason": "CPU smoke placeholder; no model weights or scorer loaded",
                "model_name": self.config.model_name,
                "K": steps,
                "num_steps": steps,
                "loop_count": total_loop_count(genome, steps),
                "loop_operations_by_timestep": loop_operations_by_timestep(genome, steps),
                "prompt_source_sha256": self.prompt_split.source_sha256 if self.prompt_split else None,
            },
        )

    def evaluate_many(
        self, genomes: Sequence[Any], context: Any
    ) -> tuple[EvaluationResult, ...]:
        """Evaluate in input order without changing the deterministic proxy."""

        return tuple(self.evaluate(genome, context) for genome in genomes)

    def evaluate_reference(
        self, steps: int, split: str = "train", seed_offset: int = 0
    ) -> EvaluationResult:
        from jello.genome.representation import LoopGenome

        # The offset must match the one the candidates use on this split, or a
        # candidate and its own baseline are scored on different seeds and the
        # paired delta is meaningless.
        return self.evaluate(
            LoopGenome(num_blocks=self.config.num_blocks, loops=()),
            EvaluationContext(
                denoising_steps=int(steps),
                split=split,
                seed_offset=int(seed_offset),
            ),
        )


class DiffusionEvaluator:
    """Lazy diffusion-model + configurable outer reward adapter for GPU runs.

    The model family is chosen by ``config.model_name`` through
    :func:`jello.models.families.get_model_adapter`, so this class
    holds only the family-independent protocol: encode the fixed prompt
    splits once, install the candidate's loop schedule, generate paired
    images, score them, and account transformer TMACs.  PixArt-Alpha and
    PixArt-Sigma run through it unchanged, which is what makes a cross-model
    transfer study a config change rather than a code change.
    """

    synthetic = False

    def __init__(
        self,
        config: EvaluationConfig | None = None,
        *,
        prompt_split: PromptSplit | None = None,
        generator: Any | None = None,
        generator_factory: Callable[[EvaluationConfig], Any] | None = None,
        scorer: Any | None = None,
        scorer_factory: Callable[[EvaluationConfig], Any] | None = None,
        inner_scorer: Any | None = None,
        inner_scorer_factory: Callable[[EvaluationConfig], Any] | None = None,
        output_dir: str | Path | None = None,
        tmac_measure_fn: Callable[..., Any] | None = None,
        accounting_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config or EvaluationConfig(evaluator="pixart")
        from jello.models.families import get_model_adapter

        self.adapter = get_model_adapter(self.config.model_name)
        # Per model, not per family: a consistency-distilled sibling shares
        # the family's graph compiler but not its guidance recipe.
        expected_guidance = float(
            self.adapter.guidance_scale_for(self.config.model_name)
        )
        if getattr(self.config, "minit2i_variant", "diffusion") == "mf":
            # The Mean Flow student bakes in its own omega (one forward per step).
            from jello.models.minit2i_mf import GUIDANCE_SCALE as expected_guidance
        if abs(float(self.config.guidance_scale) - expected_guidance) > 1e-9:
            raise ValueError(
                f"the {self.adapter.family!r} generator wrapper is fixed to "
                f"guidance_scale={expected_guidance} for model "
                f"{self.config.model_name!r}; config asked for "
                f"{self.config.guidance_scale}."
            )
        self.prompt_split = prompt_split or build_prompt_split(
            self.config.prompts,
            train_fraction=self.config.train_fraction,
            num_prompts=self.config.num_prompts,
            split_seed=self.config.split_seed,
            start_seed=self.config.start_seed,
            seed_step=self.config.seed_step,
        )
        self.generator = generator
        self.generator_factory = generator_factory
        self.scorer = scorer
        self.scorer_factory = scorer_factory
        self.inner_scorer = inner_scorer
        self.inner_scorer_factory = inner_scorer_factory
        self.output_dir = Path(output_dir) if output_dir is not None else None
        if tmac_measure_fn is not None and accounting_fn is not None:
            raise ValueError("pass at most one of tmac_measure_fn and accounting_fn")
        self._tmac_measure_fn = tmac_measure_fn or accounting_fn
        self._last_tmac_unavailable_reason: str | None = None
        self._embedding_cache: dict[str, Any] = {}
        self._result_cache: dict[tuple[Any, ...], EvaluationResult] = {}
        self._diffusion_ready = False
        self._warmed: set[tuple[str, str, int]] = set()
        # One identity-schedule single-step profile serves every candidate:
        # the plain per-step cost depends on the resolution and CFG width,
        # not on K or on the loop program.  Keyed by those two so a
        # multi-resolution run cannot reuse the wrong baseline.
        self._baseline_step_macs: dict[tuple[int, int, int], float] = {}
        self._baseline_unavailable_reason: str | None = None
        self._rae_mac_profile_data: dict[str, Any] | None = None

    def _capability(self, name: str) -> Any:
        """Read a :class:`~jello.models.families.ModelAdapter` capability.

        Tolerates stub adapters that carry only ``family`` (they inherit the
        capabilities of the registered adapter of that family).
        """

        from jello.models.families import adapter_capability

        return adapter_capability(self.adapter, name)

    def _denoising_calls_for(self, steps: int) -> int:
        """Denoiser calls the sampler makes for ``steps`` configured steps."""

        return int(steps) - 1 if self._capability("dead_last_entry") else int(steps)

    def _family_label(self) -> str:
        family = str(getattr(self.adapter, "family", "model"))
        return {"scale_rae": "Scale-RAE", "pixelumm": "PixelUMM", "hidream_o1": "HiDream-O1"}.get(
            family, family
        )

    def _rae_mac_profile(self) -> dict[str, Any]:
        """Load and validate the one-time Scale-RAE MAC calibration."""

        if self._rae_mac_profile_data is not None:
            return self._rae_mac_profile_data
        raw_path = self.config.rae_mac_profile_path or str(DEFAULT_RAE_MAC_PROFILE)
        path = Path(raw_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        if not path.is_file():
            raise FileNotFoundError(f"Scale-RAE MAC profile not found: {path}")
        data = json.loads(path.read_text())
        expected = {
            "model": str(self.config.transformer_weights),
            "num_blocks": int(self.config.num_blocks),
            "guidance_scale": float(self.config.guidance_scale),
            "cfg_rows_per_image": 1,
        }
        for key, value in expected.items():
            if data.get(key) != value:
                raise ValueError(
                    f"Scale-RAE MAC profile {key}={data.get(key)!r}, expected {value!r}"
                )
        if list(data.get("resolution", ())) != [
            int(self.config.height),
            int(self.config.width),
        ]:
            raise ValueError(
                "Scale-RAE MAC profile resolution does not match the run: "
                f"{data.get('resolution')!r} vs "
                f"{[self.config.height, self.config.width]!r}"
            )
        for key in ("block_macs_total", "fixed_macs_per_call"):
            value = float(data.get(key, 0.0))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Scale-RAE MAC profile has invalid {key}={value!r}")
        self._rae_mac_profile_data = data
        return data

    @property
    def provenance(self) -> dict[str, Any]:
        """Describe the scoring and compute evidence produced by this adapter."""

        tmac_mode = self._capability("tmac_mode")
        reward_backend = (
            "dyneval" if is_dyneval(self.config.scorer)
            else "soft_tifa" if is_soft_tifa(self.config.scorer)
            else "hpsv3_soft_tifa" if is_hpsv3_soft_tifa(self.config.scorer)
            else "pickscore" if is_pickscore(self.config.scorer)
            else "hpsv3" if is_hpsv3(self.config.scorer) else "image_reward"
        )
        scorer_scope = (
            "dyneval_scorer" if is_dyneval(self.config.scorer)
            else "soft_tifa_scorer" if is_soft_tifa(self.config.scorer)
            else "hpsv3_and_soft_tifa_scorers" if is_hpsv3_soft_tifa(self.config.scorer)
            else "pickscore_scorer" if is_pickscore(self.config.scorer)
            else "hpsv3_scorer" if is_hpsv3(self.config.scorer) else "imagereward_scorer"
        )
        reward_provenance = {}
        if is_pickscore(self.config.scorer):
            reward_provenance = {
                "outer_objective": "pickscore_mean",
                "inner_scorer": self.config.resolved_inner_scorer,
                "reward_model": "yuvalkirstain/PickScore_v1",
                "reward_processor": "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
                "reward_paper": "https://arxiv.org/abs/2305.01569",
                "reward_runtime": "in_process",
                "reward_device": self.config.device,
            }
        if is_hpsv3(self.config.scorer):
            reward_provenance = {
                "outer_objective": "hpsv3_mean_mu",
                "inner_scorer": self.config.resolved_inner_scorer,
                "reward_model": "MizzenAI/HPSv3",
                "reward_paper": "https://arxiv.org/abs/2508.03789",
                "reward_runtime": "subprocess" if self.config.hpsv3_python else "in_process",
                "reward_device": self.config.hpsv3_device or self.config.device,
            }
            if self.config.hpsv3_shift_augment:
                reward_provenance["reward_shift_augment_px"] = int(self.config.hpsv3_shift_augment)
        if is_dyneval(self.config.scorer):
            from jello.rewards.dyneval_reward import SOURCE_SHA256, UPSTREAM_REVISION

            reward_provenance = {
                "outer_objective": "dyneval_mean",
                "inner_scorer": self.config.resolved_inner_scorer,
                "reward_model": self.config.dyneval_checkpoint_path or "vcl-iisc/DynEval-Evaluator/DynEval-4B",
                "reward_paper": "https://arxiv.org/abs/2607.11199v1",
                "reward_code_revision": UPSTREAM_REVISION,
                "reward_code_sha256": SOURCE_SHA256,
                "reward_normalization": "(0.5 * mean(T2IA) + 0.5 * mean(IQA) - 1) / 4",
                "reward_runtime": "subprocess" if self.config.dyneval_python else "in_process",
                "reward_device": self.config.dyneval_device or self.config.device,
            }
        if is_soft_tifa(self.config.scorer):
            from jello.rewards.soft_tifa_reward import provenance as soft_tifa_provenance

            reward_provenance = soft_tifa_provenance(
                self.config, self.config.soft_tifa_data or self.config.prompts
            )
        if is_hpsv3_soft_tifa(self.config.scorer):
            from jello.rewards.soft_tifa_reward import provenance as soft_tifa_provenance

            tifa = soft_tifa_provenance(
                self.config, self.config.soft_tifa_data or self.config.prompts
            )
            weight = float(self.config.composite_soft_tifa_weight)  # type: ignore[arg-type]
            reward_provenance = {
                "outer_objective": f"hpsv3_mu_plus_{weight:g}x_soft_tifa_{self.config.soft_tifa_aggregate}_mean",
                "inner_scorer": self.config.resolved_inner_scorer,
                "reward_model": f"MizzenAI/HPSv3 + {tifa['reward_model']}",
                "reward_paper": "https://arxiv.org/abs/2508.03789 + https://arxiv.org/abs/2512.16853",
                "reward_code_revision": tifa["reward_code_revision"],
                "reward_questions": tifa["reward_questions"],
                "reward_questions_sha256": tifa["reward_questions_sha256"],
                "reward_normalization": (
                    f"per-image HPSv3 mu + {weight:g} * Soft-TIFA "
                    f"{self.config.soft_tifa_aggregate.upper()} in [0, 1]"
                ),
                "reward_weight_soft_tifa": weight,
                "reward_runtime": {
                    "hpsv3": "subprocess" if self.config.hpsv3_python else "in_process",
                    "soft_tifa": tifa["reward_runtime"],
                },
                "reward_device": {
                    "hpsv3": self.config.hpsv3_device or self.config.device,
                    "soft_tifa": tifa["reward_device"],
                },
            }
        if tmac_mode == "block_calls":
            # A family with no MAC profile yet: the compute unit is block
            # calls in ONE CFG branch, and TMACs are explicitly unavailable.
            cfg_rows = self._capability("cfg_rows_per_image")
            return {
                "backend": f"{self.adapter.family}_{reward_backend}",
                **reward_provenance,
                "model_name": self.config.model_name,
                "synthetic": False,
                "reward_name": self.config.scorer,
                "compute_kind": "estimated_block_traversals",
                "compute_unit": "block_calls_one_cfg_branch",
                "tmac_accounting": "unavailable",
                "tmac_accounting_version": ACCOUNTING_VERSION,
                "tmac_scope": "decoder_layer_block_calls",
                "tmac_includes_cfg_rows": False,
                "cfg_rows_per_image": cfg_rows,
                "denoising_calls": (
                    "K_minus_1" if self._capability("dead_last_entry") else "K"
                ),
                "tmac_excludes": [
                    "text_encoder",
                    "image_decoder_or_vae",
                    scorer_scope,
                    "scheduler_arithmetic",
                    "uncond_cfg_branch",
                ],
                "compute_note": (
                    "No MAC profile exists for this family yet.  Compute is the "
                    "exact count of decoder-layer calls per image in ONE "
                    "classifier-free-guidance branch (the unconditional branch "
                    "runs the identical looped network); multiply by "
                    "cfg_rows_per_image and a per-block MAC constant to convert."
                ),
            }
        if tmac_mode == "calibrated_profile":
            accounting = (
                "calibrated_analytic_block_traversals"
                if self.config.measure_tmacs
                else "disabled"
            )
            return {
                "backend": f"scale_rae_{reward_backend}",
                **reward_provenance,
                "model_name": self.config.model_name,
                "synthetic": False,
                "reward_name": self.config.scorer,
                "compute_kind": (
                    "calibrated_transformer_tmacs_per_image"
                    if self.config.measure_tmacs
                    else "estimated_block_traversals"
                ),
                "tmac_accounting": accounting,
                "tmac_accounting_version": ACCOUNTING_VERSION,
                "tmac_scope": "lightning_dit_block_calls",
                "tmac_includes_cfg_rows": False,
                "tmac_excludes": [
                    "qwen_text_generation",
                    "rae_decoder",
                    scorer_scope,
                    "rectified_flow_scheduler_arithmetic",
                ],
                "compute_note": (
                    "A one-time eager calflops+analytic-SDPA profile supplies "
                    "per-block and fixed-per-denoiser-call MAC constants; every "
                    "candidate is then accounted from exact block traversals, "
                    "without tracing torch.compile wrappers."
                ),
            }
        accounting = "injected" if self._tmac_measure_fn is not None else "calflops"
        return {
            "backend": f"{self.adapter.family}_{reward_backend}",
            **reward_provenance,
            "model_name": self.config.model_name,
            "synthetic": False,
            "reward_name": self.config.scorer,
            "compute_kind": "transformer_tmacs_per_image",
            "tmac_accounting": accounting,
            "tmac_accounting_version": (
                "injected"
                if self._tmac_measure_fn is not None
                else ACCOUNTING_VERSION
            ),
            "tmac_scope": "transformer_forward_per_image",
            "tmac_includes_cfg_rows": True,
            "tmac_excludes": [
                "text_encoder",
                "vae_encode_or_decode",
                scorer_scope,
                "scheduler_arithmetic",
                "graph_dispatch_and_python_overhead",
            ],
        }

    def _generation_identity(self) -> tuple[Any, ...]:
        """Generator settings a caller may change between ``evaluate`` calls.

        Loop Guidance and the Scale-RAE sampler/dispatch change what is
        generated for the same genome, state, K and seeds, so they key the
        result cache.  A loaded generator's live ``loop_guidance`` wins over
        the config's (callers re-point it per arm without rebuilding).
        """

        guidance = getattr(self.config, "rae_loop_guidance", None)
        live = getattr(self.generator, "loop_guidance", guidance) if self.generator is not None else guidance
        if live is None or (isinstance(live, (int, float)) and not isinstance(live, bool)):
            guidance = live
        return (
            None if guidance is None else float(guidance),
            getattr(self.config, "rae_sampler_schedule", None),
            getattr(self.config, "rae_step_dispatch", None),
        )

    def _load_generator(self) -> Any:
        if self.generator is not None:
            return self.generator
        if self.generator_factory is not None:
            self.generator = self.generator_factory(self.config)
            return self.generator
        if self.config.device.startswith("cuda"):
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("DiffusionEvaluator requested CUDA but CUDA is unavailable")
        elif self.config.device != "mps":
            raise RuntimeError(
                "DiffusionEvaluator loads model weights; use evaluator=dummy for CPU smoke runs"
            )
        self.generator = self.adapter.build_generator(self.config)
        return self.generator

    def _ensure_embeddings(self) -> None:
        """Encode both fixed splits once, then release the text encoder."""

        if self._embedding_cache:
            return
        generator = self._load_generator()
        if getattr(generator, "encoder_pipeline", None) is None and hasattr(
            generator, "create_encoder_pipeline"
        ):
            generator.create_encoder_pipeline()
        for split in ("train", "heldout"):
            records = self.prompt_split.records(split)
            if not records:
                continue
            encoded = generator.encode_prompts(
                [record.prompt for record in records],
                batch_size=self.config.batch_size,
            )
            if isinstance(encoded, Mapping):
                stacked = encoded
            else:
                if not encoded:
                    raise ValueError(f"No encoded prompts for split {split!r}")
                import torch

                stacked = {
                    key: torch.cat([row[key] for row in encoded], dim=0)
                    for key in encoded[0]
                }
            self._embedding_cache[split] = stacked
        if hasattr(generator, "free_encoder_pipeline") and getattr(
            generator, "encoder_pipeline", None
        ) is not None:
            generator.free_encoder_pipeline()

    def _ensure_diffusion(self) -> Any:
        generator = self._load_generator()
        if not self._diffusion_ready:
            if getattr(generator, "diffusion_pipeline", None) is None and hasattr(
                generator, "create_diffusion_pipeline"
            ):
                generator.create_diffusion_pipeline()
            self._diffusion_ready = True
        return generator

    def _load_scorer(self) -> Any:
        if self.scorer is not None:
            _freeze_module(getattr(self.scorer, "model", self.scorer))
            return self.scorer
        if self.scorer_factory is not None:
            self.scorer = self.scorer_factory(self.config)
            _freeze_module(getattr(self.scorer, "model", self.scorer))
            return self.scorer
        if is_dyneval(self.config.scorer):
            from jello.rewards.dyneval_reward import DynEvalScorer, SubprocessDynEval

            settings = {
                "code_path": self.config.dyneval_code_path,
                "checkpoint_path": self.config.dyneval_checkpoint_path,
                "device": self.config.dyneval_device or self.config.device,
            }
            self.scorer = (
                SubprocessDynEval(self.config.dyneval_python, **settings)
                if self.config.dyneval_python else DynEvalScorer(**settings)
            )
            return self.scorer
        if is_hpsv3_soft_tifa(self.config.scorer):
            from jello.rewards.composite_reward import WeightedHPSv3SoftTIFA
            from jello.rewards.hpsv3_reward import BatchedHPSv3, SubprocessHPSv3
            from jello.rewards.soft_tifa_reward import (
                SoftTIFAScorer,
                SubprocessSoftTIFA,
                settings_from_config,
            )

            hps_settings = {
                "device": self.config.hpsv3_device or self.config.device,
                "batch_size": self.config.hpsv3_batch_size,
                "config_path": self.config.hpsv3_config_path,
                "checkpoint_path": self.config.hpsv3_checkpoint_path,
                "shift_augment": int(self.config.hpsv3_shift_augment),
            }
            hps = (
                SubprocessHPSv3(self.config.hpsv3_python, **hps_settings)
                if self.config.hpsv3_python else BatchedHPSv3(**hps_settings)
            )
            tifa_settings = settings_from_config(
                self.config, self.config.soft_tifa_data or self.config.prompts
            )
            tifa = (
                SubprocessSoftTIFA(self.config.soft_tifa_python, **tifa_settings)
                if self.config.soft_tifa_python else SoftTIFAScorer(**tifa_settings)
            )
            self.scorer = WeightedHPSv3SoftTIFA(
                hps, tifa, weight=float(self.config.composite_soft_tifa_weight)  # type: ignore[arg-type]
            )
            return self.scorer
        if is_soft_tifa(self.config.scorer):
            from jello.rewards.soft_tifa_reward import (
                SoftTIFAScorer,
                SubprocessSoftTIFA,
                settings_from_config,
            )

            settings = settings_from_config(
                self.config, self.config.soft_tifa_data or self.config.prompts
            )
            self.scorer = (
                SubprocessSoftTIFA(self.config.soft_tifa_python, **settings)
                if self.config.soft_tifa_python else SoftTIFAScorer(**settings)
            )
            return self.scorer
        if is_pickscore(self.config.scorer):
            from jello.rewards.pickscore import BatchedPickScore

            self.scorer = BatchedPickScore(
                device=self.config.device, batch_size=self.config.pickscore_batch_size,
            )
            return self.scorer
        if is_hpsv3(self.config.scorer):
            from jello.rewards.hpsv3_reward import BatchedHPSv3, SubprocessHPSv3

            settings = {
                "device": self.config.hpsv3_device or self.config.device,
                "batch_size": self.config.hpsv3_batch_size,
                "config_path": self.config.hpsv3_config_path,
                "checkpoint_path": self.config.hpsv3_checkpoint_path,
                "shift_augment": int(self.config.hpsv3_shift_augment),
            }
            self.scorer = (
                SubprocessHPSv3(self.config.hpsv3_python, **settings)
                if self.config.hpsv3_python
                else BatchedHPSv3(**settings)
            )
            return self.scorer
        from jello.rewards.imagereward_compat import load_image_reward
        from jello.rewards.imagereward_batched import BatchedImageReward

        RM = load_image_reward()
        model = RM.load(self.config.scorer, device=self.config.device)
        _freeze_module(model)
        self.scorer = BatchedImageReward(model, batch_size=self.config.score_batch_size)
        return self.scorer

    def _load_inner_scorer(self) -> Any:
        """Keep generator gradients on the ImageReward path, independent of selection."""

        if getattr(self, "inner_scorer", None) is not None:
            _freeze_module(getattr(self.inner_scorer, "model", self.inner_scorer))
            return self.inner_scorer
        factory = getattr(self, "inner_scorer_factory", None)
        if factory is not None:
            self.inner_scorer = factory(self.config)
        elif self.config.resolved_inner_scorer == self.config.scorer:
            # Preserve existing injections and one-model reuse for legacy runs.
            return self._load_scorer()
        else:
            from jello.rewards.imagereward_compat import load_image_reward
            from jello.rewards.imagereward_batched import BatchedImageReward

            RM = load_image_reward()
            model = RM.load(self.config.resolved_inner_scorer, device=self.config.device)
            self.inner_scorer = BatchedImageReward(model, batch_size=self.config.score_batch_size)
        _freeze_module(getattr(self.inner_scorer, "model", self.inner_scorer))
        return self.inner_scorer

    def close(self) -> None:
        """Release any isolated reward worker owned by this evaluator."""

        for scorer in (self.scorer, self.inner_scorer):
            close = getattr(scorer, "close", None)
            if callable(close):
                close()

    def _embeddings(self, split: str) -> tuple[Any, tuple[PromptRecord, ...]]:
        records = self.prompt_split.records(split)
        self._ensure_embeddings()
        if split not in self._embedding_cache:
            raise ValueError(f"Prompt split {split!r} has no records")
        return self._embedding_cache[split], records

    def _apply_genome(
        self,
        genome: Any,
        steps: int,
        *,
        learned_state: Mapping[str, Any] | None = None,
        trainable: bool = False,
    ) -> None:
        """Install the candidate's loop schedule on the loaded pipeline."""

        kwargs = {
            "steps": int(steps),
            "num_blocks": self.config.num_blocks,
            "genome_name": f"loop_{genome_id(genome)}_{steps}steps",
            "loop_damping": self.config.loop_damping,
        }
        # Only adapters that declare ``supports_learned_state`` (Scale-RAE,
        # PixelUMM) expose learnable loop gates/adapters; keeping the extra
        # keywords capability-scoped preserves the PixArt/Flux adapter
        # callable contract.
        if self._capability("supports_learned_state"):
            kwargs.update(
                trainable=bool(trainable),
                learned_state=learned_state,
            )
        self.adapter.apply_genome(self._load_generator(), genome, **kwargs)

    @staticmethod
    def _sync(device: str) -> None:
        if str(device).startswith("cuda"):
            import torch

            # A worker may own cuda:1 (or another non-default device).  Using
            # the no-argument form would synchronize whichever device happened
            # to be current in the process and makes latency provenance
            # ambiguous in a multi-GPU run.
            torch.cuda.synchronize(device=torch.device(str(device)))

    def _measure_tmacs(
        self,
        generator: Any,
        *,
        steps: int,
        embeddings: Any,
        genome: Any | None = None,
    ) -> Any | None:
        """Measure the active graph, or return an explicit unavailable reason.

        CPU lifecycle tests use a deliberately tiny fake generator with no
        transformer config.  They can still exercise generation/scoring, but
        their records must say that TMACs were unavailable rather than quietly
        falling back to the block-call proxy.  A loaded model with a config is
        treated more strictly: if the real calflops measurement cannot run,
        the error is surfaced so a GPU frontier cannot be mistaken for a
        measured one.
        """

        self._last_tmac_unavailable_reason = None
        if not bool(self.config.measure_tmacs):
            self._last_tmac_unavailable_reason = "measurement_disabled"
            return None
        tmac_mode = self._capability("tmac_mode")
        if tmac_mode == "block_calls":
            self._last_tmac_unavailable_reason = (
                f"tmac_profile_unavailable_for_family:{self.adapter.family}"
            )
            return None
        if tmac_mode == "calibrated_profile":
            from jello.search.compute_accounting import MACS_PER_TMAC, TMACMeasurement

            profile = self._rae_mac_profile()
            calls = int(
                getattr(
                    generator, "actual_denoising_calls", self._denoising_calls_for(steps)
                )
            )
            if calls < 1:
                raise ValueError("Scale-RAE MAC accounting requires a positive call count")
            block_metrics = compute_block_call_metrics(
                genome, denoising_steps=calls, num_blocks=self.config.num_blocks
            )
            block_macs = float(profile["block_macs_total"])
            fixed_macs = float(profile["fixed_macs_per_call"])
            raw_values = getattr(genome, "num_block_calls_per_step", None)
            if raw_values is not None and not callable(raw_values):
                per_step_calls = tuple(int(value) for value in raw_values)[:calls]
            else:
                per_step_calls = (int(block_metrics.block_calls_per_step),) * calls
            per_step = tuple(value * block_macs + fixed_macs for value in per_step_calls)
            total = float(sum(per_step))
            sdpa_per_block = float(profile.get("block_macs_sdpa_analytic", 0.0))
            sdpa_total = float(block_metrics.total_block_calls) * sdpa_per_block
            return TMACMeasurement(
                total_macs=total,
                total_tmacs_per_image=total / MACS_PER_TMAC,
                per_step_macs=per_step,
                denoising_steps=calls,
                cfg_rows_per_image=1,
                profile_batch_rows=1,
                latent_height=16,
                latent_width=16,
                token_count=int(profile["tokens"]),
                encoder_sequence_length=0,
                encoder_hidden_dim=0,
                source="calflops_profile+analytic_sdpa+exact_block_traversals",
                scope="lightning_dit_forward_per_image",
                includes=(
                    "lightning_dit_input_timestep_conditioning",
                    "all_active_lightning_dit_block_traversals",
                    "lightning_dit_final_projection",
                    "scaled_dot_product_attention",
                ),
                excludes=(
                    "qwen_text_generation",
                    "rae_decoder",
                    (
                        "dyneval_scorer" if is_dyneval(self.config.scorer)
                        else "soft_tifa_scorer" if is_soft_tifa(self.config.scorer)
                        else "hpsv3_and_soft_tifa_scorers" if is_hpsv3_soft_tifa(self.config.scorer)
                        else "pickscore_scorer" if is_pickscore(self.config.scorer)
                        else "hpsv3_scorer" if is_hpsv3(self.config.scorer) else "imagereward_scorer"
                    ),
                    "rectified_flow_scheduler_arithmetic",
                ),
                raw_calflops_macs=total - sdpa_total,
                sdpa_attention_macs=sdpa_total,
                attention_accounting="analytic_qk_av",
                requested_height=int(self.config.height),
                requested_width=int(self.config.width),
                effective_height=int(self.config.height),
                effective_width=int(self.config.width),
                resolution_binning="none",
            )
        from jello.search.compute_accounting import (
            TMACAccountingError,
            measure_transformer_tmacs,
        )

        measure = self._tmac_measure_fn or measure_transformer_tmacs
        kwargs = {
            "denoising_steps": int(steps),
            "device": self.config.device,
            "height": self.config.height,
            "width": self.config.width,
            "cfg_rows_per_image": (
                2 if float(self.config.guidance_scale) > 1.0 else 1
            ),
            "embeddings": embeddings,
            "genome": genome,
        }
        # The injected hook has the same keyword contract as the production
        # function.  This keeps CPU tests independent of torch/calflops.  A
        # production measurement failure is intentionally propagated even for
        # a CPU-shaped test double; callers that only test image/scorer
        # lifecycle must opt into ``measure_tmacs=False`` or provide the hook.
        try:
            return measure(generator, **kwargs)
        except TMACAccountingError as exc:
            transformer = getattr(
                getattr(generator, "diffusion_pipeline", None), "transformer", None
            )
            try:
                import torch

                is_module = isinstance(transformer, torch.nn.Module)
            except ImportError:  # pragma: no cover
                is_module = False
            if not is_module and self._tmac_measure_fn is None:
                self._last_tmac_unavailable_reason = str(exc)
                return None
            raise

    def _tmac_measurable(self, generator: Any) -> bool:
        """Whether a real MAC profile is possible for this generator."""

        tmac_mode = self._capability("tmac_mode")
        if tmac_mode == "calibrated_profile":
            return bool(self.config.measure_tmacs)
        if tmac_mode == "block_calls":
            return False
        if self._tmac_measure_fn is not None:
            return True
        transformer = getattr(
            getattr(generator, "diffusion_pipeline", None), "transformer", None
        )
        try:
            import torch
        except ImportError:  # pragma: no cover - torch is a runtime dependency
            return False
        return isinstance(transformer, torch.nn.Module)

    def _identity_genome(self) -> Any:
        """The no-loop candidate whose single step defines ``C_base``."""

        from jello.genome.representation import LoopGenome

        return LoopGenome(num_blocks=self.config.num_blocks, loops=())

    def _ensure_baseline_step_macs(
        self, generator: Any, embeddings: Any
    ) -> float | None:
        """Measure (once) one plain no-loop denoising step, in MACs.

        ``C_base(K) = K * baseline`` must come from a real profile of the
        model's ordinary graph rather than from a remembered per-step
        constant, because with K evolvable there is no single "the" step
        count any more.  A lifecycle test double that cannot be profiled
        yields ``None`` and an explicit reason instead of a fabricated value.
        """

        if not bool(self.config.measure_tmacs):
            self._baseline_unavailable_reason = "measurement_disabled"
            return None
        tmac_mode = self._capability("tmac_mode")
        if tmac_mode == "block_calls":
            self._baseline_unavailable_reason = (
                f"tmac_profile_unavailable_for_family:{self.adapter.family}"
            )
            return None
        if tmac_mode == "calibrated_profile":
            profile = self._rae_mac_profile()
            baseline = (
                int(self.config.num_blocks) * float(profile["block_macs_total"])
                + float(profile["fixed_macs_per_call"])
            )
            self._baseline_unavailable_reason = None
            return baseline
        key = (
            int(self.config.height),
            int(self.config.width),
            2 if float(self.config.guidance_scale) > 1.0 else 1,
        )
        if key in self._baseline_step_macs:
            self._baseline_unavailable_reason = None
            return self._baseline_step_macs[key]
        if not self._tmac_measurable(generator):
            # A lifecycle test double cannot be profiled.  Bail out BEFORE
            # touching the installed schedule: probing must never perturb the
            # pipeline state that the candidate's own install expects.
            self._baseline_unavailable_reason = (
                "transformer_config_unavailable_or_cpu_test_double"
            )
            return None
        from jello.search.compute_accounting import (
            TMACAccountingError,
            measure_baseline_step_macs,
        )

        try:
            # Install the identity schedule so the profiled graph really is
            # the no-loop one, whatever the previously evaluated candidate
            # left behind.
            self._apply_genome(self._identity_genome(), 1)
            baseline = measure_baseline_step_macs(
                generator,
                device=self.config.device,
                height=self.config.height,
                width=self.config.width,
                cfg_rows_per_image=key[2],
                embeddings=embeddings,
                measure_fn=self._tmac_measure_fn,
            )
        except (TMACAccountingError, NotImplementedError, TypeError, ValueError) as exc:
            self._baseline_unavailable_reason = f"baseline_unavailable: {exc}"
            return None
        self._baseline_unavailable_reason = None
        self._baseline_step_macs[key] = float(baseline)
        return float(baseline)

    @staticmethod
    def _with_tmacs(
        metrics: BlockCallMetrics,
        measurement: Any | None,
        *,
        unavailable_reason: str | None = None,
        baseline_step_macs: float | None = None,
        num_steps: int | None = None,
    ) -> BlockCallMetrics:
        """Attach measured accounting without overwriting proxy evidence."""

        if measurement is None:
            details: dict[str, Any] = {
                "status": ACCOUNTING_UNAVAILABLE,
                "reason": unavailable_reason or "measurement_not_requested",
            }
            return replace(
                metrics,
                num_steps=int(num_steps if num_steps is not None else metrics.denoising_steps),
                tmacs_source=ACCOUNTING_UNAVAILABLE,
                tmacs_scope="unavailable",
                tmacs_details=details,
            )
        from jello.search.compute_accounting import TMACMeasurement

        normalized = TMACMeasurement.from_value(measurement)
        steps = int(num_steps if num_steps is not None else metrics.denoising_steps)
        base_tmacs: float | None = None
        loop_tmacs: float | None = None
        total_tmacs: float | None = None
        decomposition_source = ACCOUNTING_UNAVAILABLE
        if baseline_step_macs is not None:
            from jello.search.compute_accounting import decompose_measurement

            # decompose_measurement verifies base + loop == total and refuses
            # a baseline that exceeds the measured total, so an inconsistent
            # frontier fails loudly here rather than in a paper table.
            normalized = decompose_measurement(
                normalized, float(baseline_step_macs), num_steps=steps
            )
            base_tmacs = float(normalized.base_tmacs)
            loop_tmacs = float(normalized.loop_tmacs)
            total_tmacs = float(normalized.total_tmacs)
            decomposition_source = str(normalized.decomposition_source)
        return replace(
            metrics,
            num_steps=steps,
            base_tmacs_per_image=base_tmacs,
            loop_tmacs_per_image=loop_tmacs,
            total_tmacs_per_image_decomposed=total_tmacs,
            decomposition_source=decomposition_source,
            compute_kind="measured_transformer_tmacs_per_image",
            transformer_tmacs_per_image=float(normalized.total_tmacs_per_image),
            tmacs_source=str(normalized.source),
            tmacs_scope=str(normalized.scope),
            tmacs_accounting_version=str(normalized.accounting_version),
            cfg_rows_per_image=int(normalized.cfg_rows_per_image),
            tmacs_details=normalized.to_dict(),
        )

    def evaluate(
        self,
        genome: Any,
        context: Any,
        *,
        learned_state: Mapping[str, Any] | None = None,
        adapter_state: Mapping[str, Any] | None = None,
        state: Mapping[str, Any] | None = None,
    ) -> EvaluationResult:
        # ``state``/``adapter_state`` are accepted as compatibility aliases
        # for the generic search hook.  A direct ordinary evaluator call
        # remains byte-for-byte equivalent when all are omitted.
        if learned_state is None:
            learned_state = adapter_state if adapter_state is not None else state
        steps = resolve_denoising_steps(genome, context, self.config.denoising_steps)
        split = _canonical_split(_context_value(context, "split", "train"))
        # Per-generation seed shuffling (SearchConfig.shuffle_seeds) shifts
        # the whole paired seed block; a result measured on one block says
        # nothing about another, so the offset is part of the cache key too.
        seed_offset = int(_context_value(context, "seed_offset", 0))
        # ``steps`` is part of the cache key on purpose: two genomes with
        # identical loop programs but different K are different candidates
        # and must never share a cached result.
        key = (
            genome_id(genome),
            split,
            steps,
            seed_offset,
            _state_identity(learned_state),
            self._generation_identity(),
        )
        subset = _context_prompt_subset(context)
        if subset is not None:
            key = (*key, subset)
        if key in self._result_cache:
            return self._result_cache[key]
        metrics = compute_block_call_metrics(
            genome, denoising_steps=steps, num_blocks=self.config.num_blocks
        )
        # Encode both prompt splits before loading the diffusion transformer so
        # the text encoder and denoiser are not resident together on GPU.
        self._ensure_embeddings()
        generator = self._ensure_diffusion()
        embeddings, records = self._embeddings(split)
        # Profile the no-loop step BEFORE installing the candidate: the
        # baseline has to be measured on an identity graph, and installing
        # the candidate immediately afterwards leaves the pipeline in the
        # state generation expects.
        baseline_step_macs = self._ensure_baseline_step_macs(generator, embeddings)
        if subset is not None:
            embeddings, records = _subset_prompts(embeddings, records, subset, context)
        self._apply_genome(genome, steps, learned_state=learned_state)
        accounting_steps = steps
        if self._capability("reports_denoising_calls"):
            actual_calls = getattr(generator, "actual_denoising_calls", None)
            if actual_calls is None or int(actual_calls) < 1:
                raise RuntimeError(
                    f"{self._family_label()} generator did not expose a positive actual "
                    "denoiser-call count after schedule installation"
                )
            accounting_steps = int(actual_calls)
            if not self._capability("dead_last_entry") and accounting_steps != steps:
                # K steps must be K model calls; a sampler that makes another
                # number would silently mis-account every candidate's compute.
                raise RuntimeError(
                    f"{self._family_label()} generator reports "
                    f"{accounting_steps} denoiser calls for K={steps}; this "
                    "family has no dead last entry, so they must be equal"
                )
            metrics = compute_block_call_metrics(
                genome,
                denoising_steps=accounting_steps,
                num_blocks=self.config.num_blocks,
            )
        # Load the outer scorer before the first timed generation so every
        # candidate/baseline sees the same resident model set and allocator
        # state.  Scoring itself is reported separately from generation time.
        scorer = self._load_scorer()
        n = self.config.images_per_prompt
        row_seeds = [
            self.config.start_seed
            + seed_offset
            + (record.index * n + image_index) * self.config.seed_step
            for record in records
            for image_index in range(n)
        ]
        self._sync(self.config.device)
        if key not in self._warmed and self.config.warmup_runs > 0:
            for _ in range(int(self.config.warmup_runs)):
                generator.generate_images(
                    embeddings,
                    images_per_prompt=n,
                    height=self.config.height,
                    width=self.config.width,
                    batch_images_per_prompt=True,
                    max_rows_per_call=self.config.batch_size,
                    row_seeds=row_seeds,
                )
                self._sync(self.config.device)
            self._warmed.add(key)
        latent_dir = self.config.rae_fitness_latent_dir if split == "train" else None
        if latent_dir:
            if not hasattr(generator, "latent_sink"):
                raise NotImplementedError(
                    f"rae_fitness_latent_dir needs a generator with a latent sink; "
                    f"{self._family_label()} has none"
                )
            generator.latent_sink = []
        start = time.perf_counter()
        try:
            images = generator.generate_images(
                embeddings,
                images_per_prompt=n,
                height=self.config.height,
                width=self.config.width,
                batch_images_per_prompt=True,
                max_rows_per_call=self.config.batch_size,
                row_seeds=row_seeds,
            )
            self._sync(self.config.device)
        finally:
            latents = None if not latent_dir else generator.latent_sink
            if latent_dir:
                generator.latent_sink = None
        elapsed = time.perf_counter() - start
        fitness_latents = (
            None
            if latents is None
            else _save_fitness_latents(
                Path(latent_dir),
                latents,
                [record.index for record in records for _ in range(n)],
                row_seeds,
                identity=f"{genome_id(genome)}_K{steps}_s{seed_offset}_{_state_identity(learned_state)}",
            )
        )
        score_start = time.perf_counter()

        temp_context: Any
        if self.config.save_images and self.output_dir is not None:
            image_root = (
                self.output_dir
                / "images"
                / genome_id(genome)
                / f"{steps}steps"
                / split
            )
            image_root.mkdir(parents=True, exist_ok=True)
            temp_context = _PersistentDirectory(image_root)
        else:
            temp_context = TemporaryDirectory(prefix="loop_dit_eval_")
        with temp_context as temp_dir:
            pairs: list[tuple[str, str]] = []
            pair_keys: list[dict[str, int]] = []
            if len(images) != len(records):
                raise ValueError(
                    f"generator returned {len(images)} prompt rows for {len(records)} prompts"
                )
            for prompt_index, (record, row_images) in enumerate(zip(records, images)):
                if len(row_images) != n:
                    raise ValueError(
                        f"generator returned {len(row_images)} images for prompt "
                        f"{record.index}; expected {n}"
                    )
                for image_index, image in enumerate(row_images):
                    image_path = Path(temp_dir) / f"{prompt_index:04d}_{image_index:03d}.png"
                    image.save(image_path)
                    pairs.append((record.prompt, str(image_path)))
                    pair_keys.append(
                        {
                            "prompt_index": record.index,
                            "seed": self.config.start_seed
                            + seed_offset
                            + (record.index * n + image_index) * self.config.seed_step,
                            "image_index": image_index,
                        }
                    )
            if hasattr(scorer, "score_many"):
                scores = scorer.score_many(pairs)
            else:
                scores = [float(scorer(prompt, path)) for prompt, path in pairs]
        score_seconds = time.perf_counter() - score_start
        if len(scores) != len(pairs):
            raise ValueError(
                f"{self.config.scorer} returned {len(scores)} scores for {len(pairs)} images"
            )
        if not scores or not all(math.isfinite(float(score)) for score in scores):
            raise ValueError(f"{self.config.scorer} returned an empty or non-finite score list")
        reward = float(sum(float(score) for score in scores) / len(scores))
        try:
            measurement = self._measure_tmacs(
                generator,
                steps=steps,
                embeddings=embeddings,
                genome=genome,
            )
            accounting_failure_reason = self._last_tmac_unavailable_reason
        except Exception:
            # Preserve the original exception and fail closed for real model
            # instances.  The branch exists only to keep a reason available
            # for injected compatibility callers that explicitly disable
            # strict measurement below.
            raise
        cfg_rows = self._capability("cfg_rows_per_image")
        if cfg_rows is not None:
            # Block calls cover one CFG branch; keep the constant beside them
            # so a later TMAC conversion needs nothing but the profile.
            metrics = replace(metrics, cfg_rows_per_image=int(cfg_rows))
        metrics = self._with_tmacs(
            metrics,
            measurement,
            baseline_step_macs=baseline_step_macs,
            num_steps=accounting_steps,
            unavailable_reason=(
                accounting_failure_reason
                or (
                    "measurement_disabled"
                    if not self.config.measure_tmacs
                    else "transformer_config_unavailable_or_cpu_test_double"
                )
            ),
        )
        result = EvaluationResult(
            genome_id=genome_id(genome),
            split=split,
            denoising_steps=steps,
            reward=reward,
            reward_name=self.config.scorer,
            reward_valid=True,
            synthetic=False,
            metrics=metrics,
            num_prompts=len(records),
            num_images=len(pairs),
            latency_s_per_image=elapsed / max(1, len(pairs)),
            latency_kind=(
                "measured_generation_batch_wall_clock_synchronized_cuda"
                if str(self.config.device).startswith("cuda")
                else "measured_generation_batch_wall_clock"
            ),
            details={
                # Wall-clock phases of this evaluation (seconds): sampling, then PNG
                # encode + outer scoring.  Diagnostics only.
                "phase_seconds": {"generate": elapsed, "encode_and_score": score_seconds},
                "model_weights": self.config.transformer_weights,
                "pipeline_weights": self.config.pipeline_weights,
                "guidance_scale": self.config.guidance_scale,
                "prompt_source_sha256": self.prompt_split.source_sha256,
                "seed_pairs": "paired_across_candidates_and_baselines",
                "seed_offset": seed_offset,
                **({} if subset is None else {"prompt_subset": list(subset)}),
                **({} if fitness_latents is None else {"fitness_latents": fitness_latents}),
                "compute_proxy_kind": metrics.compute_kind,
                "compute_objective": (
                    "transformer_tmacs_per_image"
                    if metrics.transformer_tmacs_per_image is not None
                    else "unavailable_tmacs_block_traversal_compatibility_proxy"
                ),
                "tmac_accounting": metrics.tmacs_details,
                # --- variable-K record fields --------------------------
                "K": steps,
                "num_steps": steps,
                "configured_flow_points": steps,
                "actual_denoising_calls": accounting_steps,
                "base_tmacs": metrics.base_tmacs_per_image,
                "loop_tmacs": metrics.loop_tmacs_per_image,
                "total_tmacs": (
                    metrics.total_tmacs_per_image_decomposed
                    if metrics.total_tmacs_per_image_decomposed is not None
                    else metrics.transformer_tmacs_per_image
                ),
                "baseline_step_macs": baseline_step_macs,
                "compute_decomposition_source": metrics.decomposition_source,
                "compute_decomposition_unavailable_reason": (
                    None
                    if baseline_step_macs is not None
                    else self._baseline_unavailable_reason
                ),
                "loop_count": total_loop_count(genome, accounting_steps),
                "loop_operations_by_timestep": loop_operations_by_timestep(
                    genome, accounting_steps
                ),
                # Paired per-image outer reward values.  The paper's
                # comparisons are paired over prompt+seed, so the full vector
                # is persisted alongside the candidate mean rather than being
                # collapsed at evaluation time.
                "pair_scores": [float(score) for score in scores],
                "pair_keys": pair_keys,
            },
        )
        if is_dyneval(self.config.scorer):
            result.details.update({
                "outer_objective": "dyneval_mean",
                "dyneval_mean": reward,
                "dyneval_per_image": [float(score) for score in scores],
                "inner_scorer": self.config.resolved_inner_scorer,
                "dyneval_components": getattr(scorer, "last_components", []),
            })
        elif is_soft_tifa(self.config.scorer):
            result.details.update({
                "outer_objective": f"soft_tifa_{self.config.soft_tifa_aggregate}_mean",
                "soft_tifa_mean": reward,
                "soft_tifa_per_image": [float(score) for score in scores],
                "inner_scorer": self.config.resolved_inner_scorer,
                "soft_tifa_components": getattr(scorer, "last_components", []),
            })
        elif is_hpsv3_soft_tifa(self.config.scorer):
            components = list(getattr(scorer, "last_components", []) or [])
            hps = [float(row["hpsv3"]) for row in components]
            tifa = [float(row["soft_tifa"]) for row in components]
            result.details.update({
                "outer_objective": (
                    f"hpsv3_mu_plus_{float(self.config.composite_soft_tifa_weight):g}x_"
                    f"soft_tifa_{self.config.soft_tifa_aggregate}_mean"
                ),
                "composite_mean": reward,
                "composite_soft_tifa_weight": float(self.config.composite_soft_tifa_weight),  # type: ignore[arg-type]
                "hpsv3_mean": sum(hps) / len(hps) if hps else None,
                "hpsv3_per_image": hps,
                "soft_tifa_mean": sum(tifa) / len(tifa) if tifa else None,
                "soft_tifa_per_image": tifa,
                "soft_tifa_components": [
                    {"atom_scores": row.get("soft_tifa_atoms")} for row in components
                ],
                "inner_scorer": self.config.resolved_inner_scorer,
            })
        elif is_pickscore(self.config.scorer):
            result.details.update({
                "outer_objective": "pickscore_mean",
                "pickscore_mean": reward,
                "pickscore_per_image": [float(score) for score in scores],
                "inner_scorer": self.config.resolved_inner_scorer,
            })
        elif is_hpsv3(self.config.scorer):
            result.details.update({
                "outer_objective": "hpsv3_mean_mu",
                "hpsv3_mean": reward,
                "hpsv3_per_image": [float(score) for score in scores],
                "inner_scorer": self.config.resolved_inner_scorer,
            })
        else:
            result.details.update({
                "image_reward_mean": reward,
                "image_reward_per_image": [float(score) for score in scores],
            })
        if cfg_rows is not None:
            result.details["cfg_rows_per_image"] = int(cfg_rows)
            result.details["compute_unit"] = "block_calls_one_cfg_branch"
        self._result_cache[key] = result
        return result

    def evaluate_with_state(
        self,
        genome: Any,
        context: Any,
        state: Mapping[str, Any] | None = None,
    ) -> EvaluationResult:
        """Evaluate a candidate with a learned RAE loop-gate state."""

        return self.evaluate(genome, context, learned_state=state or {})

    def _executed_block_calls(self, genome: Any, steps: int, generator: Any) -> int:
        """Block calls one image of ``genome`` executes (after schedule install).

        Scale-RAE runs K-1 denoiser calls for K flow points, which the
        installed generator reports; PixelUMM reports K; other families run
        ``steps``.
        """

        accounting_steps = int(steps)
        if self._capability("reports_denoising_calls"):
            actual = getattr(generator, "actual_denoising_calls", None)
            if actual is not None and int(actual) >= 1:
                accounting_steps = int(actual)
        metrics = compute_block_call_metrics(
            genome, denoising_steps=accounting_steps, num_blocks=self.config.num_blocks
        )
        return int(metrics.total_block_calls)

    def adapt(
        self,
        genome: Any,
        context: Any,
        *,
        parent_state: Mapping[str, Any] | None = None,
        parent_optimizer_state: Mapping[str, Any] | None = None,
        steps: int = 0,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        grad_clip: float = 1.0,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Run the Lamarckian inner loop (Scale-RAE, PixelUMM).

        The Qwen decoder is discrete, but its per-prompt conditioning is
        cached by :meth:`_ensure_embeddings`, and everything after it -- the
        rectified-flow trajectory through the (looped, adapted) LightningDiT
        stack, the frozen multimodal decoder and the ImageReward surrogate --
        is differentiable.  Each update samples ``rae_adapt_batch_size``
        training prompts, regenerates their paired seeds, and takes one AdamW
        step on the learned state: per-loop gates plus, when configured, the
        per-block LoRA / AdaLN adapters.  The 2.4B/9.8B backbone is never
        updated.  The returned state tree is what a child inherits.
        """

        if not self._capability("supports_adaptation"):
            raise NotImplementedError(
                "Lamarckian image-reward adaptation is currently implemented "
                "for Scale-RAE and PixelUMM only, not for the "
                f"{self.adapter.family!r} family"
            )
        if (
            is_hpsv3(self.config.scorer)
            or is_dyneval(self.config.scorer)
            or is_soft_tifa(self.config.scorer)
            or is_hpsv3_soft_tifa(self.config.scorer)
        ):
            # Reserve the VLM judge's memory before adaptation fills the CUDA
            # caching allocator. This also initializes an isolated worker before
            # the first trajectory when a separate interpreter is configured.
            self._load_scorer()
        carry = bool(self.config.rae_carry_optimizer_state)
        sigma_rels = tuple(float(sigma) for sigma in self.config.rae_ema_sigma_rels)
        if parent_optimizer_state and carry:
            # Slots are matched by parameter name (``_named_learned_parameters``),
            # never by position, so a reordered ModuleList cannot misroute them.
            optimizer_note = "optimizer_state_carried_by_parameter_name"
        elif parent_optimizer_state:
            # Historical recipe: a fresh optimizer every round.  The parent's
            # tree may still carry EMA tracks and the lineage counter.
            optimizer_note = "optimizer_state_reset_for_loop_topology"
        else:
            optimizer_note = "optimizer_state_not_provided"
        steps = int(steps)
        if steps < 0:
            raise ValueError("adaptation steps must be non-negative")
        resolved_steps = resolve_denoising_steps(
            genome, context, self.config.denoising_steps
        )
        split = _canonical_split(_context_value(context, "split", "train"))
        seed_offset = int(_context_value(context, "seed_offset", 0))
        self._ensure_embeddings()
        generator = self._ensure_diffusion()
        if getattr(generator, "state_dir", None) is None and self.output_dir is not None:
            generator.state_dir = str(self.output_dir / "learned_states")
        self._apply_genome(
            genome,
            resolved_steps,
            learned_state=parent_state,
            trainable=True,
        )
        parameters = tuple(getattr(generator, "loop_parameters", lambda: ())())
        trainable_count = sum(int(parameter.numel()) for parameter in parameters)
        if not parameters or steps == 0:
            current_state = dict(getattr(generator, "loop_state", lambda: {})())
            return {
                "state": current_state,
                # A re-score without updates leaves the lineage's optimizer
                # slots, EMA tracks and history exactly as the parent left them.
                "optimizer_state": dict(parent_optimizer_state) if parent_optimizer_state else None,
                "losses": [],
                "effective_steps": 0,
                "metadata": {
                    "backend": self.adapter.family,
                    "trainable_parameters": trainable_count,
                    "optimizer": optimizer_note,
                },
            }
        scorer = self._load_inner_scorer()
        if self.config.rae_adapt_prompt_count is not None and split != "train":
            raise ValueError("fixed adaptation prompt subsets require the train split")
        embeddings, records = self._embeddings(split)
        if not records:
            raise ValueError(f"cannot adapt without records in split {split!r}")
        import random
        import torch

        conditioning_reader = getattr(generator, "_conditioning_from_embeddings", None)
        conditionings = None
        if callable(conditioning_reader) and isinstance(embeddings, Mapping):
            conditionings = conditioning_reader(embeddings, len(records))
        batched = conditionings is not None and callable(
            getattr(generator, "generate_image_tensor_batch", None)
        )
        gate_lr = getattr(self.config, "rae_gate_lr", None)
        group_builder = getattr(generator, "parameter_groups", None)
        if callable(group_builder):
            groups = group_builder(
                lr=float(learning_rate),
                gate_lr=None if gate_lr is None else float(gate_lr),
                weight_decay=float(weight_decay),
            )
        else:
            groups = [{"params": list(parameters), "lr": float(learning_rate), "weight_decay": float(weight_decay)}]
        inner_optimizer = str(self.config.rae_inner_optimizer)
        optimizers = _build_inner_optimizers(groups, inner_optimizer)
        names = _named_learned_parameters(generator, parameters)
        carried, fresh = (
            _load_optimizer_slots(optimizers, names, parent_optimizer_state, inner_optimizer)
            if carry
            else (0, len(parameters))
        )
        lineage_updates = int((parent_optimizer_state or {}).get("lineage_updates", 0))
        ema = (
            _LineageEma(
                sigma_rels,
                {names[id(parameter)]: parameter for parameter in parameters if id(parameter) in names},
                parent_optimizer_state,
                lineage_updates,
            )
            if sigma_rels
            else None
        )

        def zero_grad() -> None:
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)

        def step() -> None:
            for optimizer in optimizers:
                optimizer.step()
            if ema is not None:
                ema.update()

        gate_parameters = [parameter for parameter in parameters if parameter.ndim == 0]
        gate_regularizer = float(getattr(self.config, "rae_gate_regularizer", 1e-4) or 0.0)
        pool = adaptation_prompt_indices(records, self.config)
        rng = random.Random(int(seed))
        n = int(self.config.images_per_prompt)
        batch_size = max(1, int(getattr(self.config, "rae_adapt_batch_size", 1) or 1)) if batched else 1
        micro_batch = int(getattr(self.config, "rae_adapt_micro_batch_size", None) or batch_size)
        call_budget = getattr(self.config, "rae_adapt_micro_batch_call_budget", None)
        calls_per_image = None
        if call_budget:
            calls_per_image = self._executed_block_calls(genome, resolved_steps, generator)
            micro_batch = min(micro_batch, max(1, int(call_budget) // max(1, calls_per_image)))
        micro_batch = max(1, min(micro_batch, batch_size))
        checkpoint_plan = plan_grad_checkpoint(
            self.config,
            calls_per_image
            if calls_per_image is not None
            else self._executed_block_calls(genome, resolved_steps, generator)
            if getattr(self.config, "rae_adapt_checkpoint_policy", "always") == "auto"
            else 0,
            micro_batch,
        )
        if checkpoint_plan["policy"] == "auto":
            if not hasattr(generator, "grad_checkpoint_fraction"):
                raise ValueError(
                    f"rae_adapt_checkpoint_policy 'auto' is not supported by the "
                    f"{self.adapter.family!r} generator"
                )
            # Set on every adapt call, so no other job ever sees a stale share.
            generator.grad_checkpoint_fraction = float(checkpoint_plan["fraction"])
        adapt_start = time.perf_counter()
        losses: list[float] = []
        rewards: list[float] = []
        grad_norms: list[float] = []
        eam = None
        if self.config.rae_adapt_eam is not None:
            from jello.adapters import eam as eam_module
            if not (batched and (callable(getattr(generator, "eam_sample", None)) or callable(getattr(generator, "sample_latent_batch", None)))):
                raise NotImplementedError("the EAM inner loop needs batched latent sampling (DiffusionBench RAE)")
            objective, grid_size = eam_module.eam_settings(self.config.rae_adapt_eam)
            if getattr(self, "_eam_initial", None) is None:
                # The pretrained reference; the same for every genome.
                self._eam_initial = eam_module.snapshot_initial_adapters(generator._adapter_handle)
            eam = {
                "objective": objective,
                "grid": eam_module.eam_t_grid(generator, grid_size),
                "noise": torch.Generator().manual_seed(int(seed)),
                # One call per sample, so memory is flat in K: the call budget
                # that slices trajectory backprop does not apply.
                "micro_batch": int(getattr(self.config, "rae_adapt_micro_batch_size", None) or batch_size),
                "diagnostics": [],
            }
        # The pretrained modules remain frozen/eval; only the gate/adapter
        # parameters were set trainable by ``set_loop_schedule``.  eval() on
        # the complete model avoids dropout in the Qwen path while preserving
        # autograd on the learned parameters.
        generator_model = getattr(generator, "model", None)
        if hasattr(generator_model, "eval"):
            generator_model.eval()
        for update in range(steps):
            chosen = [pool[rng.randrange(len(pool))] for _ in range(batch_size)]
            image_seeds = [
                int(self.config.start_seed)
                + seed_offset
                + int(records[index].index) * n
                + update * int(self.config.seed_step)
                for index in chosen
            ]
            prompts = [records[index].prompt for index in chosen]
            zero_grad()
            if eam is not None:
                stats = eam_module.eam_inner_update(
                    generator,
                    scorer,
                    conditionings[chosen],
                    prompts,
                    image_seeds,
                    objective=eam["objective"],
                    grid=eam["grid"],
                    steps=resolved_steps,
                    initial=self._eam_initial,
                    noise=eam["noise"],
                    micro_batch=eam["micro_batch"],
                )
                loss_value = stats["loss"]
                with torch.enable_grad():
                    if gate_parameters and gate_regularizer > 0:
                        penalty = gate_regularizer * sum(
                            (parameter.float() - 1.0).square().mean()
                            for parameter in gate_parameters
                        )
                        penalty.backward()
                        loss_value += float(penalty.detach().cpu())
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    parameters,
                    float(grad_clip),
                    error_if_nonfinite=True,
                )
                step()
                losses.append(loss_value)
                rewards.append(stats["rollout_reward"])
                grad_norms.append(float(grad_norm.detach().cpu()))
                eam["diagnostics"].append(
                    {key: round(stats[key], 5) for key in ("reward_to_base", "drift_rms")}
                )
                continue
            if micro_batch < len(chosen):
                # Same objective as the single-slice path below: -mean reward
                # over the batch plus the gate term, accumulated slice by slice.
                with torch.enable_grad():
                    reward_sum = 0.0
                    for start in range(0, len(chosen), micro_batch):
                        part = slice(start, start + micro_batch)
                        image = generator.generate_image_tensor_batch(
                            conditionings[chosen[part]], image_seeds[part]
                        )
                        part_reward = _differentiable_image_reward(
                            scorer, image, prompts[part]
                        ).sum()
                        if not torch.isfinite(part_reward):
                            raise FloatingPointError("non-finite RAE adaptation loss")
                        (-part_reward / len(chosen)).backward()
                        reward_sum += float(part_reward.detach().cpu())
                        del image, part_reward
                    mean_reward = reward_sum / len(chosen)
                    loss_value = -mean_reward
                    if gate_parameters and gate_regularizer > 0:
                        penalty = gate_regularizer * sum(
                            (parameter.float() - 1.0).square().mean()
                            for parameter in gate_parameters
                        )
                        penalty.backward()
                        loss_value += float(penalty.detach().cpu())
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        parameters,
                        float(grad_clip),
                        error_if_nonfinite=True,
                    )
                    step()
                losses.append(loss_value)
                rewards.append(mean_reward)
                grad_norms.append(float(grad_norm.detach().cpu()))
                continue
            with torch.enable_grad():
                if batched:
                    image = generator.generate_image_tensor_batch(
                        conditionings[chosen], image_seeds
                    )
                else:
                    image = generator.generate_image_tensor(prompts[0], image_seeds[0])
                reward = _differentiable_image_reward(scorer, image, prompts).mean()
                # Keep gates near the published lambda=1 initialisation.  This
                # stabilises small inner budgets and prevents a gate from
                # saturating its [0, 2] clamp after one noisy sample.  The
                # adapters are regularised by AdamW weight decay instead.
                loss = -reward
                if gate_parameters and gate_regularizer > 0:
                    loss = loss + gate_regularizer * sum(
                        (parameter.float() - 1.0).square().mean()
                        for parameter in gate_parameters
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite RAE adaptation loss")
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    parameters,
                    float(grad_clip),
                    error_if_nonfinite=True,
                )
                step()
            losses.append(float(loss.detach().cpu()))
            rewards.append(float(reward.detach().cpu()))
            grad_norms.append(float(grad_norm.detach().cpu()))
            del image, reward, loss
        zero_grad()
        current_state = dict(getattr(generator, "loop_state", lambda: {})())
        optimizer_state: dict[str, Any] | None = None
        if carry or ema is not None:
            # The training-only tree a child inherits: optimizer slots, EMA
            # tracks, the lineage's update count and one history row per round
            # (the archive overwrites a survivor's parent link on every
            # re-score, so the lineage is recorded here instead).
            state_dir = Path(generator.resolved_state_dir())
            optimizer_state = {
                "schema": OPTIMIZER_STATE_SCHEMA,
                "optimizer": inner_optimizer,
                "lineage_updates": lineage_updates + len(losses),
            }
            if carry:
                optimizer_state.update(
                    _save_optimizer_slots(optimizers, names, state_dir / "inner_optimizer", inner_optimizer)
                )
            if ema is not None:
                ema_path, ema_sha = ema.save(state_dir / "ema")
                optimizer_state.update(
                    {"ema_ref": ema_path, "ema_sha256": ema_sha, "ema_sigma_rels": list(sigma_rels)}
                )
            optimizer_state["history"] = [
                *list((parent_optimizer_state or {}).get("history") or ()),
                {
                    "lineage_updates": optimizer_state["lineage_updates"],
                    "adapter_sha256": current_state.get("adapter_sha256"),
                    "ema_sha256": optimizer_state.get("ema_sha256"),
                },
            ]
        return {
            "state": current_state,
            "optimizer_state": optimizer_state,
            "losses": losses,
            "effective_steps": len(losses),
            "metadata": {
                "backend": self.adapter.family,
                "objective": (
                    "differentiable_image_reward_surrogate"
                    if eam is None
                    else "efficient_adjoint_matching"
                ),
                "eam": None if eam is None else {
                    **eam["objective"].to_dict(),
                    "t_grid_size": len(eam["grid"]),
                    "updates": eam["diagnostics"],
                },
                "reward_name": self.config.resolved_inner_scorer,
                "outer_reward_name": self.config.scorer,
                "split": split,
                "records": len(pool),
                "prompt_indices": [records[i].index for i in pool],
                "prompt_subset_seed": self.config.rae_adapt_prompt_seed,
                "batch_size": batch_size,
                "micro_batch_size": micro_batch,
                "micro_batch_call_budget": None if not call_budget else int(call_budget),
                "calls_per_image": calls_per_image,
                "batched_conditioning": bool(batched),
                "surrogate_rewards": rewards,
                "grad_norms": grad_norms,
                "trainable_parameters": trainable_count,
                "parameter_groups": [
                    {"lr": float(group["lr"]), "count": len(group["params"])}
                    for group in groups
                ],
                "optimizer": optimizer_note,
                "inner_optimizer": inner_optimizer,
                "adapt_seconds": time.perf_counter() - adapt_start,
                "grad_checkpoint": checkpoint_plan,
                "optimizer_slots_carried": int(carried),
                "optimizer_slots_fresh": int(fresh),
                "adapter": getattr(getattr(generator, "adapter_spec", None), "to_dict", lambda: None)(),
            },
        }

    def shared_gradient(
        self,
        genome: Any,
        context: Any,
        *,
        state: Mapping[str, Any] | None,
        grad_path: str,
        seed: int,
        rows: int = 0,
        latent_path: str | None = None,
        latent_rows: Sequence[int] | None = None,
        anchor: bool = True,
    ) -> dict[str, Any]:
        """One shard of a shared-backbone EAM step (``SearchConfig.inheritance: shared``).

        Installs ``genome`` with the shared adapters of ``state`` and writes their
        gradient of the EAM loss, averaged over this shard, to ``grad_path``; the
        search averages the shards by sample count, clips and steps.  The samples
        are ``rows`` fresh no-grad rollouts of the genome's sampler on train
        prompts drawn with ``seed``, or rows ``latent_rows`` of a fitness-latent
        file (``rae_fitness_latent_dir``) that an earlier backbone rolled out.
        Gates belong to genomes, not the backbone: they stay at ``state``'s
        values (1 when absent) and get no gradient.  ``anchor=False`` drops EAM's
        base-model term and its forward (``eam.eam_target``).
        """

        if self.config.rae_adapt_eam is None:
            raise ValueError("the shared-backbone step is EAM; set evaluation.rae_adapt_eam")
        import os
        import random
        import tempfile

        import torch
        from safetensors.torch import load_file, save_file

        from jello.adapters import eam as eam_module
        start = time.perf_counter()
        steps = resolve_denoising_steps(genome, context, self.config.denoising_steps)
        self._ensure_embeddings()
        generator = self._ensure_diffusion()
        if not (callable(getattr(generator, "eam_sample", None)) or callable(getattr(generator, "sample_latent_batch", None))):
            raise NotImplementedError("the shared-backbone step needs batched sampling (DiffusionBench RAE, MiniT2I)")
        if getattr(generator, "state_dir", None) is None and self.output_dir is not None:
            generator.state_dir = str(self.output_dir / "learned_states")
        self._apply_genome(genome, steps, learned_state=state, trainable=True)
        handle = getattr(generator, "_adapter_handle", None)
        if handle is None or not handle.spec.enabled:
            raise ValueError("the shared backbone is the block adapters; set rae_adapter_rank")
        for parameter in generator.loop_parameters():
            if parameter.ndim == 0:
                parameter.requires_grad_(False)
        parameters = eam_module.adapter_parameters(handle)
        for parameter in parameters.values():
            parameter.grad = None
        scorer = self._load_inner_scorer()
        embeddings, records = self._embeddings("train")
        conditionings = generator._conditioning_from_embeddings(embeddings, len(records))
        objective, grid_size = eam_module.eam_settings(self.config.rae_adapt_eam)
        initial = None
        if anchor:
            if getattr(self, "_eam_initial", None) is None:
                # The pretrained reference; the same for every genome.
                self._eam_initial = eam_module.snapshot_initial_adapters(handle)
            initial = self._eam_initial
        device = getattr(generator, "device", self.config.device)
        rollout_seconds = 0.0
        if latent_path is not None:
            stored = load_file(str(latent_path))
            take = torch.tensor([int(row) for row in latent_rows or ()], dtype=torch.int64)
            x1 = stored["latents"][take].float().to(device)
            position = {record.index: i for i, record in enumerate(records)}
            chosen = [position[int(index)] for index in stored["prompt_index"][take].tolist()]
        else:
            rng = random.Random(int(seed))
            pool = adaptation_prompt_indices(records, self.config)
            chosen = [pool[rng.randrange(len(pool))] for _ in range(int(rows))]
            image_seeds = [rng.randrange(2**31) for _ in chosen]
            rollout_start = time.perf_counter()
            if chosen:
                with torch.no_grad():
                    x1 = eam_module.eam_sample(generator, conditionings[chosen], image_seeds).float()
            rollout_seconds = time.perf_counter() - rollout_start
        if not chosen:
            raise ValueError("a shared-backbone shard needs at least one sample")
        generator_model = getattr(generator, "model", None)
        if hasattr(generator_model, "eval"):
            generator_model.eval()
        stats = eam_module.eam_latent_gradient(
            generator,
            scorer,
            conditionings[chosen],
            [records[i].prompt for i in chosen],
            x1,
            objective=objective,
            grid=eam_module.eam_t_grid(generator, grid_size),
            steps=steps,
            initial=initial,
            noise=torch.Generator().manual_seed(int(seed)),
            micro_batch=int(self.config.rae_adapt_micro_batch_size or len(chosen)),
        )
        gradients = {}
        for key, parameter in parameters.items():
            value = torch.zeros_like(parameter) if parameter.grad is None else parameter.grad
            gradients[key] = value.detach().to("cpu", torch.float32).contiguous()
            parameter.grad = None
        target = Path(grad_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        handle_fd, temporary = tempfile.mkstemp(prefix=".tmp-", suffix=".safetensors", dir=target.parent)
        os.close(handle_fd)
        try:
            save_file(gradients, temporary)
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return {
            "grad_path": str(target),
            "rows": len(chosen),
            "source": "rollout" if latent_path is None else "fitness_latents",
            "K": int(steps),
            **stats,
            "seconds": {"total": time.perf_counter() - start, "rollout": rollout_seconds},
        }

    def evaluate_many(
        self, genomes: Sequence[Any], context: Any
    ) -> tuple[EvaluationResult, ...]:
        """Evaluate genomes in deterministic input order on one device."""

        return tuple(self.evaluate(genome, context) for genome in genomes)

    def evaluate_reference(
        self, steps: int, split: str = "train", seed_offset: int = 0
    ) -> EvaluationResult:
        from jello.genome.representation import LoopGenome

        # The offset must match the one the candidates use on this split, or a
        # candidate and its own baseline are scored on different seeds and the
        # paired delta is meaningless.
        return self.evaluate(
            LoopGenome(num_blocks=self.config.num_blocks, loops=()),
            EvaluationContext(
                denoising_steps=int(steps),
                split=split,
                seed_offset=int(seed_offset),
            ),
        )


#: The evaluator was PixArt-only when this experiment started; the name is
#: kept so existing configs, runners, and tests keep working.
PixArtEvaluator = DiffusionEvaluator


__all__ = [
    "BlockCallMetrics",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_DTYPE",
    "DEFAULT_GUIDANCE_SCALE",
    "DEFAULT_RAE_DECODER_REPO",
    "DEFAULT_MODEL_WEIGHTS",
    "DEFAULT_PIPELINE_WEIGHTS",
    "DEFAULT_PROMPTS",
    "DEFAULT_REFERENCE_STEPS",
    "DummyEvaluator",
    "EvaluationConfig",
    "EvaluationContext",
    "EvaluationResult",
    "DiffusionEvaluator",
    "Evaluator",
    "PixArtEvaluator",
    "PromptRecord",
    "PromptSplit",
    "build_prompt_split",
    "compute_block_call_metrics",
    "genome_id",
    "loop_operations_by_timestep",
    "resolve_denoising_steps",
    "total_loop_count",
]
