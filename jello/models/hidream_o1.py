"""HiDream-O1-Image support for :mod:`jello`.

HiDream-O1-Image (``HiDream-ai/HiDream-O1-Image``, MIT) is Qwen3-VL-8B used as
a pixel-space diffusion transformer: 36 decoder layers (hidden 4096, 32 query /
8 K/V heads of 128, interleaved MRoPE), a bottleneck patch embed of raw 32x32
RGB patches (``x_embedder``), a single ``<|tms_token|>`` whose embedding is
replaced by a timestep embedding (``t_embedder1``), and a linear pixel head
(``final_layer2``) that predicts clean pixels.  One sequence is
``[ChatML prompt + <|boi_token|> | <|tms_token|> | H/32 * W/32 noisy patches]``.

Upstream's attention makes the prompt tokens (token type 0) attend *causally
among themselves only*, while the timestep and image tokens attend
bidirectionally to everything.  The prompt tokens' K/V therefore never depend
on the noisy image or the timestep, so -- exactly as for PixelUMM -- they are
prefilled once per prompt and cached, and every denoising call runs only the
``1 + H/32 * W/32`` generation tokens through the 36 layers.  The difference
from PixelUMM is that both token kinds share one set of weights (there is no
separate gen expert): the prefill therefore runs with every installed adapter
at its function-preserving initial value, so learned adapters act on the
generation tokens only and the cached text K/V stays valid under any learned
state (the PixelUMM gen-expert semantics).

This module subclasses :class:`~jello.models.pixelumm.PixelUMMImageGenerator`
and reuses its schedule compiler, damped loop executor, gate registry,
adapter plumbing, conditioning container and batching.  What it replaces:

* prompt prefill (manual causal pass capturing post-norm, post-RoPE K/V);
* the decoder layer (Qwen3-VL text layer, GQA, interleaved MRoPE);
* gen-token embedding (timestep token + ``x_embedder``) and the pixel head;
* MRoPE ids: the prompt occupies ``0..L-1``, the timestep token ``L`` and
  image patch ``(h, w)`` the fixed point ``(4096, 4096 + h, 4096 + w)``
  (upstream ``get_rope_index_fix_point``), independent of prompt length;
* terminal noise: ``noise_scale * randn(1, 3, H, W)`` from a CPU generator
  seeded with ``seed + 1``, patchified in ``(C p1 p2)`` order -- upstream
  ``generate_image(seed=seed)``;
* sampler: upstream's own scheduler object (``FlowUniPCMultistepScheduler``
  shift 3 for the full model; ``K`` steps = ``K`` model calls), velocity
  ``(z - x_pred) / max(sigma, 1e-3)`` with CFG on every call, and the sampler
  state rounded to the model dtype after every step as upstream does.

The upstream checkout is an external runtime dependency
(``hidream_code_path``); importing this module and the CPU tests never import
it or touch weights.

Config keys read by :class:`HiDreamO1ImageGenerator` (``getattr`` with defaults):

============================  ===========================================  ===============
key                           meaning                                      default
============================  ===========================================  ===============
``transformer_weights``       HF snapshot dir of HiDream-O1-Image          required
``hidream_code_path``         upstream checkout                            ``HiDream-O1-Image``
``hidream_scheduler``         ``unipc`` (full model) / ``flow_match``      ``unipc``
``hidream_timestep_shift``    scheduler shift                              3.0
``hidream_noise_scale``       terminal noise std                           8.0
``hidream_grad_checkpoint``   checkpoint every layer call when grad on     False
``hidream_split_cfg``         CFG as two passes instead of one batch       False
``hidream_fp32_state``        keep the sampler state float32 (not upstream) False
``hidream_fp8_weights``       ComfyUI fp8_scaled file -> frozen Fp8Linear  None (bf16)
``hidream_fp8_matmul``        fp8 matmuls where the file asks for them     True
``guidance_scale``            CFG scale (``<= 1`` disables CFG)            5.0
``denoising_steps``           ``K`` = model calls                          50
``height`` / ``width``        pixels, multiples of 32                      2048
``rae_adapter_*``             LoRA/NoRA spec; targets are relative to one  0 rank (off)
                              decoder layer (``self_attn.q_proj``, ...)
============================  ===========================================  ===============
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import pixelumm as _pixelumm
from . import scale_rae as _rae
from .pixelumm import (
    PixelUMMConditioning,
    PixelUMMImageGenerator,
    PixelUMMLoopSchedule,
    _ChunkContext,
    _add_upstream_path,
    _rotate_half,
    attention_backend,
)


DEFAULT_NUM_BLOCKS = 36
DEFAULT_NUM_STEPS = 50
DEFAULT_GUIDANCE_SCALE = 5.0
DEFAULT_TIMESTEP_SHIFT = 3.0
DEFAULT_NOISE_SCALE = 8.0
DEFAULT_RESOLUTION = 2048
DEFAULT_SCHEDULER = "unipc"
SCHEDULERS = ("unipc", "flow_match")
PATCH_SIZE = 32
PATCH_DIM = 3 * PATCH_SIZE * PATCH_SIZE
T_EPS = 1e-3
IMAGE_ROPE_FIX_POINT = 4096
BOI_TOKEN = "<|boi_token|>"
TMS_TOKEN = "<|tms_token|>"
TMS_TOKEN_ID = 151673
DEFAULT_CODE_PATH = "HiDream-O1-Image"
UPSTREAM_REPO = "https://github.com/HiDream-ai/HiDream-O1-Image"
UPSTREAM_COMMIT = "2c2d29ff729e48f33e41f49edfdbd81d5ac103b4"
HF_REPO_ID = "HiDream-ai/HiDream-O1-Image"
#: The seven linears of one Qwen3-VL text decoder layer.
DEFAULT_ADAPTER_TARGETS: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


# ---------------------------------------------------------------------------
# Torch-free helpers (CPU-tested)
# ---------------------------------------------------------------------------


def compile_schedule(
    genome: Any,
    num_inference_steps: int,
    *,
    num_blocks: int = DEFAULT_NUM_BLOCKS,
    **kwargs: Any,
) -> PixelUMMLoopSchedule:
    """Compile a static or call-specific genome over HiDream's 36 decoder layers.

    Same schedule artifact as PixelUMM: one genome per denoising call, and
    UniPC makes exactly ``K`` calls for ``K`` steps.
    """

    return _pixelumm.compile_schedule(
        genome, num_inference_steps, num_blocks=num_blocks, **kwargs
    )


def gen_position_ids(rope_start: int, grid_h: int, grid_w: int) -> list[list[int]]:
    """``[t, h, w]`` MRoPE ids of the gen tokens: timestep token, then the patches.

    ``rope_start`` is the number of prompt (AR) tokens, so the timestep token
    sits at text position ``rope_start``; patch ``(i, j)`` is at the fixed
    point ``(4096, 4096 + i, 4096 + j)`` regardless of the prompt.
    """

    rope = int(rope_start)
    t_axis, h_axis, w_axis = [rope], [rope], [rope]
    for i in range(int(grid_h)):
        for j in range(int(grid_w)):
            t_axis.append(IMAGE_ROPE_FIX_POINT)
            h_axis.append(IMAGE_ROPE_FIX_POINT + i)
            w_axis.append(IMAGE_ROPE_FIX_POINT + j)
    return [t_axis, h_axis, w_axis]


def validate_adapter_spec(spec: Any) -> None:
    """Adapters must name linears of one Qwen3-VL decoder layer; no AdaLN here."""

    if not spec.enabled:
        return
    if spec.adaln_offsets:
        raise ValueError(
            "rae_adapter_adaln_offsets is not supported on HiDream-O1: it has no "
            "AdaLN modulation to bias"
        )
    bad = [
        target
        for target in spec.targets
        if not (str(target).startswith("self_attn.") or str(target).startswith("mlp."))
    ]
    if bad:
        raise ValueError(
            "HiDream-O1 adapter targets are linears of one decoder layer "
            f"(for example {', '.join(DEFAULT_ADAPTER_TARGETS[:2])}, mlp.down_proj); got {bad}"
        )


def patchify(images: Any, patch: int = PATCH_SIZE) -> Any:
    """``(B, 3, H, W)`` -> ``(B, H/p * W/p, 3 * p * p)``, ``(C p1 p2)`` order (upstream)."""

    batch, channels, height, width = images.shape
    h, w = height // patch, width // patch
    out = images.reshape(batch, channels, h, patch, w, patch)
    return out.permute(0, 2, 4, 1, 3, 5).reshape(batch, h * w, channels * patch * patch)


def unpatchify(tokens: Any, grid_hw: tuple[int, int], patch: int = PATCH_SIZE) -> Any:
    """Inverse of :func:`patchify`: ``(B, h * w, 3 * p * p)`` -> ``(B, 3, H, W)``."""

    h, w = int(grid_hw[0]), int(grid_hw[1])
    batch = tokens.shape[0]
    out = tokens.reshape(batch, h, w, 3, patch, patch)
    return out.permute(0, 3, 1, 4, 2, 5).reshape(batch, 3, h * patch, w * patch)


def seeded_noise(
    seed: int, grid_hw: tuple[int, int], *, noise_scale: float = DEFAULT_NOISE_SCALE
) -> Any:
    """Upstream ``generate_image(seed=seed)`` terminal noise, patchified, float32."""

    import torch

    h, w = int(grid_hw[0]), int(grid_hw[1])
    generator = torch.Generator(device="cpu").manual_seed(int(seed) + 1)
    noise = float(noise_scale) * torch.randn(
        (1, 3, h * PATCH_SIZE, w * PATCH_SIZE), generator=generator
    )
    return patchify(noise)[0]


# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------


class _HiDreamChunkContext(_ChunkContext):
    """Chunk constants with Qwen3-VL interleaved-MRoPE tables (shared by all layers)."""

    def tables(self, layer_idx: int, which: str = "both") -> tuple[Any, ...]:
        del layer_idx  # one rotary embedding serves every layer
        cached = self._tables.get(0)
        if cached is None:
            import torch

            rotary = self.generator.text_model.rotary_emb
            dummy = torch.empty(0, dtype=self.generator.compute_dtype, device=self.pos_ids.device)
            # (B, 3, S) -> (3, B, S); cos/sin come back (B, S, hd) in the model dtype.
            cos, sin = rotary(dummy, self.pos_ids.permute(1, 0, 2))
            cached = (cos.unsqueeze(2), sin.unsqueeze(2))  # (B, S, 1, hd)
            self._tables[0] = cached
        if which == "both":
            return cached
        if which == "cond":
            return tuple(t[: self.rows] for t in cached)
        if which == "uncond":
            return tuple(t[self.rows :] for t in cached)
        raise ValueError(f"unknown row group {which!r}")


class HiDreamO1ImageGenerator(PixelUMMImageGenerator):
    """Lazy HiDream-O1-Image runtime implementing the loop evaluator protocol."""

    supports_loop_guidance = True
    uncond_prompt = " "

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self.code_path = str(getattr(config, "hidream_code_path", None) or DEFAULT_CODE_PATH)
        guidance = getattr(config, "guidance_scale", None)
        self.guidance_scale = float(DEFAULT_GUIDANCE_SCALE if guidance is None else guidance)
        self.timestep_shift = float(
            getattr(config, "hidream_timestep_shift", None) or DEFAULT_TIMESTEP_SHIFT
        )
        self.noise_scale = float(getattr(config, "hidream_noise_scale", None) or DEFAULT_NOISE_SCALE)
        self.scheduler_name = str(
            getattr(config, "hidream_scheduler", None) or DEFAULT_SCHEDULER
        ).lower()
        if self.scheduler_name not in SCHEDULERS:
            raise ValueError(
                f"hidream_scheduler must be one of {SCHEDULERS}, got {self.scheduler_name!r}"
            )
        self.grad_checkpoint = bool(getattr(config, "hidream_grad_checkpoint", False))
        self.split_cfg = bool(getattr(config, "hidream_split_cfg", False))
        self.fp32_state = bool(getattr(config, "hidream_fp32_state", False))
        fp8 = getattr(config, "hidream_fp8_weights", None)
        self.fp8_weights = str(fp8) if fp8 else None
        self.fp8_matmul = bool(getattr(config, "hidream_fp8_matmul", True))
        self.fp8_info: dict[str, Any] | None = None
        self.height = int(getattr(config, "height", None) or DEFAULT_RESOLUTION)
        self.width = int(getattr(config, "width", None) or DEFAULT_RESOLUTION)
        self.num_inference_steps = int(
            getattr(config, "denoising_steps", None) or DEFAULT_NUM_STEPS
        )
        # CFG on every call (upstream has no guidance interval) and no
        # understanding-expert offload: the text weights are the gen weights.
        self.cfg_interval = (-1.0, float("inf"))
        self.offload_und = False
        self.processor: Any | None = None

    # -- model structure -------------------------------------------------------

    def _validate_adapters(self, spec: Any) -> None:
        validate_adapter_spec(spec)

    def _gen_device(self) -> Any:
        return self.model.model.x_embedder.proj1.weight.device

    @property
    def text_model(self) -> Any:
        return self.model.model.language_model

    @property
    def layers(self) -> Any:
        return self.text_model.layers

    @property
    def compute_dtype(self) -> Any:
        import torch

        if self.model is None:
            return torch.bfloat16
        return self.model.model.x_embedder.proj1.weight.dtype

    def _kv_groups(self, layer_idx: int) -> int:
        return int(self.layers[layer_idx].self_attn.num_key_value_groups)

    def _grid(self, height: int | None, width: int | None) -> tuple[int, int]:
        h_px = int(height if height else self.height)
        w_px = int(width if width else self.width)
        if h_px % PATCH_SIZE or w_px % PATCH_SIZE or h_px <= 0 or w_px <= 0:
            raise ValueError(f"image size {(h_px, w_px)} must be a positive multiple of {PATCH_SIZE}")
        return h_px // PATCH_SIZE, w_px // PATCH_SIZE

    def _patch_dim(self) -> int:
        return PATCH_DIM

    def _unit_image(self, pixels: Any, grid_hw: tuple[int, int]) -> Any:
        return (unpatchify(pixels.float(), grid_hw).clamp(-1, 1) + 1) / 2

    def _initial_noise(self, seeds: Sequence[int], grid_hw: tuple[int, int], device: Any) -> Any:
        import torch

        rows = [seeded_noise(int(seed), grid_hw, noise_scale=self.noise_scale) for seed in seeds]
        if not rows:
            return torch.empty(0, grid_hw[0] * grid_hw[1], PATCH_DIM, device=device)
        return torch.stack(rows, dim=0).to(device)

    # -- lifecycle -------------------------------------------------------------

    def _upstream(self) -> Any:
        _add_upstream_path(self.code_path)
        try:
            from models import qwen3_vl_transformers
        except ImportError as exc:
            raise ImportError(
                "HiDream-O1 upstream runtime is unavailable. Clone "
                f"{UPSTREAM_REPO} (commit {UPSTREAM_COMMIT[:7]}) and set "
                "evaluation.hidream_code_path to it; it needs transformers==4.57.1, "
                "diffusers and einops."
            ) from exc
        return qwen3_vl_transformers

    def _load_model(self) -> Any:
        if self.model is not None:
            return self.model
        import torch
        from transformers import AutoProcessor

        if not self.checkpoint_path:
            raise ValueError(
                "HiDream-O1 needs evaluation.transformer_weights (the local "
                f"snapshot of {HF_REPO_ID})"
            )
        torch.set_float32_matmul_precision(self.matmul_precision)
        upstream = self._upstream()
        dtype = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }[self.dtype_name.lower()]
        model = upstream.Qwen3VLForConditionalGeneration.from_pretrained(
            str(self.checkpoint_path), torch_dtype=dtype
        )
        model.eval()
        model.requires_grad_(False)
        # Text-to-image never touches the vision tower or the LM head (~1.2B
        # parameters); keep them on the CPU.
        model.to(self.device)
        model.model.visual.to("cpu")
        model.lm_head.to("cpu")
        if self.fp8_weights:
            from .fp8_linear import install_fp8_linears

            self.fp8_info = install_fp8_linears(
                model, self.fp8_weights, fp8_matmul=self.fp8_matmul, skip_prefixes=("model.visual.",)
            )
            torch.cuda.empty_cache()
            print(f"HIDREAM_FP8 {self.fp8_weights}: {self.fp8_info}", flush=True)
        processor = AutoProcessor.from_pretrained(str(self.checkpoint_path))
        tokenizer = getattr(processor, "tokenizer", processor)
        tms = tokenizer.convert_tokens_to_ids(TMS_TOKEN)
        if int(tms) != int(model.model.tms_token_id):
            raise RuntimeError(
                f"tokenizer maps {TMS_TOKEN} to {tms}, model expects {model.model.tms_token_id}"
            )
        if int(model.model.patch_size) != PATCH_SIZE:
            raise RuntimeError(f"expected patch size {PATCH_SIZE}, model has {model.model.patch_size}")
        if len(model.model.language_model.layers) != DEFAULT_NUM_BLOCKS:
            raise RuntimeError(
                f"expected {DEFAULT_NUM_BLOCKS} decoder layers, got "
                f"{len(model.model.language_model.layers)}"
            )
        self.model = model
        self.processor = processor
        self.tokenizer = tokenizer
        return model

    def encode_video_prompts(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("HiDream-O1-Image has no video path")

    def generate_videos(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("HiDream-O1-Image has no video path")

    # -- prompt prefill ----------------------------------------------------------

    def prompt_token_ids(self, prompt: str) -> list[int]:
        """AR (causal) token ids of upstream ``build_t2i_text_sample``: ChatML + ``<|boi_token|>``."""

        messages = [{"role": "user", "content": str(prompt)}]
        text = (
            self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            + BOI_TOKEN
            + TMS_TOKEN
        )
        ids = list(self.tokenizer.encode(text, add_special_tokens=False))
        if not ids or int(ids[-1]) != int(self.model.model.tms_token_id):
            raise RuntimeError("tokenized prompt does not end with the timestep token")
        return ids[:-1]

    @contextmanager
    def _frozen_adapters(self):
        """Run with every adapter at its function-preserving start, then restore."""

        handle = self._adapter_handle
        if handle is None or not handle.spec.enabled:
            yield
            return
        snapshot = handle.state_tensors()
        handle.reset()
        try:
            yield
        finally:
            handle.load_tensors(snapshot, strict=True)

    def _qkv(self, layer_idx: int, normalized: Any, tables: tuple[Any, Any]) -> tuple[Any, Any, Any]:
        """Upstream ``Qwen3VLTextAttention`` projections, QK-norm and RoPE; ``(B, S, H, hd)``."""

        attn = self.layers[layer_idx].self_attn
        batch, tokens, _ = normalized.shape
        head_dim = attn.head_dim
        query = attn.q_norm(attn.q_proj(normalized).view(batch, tokens, -1, head_dim))
        key = attn.k_norm(attn.k_proj(normalized).view(batch, tokens, -1, head_dim))
        value = attn.v_proj(normalized).view(batch, tokens, -1, head_dim)
        cos, sin = tables
        query = (query * cos) + (_rotate_half(query) * sin)
        key = (key * cos) + (_rotate_half(key) * sin)
        dtype = self.compute_dtype
        return query.to(dtype), key.to(dtype), value.to(dtype)

    def _mlp_residual(self, layer_idx: int, hidden: Any) -> Any:
        layer = self.layers[layer_idx]
        return hidden + layer.mlp(layer.post_attention_layernorm(hidden))

    def prefill_ids(self, ids: Sequence[int]) -> tuple[Any, Any, int]:
        """Causal pass over the AR tokens; CPU ``(keys, values, num_ar)``.

        Keys/values are ``(num_layers, L, Hkv, hd)``, post-QK-norm and
        post-RoPE, i.e. what upstream's generation tokens attend to.
        """

        import torch
        import torch.nn.functional as F

        device = self.torch_device
        input_ids = torch.tensor([list(ids)], dtype=torch.long, device=device)
        length = int(input_ids.shape[1])
        keys, values = [], []
        with torch.no_grad(), self._frozen_adapters(), self._autocast():
            hidden = self.text_model.embed_tokens(input_ids)
            positions = torch.arange(length, device=device).view(1, 1, -1).expand(3, 1, -1)
            cos, sin = self.text_model.rotary_emb(hidden, positions)
            tables = (cos.unsqueeze(2), sin.unsqueeze(2))
            for layer_idx, layer in enumerate(self.layers):
                query, key, value = self._qkv(layer_idx, layer.input_layernorm(hidden), tables)
                keys.append(key[0])
                values.append(value[0])
                n_rep = self._kv_groups(layer_idx)
                attended = F.scaled_dot_product_attention(
                    query.transpose(1, 2),
                    key.repeat_interleave(n_rep, dim=2).transpose(1, 2),
                    value.repeat_interleave(n_rep, dim=2).transpose(1, 2),
                    is_causal=True,
                ).transpose(1, 2).reshape(1, length, -1)
                hidden = hidden + layer.self_attn.o_proj(attended)
                hidden = self._mlp_residual(layer_idx, hidden)
        return (
            torch.stack(keys, dim=0).detach().cpu(),
            torch.stack(values, dim=0).detach().cpu(),
            length,
        )

    def _prefill_prompt(self, prompt: str) -> tuple[Any, Any, int]:
        return self.prefill_ids(self.prompt_token_ids(prompt))

    def encode_prompts(self, prompts: Sequence[str], *, batch_size: int | None = None) -> Mapping[str, Any]:
        # Install the adapters before the first prefill: NoRA residualises the
        # base weights, and every cached prompt must see the same (reset) weights.
        self._load_model()
        self._ensure_adapters()
        return super().encode_prompts(prompts, batch_size=batch_size)

    # -- gen forward -----------------------------------------------------------

    def gen_position_ids(self, rope_start: int, grid_h: int, grid_w: int) -> Any:
        key = (int(rope_start), int(grid_h), int(grid_w))
        cached = self._rope_cache.get(key)
        if cached is None:
            import torch

            cached = torch.tensor(gen_position_ids(*key), dtype=torch.long)
            self._rope_cache[key] = cached
        return cached

    def _gen_layer(self, layer_idx: int, hidden: Any, ctx: Any, which: str = "both") -> Any:
        """One upstream ``Qwen3VLTextDecoderLayer`` on the gen tokens only."""

        layer = self.layers[layer_idx]
        query, key, value = self._qkv(
            layer_idx, layer.input_layernorm(hidden), ctx.tables(layer_idx, which)
        )
        attended = self._attend(layer_idx, query, key, value, ctx, which)
        hidden = hidden + layer.self_attn.o_proj(attended)
        return self._mlp_residual(layer_idx, hidden)

    def _embed_tokens(self, x: Any, t_value: float, ctx: Any) -> Any:
        """``[t_embedder1(1 - sigma) | x_embedder(x)]`` for every row of ``x``."""

        import torch

        inner = self.model.model
        dtype = self.compute_dtype
        # Upstream: ``1.0 - step_t.float() / 1000.0`` in float32.
        timestep = 1.0 - torch.full((x.shape[0],), float(t_value), dtype=torch.float32, device=x.device)
        t_emb = inner.t_embedder1(timestep).to(dtype)
        patches = inner.x_embedder(x.to(dtype)).to(dtype)
        return torch.cat([t_emb[:, None, :], patches], dim=1)

    def _predict_pixels(self, state: Any, ctx: Any) -> Any:
        """``final_layer2(norm(h))`` on the image tokens (the timestep token is dropped)."""

        inner = self.model.model
        return inner.final_layer2(self.text_model.norm(state))[:, 1:]

    def _velocity(self, x: Any, t_value: float, call_index: int, ctx: Any) -> Any:
        """``(z - x_pred) / max(sigma, 1e-3)``, CFG-combined: upstream's ``-v_guided``."""

        predicted, use_cfg, rows = self._gen_prediction(x, t_value, call_index, ctx)
        scale = max(float(t_value), T_EPS)
        if not use_cfg:
            return (x.float() - predicted) / scale
        v_cond = (x.float() - predicted[:rows]) / scale
        v_uncond = (x.float() - predicted[rows:]) / scale
        return v_uncond + self.guidance_scale * (v_cond - v_uncond)

    def build_scheduler(self, steps: int | None = None) -> Any:
        """Upstream ``build_scheduler`` for the configured sampler (fresh state)."""

        steps = int(self.num_inference_steps if steps is None else steps)
        _add_upstream_path(self.code_path)
        if self.scheduler_name == "unipc":
            from models.fm_solvers_unipc import FlowUniPCMultistepScheduler

            scheduler = FlowUniPCMultistepScheduler(
                use_dynamic_shifting=False, shift=self.timestep_shift
            )
        else:
            from diffusers import FlowMatchEulerDiscreteScheduler

            scheduler = FlowMatchEulerDiscreteScheduler(
                num_train_timesteps=1000, shift=self.timestep_shift
            )
        scheduler.set_timesteps(steps, device=self.torch_device)
        if len(scheduler.timesteps) != steps:
            raise RuntimeError(
                f"{self.scheduler_name} scheduler made {len(scheduler.timesteps)} timesteps for {steps} steps"
            )
        return scheduler

    def call_sigmas(self, steps: int | None = None) -> tuple[float, ...]:
        """Noise level ``sigma`` seen by each of the ``K`` model calls."""

        import torch

        scheduler = self.build_scheduler(steps)
        return tuple(
            float(t) for t in (scheduler.timesteps.float() / 1000.0).to(torch.float32).cpu().tolist()
        )

    def _denoise(self, cond: PixelUMMConditioning, noise: Any, grid_hw: tuple[int, int]) -> Any:
        import torch

        schedule = self._active_schedule()
        steps = int(self.num_inference_steps)
        if schedule.num_inference_steps != steps:
            raise ValueError(
                f"installed schedule has {schedule.num_inference_steps} calls but "
                f"num_inference_steps={steps}"
            )
        h, w = grid_hw
        ctx = _HiDreamChunkContext(
            self,
            cond,
            grid_hw=grid_hw,
            need_uncond=self.guidance_scale > 1.0,
            num_tokens=1 + h * w,
            position_fn=lambda rope: self.gen_position_ids(rope, h, w),
        )
        scheduler = self.build_scheduler(steps)
        state_dtype = torch.float32 if self.fp32_state else self.compute_dtype
        z = noise.to(state_dtype)
        for call_index, step_t in enumerate(scheduler.timesteps):
            sigma = float((step_t.float() / 1000.0).item())
            velocity = self._velocity(z, sigma, call_index, ctx)
            z = scheduler.step(velocity.float(), step_t, z.float(), return_dict=False)[0].to(state_dtype)
        return z.float()

    # -- bookkeeping -----------------------------------------------------------

    def resolved_state_dir(self) -> Path:
        if self.state_dir:
            return Path(self.state_dir)
        import tempfile

        root = Path(tempfile.gettempdir()) / "jello_hidream_o1_learned_states"
        root.mkdir(parents=True, exist_ok=True)
        return root

    def provenance(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "backend": "hidream_o1",
            "upstream_dependency": UPSTREAM_REPO,
            "upstream_commit": UPSTREAM_COMMIT,
            "checkpoint_path": None if self.checkpoint_path is None else str(self.checkpoint_path),
            "checkpoint_hf_repo": HF_REPO_ID,
            "dtype": self.dtype_name,
            "attention_backend": attention_backend(),
            "gen_forward": "jello_cached_text_kv_sdpa",
            "num_blocks": DEFAULT_NUM_BLOCKS,
            "sampling": f"upstream_{self.scheduler_name}",
            "timestep_shift": self.timestep_shift,
            "noise_scale": self.noise_scale,
            "guidance_scale": self.guidance_scale,
            "uncond_prompt": self.uncond_prompt,
            "num_inference_steps": self.num_inference_steps,
            "actual_denoising_calls": self.actual_denoising_calls,
            "resolution": [self.height, self.width],
            "loop_guidance": self.loop_guidance,
            "loop_guidance_plain_block_calls": self.loop_guidance_plain_block_calls(),
            "matmul_precision": self.matmul_precision,
            "grad_checkpoint": self.grad_checkpoint,
            "split_cfg": self.split_cfg,
            "sampler_state_dtype": "float32" if self.fp32_state else "model",
            **(
                {
                    "fp8_weights": self.fp8_weights,
                    "fp8_matmul": self.fp8_matmul,
                }
                if self.fp8_weights
                else {}
            ),
            "loop_step_rule": list(_rae.loop_step_rule()),
            "compute_kind": "estimated_block_traversals",
            "compute_note": (
                "Exact decoder-layer calls on the 1 + H/32 * W/32 gen tokens "
                "(CFG doubles rows, not calls); the prompt prefill is cached "
                "and not counted. UniPC makes exactly K calls for K steps."
            ),
        }
        if self.adapter_spec.enabled:
            info.update(
                adapter=self.adapter_spec.to_dict(),
                adapter_param_dtype="float32",
                adapter_targets_expert="gen_tokens_only",
            )
        return info


__all__ = [
    "DEFAULT_ADAPTER_TARGETS",
    "DEFAULT_GUIDANCE_SCALE",
    "DEFAULT_NUM_BLOCKS",
    "DEFAULT_NUM_STEPS",
    "DEFAULT_TIMESTEP_SHIFT",
    "HF_REPO_ID",
    "HiDreamO1ImageGenerator",
    "UPSTREAM_COMMIT",
    "compile_schedule",
    "gen_position_ids",
    "patchify",
    "seeded_noise",
    "unpatchify",
    "validate_adapter_spec",
]
