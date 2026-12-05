"""MiniT2I pixel-space MMJiT with differentiable sampling and inherited state.

Only the joint image/text blocks are indexed by the genome. The T5 encoder
and two text preamble blocks stay outside the looped stack. Runtime code and
weights are loaded lazily from a pinned, MIT-licensed upstream release.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from jello.adapters import lora as rae_adapter
from .raev2 import DiffusionBenchRaeImageGenerator, TextConditioning
from .pixelumm import PixelUMMImageGenerator, execute_program, loop_gate_key
from .scale_rae import RaeImageGenerator, _as_genome
from .scale_rae import compile_schedule as _compile_schedule
from jello.genome.representation import LoopGenome
from jello.genome.topology import canonical_model_id

HF_REPO = "MiniT2I/MiniT2I"
HF_REVISION = "5b4da2870d1554992670d1005567e9d55b1b37bb"
MODEL_DIRS = {"minit2i_b16": "minit2i-b-16", "minit2i_l16": "minit2i-l-16"}
BLOCK_COUNTS = {"minit2i_b16": 17, "minit2i_l16": 23}
ADAPTER_TARGETS = (
    "img_qkv",
    "txt_qkv",
    "img_attn_proj",
    "txt_attn_proj",
    "img_mlp.w1",
    "img_mlp.w2",
    "img_mlp.w3",
    "txt_mlp.w1",
    "txt_mlp.w2",
    "txt_mlp.w3",
)


def compile_schedule(genome, num_inference_steps, **kwargs):
    genome = _as_genome(genome)
    kwargs.setdefault("num_blocks", genome.num_blocks)
    return _compile_schedule(genome, num_inference_steps, **kwargs)


def load_runtime(root, revision):
    """Import the reviewed upstream implementation, without downloading weights."""
    if Path(root).is_dir():
        path = Path(root) / "pipeline.py"
    else:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(root, "pipeline.py", revision=revision))
    module_name = "_loop_dit_minit2i_" + hashlib.sha256(path.read_bytes()).hexdigest()
    if module_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(module_name, None)
            raise
    return sys.modules[module_name]


def _sdpa_joint_forward(self, x, txt, vec):
    """Upstream DoubleStreamDiTBlock.forward with fused attention."""
    import torch
    import torch.nn.functional as F

    b, li, _ = x.shape
    lt = txt.shape[1]
    qkv_i = self.img_qkv(self.img_norm1(x)).reshape(b, li, 3, self.num_heads, self.head_dim)
    qkv_t = self.txt_qkv(self.txt_norm1(txt)).reshape(b, lt, 3, self.num_heads, self.head_dim)
    q_i, k_i, v_i = qkv_i[:, :, 0], qkv_i[:, :, 1], qkv_i[:, :, 2]
    q_t, k_t, v_t = qkv_t[:, :, 0], qkv_t[:, :, 1], qkv_t[:, :, 2]
    q_i, k_i = self.q_norm(q_i), self.k_norm(k_i)
    q_t, k_t = self.q_norm(q_t), self.k_norm(k_t)
    q = self.rope(torch.cat([q_t, q_i], dim=1), txt_len=lt)
    k = self.rope(torch.cat([k_t, k_i], dim=1), txt_len=lt)
    v = torch.cat([v_t, v_i], dim=1)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)
    x = x + self.img_attn_proj(out[:, lt:].reshape(b, li, -1))
    txt = txt + self.txt_attn_proj(out[:, :lt].reshape(b, lt, -1))
    x = x + self.img_mlp(self.img_norm2(x))
    txt = txt + self.txt_mlp(self.txt_norm2(txt))
    return x, txt


def _sdpa_text_forward(self, txt):
    """Upstream PlainTextTransformerBlock.forward with fused attention."""
    import torch.nn.functional as F

    b, length, _ = txt.shape
    qkv = self.qkv(self.norm1(txt)).reshape(b, length, 3, self.num_heads, self.head_dim)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    q = self.rope(self.q_norm(q))
    k = self.rope(self.k_norm(k))
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2).reshape(b, length, -1)
    txt = txt + self.attn_proj(out)
    txt = txt + self.mlp(self.norm2(txt))
    return txt


_SDPA_FORWARDS = {
    "DoubleStreamDiTBlock": _sdpa_joint_forward,
    "PlainTextTransformerBlock": _sdpa_text_forward,
}


def use_fused_attention(net):
    """Bind fused-attention forwards to this network's blocks only (not the class)."""
    import types

    patched = 0
    for module in net.modules():
        forward = _SDPA_FORWARDS.get(type(module).__name__)
        if forward is not None:
            module.forward = types.MethodType(forward, module)
            patched += 1
    if not patched:
        raise ValueError("no MiniT2I attention blocks found to patch")
    return patched


def looped_forward(
    net,
    img,
    t,
    context,
    attn_mask,
    genome,
    pos_embed,
    *,
    loop_damping="block",
    gate_fn=None,
    grad_checkpoint=False,
):
    """Upstream MMJiT.forward, looping both streams together with shared weights."""
    import torch

    if not genome.loops:
        # Preserve the exact upstream baseline (including matmul layouts).
        if grad_checkpoint and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint

            return checkpoint(net, img, t, context, attn_mask, use_reentrant=False)
        return net(img, t, context, attn_mask)
    context = torch.where(
        attn_mask.to(context.device)[:, :, None] > 0.5,
        context,
        net.mask_token.to(dtype=context.dtype),
    )
    x = net.img_embedder(img)
    x = x + pos_embed(net.cfg.hidden_size, net.latent_img_size, x.device, x.dtype)[None]
    txt = net.txt_embedder(context.to(dtype=net.txt_embedder.weight.dtype))
    vec = net.t_embedder(t) + net.pooled_embedder(
        context.mean(dim=1).to(dtype=net.pooled_embedder.weight.dtype)
    )
    for block in net.txt_preamble_blocks:
        txt = block(txt)
    txt_len = txt.shape[1]

    def call(i, state):
        def forward(value):
            image, text = net.double_blocks[i](
                value[:, txt_len:], value[:, :txt_len], vec
            )
            return torch.cat([text, image], dim=1)

        if grad_checkpoint and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint

            return checkpoint(forward, state, use_reentrant=False)
        return forward(state)

    state = execute_program(
        torch.cat([txt, x], dim=1),
        genome,
        call,
        loop_damping=loop_damping,
        gate_fn=gate_fn,
    )
    return net.unpatchify(net.final_layer(state, vec)[:, txt_len:])


def euler_sample(noise, velocity_fn, num_steps):
    """Match upstream's 0->1 Euler grid, including the model dtype of time."""
    import torch

    if num_steps < 1:
        raise ValueError("MiniT2I needs at least one denoising step")
    grid = torch.linspace(0, 1, num_steps + 1, device=noise.device, dtype=noise.dtype)
    x = noise
    for i in range(num_steps):
        t = grid[i].expand(len(x))
        x = x + (grid[i + 1] - grid[i]) * velocity_fn(x, t, i)
    return x


class MiniT2IImageGenerator(RaeImageGenerator):
    """Shared evaluator/gate/adapter protocol with a pixel-space sampler."""

    supports_loop_guidance = False
    native_image_size = 512
    loop_parameters = PixelUMMImageGenerator.loop_parameters
    loop_gates = PixelUMMImageGenerator.loop_gates
    _conditioning_from_embeddings = (
        DiffusionBenchRaeImageGenerator._conditioning_from_embeddings
    )
    generate_images = DiffusionBenchRaeImageGenerator.generate_images

    def __init__(self, config):
        super().__init__(config)
        self.model_key = canonical_model_id(config.model_name)
        self.revision = config.minit2i_revision
        self.attention = getattr(config, "minit2i_attention", "upstream")
        self.root = str(config.transformer_weights or HF_REPO)
        if self.model_key not in MODEL_DIRS:
            raise ValueError(f"unsupported MiniT2I model {config.model_name!r}")
        if config.num_blocks != BLOCK_COUNTS[self.model_key]:
            raise ValueError("MiniT2I num_blocks must match the joint-block stack")
        if (config.height, config.width) != (512, 512):
            raise ValueError("released MiniT2I checkpoints require 512x512 images")
        if self.adapter_spec.adaln_offsets:
            raise ValueError("MiniT2I has no AdaLN; use linear adapters")
        if self.loop_guidance not in (None, 1.0):
            raise ValueError("MiniT2I does not support rae_loop_guidance")
        if str(config.dtype) not in ("float32", "fp32", "bfloat16", "bf16"):
            raise ValueError("MiniT2I supports float32 or bfloat16")
        self._gates = {}
        self._trainable = False
        self.actual_denoising_calls = self.num_inference_steps
        self._runtime = None
        # A list while the evaluator wants the final samples of the images it is generating
        # (``rae_fitness_latent_dir``); each batch appends fp16 CPU rows in EAM space.
        self.latent_sink = None

    def _load_model(self):
        if self.model is None:
            import torch

            self._runtime = load_runtime(self.root, self.revision)
            dtype = (
                torch.bfloat16
                if str(self.config.dtype) in ("bf16", "bfloat16")
                else torch.float32
            )
            self.model = (
                self._runtime.MiniT2IMMJiTModel.from_pretrained(
                    self.root,
                    subfolder=MODEL_DIRS[self.model_key] + "/transformer",
                    revision=self.revision,
                    torch_dtype=dtype,
                )
                .to(self.device)
                .eval()
                .requires_grad_(False)
            )
            if self.attention == "sdpa":
                use_fused_attention(self.model)
            cfg = self.model.mmjit_config
            if (
                len(self.model.model.net.double_blocks) != self.config.num_blocks
                or cfg.prediction != "x"
                or cfg.sampler != "euler"
                or cfg.hidden_size != cfg.txt_hidden_size
                or cfg.image_size != 512
                or cfg.in_channels != 3
            ):
                raise ValueError(
                    "MiniT2I checkpoint architecture differs from the released model"
                )
        return self.model

    def create_encoder_pipeline(self):
        if self.encoder_pipeline is None:
            self._load_model()
            import torch
            from transformers import AutoTokenizer, T5EncoderModel

            name = self.model.mmjit_config.llm
            self.tokenizer = AutoTokenizer.from_pretrained(name)
            self.encoder_pipeline = T5EncoderModel.from_pretrained(
                name, torch_dtype=torch.float32
            ).to(self.device)
            self.encoder_pipeline.eval().requires_grad_(False)

    def free_encoder_pipeline(self):
        self.encoder_pipeline = None

    def encode_prompts(self, prompts, *, batch_size=None):
        import torch

        prompts = tuple(map(str, prompts))
        missing = list(
            dict.fromkeys(
                p for p in prompts if p not in self._prompt_conditioning_cache
            )
        )
        if missing:
            self.create_encoder_pipeline()
            chunk = max(1, int(batch_size or 8))
            for start in range(0, len(missing), chunk):
                batch = missing[start : start + chunk]
                tokens = self.tokenizer(
                    batch,
                    return_tensors="pt",
                    padding="max_length",
                    truncation=True,
                    max_length=self.model.mmjit_config.prompt_length,
                )
                mask = tokens.attention_mask.to(self.device)
                with torch.no_grad():
                    text = self.encoder_pipeline(
                        input_ids=tokens.input_ids.to(self.device), attention_mask=mask
                    ).last_hidden_state
                for i, prompt in enumerate(batch):
                    self._prompt_conditioning_cache[prompt] = TextConditioning(
                        text[i : i + 1].detach().cpu(), mask[i : i + 1].detach().cpu()
                    )
        values = [self._prompt_conditioning_cache[p] for p in prompts]
        return {
            "prompts": prompts,
            "conditionings": TextConditioning(
                torch.cat([v.context for v in values]),
                torch.cat([v.attn_mask for v in values]),
            )
            if values
            else None,
        }

    def create_diffusion_pipeline(self):
        self.diffusion_pipeline = SimpleNamespace(transformer=self._load_model())
        return self.diffusion_pipeline

    def _ensure_adapters(self):
        import torch

        if self._adapter_handle is None:
            self._adapter_handle = rae_adapter.install_block_adapters(
                self.model.model.net.double_blocks,
                self.adapter_spec,
                param_dtype=torch.float32,
                basis_dir=self.resolved_state_dir() / "nora_basis",
            )
        return self._adapter_handle

    def set_loop_schedule(self, schedule, *, trainable=False, learned_state=None):
        import torch

        self.create_diffusion_pipeline()
        if schedule.num_blocks != self.config.num_blocks:
            raise ValueError("MiniT2I schedule must index the joint-block stack")
        self.model.requires_grad_(False)
        gates, path, sha = rae_adapter.split_state(learned_state)
        handle = self._ensure_adapters()
        if handle.spec.enabled:
            if path:
                if learned_state.get("adapter") != handle.spec.to_dict():
                    raise ValueError("inherited adapter spec does not match this run")
                handle.load_tensors(self._adapter_tensors(path, sha), strict=True)
            else:
                handle.reset()
            handle.set_trainable(trainable)
            handle.set_enabled(True)
        self._gates = {}
        for step, genome in enumerate(schedule.step_genomes):
            for loop in genome.loops:
                key = loop_gate_key(step, loop, static=schedule.is_static)
                if key not in self._gates:
                    self._gates[key] = torch.nn.Parameter(
                        torch.tensor(
                            float(gates.get(key, 1.0)),
                            device=self.device,
                            dtype=torch.float32,
                        ),
                        requires_grad=trainable,
                    )
        self._schedule = schedule
        self._trainable = trainable
        self.num_inference_steps = schedule.num_inference_steps
        self.actual_denoising_calls = schedule.num_inference_steps

    def _velocity(self, x, t, step, conditioning, genome=None):
        """One (CFG) call; ``genome`` overrides the installed schedule's (gates off)."""
        import torch

        schedule = self._schedule
        installed = genome is None
        if installed:
            genome = (
                schedule.genome_at(step) if schedule else LoopGenome(self.config.num_blocks)
            )

        def gate(_, loop):
            return self._gates[
                loop_gate_key(step, loop, static=schedule.is_static)
            ].clamp(0, 2)

        text = conditioning.context.to(dtype=x.dtype)
        mask = conditioning.attn_mask.to(dtype=x.dtype)
        xx, tt = torch.cat([x, x]), torch.cat([t, t])
        clean = looped_forward(
            self.model.model.net,
            xx,
            tt,
            torch.cat([text, text]),
            torch.cat([mask, torch.zeros_like(mask)]),
            genome,
            self._runtime.get_2d_sincos_pos_embed,
            loop_damping=schedule.loop_damping if schedule else "block",
            gate_fn=gate if schedule and installed else None,
            grad_checkpoint=self._trainable and self.grad_checkpoint,
        )
        velocity = (clean - xx) / (1 - tt[:, None, None, None]).clamp(min=0.001)
        cond, uncond = velocity.chunk(2)
        lo, hi = self.model.mmjit_config.cfg_interval
        scale = torch.where((t >= lo) & (t <= hi), self.guidance_scale, 1.0).to(
            velocity.dtype
        )
        return uncond + (cond - uncond) * scale[:, None, None, None]

    def generate_image_tensor_batch(self, conditionings, seeds):
        image = self._sample(conditionings, seeds)
        if self.latent_sink is not None:
            import torch

            self.latent_sink.append((image.detach().float() / 2).to("cpu", torch.float16))
        # Match upstream's clamp/scale/offset, retaining gradients before PIL quantization.
        return (image.clamp(-1, 1) * 127.5 + 128.0).clamp(0, 255).float() / 255

    def _sample(self, conditionings, seeds):
        """Final pixel-space samples of the installed schedule (before clamping)."""
        import torch

        self.create_diffusion_pipeline()
        if not seeds or len(conditionings) != len(seeds):
            raise ValueError("one seed per nonempty conditioning row is required")
        dtype = next(self.model.parameters()).dtype
        noise = torch.cat(
            [
                torch.randn(
                    (1, 3, 512, 512),
                    device=self.device,
                    dtype=dtype,
                    generator=torch.Generator(device=self.device).manual_seed(
                        int(seed)
                    ),
                )
                * 2
                for seed in seeds
            ]
        )
        conditioning = conditionings.to(self.device)
        return euler_sample(
            noise,
            lambda x, t, i: self._velocity(x, t, i, conditioning),
            self.num_inference_steps,
        )

    # -- Efficient Adjoint Matching (eam.py) --------------------------------------------
    # EAM space is y = x / 2: the sampler's noise has std 2, so y_t = t y1 + (1 - t) eps with unit
    # eps.  MiniT2I's own t is already EAM's (1 = data), and EAM's velocity v = eps - y1 is minus
    # half the sampler's dx/dt.  Calls sit at t_i = i / K on a uniform grid.

    # The velocity is (x_hat - x) / (1 - t), so its parameter Jacobian grows as 1 / (1 - t): on the
    # full grid the adapter gradient norm at t = 0.999 was ~250x that at t <= 0.8 (8250 vs 12-35, real
    # model, 2026-11-03) and a few near-data samples set every clipped step.  EAM times stop at 0.95,
    # inside the sampler's range (K21's last call is at t = 0.952; the search's K floor is 20).
    EAM_T_MAX = 0.95

    def eam_t_grid(self, count):
        import torch

        grid = torch.linspace(0, 1, int(count) + 1, dtype=torch.float64)[1:-1]
        return grid[grid <= self.EAM_T_MAX]

    def eam_call_indices(self, t, steps):
        return (t.float() * int(steps)).floor().long().clamp(0, int(steps) - 1)

    def eam_sample(self, conditionings, seeds):
        return self._sample(conditionings, seeds).float() / 2

    def eam_decode(self, y):
        return ((2 * y).clamp(-1, 1) * 127.5 + 128.0).clamp(0, 255).float() / 255

    def _eam_call(self, y, t, step, conditioning, genome=None):
        dtype = next(self.model.parameters()).dtype
        x = (2 * y).to(self.device, dtype)
        tt = t.to(self.device, dtype)
        return -0.5 * self._velocity(x, tt, step, conditioning.to(self.device), genome=genome).float()

    def eam_velocity(self, y, t, call, conditioning):
        return self._eam_call(y, t, int(call), conditioning)

    def eam_base_velocity(self, y, t, conditioning):
        return self._eam_call(y, t, 0, conditioning, genome=LoopGenome(self.config.num_blocks))

    def provenance(self):
        return {
            "backend": "minit2i",
            "attention": self.attention,
            "model": self.model_key,
            "checkpoint": self.root,
            "hf_revision": self.revision,
            "prediction": "clean_image",
            "sampler": "euler_0_to_1",
            "noise_std": 2.0,
            "cfg_rows_per_image": 2,
            "guidance_scale": self.guidance_scale,
            "actual_denoising_calls": self.actual_denoising_calls,
            "looped_stack": "model.net.double_blocks",
        }


def generator_class(config):
    """The diffusion generator, or the Mean Flow student for ``minit2i_variant="mf"``."""
    if getattr(config, "minit2i_variant", "diffusion") == "mf":
        from .minit2i_mf import MiniT2IMFImageGenerator

        return MiniT2IMFImageGenerator
    return MiniT2IImageGenerator


def build_generator(config, *, steps=None):
    return generator_class(config)(
        replace(config, denoising_steps=steps) if steps is not None else config
    )


def apply_genome(
    generator,
    genome,
    *,
    steps=None,
    num_inference_steps=None,
    num_blocks=None,
    genome_name=None,
    name=None,
    loop_damping=None,
    damped=None,
    attributes=None,
    trainable=False,
    learned_state=None,
):
    from .families import resolve_num_steps

    schedule = compile_schedule(
        genome,
        resolve_num_steps(
            genome, steps or num_inference_steps or generator.num_inference_steps
        ),
        loop_damping=loop_damping,
        damped=damped,
        name=name or genome_name,
        attributes=attributes,
    )
    generator.set_loop_schedule(
        schedule, trainable=trainable, learned_state=learned_state
    )
