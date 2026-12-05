"""Paper 2608.29160's RAE-SigLIP2-B proxy, with Lamarckian adapters.

The external DiffusionBench checkout supplies DDT, Qwen conditioning and the
RAE decoder. The backbone predicts velocity (not the ImageNet RAEv2 clean
latent/base-head pair). Imports and downloads occur only when loading weights.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from jello.adapters import lora as rae_adapter
from .pixelumm import (
    PixelUMMImageGenerator,
    execute_program,
    loop_gate_key,
    loop_guidance_active,
)
from .pixelumm import loop_guidance_plain_calls as _plain_calls
from .scale_rae import RaeImageGenerator
from .scale_rae import compile_schedule as _compile_schedule
from jello.genome.representation import LoopGenome, SegmentLoop, TimeSpecificLoopGenome

UPSTREAM_COMMIT = "4848f0c9991fbe13b33a7ed458edeeba1b8884e8"
HF_REPO = "diffusion-bench/diffusion-bench"
HF_REVISION = "a4a0f5c22e70f7f253f47a5250b478ae5084acd7"
CHECKPOINT = (
    "t2i/ckpts/t2i-ddt-en28d1152hd72-dn2d2048hd128-rae-siglip2-vit-b-vpred-t4-v1.pt"
)
DECODER = "stage1/decoders/siglip2-vit-b/decoder.pt"
STATS = "stage1/stats/siglip2-vit-b/stats.pt"


_IDENTITY = LoopGenome(num_blocks=30, loops=())


def compile_schedule(genome, num_inference_steps, **kwargs):
    kwargs.setdefault("num_blocks", 30)
    schedule = _compile_schedule(genome, num_inference_steps, **kwargs)
    for program in schedule.step_genomes:
        stage_program(program, 0, 28)
    return schedule


@dataclass(frozen=True)
class TextConditioning:
    context: Any
    attn_mask: Any

    def __len__(self):
        return len(self.context)

    def __getitem__(self, rows):
        # The reward inner loop indexes with a list of prompt rows.
        if isinstance(rows, int):
            rows = [rows]
        return TextConditioning(self.context[rows], self.attn_mask[rows])

    def to(self, device):
        return TextConditioning(self.context.to(device), self.attn_mask.to(device))


def paper_genome(num_steps: int = 50) -> TimeSpecificLoopGenome:
    """Dense Table 1 baseline: K=4, layers 15..22, progress <= 0.5."""
    plain = LoopGenome(num_blocks=30, loops=())
    looped = LoopGenome(num_blocks=30, loops=(SegmentLoop(15, 22, 3),))
    return TimeSpecificLoopGenome(
        step_genomes=tuple(
            looped if i / max(1, num_steps - 1) <= 0.5 else plain
            for i in range(num_steps)
        ),
        num_blocks=30,
        num_steps=num_steps,
    )


def loop_guidance_plain_calls(
    genome, num_steps: int, loop_guidance, *, num_blocks: int = 30
) -> int:
    """Extra block calls one image spends on Loop Guidance's plain passes.

    :func:`jello.models.pixelumm.loop_guidance_plain_calls` with the
    DDT's 30 blocks: every denoiser call whose step program loops runs one
    additional full no-loop forward when :func:`loop_guidance_active`.  It is
    the same convention as the Scale-RAE Loop Guidance accounting, with K (not
    K-1) denoiser calls.
    """

    return _plain_calls(genome, num_steps, loop_guidance, num_blocks=num_blocks)


def stage_program(genome: LoopGenome, start: int, count: int) -> LoopGenome:
    for loop in genome.loops:
        if loop.start < start <= loop.end or loop.start < start + count <= loop.end:
            raise ValueError("DDT loops must stay within the encoder or decoder stage")
    return LoopGenome(
        num_blocks=count,
        loops=tuple(
            SegmentLoop(loop.start - start, loop.end - start, loop.extra_repeats)
            for loop in genome.loops
            if start <= loop.start < start + count
        ),
    )


def looped_forward(
    model,
    x,
    t,
    genome,
    *,
    loop_damping="block",
    gate_fn=None,
    grad_checkpoint=False,
    **conditions,
):
    """Upstream DiTwDDTHead.forward, inserting stage-local loop execution.

    ``grad_checkpoint`` is a bool or the share of block calls (0-1) to
    checkpoint while grad is enabled; the checkpointed calls are spread evenly
    over the forward.  Recomputation reproduces the same activations, so the
    share changes memory and time, not values or gradients.
    """
    import math

    import torch
    import torch.nn.functional as F

    if model.enable_reg or model.is_meanflow:
        raise ValueError("this backend requires the plain velocity-prediction T2I DDT")
    seq, t_base = model._build_sequence(x, t, conditions)
    mask = model._build_attn_mask(seq, conditions)
    share = float(grad_checkpoint)
    counter = [0]

    def checkpoint_this_call():
        index = counter[0]
        counter[0] += 1
        return math.floor((index + 1) * share) > math.floor(index * share)

    def run_stage(state, start, count, block_call):
        program = stage_program(genome, start, count)

        def call(i, value):
            if share and torch.is_grad_enabled() and checkpoint_this_call():
                from torch.utils.checkpoint import checkpoint

                return checkpoint(
                    lambda h: block_call(start + i, h), value, use_reentrant=False
                )
            return block_call(start + i, value)

        def gate(_, loop):
            absolute = SegmentLoop(
                loop.start + start, loop.end + start, loop.extra_repeats
            )
            return gate_fn(absolute) if gate_fn is not None else None

        return execute_program(
            state, program, call, loop_damping=loop_damping, gate_fn=gate
        )

    seq = run_stage(
        seq,
        0,
        model.num_enc_blocks,
        lambda i, h: model.blocks[i](h, model.enc_rope, mask),
    )
    seq = model.s_projector(F.silu(t_base + seq[:, : model.s_embedder.num_patches, :]))
    state = model.x_embedder(x)
    state = run_stage(
        state,
        model.num_enc_blocks,
        model.num_dec_blocks,
        lambda i, h: model.blocks[i](h, seq, model.dec_rope),
    )
    return model.unpatchify(model.final_layer(state, seq), model.x_patch_size)


def euler_sample(noise, velocity_fn, num_steps, shift):
    """Exactly N calls on upstream's shifted 1->0 Euler grid; gradients live."""
    import torch

    grid = torch.linspace(1.0, 0.0, num_steps + 1)
    grid = (shift * grid / (1 + (shift - 1) * grid)).to(noise.device)
    x = noise
    for i in range(num_steps):
        t = torch.full((x.shape[0],), grid[i].item(), device=x.device)
        x = x - (grid[i] - grid[i + 1]) * velocity_fn(x, t, i)
    return x


class DiffusionBenchRaeImageGenerator(RaeImageGenerator):
    """Common evaluator protocol, using shared gate/adapter state storage."""

    # Native EAM coordinates use the generic helpers, rather than Scale-RAE hooks.
    eam_sample = eam_decode = eam_t_grid = eam_call_indices = None
    eam_velocity = eam_base_velocity = None

    supports_loop_guidance = True
    # Checkpoint resolution; generate_images is shared with MiniT2I (512).
    native_image_size = 256
    loop_parameters = PixelUMMImageGenerator.loop_parameters
    loop_gates = PixelUMMImageGenerator.loop_gates

    def __init__(self, config):
        super().__init__(config)
        if (config.height, config.width) != (256, 256):
            raise ValueError("the paper checkpoint requires 256x256 images")
        if float(config.guidance_scale) != 1.0:
            raise ValueError(
                "the paper baseline disables CFG; guidance_scale must be 1"
            )
        if self.adapter_spec.adaln_offsets:
            raise ValueError("encoder DDT blocks have no AdaLN; use linear adapters")
        self._gates = {}
        self._trainable = False
        # A list while the evaluator wants the final latents of the images it is
        # generating (``rae_fitness_latent_dir``); each batch appends fp16 CPU rows.
        self.latent_sink = None
        # Share of inner-loop block calls checkpointed when ``grad_checkpoint``
        # is on; ``evaluation.plan_grad_checkpoint`` sets it per adapt call.
        self.grad_checkpoint_fraction = 1.0
        self.actual_denoising_calls = self.num_inference_steps
        self.code_path = Path(
            getattr(config, "diffusionbench_code_path", None)
            or "diffusion-bench"
        ).resolve()
        self.revision = getattr(config, "diffusionbench_revision", HF_REVISION)
        self.shift = float(getattr(config, "diffusionbench_timestep_shift", 48**0.5))

    def _runtime_path(self):
        source = self.code_path / "src"
        if not (source / "stage2/models/DDT.py").is_file():
            raise FileNotFoundError(
                f"DiffusionBench checkout missing at {self.code_path}"
            )
        if (self.code_path / ".git").exists():
            revision = subprocess.check_output(
                ["git", "-C", str(self.code_path), "rev-parse", "HEAD"], text=True
            ).strip()
            if revision != UPSTREAM_COMMIT:
                raise ValueError(
                    f"DiffusionBench checkout must be pinned to {UPSTREAM_COMMIT}; got {revision}"
                )
        # RAEv2 also uses top-level stage1/stage2 module names. Mixing runtimes
        # in one worker silently imports the wrong architecture.
        for name in ("stage1", "stage2"):
            loaded = sys.modules.get(name)
            if (
                loaded is not None
                and getattr(loaded, "__file__", None)
                and not Path(loaded.__file__).resolve().is_relative_to(source)
            ):
                raise RuntimeError(
                    f"{name} already belongs to another runtime; use a fresh worker"
                )
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))

    def _asset(self, filename):
        from huggingface_hub import hf_hub_download

        root = getattr(self.config, "pipeline_weights", None)
        if root and Path(root).is_dir():
            path = Path(root) / filename
            if not path.is_file():
                raise FileNotFoundError(path)
            return str(path)
        return hf_hub_download(HF_REPO, filename, revision=self.revision)

    def _load_model(self):
        if self.model is not None:
            return self.model
        import torch

        self._runtime_path()
        from stage2.models.DDT import DiTwDDTHead

        torch.set_float32_matmul_precision(self.matmul_precision)
        self.model = DiTwDDTHead(
            input_size=16,
            in_channels=768,
            patch_size=[1, 1],
            hidden_size=[1152, 2048],
            depth=[28, 2],
            num_heads=[16, 16],
            condition_type="text",
            context_dim=1024,
            cond_arch=SimpleNamespace(num_t_tokens=4, num_c_tokens=256),
        )
        path = self.config.transformer_weights
        if path and path != HF_REPO and not Path(path).is_file():
            raise FileNotFoundError(f"DDT checkpoint missing: {path}")
        path = str(path) if path and Path(path).is_file() else self._asset(CHECKPOINT)
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if "model" in weights and "ema" not in weights:
            raise ValueError(
                "benchmark requires EMA weights, but checkpoint only contains model"
            )
        self.model.load_state_dict(weights.get("ema", weights), strict=True)
        self.model.to(self.device).eval().requires_grad_(False)
        return self.model

    def create_encoder_pipeline(self):
        if self.encoder_pipeline is None:
            self._runtime_path()
            from stage2.models.embedders.text_encoder import TextEncoder

            self.encoder_pipeline = TextEncoder("Qwen/Qwen3-0.6B", max_length=256)
            self.encoder_pipeline.to(self.device).eval().requires_grad_(False)

    def free_encoder_pipeline(self):
        self.encoder_pipeline = None

    def encode_prompts(self, prompts: Sequence[str], *, batch_size=None):
        import torch

        self.create_encoder_pipeline()
        prompts = tuple(map(str, prompts))
        for start in range(0, len(prompts), max(1, int(batch_size or 8))):
            missing = list(
                dict.fromkeys(
                    p
                    for p in prompts[start : start + int(batch_size or 8)]
                    if p not in self._prompt_conditioning_cache
                )
            )
            if missing:
                with torch.no_grad():
                    encoded = self.encoder_pipeline(missing)
                for i, prompt in enumerate(missing):
                    self._prompt_conditioning_cache[prompt] = TextConditioning(
                        encoded["tokens"][i : i + 1].detach().cpu(),
                        encoded["attention_mask"][i : i + 1].detach().cpu(),
                    )
        values = [self._prompt_conditioning_cache[p] for p in prompts]
        conditioning = (
            TextConditioning(
                torch.cat([v.context for v in values]),
                torch.cat([v.attn_mask for v in values]),
            )
            if values
            else None
        )
        return {"prompts": prompts, "conditionings": conditioning}

    def _conditioning_from_embeddings(self, embeddings, expected_rows):
        value = embeddings.get("conditionings")
        if value is not None and len(value) != expected_rows:
            raise ValueError("conditioning row count does not match prompts")
        return value

    def create_diffusion_pipeline(self):
        self.diffusion_pipeline = SimpleNamespace(transformer=self._load_model())
        return self.diffusion_pipeline

    def _ensure_adapters(self, model):
        import torch

        if self._adapter_handle is None:
            self._adapter_handle = rae_adapter.install_block_adapters(
                model.blocks,
                self.adapter_spec,
                param_dtype=torch.float32,
                basis_dir=self.resolved_state_dir() / "nora_basis",
            )
        return self._adapter_handle

    def set_loop_schedule(self, schedule, *, trainable=False, learned_state=None):
        self.create_diffusion_pipeline()
        if schedule.num_blocks != len(self.model.blocks):
            raise ValueError("DDT schedule must index all 30 blocks")
        for genome in schedule.step_genomes:
            stage_program(genome, 0, self.model.num_enc_blocks)
        self.model.requires_grad_(False)
        gates, path, sha = rae_adapter.split_state(learned_state)
        handle = self._ensure_adapters(self.model)
        if handle.spec.enabled:
            if path:
                if learned_state.get("adapter") != handle.spec.to_dict():
                    raise ValueError("inherited adapter spec does not match this run")
                handle.load_tensors(self._adapter_tensors(path, sha), strict=True)
            else:
                handle.reset()
            handle.set_trainable(trainable)
            handle.set_enabled(True)
        import torch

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

    def _decode_tensor(self, latent):
        import torch

        if self.decoder is None:
            from stage1.decoders import GeneralDecoder
            from transformers import AutoConfig

            config = AutoConfig.from_pretrained(
                str(self.code_path / "configs/decoder/ViTXL")
            )
            config.hidden_size, config.patch_size, config.image_size = 768, 16, 256
            self.decoder = GeneralDecoder(config, num_patches=256)
            self.decoder.load_state_dict(
                torch.load(self._asset(DECODER), map_location="cpu", weights_only=True),
                strict=True,
            )
            self.decoder.to(self.device).eval().requires_grad_(False)
            self._stats = torch.load(
                self._asset(STATS), map_location=self.device, weights_only=True
            )
        mean, var = self._stats.get("mean", 0), self._stats.get("var", 1)
        z = (
            latent * torch.sqrt(torch.as_tensor(var, device=latent.device) + 1e-5)
            + mean
        )
        z = z.flatten(2).transpose(1, 2)
        output = self.decoder(z, drop_cls_token=False).logits
        return self.decoder.unpatchify(output)

    def _velocity(self, x, t, step, conditioning):
        """One denoiser call of the installed schedule, with Loop Guidance.

        With ``loop_guidance`` g active (not ``None``/1) and a looping step,
        this is ``v_base + g * (v_loop - v_base)`` (arXiv 2608.29160 Alg. 4),
        where ``v_base`` is a full no-loop forward.  Swapped-in adapters stay
        active in both passes, as in Scale-RAE's ``_dispatch`` (scale_rae.py).
        Otherwise exactly one ordinary (looped) forward runs.
        """

        schedule = self._schedule
        genome = schedule.genome_at(step) if schedule else _IDENTITY
        checkpoint = (
            float(self.grad_checkpoint_fraction)
            if self._trainable and self.grad_checkpoint
            else False
        )
        conditions = dict(context=conditioning.context, attn_mask=conditioning.attn_mask)

        def gate(loop):
            key = loop_gate_key(step, loop, static=schedule.is_static)
            return self._gates[key].clamp(0, 2)

        looped = looped_forward(
            self.model,
            x,
            t,
            genome,
            loop_damping=schedule.loop_damping if schedule else "block",
            gate_fn=gate if schedule else None,
            grad_checkpoint=checkpoint,
            **conditions,
        )
        guidance = self.loop_guidance
        if not (loop_guidance_active(guidance) and genome.loops):
            return looped
        base = looped_forward(
            self.model,
            x,
            t,
            _IDENTITY,
            gate_fn=None,
            grad_checkpoint=checkpoint,
            **conditions,
        )
        return base + float(guidance) * (looped - base)

    def _base_velocity(self, x, t, conditioning):
        """One no-loop forward through the installed adapters (EAM's reference)."""

        return looped_forward(
            self.model,
            x,
            t,
            _IDENTITY,
            gate_fn=None,
            grad_checkpoint=False,
            context=conditioning.context,
            attn_mask=conditioning.attn_mask,
        )

    def loop_guidance_plain_block_calls(self) -> int:
        """Per-image extra block calls of LG's plain passes for the installed schedule."""

        schedule = self._schedule
        if schedule is None:
            return 0
        return loop_guidance_plain_calls(
            schedule, self.num_inference_steps, self.loop_guidance, num_blocks=30
        )

    def _autocast(self):
        import torch

        return torch.autocast(
            device_type=torch.device(self.device).type,
            dtype=torch.bfloat16,
            enabled=str(self.config.dtype) in ("bf16", "bfloat16"),
        )

    def sample_latent_batch(self, conditionings, seeds):
        """Final RAE latents (before the decoder) of the installed schedule."""
        import torch

        self.create_diffusion_pipeline()
        if len(conditionings) != len(seeds) or not seeds:
            raise ValueError("one seed per nonempty conditioning row is required")
        conditioning = conditionings.to(self.device)
        noise = torch.cat(
            [
                torch.randn(
                    (1, 768, 16, 16),
                    device=self.device,
                    dtype=torch.float32,
                    generator=torch.Generator(device=self.device).manual_seed(
                        int(seed)
                    ),
                )
                for seed in seeds
            ]
        )

        def velocity(x, t, step):
            return self._velocity(x, t, step, conditioning)

        with self._autocast():
            return euler_sample(noise, velocity, self.num_inference_steps, self.shift)

    def generate_image_tensor_batch(self, conditionings, seeds):
        import torch

        latent = self.sample_latent_batch(conditionings, seeds)
        if self.latent_sink is not None:
            self.latent_sink.append(latent.detach().to("cpu", torch.float16))
        with self._autocast():
            return self._decode_tensor(latent).float().clamp(0, 1)

    def generate_images(
        self,
        embeddings: Mapping[str, Any],
        *,
        images_per_prompt=1,
        height=None,
        width=None,
        batch_images_per_prompt=True,
        max_rows_per_call=None,
        row_seeds=None,
    ):
        import torch
        from PIL import Image

        size = self.native_image_size
        if (height or size, width or size) != (size, size):
            raise ValueError(f"checkpoint requires {size}x{size} images")
        n = int(images_per_prompt)
        if n < 1:
            raise ValueError("images_per_prompt must be positive")
        conditioning = embeddings["conditionings"]
        total = len(embeddings["prompts"]) * n
        if not total:
            return []
        seeds = list(range(total)) if row_seeds is None else list(row_seeds)
        if len(seeds) != total:
            raise ValueError("row_seeds must match prompt x image rows")
        chunk = max(1, int(max_rows_per_call or self.config.batch_size or total))
        flat = []
        for start in range(0, total, chunk):
            end = min(total, start + chunk)
            rows = [i // n for i in range(start, end)]
            with torch.no_grad():
                images = self.generate_image_tensor_batch(
                    conditioning[rows], seeds[start:end]
                )
            arrays = (images.cpu().permute(0, 2, 3, 1) * 255).to(torch.uint8).numpy()
            flat.extend(Image.fromarray(array) for array in arrays)
        return [flat[i : i + n] for i in range(0, total, n)]

    def provenance(self):
        return {
            "backend": "diffusionbench_rae",
            "upstream_commit": UPSTREAM_COMMIT,
            "checkpoint": CHECKPOINT,
            "hf_revision": self.revision,
            "prediction": "velocity",
            "sampler": "shifted_euler",
            "timestep_shift": self.shift,
            "cfg": False,
            "actual_denoising_calls": self.actual_denoising_calls,
            "loop_guidance": self.loop_guidance,
            # Extra per-image block calls of LG's plain passes (0 when off).
            "loop_guidance_plain_block_calls": self.loop_guidance_plain_block_calls(),
        }


def build_generator(config):
    return DiffusionBenchRaeImageGenerator(config)


def apply_genome(
    generator,
    genome,
    *,
    steps=None,
    num_blocks=None,
    genome_name=None,
    num_inference_steps=None,
    loop_damping=None,
    damped=None,
    name=None,
    attributes=None,
    trainable=False,
    learned_state=None,
):
    from .families import resolve_num_steps

    steps = resolve_num_steps(
        genome, steps or num_inference_steps or generator.num_inference_steps
    )
    schedule = compile_schedule(
        genome,
        steps,
        loop_damping=loop_damping,
        damped=damped,
        name=name or genome_name,
        attributes=attributes,
    )
    generator.set_loop_schedule(
        schedule, trainable=trainable, learned_state=learned_state
    )
