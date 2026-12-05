"""Continuous denoiser bridges for Scale-RAE, RAEV2-SigLIP, PixelUMM and MiniT2I.

Uses existing lazy generator loading, prompt caches, CFG and decoders. Scaling
arms default to the dense pretrained backbone; scaling_backbone="jello" keeps
the exported loops, gates and adapters active throughout search. External integrations
can instead implement fks.TransitionAdapter directly.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from jello.tts.runner import ComparisonConfig
from jello.tts.glass import LinearPath
from jello.tts.scaling import DenoiseStep

#: Candidate ``j`` of a record whose own (no-loop) seed is ``s`` uses
#: ``s + j * CANDIDATE_SEED_STRIDE``: candidate 0 is that record's no-loop
#: image, and the extra seeds stay disjoint from every other record's
#: candidate 0 as long as a seed block is narrower than the stride.
CANDIDATE_SEED_STRIDE = 1_000_003
DEFAULT_CONTEXT_CACHE = 4


def candidate_seed_pool(seed: int, count: int, *, stride: int = CANDIDATE_SEED_STRIDE):
    if count < 1:
        raise ValueError("a seed pool needs at least one candidate")
    return tuple(int(seed) + j * int(stride) for j in range(int(count)))


@dataclass(frozen=True)
class SearchRecord:
    """One searched image: ``key`` is its global index, ``seed`` its no-loop seed."""

    key: int
    prompt: str
    seed: int


def assert_adapter_free(generator) -> None:
    """Baselines must run the frozen checkpoint, not a residualised adapter.

    ``set_enabled(False)`` on NoRA/PiSSA leaves ``W - U S V^T`` in the base
    weight, so a disabled adapter is *not* the dense model.  Refuse any
    generator whose adapter spec is on or that has adapter modules installed.
    """

    spec = getattr(generator, "adapter_spec", None)
    handle = getattr(generator, "_adapter_handle", None)
    installed = bool(getattr(handle, "modules", None)) if handle is not None else False
    if (spec is not None and getattr(spec, "enabled", False)) or installed:
        raise RuntimeError(
            "baseline arms need an adapter-free generator: run them in a process "
            "whose runtime has no rae_adapter_* settings (NoRA residualises the "
            "base weights, so disabling adapters does not restore the checkpoint)"
        )


class GeneratorTransitionAdapter:
    path = LinearPath()

    def __init__(self, config: ComparisonConfig, *, generator=None, scorer=None):
        from jello.search.evaluator import EvaluationConfig
        from jello.genome.topology import canonical_model_id

        self.config = config
        self.family = canonical_model_id(config.model_name)
        if self.family not in {
            "scale_rae_dit2_4b",
            "scale_rae_dit9_8b",
            "raev2_siglip2_b",
            "pixelumm",
            "minit2i_b16",
        }:
            raise ValueError(f"no continuous generator bridge for {config.model_name}")
        from jello.models.families import get_model_adapter

        from jello.tts.sampling_backbone import sampling_runtime

        runtime = sampling_runtime(config)
        runtime.setdefault(
            "guidance_scale",
            get_model_adapter(self.family).guidance_scale_for(self.family),
        )
        runtime.setdefault(
            "dtype", "float32" if self.family.startswith("scale_rae") else "bfloat16"
        )
        weights = config.transformer_weights or runtime.get("transformer_weights")
        if weights is None and self.family.startswith("scale_rae"):
            from jello.models.scale_rae import DEFAULT_MODEL_WEIGHTS, DEFAULT_MODEL_WEIGHTS_9_8B

            weights = (
                DEFAULT_MODEL_WEIGHTS_9_8B
                if self.family == "scale_rae_dit9_8b"
                else DEFAULT_MODEL_WEIGHTS
            )
        self.runtime = EvaluationConfig.from_mapping(
            {
                **runtime,
                "model_name": self.family,
                "transformer_weights": weights,
                "height": config.height,
                "width": config.width,
                "denoising_steps": config.denoising_steps
                + int(self.family.startswith("scale_rae")),
                "scorer": config.reward_name,
                "measure_tmacs": False,
            }
        )
        self.generator = generator
        self.scorer = scorer
        self._scorer_uses_paths = False
        self.conditions = {}
        self._contexts = OrderedDict()
        self._context_cache = int(
            dict(config.runtime).get("context_cache_size", DEFAULT_CONTEXT_CACHE)
        )
        self.record_batch = int(dict(config.runtime).get("record_batch", 16))
        if self.record_batch < 1 or self._context_cache < 1:
            raise ValueError("record_batch and context_cache_size must be positive")
        self._dense = False
        self._dense_steps = None
        # Model rows per CFG branch (the table's unit) and physical rows
        # (both CFG branches) since the last reset.
        self._model_rows = 0
        self._physical_rows = 0
        self._verifier_calls = 0
        self._block_calls = 0
        self._sampling_costs = None
        self._sampling_calls = None
        # MiniT2I-B/16-MF: one forward per call (guidance is an input), its own stepper.
        self.mean_flow = (
            self.family == "minit2i_b16"
            and getattr(self.runtime, "minit2i_variant", "diffusion") == "mf"
        )

    def _load(self):
        if self.generator is None:
            if self.family == "pixelumm":
                from jello.models.pixelumm import PixelUMMImageGenerator

                cls = PixelUMMImageGenerator
            elif self.family == "raev2_siglip2_b":
                from jello.models.raev2 import DiffusionBenchRaeImageGenerator

                cls = DiffusionBenchRaeImageGenerator
            elif self.family == "minit2i_b16":
                from jello.models.minit2i import generator_class

                cls = generator_class(self.runtime)
            else:
                from jello.models.scale_rae import RaeImageGenerator

                cls = RaeImageGenerator
            self.generator = cls(self.runtime)
            self.generator.create_diffusion_pipeline()
        return self.generator

    def prepare(self, prompts):
        gen = self._load()
        missing = [p for p in dict.fromkeys(prompts) if p not in self.conditions]
        if missing:
            encoded = gen.encode_prompts(missing)
            cond = gen._conditioning_from_embeddings(encoded, len(missing))
            if cond is None:
                raise RuntimeError("continuous sampling requires reusable conditioning")
            self.conditions.update({p: cond[i : i + 1] for i, p in enumerate(missing)})

    def _set_dense(self, steps=None):
        if self.config.scaling_backbone == "jello":
            self._set_jello(self._sampling_calls if steps is None else int(steps))
            return
        if steps is None:
            if self._dense:
                return
            steps = self.config.denoising_steps
        steps = int(steps)
        if self._dense and self._dense_steps == steps:
            return
        from jello.genome.representation import LoopGenome

        gen = self._load()
        if self.family == "pixelumm":
            from jello.models.pixelumm import compile_schedule
        elif self.family == "raev2_siglip2_b":
            from jello.models.raev2 import compile_schedule
        elif self.family == "minit2i_b16":
            from jello.models.minit2i import compile_schedule
        else:
            from jello.models.scale_rae import compile_schedule

            steps += 1
        gen.set_loop_schedule(
            compile_schedule(
                LoopGenome(self.runtime.num_blocks),
                steps,
                num_blocks=self.runtime.num_blocks,
            )
        )
        # Baselines must not inherit a trained adapter from a prior loop arm.
        assert_adapter_free(gen)
        if self.family == "pixelumm":
            gen.num_inference_steps = steps
        self._dense = True
        self._dense_steps = steps

    def _set_jello(self, steps=None):
        from jello.tts.sampling_backbone import sampling_schedule

        steps = self.config.denoising_steps if steps is None else int(steps)
        if self._sampling_calls == steps:
            return
        schedule, costs = sampling_schedule(self.config, steps)
        gen = self._load()
        gen.set_loop_schedule(schedule, learned_state=self.config.learned_state)
        self._sampling_calls, self._sampling_costs = steps, costs

    def _step_cost(self, step):
        if self.config.scaling_backbone == "jello":
            return self._sampling_costs[step]
        return int(self.runtime.num_blocks)

    def _count_rows(self, rows, step, physical_rows=None):
        self._model_rows += rows
        self._physical_rows += rows if physical_rows is None else physical_rows
        self._block_calls += rows * self._step_cost(step)

    def _scale_forward(self, x, t, *, y, step):
        """Explicit call index survives microbatches and off-grid GLASS times."""
        model = self._load().model.diff_head.model
        if self.config.scaling_backbone != "jello":
            return model.forward(x, t, y=y)
        previous = getattr(model, "_loop_dit_step_resolver", None)
        model._loop_dit_step_resolver = lambda _: int(step)
        try:
            return model.forward(x, t, y=y)
        finally:
            model._loop_dit_step_resolver = previous

    def _noise_affine(self, x):
        import torch

        flow = self._load().model.diff_head.inference_flow
        mean, std = getattr(flow, "noise_mean", None), getattr(flow, "noise_std", None)
        if mean is None or std is None:
            return 0.0, 1.0
        shape = (1, x.shape[1]) + (1,) * (x.ndim - 2)
        mean = torch.as_tensor(mean, device=x.device, dtype=x.dtype)
        std = torch.as_tensor(std, device=x.device, dtype=x.dtype)
        mean = mean.reshape((1,) * x.ndim if mean.numel() == 1 else shape)
        std = std.reshape((1,) * x.ndim if std.numel() == 1 else shape)
        if (
            not torch.isfinite(mean).all()
            or not torch.isfinite(std).all()
            or not (std > 0).all()
        ):
            raise ValueError("Scale-RAE noise_std must be finite and positive")
        return mean, std

    def initial_latents(self, prompt, seeds):
        import torch

        self.prepare([prompt])
        self._set_dense()
        gen = self._load()
        if self.family == "pixelumm":
            from jello.models.pixelumm import seeded_pixel_noise_batch

            grid = gen._grid(None, None)
            return seeded_pixel_noise_batch(
                seeds, grid[0] * grid[1], gen._patch_dim(), device=gen.torch_device
            )
        if self.family == "minit2i_b16":
            # Bridge coordinates z = x / 2: MiniT2I's noise has std 2 (randn * 2 in the
            # model dtype), while GLASS/FKS's LinearPath assumes unit noise.
            return torch.cat([self._minit2i_noise(seed) for seed in seeds]).float() / 2
        if self.family == "raev2_siglip2_b":
            shape, device = (1, 768, 16, 16), gen.device
        else:
            shape, device = (1, *gen._diffusion_noise_shape()), gen.device
        from jello.models.scale_rae import _seeded_noise

        return torch.cat(
            [
                _seeded_noise(seed, shape, device=device, dtype=torch.float32)
                for seed in seeds
            ]
        )

    def denoise(self, x, t, *, prompt):
        if self.config.scaling_backbone == "jello":
            return self.denoise_rows(x, t, prompts=[prompt] * len(x))
        import torch

        self.prepare([prompt])
        self._set_dense()
        gen = self._load()
        # All three backends take noise time sigma=1-t; their velocity is
        # dx/dsigma (the opposite sign to the paper's canonical velocity).
        sigma = 1 - t
        if not 0 <= t < 1:
            raise ValueError("denoiser time must be in [0, 1)")
        if self.family == "pixelumm":
            # CFG-combined x-prediction, chunked inside _pixel_call.
            with torch.inference_mode():
                return self._pixel_call("x0", x, sigma, 0, (prompt,) * len(x)).to(x.dtype)
        if self.family == "minit2i_b16":
            return self._native_denoise_rows(x, t, [prompt] * len(x))
        chunk = max(1, int(self.runtime.batch_size))
        output = []
        with torch.inference_mode():
            for offset in range(0, len(x), chunk):
                value = x[offset : offset + chunk].float()
                count = len(value)
                cond = self.conditions[prompt].to(value.device)
                if self.family == "raev2_siglip2_b":
                    from jello.models.raev2 import looped_forward
                    from jello.genome.representation import LoopGenome

                    time = torch.full(
                        (count,), sigma, device=value.device, dtype=value.dtype
                    )
                    with torch.autocast(
                        device_type=value.device.type,
                        dtype=torch.bfloat16,
                        enabled=self.runtime.dtype in ("bf16", "bfloat16"),
                    ):
                        velocity = looped_forward(
                            gen.model,
                            value,
                            time,
                            LoopGenome(30),
                            context=cond.context.expand(count, *cond.context.shape[1:]),
                            attn_mask=cond.attn_mask.expand(
                                count, *cond.attn_mask.shape[1:]
                            ),
                        )
                    self._model_rows += count
                    self._physical_rows += count
                    clean = value - sigma * velocity.float()
                else:
                    mean, std = self._noise_affine(value)
                    native = std * value + sigma * mean
                    head = gen.model.diff_head
                    dtype = cond.dtype
                    time = torch.full((count,), sigma, device=value.device, dtype=dtype)
                    y = cond.expand(count, *cond.shape[1:])
                    if self.runtime.guidance_scale > 1:
                        velocity = head.model.forward_with_cfg(
                            torch.cat([native, native]).to(dtype),
                            torch.cat([time, time]),
                            y=y,
                            cfg_scale=self.runtime.guidance_scale,
                            cfg_interval=head.cfg_interval,
                        )[:count]
                    else:
                        velocity = head.model.forward(native.to(dtype), time, y=y)
                    self._model_rows += count
                    self._physical_rows += count * (
                        2 if self.runtime.guidance_scale > 1 else 1
                    )
                    clean = (native - sigma * velocity.float()) / std
                output.append(clean.to(x.dtype))
        return torch.cat(output)

    def decode_latents(self, x, *, prompt):
        import torch
        from PIL import Image

        gen = self._load()
        if self.family == "pixelumm":
            return self._pixel_images(x)
        if self.family == "minit2i_b16":
            return self._minit2i_images(2 * x)
        images = []
        chunk = max(1, int(self.runtime.batch_size))
        with torch.inference_mode():
            for start in range(0, len(x), chunk):
                value = x[start : start + chunk].float()
                if self.family.startswith("scale_rae"):
                    from jello.models.scale_rae import _flow_samples_to_latents

                    _, std = self._noise_affine(value)
                    images.extend(
                        gen._decode(
                            _flow_samples_to_latents(value * std, gen.model.diff_head)
                        )
                    )
                    continue
                from jello.tts.native_samplers import RaeV2Stepper

                # generate_images' own decode (bf16 autocast, uint8 truncation).
                images.extend(RaeV2Stepper(self, 1).decode(value))
        return images

    def score(self, prompt, image):
        return self.score_many([(prompt, image)])[0]

    def _load_verifier(self):
        """ImageReward in-process (PIL in memory); other scorers via the evaluator."""

        from jello.rewards.pickscore import is_pickscore

        from jello.rewards.hpsv3_reward import is_hpsv3

        name = str(self.config.reward_name)
        if not is_hpsv3(name) and not is_pickscore(name):
            from jello.rewards.imagereward_compat import load_image_reward
            from jello.rewards.imagereward_batched import BatchedImageReward

            model = load_image_reward().load(name, device=self.runtime.device)
            model.eval()
            model.requires_grad_(False)
            self.scorer = InMemoryScorer(
                BatchedImageReward(model, batch_size=self.runtime.score_batch_size)
            )
            return
        # Reuse the evaluator's HPSv3 / PickScore loading and settings; they
        # read image paths.
        from jello.search.evaluator import DiffusionEvaluator

        owner = SimpleNamespace(config=self.runtime, scorer=None, scorer_factory=None)
        self.scorer = DiffusionEvaluator._load_scorer(owner)
        self._scorer_uses_paths = True

    def score_many(self, pairs):
        import torch

        if self.scorer is None:
            self._load_verifier()
        pairs = list(pairs)
        self._verifier_calls += len(pairs)
        with torch.inference_mode():
            if self._scorer_uses_paths:
                from pathlib import Path
                from tempfile import TemporaryDirectory

                with TemporaryDirectory(prefix="glass-reward-") as directory:
                    paths = []
                    for index, (prompt, image) in enumerate(pairs):
                        path = Path(directory) / f"{index}.png"
                        image.save(path)
                        paths.append((prompt, str(path)))
                    return list(self.scorer.score_many(paths))
            if callable(getattr(self.scorer, "score_many", None)):
                return list(self.scorer.score_many(pairs))
            return [float(self.scorer.score(prompt, image)) for prompt, image in pairs]

    # -- PixelUMM: native sampler, batched across records -------------------

    def _pixel_context(self, row_prompts):
        """LRU-bounded ``_ChunkContext`` per row-prompt layout."""

        from jello.models.pixelumm import _ChunkContext

        key = tuple(row_prompts)
        context = self._contexts.get(key)
        if context is not None:
            self._contexts.move_to_end(key)
            return context
        gen = self._load()
        self.prepare(list(dict.fromkeys(key)))
        cond = self._stacked_conditions(key)
        context = _ChunkContext(
            gen,
            cond,
            grid_hw=gen._grid(None, None),
            need_uncond=gen.guidance_scale > 1,
        )
        self._contexts[key] = context
        while len(self._contexts) > self._context_cache:
            self._contexts.popitem(last=False)
        return context

    def _stacked_conditions(self, row_prompts):
        if len(set(row_prompts)) == 1:
            return self.conditions[row_prompts[0]].repeat_interleave(
                len(row_prompts), dim=0
            )
        # One conditioning row per model row; the generator's prefill cache
        # makes this a gather, not a re-encode.
        gen = self._load()
        encoded = gen.encode_prompts(list(row_prompts))
        return gen._conditioning_from_embeddings(encoded, len(row_prompts))

    def _pixel_call(self, kind, x, sigma, call_index, row_prompts):
        """Velocity (``kind="v"``) or x0 (``"x0"``) at noise level ``sigma``.

        Rows are chunked at ``runtime.batch_size`` rows per CFG branch.
        """

        import torch

        gen = self._load()
        chunk = max(1, int(self.runtime.batch_size))
        lo, hi = gen.cfg_interval
        cfg = gen.guidance_scale > 1 and lo < sigma <= hi
        outputs = []
        for start in range(0, len(x), chunk):
            value = x[start : start + chunk].float()
            ctx = self._pixel_context(row_prompts[start : start + chunk])
            if kind == "v":
                out = gen._velocity(value, sigma, call_index, ctx)
            else:
                out = gen._x_prediction(value, sigma, call_index, ctx)
            outputs.append(out.float())
            self._count_rows(len(value), call_index, len(value) * (2 if cfg else 1))
        return torch.cat(outputs)

    def denoise_rows(self, x, t, *, prompts):
        return self.denoise_rows_at_step(x, t, prompts=prompts, step_index=0)

    def denoise_rows_at_step(self, x, t, *, prompts, step_index):
        """Batched clean denoiser over rows of different prompts (canonical t)."""

        import torch

        if self.family != "pixelumm":
            return self._native_denoise_rows(x, t, list(prompts), step_index=step_index)
        if not 0 <= t < 1:
            raise ValueError("denoiser time must be in [0, 1)")
        self._set_dense()
        with torch.inference_mode():
            return self._pixel_call("x0", x, 1 - t, step_index, tuple(prompts)).to(x.dtype)

    def _native_denoise_rows(self, x, t, prompts, *, step_index=0):
        """Scale-RAE / RAEv2 (CFG off) and MiniT2I (CFG on) clean denoiser over mixed-prompt rows."""

        import torch

        if not 0 <= t < 1:
            raise ValueError("denoiser time must be in [0, 1)")
        self._set_dense()
        gen = self._load()
        sigma = 1 - t
        chunk = max(1, int(self.runtime.batch_size))
        cond = self._row_conditions(prompts)
        output = []
        with torch.inference_mode():
            for offset in range(0, len(x), chunk):
                value = x[offset : offset + chunk].float()
                count = len(value)
                rows = list(range(offset, offset + count))
                if self.family == "raev2_siglip2_b":
                    part = cond[rows].to(value.device)
                    time = torch.full((count,), sigma, device=value.device, dtype=value.dtype)
                    with torch.autocast(
                        device_type=value.device.type,
                        dtype=torch.bfloat16,
                        enabled=self.runtime.dtype in ("bf16", "bfloat16"),
                    ):
                        velocity = gen._velocity(value, time, step_index, part)
                    clean = value - sigma * velocity.float()
                elif self.family == "minit2i_b16" and self.mean_flow:
                    # The MF student's one-step jump to data (h = noise time) is its
                    # clean estimate; one forward, guidance built in.  Back to z = x / 2.
                    dtype = next(gen.model.parameters()).dtype
                    native = (2 * value).to(dtype)
                    clean = gen.mf_clean(native, sigma, sigma, cond[rows].to(value.device)).float() / 2
                elif self.family == "minit2i_b16":
                    # MiniT2I's own CFG-combined velocity at canonical time t (its native
                    # time); x0 = x + (1 - t) v in native units, back to z = x / 2.
                    dtype = next(gen.model.parameters()).dtype
                    native = (2 * value).to(dtype)
                    time = torch.full((count,), t, device=value.device, dtype=dtype)
                    velocity = gen._velocity(native, time, step_index, cond[rows].to(value.device))
                    clean = (native.float() + (1 - time.float()).view(-1, 1, 1, 1) * velocity.float()) / 2
                else:
                    if self.runtime.guidance_scale > 1:
                        raise ValueError("batched Scale-RAE rows run CFG off")
                    mean, std = self._noise_affine(value)
                    native = std * value + sigma * mean
                    y = cond[offset : offset + count].to(value.device)
                    time = torch.full((count,), sigma, device=value.device, dtype=y.dtype)
                    velocity = self._scale_forward(native.to(y.dtype), time, y=y, step=step_index)
                    clean = (native - sigma * velocity.float()) / std
                self._count_rows(count, step_index, count * (2 if self.family == "minit2i_b16" and not self.mean_flow else 1))
                output.append(clean.to(x.dtype))
        return torch.cat(output)

    def _pixel_images(self, pixels):
        """PIL images exactly as ``PixelUMMImageGenerator.generate_images`` makes them."""

        import torch
        from PIL import Image

        gen = self._load()
        unit = gen._unit_image(pixels.float(), gen._grid(None, None))
        array = (unit.float().cpu() * 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
        return [Image.fromarray(sample) for sample in array]

    def _minit2i_noise(self, seed):
        """``generate_image_tensor_batch``'s noise row: randn in the model dtype, times 2."""

        import torch

        gen = self._load()
        dtype = next(gen.model.parameters()).dtype
        return (
            torch.randn(
                (1, 3, 512, 512),
                device=gen.device,
                dtype=dtype,
                generator=torch.Generator(device=gen.device).manual_seed(int(seed)),
            )
            * 2
        )

    def _minit2i_images(self, native):
        """PIL images exactly as MiniT2I's ``generate_images`` makes them (model-dtype math, uint8 truncation)."""

        import torch
        from PIL import Image

        dtype = next(self._load().model.parameters()).dtype
        unit = (native.to(dtype).clamp(-1, 1) * 127.5 + 128.0).clamp(0, 255).float() / 255
        arrays = (unit.cpu().permute(0, 2, 3, 1) * 255).to(torch.uint8).numpy()
        return [Image.fromarray(array) for array in arrays]

    def native_step_times(self, num_steps):
        """Canonical (noise 0 -> data 1) times of the native shifted DPM grid."""

        from jello.models.pixelumm import flow_dpm_timesteps

        gen = self._load()
        grid = flow_dpm_timesteps(int(num_steps), gen.timestep_shift, device="cpu")
        return tuple(1.0 - float(value) for value in grid.tolist())

    def _reset_counters(self):
        self._model_rows = self._physical_rows = self._verifier_calls = 0
        self._block_calls = 0

    def stepper(self, num_steps):
        """The family's native sampler on the selected dense or JELLO backbone."""

        from jello.tts.native_samplers import STEPPERS, MiniT2IMFStepper

        self._set_dense(int(num_steps))
        if self.mean_flow:
            return MiniT2IMFStepper(self, int(num_steps))
        return STEPPERS[self.family](self, int(num_steps))

    def _row_conditions(self, prompts):
        """One conditioning row per particle row (Scale-RAE tensor / RAEv2, MiniT2I TextConditioning)."""

        import torch

        prompts = list(prompts)
        self.prepare(list(dict.fromkeys(prompts)))
        rows = [self.conditions[p] for p in prompts]
        if self.family in ("raev2_siglip2_b", "minit2i_b16"):
            from jello.models.raev2 import TextConditioning

            return TextConditioning(
                torch.cat([r.context for r in rows]), torch.cat([r.attn_mask for r in rows])
            )
        return torch.cat(rows)

    def release_prompts(self, prompts):
        """Drop cached conditioning of finished prompts (long HPDv3 shards)."""

        for prompt in prompts:
            self.conditions.pop(prompt, None)
        self._contexts.clear()

    def seed_search(self, records, *, num_steps, initial, prune_after=(), keep=()):
        """Best-of-N (no prunes) or PSP on the family's native sampler.

        All particles of ``record_batch`` records advance together through
        ``native_samplers``; every row carries its own sampler state, so a
        record with one candidate and no pruning reproduces ``generate_images``.
        ``num_steps`` counts executed denoiser calls (Scale-RAE: K-1 for K
        flow points).  Pruning ranks the current call's x0 by verifier reward,
        ties by seed then candidate index.
        """

        import torch

        prune_after, keep = tuple(int(v) for v in prune_after), tuple(int(v) for v in keep)
        if len(prune_after) != len(keep) or any(
            not 0 < step < num_steps for step in prune_after
        ):
            raise ValueError("prune steps must lie strictly inside the trajectory")
        boundaries = dict(zip(prune_after, keep))
        records = list(records)
        self.prepare([r.prompt for r in records])
        stepper = self.stepper(num_steps)
        output = []
        for group_start in range(0, len(records), self.record_batch):
            group = records[group_start : group_start + self.record_batch]
            pools = [candidate_seed_pool(r.seed, initial) for r in group]
            rows = [(ri, j) for ri in range(len(group)) for j in range(initial)]
            prompts = [group[ri].prompt for ri, _ in rows]
            state = stepper.begin([pools[ri][j] for ri, j in rows], prompts)
            model_rows = [0] * len(group)
            block_calls = [0] * len(group)
            verifier_calls = [0] * len(group)
            traces = [[] for _ in group]
            dump = os.environ.get("JELLO_DUMP_TRAJECTORY_DIR")
            with torch.inference_mode():
                for step in range(int(num_steps)):
                    prompts = [group[ri].prompt for ri, _ in rows]
                    clean = stepper.step(state, step, prompts)
                    if dump:  # teaser figures: per-call x0 and the post-update x_t, PNG per row seed
                        for kind, images in (("x0", stepper.preview(clean)), ("xt", stepper.preview(state["x"]))):
                            for (ri, j), image in zip(rows, images):
                                out = Path(dump) / str(pools[ri][j])
                                out.mkdir(parents=True, exist_ok=True)
                                image.save(out / f"{kind}_{step + 1:02d}.png")
                    for ri, _ in rows:
                        model_rows[ri] += 1
                        block_calls[ri] += self._step_cost(step)
                    if step + 1 not in boundaries:
                        continue
                    images = stepper.preview(clean)
                    scores = self.score_many(
                        [(group[ri].prompt, image) for (ri, _), image in zip(rows, images)]
                    )
                    survivors = []
                    for ri in range(len(group)):
                        mine = [i for i, (r, _) in enumerate(rows) if r == ri]
                        for i in mine:
                            verifier_calls[ri] += 1
                            traces[ri].append(
                                {
                                    "step": step + 1,
                                    "candidate_index": rows[i][1],
                                    "seed": pools[ri][rows[i][1]],
                                    "score": float(scores[i]),
                                }
                            )
                        ranked = sorted(
                            mine,
                            key=lambda i: (-float(scores[i]), pools[ri][rows[i][1]], rows[i][1]),
                        )
                        survivors.extend(ranked[: boundaries[step + 1]])
                    survivors.sort()
                    stepper.select(state, torch.tensor(survivors, device=state["x"].device))
                    rows = [rows[i] for i in survivors]
                images = stepper.final(state)
            scores = self.score_many(
                [(group[ri].prompt, image) for (ri, _), image in zip(rows, images)]
            )
            for ri, record in enumerate(group):
                mine = [i for i, (r, _) in enumerate(rows) if r == ri]
                verifier_calls[ri] += len(mine)
                winner = min(
                    mine, key=lambda i: (-float(scores[i]), pools[ri][rows[i][1]], rows[i][1])
                )
                output.append(
                    self._record_result(
                        record,
                        image=images[winner],
                        reward=float(scores[winner]),
                        winner_index=rows[winner][1],
                        winner_seed=pools[ri][rows[winner][1]],
                        candidate_seeds=pools[ri],
                        model_rows=model_rows[ri],
                        block_calls=block_calls[ri],
                        verifier_calls=verifier_calls[ri],
                        details={
                            "final_candidates": [
                                {
                                    "candidate_index": rows[i][1],
                                    "seed": pools[ri][rows[i][1]],
                                    "score": float(scores[i]),
                                }
                                for i in mine
                            ],
                            "pruning_trace": traces[ri],
                            "sampler": stepper.name,
                            "num_steps": int(num_steps),
                            "schedule": {
                                "initial": int(initial),
                                "prune_after": list(prune_after),
                                "keep": list(keep),
                            },
                        },
                    )
                )
        return output

    def transition_search(self, records, config, *, method="glass_fks"):
        """GLASS / FKS on the native shifted grid, batched across records."""

        from dataclasses import replace

        from jello.tts.fks import transition_scaling

        records = list(records)
        self.prepare([r.prompt for r in records])
        # GLASS/FKS boundaries and DDPM substeps follow the native grid
        # (PixelUMM shifted DPM grid, Scale-RAE upstream flow points, RAEv2
        # shifted Euler grid); every family batches records together.
        config = replace(
            config,
            step_times=self.stepper(config.num_steps).canonical_times(),
            transition_times=None,
            prompt_batch=self.record_batch,
        )
        pools = [candidate_seed_pool(r.seed, config.num_particles) for r in records]
        self._reset_counters()
        result = transition_scaling(
            self,
            [r.prompt for r in records],
            config,
            method=method,
            seeds_by_prompt=pools,
            prompt_ids=[r.key for r in records],
        )
        count = len(records)
        rows = result.accounting.denoiser_rows
        if rows % count or result.accounting.reward_evaluations % count:
            raise RuntimeError("transition accounting is not uniform across records")
        if self._model_rows != rows:
            raise RuntimeError(
                f"denoiser accounting drifted: counted {rows}, ran {self._model_rows}"
            )
        output = []
        for record, prompt_result, trace in zip(
            records, result.prompt_results, result.metadata["traces"]
        ):
            selected = prompt_result.selected
            output.append(
                self._record_result(
                    record,
                    image=selected.final_image,
                    reward=float(selected.final_score),
                    winner_index=selected.candidate_index,
                    winner_seed=selected.seed,
                    candidate_seeds=pools[len(output)],
                    model_rows=rows // count,
                    block_calls=self._block_calls // count,
                    verifier_calls=result.accounting.reward_evaluations // count,
                    details={
                        "final_candidates": [
                            {
                                "candidate_index": c.candidate_index,
                                "seed": c.seed,
                                "score": c.final_score,
                            }
                            for c in prompt_result.candidates
                        ],
                        "transition_trace": trace,
                        "transition_config": config.to_dict(),
                        "sampler": f"{method}_{config.inner_solver}_native_grid",
                    },
                )
            )
        return output

    def _record_result(
        self,
        record,
        *,
        image,
        reward,
        winner_index,
        winner_seed,
        candidate_seeds,
        model_rows,
        block_calls=None,
        verifier_calls,
        details,
    ):
        return {
            "key": record.key,
            "prompt": record.prompt,
            "seed": record.seed,
            "final_reward": reward,
            "winner_index": int(winner_index),
            "winner_seed": int(winner_seed),
            "candidate_seeds": [int(seed) for seed in candidate_seeds],
            # Per image, per CFG branch: the table's block-call unit.
            "model_rows_per_image": int(model_rows),
            "block_calls_per_image": int(model_rows) * int(self.runtime.num_blocks) if block_calls is None else int(block_calls),
            "scaling_backbone": self.config.scaling_backbone,
            "verifier_calls_per_image": int(verifier_calls),
            "_image": image,
            "details": details,
        }

    # Conventional Euler arms use the same continuous interface. Scale-RAE
    # retains its traced upstream sampler via its existing stepwise adapter.
    def init_state(self, prompt, seed, *, num_steps):
        return {"latents": self.initial_latents(prompt, [seed])}

    def denoise_step(self, state, *, prompt, step, num_steps):
        from jello.tts.glass import LinearPath

        x = state["latents"]
        t = step / num_steps
        clean = self.denoise(x, t, prompt=prompt)
        velocity = (clean - x) / LinearPath().sigma(t)
        return DenoiseStep({"latents": x + velocity / num_steps}, {"latents": clean})

    def decode(self, sample, *, prompt, step, predicted_clean):
        return self.decode_latents(sample["latents"], prompt=prompt)[0]

    def _comparison_rows(self, method, records, results):
        rows = []
        for record, result in zip(records, results):
            details = dict(result["details"])
            details.update(
                block_calls=result["block_calls_per_image"],
                block_calls_unit="per image, one CFG branch",
                verifier_calls=result["verifier_calls_per_image"],
                candidate_seeds=result["candidate_seeds"],
            )
            rows.append(
                {
                    "prompt_index": record.index,
                    "prompt": record.prompt,
                    "seed": record.seed,
                    "method": method,
                    "final_reward": result["final_reward"],
                    "_selected_image": result["_image"],
                    "winner_index": result["winner_index"],
                    "winner_seed": result["winner_seed"],
                    "candidate_count": len(result["candidate_seeds"]),
                    "compute_evaluations": result["model_rows_per_image"],
                    "pruning_trace": details.pop("pruning_trace", []),
                    "details": details,
                }
            )
        return rows

    def transition_config(self, config):
        from jello.tts.fks import TransitionConfig

        return TransitionConfig(
            **{
                "num_steps": config.denoising_steps,
                "num_particles": config.bon_samples,
                "start_seed": config.start_seed,
                "seed_step": config.seed_step,
                **dict(config.transition),
            }
        )

    def run_method(self, *, method, prompt_records, config, schedule):
        from jello.tts.runner import _run_core_method

        if method == "loop" and self.config.scaling_backbone == "jello":
            search = [SearchRecord(r.index, r.prompt, r.seed) for r in prompt_records]
            results = self.seed_search(search, num_steps=config.denoising_steps, initial=1)
            return self._comparison_rows(method, prompt_records, results)
        if method in {"bon", "psp", "glass_fks"} or (
            self.config.scaling_backbone == "jello" and method in {"glass", "fks"}
        ) or (
            self.family == "pixelumm" and method != "loop"
        ):
            search = [SearchRecord(r.index, r.prompt, r.seed) for r in prompt_records]
            if method == "bon":
                results = self.seed_search(
                    search, num_steps=config.denoising_steps, initial=config.bon_samples
                )
            elif method == "psp":
                results = self.seed_search(
                    search,
                    num_steps=config.denoising_steps,
                    initial=schedule.initial_candidates,
                    prune_after=schedule.prune_steps,
                    keep=schedule.keep_counts,
                )
            else:
                results = self.transition_search(
                    search, self.transition_config(config), method=method
                )
            return self._comparison_rows(method, prompt_records, results)
        if method in {"glass", "fks", "glass_fks"}:
            self._reset_counters()
            rows = _run_core_method(
                self,
                method=method,
                records=prompt_records,
                config=config,
                schedule=schedule,
            )
            count = max(1, len(prompt_records))
            for row in rows:
                evidence = row["details"]["sampler_metadata"]
                # Per image and per CFG branch, like every other arm; the
                # physical (both-branch) total is kept only as evidence.
                evidence["model_rows_per_image"] = self._model_rows / count
                evidence["physical_model_rows_total"] = self._physical_rows
                row["details"]["block_calls"] = (
                    row["compute_evaluations"] * self.runtime.num_blocks
                )
                row["details"]["verifier_calls"] = self._verifier_calls / count
            return rows
        if method == "loop":
            return self._run_loop(prompt_records, config)
        if method == "bon" and not self.family.startswith("scale_rae"):
            return self._run_native(prompt_records, config, dense=True)
        if self.family.startswith("scale_rae"):
            adapter = self._scale_adapter(config, dense=True)
        else:
            adapter = self
        return _run_core_method(
            adapter,
            method=method,
            records=prompt_records,
            config=config,
            schedule=schedule,
        )

    def _scale_adapter(self, config, *, dense):
        from dataclasses import replace

        from jello.tts.scale_rae_stepwise import RaeStepwiseAdapter, RaeStepwiseSettings
        from jello.genome.representation import LoopGenome

        genome = LoopGenome(32).to_dict() if dense else config.loop_genome
        settings = RaeStepwiseSettings(
            model_name=config.model_name,
            height=config.height,
            width=config.width,
            device=self.runtime.device,
            dtype=self.runtime.dtype,
            guidance_scale=self.runtime.guidance_scale,
            loop_genome=genome,
            rae_code_path=self.runtime.rae_code_path,
        )
        self._dense = False
        return RaeStepwiseAdapter(
            replace(config, loop_genome=genome),
            settings,
            generator=self._load(),
            scorer=self,
        )

    def _run_loop(self, records, config):
        if self.family.startswith("scale_rae"):
            adapter = self._scale_adapter(config, dense=False)
            rows = adapter.run_loop(prompt_records=records, config=config)
            costs = adapter.executed_block_calls(
                config.loop_genome,
                configured_flow_points=config.denoising_steps + 1,
                actual_denoising_calls=config.denoising_steps,
            )
            for row in rows:
                row["details"]["block_calls"] = sum(costs)
            return rows
        return self._run_native(records, config, dense=False)

    def _run_native(self, records, config, *, dense):
        from jello.genome.representation import LoopGenome, TimeSpecificLoopGenome

        gen = self._load()
        if self.family == "pixelumm":
            from jello.models.pixelumm import compile_schedule
        elif self.family == "minit2i_b16":
            from jello.models.minit2i import compile_schedule
        else:
            from jello.models.raev2 import compile_schedule
        raw = None if dense else config.loop_genome
        if raw and (raw.get("time_specific") or "step_genomes" in raw):
            genome = TimeSpecificLoopGenome.from_dict(raw)
        else:
            genome = (
                LoopGenome.from_dict(raw)
                if raw
                else LoopGenome(self.runtime.num_blocks)
            )
        compiled = compile_schedule(
            genome, config.denoising_steps, num_blocks=self.runtime.num_blocks
        )
        gen.set_loop_schedule(compiled)
        if dense:
            assert_adapter_free(gen)
        self._dense = False
        rows = []
        self.prepare([r.prompt for r in records])
        import torch

        n = config.bon_samples if dense else 1
        # Candidate 0 is the record's own (no-loop) seed.
        pools = [candidate_seed_pool(r.seed, n) for r in records]
        for record, seeds in zip(records, pools):
            with torch.inference_mode():
                images = gen.generate_images(
                    {
                        "prompts": [record.prompt],
                        "conditionings": self.conditions[record.prompt],
                    },
                    images_per_prompt=n,
                    row_seeds=seeds,
                )[0]
            scores = self.score_many([(record.prompt, image) for image in images])
            winner = max(range(n), key=lambda i: (scores[i], -i))
            rows.append(
                {
                    "final_reward": scores[winner],
                    "winner_index": winner,
                    "winner_seed": seeds[winner],
                    "candidate_count": n,
                    "compute_evaluations": n * config.denoising_steps,
                    "_selected_image": images[winner],
                    "details": {
                        "block_calls": sum(compiled.num_block_calls_per_step) * n,
                        "verifier_calls": n,
                        "sampler": "native",
                        "candidate_scores": scores,
                        "candidate_seeds": list(seeds),
                    },
                }
            )
        return rows

    def provenance(self):
        return {
            "adapter": "continuous_generator",
            "family": self.family,
            "canonical_time": "noise_to_data",
            "baseline_backbone": self.config.scaling_backbone,
            "loop_genome": self.config.loop_genome if self.config.scaling_backbone == "jello" else None,
            "learned_state": self.config.learned_state if self.config.scaling_backbone == "jello" else None,
            "block_calls_unit": "per image, one CFG branch",
            "candidate_seed_stride": CANDIDATE_SEED_STRIDE,
            "runtime": self.runtime.to_dict(),
        }


class InMemoryScorer:
    """Feed PIL images to a path-based batched scorer through in-memory PNGs.

    PNG is lossless, so the reward equals the one on the saved file, without
    touching disk.
    """

    def __init__(self, scorer):
        self.scorer = scorer
        self.model = getattr(scorer, "model", None)

    def score_many(self, pairs):
        from io import BytesIO

        buffers = []
        for prompt, image in pairs:
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            buffer.seek(0)
            buffers.append((prompt, buffer))
        return [float(value) for value in self.scorer.score_many(buffers)]


def make_transition_adapter(config):
    return GeneratorTransitionAdapter(config)
