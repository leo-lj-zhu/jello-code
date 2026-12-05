"""Scale-RAE Euler adapter for best-of-N and Progressive Seed Pruning.

The shared scaling core counts forwards, whereas Scale-RAE stores flow points.
Thus ``config.denoising_steps=S`` means ``K=S+1`` upstream flow points. The
final state follows the installed upstream sampler; previews use x0=xt-sigma*v
from the existing forward, without another model evaluation. Euler intervals
are traced from that sampler without invoking a model, rather than assuming
that different upstream transport implementations have identical call orders.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from typing import Any

from jello.genome.damping import normalize_loop_damping
from jello.tts.runner import (
    ComparisonConfig,
    PromptRecord,
    register_scaling_adapter,
    registered_scaling_adapters,
)
from jello.models.scale_rae import (
    DEFAULT_DECODER_REPO,
    DEFAULT_MODEL_WEIGHTS,
    DEFAULT_MODEL_WEIGHTS_9_8B,
    DEFAULT_NUM_BLOCKS,
    RaeImageGenerator,
    _as_genome,
    _flow_samples_to_latents,
    _seeded_noise,
    compile_schedule,
)
from jello.genome.representation import LoopGenome, TimeSpecificLoopGenome
from jello.tts.scaling import DenoiseStep
from jello.genome.topology import canonical_model_id


def _trace_euler_intervals(flow: Any) -> tuple[tuple[float, float, bool], ...]:
    """Trace interval order and whether time casting follows initial/state dtype.

    The transport sampler casts every timestep using the initial tensor, while
    the older RF sampler casts using its evolving state. Changing the dummy
    carry to float64 makes that distinction observable without a model call.
    All recorded scalar values have the upstream torch.tensor rounding.
    """
    import torch

    if str(getattr(flow, "step_type", "euler")).lower() != "euler":
        raise RuntimeError("Scale-RAE scaling supports Euler transport only")
    intervals: list[tuple[float, float, bool]] = []

    class TraceFlow:
        def __getattr__(self, name: str) -> Any:
            return getattr(flow, name)

        def advance(self, x: Any, current: Any, next_time: Any) -> Any:
            intervals.append(
                (
                    float(current.flatten()[0]),
                    float(next_time.flatten()[0]),
                    current.dtype == torch.float32,
                )
            )
            return x.to(torch.float64)

        def step_fn(
            self,
            model: Any,
            x: Any,
            current: Any,
            next_time: Any,
            denoised_fn: Any,
            model_kwargs: Any,
        ) -> tuple[Any]:
            return (self.advance(x, current, next_time),)

        euler_forward = step_fn

        def euler_sample(
            self,
            model: Any,
            x: Any,
            current: Any,
            next_time: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            return self.advance(x, current, next_time)

    # Explicit terminal noise prevents RNG use. The dummy shape is irrelevant
    # to interval selection and never enters the pretrained model.
    type(flow).p_sample_loop(
        TraceFlow(),
        None,
        (1, 1, 1, 1),
        x_end=torch.zeros(1, 1, 1, 1),
        model_kwargs={},
        device=torch.device("cpu"),
        progress=False,
        clip_denoised=False,
    )
    return tuple(intervals)


@dataclass
class RaeStepwiseSettings:
    model_name: str | None = None
    transformer_weights: str | None = None
    pipeline_weights: str | None = None
    pipeline_name: str = "scale_rae"
    device: str = "cuda"
    dtype: str = "float32"
    height: int = 224
    width: int = 224
    guidance_scale: float = 1.0
    num_blocks: int = DEFAULT_NUM_BLOCKS
    score_batch_size: int = 16
    encode_batch_size: int = 1
    loop_batch_size: int = 8
    loop_damping: str | None = "block"
    damped: bool | None = None
    loop_genome: Mapping[str, Any] | None = None
    loop_label: str | None = None
    rae_code_path: str | None = None
    rae_decoder_repo: str = DEFAULT_DECODER_REPO
    rae_max_new_tokens: int = 512
    rae_prompt_template: str = "Generate an image of {prompt}"
    rae_prompt_cache_dir: str | None = None
    rae_diffusion_fp32: bool = True
    torch_compile: bool = False
    torch_compile_mode: str = "default"
    torch_compile_cache_dir: str | None = None
    matmul_precision: str = "highest"
    extra: Mapping[str, Any] = field(default_factory=dict)

    def resolved_loop_damping(self) -> str:
        return normalize_loop_damping(self.loop_damping, damped=self.damped)

    def resolved_transformer_weights(self) -> str:
        if self.transformer_weights:
            return self.transformer_weights
        if (
            canonical_model_id(self.model_name or "scale_rae_dit2_4b")
            == "scale_rae_dit9_8b"
        ):
            return DEFAULT_MODEL_WEIGHTS_9_8B
        return DEFAULT_MODEL_WEIGHTS


class RaeStepwiseAdapter:
    def __init__(
        self,
        config: ComparisonConfig,
        settings: RaeStepwiseSettings | None = None,
        *,
        generator: Any | None = None,
        scorer: Any | None = None,
    ) -> None:
        self.config = config
        self.settings = settings or RaeStepwiseSettings(
            model_name=config.model_name,
            transformer_weights=config.transformer_weights,
            height=config.height,
            width=config.width,
            loop_genome=config.loop_genome,
        )
        if self.settings.model_name is None:
            self.settings.model_name = config.model_name
        if canonical_model_id(self.settings.model_name) not in {
            "scale_rae_dit2_4b",
            "scale_rae_dit9_8b",
        }:
            raise ValueError(
                f"unsupported Scale-RAE model {self.settings.model_name!r}"
            )
        if self.settings.num_blocks != DEFAULT_NUM_BLOCKS:
            raise ValueError("Scale-RAE comparisons require a 32-block genome")
        if (self.settings.height, self.settings.width) != (224, 224):
            raise ValueError("the Scale-RAE SigLIP2 decoder requires 224x224 output")
        if (config.height, config.width) != (self.settings.height, self.settings.width):
            raise ValueError(
                "comparison config and Scale-RAE runtime resolutions must match"
            )
        if (
            not math.isfinite(self.settings.guidance_scale)
            or self.settings.guidance_scale < 0
        ):
            raise ValueError("guidance_scale must be finite and nonnegative")
        if self.settings.loop_batch_size < 1:
            raise ValueError("loop_batch_size must be positive")
        self._generator: Any | None = generator
        self._scorer: Any | None = scorer
        self._embeddings: dict[str, Any] = {}
        self._installed_key: str | None = None
        self._active_schedule: Any | None = None
        self._observed_calls: dict[str, dict[int, int]] = {}
        self._flow_plans: dict[Any, tuple[tuple[float, float, bool], ...]] = {}

    def _genome(self) -> LoopGenome | TimeSpecificLoopGenome:
        value = self.settings.loop_genome
        if value is None:
            value = self.config.loop_genome
        return LoopGenome(DEFAULT_NUM_BLOCKS) if value is None else _as_genome(value)

    @staticmethod
    def _key(genome: Any, flow_points: int) -> str:
        parsed = _as_genome(genome)
        return json.dumps(
            {"genome": parsed.to_dict(), "flow_points": flow_points}, sort_keys=True
        )

    def _build_generator(self) -> Any:
        if self._generator is None:
            from jello.search.evaluator import EvaluationConfig

            values = {
                "evaluator": "scale_rae",
                "model_name": self.settings.model_name,
                "transformer_weights": self.settings.transformer_weights
                or self.config.transformer_weights
                or self.settings.resolved_transformer_weights(),
                "pipeline_weights": self.settings.pipeline_weights
                or self.settings.rae_decoder_repo,
                "pipeline_name": "scale_rae",
                "device": self.settings.device,
                "dtype": self.settings.dtype,
                "height": self.settings.height,
                "width": self.settings.width,
                "num_blocks": self.settings.num_blocks,
                "denoising_steps": self.config.denoising_steps + 1,
                "guidance_scale": self.settings.guidance_scale,
                "measure_tmacs": False,
                "loop_damping": self.settings.resolved_loop_damping(),
                "rae_code_path": self.settings.rae_code_path,
                "rae_decoder_repo": self.settings.rae_decoder_repo,
                "rae_max_new_tokens": self.settings.rae_max_new_tokens,
                "rae_prompt_template": self.settings.rae_prompt_template,
                "rae_prompt_cache_dir": self.settings.rae_prompt_cache_dir,
                "rae_diffusion_fp32": self.settings.rae_diffusion_fp32,
                "torch_compile": self.settings.torch_compile,
                "torch_compile_mode": self.settings.torch_compile_mode,
                "torch_compile_cache_dir": self.settings.torch_compile_cache_dir,
                "matmul_precision": self.settings.matmul_precision,
            }
            self._generator = RaeImageGenerator(EvaluationConfig.from_mapping(values))
        return self._generator

    def _install_genome(self, *, num_steps: int) -> None:
        if num_steps < 1:
            raise ValueError("Scale-RAE requires at least one denoiser call")
        genome = self._genome()
        points = int(num_steps) + 1
        key = self._key(genome, points) + self.settings.resolved_loop_damping()
        if key == self._installed_key:
            return
        schedule = compile_schedule(
            genome,
            points,
            num_blocks=self.settings.num_blocks,
            loop_damping=self.settings.resolved_loop_damping(),
        )
        generator = self._build_generator()
        generator.set_loop_schedule(schedule)
        self._active_schedule = schedule
        self._installed_key = key

    def prepare(self, prompts: Sequence[str]) -> None:
        generator = self._build_generator()
        missing = [p for p in dict.fromkeys(prompts) if p not in self._embeddings]
        if missing:
            encoded = generator.encode_prompts(
                missing, batch_size=self.settings.encode_batch_size
            )
            conditions = generator._conditioning_from_embeddings(encoded, len(missing))
            if conditions is None:
                raise RuntimeError(
                    "stepwise Scale-RAE requires reusable full-sequence query conditioning"
                )
            self._embeddings.update(
                {p: conditions[i : i + 1] for i, p in enumerate(missing)}
            )
        self._install_genome(num_steps=int(self.config.denoising_steps))

    def init_state(self, prompt: str, seed: int, *, num_steps: int) -> dict[str, Any]:
        self.prepare([prompt])
        self._install_genome(num_steps=int(num_steps))
        generator = self._build_generator()
        head = generator.model.diff_head
        flow = head.inference_flow
        condition = self._embeddings[prompt].to(self.settings.device)
        channels, height, width = generator._diffusion_noise_shape()
        samples = _seeded_noise(
            seed,
            (1, channels, height, width),
            device=condition.device,
            dtype=condition.dtype,
            noise_std=getattr(flow, "noise_std", None),
            noise_mean=getattr(flow, "noise_mean", None),
        )
        times = tuple(
            float(flow.sampler_timesteps[i]) for i in reversed(flow.used_timesteps)
        )
        if len(times) != int(num_steps) + 1:
            raise RuntimeError(
                "Scale-RAE flow points do not match the requested forward count"
            )
        plan_key = (type(flow), times)
        if plan_key not in self._flow_plans:
            self._flow_plans[plan_key] = _trace_euler_intervals(flow)
        intervals = self._flow_plans[plan_key]
        if len(intervals) != int(num_steps):
            raise RuntimeError(
                "installed Scale-RAE Euler sampler does not execute K-1 forwards"
            )
        return {
            "samples": samples,
            "times": times,
            "intervals": intervals,
            "initial_dtype": samples.dtype,
            "step": 0,
            "prompt": prompt,
            "seed": int(seed),
        }

    def denoise_step(
        self, state: Mapping[str, Any], *, prompt: str, step: int, num_steps: int
    ) -> DenoiseStep:
        return self.denoise_batch(
            (state,), prompt=prompt, step=step, num_steps=num_steps
        )[0]

    def denoise_batch(
        self,
        states: Sequence[Mapping[str, Any]],
        *,
        prompt: str,
        step: int,
        num_steps: int,
    ) -> list[DenoiseStep]:
        import torch

        if not states:
            return []
        batch_size = int(self.settings.loop_batch_size)
        if len(states) > batch_size:
            return [
                result
                for start in range(0, len(states), batch_size)
                for result in self.denoise_batch(
                    states[start : start + batch_size],
                    prompt=prompt,
                    step=step,
                    num_steps=num_steps,
                )
            ]
        if not 0 <= step < num_steps:
            raise ValueError("denoising step outside requested horizon")
        self.prepare([prompt])
        self._install_genome(num_steps=int(num_steps))
        for state in states:
            if (
                state["step"] != step
                or state["prompt"] != prompt
                or len(state["times"]) != num_steps + 1
            ):
                raise ValueError("Scale-RAE states must share prompt, step and horizon")
            if (
                state["intervals"] != states[0]["intervals"]
                or state["samples"].dtype != states[0]["samples"].dtype
            ):
                raise ValueError("Scale-RAE states must share timesteps and dtype")
        head = self._build_generator().model.diff_head
        flow = head.inference_flow
        samples = torch.cat([s["samples"] for s in states])
        rows = len(states)
        condition = (
            self._embeddings[prompt]
            .to(samples.device)
            .expand((rows,) + tuple(self._embeddings[prompt].shape[1:]))
        )
        # Match upstream tensor construction and per-iteration dtype exactly.
        current, next_time, initial_cast = states[0]["intervals"][step]
        time_dtype = states[0]["initial_dtype"] if initial_cast else samples.dtype
        u_t = torch.tensor(current, device=samples.device).repeat(rows).to(time_dtype)
        u_s = torch.tensor(next_time, device=samples.device).repeat(rows).to(time_dtype)
        sigma_t, sigma_s = flow.get_sigmas(u_t), flow.get_sigmas(u_s)
        cfg = self.settings.guidance_scale > 1.0
        model_input = torch.cat([samples, samples]) if cfg else samples
        timestep = torch.cat([sigma_t, sigma_t]) if cfg else sigma_t
        with torch.inference_mode():
            if cfg:
                velocity = head.model.forward_with_cfg(
                    model_input,
                    timestep,
                    y=condition,
                    cfg_scale=self.settings.guidance_scale,
                    cfg_interval=head.cfg_interval,
                )[:rows]
            else:
                velocity = head.model.forward(model_input, timestep, y=condition)
            if velocity.shape != samples.shape:
                raise RuntimeError("Scale-RAE velocity shape differs from flow state")
            delta = (sigma_s - sigma_t).view(-1, 1, 1, 1)
            next_samples = samples + delta * velocity
            clean = samples - sigma_t.view(-1, 1, 1, 1) * velocity
        schedule = self._active_schedule
        program = schedule._step_for_timestep(timestep)
        calls = schedule.genome_at(program).num_block_calls
        observed = self._observed_calls.setdefault(
            self._key(self._genome(), num_steps + 1), {}
        )
        if step in observed and observed[step] != calls:
            raise RuntimeError(
                "candidate timestep dtype changed its loop program; cannot reuse cost accounting"
            )
        observed[step] = calls
        return [
            DenoiseStep(
                next_state={
                    **state,
                    "samples": next_samples[i : i + 1],
                    "step": step + 1,
                },
                predicted_clean={"samples": clean[i : i + 1]},
                timestep=sigma_t[i : i + 1],
            )
            for i, state in enumerate(states)
        ]

    def decode(
        self,
        sample: Mapping[str, Any],
        *,
        prompt: str,
        step: int,
        predicted_clean: bool,
    ) -> Any:
        del prompt, step, predicted_clean
        import torch

        generator = self._build_generator()
        with torch.inference_mode():
            images = generator._decode(
                _flow_samples_to_latents(sample["samples"], generator.model.diff_head)
            )
        if len(images) != 1:
            raise RuntimeError(
                "Scale-RAE decode must return exactly one image per particle"
            )
        return images[0]

    def _load_scorer(self) -> Any:
        if self._scorer is None:
            from jello.rewards.imagereward_compat import load_image_reward

            rm = load_image_reward()
            model = rm.load(self.config.reward_name, device=self.settings.device)
            self._scorer = getattr(model, "_orig_mod", model)
        return self._scorer

    def score(self, prompt: str, image: Any) -> float:
        import torch

        with torch.inference_mode():
            return float(self._load_scorer().score(prompt, image))

    def score_many(self, pairs: Sequence[tuple[str, Any]]) -> list[float]:
        return [self.score(prompt, image) for prompt, image in pairs]

    def executed_block_calls(
        self, genome: Any, *, configured_flow_points: int, actual_denoising_calls: int
    ) -> tuple[int, ...]:
        """Return observed per-particle traversals, preserving legacy dispatch.

        Nonuniform schedules need a completed trajectory first. This avoids
        inferring program indices from unshifted sigma or guessed model dtypes.
        CFG's physical row multiplier is reported separately in provenance.
        """
        if configured_flow_points != actual_denoising_calls + 1:
            raise ValueError("Scale-RAE K flow points must correspond to K-1 forwards")
        parsed = (
            LoopGenome(DEFAULT_NUM_BLOCKS) if genome is None else _as_genome(genome)
        )
        schedule = compile_schedule(parsed, configured_flow_points)
        costs = schedule.num_block_calls_per_step
        if len(set(costs)) == 1:
            return (costs[0],) * actual_denoising_calls
        observed = self._observed_calls.get(
            self._key(parsed, configured_flow_points), {}
        )
        if set(observed) != set(range(actual_denoising_calls)):
            raise RuntimeError(
                "exact time-specific loop accounting requires a completed Scale-RAE trajectory"
            )
        return tuple(observed[i] for i in range(actual_denoising_calls))

    def run_loop(
        self, *, prompt_records: Sequence[PromptRecord], config: ComparisonConfig
    ) -> list[dict[str, Any]]:
        from jello.tts.runner import _core_result_rows
        from jello.tts.scaling import BestOfNConfig, best_of_n

        self.config = config
        result = best_of_n(
            self,
            tuple(r.prompt for r in prompt_records),
            BestOfNConfig(num_steps=config.denoising_steps, num_candidates=1),
            seeds_by_prompt=tuple((r.seed,) for r in prompt_records),
            prompt_ids=tuple(r.index for r in prompt_records),
        )
        return _core_result_rows(result, method="loop", records=prompt_records)

    def provenance(self) -> dict[str, Any]:
        return {
            "adapter": "scale_rae_stepwise",
            "configured_flow_points": self.config.denoising_steps + 1,
            "actual_denoising_calls": self.config.denoising_steps,
            "transformer_weights": self.settings.transformer_weights
            or self.config.transformer_weights
            or self.settings.resolved_transformer_weights(),
            "decoder_repo": self.settings.rae_decoder_repo,
            "cfg_rows_per_image": 2 if self.settings.guidance_scale > 1 else 1,
            "loop_damping": self.settings.resolved_loop_damping(),
            "rae_prompt_template": self.settings.rae_prompt_template,
            "matmul_precision": self.settings.matmul_precision,
            "sampler_interval_order": "traced_from_installed_upstream_Euler_sampler",
            "timestep_dispatch": "existing_RaeLoopSchedule_sigma_mapping",
        }


def make_stepwise_adapter(config: ComparisonConfig) -> RaeStepwiseAdapter:
    return RaeStepwiseAdapter(config)


ScaleRAEStepwiseAdapter = RaeStepwiseAdapter
ScaleRAEStepwiseSettings = RaeStepwiseSettings

for _name in ("scale_rae", "scale_rae_dit2_4b", "scale_rae_dit9_8b"):
    if _name not in registered_scaling_adapters():
        register_scaling_adapter(_name, make_stepwise_adapter)
