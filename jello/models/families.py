"""Model adapters for the paper backbones."""


from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from jello.genome.damping import normalize_loop_damping


from .scale_rae import (
    compile_schedule as compile_rae_schedule,
    RaeImageGenerator,
)
from jello.genome.representation import LoopGenome, TimeSpecificLoopGenome
from jello.genome.topology import ModelTopology, canonical_model_id, get_topology


Genome = LoopGenome | TimeSpecificLoopGenome


def _as_genome(genome: Genome | Mapping[str, Any]) -> Genome:
    if isinstance(genome, LoopGenome):
        return genome
    if isinstance(genome, TimeSpecificLoopGenome):
        return genome
    if (
        genome.get("time_specific") is True
        or "step_genomes" in genome
        or "genomes" in genome
        or "schedules" in genome
        or "repeats" in genome
    ):
        return TimeSpecificLoopGenome.from_dict(genome)
    return LoopGenome.from_dict(genome)


def genome_num_steps(genome: Genome | Mapping[str, Any] | None) -> int | None:
    """Return a genome's own denoising-step count, or ``None``.

    When K is an evolvable trait the authoritative step count lives on the
    candidate, not in the run config -- ``config.denoising_steps`` is only a
    seed/default.  A static :class:`LoopGenome` has no K of its own and
    returns ``None`` so legacy behaviour is untouched.
    """

    if genome is None:
        return None
    value = getattr(genome, "num_steps", None)
    if value is None and isinstance(genome, Mapping):
        value = genome.get("num_steps")
    if value is None or isinstance(value, bool) or callable(value):
        return None
    try:
        steps = int(value)
    except (TypeError, ValueError):
        return None
    return steps if steps > 0 else None


def resolve_num_steps(
    genome: Genome | Mapping[str, Any] | None, default_steps: Any
) -> int:
    """Resolve the K to schedule for one candidate.

    The genome wins; the config value is the fallback for static/legacy
    genomes.  The resolved value is validated here rather than deep inside a
    scheduler so a bad K fails with an obvious message.
    """

    steps = genome_num_steps(genome)
    if steps is None:
        if default_steps is None:
            raise ValueError(
                "cannot resolve denoising steps: the genome carries no "
                "num_steps and no default was supplied"
            )
        steps = int(default_steps)
    if steps <= 0:
        raise ValueError(f"denoising steps must be positive, got {steps}")
    return steps


def _rae_generator(config: Any, *, steps: int | None = None) -> Any:
    """Build the lazy Scale-RAE generator.

    The upstream Scale-RAE package is intentionally imported only when a real
    model-backed evaluation starts.  This keeps all genome/search modules
    importable in the repository's CPU smoke environment.
    """

    from .scale_rae import DEFAULT_NUM_STEPS

    if steps is not None:
        # ``RaeImageGenerator`` reads the same generic EvaluationConfig object;
        # a shallow attribute shim avoids mutating the immutable config while
        # preserving the candidate's runtime step default.
        import dataclasses

        try:
            config = dataclasses.replace(config, denoising_steps=int(steps))
        except TypeError:
            setattr(config, "denoising_steps", int(steps))
    generator = RaeImageGenerator(config)
    generator.num_inference_steps = int(
        steps if steps is not None else getattr(config, "denoising_steps", DEFAULT_NUM_STEPS)
    )
    return generator


def _rae_apply_genome(
    generator: Any,
    genome: Genome | Mapping[str, Any],
    *,
    steps: int,
    num_blocks: int,
    genome_name: str,
    loop_damping: str | None = None,
    trainable: bool = False,
    learned_state: Mapping[str, Any] | None = None,
) -> None:
    """Compile and install a Scale-RAE LightningDiT loop schedule."""

    steps = resolve_num_steps(genome, steps)
    schedule = compile_rae_schedule(
        genome,
        num_inference_steps=steps,
        num_blocks=int(num_blocks),
        name=genome_name,
        attributes={"static_across_timesteps": not isinstance(genome, TimeSpecificLoopGenome)},
        loop_damping=loop_damping,
    )
    if not hasattr(generator, "set_loop_schedule"):
        raise TypeError(
            "Scale-RAE generator must expose set_loop_schedule() for loop installation"
        )
    generator.set_loop_schedule(
        schedule,
        trainable=bool(trainable),
        learned_state=learned_state,
    )
    generator.num_inference_steps = steps


def _pixelumm_compile_schedule(
    genome: Genome | Mapping[str, Any],
    num_inference_steps: int,
    **kwargs: Any,
) -> Any:
    """Compile a PixelUMM decoder-layer loop schedule, importing it lazily.

    The compiler lives with the backend in :mod:`jello.models.pixelumm`
    (which needs torch and the upstream PixelUMM checkout only when a model is
    actually loaded); importing it on call keeps this module importable on a
    machine without either.
    """

    from .pixelumm import compile_schedule

    return compile_schedule(genome, num_inference_steps, **kwargs)


def _pixelumm_generator(config: Any, *, steps: int | None = None) -> Any:
    """Build the lazy PixelUMM generator.

    The upstream NVIDIA PixelUMM package and torch are imported only when a
    real model-backed evaluation starts, mirroring :func:`_rae_generator`.
    """

    from .pixelumm import PixelUMMImageGenerator

    if steps is not None:
        import dataclasses

        try:
            config = dataclasses.replace(config, denoising_steps=int(steps))
        except TypeError:
            setattr(config, "denoising_steps", int(steps))
    generator = PixelUMMImageGenerator(config)
    if steps is not None:
        generator.num_inference_steps = int(steps)
    return generator


def _pixelumm_apply_genome(
    generator: Any,
    genome: Genome | Mapping[str, Any],
    *,
    steps: int,
    num_blocks: int,
    genome_name: str,
    loop_damping: str | None = None,
    trainable: bool = False,
    learned_state: Mapping[str, Any] | None = None,
) -> None:
    """Compile and install a PixelUMM decoder-layer loop schedule."""

    steps = resolve_num_steps(genome, steps)
    schedule = _pixelumm_compile_schedule(
        genome,
        steps,
        num_blocks=int(num_blocks),
        name=genome_name,
        attributes={"static_across_timesteps": not isinstance(genome, TimeSpecificLoopGenome)},
        loop_damping=normalize_loop_damping(loop_damping),
    )
    if not hasattr(generator, "set_loop_schedule"):
        raise TypeError(
            "PixelUMM generator must expose set_loop_schedule() for loop installation"
        )
    generator.set_loop_schedule(
        schedule,
        trainable=bool(trainable),
        learned_state=learned_state,
    )
    generator.num_inference_steps = steps


def _hidream_o1_compile_schedule(
    genome: Genome | Mapping[str, Any],
    num_inference_steps: int,
    **kwargs: Any,
) -> Any:
    """Compile a HiDream-O1 decoder-layer loop schedule, importing it lazily."""

    from .hidream_o1 import compile_schedule

    return compile_schedule(genome, num_inference_steps, **kwargs)


def _hidream_o1_generator(config: Any, *, steps: int | None = None) -> Any:
    """Build the lazy HiDream-O1-Image generator (upstream code loads on first use)."""

    from .hidream_o1 import HiDreamO1ImageGenerator

    if steps is not None:
        import dataclasses

        try:
            config = dataclasses.replace(config, denoising_steps=int(steps))
        except TypeError:
            setattr(config, "denoising_steps", int(steps))
    generator = HiDreamO1ImageGenerator(config)
    if steps is not None:
        generator.num_inference_steps = int(steps)
    return generator


def _hidream_o1_apply_genome(generator: Any, genome: Genome | Mapping[str, Any], **kwargs: Any) -> None:
    """Install a decoder-layer loop schedule: the PixelUMM path with HiDream's compiler."""

    steps = resolve_num_steps(genome, kwargs.pop("steps"))
    loop_damping = kwargs.pop("loop_damping", None)
    schedule = _hidream_o1_compile_schedule(
        genome,
        steps,
        num_blocks=int(kwargs.pop("num_blocks")),
        name=kwargs.pop("genome_name"),
        attributes={"static_across_timesteps": not isinstance(genome, TimeSpecificLoopGenome)},
        loop_damping=normalize_loop_damping(loop_damping),
    )
    generator.set_loop_schedule(
        schedule,
        trainable=bool(kwargs.pop("trainable", False)),
        learned_state=kwargs.pop("learned_state", None),
    )
    if kwargs:
        raise TypeError(f"unexpected apply_genome arguments: {sorted(kwargs)}")
    generator.num_inference_steps = steps


#: Defaults of the capability fields on :class:`ModelAdapter`.  Also what a
#: stub adapter that predates a capability is treated as having.
_CAPABILITY_DEFAULTS: dict[str, Any] = {
    "supports_learned_state": False,
    "supports_adaptation": False,
    "dead_last_entry": False,
    "reports_denoising_calls": False,
    "tmac_mode": "calflops",
    "cfg_rows_per_image": None,
}


@dataclass(frozen=True)
class ModelAdapter:
    """Per-family hooks the evaluator needs to run a loop genome.

    ``model_ids`` are the canonical model names this adapter serves.
    ``default_guidance_scale`` is the value the repository's generator wrapper
    is fixed to; the evaluator refuses a config that asks for a different one
    rather than silently generating at the wrapper's value.
    """

    family: str
    model_ids: tuple[str, ...]
    build_generator: Callable[[Any], Any]
    apply_genome: Callable[..., None]
    compile_schedule: Callable[..., Any]
    default_guidance_scale: float
    supports_loops: bool = True
    notes: str | None = None
    guidance_scale_overrides: Mapping[str, float] = field(
        default_factory=dict
    )
    # --- evaluator capabilities ---------------------------------------
    # ``DiffusionEvaluator`` reads these instead of testing for a family
    # name, so a new family opts in to a behaviour by declaring it here.  The
    # defaults describe a plain Diffusers family (PixArt/Flux): no learned
    # state, no Lamarckian inner loop, K steps are K model calls, and compute
    # comes from a calflops profile of the transformer.
    #
    # ``apply_genome`` accepts ``trainable``/``learned_state`` and the
    # evaluator threads a candidate's learned loop gates/adapters through it.
    supports_learned_state: bool = False
    # ``DiffusionEvaluator.adapt`` (the Lamarckian ImageReward inner loop) is
    # implemented for this family.  Requires ``supports_learned_state``.
    supports_adaptation: bool = False
    # The sampler runs K-1 denoiser calls for K configured flow points (the
    # last genome entry is never executed), so executed calls come from
    # :meth:`denoising_calls_for` rather than K.
    dead_last_entry: bool = False
    # The generator exposes ``actual_denoising_calls`` after a schedule is
    # installed and the evaluator accounts compute from it.  When the family
    # has no dead entry the reported value must equal K, which the evaluator
    # enforces so a sampler that silently runs a different number of calls
    # cannot mis-account compute.
    reports_denoising_calls: bool = False
    # How compute is turned into MACs: ``calflops`` profiles the live
    # transformer (PixArt/Flux); ``calibrated_profile`` reads a one-time
    # per-block/per-call MAC profile (Scale-RAE); ``block_calls`` means the
    # family has no MAC profile yet, so the compute unit is block calls and
    # TMACs are recorded as unavailable.
    tmac_mode: str = "calflops"
    # Rows the transformer runs per image (2 under classifier-free guidance).
    # Recorded in provenance/metrics for ``block_calls`` families, whose
    # block-call count covers ONE branch, so a later TMAC conversion can
    # apply the constant.  ``None``: not recorded.
    cfg_rows_per_image: int | None = None

    def denoising_calls_for(self, num_steps: int) -> int:
        """Denoiser calls the sampler makes for ``num_steps`` configured steps."""

        steps = int(num_steps)
        return steps - 1 if self.dead_last_entry else steps

    def guidance_scale_for(self, model_id: str | None = None) -> float:
        """The guidance scale this adapter's wrapper will use for a model."""

        if model_id is None:
            return float(self.default_guidance_scale)
        key = canonical_model_id(model_id)
        if key not in self.guidance_scale_overrides:
            return float(self.default_guidance_scale)
        return float(self.guidance_scale_overrides[key])

    def topology(self, num_blocks: int | None = None, *, model_id: str | None = None) -> ModelTopology:
        """Resolve the block layout for one of this adapter's models."""

        return get_topology(
            model_id or self.model_ids[0], num_blocks=num_blocks, family=self.family
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "model_ids": list(self.model_ids),
            "default_guidance_scale": self.default_guidance_scale,
            "guidance_scale_overrides": {
                key: float(value)
                for key, value in self.guidance_scale_overrides.items()
            },
            "supports_loops": self.supports_loops,
            "notes": self.notes,
            **{
                name: getattr(self, name)
                for name in _CAPABILITY_DEFAULTS
                if getattr(self, name) != _CAPABILITY_DEFAULTS[name]
            },
        }


RAE_ADAPTER = ModelAdapter(
    family="scale_rae",
    model_ids=("scale_rae_dit2_4b", "scale_rae_dit9_8b"),
    build_generator=_rae_generator,
    apply_genome=_rae_apply_genome,
    compile_schedule=compile_rae_schedule,
    # The official Scale-RAE inference recipe uses model guidance level 1.0;
    # CFG is disabled for these query-conditioned checkpoints.
    default_guidance_scale=1.0,
    guidance_scale_overrides={
        "scale_rae_dit2_4b": 1.0,
        "scale_rae_dit9_8b": 1.0,
    },
    notes=(
        "Scale-RAE Qwen1.5B/DiT2.4B and Qwen7B/DiT9.8B use a shared "
        "32-block LightningDiT diffusion head; upstream runtime is lazy"
    ),
    supports_learned_state=True,
    supports_adaptation=True,
    # Upstream p_sample_loop makes len(used_timesteps)-1 denoiser calls.
    dead_last_entry=True,
    reports_denoising_calls=True,
    tmac_mode="calibrated_profile",
)

PIXELUMM_ADAPTER = ModelAdapter(
    family="pixelumm",
    model_ids=("pixelumm",),
    build_generator=_pixelumm_generator,
    apply_genome=_pixelumm_apply_genome,
    compile_schedule=_pixelumm_compile_schedule,
    # PixelUMM samples with classifier-free guidance on every step; 3.5 is the
    # recipe the generator wrapper is fixed to.
    default_guidance_scale=3.5,
    guidance_scale_overrides={"pixelumm": 3.5},
    notes=(
        "PixelUMM S8-F22-R05: 36-layer Qwen3-NaViT decoder with gen-expert "
        "weights, DPM-Solver++ 2M (K steps = K model calls, no dead last "
        "entry), CFG 3.5; block calls are counted for ONE CFG branch; "
        "upstream runtime is lazy"
    ),
    supports_learned_state=True,
    supports_adaptation=True,
    dead_last_entry=False,
    reports_denoising_calls=True,
    # No MAC profile yet: compute is block calls and TMACs are unavailable.
    tmac_mode="block_calls",
    # The unconditional branch runs the identical looped network (a constant
    # x2 that is not counted in block calls).
    cfg_rows_per_image=2,
)

HIDREAM_O1_ADAPTER = ModelAdapter(
    family="hidream_o1",
    model_ids=("hidream_o1",),
    build_generator=_hidream_o1_generator,
    apply_genome=_hidream_o1_apply_genome,
    compile_schedule=_hidream_o1_compile_schedule,
    # Upstream full-model recipe: UniPC shift 3, 50 steps, CFG 5 against " ".
    default_guidance_scale=5.0,
    guidance_scale_overrides={"hidream_o1": 5.0},
    notes=(
        "HiDream-O1-Image: Qwen3-VL-8B pixel DiT, 36 decoder layers looped on "
        "the 1 + H/32 * W/32 gen tokens over cached causal text K/V; upstream "
        "UniPC (K steps = K model calls), CFG 5; block calls are counted for "
        "ONE CFG branch; upstream runtime is lazy"
    ),
    supports_learned_state=True,
    supports_adaptation=True,
    dead_last_entry=False,
    reports_denoising_calls=True,
    tmac_mode="block_calls",
    cfg_rows_per_image=2,
)


_ADAPTERS: dict[str, ModelAdapter] = {}


def _diffusionbench_generator(config: Any, *, steps: int | None = None) -> Any:
    from dataclasses import replace
    from .raev2 import build_generator
    return build_generator(replace(config, denoising_steps=steps) if steps is not None else config)


def _diffusionbench_apply(*args: Any, **kwargs: Any) -> None:
    from .raev2 import apply_genome
    apply_genome(*args, **kwargs)


def _diffusionbench_compile(*args: Any, **kwargs: Any) -> Any:
    from .raev2 import compile_schedule
    return compile_schedule(*args, **kwargs)


def _minit2i_generator(*args: Any, **kwargs: Any) -> Any:
    from .minit2i import build_generator
    return build_generator(*args, **kwargs)


def _minit2i_apply(*args: Any, **kwargs: Any) -> Any:
    from .minit2i import apply_genome
    return apply_genome(*args, **kwargs)


def _minit2i_compile(*args: Any, **kwargs: Any) -> Any:
    from .minit2i import compile_schedule
    return compile_schedule(*args, **kwargs)


MINIT2I_ADAPTER = ModelAdapter(
    family="minit2i", model_ids=("minit2i_b16", "minit2i_l16"),
    build_generator=_minit2i_generator, apply_genome=_minit2i_apply,
    compile_schedule=_minit2i_compile, default_guidance_scale=2.5,
    guidance_scale_overrides={"minit2i_b16": 2.5, "minit2i_l16": 6.0},
    supports_learned_state=True, supports_adaptation=True,
    reports_denoising_calls=True, tmac_mode="block_calls", cfg_rows_per_image=2,
    notes="MiniT2I pixel-space MMJiT: joint image/text loops, x-prediction, K Euler calls",
)


DIFFUSIONBENCH_RAE_ADAPTER = ModelAdapter(
    family="diffusionbench_rae", model_ids=("raev2_siglip2_b",),
    build_generator=_diffusionbench_generator, apply_genome=_diffusionbench_apply,
    compile_schedule=_diffusionbench_compile, default_guidance_scale=1.0,
    supports_learned_state=True, supports_adaptation=True,
    reports_denoising_calls=True, tmac_mode="block_calls", cfg_rows_per_image=1,
    notes="Paper 2608.29160: DiffusionBench 615M velocity DDT, 28 encoder + 2 decoder blocks",
)


def register_adapter(adapter: ModelAdapter, *, overwrite: bool = False) -> None:
    """Register a family adapter under each of its model ids."""

    if not isinstance(adapter, ModelAdapter):
        raise TypeError(
            f"adapter must be a ModelAdapter, got {type(adapter).__name__}"
        )
    for model_id in adapter.model_ids:
        key = canonical_model_id(model_id)
        if key in _ADAPTERS and not overwrite and _ADAPTERS[key] is not adapter:
            raise ValueError(
                f"model {key!r} already has an adapter; pass overwrite=True"
            )
        _ADAPTERS[key] = adapter


register_adapter(MINIT2I_ADAPTER)
register_adapter(RAE_ADAPTER)
register_adapter(PIXELUMM_ADAPTER)
register_adapter(HIDREAM_O1_ADAPTER)
register_adapter(DIFFUSIONBENCH_RAE_ADAPTER)


def get_model_adapter(model_name: str, *, require_loops: bool = True) -> ModelAdapter:
    """Look up the adapter for a model name.

    ``require_loops`` rejects a family that is registered but has no loop
    compiler yet, which turns a would-be crash deep inside a graph builder
    into an actionable message at config time.
    """

    key = canonical_model_id(model_name)
    adapter = _ADAPTERS.get(key)
    if adapter is None:
        raise KeyError(
            f"no loop adapter for model {model_name!r}; registered models are "
            f"{sorted(_ADAPTERS)}. Register one with families.register_adapter()."
        )
    if require_loops and not adapter.supports_loops:
        raise NotImplementedError(
            f"model {key!r} (family {adapter.family!r}) has no loop compiler yet: "
            f"{adapter.notes}"
        )
    return adapter


def registered_adapters() -> tuple[str, ...]:
    """Canonical model ids that have an adapter."""

    return tuple(sorted(_ADAPTERS))


def adapter_capability(adapter: Any, name: str) -> Any:
    """Read a :class:`ModelAdapter` capability from any adapter-shaped object.

    A stub adapter (a test double carrying only ``family``) predates the
    capability fields.  It is treated as the registered adapter of the same
    family, or as a plain Diffusers family when none is registered, so the
    evaluator never needs to special-case a family name.
    """

    if name not in _CAPABILITY_DEFAULTS:
        raise KeyError(f"unknown adapter capability {name!r}")
    try:
        return getattr(adapter, name)
    except AttributeError:
        pass
    family = getattr(adapter, "family", None)
    for registered in _ADAPTERS.values():
        if registered.family == family:
            return getattr(registered, name)
    return _CAPABILITY_DEFAULTS[name]
