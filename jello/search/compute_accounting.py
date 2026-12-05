"""Transformer MAC accounting for the loop-DiT experiment.

The loop search has a cheap block-traversal count which is useful before a
model is loaded.  That count is deliberately kept separate from this module:
the real PixArt path measures the active transformer graph with the same
``calflops`` utility.

The measurement is scoped to one generated image.  PixArt classifier-free
guidance sends two transformer rows (unconditional and conditional) for every
image, so the profiling input contains two rows.  Its MAC total therefore
includes both CFG branches, every active loop traversal, and the transformer
work outside ``transformer_blocks`` (patch/timestep conditioning, caption
projection, output projection, and related denoiser operations).  Text
encoding, VAE decode, ImageReward, scheduler arithmetic, and graph dispatch
overhead are outside this scope and are recorded as such in the returned
provenance.

Imports of torch and calflops stay inside the measurement functions.  The
module can consequently be imported by CPU smoke runs and by process workers
before a GPU runtime has been selected.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import inspect
import math
from typing import Any


ACCOUNTING_VERSION = "loop_dit_transformer_tmac_v2"
MACS_PER_TMAC = 1_000_000_000_000.0
PIXART_VAE_SCALE_FACTOR = 8
PIXART_DEFAULT_TEXT_SEQUENCE_LENGTH = 120
PIXART_DEFAULT_CAPTION_CHANNELS = 4096
FLUX2_VAE_SCALE_FACTOR = 8
FLUX2_PACKING_FACTOR = 2
FLUX2_DEFAULT_TEXT_SEQUENCE_LENGTH = 512
FLUX2_DEFAULT_CONTEXT_DIM = 7680
FLUX2_DEFAULT_IN_CHANNELS = 128
FLUX2_DEFAULT_NUM_HEADS = 24
FLUX2_DEFAULT_HEAD_DIM = 128


#: Sentinel recorded when no identity-schedule baseline step was measured.
DECOMPOSITION_UNAVAILABLE = "unavailable"
#: Relative slack allowed when checking ``base + loop == total``.
DECOMPOSITION_REL_TOLERANCE = 1e-9


class TMACAccountingError(RuntimeError):
    """Raised when a loaded transformer cannot be measured safely."""


@dataclass(frozen=True)
class TMACMeasurement:
    """Measured transformer MACs for one image and one evaluation request.

    ``total_macs`` is the raw MAC count for the profiled CFG rows.  The input
    batch is intentionally one image's CFG rows, so ``total_tmacs_per_image``
    is the same quantity converted to tera-MACs.  Keeping both values makes
    rounding and downstream audit trails unambiguous.
    """

    total_macs: float
    total_tmacs_per_image: float
    per_step_macs: tuple[float, ...]
    denoising_steps: int
    cfg_rows_per_image: int
    profile_batch_rows: int
    latent_height: int
    latent_width: int
    token_count: int
    encoder_sequence_length: int
    encoder_hidden_dim: int
    source: str = "calflops"
    accounting_version: str = ACCOUNTING_VERSION
    scope: str = "transformer_forward_per_image"
    includes: tuple[str, ...] = (
        "cfg_unconditional_and_conditional_rows",
        "patch_and_input_projection",
        "timestep_and_adaln_conditioning",
        "all_active_transformer_block_traversals",
        "caption_projection_and_transformer_non_block_work",
        "output_norm_modulation_and_projection",
    )
    excludes: tuple[str, ...] = (
        "text_encoder",
        "vae_encode_or_decode",
        "imagereward_scorer",
        "scheduler_arithmetic",
        "graph_dispatch_and_python_overhead",
    )
    raw_calflops_macs: float | None = None
    sdpa_attention_macs: float = 0.0
    attention_accounting: str = "not_measured"
    # The pipeline may map a requested non-square resolution to a supported
    # aspect-ratio bin before the transformer sees it.  Keep both values in
    # provenance so a frontier record can be audited without guessing which
    # spatial shape was actually profiled.
    requested_height: int | None = None
    requested_width: int | None = None
    effective_height: int | None = None
    effective_width: int | None = None
    resolution_binning: str = "unknown"
    # --- variable-K compute decomposition -------------------------------
    # When the number of denoising timesteps is an evolvable trait, the total
    # is only interpretable next to the cost of the same K plain no-loop
    # steps.  ``base_macs`` is exactly ``num_steps * baseline_step_macs``,
    # where the baseline is profiled with an identity (no-loop) schedule at
    # the same resolution and CFG width, so ``loop_macs`` is purely the extra
    # block traversals.  The decomposition fields stay ``None`` until a
    # baseline is supplied: an unfilled field must never read as a measured
    # zero.
    num_steps: int | None = None
    baseline_step_macs: float | None = None
    base_macs: float | None = None
    loop_macs: float | None = None
    base_tmacs: float | None = None
    loop_tmacs: float | None = None
    total_tmacs: float | None = None
    decomposition_source: str = DECOMPOSITION_UNAVAILABLE

    def __post_init__(self) -> None:
        # ``num_steps`` and ``total_tmacs`` are variable-K spellings of
        # quantities the dataclass already carries.  Deriving them here keeps
        # every existing constructor call valid while giving K-aware callers
        # one obvious name for K and for the total.
        if self.num_steps is None:
            object.__setattr__(self, "num_steps", int(self.denoising_steps))
        else:
            object.__setattr__(self, "num_steps", int(self.num_steps))
        if self.total_tmacs is None:
            object.__setattr__(self, "total_tmacs", float(self.total_tmacs_per_image))

    def with_decomposition(self, baseline_step_macs: float) -> "TMACMeasurement":
        """Split the measured total into K plain steps plus loop overhead.

        ``baseline_step_macs`` must be the MAC cost of ONE identity (no-loop)
        denoising step profiled with the same input spec.  A baseline larger
        than the measured total means the two profiles disagree about the
        graph, which is a hard accounting error rather than something to
        clamp away silently.
        """

        baseline = float(baseline_step_macs)
        if not math.isfinite(baseline) or baseline <= 0:
            raise TMACAccountingError(
                f"baseline step MACs must be finite and positive, got {baseline_step_macs!r}"
            )
        steps = int(self.num_steps or self.denoising_steps)
        if steps <= 0:
            raise TMACAccountingError(
                "cannot decompose a measurement with a non-positive step count"
            )
        base = baseline * steps
        loop = float(self.total_macs) - base
        slack = DECOMPOSITION_REL_TOLERANCE * max(abs(base), abs(float(self.total_macs)), 1.0)
        if loop < -slack:
            raise TMACAccountingError(
                f"no-loop baseline {base} exceeds the measured total "
                f"{self.total_macs} for K={steps}; the baseline and candidate "
                "profiles do not describe the same transformer graph"
            )
        if loop < 0.0:
            loop = 0.0
        from dataclasses import replace as _replace

        return _replace(
            self,
            baseline_step_macs=baseline,
            base_macs=base,
            loop_macs=loop,
            base_tmacs=base / MACS_PER_TMAC,
            loop_tmacs=loop / MACS_PER_TMAC,
            total_tmacs=float(self.total_macs) / MACS_PER_TMAC,
            decomposition_source="identity_schedule_baseline_step",
        )

    @property
    def has_decomposition(self) -> bool:
        """True when base/loop TMACs were derived from a measured baseline."""

        return self.base_tmacs is not None and self.loop_tmacs is not None

    def verify_decomposition(
        self, *, rel_tolerance: float = DECOMPOSITION_REL_TOLERANCE
    ) -> None:
        """Assert ``C_base + C_loops == C_total`` for a decomposed record.

        Called by the evaluator on every candidate: a frontier whose compute
        axis silently drifts from its own breakdown is worse than no frontier.
        """

        if not self.has_decomposition:
            raise TMACAccountingError(
                "measurement carries no base/loop decomposition to verify"
            )
        total = float(self.total_tmacs if self.total_tmacs is not None else self.total_tmacs_per_image)
        recombined = float(self.base_tmacs) + float(self.loop_tmacs)
        tolerance = float(rel_tolerance) * max(abs(total), 1.0)
        if abs(recombined - total) > tolerance:
            raise TMACAccountingError(
                f"compute decomposition is inconsistent: base {self.base_tmacs} + "
                f"loop {self.loop_tmacs} != total {total}"
            )
        if float(self.loop_tmacs) < 0.0:
            raise TMACAccountingError(f"negative loop TMACs {self.loop_tmacs}")

    @property
    def tmacs_per_image(self) -> float:
        """Short compatibility alias used by frontier/reporting code."""

        return self.total_tmacs_per_image

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["per_step_macs"] = list(self.per_step_macs)
        value["includes"] = list(self.includes)
        value["excludes"] = list(self.excludes)
        value["tmacs_per_image"] = self.tmacs_per_image
        return value

    @classmethod
    def from_value(cls, value: Any) -> "TMACMeasurement":
        """Normalize a measurement returned by an injected test/factory hook.

        Production measurement returns this dataclass.  Accepting a mapping or
        a scalar keeps the evaluator easy to test without importing calflops;
        scalar hooks are explicitly marked ``injected`` and are never confused
        with the block-call proxy.
        """

        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            total = value.get(
                "total_tmacs_per_image",
                value.get("tmacs_per_image", value.get("total_tmacs")),
            )
            if total is None:
                raw = value.get("total_macs")
                if raw is not None:
                    total = float(raw) / MACS_PER_TMAC
            if total is None:
                raise ValueError("TMAC measurement mapping lacks a total value")
            total = float(total)
            if not math.isfinite(total) or total < 0:
                raise ValueError(f"invalid TMAC total {total!r}")
            per_step = tuple(float(item) for item in value.get("per_step_macs", ()))
            return cls(
                total_macs=float(value.get("total_macs", total * MACS_PER_TMAC)),
                total_tmacs_per_image=total,
                per_step_macs=per_step,
                raw_calflops_macs=(
                    float(value["raw_calflops_macs"])
                    if value.get("raw_calflops_macs") is not None
                    else None
                ),
                sdpa_attention_macs=float(value.get("sdpa_attention_macs", 0.0)),
                attention_accounting=str(value.get("attention_accounting", "injected")),
                requested_height=(
                    int(value["requested_height"])
                    if value.get("requested_height") is not None
                    else None
                ),
                requested_width=(
                    int(value["requested_width"])
                    if value.get("requested_width") is not None
                    else None
                ),
                effective_height=(
                    int(value["effective_height"])
                    if value.get("effective_height") is not None
                    else None
                ),
                effective_width=(
                    int(value["effective_width"])
                    if value.get("effective_width") is not None
                    else None
                ),
                resolution_binning=str(value.get("resolution_binning", "unknown")),
                denoising_steps=int(value.get("denoising_steps", len(per_step) or 1)),
                cfg_rows_per_image=int(value.get("cfg_rows_per_image", 2)),
                profile_batch_rows=int(value.get("profile_batch_rows", value.get("cfg_rows_per_image", 2))),
                latent_height=int(value.get("latent_height", 0)),
                latent_width=int(value.get("latent_width", 0)),
                token_count=int(value.get("token_count", 0)),
                encoder_sequence_length=int(value.get("encoder_sequence_length", 0)),
                encoder_hidden_dim=int(value.get("encoder_hidden_dim", 0)),
                num_steps=(
                    int(value["num_steps"]) if value.get("num_steps") is not None else None
                ),
                baseline_step_macs=(
                    float(value["baseline_step_macs"])
                    if value.get("baseline_step_macs") is not None
                    else None
                ),
                base_macs=(
                    float(value["base_macs"]) if value.get("base_macs") is not None else None
                ),
                loop_macs=(
                    float(value["loop_macs"]) if value.get("loop_macs") is not None else None
                ),
                base_tmacs=(
                    float(value["base_tmacs"]) if value.get("base_tmacs") is not None else None
                ),
                loop_tmacs=(
                    float(value["loop_tmacs"]) if value.get("loop_tmacs") is not None else None
                ),
                total_tmacs=(
                    float(value["total_tmacs"]) if value.get("total_tmacs") is not None else None
                ),
                decomposition_source=str(
                    value.get("decomposition_source", DECOMPOSITION_UNAVAILABLE)
                ),
                source=str(value.get("source", "injected")),
                accounting_version=str(value.get("accounting_version", ACCOUNTING_VERSION)),
                scope=str(value.get("scope", "transformer_forward_per_image")),
                includes=tuple(str(item) for item in value.get("includes", cls.includes)),
                excludes=tuple(str(item) for item in value.get("excludes", cls.excludes)),
            )
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            total = float(value)
            if not math.isfinite(total) or total < 0:
                raise ValueError(f"invalid injected TMAC total {total!r}")
            return cls(
                total_macs=total * MACS_PER_TMAC,
                total_tmacs_per_image=total,
                per_step_macs=(),
                raw_calflops_macs=None,
                sdpa_attention_macs=0.0,
                attention_accounting="injected",
                denoising_steps=0,
                cfg_rows_per_image=2,
                profile_batch_rows=2,
                latent_height=0,
                latent_width=0,
                token_count=0,
                encoder_sequence_length=0,
                encoder_hidden_dim=0,
                source="injected",
            )
        raise TypeError(f"unsupported TMAC measurement {type(value).__name__}")


@dataclass(frozen=True)
class PixArtInputSpec:
    """Shape information used to construct a model-accurate PixArt input."""

    batch_rows: int
    channels: int
    latent_height: int
    latent_width: int
    patch_size: int
    token_count: int
    encoder_sequence_length: int
    encoder_hidden_dim: int
    inner_dim: int
    dtype_name: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Flux2InputSpec:
    """Shape information for a packed FLUX.2 transformer input.

    FLUX.2's VAE produces an eight-times downsampled latent and the pipeline
    packs each 2x2 latent patch into the model channel dimension.  Thus a
    1024x1024 request reaches the transformer as 4096 image tokens with 128
    channels, rather than as a four-dimensional latent image.  Keeping this
    distinction explicit prevents the PixArt shape helper from accidentally
    profiling Klein with the wrong token count.
    """

    batch_rows: int
    channels: int
    latent_height: int
    latent_width: int
    token_count: int
    encoder_sequence_length: int
    encoder_hidden_dim: int
    inner_dim: int
    num_attention_heads: int
    attention_head_dim: int
    dtype_name: str

    @property
    def packed_height(self) -> int:
        """Height of the 2x2-packed latent grid seen by the transformer."""

        return self.latent_height

    @property
    def packed_width(self) -> int:
        """Width of the 2x2-packed latent grid seen by the transformer."""

        return self.latent_width

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _config_value(config: Any, name: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def _shape(value: Any) -> tuple[int, ...] | None:
    shape = getattr(value, "shape", None)
    if shape is None:
        return None
    try:
        return tuple(int(item) for item in shape)
    except (TypeError, ValueError):
        return None


def _embedding_shape(embeddings: Any) -> tuple[int, int] | None:
    """Read (sequence, hidden) from a prompt embedding mapping if available."""

    if not isinstance(embeddings, Mapping):
        return None
    for key in ("prompt_embeds", "encoder_hidden_states", "negative_prompt_embeds"):
        shape = _shape(embeddings.get(key))
        if shape is not None and len(shape) >= 3:
            return int(shape[-2]), int(shape[-1])
    return None


def _first_linear_features(module: Any, attribute: str) -> int | None:
    child = getattr(module, attribute, None)
    value = getattr(child, "in_features", None)
    if value is not None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
    return None


def _module_dtype_name(module: Any) -> str:
    try:
        parameter = next(module.parameters())
        return str(parameter.dtype).split(".")[-1]
    except (AttributeError, StopIteration, TypeError):
        return "float32"


def _module_dtype(torch: Any, module: Any) -> Any:
    try:
        parameter = next(module.parameters())
        dtype = parameter.dtype
        if getattr(dtype, "is_floating_point", True):
            return dtype
    except (AttributeError, StopIteration, TypeError):
        pass
    return torch.float32


def resolve_pixart_runtime_resolution(
    generator: Any,
    *,
    height: int,
    width: int,
) -> tuple[int, int, str]:
    """Resolve the spatial shape that the loaded PixArt pipeline will use.

    PixArt's multi-scale pipelines default to resolution binning.  Generation
    receives the requested size, maps it through ``classify_height_width_bin``
    for the transformer's ``sample_size``, then resizes decoded images back to
    the requested size.  Accounting must profile the mapped latent shape.  A
    caller can opt out by setting ``use_resolution_binning=False`` on either
    the generator or pipeline; the regular repository generator currently
    leaves the pipeline default enabled.
    """

    requested_height = int(height)
    requested_width = int(width)
    if requested_height <= 0 or requested_width <= 0:
        raise ValueError("height and width must be positive")
    pipeline = getattr(generator, "diffusion_pipeline", None)
    transformer = getattr(pipeline, "transformer", None)
    classifier = getattr(getattr(pipeline, "image_processor", None), "classify_height_width_bin", None)

    use_binning = getattr(generator, "use_resolution_binning", None)
    if use_binning is None:
        use_binning = getattr(pipeline, "use_resolution_binning", None)
    # PixArtAlphaPipeline's public default is True.  Treat an absent runtime
    # flag as that documented default when a classifier is present.
    if use_binning is False:
        return requested_height, requested_width, "disabled"
    if not callable(classifier):
        return requested_height, requested_width, "unavailable"

    sample_size = _config_value(getattr(transformer, "config", None), "sample_size")
    ratio_bins: Any | None = None
    try:
        from diffusers.pipelines.pixart_alpha.pipeline_pixart_alpha import (
            ASPECT_RATIO_1024_BIN,
            ASPECT_RATIO_256_BIN,
            ASPECT_RATIO_512_BIN,
        )

        ratio_bins = {
            128: ASPECT_RATIO_1024_BIN,
            64: ASPECT_RATIO_512_BIN,
            32: ASPECT_RATIO_256_BIN,
        }.get(int(sample_size))
    except (ImportError, TypeError, ValueError):
        # A CPU lifecycle double may provide a classifier but intentionally
        # omit the optional diffusers package.  Let such a classifier use its
        # own default bins; a real PixArt pipeline always takes the branch
        # above because its constants live in diffusers.
        try:
            effective = classifier(requested_height, requested_width)
            effective_height, effective_width = (
                int(effective[0]),
                int(effective[1]),
            )
        except (TypeError, ValueError, IndexError, KeyError) as exc:
            raise TMACAccountingError(
                "cannot resolve PixArt resolution bins for the loaded pipeline"
            ) from exc
        if effective_height <= 0 or effective_width <= 0:
            raise TMACAccountingError(
                f"PixArt image_processor returned invalid resolution {effective!r}"
            )
        return effective_height, effective_width, "enabled"
    if ratio_bins is None:
        raise TMACAccountingError(
            f"unsupported PixArt sample_size={sample_size!r} for resolution binning"
        )
    try:
        effective = classifier(requested_height, requested_width, ratios=ratio_bins)
        effective_height, effective_width = (int(effective[0]), int(effective[1]))
    except (TypeError, ValueError, IndexError, KeyError) as exc:
        raise TMACAccountingError(
            "PixArt image_processor returned an invalid binned resolution"
        ) from exc
    if effective_height <= 0 or effective_width <= 0:
        raise TMACAccountingError(
            f"PixArt image_processor returned invalid resolution {effective!r}"
        )
    return effective_height, effective_width, "enabled"


def build_pixart_input_spec(
    transformer: Any,
    *,
    height: int,
    width: int,
    batch_rows: int,
    embeddings: Any | None = None,
    vae_scale_factor: int = PIXART_VAE_SCALE_FACTOR,
) -> PixArtInputSpec:
    """Derive runtime PixArt shapes from the model and requested resolution.

    The repository's legacy ``create_inputs_pixart`` helper has a checkpoint
    shape table intended for the standalone MAC benchmark.  Search evaluation
    may request another output resolution, so this function uses the actual
    runtime ``height``/``width`` plus the loaded transformer's patch/config
    values.  Prompt embedding tensors, when available, take precedence over
    architecture defaults for text sequence and channel dimensions.
    """

    height = int(height)
    width = int(width)
    batch_rows = int(batch_rows)
    if height <= 0 or width <= 0 or batch_rows <= 0:
        raise ValueError("height, width, and batch_rows must be positive")
    scale = int(vae_scale_factor)
    if scale <= 0 or height % scale or width % scale:
        raise ValueError(
            f"height/width ({height}, {width}) must be divisible by VAE scale {scale}"
        )

    config = getattr(transformer, "config", None)
    patch_size = int(_config_value(config, "patch_size", 2))
    if patch_size <= 0:
        raise ValueError("transformer patch_size must be positive")
    latent_height = height // scale
    latent_width = width // scale
    if latent_height % patch_size or latent_width % patch_size:
        raise ValueError(
            f"latent resolution ({latent_height}, {latent_width}) must be divisible "
            f"by patch_size={patch_size}"
        )

    channels = int(_config_value(config, "in_channels", 4))
    inner_dim = _config_value(config, "inner_dim")
    if inner_dim is None:
        heads = _config_value(config, "num_attention_heads")
        head_dim = _config_value(config, "attention_head_dim")
        if heads is not None and head_dim is not None:
            inner_dim = int(heads) * int(head_dim)
    if inner_dim is None:
        inner_dim = _first_linear_features(transformer, "proj_in")
    inner_dim = int(inner_dim or 1152)

    embedding_shape = _embedding_shape(embeddings)
    sequence_length = int(
        embedding_shape[0]
        if embedding_shape is not None
        else _config_value(
            config,
            "max_text_seq_length",
            _config_value(config, "max_sequence_length", PIXART_DEFAULT_TEXT_SEQUENCE_LENGTH),
        )
    )
    encoder_hidden_dim = int(
        embedding_shape[1]
        if embedding_shape is not None
        else _config_value(
            config,
            "caption_channels",
            _config_value(
                config,
                "cross_attention_dim",
                PIXART_DEFAULT_CAPTION_CHANNELS,
            ),
        )
    )
    token_count = (latent_height // patch_size) * (latent_width // patch_size)
    return PixArtInputSpec(
        batch_rows=batch_rows,
        channels=channels,
        latent_height=latent_height,
        latent_width=latent_width,
        patch_size=patch_size,
        token_count=token_count,
        encoder_sequence_length=sequence_length,
        encoder_hidden_dim=encoder_hidden_dim,
        inner_dim=inner_dim,
        dtype_name=_module_dtype_name(transformer),
    )


def build_pixart_inputs(
    transformer: Any,
    *,
    spec: PixArtInputSpec,
    height: int,
    width: int,
    device: str | Any,
    embeddings: Any | None = None,
) -> dict[str, Any]:
    """Build kwargs accepted by PixArt's transformer forward method."""

    import torch

    device_obj = torch.device(device)
    dtype = _module_dtype(torch, transformer)
    rows = int(spec.batch_rows)
    # Use the actual embedding dtype where possible; model modules generally
    # cast it consistently, and this preserves shape while avoiding fp16 CPU
    # warnings when a caller deliberately profiles on CPU.
    embedding_dtype = None
    if isinstance(embeddings, Mapping):
        for key in ("prompt_embeds", "encoder_hidden_states"):
            value = embeddings.get(key)
            candidate_dtype = getattr(value, "dtype", None)
            if candidate_dtype is not None:
                embedding_dtype = candidate_dtype
                break
    if embedding_dtype is not None and getattr(embedding_dtype, "is_floating_point", True):
        encoder_dtype = embedding_dtype
    else:
        encoder_dtype = dtype

    sample: dict[str, Any] = {
        "hidden_states": torch.zeros(
            rows,
            spec.channels,
            spec.latent_height,
            spec.latent_width,
            device=device_obj,
            dtype=dtype,
        ),
        "encoder_hidden_states": torch.zeros(
            rows,
            spec.encoder_sequence_length,
            spec.encoder_hidden_dim,
            device=device_obj,
            dtype=encoder_dtype,
        ),
        "timestep": torch.zeros(rows, device=device_obj, dtype=dtype),
        "attention_mask": None,
        "encoder_attention_mask": torch.ones(
            rows,
            spec.encoder_sequence_length,
            device=device_obj,
            dtype=torch.long,
        ),
        "cross_attention_kwargs": None,
        "return_dict": False,
    }

    config = getattr(transformer, "config", None)
    if bool(
        _config_value(config, "use_additional_conditions", False)
        or getattr(transformer, "use_additional_conditions", False)
    ):
        sample["added_cond_kwargs"] = {
            "resolution": torch.tensor(
                [[int(height), int(width)]] * rows,
                device=device_obj,
                dtype=dtype,
            ),
            "aspect_ratio": torch.full(
                (rows, 1),
                float(height) / float(width),
                device=device_obj,
                dtype=dtype,
            ),
        }
    else:
        # PixArt's AdaLN implementation expects a mapping and reads both keys
        # even when additional resolution conditioning is disabled.  The
        # repository benchmark uses this shape as well, with None values.
        sample["added_cond_kwargs"] = {"resolution": None, "aspect_ratio": None}
    return sample


def _is_flux2_transformer(transformer: Any) -> bool:
    """Return whether ``transformer`` exposes the Flux 2 block contract."""

    config = getattr(transformer, "config", None)
    class_name = type(transformer).__name__.lower()
    if "flux2" in class_name:
        return True
    # FLUX.1 also exposes ``single_transformer_blocks`` but has 64 input
    # channels.  The packed 128-channel input is the stable discriminator for
    # Klein and the other current Flux 2 transformer variants.
    return (
        hasattr(transformer, "transformer_blocks")
        and hasattr(transformer, "single_transformer_blocks")
        and int(_config_value(config, "in_channels", 0) or 0)
        == FLUX2_DEFAULT_IN_CHANNELS
    )


def resolve_flux2_runtime_resolution(
    *, height: int, width: int, vae_scale_factor: int = FLUX2_VAE_SCALE_FACTOR
) -> tuple[int, int, str]:
    """Resolve the packed spatial shape used by ``Flux2KleinPipeline``.

    The pipeline rounds a request down to a multiple of ``2 *
    vae_scale_factor`` before packing.  Recording that effective size keeps
    MAC reports honest for callers that use a non-native resolution.
    """

    requested_height = int(height)
    requested_width = int(width)
    scale = int(vae_scale_factor)
    multiple = scale * FLUX2_PACKING_FACTOR
    if requested_height <= 0 or requested_width <= 0:
        raise ValueError("height and width must be positive")
    if scale <= 0:
        raise ValueError("vae_scale_factor must be positive")
    effective_height = (requested_height // multiple) * multiple
    effective_width = (requested_width // multiple) * multiple
    if effective_height <= 0 or effective_width <= 0:
        raise ValueError(
            f"height and width must be at least {multiple} pixels for Flux 2 packing"
        )
    mode = "exact" if (effective_height, effective_width) == (
        requested_height,
        requested_width,
    ) else "rounded_down_to_multiple_16"
    return effective_height, effective_width, mode


def build_flux2_input_spec(
    transformer: Any,
    *,
    height: int,
    width: int,
    batch_rows: int,
    embeddings: Any | None = None,
    vae_scale_factor: int = FLUX2_VAE_SCALE_FACTOR,
) -> Flux2InputSpec:
    """Derive model-accurate packed Flux 2 input shapes.

    ``height`` and ``width`` are pixel dimensions after the pipeline's
    multiple-of-16 rounding.  The resulting ``latent_height``/``latent_width``
    are the packed grid dimensions (1024x1024 therefore becomes 64x64 and
    4096 tokens).
    """

    height = int(height)
    width = int(width)
    batch_rows = int(batch_rows)
    scale = int(vae_scale_factor)
    multiple = scale * FLUX2_PACKING_FACTOR
    if height <= 0 or width <= 0 or batch_rows <= 0:
        raise ValueError("height, width, and batch_rows must be positive")
    if scale <= 0 or height % multiple or width % multiple:
        raise ValueError(
            f"height/width ({height}, {width}) must be divisible by {multiple}"
        )

    config = getattr(transformer, "config", None)
    channels = int(_config_value(config, "in_channels", FLUX2_DEFAULT_IN_CHANNELS))
    if channels <= 0:
        raise ValueError("Flux 2 transformer in_channels must be positive")
    latent_height = height // multiple
    latent_width = width // multiple
    token_count = latent_height * latent_width

    heads = int(
        _config_value(config, "num_attention_heads", FLUX2_DEFAULT_NUM_HEADS)
    )
    head_dim = _config_value(config, "attention_head_dim")
    inner_dim = _config_value(config, "inner_dim")
    if head_dim is None and inner_dim is not None and heads:
        head_dim = int(inner_dim) // heads
    head_dim = int(head_dim or FLUX2_DEFAULT_HEAD_DIM)
    if inner_dim is None:
        inner_dim = heads * head_dim
    inner_dim = int(inner_dim)
    if heads <= 0 or head_dim <= 0 or inner_dim <= 0:
        raise ValueError(
            f"invalid Flux 2 attention shape heads={heads}, head_dim={head_dim}, "
            f"inner_dim={inner_dim}"
        )

    embedding_shape = _embedding_shape(embeddings)
    sequence_length = int(
        embedding_shape[0]
        if embedding_shape is not None
        else _config_value(
            config,
            "max_sequence_length",
            _config_value(
                config, "max_text_seq_length", FLUX2_DEFAULT_TEXT_SEQUENCE_LENGTH
            ),
        )
    )
    encoder_hidden_dim = int(
        embedding_shape[1]
        if embedding_shape is not None
        else _config_value(
            config,
            "joint_attention_dim",
            _config_value(config, "context_in_dim", FLUX2_DEFAULT_CONTEXT_DIM),
        )
    )
    if sequence_length <= 0 or encoder_hidden_dim <= 0:
        raise ValueError(
            "Flux 2 text sequence length and hidden dimension must be positive"
        )
    return Flux2InputSpec(
        batch_rows=batch_rows,
        channels=channels,
        latent_height=latent_height,
        latent_width=latent_width,
        token_count=token_count,
        encoder_sequence_length=sequence_length,
        encoder_hidden_dim=encoder_hidden_dim,
        inner_dim=inner_dim,
        num_attention_heads=heads,
        attention_head_dim=head_dim,
        dtype_name=_module_dtype_name(transformer),
    )


def build_flux2_inputs(
    transformer: Any,
    *,
    spec: Flux2InputSpec,
    device: str | Any,
    image_ids: Any | None = None,
    text_ids: Any | None = None,
    embeddings: Any | None = None,
) -> dict[str, Any]:
    """Build kwargs accepted by ``Flux2Transformer2DModel.forward``.

    Optional IDs are useful when a caller has already prepared a rectangular
    or reference-image layout.  Otherwise this function recreates the Klein
    text/image coordinate convention from the packed grid dimensions.
    """

    import torch

    device_obj = torch.device(device)
    dtype = _module_dtype(torch, transformer)
    rows = int(spec.batch_rows)
    embedding_dtype = None
    if isinstance(embeddings, Mapping):
        value = embeddings.get("prompt_embeds", embeddings.get("encoder_hidden_states"))
        embedding_dtype = getattr(value, "dtype", None)
    encoder_dtype = (
        embedding_dtype
        if embedding_dtype is not None and getattr(embedding_dtype, "is_floating_point", True)
        else dtype
    )
    if image_ids is None:
        image_ids = torch.cartesian_prod(
            torch.arange(1),
            torch.arange(spec.latent_height),
            torch.arange(spec.latent_width),
            torch.arange(1),
        )
        image_ids = image_ids.unsqueeze(0).expand(rows, -1, -1)
    else:
        image_ids = torch.as_tensor(image_ids)
        if image_ids.ndim == 2:
            image_ids = image_ids.unsqueeze(0).expand(rows, -1, -1)
    if text_ids is None:
        text_ids = torch.cartesian_prod(
            torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(spec.encoder_sequence_length)
        )
        text_ids = text_ids.unsqueeze(0).expand(rows, -1, -1)
    else:
        text_ids = torch.as_tensor(text_ids)
        if text_ids.ndim == 2:
            text_ids = text_ids.unsqueeze(0).expand(rows, -1, -1)
    if image_ids.shape[1] != spec.token_count:
        raise ValueError(
            f"image_ids have {image_ids.shape[1]} tokens; expected {spec.token_count}"
        )
    if text_ids.shape[1] != spec.encoder_sequence_length:
        raise ValueError(
            f"text_ids have {text_ids.shape[1]} tokens; expected {spec.encoder_sequence_length}"
        )
    sample = {
        "hidden_states": torch.zeros(
            rows, spec.token_count, spec.channels, device=device_obj, dtype=dtype
        ),
        "encoder_hidden_states": torch.zeros(
            rows,
            spec.encoder_sequence_length,
            spec.encoder_hidden_dim,
            device=device_obj,
            dtype=encoder_dtype,
        ),
        "timestep": torch.zeros(rows, device=device_obj, dtype=dtype),
        "img_ids": image_ids.to(device_obj),
        "txt_ids": text_ids.to(device_obj),
        # Klein is guidance-distilled; the production pipeline passes None.
        "guidance": None,
        "joint_attention_kwargs": None,
        "return_dict": False,
    }
    return sample


def _reset_runtime_state(generator: Any) -> None:
    """Reset scheduler/cache state around a MAC-only transformer trace."""

    pipeline = getattr(generator, "diffusion_pipeline", None)
    transformer = getattr(pipeline, "transformer", None)
    if transformer is not None and callable(getattr(transformer, "reset_cache", None)):
        transformer.reset_cache()
    seen: set[int] = set()
    for owner in (
        generator,
        transformer,
        getattr(generator, "dit_scheduler", None),
        getattr(generator, "cache_schedule", None),
        getattr(transformer, "dit_scheduler", None),
        getattr(transformer, "cache_schedule", None),
    ):
        if owner is None or id(owner) in seen:
            continue
        seen.add(id(owner))
        reset = getattr(owner, "reset_step", None)
        if callable(reset):
            reset()


def _advance_runtime_state(generator: Any, step: int) -> None:
    callbacks = getattr(generator, "callbacks", ())
    called = False
    for callback in callbacks:
        if callable(callback):
            callback(step, 0)
            called = True
    if called:
        return
    # Some generators (notably Flux2KleinImageGenerator) switch their active
    # ModuleLists from the pipeline callback rather than from ``callbacks``.
    # Transformer-only profiling bypasses that pipeline callback, so honor the
    # same reset_step/advance_step protocol directly on the generator first.
    for owner in (
        generator,
        getattr(generator, "dit_scheduler", None),
        getattr(generator, "cache_schedule", None),
    ):
        advance = getattr(owner, "advance_step", None)
        if callable(advance):
            advance()
            if owner is generator:
                return


def _calflops_counts_sdpa(calculate_flops: Any) -> bool:
    """Best-effort detection for calflops versions that instrument SDPA.

    Current repository environments use ``AttnProcessor2_0`` and the installed
    calflops release has no ``scaled_dot_product_attention`` hook.  We inspect
    the implementation when possible so a future calflops release that adds a
    hook does not receive the analytical QK/AV correction twice.
    """

    try:
        module = inspect.getmodule(calculate_flops)
        if module is None:
            return False
        source = inspect.getsource(module)
    except (OSError, TypeError):
        return False
    return "scaled_dot_product_attention" in source


def _attention_shape_from_module(module: Any, default_heads: int, default_head_dim: int) -> tuple[int, int]:
    heads = getattr(module, "heads", getattr(module, "num_heads", default_heads))
    head_dim = getattr(module, "head_dim", None)
    if head_dim is None:
        inner_dim = getattr(module, "inner_dim", None)
        if inner_dim is not None and heads:
            head_dim = int(inner_dim) // int(heads)
    try:
        heads = int(heads)
    except (TypeError, ValueError):
        heads = int(default_heads)
    try:
        head_dim = int(head_dim)
    except (TypeError, ValueError):
        head_dim = int(default_head_dim)
    if heads <= 0 or head_dim <= 0:
        raise TMACAccountingError(
            f"invalid attention shape heads={heads}, head_dim={head_dim}"
        )
    return heads, head_dim


def _expanded_block_count(genome: Any, transformer: Any, num_blocks: int) -> int:
    order = getattr(genome, "expanded_block_order", None)
    if callable(order):
        try:
            value = tuple(int(item) for item in order())
            if value:
                return len(value)
        except (TypeError, ValueError):
            pass
    blocks = getattr(transformer, "transformer_blocks", None)
    try:
        count = len(blocks)
    except TypeError:
        count = int(num_blocks)
    # Flux 2 splits its graph across double- and single-stream ModuleLists.
    # An identity measurement has no genome from which to recover the total,
    # so include both stages rather than treating the five double blocks as
    # the whole 25-block Klein transformer.
    single_blocks = getattr(transformer, "single_transformer_blocks", None)
    if single_blocks is not None:
        try:
            count += len(single_blocks)
        except TypeError:
            pass
    return int(count)


def estimate_sdpa_attention_macs_per_step(
    transformer: Any,
    *,
    token_count: int,
    encoder_sequence_length: int,
    cfg_rows: int,
    block_traversals: int,
) -> float:
    """Count QK and AV matrix products omitted by older calflops releases.

    Each self-attention call costs ``2 * B * H * Q * K * D`` MACs (QK and AV),
    and each PixArt block also has a cross-attention call with text keys.  The
    calculation reads head dimensions from the loaded modules and therefore
    does not divide a full-model total by an arbitrary block count.
    """

    if min(token_count, encoder_sequence_length, cfg_rows, block_traversals) <= 0:
        return 0.0
    blocks = getattr(transformer, "transformer_blocks", ())
    try:
        first_block = next(iter(blocks))
    except (TypeError, StopIteration):
        first_block = None
    config = getattr(transformer, "config", None)
    default_heads = int(_config_value(config, "num_attention_heads", 16))
    default_head_dim = int(_config_value(config, "attention_head_dim", 72))
    attn1 = getattr(first_block, "attn1", None)
    attn2 = getattr(first_block, "attn2", None)
    heads1, dim1 = _attention_shape_from_module(attn1, default_heads, default_head_dim)
    per_block = 2.0 * float(cfg_rows) * float(heads1) * float(dim1) * float(token_count) * float(token_count)
    if attn2 is not None:
        heads2, dim2 = _attention_shape_from_module(attn2, default_heads, default_head_dim)
        per_block += 2.0 * float(cfg_rows) * float(heads2) * float(dim2) * float(token_count) * float(encoder_sequence_length)
    return per_block * float(block_traversals)


def estimate_flux2_attention_macs_per_step(
    transformer: Any,
    *,
    token_count: int,
    encoder_sequence_length: int,
    cfg_rows: int,
    block_traversals: int,
) -> float:
    """Count Flux 2 QK/AV work omitted by older calflops releases.

    Both Klein stages use joint attention over the concatenated text and image
    sequence.  The double stage returns the streams separately after the
    attention call; the single stage receives the same concatenated sequence.
    Consequently the analytical SDPA term is the same per block and scales
    with the total number of active block traversals, including loop repeats.
    """

    if min(token_count, encoder_sequence_length, cfg_rows, block_traversals) <= 0:
        return 0.0
    config = getattr(transformer, "config", None)
    default_heads = int(
        _config_value(config, "num_attention_heads", FLUX2_DEFAULT_NUM_HEADS)
    )
    default_head_dim = int(
        _config_value(config, "attention_head_dim", FLUX2_DEFAULT_HEAD_DIM)
    )
    first_block = None
    for attr in ("transformer_blocks", "single_transformer_blocks"):
        blocks = getattr(transformer, attr, ())
        try:
            first_block = next(iter(blocks))
        except (TypeError, StopIteration):
            continue
        # A loop wrapper keeps its originals in ``blocks``.  Inspecting the
        # first original preserves the real head shape after installation.
        nested = getattr(first_block, "blocks", None)
        if nested:
            first_block = nested[0]
        if getattr(first_block, "attn", None) is not None:
            break
    attention = getattr(first_block, "attn", None)
    heads, head_dim = _attention_shape_from_module(
        attention, default_heads, default_head_dim
    )
    sequence = float(token_count + encoder_sequence_length)
    return (
        2.0
        * float(cfg_rows)
        * float(heads)
        * float(head_dim)
        * sequence
        * sequence
        * float(block_traversals)
    )


def _block_calls_for_step(genome: Any, step: int) -> int | None:
    """Read a candidate's block-call count for one denoising step."""

    if genome is None:
        return None
    selected = genome
    genome_at = getattr(genome, "genome_at", None)
    if callable(genome_at):
        try:
            selected = genome_at(int(step))
        except (IndexError, TypeError, ValueError):
            selected = genome
    value = getattr(selected, "num_block_calls", None)
    if value is not None and not callable(value):
        try:
            return int(value)
        except (TypeError, ValueError):
            pass
    # A raw mapping is accepted by evaluator hooks and by JSON-loaded
    # manifests.  Keep this conversion local to avoid adding a dependency to
    # the accounting module's import path.
    if isinstance(genome, Mapping):
        try:
            from jello.genome.representation import LoopGenome, TimeSpecificLoopGenome

            parsed = (
                TimeSpecificLoopGenome.from_dict(genome)
                if (
                    genome.get("time_specific") is True
                    or "step_genomes" in genome
                    or "genomes" in genome
                    or "schedules" in genome
                    or "repeats" in genome
                    or "alleles" in genome
                )
                else LoopGenome.from_dict(genome)
            )
            selected = parsed.genome_at(step) if hasattr(parsed, "genome_at") else parsed
            return int(selected.num_block_calls)
        except (KeyError, TypeError, ValueError, IndexError):
            return None
    return None


def measure_transformer_tmacs(
    generator: Any,
    *,
    denoising_steps: int,
    device: str | Any,
    height: int,
    width: int,
    cfg_rows_per_image: int = 2,
    embeddings: Any | None = None,
    genome: Any | None = None,
    print_detailed: bool = False,
) -> TMACMeasurement:
    """Measure the active transformer graph in tera-MACs per image.

    This follows calflops' ``compute_metrics`` recipe but builds
    shape inputs from the loaded model and runtime resolution.  It profiles
    one image's CFG rows, once per denoising step, and advances the active
    DiT/cache schedules between traces.  State is reset in a ``finally`` block
    so the accounting pass cannot contaminate subsequent image generation.
    """

    steps = int(denoising_steps)
    cfg_rows = int(cfg_rows_per_image)
    if steps <= 0:
        raise ValueError("denoising_steps must be positive")
    if cfg_rows <= 0:
        raise ValueError("cfg_rows_per_image must be positive")

    pipeline = getattr(generator, "diffusion_pipeline", None)
    transformer = getattr(pipeline, "transformer", None)
    if transformer is None:
        raise TMACAccountingError(
            "cannot measure transformer TMACs before the diffusion pipeline is loaded"
        )
    # A lightweight lifecycle double may expose a Transformer-shaped object
    # without being a torch module.  Treat that as an explicit unavailable
    # measurement; a real nn.Module continues through the strict calflops path.
    try:
        import torch

        if not isinstance(transformer, torch.nn.Module):
            raise TMACAccountingError(
                "transformer is not a torch.nn.Module; inject tmac_measure_fn "
                "or set measure_tmacs=False for a lifecycle-only test"
            )
    except ImportError as exc:  # pragma: no cover - torch is a runtime dependency on GPU
        raise TMACAccountingError("torch is required for transformer MAC accounting") from exc
    try:
        from calflops import calculate_flops
    except ImportError as exc:  # pragma: no cover - depends on GPU environment
        raise TMACAccountingError(
            "calflops is required for measured transformer TMAC accounting"
        ) from exc

    # Keep this import local; importing compute_macs itself eagerly imports the
    # complete model registry and is unnecessary for the actual trace here.
    requested_height = int(height)
    requested_width = int(width)
    is_flux2 = _is_flux2_transformer(transformer)
    if is_flux2:
        effective_height, effective_width, resolution_binning = (
            resolve_flux2_runtime_resolution(
                height=requested_height,
                width=requested_width,
                vae_scale_factor=int(
                    getattr(generator, "vae_scale_factor", FLUX2_VAE_SCALE_FACTOR)
                ),
            )
        )
        spec = build_flux2_input_spec(
            transformer,
            height=effective_height,
            width=effective_width,
            batch_rows=cfg_rows,
            embeddings=embeddings,
            vae_scale_factor=int(
                getattr(generator, "vae_scale_factor", FLUX2_VAE_SCALE_FACTOR)
            ),
        )
        sample_input = build_flux2_inputs(
            transformer,
            spec=spec,
            device=device,
            embeddings=embeddings,
        )
    else:
        effective_height, effective_width, resolution_binning = (
            resolve_pixart_runtime_resolution(
                generator,
                height=requested_height,
                width=requested_width,
            )
        )
        spec = build_pixart_input_spec(
            transformer,
            height=effective_height,
            width=effective_width,
            batch_rows=cfg_rows,
            embeddings=embeddings,
            vae_scale_factor=int(
                getattr(generator, "vae_scale_factor", PIXART_VAE_SCALE_FACTOR)
            ),
        )
        sample_input = build_pixart_inputs(
            transformer,
            spec=spec,
            height=effective_height,
            width=effective_width,
            device=device,
            embeddings=embeddings,
        )

    per_step: list[float] = []
    needs_sdpa_correction = not _calflops_counts_sdpa(calculate_flops)
    sdpa_per_step_values: list[float] = []
    if needs_sdpa_correction:
        try:
            dense_block_count = len(getattr(transformer, "transformer_blocks"))
        except (AttributeError, TypeError):
            dense_block_count = 0
        if dense_block_count <= 0:
            dense_block_count = spec.token_count
        for step in range(steps):
            block_calls = _block_calls_for_step(genome, step)
            if block_calls is None:
                block_calls = _expanded_block_count(
                    genome, transformer, dense_block_count
                )
            if is_flux2:
                sdpa_per_step_values.append(
                    estimate_flux2_attention_macs_per_step(
                        transformer,
                        token_count=spec.token_count,
                        encoder_sequence_length=spec.encoder_sequence_length,
                        cfg_rows=cfg_rows,
                        block_traversals=block_calls,
                    )
                )
            else:
                sdpa_per_step_values.append(
                    estimate_sdpa_attention_macs_per_step(
                        transformer,
                        token_count=spec.token_count,
                        encoder_sequence_length=spec.encoder_sequence_length,
                        cfg_rows=cfg_rows,
                        block_traversals=block_calls,
                    )
                )
    try:
        _reset_runtime_state(generator)
        with torch.inference_mode():
            for step in range(steps):
                result = calculate_flops(
                    transformer,
                    kwargs=sample_input,
                    include_backPropagation=False,
                    print_results=print_detailed,
                    print_detailed=print_detailed,
                    output_as_string=False,
                )
                if not isinstance(result, Sequence) or len(result) < 2:
                    raise TMACAccountingError(
                        f"calflops returned an unexpected result {result!r}"
                    )
                macs = float(result[1])
                if not math.isfinite(macs) or macs < 0:
                    raise TMACAccountingError(f"calflops returned invalid MACs {macs!r}")
                per_step.append(macs)
                _advance_runtime_state(generator, step)
    finally:
        _reset_runtime_state(generator)

    raw_total = float(sum(per_step))
    if needs_sdpa_correction:
        # ``sdpa_per_step_values`` has one entry per measured step, including
        # timestep-specific genomes.  Be defensive for an unusual injected
        # profiler that returns fewer rows by padding with zero.
        sdpa_per_step_values.extend([0.0] * (len(per_step) - len(sdpa_per_step_values)))
    else:
        sdpa_per_step_values = [0.0] * len(per_step)
    attention_total = float(sum(sdpa_per_step_values))
    total = raw_total + attention_total
    return TMACMeasurement(
        total_macs=total,
        total_tmacs_per_image=total / MACS_PER_TMAC,
        per_step_macs=tuple(
            float(value) + float(sdpa_per_step_values[index])
            for index, value in enumerate(per_step)
        ),
        denoising_steps=steps,
        cfg_rows_per_image=cfg_rows,
        profile_batch_rows=cfg_rows,
        latent_height=spec.latent_height,
        latent_width=spec.latent_width,
        token_count=spec.token_count,
        encoder_sequence_length=spec.encoder_sequence_length,
        encoder_hidden_dim=spec.encoder_hidden_dim,
        source=(
            ("calflops+analytic_flux2_sdpa" if is_flux2 else "calflops+analytic_sdpa")
            if needs_sdpa_correction
            else "calflops"
        ),
        raw_calflops_macs=raw_total,
        sdpa_attention_macs=attention_total,
        requested_height=requested_height,
        requested_width=requested_width,
        effective_height=effective_height,
        effective_width=effective_width,
        resolution_binning=resolution_binning,
        attention_accounting=(
            (
                "analytic_flux2_qk_av_added_calflops_sdpa_hook_missing"
                if is_flux2
                else "analytic_qk_av_added_calflops_sdpa_hook_missing"
            )
            if needs_sdpa_correction
            else "calflops_sdpa_hook"
        ),
    )


def measure_baseline_step_macs(
    generator: Any,
    *,
    device: str | Any,
    height: int,
    width: int,
    cfg_rows_per_image: int = 2,
    embeddings: Any | None = None,
    measure_fn: Any | None = None,
) -> float:
    """Measure ONE plain no-loop denoising step, in MACs.

    ``C_base(K) = K * this`` is the whole point: with K evolvable, the base
    cost of a candidate has to come from a real single-step profile rather
    than from a remembered constant for one particular step count.  The
    caller is responsible for having an identity (no-loop) schedule installed
    -- the profile counts whatever block traversals the live graph performs.

    ``measure_fn`` exists so CPU tests and injected accounting hooks reuse the
    identical code path as the production calflops measurement.
    """

    measure = measure_fn or measure_transformer_tmacs
    measurement = TMACMeasurement.from_value(
        measure(
            generator,
            denoising_steps=1,
            device=device,
            height=int(height),
            width=int(width),
            cfg_rows_per_image=int(cfg_rows_per_image),
            embeddings=embeddings,
            genome=None,
        )
    )
    if measurement.per_step_macs:
        baseline = float(measurement.per_step_macs[0])
    else:
        baseline = float(measurement.total_macs)
    if not math.isfinite(baseline) or baseline <= 0:
        raise TMACAccountingError(
            f"baseline single-step measurement returned {baseline!r} MACs"
        )
    return baseline


def decompose_measurement(
    measurement: Any,
    baseline_step_macs: float,
    *,
    num_steps: int | None = None,
) -> TMACMeasurement:
    """Return ``measurement`` with C_base/C_loops filled in and verified."""

    normalized = TMACMeasurement.from_value(measurement)
    if num_steps is not None:
        from dataclasses import replace as _replace

        normalized = _replace(normalized, num_steps=int(num_steps))
    decomposed = normalized.with_decomposition(baseline_step_macs)
    decomposed.verify_decomposition()
    return decomposed


__all__ = [
    "ACCOUNTING_VERSION",
    "DECOMPOSITION_REL_TOLERANCE",
    "DECOMPOSITION_UNAVAILABLE",
    "decompose_measurement",
    "measure_baseline_step_macs",
    "FLUX2_DEFAULT_CONTEXT_DIM",
    "FLUX2_DEFAULT_HEAD_DIM",
    "FLUX2_DEFAULT_IN_CHANNELS",
    "FLUX2_DEFAULT_NUM_HEADS",
    "FLUX2_DEFAULT_TEXT_SEQUENCE_LENGTH",
    "Flux2InputSpec",
    "FLUX2_PACKING_FACTOR",
    "FLUX2_VAE_SCALE_FACTOR",
    "MACS_PER_TMAC",
    "PIXART_DEFAULT_CAPTION_CHANNELS",
    "PIXART_DEFAULT_TEXT_SEQUENCE_LENGTH",
    "PIXART_VAE_SCALE_FACTOR",
    "PixArtInputSpec",
    "TMACAccountingError",
    "TMACMeasurement",
    "build_flux2_input_spec",
    "build_flux2_inputs",
    "build_pixart_input_spec",
    "build_pixart_inputs",
    "estimate_flux2_attention_macs_per_step",
    "estimate_sdpa_attention_macs_per_step",
    "measure_transformer_tmacs",
    "resolve_flux2_runtime_resolution",
    "resolve_pixart_runtime_resolution",
]
