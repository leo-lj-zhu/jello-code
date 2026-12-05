"""Model-agnostic block topology descriptors for loop transfer.

``LoopGenome`` indexes transformer blocks with a single flat integer range,
which is all a search on one model needs.  Transferring a genome *between*
models needs one more piece of information: which flat indices belong to
which architectural stage.

PixArt-Alpha and PixArt-Sigma are both a single homogeneous stack of 28
blocks, so their flat indices already mean the same thing and a transfer is
index-preserving.  FLUX-style models are not: FLUX.1-dev runs 19 dual-stream
("double") blocks followed by 38 single-stream blocks, and flat index 20 is
a structurally different object in that stack than flat index 20 of a
28-block PixArt stack.  Mapping a genome by flat depth fraction alone would
happily move a loop across that boundary and silently change what the loop
means.

A :class:`ModelTopology` therefore records the ordered stages that tile the
flat index range, so a loop can be checked against (and kept inside) the
stage it was found in.

This module is deliberately dependency-free (no torch, no yaml) so that it
imports without a GPU stack and can be unit tested without model weights.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


def _check_int(name: str, value: object, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True, slots=True, order=True)
class BlockStage:
    """One contiguous, architecturally homogeneous run of blocks.

    ``start`` and ``end`` are inclusive flat block indices, matching
    :class:`~jello.genome.representation.SegmentLoop`.
    """

    name: str
    start: int
    end: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("stage name must be a non-empty string")
        _check_int("start", self.start, minimum=0)
        _check_int("end", self.end, minimum=0)
        if self.end < self.start:
            raise ValueError(
                f"stage {self.name!r} must have end >= start, got "
                f"start={self.start}, end={self.end}"
            )

    @property
    def length(self) -> int:
        """Number of block positions in this stage."""

        return self.end - self.start + 1

    def contains(self, index: int) -> bool:
        """Whether a flat block index falls inside this stage."""

        return self.start <= int(index) <= self.end

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "start": self.start, "end": self.end}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BlockStage":
        if not isinstance(data, Mapping):
            raise TypeError(f"stage must be a mapping, got {type(data).__name__}")
        missing = {"name", "start", "end"} - set(data)
        if missing:
            raise ValueError(f"stage is missing {sorted(missing)}")
        return cls(name=str(data["name"]), start=data["start"], end=data["end"])


@dataclass(frozen=True, slots=True)
class ModelTopology:
    """The block layout of one model, as seen by the loop representation.

    ``model_id`` is the key used in configs and reports (for example
    ``"pixart_sigma"``).  ``family`` groups models that share a graph
    compiler and generator wrapper.  ``stages`` must tile ``[0, num_blocks)``
    in order with no gap and no overlap; omitting it produces a single
    ``"transformer"`` stage, which is the correct description of a
    homogeneous stack and the safe default for a model this module has never
    heard of.

    ``source`` records where the layout came from, so a report can
    distinguish a registered topology from one a config declared or from the
    flat fallback.
    """

    model_id: str
    family: str
    num_blocks: int
    stages: tuple[BlockStage, ...] = ()
    source: str = "registry"
    notes: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id:
            raise ValueError("model_id must be a non-empty string")
        if not isinstance(self.family, str) or not self.family:
            raise ValueError("family must be a non-empty string")
        _check_int("num_blocks", self.num_blocks, minimum=1)

        parsed: list[BlockStage] = []
        for stage in tuple(self.stages):
            if isinstance(stage, BlockStage):
                parsed.append(stage)
            elif isinstance(stage, Mapping):
                parsed.append(BlockStage.from_dict(stage))
            else:
                raise TypeError(
                    f"stages must contain BlockStage values, got {type(stage).__name__}"
                )
        if not parsed:
            parsed = [BlockStage("transformer", 0, self.num_blocks - 1)]

        cursor = 0
        seen: set[str] = set()
        for stage in parsed:
            if stage.name in seen:
                raise ValueError(f"duplicate stage name {stage.name!r}")
            seen.add(stage.name)
            if stage.start != cursor:
                raise ValueError(
                    f"stages must tile the block range without gaps or overlap: "
                    f"stage {stage.name!r} starts at {stage.start}, expected {cursor}"
                )
            cursor = stage.end + 1
        if cursor != self.num_blocks:
            raise ValueError(
                f"stages must cover all {self.num_blocks} blocks, covered {cursor}"
            )

        object.__setattr__(self, "stages", tuple(parsed))

    @property
    def stage_names(self) -> tuple[str, ...]:
        """Ordered stage names, the signature a transfer must agree on."""

        return tuple(stage.name for stage in self.stages)

    @property
    def stage_signature(self) -> str:
        """Compact ordered stage identity, ignoring stage lengths."""

        return "|".join(self.stage_names)

    @property
    def is_homogeneous(self) -> bool:
        """Whether this model is one undifferentiated block stack."""

        return len(self.stages) == 1

    def stage_of(self, index: int) -> BlockStage:
        """Return the stage owning a flat block index."""

        position = _check_int("index", int(index), minimum=0)
        for stage in self.stages:
            if stage.contains(position):
                return stage
        raise ValueError(
            f"block index {position} is outside {self.model_id} "
            f"(num_blocks={self.num_blocks})"
        )

    def stage(self, name: str) -> BlockStage:
        """Return a stage by name."""

        for stage in self.stages:
            if stage.name == name:
                return stage
        raise KeyError(f"{self.model_id} has no stage {name!r}")

    def same_layout_as(self, other: "ModelTopology") -> bool:
        """Whether an index-preserving transfer is exactly meaningful.

        True only when both models have the same ordered stage names *and*
        the same stage boundaries, which is the PixArt-Alpha/Sigma case and
        the base/distilled case of any single family.
        """

        return (
            self.num_blocks == other.num_blocks
            and tuple(stage.to_dict() for stage in self.stages)
            == tuple(stage.to_dict() for stage in other.stages)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "family": self.family,
            "num_blocks": self.num_blocks,
            "stages": [stage.to_dict() for stage in self.stages],
            "stage_signature": self.stage_signature,
            "source": self.source,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelTopology":
        if not isinstance(data, Mapping):
            raise TypeError(f"topology must be a mapping, got {type(data).__name__}")
        for required in ("model_id", "family", "num_blocks"):
            if required not in data:
                raise ValueError(f"topology is missing {required!r}")
        return cls(
            model_id=str(data["model_id"]),
            family=str(data["family"]),
            num_blocks=data["num_blocks"],
            stages=tuple(data.get("stages", ())),
            source=str(data.get("source", "declared")),
            notes=data.get("notes"),
        )

    @classmethod
    def flat(
        cls,
        model_id: str,
        num_blocks: int,
        *,
        family: str | None = None,
        source: str = "declared",
        notes: str | None = None,
    ) -> "ModelTopology":
        """Build a single-stage topology for a homogeneous block stack."""

        return cls(
            model_id=model_id,
            family=family or model_id,
            num_blocks=num_blocks,
            source=source,
            notes=notes,
        )


def _stages(*spec: tuple[str, int]) -> tuple[BlockStage, ...]:
    """Build consecutive stages from ``(name, length)`` pairs."""

    stages: list[BlockStage] = []
    cursor = 0
    for name, length in spec:
        stages.append(BlockStage(name, cursor, cursor + int(length) - 1))
        cursor += int(length)
    return tuple(stages)


# Only layouts this repository can actually instantiate are registered here.
# Block counts come from the checked-in generators: PixArt-Alpha/Sigma XL-2
# are 28-block homogeneous stacks, and FLUX.1 has 19 double and 38 single
# blocks.  FLUX 2 Klein uses the same
# two-stage idea with a much smaller stack: five double-stream blocks followed
# by twenty single-stream blocks.  Keeping that boundary explicit is
# important because a loop cannot legally jump from a double-stream block
# (which carries image and text states separately) into a single-stream block
# (which carries their concatenation).
_REGISTRY: dict[str, ModelTopology] = {
    topology.model_id: topology
    for topology in (
        ModelTopology("pixart_alpha", "pixart", 28),
        ModelTopology("pixart_sigma", "pixart", 28),
        ModelTopology(
            "pixart_lcm",
            "pixart",
            28,
            notes=(
                "PixArt-LCM-XL-2-1024-MS: PixArt-Alpha distilled with latent "
                "consistency distillation; identical 28-block stack, so a "
                "transfer from pixart_alpha is index-preserving"
            ),
        ),
        ModelTopology("dit_xl", "dit", 28),
        ModelTopology("minit2i_b16", "minit2i", 17,
                      stages=_stages(("double", 17)),
                      notes="MiniT2I-B/16 joint blocks; text preamble excluded"),
        ModelTopology("minit2i_l16", "minit2i", 23,
                      stages=_stages(("double", 23)),
                      notes="MiniT2I-L/16 joint blocks; text preamble excluded"),
        ModelTopology("raev2_siglip2_b", "diffusionbench_rae", 30,
                      stages=_stages(("encoder", 28), ("decoder", 2)),
                      notes="DiffusionBench 615M T2I RAE-SigLIP2-B proxy"),
        # Scale-RAE's query-conditioned checkpoints use a 32-block
        # LightningDiT diffusion head.  The two published model sizes share
        # this homogeneous block layout even though their hidden dimensions
        # (and Qwen text encoders) differ, so loop transfer is index
        # preserving between them.
        ModelTopology(
            "scale_rae_dit2_4b",
            "scale_rae",
            32,
            notes=(
                "Scale-RAE Qwen1.5B/DiT2.4B: 32-block query-conditioned "
                "LightningDiT diffusion head"
            ),
        ),
        ModelTopology(
            "scale_rae_dit9_8b",
            "scale_rae",
            32,
            notes=(
                "Scale-RAE Qwen7B/DiT9.8B: 32-block query-conditioned "
                "LightningDiT diffusion head"
            ),
        ),
        # PixelUMM's text-to-image path denoises through the 36-layer
        # Qwen3-NaViT decoder (``language_model.model.layers``).  Every layer
        # carries a separate "gen" expert (``*_moe_gen``) that the denoised
        # image tokens flow through, so the stack is homogeneous for looping
        # purposes: block ``i`` is decoder layer ``i``.
        ModelTopology(
            "pixelumm",
            "pixelumm",
            36,
            notes=(
                "PixelUMM S8-F22-R05: 36-layer Qwen3-NaViT decoder with "
                "separate gen-expert weights; DPM-Solver++ 2M, CFG on every step"
            ),
        ),
        # HiDream-O1-Image denoises through Qwen3-VL-8B's 36 text decoder
        # layers (``model.language_model.layers``); text and image tokens share
        # the weights, and only the timestep + image tokens are looped.
        ModelTopology(
            "hidream_o1",
            "hidream_o1",
            36,
            notes=(
                "HiDream-O1-Image: Qwen3-VL-8B pixel DiT (patch 32, x-prediction), "
                "36 decoder layers; UniPC shift 3, CFG 5"
            ),
        ),
        ModelTopology(
            "flux_dev",
            "flux",
            57,
            stages=_stages(("double", 19), ("single", 38)),
            notes="FLUX.1-dev: 19 dual-stream then 38 single-stream blocks",
        ),
        ModelTopology(
            "flux2_klein_4b",
            "flux2",
            25,
            stages=_stages(("double", 5), ("single", 20)),
            notes=(
                "FLUX.2 Klein 4B: five double-stream then twenty "
                "single-stream blocks; distilled to four denoising steps"
            ),
        ),
    )
}

# Aliases keep config spellings and ``EvaluationConfig.model_name`` values
# pointing at one canonical topology.
_ALIASES: dict[str, str] = {
    "minit2i": "minit2i_b16",
    "minit2i-b/16": "minit2i_b16",
    "minit2i-b-16": "minit2i_b16",
    "minit2i_b_16": "minit2i_b16",
    "minit2i-l/16": "minit2i_l16",
    "minit2i-l-16": "minit2i_l16",
    "minit2i_l_16": "minit2i_l16",
    "pixart": "pixart_alpha",
    "pixart-alpha": "pixart_alpha",
    "pixartalpha": "pixart_alpha",
    "pixart-sigma": "pixart_sigma",
    "pixart_alpha_lcm": "pixart_lcm",
    "pixart-lcm": "pixart_lcm",
    "pixartlcm": "pixart_lcm",
    "lcm": "pixart_lcm",
    "pixartsigma": "pixart_sigma",
    "sigma": "pixart_sigma",
    "alpha": "pixart_alpha",
    "dit-xl": "dit_xl",
    "ditxl": "dit_xl",
    "scale-rae-dit2.4b": "scale_rae_dit2_4b",
    "scale_rae_dit2.4b": "scale_rae_dit2_4b",
    "scale_rae_qwen1.5b_dit2.4b": "scale_rae_dit2_4b",
    "scale-rae-qwen1.5b_dit2.4b": "scale_rae_dit2_4b",
    "scale-rae-qwen1.5b-dit2.4b": "scale_rae_dit2_4b",
    "scale_rae_qwen15b_dit24b": "scale_rae_dit2_4b",
    "scale_rae_2_4b": "scale_rae_dit2_4b",
    "rae_dit2_4b": "scale_rae_dit2_4b",
    "rae2.4b": "scale_rae_dit2_4b",
    "scale_rae": "scale_rae_dit2_4b",
    "scale-rae": "scale_rae_dit2_4b",
    "rae": "scale_rae_dit2_4b",
    "scale-rae-dit9.8b": "scale_rae_dit9_8b",
    "scale_rae_dit9.8b": "scale_rae_dit9_8b",
    "scale_rae_qwen7b_dit9.8b": "scale_rae_dit9_8b",
    "scale-rae-qwen7b_dit9.8b": "scale_rae_dit9_8b",
    "scale-rae-qwen7b-dit9.8b": "scale_rae_dit9_8b",
    "scale_rae_qwen7b_dit98b": "scale_rae_dit9_8b",
    "scale_rae_9_8b": "scale_rae_dit9_8b",
    "rae_dit9_8b": "scale_rae_dit9_8b",
    "rae9.8b": "scale_rae_dit9_8b",
    "pixel_umm": "pixelumm",
    "pixel-umm": "pixelumm",
    "pixelumm_8b": "pixelumm",
    "pixelumm-8b": "pixelumm",
    "pixelumm_s8_f22_r05": "pixelumm",
    "pixelumm-s8-f22-r05": "pixelumm",
    "nvidia/pixelumm": "pixelumm",
    "hidream": "hidream_o1",
    "hidream-o1": "hidream_o1",
    "hidream_o1_image": "hidream_o1",
    "hidream-o1-image": "hidream_o1",
    "hidream-ai/hidream-o1-image": "hidream_o1",
    "flux": "flux_dev",
    "flux-dev": "flux_dev",
    "flux.1-dev": "flux_dev",
    "flux2-klein-4b": "flux2_klein_4b",
    "flux.2-klein-4b": "flux2_klein_4b",
    "flux2": "flux2_klein_4b",
    "flux-2": "flux2_klein_4b",
    "flux2_klein": "flux2_klein_4b",
    "flux2-klein": "flux2_klein_4b",
    "flux2klein4b": "flux2_klein_4b",
    "klein4b": "flux2_klein_4b",
}


def canonical_model_id(model_name: str) -> str:
    """Normalize a config spelling to a canonical topology key."""

    key = str(model_name).strip().lower().replace(" ", "_")
    return _ALIASES.get(key, key)


def register_topology(topology: ModelTopology, *, overwrite: bool = False) -> None:
    """Register a model layout for use by name.

    Use this for a model the repository gains support for after this module
    was written; it is also how a test declares a small synthetic layout.
    """

    if not isinstance(topology, ModelTopology):
        raise TypeError(
            f"topology must be a ModelTopology, got {type(topology).__name__}"
        )
    key = canonical_model_id(topology.model_id)
    if key in _REGISTRY and not overwrite:
        existing = _REGISTRY[key]
        if existing.to_dict() == topology.to_dict():
            return
        raise ValueError(
            f"topology {key!r} is already registered; pass overwrite=True to replace it"
        )
    _REGISTRY[key] = topology


def registered_models() -> tuple[str, ...]:
    """Return the canonical ids of every registered layout."""

    return tuple(sorted(_REGISTRY))


def get_topology(
    model_name: str,
    *,
    num_blocks: int | None = None,
    stages: Sequence[Any] | None = None,
    family: str | None = None,
    strict: bool = False,
) -> ModelTopology:
    """Resolve a model layout, preferring explicit declarations.

    ``stages`` (with ``num_blocks``) declares a layout inline, which is how a
    transfer config describes a model this module does not know.  With no
    declaration, a registered layout is returned.  Failing that, and unless
    ``strict``, a single-stage layout of ``num_blocks`` is returned with
    ``source="flat_fallback"`` -- correct for a homogeneous stack, and marked
    so a report never presents a guess as a known architecture.

    When both a registration and an explicit ``num_blocks`` exist and they
    disagree, the explicit value wins but the mismatch is recorded in
    ``notes``: a config running a 28-block model under a name registered with
    a different depth is a real inconsistency the report should surface.
    """

    key = canonical_model_id(model_name)
    registered = _REGISTRY.get(key)

    if stages:
        if num_blocks is None:
            raise ValueError(
                "declaring stages requires num_blocks so the tiling can be checked"
            )
        return ModelTopology(
            model_id=key,
            family=family or (registered.family if registered else key),
            num_blocks=int(num_blocks),
            stages=tuple(stages),
            source="declared",
        )

    if registered is not None:
        if num_blocks is None or int(num_blocks) == registered.num_blocks:
            return registered
        return ModelTopology(
            model_id=key,
            family=family or registered.family,
            num_blocks=int(num_blocks),
            source="declared_num_blocks_override",
            notes=(
                f"registered layout for {key!r} has "
                f"{registered.num_blocks} blocks; config declared {int(num_blocks)}"
            ),
        )

    if strict:
        raise KeyError(
            f"no registered topology for {model_name!r}; register one or declare "
            f"num_blocks/stages in the config. Known: {registered_models()}"
        )
    if num_blocks is None:
        raise ValueError(
            f"unknown model {model_name!r} and no num_blocks to fall back on"
        )
    return ModelTopology(
        model_id=key,
        family=family or key,
        num_blocks=int(num_blocks),
        source="flat_fallback",
        notes="layout not registered; assumed one homogeneous block stack",
    )


__all__ = [
    "BlockStage",
    "ModelTopology",
    "canonical_model_id",
    "get_topology",
    "register_topology",
    "registered_models",
]
