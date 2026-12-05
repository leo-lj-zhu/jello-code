"""Text-to-video for the looped PixelUMM backend.

PixelUMM generates video with the *same* gen-expert decoder as stills: noisy
spatio-temporal "tubes" (``temporal_patch_size`` frames x ``patch`` x ``patch``
x 3 raw pixels, THW order) are embedded by ``pixel_video_patch_embed_mot_gen``,
run through all 36 layers in ``mode="gen"`` against the cached text K/V, and
decoded by ``video_unpatchify_head``.  Everything the image path has -- the
call-indexed loop programs with layer-major block damping, the gen-expert
LoRA/NoRA adapters, the per-(call, loop) gates -- therefore applies verbatim:
:meth:`PixelUMMImageGenerator._velocity` is shared and only switches the
embedder/head when the chunk context is a video one.

Differences from T2I (all taken from upstream ``_generate_t2v_one`` /
``generate_video``):

* video MRoPE ids (``_video_mrope_position_ids`` with ``fps`` -> the temporal
  axis is rescaled to the 24 fps base, so ids are float32);
* CFG's reference context is a *negative prompt* run through the ChatML shell,
  not the empty prompt;
* two samplers: our call-indexed DPM-Solver++ 2M (``sample_flow_dpm``; K calls,
  what the loop/adapter arms use at the genome's own K) and upstream's flow
  UniPC (the T2V default, 35 steps) wrapped with a call counter.  UniPC makes
  exactly ``num_steps`` model calls, so a no-loop schedule of that length
  indexes it one-to-one.

Defaults (``inference.py --task t2v``): 96 frames, 176x320, 24 fps, 35 UniPC
steps (50 for DPM-Solver), shift 10, CFG 6, the released negative prompt.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import importlib.util
from pathlib import Path
import sys
import types
from typing import Any

from . import pixelumm as _pu

DEFAULT_FRAMES = 96
DEFAULT_HEIGHT = 176
DEFAULT_WIDTH = 320
DEFAULT_FPS = 24.0
DEFAULT_UNIPC_STEPS = 35
DEFAULT_DPM_STEPS = 50
DEFAULT_SHIFT = 10.0
DEFAULT_CFG = 6.0
NEGATIVE_PROMPT_RELPATH = "experiments/s8_f22_r07/t2v_negative_prompt.txt"


def read_negative_prompt(code_path: str | Path | None = None, path: str | Path | None = None) -> str:
    """The released T2V negative prompt (stripped, like ``--negative-prompt-file``)."""

    target = Path(path) if path else Path(code_path or _pu.DEFAULT_CODE_PATH) / NEGATIVE_PROMPT_RELPATH
    text = target.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"negative prompt file {target} is empty")
    return text


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------


def video_grid(
    frames: int, height: int, width: int, *, patch: int = 16, tube_frames: int = 4
) -> tuple[int, int, int]:
    """``(temporal_groups, h_patches, w_patches)`` of a video; sizes must tile exactly."""

    if frames % tube_frames:
        raise ValueError(f"frames={frames} must be divisible by the tube length {tube_frames}")
    if height % patch or width % patch or height <= 0 or width <= 0:
        raise ValueError(f"video size {(height, width)} must be a positive multiple of {patch}")
    return frames // tube_frames, height // patch, width // patch


def tubes_to_frames(tubes: Any, grid: tuple[int, int, int], *, patch: int = 16, tube_frames: int = 4) -> Any:
    """``(B, T*h*w, tube_frames*patch*patch*3)`` flow pixels -> ``(B, F, H, W, 3)`` in ``[-1, 1]``.

    Exactly upstream ``untubeify`` (THW token order, tube = ``tf, p, p, 3``).
    """

    t, h, w = grid
    batch = tubes.shape[0]
    x = tubes.float().reshape(batch, t, h, w, tube_frames, patch, patch, 3)
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(batch, t * tube_frames, h * patch, w * patch, 3)
    return x.clamp(-1, 1)


def frames_to_uint8(frames: Any) -> Any:
    """``[-1, 1]`` floats -> uint8 numpy, upstream's quantisation (truncating)."""

    import torch

    return ((frames.clamp(-1, 1) + 1) / 2 * 255).to(torch.uint8).cpu().numpy()


def video_position_ids(generator: Any, rope_start: int, grid: tuple[int, int, int], fps: float) -> Any:
    """MRoPE ids ``(3, T*h*w)`` of the noisy tubes (CPU, cached)."""

    key = (int(rope_start), *map(int, grid), float(fps))
    cache = generator._video_rope_cache
    cached = cache.get(key)
    if cached is None:
        tube_frames = int(generator.model.config.pixel_video_temporal_patch_size)
        ids, _ = generator.model._video_mrope_position_ids(
            int(rope_start), grid[0], grid[1], grid[2],
            device=None, fps=float(fps), temporal_compression_factor=tube_frames,
            include_start=False, include_end=False,
        )
        cached = ids.cpu()
        cache[key] = cached
    return cached


# ---------------------------------------------------------------------------
# samplers
# ---------------------------------------------------------------------------

_UNIPC_PKG = "_pixelumm_upstream_unipc"


def load_upstream_unipc(code_path: str | Path | None = None) -> Callable[..., Any]:
    """Upstream ``sample_flow_unipc``, loaded by file path.

    ``modeling.pixelumm.flow_unipc`` only needs torch/numpy, but importing it
    through its package drags in the whole model stack; a synthetic package that
    points at the directory resolves its one relative import without that.
    """

    module = sys.modules.get(f"{_UNIPC_PKG}.flow_unipc")
    if module is None:
        root = Path(code_path or _pu.DEFAULT_CODE_PATH) / "modeling" / "pixelumm"
        if not (root / "flow_unipc.py").is_file():
            raise FileNotFoundError(f"upstream flow_unipc.py not found under {root}")
        package = types.ModuleType(_UNIPC_PKG)
        package.__path__ = [str(root)]
        sys.modules[_UNIPC_PKG] = package
        for name in ("flow_unipc_scheduler", "flow_unipc"):
            spec = importlib.util.spec_from_file_location(f"{_UNIPC_PKG}.{name}", root / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
    return module.sample_flow_unipc


def sample_flow_unipc_indexed(
    velocity_fn: Callable[[Any, float, int], Any],
    x: Any,
    *,
    num_steps: int,
    shift: float,
    code_path: str | Path | None = None,
) -> Any:
    """Upstream flow-UniPC with ``velocity_fn(x, t, call_index)``.

    UniPC calls the model exactly once per step (its corrector reuses the
    *next* call's output), so ``call_index`` runs ``0 .. num_steps - 1``.  The
    solver is upstream's, untouched; this only adds the counter.
    """

    sampler = load_upstream_unipc(code_path)
    calls = [0]

    def wrapped(state: Any, t: float) -> Any:
        index = calls[0]
        calls[0] += 1
        return velocity_fn(state, t, index)

    out = sampler(wrapped, x, num_steps=int(num_steps), shift=float(shift))
    if calls[0] != int(num_steps):  # pragma: no cover - structural invariant
        raise RuntimeError(f"UniPC made {calls[0]} calls for {num_steps} steps")
    return out


# ---------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------


def encode_video_prompts(generator: Any, prompts: Sequence[str], negative_prompt: str) -> Mapping[str, Any]:
    """Prefill each prompt plus the shared negative prompt (CFG reference)."""

    generator._load_model()
    normalized = tuple(str(p) for p in prompts)
    pending = [p for p in dict.fromkeys(normalized) if p not in generator._prefill_cache]
    negative = str(negative_prompt)
    need_negative = negative not in generator._video_uncond
    if pending or need_negative:
        generator._restore_und_weights()
        for prompt in pending:
            generator._prefill_cache[prompt] = generator._prefill_prompt(prompt)
        if need_negative:
            keys, values, rope = generator._prefill_prompt(negative)
            generator._video_uncond[negative] = _pu.PixelUMMUncond(keys, values, rope)
        if generator.offload_und:
            generator._offload_und_weights()
    conditioning = _pu.PixelUMMConditioning(
        [generator._prefill_cache[p][0] for p in normalized],
        [generator._prefill_cache[p][1] for p in normalized],
        [generator._prefill_cache[p][2] for p in normalized],
        uncond=generator._video_uncond[negative],
        prompts=normalized,
    )
    return {
        "prompts": normalized,
        "conditionings": conditioning,
        "prompt_conditioning": conditioning,
        "conditioning": conditioning,
        "negative_prompt": negative,
    }


# ---------------------------------------------------------------------------
# generation
# ---------------------------------------------------------------------------


def denoise_video(
    generator: Any,
    cond: Any,
    noise: Any,
    grid: tuple[int, int, int],
    *,
    fps: float,
    sampler: str,
    num_steps: int,
) -> Any:
    """Run the installed schedule over video tokens; returns ``(B, tokens, tube_dim)``."""

    schedule = generator._active_schedule()
    if schedule.num_inference_steps != int(num_steps):
        raise ValueError(
            f"installed schedule has {schedule.num_inference_steps} calls but the "
            f"{sampler} sampler runs {num_steps}"
        )
    ctx = _pu._ChunkContext(
        generator,
        cond,
        grid_hw=(grid[0] * grid[1], grid[2]),
        need_uncond=generator.guidance_scale > 1.0,
        num_tokens=grid[0] * grid[1] * grid[2],
        position_fn=lambda rope: video_position_ids(generator, rope, grid, fps),
        video=True,
    )

    def velocity(state: Any, t_value: float, call_index: int) -> Any:
        return generator._velocity(state, t_value, call_index, ctx)

    if sampler == "dpm":
        if num_steps < 3:
            raise ValueError("T2V DPM-Solver requires at least 3 steps")
        return _pu.sample_flow_dpm(
            velocity, noise, num_steps=num_steps, shift=generator.timestep_shift
        )
    if sampler == "unipc":
        return sample_flow_unipc_indexed(
            velocity, noise, num_steps=num_steps, shift=generator.timestep_shift,
            code_path=generator.code_path,
        )
    raise ValueError(f"sampler must be 'dpm' or 'unipc', got {sampler!r}")


def generate_videos(
    generator: Any,
    embeddings: Mapping[str, Any],
    *,
    seeds: Sequence[int],
    frames: int = DEFAULT_FRAMES,
    height: int = DEFAULT_HEIGHT,
    width: int = DEFAULT_WIDTH,
    fps: float = DEFAULT_FPS,
    sampler: str = "dpm",
    num_steps: int | None = None,
    return_float: bool = False,
) -> list[Any]:
    """One video per prompt (rows run one at a time) as ``(F, H, W, 3)`` uint8 arrays.

    ``sampler="dpm"`` uses the installed schedule's own ``K``; ``"unipc"``
    needs ``num_steps`` (35 by default) and a schedule with that many calls
    (the identity one for the paper-default reference).  Noise is the
    batch-independent CPU-generator draw, identical to upstream's
    ``torch.manual_seed(seed); randn(tokens, tube_dim)``.
    """

    import torch

    generator.create_diffusion_pipeline()
    prompts = tuple(embeddings.get("prompts", ()))
    if len(seeds) != len(prompts):
        raise ValueError(f"expected {len(prompts)} seeds, got {len(seeds)}")
    cond = generator._conditioning_from_embeddings(embeddings, len(prompts))
    if cond is None:
        raise ValueError("generate_videos needs conditioning from encode_video_prompts")
    cfg = generator.model.config
    patch = int(cfg.patch_size)
    tube_frames = int(cfg.pixel_video_temporal_patch_size)
    grid = video_grid(frames, height, width, patch=patch, tube_frames=tube_frames)
    tokens = grid[0] * grid[1] * grid[2]
    tube_dim = tube_frames * patch * patch * 3
    if num_steps is None:
        num_steps = DEFAULT_UNIPC_STEPS if sampler == "unipc" else generator.num_inference_steps
    device = generator.torch_device
    out: list[Any] = []
    for row in range(len(prompts)):
        chunk_cond = cond[[row]].to(device)
        noise = _pu.seeded_pixel_noise_batch([int(seeds[row])], tokens, tube_dim, device=device)
        with torch.no_grad():
            tubes = denoise_video(
                generator, chunk_cond, noise, grid, fps=fps, sampler=sampler, num_steps=int(num_steps)
            )
            video = tubes_to_frames(tubes, grid, patch=patch, tube_frames=tube_frames)
        if not torch.isfinite(video).all():
            raise RuntimeError("PixelUMM generated non-finite video pixels")
        out.append(video[0].cpu() if return_float else frames_to_uint8(video[0]))
    return out


def save_mp4(frames: Any, path: str | Path, fps: float = DEFAULT_FPS) -> Path:
    """Write ``(F, H, W, 3)`` uint8 as H.264/yuv420p (upstream's ``save_video_mp4`` settings)."""

    import numpy as np

    path = Path(path)
    array = np.asarray(frames)
    count, height, width, _ = array.shape
    try:
        import imageio_ffmpeg
    except ImportError as exc:  # pragma: no cover - environment
        raise ImportError("writing mp4 needs imageio-ffmpeg") from exc
    writer = imageio_ffmpeg.write_frames(
        str(path), (width, height), fps=max(float(fps), 1.0), codec="libx264",
        pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
        output_params=["-movflags", "+faststart"], ffmpeg_log_level="error",
    )
    writer.send(None)
    try:
        for index in range(count):
            writer.send(np.ascontiguousarray(array[index]))
    finally:
        writer.close()
    return path


__all__ = [
    "DEFAULT_CFG",
    "DEFAULT_DPM_STEPS",
    "DEFAULT_FPS",
    "DEFAULT_FRAMES",
    "DEFAULT_HEIGHT",
    "DEFAULT_SHIFT",
    "DEFAULT_UNIPC_STEPS",
    "DEFAULT_WIDTH",
    "denoise_video",
    "encode_video_prompts",
    "frames_to_uint8",
    "generate_videos",
    "load_upstream_unipc",
    "read_negative_prompt",
    "sample_flow_unipc_indexed",
    "save_mp4",
    "tubes_to_frames",
    "video_grid",
    "video_position_ids",
]
