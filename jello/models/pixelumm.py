"""NVIDIA PixelUMM support for :mod:`jello.models`.

PixelUMM is a 36-layer Qwen3 Mixture-of-Transformers: text tokens run through
the "und" expert, noisy pixel tokens through the "gen" expert.  A text-to-image
sample prefills the ChatML prompt (plus ``<vision_start>``) once into a
per-layer KV cache with the und expert; every denoising call then runs *only*
the 256 noisy patch tokens through all 36 layers in ``mode="gen"``.  Those
tokens attend bidirectionally to themselves and to the cached text K/V of the
same layer.  There is no timestep embedding.  The pixel head predicts clean
pixels ``x``; the sampler is DPM-Solver++ (2M) over shifted flow timesteps and
``K`` steps is exactly ``K`` model calls.

This module keeps that behind the same small contract as
:mod:`jello.models.scale_rae`:

* :func:`compile_schedule` / :class:`PixelUMMLoopSchedule` are
  dependency-light, JSON-auditable schedule artifacts (one loop genome per
  denoising call; with DPM-Solver every one of the ``K`` entries executes);
* :func:`execute_program` is the (torch-agnostic) layer-major/segment/none
  damped loop executor, selected per call by an integer call counter owned by
  the sampler -- never by a sigma lookup;
* :func:`sdpa_flash_attn_varlen_func` is a drop-in for the upstream
  ``flash_attn_varlen_func`` so upstream prefill works without flash-attn;
* :class:`PixelUMMConditioning` is the cached per-prompt text K/V; and
* :class:`PixelUMMImageGenerator` lazily loads the released checkpoint through
  upstream ``load_released_model`` and implements the evaluator protocol with
  our own batched, autograd-capable looped gen forward.

The upstream repository stays an external runtime dependency
(``pixelumm_code_path``).  Importing this module, manipulating genomes and
running the CPU tests never import it or touch weights.

Config keys read by :class:`PixelUMMImageGenerator` (``getattr`` with defaults):

==============================  ==========================================  =========
key                             meaning                                     default
==============================  ==========================================  =========
``device``                      torch device                                ``cuda``
``transformer_weights``         released checkpoint dir (``S8-F22-R05``)    required
``pixelumm_code_path``          upstream checkout                           ``PixelUMM``
``pixelumm_llm_path``           Qwen3-8B config/tokenizer dir               release.yaml's HF id
``pixelumm_release_config``     upstream ``release.yaml``                   ``<code>/experiments/s8_f22_r07/release.yaml``
``guidance_scale``              CFG scale (``<= 1`` disables CFG)           3.5
``pixelumm_timestep_shift``     flow time shift                             3.0
``pixelumm_cfg_interval``       guidance applies for ``low < t <= high``    (0, 1]
``denoising_steps``             ``K`` = model calls                         25
``height`` / ``width``          pixels, multiples of 16                     256
``dtype``                       parameter / compute dtype                   ``bf16``
``batch_size``                  default rows per call                       all rows
``matmul_precision``            ``torch.set_float32_matmul_precision``      ``highest``
``pixelumm_offload_und``        move und-only weights to CPU after encode   False
``pixelumm_grad_checkpoint``    checkpoint every layer call when grad on    False
``pixelumm_split_cfg``          CFG as two passes (bit-exact vs upstream)   False
``rae_state_dir``               learned-state directory (shared knob)       tempdir
``rae_adapter_*``               LoRA/NoRA spec (below); ``..._nora_method`` 0 rank (off)
                                picks the SVD basis method
``rae_gate_lr``                 learning rate of the loop gates             adapter lr
==============================  ==========================================  =========

Learned state (Lamarckian inner loop).  Two things are trainable, everything
else stays frozen: one scalar *gate* per loop (the damped step becomes
``clamp(gate, 0, 2) / K``, keyed ``step:{call}:loop:{start}:{end}:{extra}`` --
or ``loop:...`` when every call runs the same program -- and registered in an
explicit dict so the gates of *every* call are visible, unlike a module walk
over per-call lists) and optional LoRA/NoRA adapters (``jello/adapters/lora.py``) on
the **gen-expert** linears only.  Adapters never touch the understanding
expert, so the text K/V prefilled once per prompt stays valid for any adapter
state, and ``set_loop_schedule`` never moves the (possibly offloaded) und
weights.  Adapter factors are fp32 masters on a bf16 backbone (an AdamW step of
1e-4 is below a bf16 ulp); the frozen NoRA basis and the residualised base
weight stay in the model dtype.  Adapter tensors are keyed by decoder layer,
so a learned state survives any change of loop topology or ``K``.

NoRA/PiSSA residualise the base weight (``W' = round_bf16(W - scaling * U S Vh)``,
float64, with the exact factors the forward uses), so an adapted generator
reproduces the frozen model only to bf16 rounding -- the same order as the
batch-layout noise above.  Frozen candidates evaluated in a process that has
installed adapters therefore run through the reset (identity) adapters.

The raw prompt goes straight into upstream's ChatML builder (that is what the
model was trained on); ``rae_prompt_template`` is deliberately not consulted.

Numerics: the gen forward is upstream's, op for op (bf16 linears, float32 QK
norm / RoPE, bf16 attention, float32 sampler state, all under bf16 autocast).
With ``pixelumm_split_cfg=True`` the conditional and empty-prompt rows run as two
passes at upstream's GEMM shapes and the generated image is bit-identical to
upstream ``generate_image``; the default stacks both into one batch (faster for
a single row), which only changes cuBLAS tiling -- bf16-rounding noise that the
sampler amplifies to ~30-41 dB PSNR.  The same noise separates different batch
sizes, so pair candidate-vs-baseline comparisons at one batch layout.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import operator
import os
import socket
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from jello.genome.damping import (
    BLOCK as DAMPING_BLOCK,
    DEFAULT_LOOP_DAMPING,
    NONE as DAMPING_NONE,
    legacy_damped_flag,
    normalize_loop_damping,
)

from . import scale_rae as _rae
from jello.adapters import lora as _rae_adapter
from jello.genome.representation import (
    LoopGenome,
    TimeSpecificLoopGenome,
    resample_genome,
    resample_program,
)


DEFAULT_NUM_BLOCKS = 36
DEFAULT_NUM_STEPS = 25
DEFAULT_GUIDANCE_SCALE = 3.5
DEFAULT_TIMESTEP_SHIFT = 3.0
DEFAULT_RESOLUTION = 256
DEFAULT_CODE_PATH = "PixelUMM"
DEFAULT_RELEASE_CONFIG_RELPATH = "experiments/s8_f22_r07/release.yaml"
UPSTREAM_COMMIT = "e19e91aabb99784f7b5524268ed42ec59c1ad660"
HF_REPO_ID = "nvidia/PixelUMM"
HF_REVISION = "b621a91463d8a438f64c5d0116f42fb13cf26ce7"
HF_CHECKPOINT_SUBDIR = "S8-F22-R05"

Genome = LoopGenome | TimeSpecificLoopGenome

#: Re-exported so the damping sweep drives this backend through the same switch
#: as Scale-RAE (the rule is process-wide and read at forward time).
set_loop_step_rule = _rae.set_loop_step_rule
loop_step_rule = _rae.loop_step_rule


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------


def executed_layer_order(genome: LoopGenome, loop_damping: str | None = None) -> tuple[int, ...]:
    """Layer indices in the exact execution order under ``loop_damping``.

    ``block`` damping is *layer-major* (each looped layer repeats its
    traversals before the next layer starts: ``a, a, b, b``); ``segment`` and
    ``none`` repeat the whole segment per traversal (``a, b, a, b``).  Every
    mode issues the same number of layer calls.
    """

    mode = normalize_loop_damping(loop_damping)
    order: list[int] = []
    cursor = 0
    for loop in genome.loops:
        order.extend(range(cursor, loop.start))
        segment = range(loop.start, loop.end + 1)
        if mode == DAMPING_BLOCK and loop.traversals > 1:
            for layer in segment:
                order.extend([layer] * loop.traversals)
        else:
            for _ in range(loop.traversals):
                order.extend(segment)
        cursor = loop.end + 1
    order.extend(range(cursor, genome.num_blocks))
    return tuple(order)


@dataclass(frozen=True)
class PixelUMMLoopSchedule:
    """Compiled PixelUMM schedule: one loop genome per denoising *call*.

    ``num_inference_steps`` is the number of model calls ``K`` (DPM-Solver++
    makes exactly ``K``), so ``step_genomes[c]`` is the program executed by the
    ``c``-th call (``c = 0`` is the highest-noise call) and there is no dead
    trailing entry.
    """

    num_blocks: int
    num_inference_steps: int
    step_genomes: tuple[LoopGenome, ...]
    loop_damping: str = DEFAULT_LOOP_DAMPING
    name: str | None = None
    attributes: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "loop_damping", normalize_loop_damping(self.loop_damping)
        )
        if int(self.num_blocks) < 1:
            raise ValueError("num_blocks must be positive")
        if int(self.num_inference_steps) < 1:
            raise ValueError("num_inference_steps must be positive")
        if len(self.step_genomes) != int(self.num_inference_steps):
            raise ValueError(
                f"expected {self.num_inference_steps} step genomes, "
                f"got {len(self.step_genomes)}"
            )
        for index, genome in enumerate(self.step_genomes):
            if genome.num_blocks != int(self.num_blocks):
                raise ValueError(
                    f"step genome {index} has num_blocks={genome.num_blocks}; "
                    f"expected {self.num_blocks}"
                )

    @property
    def damped(self) -> bool:
        return legacy_damped_flag(self.loop_damping)

    @property
    def identity(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.identity.encode("utf-8")).hexdigest()

    @property
    def num_block_calls_per_step(self) -> tuple[int, ...]:
        return tuple(genome.num_block_calls for genome in self.step_genomes)

    @property
    def total_block_calls(self) -> int:
        return sum(self.num_block_calls_per_step)

    @property
    def is_static(self) -> bool:
        return all(genome == self.step_genomes[0] for genome in self.step_genomes)

    @property
    def schedule(self) -> dict[int, dict[str, Any]]:
        return {
            step: _rae.build_config(genome, loop_damping=self.loop_damping)
            for step, genome in enumerate(self.step_genomes)
        }

    def genome_at(self, step: int) -> LoopGenome:
        if isinstance(step, bool) or not isinstance(step, int):
            raise TypeError("step must be an integer")
        if step < 0 or step >= self.num_inference_steps:
            raise IndexError(
                f"step {step} outside [0, {self.num_inference_steps})"
            )
        return self.step_genomes[step]

    def executed_layer_order(self, step: int) -> tuple[int, ...]:
        return executed_layer_order(self.genome_at(step), self.loop_damping)

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_kind": "pixelumm_loop_schedule",
            "num_blocks": self.num_blocks,
            "num_inference_steps": self.num_inference_steps,
            "loop_damping": self.loop_damping,
            "damped": self.damped,
            "loop_strength": 1.0,
            "name": self.name or "loop_pixelumm",
            "attributes": dict(self.attributes or {}),
            "step_genomes": [genome.to_dict() for genome in self.step_genomes],
            "schedule": {str(step): config for step, config in self.schedule.items()},
        }

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent)


def compile_schedule(
    genome: Genome | Mapping[str, Any],
    num_inference_steps: int,
    *,
    num_blocks: int = DEFAULT_NUM_BLOCKS,
    loop_damping: str | None = None,
    damped: bool | None = None,
    name: str | None = None,
    attributes: Mapping[str, Any] | None = None,
) -> PixelUMMLoopSchedule:
    """Compile a static or call-specific genome for PixelUMM.

    A static :class:`LoopGenome` is replicated over all ``num_inference_steps``
    calls; a :class:`TimeSpecificLoopGenome` must carry exactly one entry per
    denoising call.  ``loop_damping=None`` selects the repository default
    (``"block"``, layer-major).
    """

    steps = int(num_inference_steps)
    if steps < 1:
        raise ValueError("num_inference_steps must be positive")
    parsed = _rae._as_genome(genome)
    expected_blocks = int(num_blocks)
    if isinstance(parsed, TimeSpecificLoopGenome):
        if parsed.num_steps != steps:
            raise ValueError(
                f"time-specific genome has num_steps={parsed.num_steps}, "
                f"expected {steps}"
            )
        selected = parsed.step_genomes
    else:
        selected = (parsed,) * steps
    for item in selected:
        if item.num_blocks != expected_blocks:
            raise ValueError(
                f"PixelUMM genome declares {item.num_blocks} blocks; "
                f"expected {expected_blocks}"
            )
    schedule = PixelUMMLoopSchedule(
        num_blocks=expected_blocks,
        num_inference_steps=steps,
        step_genomes=tuple(selected),
        loop_damping=normalize_loop_damping(loop_damping, damped=damped),
        name=name,
        attributes=attributes,
    )
    if schedule.name is None:
        object.__setattr__(schedule, "name", f"loop_{schedule.fingerprint[:12]}")
    return schedule


# ---------------------------------------------------------------------------
# Damped loop executor (torch-agnostic: ``state`` only needs +, - and scalar *)
# ---------------------------------------------------------------------------


def loop_alpha(traversals: int) -> float | None:
    """Damped step ``coefficient / P(K)`` for a ``K``-traversal loop.

    ``None`` for a single traversal (every damping mode is then the ordinary
    forward pass).  Reads the process-wide rule set by
    :func:`set_loop_step_rule`; the default ``(1.0, "K")`` is the paper's
    ``1 / K``.
    """

    if int(traversals) <= 1:
        return None
    coefficient, normalizer = _rae.loop_step_rule()
    return float(coefficient) / float(
        _rae.LOOP_STEP_NORMALIZERS[normalizer](int(traversals))
    )


def _blend(state: Any, out: Any, alpha: Any) -> Any:
    """``state + alpha * (out - state)``.

    A Python ``alpha`` (every ungated loop) is the plain expression.  A tensor
    ``alpha`` -- a learned gate times ``1/K`` -- keeps its fp32 value: eager
    ``bf16_tensor * fp32_0dim_cuda_tensor`` would first round the scalar to
    bf16 (a 0.4% grid that swallows gate updates of 1e-3), so the residual is
    widened, scaled and rounded to the state dtype once, which is bit-identical
    to the Python-scalar path when the gate is exactly 1.
    """

    delta = out - state
    if isinstance(alpha, (int, float)):
        return state + alpha * delta
    import torch

    wide = torch.promote_types(delta.dtype, alpha.dtype)
    return state + (delta.to(wide) * alpha).to(delta.dtype)


def execute_program(
    state: Any,
    genome: LoopGenome,
    layer_fn: Callable[[int, Any], Any],
    *,
    loop_damping: str | None = None,
    step_index: int = 0,
    observer: Callable[[int, int, int, Any, Any], None] | None = None,
    gate_fn: Callable[[int, Any], Any] | None = None,
) -> Any:
    """Run one denoising call's layer program.

    ``layer_fn(layer_index, state)`` returns the raw layer output
    ``layer(state)`` (residual included).  Damping, exactly as
    :mod:`jello.models.scale_rae`:

    * ``block`` -- layer-major: for each layer of the segment, repeat its
      traversals ``state = state + alpha * (layer(state) - state)``;
    * ``segment`` -- one damped sub-step per whole-segment traversal
      ``state = state + alpha * (segment(state) - state)``;
    * ``none`` -- plain repeats of the whole segment.

    A single-traversal loop is the ordinary forward pass under every mode.
    ``observer(step_index, layer_index, traversal_index, state_in, raw_out)``
    fires for every layer call (``raw_out`` is *before* damping).

    ``gate_fn(step_index, loop)`` (optional) returns the learned, already
    clamped residual-strength scalar of that loop (or ``None`` for an
    ungated one); the damped step becomes ``strength * alpha``, exactly
    ``rae._LoopSegment``'s ``clamp(loop_strength, 0, 2) / K``.  Undamped
    (``none``) loops and single traversals have no step to scale.
    """

    mode = normalize_loop_damping(loop_damping)

    def _call(layer: int, current: Any, traversal: int) -> Any:
        out = layer_fn(layer, current)
        if observer is not None:
            observer(step_index, layer, traversal, current, out)
        return out

    cursor = 0
    for loop in genome.loops:
        for layer in range(cursor, loop.start):
            state = _call(layer, state, 0)
        traversals = loop.traversals
        alpha = None if mode == DAMPING_NONE else loop_alpha(traversals)
        if alpha is not None and gate_fn is not None:
            strength = gate_fn(step_index, loop)
            if strength is not None:
                alpha = alpha * strength
        if alpha is not None and mode == DAMPING_BLOCK:
            for layer in range(loop.start, loop.end + 1):
                for traversal in range(traversals):
                    state = _blend(state, _call(layer, state, traversal), alpha)
        else:
            for traversal in range(traversals):
                next_state = state
                for layer in range(loop.start, loop.end + 1):
                    next_state = _call(layer, next_state, traversal)
                state = next_state if alpha is None else _blend(state, next_state, alpha)
        cursor = loop.end + 1
    for layer in range(cursor, genome.num_blocks):
        state = _call(layer, state, 0)
    return state


# ---------------------------------------------------------------------------
# DPM-Solver++ (2M), identical math to upstream ``sample_flow_dpm`` but
# autograd-capable and driven by an integer call counter.
# ---------------------------------------------------------------------------


def sample_flow_dpm(
    velocity_fn: Callable[[Any, float, int], Any],
    x: Any,
    *,
    num_steps: int,
    shift: float,
    t_start: float = 1.0,
    t_end: float = 0.001,
) -> Any:
    """Flow DPM-Solver++ 2M.  ``velocity_fn(x, t, call_index) -> v``.

    ``call_index`` runs ``0 .. num_steps - 1`` in order; ``num_steps`` steps
    make exactly ``num_steps`` calls.  Unlike upstream there is no
    ``torch.no_grad`` so a reward gradient can flow back through the whole
    trajectory.  The arithmetic (float32 timesteps built on ``x.device``,
    ``t -> t*1000 -> item()/1000`` round trip, expm1/lambda updates) mirrors
    ``modeling/pixelumm/dpm_solver.py`` operation for operation.
    """

    import torch

    if num_steps < 2:
        raise ValueError(f"DPM-Solver++ requires at least two steps, got {num_steps}")
    if t_start <= 0 or t_end <= 0:
        raise ValueError("DPM-Solver time range must be positive")
    if shift <= 0:
        raise ValueError(f"flow_shift must be positive, got {shift}")

    betas = torch.linspace(t_start, t_end, num_steps + 1, device=x.device)
    sigmas = 1.0 - betas
    timesteps = (shift * sigmas / (1 + (shift - 1) * sigmas)).flip(dims=[0])

    def alpha_of(t: Any) -> Any:
        return 1 - t

    def lambda_of(t: Any) -> Any:
        return torch.log(alpha_of(t)) - torch.log(t)

    calls = [0]

    def eps_prediction(state: Any, t: Any) -> Any:
        index = calls[0]
        calls[0] += 1
        t_value = (t * 1000).item() / 1000
        velocity = velocity_fn(state, t_value, index)
        if not isinstance(velocity, torch.Tensor):
            raise TypeError(
                f"PixelUMM flow model must return a Tensor, got {type(velocity).__name__}"
            )
        return (1 - t.to(state)) * velocity + state

    def data_prediction(state: Any, t: Any) -> Any:
        noise = eps_prediction(state, t)
        return (state - t * noise) / alpha_of(t)

    def first_order(state: Any, s: Any, t: Any, model_s: Any) -> Any:
        h = lambda_of(t) - lambda_of(s)
        alpha_t = torch.exp(torch.log(alpha_of(t)))
        phi_1 = torch.expm1(-h)
        return t / s * state - alpha_t * phi_1 * model_s

    def second_order(state: Any, model_prev: list, t_prev: list, t: Any) -> Any:
        model_prev_1, model_prev_0 = model_prev[-2], model_prev[-1]
        t_prev_1, t_prev_0 = t_prev[-2], t_prev[-1]
        lambda_prev_1 = lambda_of(t_prev_1)
        lambda_prev_0 = lambda_of(t_prev_0)
        lambda_t = lambda_of(t)
        alpha_t = torch.exp(torch.log(alpha_of(t)))
        h_0 = lambda_prev_0 - lambda_prev_1
        h = lambda_t - lambda_prev_0
        d1 = (h / h_0) * (model_prev_0 - model_prev_1)
        phi_1 = torch.expm1(-h)
        return (
            (t / t_prev_0) * state
            - (alpha_t * phi_1) * model_prev_0
            - 0.5 * (alpha_t * phi_1) * d1
        )

    t_prev = [timesteps[0]]
    model_prev = [data_prediction(x, timesteps[0])]
    x = first_order(x, t_prev[-1], timesteps[1], model_prev[-1])
    t_prev.append(timesteps[1])
    model_prev.append(data_prediction(x, timesteps[1]))
    for step in range(2, num_steps + 1):
        t = timesteps[step]
        if step == num_steps:
            x = first_order(x, t_prev[-1], t, model_prev[-1])
        else:
            x = second_order(x, model_prev, t_prev, t)
        t_prev[0], t_prev[1] = t_prev[1], t
        model_prev[0] = model_prev[1]
        if step < num_steps:
            model_prev[1] = data_prediction(x, t)
    if calls[0] != num_steps:  # pragma: no cover - structural invariant
        raise RuntimeError(f"DPM-Solver made {calls[0]} calls for {num_steps} steps")
    return x


# Stepwise view of :func:`sample_flow_dpm` for test-time-scaling baselines
# (PSP pruning, Best-of-N) that must stop between calls.  Every expression is
# the one ``sample_flow_dpm`` evaluates, so driving ``flow_dpm_update`` over
# ``range(K)`` reproduces it bit for bit.


def flow_dpm_timesteps(
    num_steps: int,
    shift: float,
    *,
    device: Any = None,
    t_start: float = 1.0,
    t_end: float = 0.001,
) -> Any:
    """The ``K + 1`` float32 noise levels ``sample_flow_dpm`` steps between."""

    import torch

    if num_steps < 2:
        raise ValueError(f"DPM-Solver++ requires at least two steps, got {num_steps}")
    if shift <= 0:
        raise ValueError(f"flow_shift must be positive, got {shift}")
    betas = torch.linspace(t_start, t_end, num_steps + 1, device=device)
    sigmas = 1.0 - betas
    return (shift * sigmas / (1 + (shift - 1) * sigmas)).flip(dims=[0])


def flow_dpm_call_time(t: Any) -> float:
    """The Python float ``sample_flow_dpm`` hands the model for grid point ``t``."""

    return (t * 1000).item() / 1000


def flow_dpm_data_prediction(state: Any, t: Any, velocity: Any) -> Any:
    """``sample_flow_dpm``'s x0 from one velocity call at grid point ``t``."""

    noise = (1 - t.to(state)) * velocity + state
    return (state - t * noise) / (1 - t)


def flow_dpm_update(
    state: Any, step: int, timesteps: Any, model_cur: Any, model_prev: Any = None
) -> Any:
    """Advance ``state`` from ``timesteps[step]`` to ``timesteps[step + 1]``.

    First order on the first and last step, 2M in between (upstream's
    ``lower_order_final``); ``model_prev`` is the previous call's x0.
    """

    import torch

    num_steps = int(timesteps.shape[0]) - 1

    def alpha_of(t: Any) -> Any:
        return 1 - t

    def lambda_of(t: Any) -> Any:
        return torch.log(alpha_of(t)) - torch.log(t)

    s, t = timesteps[step], timesteps[step + 1]
    if step == 0 or step == num_steps - 1:
        h = lambda_of(t) - lambda_of(s)
        alpha_t = torch.exp(torch.log(alpha_of(t)))
        phi_1 = torch.expm1(-h)
        return t / s * state - alpha_t * phi_1 * model_cur
    if model_prev is None:
        raise ValueError("a second-order DPM-Solver++ step needs the previous x0")
    t_prev_1, t_prev_0 = timesteps[step - 1], s
    lambda_prev_1 = lambda_of(t_prev_1)
    lambda_prev_0 = lambda_of(t_prev_0)
    lambda_t = lambda_of(t)
    alpha_t = torch.exp(torch.log(alpha_of(t)))
    h_0 = lambda_prev_0 - lambda_prev_1
    h = lambda_t - lambda_prev_0
    d1 = (h / h_0) * (model_cur - model_prev)
    phi_1 = torch.expm1(-h)
    return (
        (t / t_prev_0) * state
        - (alpha_t * phi_1) * model_cur
        - 0.5 * (alpha_t * phi_1) * d1
    )


# ---------------------------------------------------------------------------
# SDPA stand-in for flash_attn_varlen_func
# ---------------------------------------------------------------------------


def sdpa_flash_attn_varlen_func(
    q: Any,
    k: Any,
    v: Any,
    cu_seqlens_q: Any,
    cu_seqlens_k: Any,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Any = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    **_unused: Any,
) -> Any:
    """``flash_attn_varlen_func`` semantics on top of PyTorch SDPA.

    ``q`` is ``(total_q, Hq, D)``, ``k``/``v`` are ``(total_k, Hkv, D)`` with
    ``Hq`` a multiple of ``Hkv`` (GQA: query head ``h`` reads kv head
    ``h // (Hq // Hkv)``), sequences delimited by the ``cu_seqlens_*`` offsets.
    ``causal=True`` uses flash-attn's bottom-right alignment (query ``i`` sees
    keys ``j <= i + Lk - Lq``); fully masked rows return zeros.  Dropout,
    sliding windows, softcap and ALiBi are not used by PixelUMM and raise.
    """

    import torch
    import torch.nn.functional as F

    del max_seqlen_q, max_seqlen_k, deterministic
    if dropout_p:
        raise NotImplementedError("the SDPA varlen shim does not support dropout")
    if tuple(window_size) != (-1, -1) or softcap or alibi_slopes is not None:
        raise NotImplementedError("the SDPA varlen shim supports plain attention only")
    if return_attn_probs:
        raise NotImplementedError("the SDPA varlen shim cannot return attention probabilities")
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("varlen attention expects (tokens, heads, head_dim) tensors")
    heads, kv_heads = int(q.shape[1]), int(k.shape[1])
    if heads % kv_heads != 0 or v.shape[1] != kv_heads:
        raise ValueError(
            f"GQA requires query heads divisible by kv heads: {heads} vs {kv_heads}"
        )
    n_rep = heads // kv_heads
    cq = [int(value) for value in cu_seqlens_q.detach().cpu().tolist()]
    ck = [int(value) for value in cu_seqlens_k.detach().cpu().tolist()]
    if len(cq) != len(ck):
        raise ValueError("cu_seqlens_q and cu_seqlens_k describe different batch sizes")
    if cq[-1] != q.shape[0] or ck[-1] != k.shape[0] or k.shape[0] != v.shape[0]:
        raise ValueError("cu_seqlens do not match the packed tensors")

    outputs = []
    for index in range(len(cq) - 1):
        q_start, q_end, k_start, k_end = cq[index], cq[index + 1], ck[index], ck[index + 1]
        len_q, len_k = q_end - q_start, k_end - k_start
        if len_q == 0:
            continue
        query = q[q_start:q_end].transpose(0, 1).unsqueeze(0)
        key = k[k_start:k_end].transpose(0, 1).unsqueeze(0)
        value = v[k_start:k_end].transpose(0, 1).unsqueeze(0)
        if n_rep > 1:
            key = key.repeat_interleave(n_rep, dim=1)
            value = value.repeat_interleave(n_rep, dim=1)
        mask = None
        is_causal = False
        dead_rows = 0
        if causal:
            if len_q == len_k:
                is_causal = True
            else:
                mask = torch.ones(len_q, len_k, dtype=torch.bool, device=q.device).tril(
                    diagonal=len_k - len_q
                )
                dead_rows = max(0, len_q - len_k)
                if dead_rows:
                    mask[:dead_rows, 0] = True  # avoid NaN rows; zeroed below
        out = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, is_causal=is_causal, scale=softmax_scale
        )
        if dead_rows:
            out[:, :, :dead_rows] = 0
        outputs.append(out.squeeze(0).transpose(0, 1))
    if not outputs:
        return q.new_zeros((0, heads, q.shape[-1]))
    return torch.cat(outputs, dim=0)


def install_sdpa_flash_shim(*, force: bool = False) -> bool:
    """Install the SDPA shim as upstream's ``flash_attn_varlen_func``.

    Upstream does ``try: from flash_attn import flash_attn_varlen_func`` and
    falls back to ``None``; its inference attention then raises.  Returns
    whether the shim was installed (``False`` when real flash-attn is present
    and ``force`` is not set).  Requires the upstream checkout on ``sys.path``.
    """

    import modeling.pixelumm.qwen3_navit as navit

    if navit.flash_attn_varlen_func is None or force:
        navit.flash_attn_varlen_func = sdpa_flash_attn_varlen_func
        return True
    return False


def attention_backend() -> str:
    """Name of the varlen attention actually bound in upstream (or ``"unloaded"``)."""

    module = sys.modules.get("modeling.pixelumm.qwen3_navit")
    if module is None:
        return "unloaded"
    function = getattr(module, "flash_attn_varlen_func", None)
    if function is None:
        return "none"
    if function is sdpa_flash_attn_varlen_func:
        return "sdpa_varlen_shim"
    return "flash_attn"


def _add_upstream_path(path: str | Path | None) -> None:
    """Make a checked-out PixelUMM source tree importable, if configured."""

    if path is None:
        return
    root = str(Path(path).expanduser().resolve())
    if root not in sys.path:
        sys.path.insert(0, root)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# ---------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------


def seeded_pixel_noise(seed: int, num_tokens: int = 256, patch_dim: int = 768) -> Any:
    """One row's terminal noise, independent of batching.

    A CPU ``Generator`` seeded with ``seed`` drawing ``randn(num_tokens,
    patch_dim)`` in float32 -- bit-identical to upstream
    ``prepare_pixel_noise`` after ``torch.manual_seed(seed)``.
    """

    import torch

    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(
        int(num_tokens), int(patch_dim), generator=generator, dtype=torch.float32
    )


def seeded_pixel_noise_batch(
    seeds: Sequence[int], num_tokens: int = 256, patch_dim: int = 768, *, device: Any = "cpu"
) -> Any:
    import torch

    rows = [seeded_pixel_noise(int(seed), num_tokens, patch_dim) for seed in seeds]
    if not rows:
        return torch.empty(0, int(num_tokens), int(patch_dim), device=device)
    return torch.stack(rows, dim=0).to(device)


# ---------------------------------------------------------------------------
# Conditioning
# ---------------------------------------------------------------------------


class PixelUMMUncond:
    """Shared CFG reference: the empty-prompt ChatML + ``<vision_start>`` KV."""

    def __init__(self, keys: Any, values: Any, rope_start: int) -> None:
        self.keys = keys  # (num_layers, L, Hkv, hd)
        self.values = values
        self.rope_start = int(rope_start)

    @property
    def length(self) -> int:
        return int(self.keys.shape[1])

    def to(self, device: Any) -> "PixelUMMUncond":
        return PixelUMMUncond(
            self.keys.to(device), self.values.to(device), self.rope_start
        )

    def clone(self) -> "PixelUMMUncond":
        return PixelUMMUncond(self.keys.clone(), self.values.clone(), self.rope_start)


class PixelUMMConditioning:
    """Per-prompt text K/V prefix for the gen-token cross attention.

    Row ``i`` holds the post-qk-norm, post-RoPE K and V of every layer for the
    ChatML prompt + ``<vision_start>`` that the und expert prefilled, shaped
    ``(num_layers, L_i, Hkv, head_dim)`` (rows may have different ``L_i``), the
    MRoPE temporal position ``rope_start_i`` of the first noisy patch, and a
    single shared empty-prompt :class:`PixelUMMUncond`.  The object behaves
    like a row-indexable tensor: ``len()``, ``.shape[0]``, ``cond[i]``,
    ``cond[[i, j]]``, ``cond[tensor]``, ``cond[a:b]``, ``.to(device)``,
    ``.clone()`` and ``.cpu()``.  Rows are stored unpadded; the generator pads
    on the fly (:meth:`padded_text_kv`) and masks the padding.
    """

    def __init__(
        self,
        keys: Sequence[Any],
        values: Sequence[Any],
        rope_starts: Sequence[int],
        *,
        uncond: PixelUMMUncond | None = None,
        prompts: Sequence[str] | None = None,
    ) -> None:
        if not (len(keys) == len(values) == len(rope_starts)):
            raise ValueError("keys, values and rope_starts must have one entry per row")
        if prompts is not None and len(prompts) != len(keys):
            raise ValueError("prompts must have one entry per row")
        self.keys = list(keys)
        self.values = list(values)
        self.rope_starts = [int(value) for value in rope_starts]
        self.uncond = uncond
        self.prompts = None if prompts is None else tuple(str(p) for p in prompts)

    def __len__(self) -> int:
        return len(self.keys)

    @property
    def num_layers(self) -> int:
        if not self.keys:
            return 0 if self.uncond is None else int(self.uncond.keys.shape[0])
        return int(self.keys[0].shape[0])

    @property
    def lengths(self) -> list[int]:
        return [int(key.shape[1]) for key in self.keys]

    @property
    def device(self) -> Any:
        if self.keys:
            return self.keys[0].device
        return self.uncond.keys.device if self.uncond is not None else None

    @property
    def shape(self) -> Any:
        import torch

        if not self.keys:
            return torch.Size((0,))
        first = self.keys[0]
        return torch.Size(
            (len(self.keys), int(first.shape[0]), max(self.lengths), *first.shape[2:])
        )

    @property
    def ndim(self) -> int:
        return 5

    def _row_indices(self, index: Any) -> list[int]:
        import torch

        n = len(self)
        if isinstance(index, slice):
            return list(range(*index.indices(n)))
        if torch.is_tensor(index):
            if index.dtype == torch.bool:
                if index.shape != (n,):
                    raise IndexError("boolean mask must have one entry per row")
                return [i for i, flag in enumerate(index.tolist()) if flag]
            raw: Any = index.reshape(-1).tolist()
        elif hasattr(index, "tolist") and not isinstance(index, (int, bool)):
            raw = index.tolist()
            if not isinstance(raw, list):
                raw = [raw]
        elif isinstance(index, (list, tuple)):
            raw = list(index)
        else:
            raw = [index]
        output: list[int] = []
        for value in raw:
            if isinstance(value, bool):
                raise TypeError(f"unsupported conditioning index {value!r}")
            try:
                i = operator.index(value)
            except TypeError as exc:
                raise TypeError(f"unsupported conditioning index {value!r}") from exc
            if i < 0:
                i += n
            if not 0 <= i < n:
                raise IndexError(f"row {value} out of range for {n} conditioning rows")
            output.append(i)
        return output

    def __getitem__(self, index: Any) -> "PixelUMMConditioning":
        rows = self._row_indices(index)
        return PixelUMMConditioning(
            [self.keys[i] for i in rows],
            [self.values[i] for i in rows],
            [self.rope_starts[i] for i in rows],
            uncond=self.uncond,
            prompts=None if self.prompts is None else [self.prompts[i] for i in rows],
        )

    def _map(self, fn: Callable[[Any], Any]) -> "PixelUMMConditioning":
        return PixelUMMConditioning(
            [fn(key) for key in self.keys],
            [fn(value) for value in self.values],
            self.rope_starts,
            uncond=None if self.uncond is None else PixelUMMUncond(
                fn(self.uncond.keys), fn(self.uncond.values), self.uncond.rope_start
            ),
            prompts=self.prompts,
        )

    def to(self, device: Any = None, *args: Any, **kwargs: Any) -> "PixelUMMConditioning":
        return self._map(lambda tensor: tensor.to(device, *args, **kwargs))

    def cpu(self) -> "PixelUMMConditioning":
        return self.to("cpu")

    def clone(self) -> "PixelUMMConditioning":
        return self._map(lambda tensor: tensor.clone())

    def detach(self) -> "PixelUMMConditioning":
        return self._map(lambda tensor: tensor.detach())

    def repeat_interleave(self, repeats: int, dim: int = 0) -> "PixelUMMConditioning":
        if dim != 0:
            raise ValueError("PixelUMMConditioning only repeats rows (dim=0)")
        index = [i for i in range(len(self)) for _ in range(int(repeats))]
        return self[index]

    def padded_text_kv(self, device: Any = None) -> tuple[Any, Any, Any, Any]:
        """``(keys, values, lengths, rope_starts)`` with keys/values
        ``(N, num_layers, Lmax, Hkv, hd)`` zero-padded on the right."""

        import torch

        if not self.keys:
            raise ValueError("cannot pad an empty conditioning")
        lengths = self.lengths
        longest = max(lengths)
        first = self.keys[0]

        def _pad(tensors: Sequence[Any]) -> Any:
            out = first.new_zeros(
                (len(tensors), first.shape[0], longest, *first.shape[2:])
            )
            for row, tensor in enumerate(tensors):
                out[row, :, : tensor.shape[1]] = tensor
            return out

        keys, values = _pad(self.keys), _pad(self.values)
        lens = torch.tensor(lengths, dtype=torch.long)
        ropes = torch.tensor(self.rope_starts, dtype=torch.long)
        if device is not None:
            keys, values = keys.to(device), values.to(device)
            lens, ropes = lens.to(device), ropes.to(device)
        return keys, values, lens, ropes

    def nbytes(self) -> int:
        total = sum(t.numel() * t.element_size() for t in self.keys + self.values)
        if self.uncond is not None:
            total += sum(
                t.numel() * t.element_size()
                for t in (self.uncond.keys, self.uncond.values)
            )
        return int(total)

    def __repr__(self) -> str:
        return (
            f"PixelUMMConditioning(rows={len(self)}, layers={self.num_layers}, "
            f"lengths={self.lengths[:4]}{'...' if len(self) > 4 else ''}, "
            f"uncond={'yes' if self.uncond is not None else 'no'})"
        )


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


def _rotate_half(x: Any) -> Any:
    import torch

    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def is_gen_expert_target(target: str) -> bool:
    """Whether a dotted module path (relative to a decoder layer) is gen-expert.

    ``self_attn.q_proj_moe_gen`` and ``mlp_moe_gen.gate_proj`` are; the
    understanding expert's ``self_attn.q_proj`` / ``mlp.gate_proj`` are not.
    """

    return any(part.endswith("_moe_gen") for part in str(target).split("."))


def _validate_adapter_spec(spec: Any) -> None:
    """Reject adapter specs that would corrupt the cached text K/V or do nothing."""

    if not spec.enabled:
        return
    if spec.adaln_offsets:
        raise ValueError(
            "rae_adapter_adaln_offsets is not supported on PixelUMM: it has no "
            "AdaLN modulation to bias"
        )
    bad = [target for target in spec.targets if not is_gen_expert_target(target)]
    if bad:
        raise ValueError(
            "PixelUMM adapters may only target gen-expert linears, because the "
            "text K/V is prefilled once by the understanding expert and cached "
            f"(for example self_attn.q_proj_moe_gen, mlp_moe_gen.gate_proj); got {bad}"
        )


def loop_gate_key(step: int, loop: Any, *, static: bool) -> str:
    """Key of one loop's gate, identical to ``scale_rae.py``'s ``loop_key``.

    ``static`` schedules (every call runs the same program) share one gate per
    loop (``loop:s:e:r``); time-specific ones carry a gate per call
    (``step:{call}:loop:s:e:r``).
    """

    base = f"loop:{loop.start}:{loop.end}:{loop.extra_repeats}"
    return base if static else f"step:{int(step)}:{base}"


def loop_guidance_active(loop_guidance: Any) -> bool:
    """Whether Loop Guidance adds a plain pass (``None`` and ``g == 1`` do not)."""

    return loop_guidance is not None and float(loop_guidance) != 1.0


def loop_guidance_plain_calls(
    genome: Any, num_steps: int, loop_guidance: Any, *, num_blocks: int = DEFAULT_NUM_BLOCKS
) -> int:
    """Extra block calls one image (one CFG branch) spends on Loop Guidance.

    Every denoiser call whose step program loops runs one additional full
    no-loop forward (``num_blocks`` block calls) when
    :func:`loop_guidance_active`; steps without loops and ``g`` in
    ``{None, 1}`` cost nothing extra.  Add this to the genome's ordinary
    block-call count.  Same convention as Scale-RAE's LG sweep, with K (not
    K-1) denoiser calls; ``num_blocks`` is 36 for PixelUMM, 30 for the RAEv2 DDT.
    """

    if not loop_guidance_active(loop_guidance):
        return 0
    if hasattr(genome, "step_genomes"):
        programs = tuple(genome.step_genomes)[: int(num_steps)]
    else:
        programs = (genome,) * int(num_steps)
    return int(num_blocks) * sum(1 for program in programs if program.loops)


# ---------------------------------------------------------------------------
# Timestep transfer: snap a K-call program onto a K'-call grid by log-SNR
# ---------------------------------------------------------------------------

#: Largest flow noise level used when a log-SNR coordinate is computed.  The
#: sampler's first call is at t = shift*0.999/(1+(shift-1)*0.999) < 1 so the
#: clamp is never active for the grids built by :func:`pixelumm_call_times`; it
#: only guards direct calls with t == 1 (log-SNR = -inf).
LOGSNR_T_CLAMP = 1.0 - 1e-6


def pixelumm_call_times(
    num_steps: int,
    shift: float,
    *,
    t_start: float = 1.0,
    t_end: float = 0.001,
) -> tuple[float, ...]:
    """Flow noise level ``t`` of each of the ``num_steps`` model calls.

    Mirrors :func:`sample_flow_dpm`: ``betas = linspace(t_start, t_end, K + 1)``,
    ``sigma = 1 - beta``, ``t = shift*sigma / (1 + (shift-1)*sigma)`` flipped so
    call 0 is the noisiest.  Only the first ``K`` of the ``K + 1`` grid points
    are model calls (the last one, t = 0, is the final update target).
    Computed in float64; the sampler's float32 differs by ~1e-7, irrelevant for
    nearest-neighbour snapping.
    """

    steps = int(num_steps)
    if steps < 2:
        raise ValueError(f"num_steps must be >= 2, got {num_steps}")
    if shift <= 0:
        raise ValueError(f"shift must be positive, got {shift}")
    grid = []
    for index in range(steps + 1):
        beta = t_start + (t_end - t_start) * index / steps
        sigma = 1.0 - beta
        grid.append(shift * sigma / (1.0 + (shift - 1.0) * sigma))
    grid.reverse()
    return tuple(grid[:steps])


def flow_logsnr(t: float) -> float:
    """``logSNR(t) = 2 log((1 - t) / t)`` for flow noise level ``t``.

    ``alpha = 1 - t`` and ``sigma = t``.  ``t`` is clamped to
    ``[1e-6, LOGSNR_T_CLAMP]`` so the endpoints (t = 1: -inf, t = 0: +inf) stay
    finite and ordered.
    """

    import math

    clamped = min(max(float(t), 1e-6), LOGSNR_T_CLAMP)
    return 2.0 * math.log((1.0 - clamped) / clamped)


def pixelumm_call_logsnr(num_steps: int, shift: float) -> tuple[float, ...]:
    """Log-SNR of every model call of a ``num_steps`` sampler (increasing)."""

    return tuple(flow_logsnr(t) for t in pixelumm_call_times(num_steps, shift))


def logsnr_step_map(
    source_steps: int,
    target_steps: int,
    *,
    source_shift: float,
    target_shift: float | None = None,
) -> tuple[int, ...]:
    """For each target call, the source call nearest in log-SNR (ties -> lower)."""

    target_shift = source_shift if target_shift is None else target_shift
    source = pixelumm_call_logsnr(source_steps, source_shift)
    target = pixelumm_call_logsnr(target_steps, target_shift)
    marker = list(range(source_steps))
    return tuple(int(i) for i in resample_program(marker, source, target))


def snap_genome_by_logsnr(
    genome: TimeSpecificLoopGenome,
    target_steps: int,
    shift: float,
    *,
    target_shift: float | None = None,
) -> TimeSpecificLoopGenome:
    """Project a time-specific genome onto ``target_steps`` calls by log-SNR.

    Same nearest-neighbour rule as :func:`resample_genome` but the coordinate
    is the per-call log-SNR of the actual sampler grid instead of ``i/(K-1)``.
    ``shift`` is the flow shift of the grid the genome was evolved on;
    ``target_shift`` (default: same) the shift of the target sampler.
    Returns ``genome`` itself when the grids are identical.
    """

    if not isinstance(genome, TimeSpecificLoopGenome):
        raise TypeError("genome must be a TimeSpecificLoopGenome")
    mapping = logsnr_step_map(
        genome.num_steps, int(target_steps), source_shift=shift, target_shift=target_shift
    )
    if tuple(mapping) == tuple(range(genome.num_steps)):
        return genome
    return TimeSpecificLoopGenome(
        tuple(genome.step_genomes[j] for j in mapping),
        num_steps=int(target_steps),
        num_blocks=genome.num_blocks,
    )


def snap_learned_state(
    state: Mapping[str, Any] | None, mapping: Sequence[int]
) -> dict[str, Any] | None:
    """Remap per-call gates of a learned state through ``mapping``.

    ``mapping[i]`` is the source call whose program target call ``i`` reuses.
    Every ``step:{j}:loop:...`` gate becomes ``step:{i}:loop:...`` for each
    target ``i`` with ``mapping[i] == j`` (a duplicated source call duplicates
    its gates; a dropped source call drops its gates).  Static ``loop:...``
    gates and every non-gate field (adapter spec, ``adapter_ref``, sha) are
    carried over untouched.  Accepts a ``loop_state()``-style nested mapping
    (``{"gates": {...}, ...}``) or a flat ``{gate key: strength}``.
    """

    if state is None:
        return None
    nested = "gates" in state and isinstance(state["gates"], Mapping)
    gates = dict(state["gates"]) if nested else dict(state)
    by_source: dict[int, list[int]] = {}
    for target, source in enumerate(mapping):
        by_source.setdefault(int(source), []).append(target)
    out: dict[str, Any] = {}
    for key, value in gates.items():
        if key.startswith("step:"):
            _, rest = key.split(":", 1)
            index, tail = rest.split(":", 1)
            for target in by_source.get(int(index), ()):
                out[f"step:{target}:{tail}"] = value
        else:
            out[key] = value
    if not nested:
        return out
    result = {k: v for k, v in state.items() if k != "gates"}
    result["gates"] = out
    return result


def snap_candidate_by_logsnr(
    genome: TimeSpecificLoopGenome,
    state: Mapping[str, Any] | None,
    target_steps: int,
    shift: float,
    *,
    target_shift: float | None = None,
) -> tuple[TimeSpecificLoopGenome, dict[str, Any] | None, tuple[int, ...]]:
    """Genome + learned state snapped by log-SNR; also returns the step map."""

    mapping = logsnr_step_map(
        genome.num_steps, int(target_steps), source_shift=shift, target_shift=target_shift
    )
    return (
        snap_genome_by_logsnr(genome, target_steps, shift, target_shift=target_shift),
        snap_learned_state(state, mapping),
        mapping,
    )


def snap_candidate_by_tau(
    genome: TimeSpecificLoopGenome,
    state: Mapping[str, Any] | None,
    target_steps: int,
) -> tuple[TimeSpecificLoopGenome, dict[str, Any] | None, tuple[int, ...]]:
    """Comparison arm: the repo's ``tau = i/(K-1)`` resample, with gate remap."""

    marker = list(range(genome.num_steps))
    mapping = tuple(
        int(i) for i in resample_program(marker, genome.num_steps, int(target_steps))
    )
    return (
        resample_genome(genome, int(target_steps)),
        snap_learned_state(state, mapping),
        mapping,
    )


class _ChunkContext:
    """Per-chunk constants of a gen forward: text K/V, key mask, RoPE tables.

    Rows ``[0, rows)`` are the conditional rows, rows ``[rows, 2 * rows)`` (when
    CFG is active) the shared-empty-prompt rows.  Everything here is constant
    over the denoising calls and the layers, so it is built once per chunk.
    """

    def __init__(
        self,
        generator: "PixelUMMImageGenerator",
        cond: PixelUMMConditioning,
        *,
        grid_hw: tuple[int, int],
        need_uncond: bool,
        num_tokens: int | None = None,
        position_fn: Callable[[int], Any] | None = None,
        video: bool = False,
    ) -> None:
        import torch

        device = generator.torch_device
        self.generator = generator
        self.rows = len(cond)
        self.grid_h, self.grid_w = int(grid_hw[0]), int(grid_hw[1])
        # Video chunks pass their own token count and MRoPE ids (T/H/W grid,
        # fps-scaled temporal axis) and select the video embedder/head.
        self.video = bool(video)
        self.num_tokens = (
            self.grid_h * self.grid_w if num_tokens is None else int(num_tokens)
        )
        keys, values, lengths, ropes = cond.padded_text_kv(device)
        self.text_k, self.text_v = keys, values  # (R, nL, Lc, Hkv, hd)
        self.cond_lengths = lengths
        longest = int(keys.shape[2])
        self.cond_mask = None
        if int(lengths.min()) != longest:
            valid = torch.arange(longest, device=device)[None, :] < lengths[:, None]
            keep = torch.cat(
                [valid, torch.ones(self.rows, self.num_tokens, dtype=torch.bool, device=device)],
                dim=1,
            )
            self.cond_mask = keep[:, None, None, :]
        rope_rows = [int(value) for value in ropes.tolist()]
        self.uncond = None
        if need_uncond:
            if cond.uncond is None:
                raise ValueError("classifier-free guidance needs the empty-prompt KV")
            self.uncond = cond.uncond.to(device)
            rope_rows = rope_rows + [self.uncond.rope_start] * self.rows
        self.pos_ids = torch.stack(
            [
                (
                    generator.image_position_ids(rope, self.grid_h, self.grid_w, device)
                    if position_fn is None
                    else position_fn(rope).to(device)
                )
                for rope in rope_rows
            ],
            dim=0,
        )  # (B, 3, S)
        self._tables: dict[int, tuple[Any, ...]] = {}

    def tables(self, layer_idx: int, which: str = "both") -> tuple[Any, ...]:
        """RoPE cos/sin tables for the conditional / uncond / all rows."""

        group = self.generator.rope_group(layer_idx)
        cached = self._tables.get(group)
        if cached is None:
            import torch

            attn = self.generator.layers[group].self_attn
            dummy = torch.empty(0, dtype=torch.float32, device=self.pos_ids.device)
            pos = self.pos_ids
            cos_t, sin_t = attn.rotary_emb_t(dummy, pos[:, 0])
            cos_h, sin_h = attn.rotary_emb_hw(dummy, pos[:, 1])
            cos_w, sin_w = attn.rotary_emb_hw(dummy, pos[:, 2])
            cached = tuple(
                t.unsqueeze(2) for t in (cos_t, sin_t, cos_h, sin_h, cos_w, sin_w)
            )  # each (B, S, 1, d)
            self._tables[group] = cached
        if which == "both":
            return cached
        if which == "cond":
            return tuple(t[: self.rows] for t in cached)
        if which == "uncond":
            return tuple(t[self.rows :] for t in cached)
        raise ValueError(f"unknown row group {which!r}")


class PixelUMMImageGenerator:
    """Lazy PixelUMM runtime implementing the loop evaluator protocol."""

    #: Loop Guidance (``loop_guidance`` / ``rae_loop_guidance``) is applied in
    #: :meth:`_gen_prediction`, per CFG branch, before the CFG combine.
    supports_loop_guidance = True
    #: Prompt whose prefill is the shared unconditional CFG branch.
    uncond_prompt = ""

    def __init__(self, config: Any) -> None:
        self.config = config
        self.device = str(getattr(config, "device", "cuda"))
        self.checkpoint_path = getattr(config, "transformer_weights", None)
        self.code_path = str(
            getattr(config, "pixelumm_code_path", None) or DEFAULT_CODE_PATH
        )
        self.llm_path = getattr(config, "pixelumm_llm_path", None)
        self.release_config = str(
            getattr(config, "pixelumm_release_config", None)
            or Path(self.code_path) / DEFAULT_RELEASE_CONFIG_RELPATH
        )
        self.guidance_scale = float(
            getattr(config, "guidance_scale", DEFAULT_GUIDANCE_SCALE)
        )
        self.timestep_shift = float(
            getattr(config, "pixelumm_timestep_shift", DEFAULT_TIMESTEP_SHIFT)
        )
        cfg_interval = getattr(config, "pixelumm_cfg_interval", None) or (0.0, 1.0)
        self.cfg_interval = (float(cfg_interval[0]), float(cfg_interval[1]))
        self.dtype_name = str(getattr(config, "dtype", None) or "bf16")
        self.height = int(getattr(config, "height", None) or DEFAULT_RESOLUTION)
        self.width = int(getattr(config, "width", None) or DEFAULT_RESOLUTION)
        self.offload_und = bool(getattr(config, "pixelumm_offload_und", False))
        self.grad_checkpoint = bool(getattr(config, "pixelumm_grad_checkpoint", False))
        # Run the conditional and empty-prompt CFG rows as two forward passes
        # (upstream's shapes) instead of one stacked batch.  Same math; only
        # GEMM tiling differs, so this is the bit-exact-vs-upstream setting.
        self.split_cfg = bool(getattr(config, "pixelumm_split_cfg", False))
        self.matmul_precision = str(
            getattr(config, "matmul_precision", None) or "highest"
        )
        self.default_batch_size = getattr(config, "batch_size", None)
        self.num_inference_steps = int(
            getattr(config, "denoising_steps", None) or DEFAULT_NUM_STEPS
        )
        # Loop Guidance g (arXiv 2608.29160); ``None``/1 is the ordinary loop
        # path with no extra pass.  Same config knob as Scale-RAE / RAEv2.
        guidance = getattr(config, "rae_loop_guidance", None)
        self.loop_guidance = None if guidance is None else float(guidance)

        self.model: Any | None = None
        self.tokenizer: Any | None = None
        self.new_token_ids: dict[str, int] | None = None
        self.released: Any | None = None
        self.encoder_pipeline: Any | None = None
        self.diffusion_pipeline: Any | None = None
        self.diagnostics_callback: Callable[[int, int, int, Any, Any], None] | None = None
        # Same learned-state directory knob as Scale-RAE (EvaluationConfig has
        # no pixelumm-specific one); the evaluator may overwrite it.
        self.state_dir = getattr(config, "rae_state_dir", None)
        self.adapter_spec = _rae_adapter.AdapterSpec.from_config(config)
        self._validate_adapters(self.adapter_spec)
        self.gate_lr = getattr(config, "rae_gate_lr", None)
        self._adapter_handle: Any | None = None
        # ``rae_fitness_latent_dir``: generate_images appends each chunk's final flow pixels (EAM space).
        self.latent_sink: list[Any] | None = None
        self._adapter_file_cache: dict[str, dict[str, Any]] = {}
        # Every loop gate of the installed schedule, keyed like ``scale_rae.py``
        # (``step:{call}:loop:{s}:{e}:{extra}`` or ``loop:...`` when static).
        self._gates: dict[str, Any] = {}
        self._gates_static = True
        self._schedule: PixelUMMLoopSchedule | None = None
        self._trainable = False
        self._learned_state: Mapping[str, Any] | None = None
        self._prefill_cache: dict[str, tuple[Any, Any, int]] = {}
        self._uncond: PixelUMMUncond | None = None
        self._und_offloaded = False
        self._rope_groups: list[int] | None = None
        self._rope_cache: dict[tuple[int, int, int], Any] = {}
        self._identity_schedules: dict[int, PixelUMMLoopSchedule] = {}
        self._video_uncond: dict[str, PixelUMMUncond] = {}
        self._video_rope_cache: dict[tuple[Any, ...], Any] = {}

    # -- lifecycle ---------------------------------------------------------

    @property
    def actual_denoising_calls(self) -> int:
        """DPM-Solver++ makes exactly ``K`` model calls for ``K`` steps."""

        return int(self.num_inference_steps)

    @property
    def torch_device(self) -> Any:
        """Device of the gen-expert weights (never offloaded)."""

        import torch

        if self.model is None:
            return torch.device(self.device)
        return self._gen_device()

    def _gen_device(self) -> Any:
        return self.model.pixel_patch_embed_mot_gen.proj.weight.device

    @property
    def layers(self) -> Any:
        return self.model.language_model.model.layers

    @property
    def compute_dtype(self) -> Any:
        import torch

        if self.model is None:
            return torch.bfloat16
        return self.model.pixel_patch_embed_mot_gen.proj.weight.dtype

    def _load_model(self) -> Any:
        if self.model is not None:
            return self.model
        import torch

        if not self.checkpoint_path:
            raise ValueError(
                "PixelUMM needs evaluation.transformer_weights (the released "
                "checkpoint directory, e.g. .../PixelUMM/S8-F22-R05)"
            )
        torch.set_float32_matmul_precision(self.matmul_precision)
        _add_upstream_path(self.code_path)
        try:
            install_sdpa_flash_shim()
            from train.release_checkpoint import load_released_model
        except ImportError as exc:
            raise ImportError(
                "PixelUMM upstream runtime is unavailable. Check out the "
                f"upstream repository (commit {UPSTREAM_COMMIT[:7]}) and set "
                "evaluation.pixelumm_code_path to it; the environment also "
                "needs einops and imageio-ffmpeg."
            ) from exc
        # Upstream's single-process loader opens a gloo process group on a
        # fixed MASTER_PORT; several GPU workers on one host would collide.
        if "MASTER_PORT" not in os.environ:
            os.environ["MASTER_PORT"] = str(_free_port())
        released = load_released_model(
            self.checkpoint_path,
            config_path=self.release_config,
            device=self.device,
            dtype=self.dtype_name,
            llm_path=None if self.llm_path is None else str(self.llm_path),
        )
        self.released = released
        self.model = released.model
        self.tokenizer = released.tokenizer
        self.new_token_ids = dict(released.new_token_ids)
        self.model.eval()
        self.model.requires_grad_(False)
        return self.model

    def create_encoder_pipeline(self) -> None:
        """Compatibility no-op: prompts are encoded inside ``encode_prompts``."""

        self.encoder_pipeline = None

    def free_encoder_pipeline(self) -> None:
        self.encoder_pipeline = None

    def create_diffusion_pipeline(self) -> Any:
        model = self._load_model()
        self.diffusion_pipeline = SimpleNamespace(transformer=model)
        return self.diffusion_pipeline

    def set_loop_schedule(
        self,
        schedule: PixelUMMLoopSchedule,
        *,
        trainable: bool = False,
        learned_state: Mapping[str, Any] | None = None,
    ) -> None:
        """Install ``schedule`` plus a candidate's learned gates/adapters.

        ``learned_state=None`` resets the adapters to their function-preserving
        initial values and every gate to 1; a state tree (``loop_state()``
        output, or a flat ``{gate key: strength}`` mapping) loads its gates and
        adapter tensors.  ``trainable`` makes exactly the gates and adapter
        factors require grad; the 8B checkpoint always stays frozen.  The
        understanding expert is never touched here (it may be offloaded).
        """

        if not isinstance(schedule, PixelUMMLoopSchedule):
            raise TypeError(
                f"expected PixelUMMLoopSchedule, got {type(schedule).__name__}"
            )
        self.create_diffusion_pipeline()
        if schedule.num_blocks != len(self.layers):
            raise ValueError(
                f"PixelUMM exposes {len(self.layers)} layers; "
                f"schedule expects {schedule.num_blocks}"
            )
        # The checkpoint stays frozen; only gates and adapters ever train.  This
        # also freezes any installed adapter wrapper (they live inside the
        # model), which ``set_trainable`` below undoes for the adapters.
        self.model.requires_grad_(False)
        gates, adapter_path, adapter_sha = _rae_adapter.split_state(learned_state)
        handle = self._ensure_adapters()
        if handle.spec.enabled:
            if adapter_path:
                self._check_state_spec(learned_state)
                handle.load_tensors(
                    self._adapter_tensors(adapter_path, adapter_sha), strict=True
                )
            else:
                handle.reset()
            handle.set_trainable(bool(trainable))
            handle.set_enabled(True)
        self._install_gates(schedule, gates, trainable=bool(trainable))
        self._schedule = schedule
        self._trainable = bool(trainable)
        self._learned_state = learned_state
        self.num_inference_steps = schedule.num_inference_steps

    def _install_gates(
        self,
        schedule: PixelUMMLoopSchedule,
        learned: Mapping[str, float],
        *,
        trainable: bool,
    ) -> None:
        """Register one gate parameter per (call, loop) of ``schedule``.

        The registry is a plain dict on the generator, not something found by
        walking modules, so the gates of *every* call are visible to the
        optimiser and to ``loop_state`` (``scale_rae.py`` keeps its per-call module
        lists in a tuple, so a module walk only sees the attached call's).  A
        learned ``step:{call}:loop:...`` entry wins over a ``loop:...`` one;
        absent entries start at 1, the paper's ``1 / K``.
        """

        import torch

        static = schedule.is_static
        device = self._gen_device()
        registry: dict[str, Any] = {}
        for step, genome in enumerate(schedule.step_genomes):
            for loop in genome.loops:
                key = loop_gate_key(step, loop, static=static)
                if key in registry:
                    continue
                plain = loop_gate_key(step, loop, static=True)
                value = float(learned.get(key, learned.get(plain, 1.0)))
                registry[key] = torch.nn.Parameter(
                    torch.tensor(value, dtype=torch.float32, device=device),
                    requires_grad=trainable,
                )
            if static:
                break
        self._gates = registry
        self._gates_static = static

    def _gate_strength(self, step: int, loop: Any) -> Any:
        """Clamped strength of one loop's gate for ``execute_program`` (or ``None``)."""

        if not self._gates:
            return None
        gate = self._gates.get(loop_gate_key(step, loop, static=self._gates_static))
        if gate is None:
            return None
        return gate.clamp(0.0, 2.0)

    # -- adapters ---------------------------------------------------------------

    def _ensure_adapters(self) -> Any:
        """Install the configured gen-expert adapters once per process."""

        if self._adapter_handle is not None:
            return self._adapter_handle
        spec = self.adapter_spec
        if not spec.enabled:
            self._adapter_handle = _rae_adapter.AdapterHandle(spec=spec)
            return self._adapter_handle
        import torch

        self._load_model()
        self._adapter_handle = _rae_adapter.install_block_adapters(
            list(self.layers),
            spec,
            basis_dir=self.resolved_state_dir() / "nora_basis",
            param_dtype=torch.float32,
        )
        return self._adapter_handle

    def _check_state_spec(self, state: Mapping[str, Any] | None) -> None:
        """Refuse a learned state trained under different adapters.

        Shapes would often still load (same rank) while meaning something else:
        an inherited inner factor is only valid in the basis, scaling and
        targets it was trained with.
        """

        recorded = state.get("adapter") if isinstance(state, Mapping) else None
        if not recorded:
            return
        try:
            theirs = _rae_adapter.AdapterSpec(**dict(recorded))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"learned state carries an unreadable adapter spec: {recorded!r}") from exc
        ours = self.adapter_spec

        def identity(spec: Any) -> tuple[Any, ...]:
            return (
                spec.rank,
                spec.scaling,
                tuple(spec.targets),
                spec.lora_init,
                spec.nora_rank,
                spec.nora_method,
            )

        if identity(theirs) != identity(ours):
            raise ValueError(
                "learned state was trained with adapters "
                f"{theirs.to_dict()}, but this generator is configured with {ours.to_dict()}"
            )

    def _adapter_tensors(self, path: str, expected_sha: str | None) -> dict[str, Any]:
        cached = self._adapter_file_cache.get(path)
        if cached is None:
            cached = _rae_adapter.load_state_file(path)
            if expected_sha:
                actual = _rae_adapter._tensor_digest(cached)
                if actual != expected_sha:
                    raise ValueError(
                        f"adapter state {path} has digest {actual[:12]}; "
                        f"the search recorded {expected_sha[:12]}"
                    )
            if len(self._adapter_file_cache) >= 32:
                self._adapter_file_cache.pop(next(iter(self._adapter_file_cache)))
            self._adapter_file_cache[path] = cached
        return cached

    # -- und expert offload -------------------------------------------------

    def _und_modules(self) -> list[Any]:
        lm = self.model.language_model
        modules: list[Any] = [lm.model.embed_tokens, lm.model.norm]
        if getattr(lm, "lm_head", None) is not None:
            modules.append(lm.lm_head)
        if getattr(self.model, "pixel_patch_embed", None) is not None:
            modules.append(self.model.pixel_patch_embed)
        for layer in lm.model.layers:
            attn = layer.self_attn
            for name in (
                "q_proj", "k_proj", "v_proj", "o_proj",
                "q_norm_t", "q_norm_hw", "k_norm_t", "k_norm_hw",
            ):
                module = getattr(attn, name, None)
                if module is not None:
                    modules.append(module)
            modules.extend(
                [layer.mlp, layer.input_layernorm, layer.post_attention_layernorm]
            )
        return modules

    def _offload_und_weights(self) -> None:
        import torch

        if self._und_offloaded:
            return
        for module in self._und_modules():
            module.to("cpu")
        self._und_offloaded = True
        if str(self.device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _restore_und_weights(self) -> None:
        if not self._und_offloaded:
            return
        device = self._gen_device()
        for module in self._und_modules():
            module.to(device)
        self._und_offloaded = False

    # -- numerics context ----------------------------------------------------

    @contextmanager
    def _autocast(self):
        import torch

        device_type = torch.device(self.device).type
        with torch.autocast(
            device_type=device_type,
            dtype=torch.bfloat16,
            enabled=(device_type == "cuda"),
        ):
            yield

    # -- prompt prefill ------------------------------------------------------

    def _prefill_prompt(self, prompt: str) -> tuple[Any, Any, int]:
        """Prefill one prompt exactly as upstream ``_generate_t2i_one`` does.

        Returns CPU ``(keys, values, rope_start)`` with keys/values
        ``(num_layers, L, Hkv, hd)``.
        """

        import torch
        from modeling.pixelumm.qwen3_navit import NaiveCache

        model = self.model
        device = torch.device(self.device)
        cache = NaiveCache(int(model.config.llm_config.num_hidden_layers))
        kv_lens, ropes = [0], [0]
        with torch.no_grad():
            text_input, kv_lens, ropes = model.prepare_text_to_visual_chatml_prompts(
                curr_kvlens=kv_lens,
                curr_rope=ropes,
                prompts=[prompt],
                tokenizer=self.tokenizer,
                new_token_ids=self.new_token_ids,
            )
            text_input = {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in text_input.items()
            }
            with self._autocast():
                cache = model.forward_cache_update_text(cache, **text_input)
            start_input, kv_lens, ropes = model.prepare_visual_delimiter_tokens(
                kv_lens, ropes, self.new_token_ids, delimiter="start"
            )
            start_input = {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in start_input.items()
            }
            with self._autocast():
                cache = model.forward_cache_update_text(cache, **start_input)
        layers = len(cache.key_cache)
        keys = torch.stack([cache.key_cache[i] for i in range(layers)], dim=0)
        values = torch.stack([cache.value_cache[i] for i in range(layers)], dim=0)
        if int(keys.shape[1]) != int(kv_lens[0]):
            raise RuntimeError(
                f"prefilled KV has {keys.shape[1]} tokens, expected {kv_lens[0]}"
            )
        return keys.detach().cpu(), values.detach().cpu(), int(ropes[0])

    def clear_prompt_cache(self) -> None:
        """Release retained text K/V after a streaming batch is consumed.

        Returned conditioning objects stay valid.  Keep the shared empty-prompt
        cache so a large benchmark only prefills it once.
        """

        self._prefill_cache.clear()

    def encode_prompts(
        self, prompts: Sequence[str], *, batch_size: int | None = None
    ) -> Mapping[str, Any]:
        del batch_size
        self._load_model()
        normalized = tuple(str(prompt) for prompt in prompts)
        pending = [
            prompt
            for prompt in dict.fromkeys(normalized)
            if prompt not in self._prefill_cache
        ]
        if pending or self._uncond is None:
            self._restore_und_weights()
            for prompt in pending:
                self._prefill_cache[prompt] = self._prefill_prompt(prompt)
            if self._uncond is None:
                keys, values, rope = self._prefill_prompt(self.uncond_prompt)
                self._uncond = PixelUMMUncond(keys, values, rope)
            if self.offload_und:
                self._offload_und_weights()
        conditioning = PixelUMMConditioning(
            [self._prefill_cache[p][0] for p in normalized],
            [self._prefill_cache[p][1] for p in normalized],
            [self._prefill_cache[p][2] for p in normalized],
            uncond=self._uncond,
            prompts=normalized,
        )
        return {
            "prompts": normalized,
            "conditionings": conditioning,
            "prompt_conditioning": conditioning,
            "conditioning": conditioning,
        }

    @staticmethod
    def _conditioning_from_embeddings(
        embeddings: Mapping[str, Any], prompt_count: int
    ) -> PixelUMMConditioning | None:
        value = None
        for key in ("conditionings", "prompt_conditioning", "conditioning"):
            candidate = embeddings.get(key)
            if candidate is not None:
                value = candidate
                break
        if value is None or not isinstance(value, PixelUMMConditioning):
            return None
        if len(value) != int(prompt_count):
            raise ValueError(
                "cached PixelUMM prompt conditioning must have one row per "
                f"prompt (expected {prompt_count}, got {len(value)})"
            )
        return value

    # -- gen forward -----------------------------------------------------------

    def rope_group(self, layer_idx: int) -> int:
        """Index of the first layer whose rotary buffers equal this layer's."""

        import torch

        if self._rope_groups is None:
            groups: list[int] = []
            reps: list[int] = []
            for index, layer in enumerate(self.layers):
                attn = layer.self_attn
                match = None
                for rep in reps:
                    other = self.layers[rep].self_attn
                    if torch.equal(
                        attn.rotary_emb_t.inv_freq, other.rotary_emb_t.inv_freq
                    ) and torch.equal(
                        attn.rotary_emb_hw.inv_freq, other.rotary_emb_hw.inv_freq
                    ):
                        match = rep
                        break
                if match is None:
                    reps.append(index)
                    match = index
                groups.append(match)
            self._rope_groups = groups
        return self._rope_groups[layer_idx]

    def image_position_ids(self, rope_start: int, h: int, w: int, device: Any) -> Any:
        """MRoPE ids of the noisy patches, via upstream ``_image_mrope_position_ids``."""

        key = (int(rope_start), int(h), int(w))
        cached = self._rope_cache.get(key)
        if cached is None:
            ids, _ = self.model._image_mrope_position_ids(
                int(rope_start), int(h), int(w), device=None,
                include_start=False, include_end=False,
            )
            cached = ids.cpu()
            self._rope_cache[key] = cached
        return cached.to(device)

    @staticmethod
    def _apply_mrope(x: Any, tables: tuple[Any, ...]) -> Any:
        """Batched T/H/W MRoPE on ``x: (B, S, H, hd)`` float32.

        Equivalent to upstream ``_apply_sensenova_mrope`` row by row: the head
        dim splits ``[t: hd/2 | h: hd/4 | w: hd/4]`` and each part is rotated
        with its own axis position.
        """

        import torch

        cos_t, sin_t, cos_h, sin_h, cos_w, sin_w = tables
        part_t, part_hw = x.chunk(2, dim=-1)
        part_h, part_w = part_hw.chunk(2, dim=-1)
        out_t = (part_t * cos_t) + (_rotate_half(part_t) * sin_t)
        out_h = (part_h * cos_h) + (_rotate_half(part_h) * sin_h)
        out_w = (part_w * cos_w) + (_rotate_half(part_w) * sin_w)
        return torch.cat([out_t, out_h, out_w], dim=-1)

    def _attend(
        self, layer_idx: int, q: Any, k: Any, v: Any, ctx: _ChunkContext, which: str
    ) -> Any:
        """Bidirectional attention of gen tokens over [cached text K/V | gen K/V].

        ``which`` selects the row group in ``q``/``k``/``v``: ``"cond"`` (the
        conditional rows), ``"uncond"`` (the shared empty-prompt rows) or
        ``"both"`` (conditional rows first, then uncond rows).  Conditional rows
        of different prompt length are right-padded and masked.
        """

        import torch
        import torch.nn.functional as F

        n_rep = self._kv_groups(layer_idx)
        rows = ctx.rows

        def _sdpa(query: Any, key: Any, value: Any, mask: Any) -> Any:
            if n_rep > 1:
                key = key.repeat_interleave(n_rep, dim=2)
                value = value.repeat_interleave(n_rep, dim=2)
            out = F.scaled_dot_product_attention(
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                attn_mask=mask,
            )
            return out.transpose(1, 2).reshape(query.shape[0], query.shape[1], -1)

        def _cond(query: Any, key: Any, value: Any) -> Any:
            # Key order matches upstream: cached text first, then the gen tokens.
            key_c = torch.cat([ctx.text_k[:, layer_idx], key], dim=1)
            value_c = torch.cat([ctx.text_v[:, layer_idx], value], dim=1)
            return _sdpa(query, key_c, value_c, ctx.cond_mask)

        def _uncond(query: Any, key: Any, value: Any) -> Any:
            unc = ctx.uncond
            if unc is None:
                raise RuntimeError("uncond rows requested but no empty-prompt KV was built")
            key_u = torch.cat([unc.keys[layer_idx].expand(rows, -1, -1, -1), key], dim=1)
            value_u = torch.cat([unc.values[layer_idx].expand(rows, -1, -1, -1), value], dim=1)
            return _sdpa(query, key_u, value_u, None)

        if which == "cond":
            return _cond(q, k, v)
        if which == "uncond":
            return _uncond(q, k, v)
        if which != "both":
            raise ValueError(f"unknown row group {which!r}")
        return torch.cat(
            [_cond(q[:rows], k[:rows], v[:rows]), _uncond(q[rows:], k[rows:], v[rows:])],
            dim=0,
        )

    def _gen_layer(
        self, layer_idx: int, hidden: Any, ctx: _ChunkContext, which: str = "both"
    ) -> Any:
        """One ``Qwen3MoTDecoderLayer.forward_inference(mode='gen')`` on gen tokens only.

        Same operations and dtypes as upstream: bf16 linears, float32 QK-norm
        and RoPE, bf16 attention, residual stream in the model dtype.  All
        submodules (including any LoRA wrappers installed on the ``*_moe_gen``
        linears) are the upstream ones.
        """

        layer = self.layers[layer_idx]
        attn = layer.self_attn
        dtype = self.compute_dtype
        batch, tokens, _ = hidden.shape

        normalized = layer.input_layernorm_moe_gen(hidden)
        query = attn.q_proj_moe_gen(normalized).view(
            batch, tokens, attn.num_heads, attn.head_dim
        ).float()
        key = attn.k_proj_moe_gen(normalized).view(
            batch, tokens, attn.num_key_value_heads, attn.head_dim
        ).float()
        value = attn.v_proj_moe_gen(normalized).view(
            batch, tokens, attn.num_key_value_heads, attn.head_dim
        )
        query, key = attn._apply_sensenova_qk_norm(
            query,
            key,
            attn.q_norm_t_moe_gen,
            attn.q_norm_hw_moe_gen,
            attn.k_norm_t_moe_gen,
            attn.k_norm_hw_moe_gen,
        )
        tables = ctx.tables(layer_idx, which)
        query = self._apply_mrope(query, tables).to(dtype)
        key = self._apply_mrope(key, tables).to(dtype)
        value = value.to(dtype)

        attended = self._attend(layer_idx, query, key, value, ctx, which)
        hidden = hidden + attn.o_proj_moe_gen(attended)
        mlp_out = layer.mlp_moe_gen(
            layer.post_attention_layernorm_moe_gen(hidden).to(dtype)
        )
        return hidden + mlp_out

    def _layer_call(
        self, layer_idx: int, hidden: Any, ctx: _ChunkContext, which: str = "both"
    ) -> Any:
        import torch

        if self.grad_checkpoint and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint

            return checkpoint(
                self._gen_layer, layer_idx, hidden, ctx, which, use_reentrant=False
            )
        return self._gen_layer(layer_idx, hidden, ctx, which)

    def _active_schedule(self) -> PixelUMMLoopSchedule:
        """The installed schedule, else a cached identity (no-loop) schedule."""

        if self._schedule is not None:
            return self._schedule
        steps = int(self.num_inference_steps)
        cached = self._identity_schedules.get(steps)
        if cached is None:
            cached = compile_schedule(
                LoopGenome(num_blocks=len(self.layers)),
                steps,
                num_blocks=len(self.layers),
                name="identity",
            )
            self._identity_schedules[steps] = cached
        return cached

    def _velocity(self, x: Any, t_value: float, call_index: int, ctx: _ChunkContext) -> Any:
        predicted, use_cfg, rows = self._gen_prediction(x, t_value, call_index, ctx)
        scale = max(t_value, float(self.model.config.x_pred_t_min))
        if not use_cfg:
            return (x.float() - predicted) / scale
        v_cond = (x.float() - predicted[:rows]) / scale
        v_uncond = (x.float() - predicted[rows:]) / scale
        return v_uncond + self.guidance_scale * (v_cond - v_uncond)

    def _x_prediction(
        self,
        x: Any,
        t_value: float,
        call_index: int,
        ctx: _ChunkContext,
        genome: LoopGenome | None = None,
    ) -> Any:
        """CFG-combined clean pixels, without the ``x_pred_t_min`` velocity clamp.

        ``_velocity`` divides by ``max(t, x_pred_t_min)``, so ``x - t * v`` is
        not the model's x-prediction near ``t -> 0``; transition samplers that
        need a clean denoiser at arbitrary ``t`` use this instead.
        """

        predicted, use_cfg, rows = self._gen_prediction(x, t_value, call_index, ctx, genome)
        if not use_cfg:
            return predicted
        uncond = predicted[rows:]
        return uncond + self.guidance_scale * (predicted[:rows] - uncond)

    def _gen_prediction(
        self,
        x: Any,
        t_value: float,
        call_index: int,
        ctx: _ChunkContext,
        genome: LoopGenome | None = None,
    ) -> tuple[Any, bool, int]:
        """Float32 pixel-head outputs (cond rows, then uncond rows under CFG).

        ``genome`` overrides the installed schedule's program for this call
        (EAM's no-loop reference forward).

        With ``loop_guidance`` g active (not ``None``/1) and a looping call,
        every row (each CFG branch separately, before the CFG combine) is
        ``x_plain + g * (x_loop - x_plain)``, where ``x_plain`` is one full
        no-loop forward (36 extra layer calls per branch).  The velocity is
        affine in the x-prediction, so this is LG's ``v_base + g * (v_loop -
        v_base)`` (arXiv 2608.29160 Alg. 4).  Installed adapters stay active in
        both passes, as in Scale-RAE's ``_dispatch``; the plain pass has no
        loops, hence no gates, and is not reported to the diagnostics callback.
        """

        import torch

        schedule = self._active_schedule()
        if genome is None:
            genome = schedule.genome_at(call_index)
        rows = x.shape[0]
        low, high = self.cfg_interval
        use_cfg = self.guidance_scale > 1.0 and low < t_value <= high
        callback = self.diagnostics_callback
        observer = None
        if callback is not None:
            def observer(step: int, layer: int, traversal: int, state_in: Any, state_out: Any) -> None:
                callback(step, layer, traversal, state_in[:rows], state_out[:rows])

        def run(state: Any, which: str, watch: Any, program: LoopGenome = genome) -> Any:
            state = execute_program(
                state,
                program,
                lambda layer_idx, current: self._layer_call(layer_idx, current, ctx, which),
                loop_damping=schedule.loop_damping,
                step_index=call_index,
                observer=watch,
                gate_fn=self._gate_strength if self._gates else None,
            )
            return self._predict_pixels(state, ctx)

        with self._autocast():
            embedded = self._embed_tokens(x, t_value, ctx)
            if not use_cfg:
                predicted = run(embedded, "cond", observer)
            elif self.split_cfg:
                # Two passes at the row shapes upstream uses (its CFG reference
                # is a separate forward): identical GEMM shapes, so identical
                # bits at one row per call.
                predicted = torch.cat(
                    [run(embedded, "cond", observer), run(embedded, "uncond", None)], dim=0
                )
            else:
                predicted = run(torch.cat([embedded, embedded], dim=0), "both", observer)
            guidance = self.loop_guidance
            if loop_guidance_active(guidance) and genome.loops:
                plain = LoopGenome(num_blocks=genome.num_blocks)
                if not use_cfg:
                    base = run(embedded, "cond", None, plain)
                elif self.split_cfg:
                    base = torch.cat(
                        [run(embedded, "cond", None, plain), run(embedded, "uncond", None, plain)],
                        dim=0,
                    )
                else:
                    base = run(torch.cat([embedded, embedded], dim=0), "both", None, plain)
                base = base.float()
                return base + float(guidance) * (predicted.float() - base), use_cfg, rows
        return predicted.float(), use_cfg, rows

    def _embed_tokens(self, x: Any, t_value: float, ctx: Any) -> Any:
        """Gen-token embeddings of the noisy pixels ``x`` (one CFG branch's rows)."""

        del t_value  # PixelUMM has no timestep embedding
        model = self.model
        video = bool(getattr(ctx, "video", False))
        embed = model.pixel_video_patch_embed_mot_gen if video else model.pixel_patch_embed_mot_gen
        return embed(x).to(self.compute_dtype)

    def _predict_pixels(self, state: Any, ctx: Any) -> Any:
        """Pixel-head output of the final gen-token hidden ``state``."""

        model = self.model
        video = bool(getattr(ctx, "video", False))
        head = model.video_unpatchify_head if video else model.unpatchify_head
        return head(model.language_model.model.norm_moe_gen(state))

    def _validate_adapters(self, spec: Any) -> None:
        _validate_adapter_spec(spec)

    def _denoise(self, cond: PixelUMMConditioning, noise: Any, grid_hw: tuple[int, int]) -> Any:
        schedule = self._active_schedule()
        steps = int(self.num_inference_steps)
        if schedule.num_inference_steps != steps:
            raise ValueError(
                f"installed schedule has {schedule.num_inference_steps} calls but "
                f"num_inference_steps={steps}"
            )
        ctx = _ChunkContext(
            self,
            cond,
            grid_hw=grid_hw,
            need_uncond=self.guidance_scale > 1.0,
        )
        return sample_flow_dpm(
            lambda state, t_value, call_index: self._velocity(state, t_value, call_index, ctx),
            noise,
            num_steps=steps,
            shift=self.timestep_shift,
        )

    def _grid(self, height: int | None, width: int | None) -> tuple[int, int]:
        patch = int(self.model.config.patch_size)
        h_px = int(height if height else self.height)
        w_px = int(width if width else self.width)
        if h_px % patch or w_px % patch or h_px <= 0 or w_px <= 0:
            raise ValueError(f"image size {(h_px, w_px)} must be a positive multiple of {patch}")
        return h_px // patch, w_px // patch

    def _initial_noise(self, seeds: Sequence[int], grid_hw: tuple[int, int], device: Any) -> Any:
        """Terminal noise ``(B, tokens, patch_dim)``, one independent draw per seed."""

        return seeded_pixel_noise_batch(
            [int(seed) for seed in seeds], grid_hw[0] * grid_hw[1], self._patch_dim(), device=device
        )

    def _kv_groups(self, layer_idx: int) -> int:
        """Query heads per K/V head of decoder layer ``layer_idx`` (GQA repeat)."""

        attn = self.layers[layer_idx].self_attn
        return attn.num_heads // attn.num_key_value_heads

    def _patch_dim(self) -> int:
        patch = int(self.model.config.patch_size)
        return patch * patch * 3

    def _unit_image(self, pixels: Any, grid_hw: tuple[int, int]) -> Any:
        """``(B, tokens, patch_dim)`` flow pixels -> ``(B, 3, H, W)`` in ``[0, 1]``."""

        patch = int(self.model.config.patch_size)
        h, w = grid_hw
        batch = pixels.shape[0]
        image = pixels.reshape(batch, h, w, patch, patch, 3)
        image = image.permute(0, 1, 3, 2, 4, 5).reshape(batch, h * patch, w * patch, 3)
        image = (image.clamp(-1, 1) + 1) / 2
        return image.permute(0, 3, 1, 2)

    def generate_image_tensor_batch(self, conditionings: Any, seeds: Sequence[int]) -> Any:
        """Differentiable ``(B, 3, H, W)`` images in ``[0, 1]`` from cached conditioning.

        No ``torch.no_grad`` inside: under ``torch.enable_grad`` with trainable
        parameters (or inputs) the whole looped trajectory is on the autograd
        tape; ``pixelumm_grad_checkpoint`` recomputes each layer call in
        backward to bound memory.
        """

        import torch

        self.create_diffusion_pipeline()
        if not isinstance(conditionings, PixelUMMConditioning):
            raise TypeError("conditionings must be a PixelUMMConditioning")
        if len(conditionings) != len(seeds):
            raise ValueError("one seed is required per conditioning row")
        grid = self._grid(None, None)
        cond = conditionings.to(self.torch_device)
        noise = self._initial_noise(seeds, grid, self.torch_device)
        pixels = self._denoise(cond, noise, grid)
        image = self._unit_image(pixels, grid)
        if not torch.isfinite(image).all():
            raise RuntimeError("PixelUMM generated a non-finite differentiable image")
        return image

    def generate_images(
        self,
        embeddings: Mapping[str, Any],
        *,
        images_per_prompt: int = 1,
        height: int | None = None,
        width: int | None = None,
        batch_images_per_prompt: bool = True,
        max_rows_per_call: int | None = None,
        row_seeds: Sequence[int] | None = None,
    ) -> list[list[Any]]:
        import torch
        from PIL import Image

        self.create_diffusion_pipeline()
        prompts = tuple(embeddings.get("prompts", ()))
        n = int(images_per_prompt)
        if n < 1:
            raise ValueError("images_per_prompt must be positive")
        expected = len(prompts) * n
        if row_seeds is None:
            row_seeds = tuple(range(expected))
        if len(row_seeds) != expected:
            raise ValueError(
                f"expected {expected} row seeds for {len(prompts)} prompts x {n}; "
                f"got {len(row_seeds)}"
            )
        if not batch_images_per_prompt:
            raise ValueError("PixelUMM generates the prompt x image grid as batched rows")
        cond = self._conditioning_from_embeddings(embeddings, len(prompts))
        if cond is None:
            raise ValueError(
                "PixelUMM generate_images needs cached prompt conditioning; "
                "call encode_prompts first"
            )
        grid = self._grid(height, width)
        device = self.torch_device
        total = expected
        if total == 0:
            return [[] for _ in prompts]
        if max_rows_per_call is None:
            max_rows_per_call = self.default_batch_size
        chunk = total if max_rows_per_call is None else max(1, int(max_rows_per_call))
        flat: list[Any] = []
        for start in range(0, total, chunk):
            stop = min(start + chunk, total)
            rows = [index // n for index in range(start, stop)]
            chunk_cond = cond[rows].to(device)
            noise = self._initial_noise(
                [int(seed) for seed in row_seeds[start:stop]], grid, device
            )
            with torch.no_grad():
                pixels = self._denoise(chunk_cond, noise, grid)
                unit = self._unit_image(pixels, grid)
            if self.latent_sink is not None:
                self.latent_sink.append(pixels.detach().to("cpu", torch.float16))
            array = (
                (unit.float().cpu() * 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
            )
            flat.extend(Image.fromarray(sample) for sample in array)
        return [flat[i : i + n] for i in range(0, total, n)]

    def loop_guidance_plain_block_calls(self) -> int:
        """Per-image (per CFG branch) extra layer calls of LG's plain passes (0 when off)."""

        schedule = self._schedule
        if schedule is None:
            return 0
        return loop_guidance_plain_calls(
            schedule, self.num_inference_steps, self.loop_guidance,
            num_blocks=schedule.num_blocks,
        )

    # -- text-to-video ---------------------------------------------------------

    def encode_video_prompts(
        self, prompts: Sequence[str], *, negative_prompt: str = ""
    ) -> Mapping[str, Any]:
        """Like :meth:`encode_prompts`, but CFG's reference is ``negative_prompt``."""

        from . import pixelumm_video

        return pixelumm_video.encode_video_prompts(self, prompts, negative_prompt)

    def generate_videos(self, embeddings: Mapping[str, Any], **kwargs: Any) -> list[Any]:
        """Text-to-video through the same looped gen forward; see ``pixelumm_video``."""

        from . import pixelumm_video

        return pixelumm_video.generate_videos(self, embeddings, **kwargs)

    # -- Efficient Adjoint Matching (eam.py) --------------------------------------------
    # PixelUMM's flow is EAM's space up to t: x_t = (1 - t) x0 + t eps over flow pixels with unit
    # eps and t = 1 at noise, so EAM's t is 1 - t and both velocities are eps - x0.  The model has
    # no time input; t only sets the CFG interval and the x-prediction's 1 / t velocity scale.
    # Calls sit on sample_flow_dpm's shifted grid, call i at timesteps[i].

    # The velocity is (x - x_hat) / t, so its parameter Jacobian grows as 1 / t near the data, as on
    # MiniT2I (EAM_T_MAX = 0.95 there, a 20x scale).  EAM times stop where the velocity's own clamp
    # starts, t = x_pred_t_min (at least 0.05), which keeps part of the last call's interval
    # (K20: t in (0, 0.136]).
    EAM_MIN_NOISE = 0.05

    def _eam_call_times(self, steps: int) -> Any:
        return flow_dpm_timesteps(int(steps), self.timestep_shift).double()

    def eam_t_grid(self, count):
        import torch

        u = torch.linspace(1.0, 0.0, int(count) + 1, dtype=torch.float64)[:-1]
        shift = self.timestep_shift
        t = 1.0 - shift * u / (1 + (shift - 1) * u)
        floor = max(float(self.model.config.x_pred_t_min), self.EAM_MIN_NOISE)
        return t[(t > 0) & (t <= 1.0 - floor)]

    def eam_call_indices(self, t, steps):
        grid = self._eam_call_times(steps).to(t.device)
        index = (grid[None, :] >= (1 - t.double())[:, None]).sum(dim=1) - 1
        return index.clamp(0, int(steps) - 1)

    def eam_sample(self, conditionings, seeds):
        self.create_diffusion_pipeline()
        grid = self._grid(None, None)
        noise = self._initial_noise([int(seed) for seed in seeds], grid, self.torch_device)
        return self._denoise(conditionings.to(self.torch_device), noise, grid).float()

    def eam_decode(self, y):
        return self._unit_image(y, self._grid(None, None)).float()

    def _eam_call(self, y, t, call, conditioning, genome=None):
        import torch

        grid = self._grid(None, None)
        ctx = _ChunkContext(
            self, conditioning.to(self.torch_device), grid_hw=grid, need_uncond=self.guidance_scale > 1.0
        )
        # The deployed call's own time decides CFG, as in the sampler.
        t_call = float(self._eam_call_times(self.num_inference_steps)[int(call)])
        x = y.to(self.torch_device, torch.float32)
        predicted = self._x_prediction(x, t_call, int(call), ctx, genome)
        noise_level = (1 - t.to(x.device, x.dtype)).clamp_min(float(self.model.config.x_pred_t_min))
        return (x - predicted) / noise_level.view((-1,) + (1,) * (x.ndim - 1))

    def eam_velocity(self, y, t, call, conditioning):
        return self._eam_call(y, t, call, conditioning)

    def eam_base_velocity(self, y, t, conditioning):
        import torch

        # Every row runs one plain 36-layer forward; with no loops the call index only picks CFG.
        steps = int(self.num_inference_steps)
        plain = LoopGenome(num_blocks=len(self.layers))
        index = self.eam_call_indices(t, steps)
        parts, order = [], []
        for call in index.unique().tolist():
            rows = (index == call).nonzero().flatten()
            parts.append(self._eam_call(y[rows], t[rows], int(call), conditioning[rows.tolist()], plain))
            order.append(rows)
        return torch.cat(parts)[torch.argsort(torch.cat(order))]

    # -- learned state ---------------------------------------------------------

    def resolved_state_dir(self) -> Path:
        """Directory for content-addressed learned states (like ``scale_rae.py``)."""

        if self.state_dir:
            return Path(self.state_dir)
        import tempfile

        root = Path(tempfile.gettempdir()) / "loop_dit_pixelumm_learned_states"
        root.mkdir(parents=True, exist_ok=True)
        return root

    def loop_parameters(self) -> tuple[Any, ...]:
        """Trainable learned parameters: every loop gate, then the adapter factors."""

        parameters: list[Any] = []
        seen: set[int] = set()
        for key in sorted(self._gates):
            parameter = self._gates[key]
            if id(parameter) not in seen and parameter.requires_grad:
                seen.add(id(parameter))
                parameters.append(parameter)
        handle = self._adapter_handle
        if handle is not None:
            for parameter in handle.parameters():
                if id(parameter) not in seen and parameter.requires_grad:
                    seen.add(id(parameter))
                    parameters.append(parameter)
        return tuple(parameters)

    def loop_gates(self) -> dict[str, float]:
        """Every installed loop gate (all calls) as a JSON-friendly mapping."""

        if not self._gates:
            return {}
        import torch

        keys = sorted(self._gates)
        values = torch.stack([self._gates[key].detach().float().reshape(()) for key in keys])
        return {key: float(value) for key, value in zip(keys, values.cpu().tolist())}

    def loop_state(self) -> dict[str, Any]:
        """Snapshot the candidate's learned state (same schema as ``scale_rae.py``).

        Gate-only configurations return the flat ``{gate key: strength}``
        mapping.  With adapters the tensors are written to a content-addressed
        safetensors file under :meth:`resolved_state_dir` and the returned tree
        carries the gates plus that file's path and digest.
        """

        gates = self.loop_gates()
        handle = self._adapter_handle
        if handle is None or not handle.spec.enabled:
            return gates
        path, sha = _rae_adapter.save_state_file(
            handle.state_tensors(), self.resolved_state_dir()
        )
        return _rae_adapter.build_state(
            gates, adapter_path=path, adapter_sha=sha, spec=handle.spec
        )

    def parameter_groups(
        self,
        *,
        lr: float,
        gate_lr: float | None = None,
        weight_decay: float = 0.0,
    ) -> list[dict[str, Any]]:
        """AdamW groups: adapter factors at ``lr`` (with decay), gates at ``gate_lr``.

        ``gate_lr`` defaults to ``rae_gate_lr`` from the config, then to ``lr``.
        Gates are never decayed (the evaluator regularises them towards 1).
        """

        gates = [parameter for parameter in self.loop_parameters() if parameter.ndim == 0]
        adapters = [parameter for parameter in self.loop_parameters() if parameter.ndim > 0]
        if gate_lr is None:
            gate_lr = self.gate_lr
        groups: list[dict[str, Any]] = []
        if adapters:
            groups.append(
                {"params": adapters, "lr": float(lr), "weight_decay": float(weight_decay)}
            )
        if gates:
            groups.append(
                {
                    "params": gates,
                    "lr": float(lr if gate_lr is None else gate_lr),
                    "weight_decay": 0.0,
                }
            )
        return groups

    # -- diagnostics ------------------------------------------------------------

    def set_diagnostics_callback(
        self, callback: Callable[[int, int, int, Any, Any], None] | None
    ) -> None:
        """Install ``callback(call_index, layer, traversal, state_in, state_out)``.

        Called for every layer call with the *conditional* rows' gen tokens
        (``(rows, 256, hidden)``); ``state_out`` is the raw layer output before
        loop damping.  ``None`` (the default) costs nothing.
        """

        self.diagnostics_callback = callback

    def provenance(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "backend": "pixelumm",
            "upstream_dependency": "nvidia/PixelUMM",
            "upstream_commit": UPSTREAM_COMMIT,
            "checkpoint_path": None if self.checkpoint_path is None else str(self.checkpoint_path),
            "checkpoint_hf_repo": HF_REPO_ID,
            "checkpoint_hf_revision": HF_REVISION,
            "checkpoint_subdir": HF_CHECKPOINT_SUBDIR,
            "release_config": self.release_config,
            "dtype": self.dtype_name,
            "attention_backend": attention_backend(),
            "gen_forward": "loop_dit_batched_sdpa",
            "num_blocks": DEFAULT_NUM_BLOCKS,
            "sampling": "flow_dpm_solver_pp_2m_shifted_uniform",
            "timestep_shift": self.timestep_shift,
            "guidance_scale": self.guidance_scale,
            "cfg_renorm": "none",
            "cfg_interval": list(self.cfg_interval),
            "num_inference_steps": self.num_inference_steps,
            "actual_denoising_calls": self.actual_denoising_calls,
            "resolution": [self.height, self.width],
            "loop_guidance": self.loop_guidance,
            # Extra per-image, per-CFG-branch layer calls of LG's plain passes (0 when off).
            "loop_guidance_plain_block_calls": self.loop_guidance_plain_block_calls(),
            "matmul_precision": self.matmul_precision,
            "offload_und": self.offload_und,
            "grad_checkpoint": self.grad_checkpoint,
            "split_cfg": self.split_cfg,
            "loop_step_rule": list(_rae.loop_step_rule()),
            "compute_kind": "estimated_block_traversals",
            "compute_note": (
                "PixelUMM is not a Diffusers transformer; this adapter records "
                "exact gen-expert layer calls (CFG doubles rows, not calls). "
                "DPM-Solver++ makes exactly K denoiser calls for K steps."
            ),
        }
        if self.adapter_spec.enabled:
            # Only recorded when adapters are on, so frozen runs' provenance is unchanged.
            info.update(
                adapter=self.adapter_spec.to_dict(),
                adapter_param_dtype="float32",
                adapter_targets_expert="gen",
            )
        return info


__all__ = [
    "DEFAULT_GUIDANCE_SCALE",
    "DEFAULT_NUM_BLOCKS",
    "DEFAULT_NUM_STEPS",
    "DEFAULT_TIMESTEP_SHIFT",
    "HF_REVISION",
    "PixelUMMConditioning",
    "PixelUMMImageGenerator",
    "PixelUMMLoopSchedule",
    "PixelUMMUncond",
    "UPSTREAM_COMMIT",
    "compile_schedule",
    "flow_logsnr",
    "logsnr_step_map",
    "pixelumm_call_logsnr",
    "pixelumm_call_times",
    "snap_candidate_by_logsnr",
    "snap_candidate_by_tau",
    "snap_genome_by_logsnr",
    "snap_learned_state",
    "execute_program",
    "executed_layer_order",
    "install_sdpa_flash_shim",
    "is_gen_expert_target",
    "loop_alpha",
    "loop_gate_key",
    "loop_guidance_active",
    "loop_guidance_plain_calls",
    "loop_step_rule",
    "sample_flow_dpm",
    "sdpa_flash_attn_varlen_func",
    "seeded_pixel_noise",
    "seeded_pixel_noise_batch",
    "set_loop_step_rule",
]
