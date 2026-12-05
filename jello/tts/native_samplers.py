"""Stepwise native samplers for the test-time-scaling baselines.

Each stepper advances a batch of particle rows (any mix of prompts) one
*executed denoiser call* at a time, exactly as the family's plain sampler does,
and returns the call's clean (x0) prediction for verifier previews:

* ``PixelUMMStepper``: DPM-Solver++(2M) on the shifted grid, CFG 3.5, K calls.
* ``ScaleRaeStepper``: the installed upstream rectified-flow sampler (with
  ``rae_sampler_schedule: upstream`` the K configured flow points are K of the
  default 50 used points) -- K flow points -> K-1 executed calls, the last of
  which is upstream's ``used[-2] -> used[-1]`` interval.  Every call is replayed
  through the flow's *own* step method (``step_fn`` / ``euler_forward`` /
  ``euler_sample``, traced once without a model) with the time tensors built
  exactly as ``p_sample_loop`` builds them, so the state update is upstream's
  arithmetic, not a re-implementation.  CFG off (guidance 1.0).
* ``RaeV2Stepper``: the DiffusionBench shifted Euler grid (``euler_sample``),
  K calls, CFG off, bf16 autocast, and the generator's own decode/uint8 path.
* ``MiniT2IStepper``: MiniT2I's 0->1 Euler grid (``minit2i.euler_sample``: grid
  and state in the model dtype), K calls, CFG 2.5 inside the interval via the
  generator's own ``_velocity``, noise ``randn * 2`` and its clamp/uint8 decode.

A one-candidate, no-pruning run through a stepper reproduces the family's
``generate_images`` (tested bit-exactly on CPU stubs).  Steppers never touch
loops or adapters: the caller installs either the dense adapter-free schedule
or an exported JELLO schedule and learned state first.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


# ---------------------------------------------------------------------------
# Scale-RAE upstream call tracing


@dataclass(frozen=True)
class UpstreamCall:
    """One ``p_sample_loop`` denoiser call: which flow method, and its times."""

    method: str
    current_index: int  # into flow.used_timesteps
    next_index: int
    initial_cast: bool  # time tensors cast to the *initial* state dtype
    args: tuple
    kwargs: tuple  # sorted (key, value) pairs


_KWARGS_SENTINEL = "__model_kwargs__"


def _used_value(flow: Any, index: int) -> float:
    import torch

    return float(torch.tensor(flow.sampler_timesteps[flow.used_timesteps[index]]).float())


def trace_upstream_calls(flow: Any) -> tuple[UpstreamCall, ...]:
    """Trace ``type(flow).p_sample_loop`` without a model.

    Records, per call, the flow method it uses, the ``used_timesteps``
    positions of its two times, whether the time tensors follow the initial
    or the evolving state dtype (made observable by returning float64), and
    the remaining positional/keyword arguments (``model_kwargs`` replaced by a
    sentinel, substituted at replay).
    """

    import torch

    if str(getattr(flow, "step_type", "euler")).lower() != "euler":
        raise RuntimeError("Scale-RAE test-time scaling supports Euler transport only")
    used = list(flow.used_timesteps)
    values = [_used_value(flow, i) for i in range(len(used))]
    marker: dict[str, Any] = {}
    records: list[tuple[str, float, float, bool, tuple, dict]] = []

    def position(value: float) -> int:
        # The trace sees the value after upstream's tensor casts (fp32 or fp64);
        # match it to the nearest used flow point.
        best = min(range(len(values)), key=lambda i: (abs(values[i] - value), i))
        if abs(values[best] - value) > 1e-6:
            raise RuntimeError(f"traced time {value!r} is not an upstream flow point")
        return best

    def scrub(value: Any) -> Any:
        return _KWARGS_SENTINEL if value is marker else value

    class Trace:
        def __getattr__(self, name: str) -> Any:
            return getattr(flow, name)

        def _record(self, name, x, current, next_time, args, kwargs):
            records.append(
                (
                    name,
                    float(current.flatten()[0]),
                    float(next_time.flatten()[0]),
                    current.dtype == torch.float32,
                    tuple(scrub(a) for a in args),
                    {k: scrub(v) for k, v in kwargs.items()},
                )
            )
            return x.to(torch.float64)

        def step_fn(self, model, x, current, next_time, *args, **kwargs):
            return (self._record("step_fn", x, current, next_time, args, kwargs),)

        def euler_forward(self, model, x, current, next_time, *args, **kwargs):
            return (self._record("euler_forward", x, current, next_time, args, kwargs),)

        def euler_sample(self, model, x, current, next_time, *args, **kwargs):
            return self._record("euler_sample", x, current, next_time, args, kwargs)

    type(flow).p_sample_loop(
        Trace(),
        None,
        (1, 1, 1, 1),
        x_end=torch.zeros(1, 1, 1, 1),
        model_kwargs=marker,
        device=torch.device("cpu"),
        progress=False,
        clip_denoised=False,
    )
    return tuple(
        UpstreamCall(
            method=name,
            current_index=position(cur),
            next_index=position(nxt),
            initial_cast=cast,
            args=args,
            kwargs=tuple(sorted(kwargs.items())),
        )
        for name, cur, nxt, cast, args, kwargs in records
    )


def scale_rae_canonical_times(flow: Any, calls: Sequence[UpstreamCall]) -> tuple[float, ...]:
    """Canonical (noise 0 -> data 1) grid with ``len(calls) + 1`` points for GLASS/FKS.

    Follows the monotone chain of upstream intervals from the first call's
    time; the trailing quirk call (``used[-2] -> used[-1]``) is replaced by a
    final step to sigma 0, so the grid has one denoiser evaluation per
    executed upstream call.
    """

    import torch

    def sigma(index: int) -> float:
        value = torch.tensor(flow.sampler_timesteps[flow.used_timesteps[index]]).float()
        return float(flow.get_sigmas(value))

    chain = [sigma(calls[0].current_index)]
    for previous, call in zip((None, *calls), calls):
        if previous is not None and call.current_index != previous.next_index:
            break
        nxt = sigma(call.next_index)
        if not nxt < chain[-1]:
            break
        chain.append(nxt)
    if len(chain) == len(calls) + 1:
        chain[-1] = 0.0
    elif len(chain) == len(calls):
        chain.append(0.0)
    else:
        raise RuntimeError("cannot map the upstream Scale-RAE schedule onto a monotone grid")
    return tuple(1.0 - value for value in chain)


# ---------------------------------------------------------------------------
# Steppers


class PixelUMMStepper:
    name = "pixelumm_dpm_solver_pp_2m"

    def __init__(self, bridge: Any, num_steps: int) -> None:
        from jello.models.pixelumm import flow_dpm_timesteps

        self.bridge = bridge
        self.gen = bridge._load()
        self.num_calls = int(num_steps)
        self.timesteps = flow_dpm_timesteps(
            self.num_calls, self.gen.timestep_shift, device=self.gen.torch_device
        )

    def begin(self, seeds: Sequence[int], prompts: Sequence[str]) -> dict[str, Any]:
        from jello.models.pixelumm import seeded_pixel_noise_batch

        grid = self.gen._grid(None, None)
        x = seeded_pixel_noise_batch(
            list(seeds), grid[0] * grid[1], self.gen._patch_dim(), device=self.gen.torch_device
        )
        return {"x": x, "previous": None}

    def step(self, state: dict[str, Any], call: int, prompts: Sequence[str]) -> Any:
        from jello.models.pixelumm import flow_dpm_call_time, flow_dpm_data_prediction, flow_dpm_update

        t = self.timesteps[call]
        velocity = self.bridge._pixel_call("v", state["x"], flow_dpm_call_time(t), call, tuple(prompts))
        model = flow_dpm_data_prediction(state["x"], t, velocity)
        state["x"] = flow_dpm_update(state["x"], call, self.timesteps, model, state["previous"])
        state["previous"] = model
        return model

    def select(self, state: dict[str, Any], index: Any) -> None:
        state["x"] = state["x"].index_select(0, index)
        if state["previous"] is not None:
            state["previous"] = state["previous"].index_select(0, index.to(state["previous"].device))

    def preview(self, clean: Any) -> list[Any]:
        return self.bridge._pixel_images(clean)

    def final(self, state: dict[str, Any]) -> list[Any]:
        return self.bridge._pixel_images(state["x"])

    def canonical_times(self) -> tuple[float, ...]:
        return self.bridge.native_step_times(self.num_calls)


class ScaleRaeStepper:
    name = "scale_rae_upstream_euler"

    def __init__(self, bridge: Any, num_steps: int) -> None:
        self.bridge = bridge
        self.gen = bridge._load()
        if float(bridge.runtime.guidance_scale) > 1:
            raise ValueError("the Scale-RAE TTS stepper runs CFG off (guidance_scale 1.0)")
        self.head = self.gen.model.diff_head
        self.flow = self.head.inference_flow
        self.calls = trace_upstream_calls(self.flow)
        self.num_calls = int(num_steps)
        if len(self.calls) != self.num_calls:
            raise RuntimeError(
                f"installed Scale-RAE sampler executes {len(self.calls)} calls, expected {num_steps}"
            )
        self.chunk = max(1, int(bridge.runtime.batch_size))

    def begin(self, seeds: Sequence[int], prompts: Sequence[str]) -> dict[str, Any]:
        import torch

        from jello.models.scale_rae import _seeded_noise

        cond = self.bridge._row_conditions(prompts)
        channels, height, width = self.gen._diffusion_noise_shape()
        device = torch.device(self.gen.device)
        x = torch.cat(
            [
                _seeded_noise(
                    int(seed),
                    (1, channels, height, width),
                    device=device,
                    dtype=cond.dtype,
                    noise_std=getattr(self.flow, "noise_std", None),
                    noise_mean=getattr(self.flow, "noise_mean", None),
                )
                for seed in seeds
            ]
        )
        return {"x": x, "cond": cond.to(device), "initial_dtype": x.dtype}

    def _time(self, index: int, rows: int, dtype: Any, device: Any) -> Any:
        import torch

        value = self.flow.sampler_timesteps[self.flow.used_timesteps[index]]
        return torch.tensor(value).to(device).repeat(rows).to(dtype)

    def step(self, state: dict[str, Any], call: int, prompts: Sequence[str]) -> Any:
        import torch

        record = self.calls[call]
        x = state["x"]
        time_dtype = state["initial_dtype"] if record.initial_cast else x.dtype
        out_x, out_clean = [], []
        for start in range(0, len(x), self.chunk):
            value = x[start : start + self.chunk]
            rows = len(value)
            current = self._time(record.current_index, rows, time_dtype, value.device)
            next_time = self._time(record.next_index, rows, time_dtype, value.device)
            model_kwargs = {"y": state["cond"][start : start + rows]}
            captured: list[Any] = []

            def model(*args: Any, **kwargs: Any) -> Any:
                output = self.bridge._scale_forward(*args, **kwargs, step=call)
                captured.append(output)
                return output

            def fill(item: Any) -> Any:
                return model_kwargs if isinstance(item, str) and item == _KWARGS_SENTINEL else item

            result = getattr(self.flow, record.method)(
                model,
                value,
                current,
                next_time,
                *(fill(a) for a in record.args),
                **{k: fill(v) for k, v in record.kwargs},
            )
            nxt = result[0] if isinstance(result, tuple) else result
            if len(captured) != 1:
                raise RuntimeError(
                    f"upstream {record.method} made {len(captured)} model calls; expected one"
                )
            velocity = captured[0]
            sigma = self.flow.get_sigmas(current).view(-1, *([1] * (value.ndim - 1)))
            out_clean.append(value - sigma * velocity)
            out_x.append(nxt)
            self.bridge._count_rows(rows, call)
        state["x"] = torch.cat(out_x)
        return torch.cat(out_clean)

    def select(self, state: dict[str, Any], index: Any) -> None:
        state["x"] = state["x"].index_select(0, index)
        state["cond"] = state["cond"].index_select(0, index.to(state["cond"].device))

    def _decode(self, samples: Any) -> list[Any]:
        import torch

        from jello.models.scale_rae import _flow_samples_to_latents

        images: list[Any] = []
        with torch.inference_mode():
            for start in range(0, len(samples), self.chunk):
                images.extend(
                    self.gen._decode(
                        _flow_samples_to_latents(samples[start : start + self.chunk], self.head)
                    )
                )
        return images

    def preview(self, clean: Any) -> list[Any]:
        return self._decode(clean)

    def final(self, state: dict[str, Any]) -> list[Any]:
        return self._decode(state["x"])

    def canonical_times(self) -> tuple[float, ...]:
        return scale_rae_canonical_times(self.flow, self.calls)


class RaeV2Stepper:
    name = "raev2_shifted_euler"

    def __init__(self, bridge: Any, num_steps: int) -> None:
        import torch

        self.bridge = bridge
        self.gen = bridge._load()
        if float(bridge.runtime.guidance_scale) != 1:
            raise ValueError("the RAEv2 proxy runs CFG off (guidance_scale 1.0)")
        self.num_calls = int(num_steps)
        shift = float(self.gen.shift)
        grid = torch.linspace(1.0, 0.0, self.num_calls + 1)
        self.grid = (shift * grid / (1 + (shift - 1) * grid)).to(self.gen.device)
        self.chunk = max(1, int(bridge.runtime.batch_size))

    def _autocast(self) -> Any:
        import torch

        return torch.autocast(
            device_type=torch.device(self.gen.device).type,
            dtype=torch.bfloat16,
            enabled=str(self.gen.config.dtype) in ("bf16", "bfloat16"),
        )

    def begin(self, seeds: Sequence[int], prompts: Sequence[str]) -> dict[str, Any]:
        import torch

        device = self.gen.device
        x = torch.cat(
            [
                torch.randn(
                    (1, 768, 16, 16),
                    device=device,
                    dtype=torch.float32,
                    generator=torch.Generator(device=device).manual_seed(int(seed)),
                )
                for seed in seeds
            ]
        )
        return {"x": x, "cond": self.bridge._row_conditions(prompts).to(device)}

    def step(self, state: dict[str, Any], call: int, prompts: Sequence[str]) -> Any:
        import torch

        grid = self.grid
        out_x, out_clean = [], []
        with torch.no_grad(), self._autocast():
            for start in range(0, len(state["x"]), self.chunk):
                x = state["x"][start : start + self.chunk]
                rows = len(x)
                cond = state["cond"][list(range(start, start + rows))]
                t = torch.full((rows,), grid[call].item(), device=x.device)
                velocity = self.gen._velocity(x, t, call, cond)
                # Exactly ``euler_sample``'s update expression.
                out_x.append(x - (grid[call] - grid[call + 1]) * velocity)
                out_clean.append(x - grid[call] * velocity)
                self.bridge._count_rows(rows, call)
        state["x"] = torch.cat(out_x)
        return torch.cat(out_clean).float()

    def select(self, state: dict[str, Any], index: Any) -> None:
        state["x"] = state["x"].index_select(0, index)
        state["cond"] = state["cond"][index.tolist()]

    def decode(self, latents: Any) -> list[Any]:
        """``generate_images``' decode: autocast decoder, clamp, uint8 truncation."""

        import torch
        from PIL import Image

        images: list[Any] = []
        with torch.no_grad():
            for start in range(0, len(latents), self.chunk):
                with self._autocast():
                    tensor = self.gen._decode_tensor(latents[start : start + self.chunk]).float().clamp(0, 1)
                arrays = (tensor.cpu().permute(0, 2, 3, 1) * 255).to(torch.uint8).numpy()
                images.extend(Image.fromarray(array) for array in arrays)
        return images

    def preview(self, clean: Any) -> list[Any]:
        return self.decode(clean)

    def final(self, state: dict[str, Any]) -> list[Any]:
        return self.decode(state["x"])

    def canonical_times(self) -> tuple[float, ...]:
        return tuple(1.0 - float(value) for value in self.grid.cpu().tolist())


class MiniT2IStepper:
    name = "minit2i_euler_0_to_1"

    def __init__(self, bridge: Any, num_steps: int) -> None:
        import torch

        self.bridge = bridge
        self.gen = bridge._load()
        self.num_calls = int(num_steps)
        self.dtype = next(self.gen.model.parameters()).dtype
        # ``euler_sample``'s grid: linspace in the state (model) dtype.
        self.grid = torch.linspace(0, 1, self.num_calls + 1, device=self.gen.device, dtype=self.dtype)
        self.chunk = max(1, int(bridge.runtime.batch_size))

    def begin(self, seeds: Sequence[int], prompts: Sequence[str]) -> dict[str, Any]:
        import torch

        x = torch.cat([self.bridge._minit2i_noise(int(seed)) for seed in seeds])
        return {"x": x, "cond": self.bridge._row_conditions(prompts).to(self.gen.device)}

    def step(self, state: dict[str, Any], call: int, prompts: Sequence[str]) -> Any:
        import torch

        grid = self.grid
        out_x, out_clean = [], []
        with torch.no_grad():
            for start in range(0, len(state["x"]), self.chunk):
                x = state["x"][start : start + self.chunk]
                rows = len(x)
                cond = state["cond"][list(range(start, start + rows))]
                t = grid[call].expand(rows)
                velocity = self.gen._velocity(x, t, call, cond)
                # Exactly ``euler_sample``'s update expression.
                out_x.append(x + (grid[call + 1] - grid[call]) * velocity)
                out_clean.append(x + (1 - grid[call]) * velocity)
                self.bridge._count_rows(rows, call, 2 * rows)
        state["x"] = torch.cat(out_x)
        return torch.cat(out_clean)

    def select(self, state: dict[str, Any], index: Any) -> None:
        state["x"] = state["x"].index_select(0, index)
        state["cond"] = state["cond"][index.tolist()]

    def _decode(self, native: Any) -> list[Any]:
        images: list[Any] = []
        for start in range(0, len(native), self.chunk):
            images.extend(self.bridge._minit2i_images(native[start : start + self.chunk]))
        return images

    def preview(self, clean: Any) -> list[Any]:
        return self._decode(clean)

    def final(self, state: dict[str, Any]) -> list[Any]:
        return self._decode(state["x"])

    def canonical_times(self) -> tuple[float, ...]:
        # MiniT2I's time already runs noise 0 -> data 1.
        return tuple(float(value) for value in self.grid.float().cpu().tolist())


class MiniT2IMFStepper(MiniT2IStepper):
    """MiniT2I-B/16-MF's sampler (``minit2i_mf.mean_flow_sample``): t 1 -> 0 in K uniform
    Mean Flow steps, one forward per call.  The preview is the step's own clean
    prediction (the end point at t = 0 of the step's straight line), so PSP
    pruning costs no extra calls."""

    name = "minit2i_mf_1_to_0"

    def __init__(self, bridge: Any, num_steps: int) -> None:
        import torch

        super().__init__(bridge, num_steps)
        # mean_flow.generate: float32 linspace(1, 0, K + 1).
        self.grid = torch.linspace(1.0, 0.0, self.num_calls + 1, dtype=torch.float32)

    def step(self, state: dict[str, Any], call: int, prompts: Sequence[str]) -> Any:
        import torch

        from jello.models.minit2i_mf import GUIDANCE_INTERVAL, mean_flow_step

        t, r = float(self.grid[call]), float(self.grid[call + 1])
        out_x, out_clean = [], []
        with torch.no_grad():
            for start in range(0, len(state["x"]), self.chunk):
                x = state["x"][start : start + self.chunk]
                rows = len(x)
                cond = state["cond"][list(range(start, start + rows))]
                z, clean = mean_flow_step(
                    self.gen.model, x, t, r,
                    cond.context.to(device=x.device, dtype=self.dtype), cond.attn_mask.to(x.device),
                    omega=self.gen.guidance_scale, interval=GUIDANCE_INTERVAL,
                )
                out_x.append(z)
                out_clean.append(clean.to(x.dtype))
                self.bridge._count_rows(rows, call, rows)
        state["x"] = torch.cat(out_x)
        return torch.cat(out_clean)

    def canonical_times(self) -> tuple[float, ...]:
        # Noise 0 -> data 1, like every other stepper.
        return tuple(1.0 - float(value) for value in self.grid.tolist())


STEPPERS = {
    "pixelumm": PixelUMMStepper,
    "scale_rae_dit2_4b": ScaleRaeStepper,
    "scale_rae_dit9_8b": ScaleRaeStepper,
    "raev2_siglip2_b": RaeV2Stepper,
    "minit2i_b16": MiniT2IStepper,
}
