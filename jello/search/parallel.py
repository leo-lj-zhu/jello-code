"""Process-isolated multi-GPU evaluation for loop-DiT.

CUDA state must be created inside the process that owns a device.  This module
therefore uses a ``spawn`` context by default and constructs one persistent
``PixArtEvaluator`` (or injected evaluator) in each worker.  The parent sends
genomes and a shared context to workers, collects results, and restores the
caller-visible input order.  Workers never share a model, CUDA context, or
mutable schedule object.

The class is intentionally small and evaluator-agnostic.  A worker factory is
optional; when omitted, the regular ``DummyEvaluator``/``PixArtEvaluator``
selected by ``EvaluationConfig.evaluator`` is constructed lazily in the child.
CPU tests can inject a top-level factory without downloading model weights.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import inspect
import multiprocessing as mp
from pathlib import Path
import queue
import time
import traceback
from typing import Any, Callable

from jello.search.compute_accounting import ACCOUNTING_VERSION


# A worker owns a complete diffusion/scorer stack.  Left at the machine-wide
# default, each of N GPU workers sizes its BLAS/OpenMP pools from the *visible*
# core count and they collectively oversubscribe the CPU by a large factor,
# which makes the GPUs sit idle waiting on Python.  Measured on the 4xA100 box
# running a FLUX.2 Klein search: torch.get_num_threads() == 60 in every worker,
# 211 threads each, 208 of them runnable at once against a 28.8-core cgroup
# quota (load average 145), with the GPUs reading 0% for roughly half of all
# sampled seconds.  Capping the pools per worker removes the contention.
#
# The cap is deliberately *not* part of the run config: it cannot change what a
# candidate computes, only how fast, so putting it in the fingerprinted config
# would invalidate resumes for a setting with no effect on any score.  Override
# per host with the environment variables named below.
WORKER_CPU_THREADS_ENV = "LOOP_DIT_WORKER_CPU_THREADS"
WORKER_INTEROP_THREADS_ENV = "LOOP_DIT_WORKER_INTEROP_THREADS"

# Ceiling on the per-worker intra-op pool when the budget is divided evenly.
# Beyond a handful of threads the scorer/VAE work stops scaling and the extra
# threads only add contention.
MAX_WORKER_CPU_THREADS = 8
DEFAULT_WORKER_INTEROP_THREADS = 1


def _cpu_budget() -> int:
    """Cores this process may actually use, honouring a container quota.

    ``os.cpu_count()`` reports the host's cores, not the cgroup allocation, and
    PyTorch sizes its pools from the former.  On the 4xA100 host above that is 60
    versus an allotted 28.8, which is the whole reason the workers oversubscribe.
    Both cgroup layouts are read; anything unparseable falls back to the
    visible count, which is no worse than today's behaviour.
    """

    import os

    try:  # cgroup v2
        with open("/sys/fs/cgroup/cpu.max", encoding="utf-8") as handle:
            quota_text, period_text = handle.read().split()
        if quota_text != "max":
            quota = int(quota_text) / int(period_text)
            if quota >= 1:
                return max(1, int(quota))
    except (OSError, ValueError):
        pass

    try:  # cgroup v1
        with open(
            "/sys/fs/cgroup/cpu/cpu.cfs_quota_us", encoding="utf-8"
        ) as handle:
            quota_us = int(handle.read().strip())
        with open(
            "/sys/fs/cgroup/cpu/cpu.cfs_period_us", encoding="utf-8"
        ) as handle:
            period_us = int(handle.read().strip())
        if quota_us > 0 and period_us > 0:
            quota = quota_us / period_us
            if quota >= 1:
                return max(1, int(quota))
    except (OSError, ValueError):
        pass

    return max(1, os.cpu_count() or 1)


def resolve_worker_threads(worker_count: int) -> tuple[int, int]:
    """Per-worker (intra-op, inter-op) thread caps for ``worker_count`` workers.

    Returns the environment overrides when set, otherwise divides the CPU
    budget evenly and clamps.  Kept importable and side-effect free so a test
    can assert the arithmetic without spawning anything.
    """

    import os

    workers = max(1, int(worker_count))

    def _override(name: str) -> int | None:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            return None
        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
        if value < 1:
            raise ValueError(f"{name} must be >= 1, got {value}")
        return value

    intra = _override(WORKER_CPU_THREADS_ENV)
    if intra is None:
        intra = min(MAX_WORKER_CPU_THREADS, max(1, _cpu_budget() // workers))
    inter = _override(WORKER_INTEROP_THREADS_ENV)
    if inter is None:
        inter = DEFAULT_WORKER_INTEROP_THREADS
    return intra, inter


def _apply_worker_thread_limits(intra: int, inter: int) -> dict[str, Any]:
    """Cap this process's BLAS/OpenMP pools.  Call before importing torch.

    The environment variables are what the BLAS libraries read when they first
    build a pool, and ``torch.set_num_threads`` covers the case where torch was
    already imported by something earlier in the child.  Returns what was
    applied so the worker can report it.
    """

    import os

    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = str(intra)

    applied: dict[str, Any] = {"cpu_threads": intra, "interop_threads": inter}
    try:
        import torch
    except ImportError:  # a CPU test with no torch installed
        applied["torch"] = "unavailable"
        return applied

    torch.set_num_threads(intra)
    try:
        torch.set_num_interop_threads(inter)
    except RuntimeError:
        # The inter-op pool is fixed once it has been used.  The intra-op cap
        # above is the one that matters and is already in effect.
        applied["interop_threads"] = torch.get_num_interop_threads()
        applied["interop_note"] = "pool already initialized"
    applied["torch"] = torch.get_num_threads()
    return applied


class ParallelEvaluationError(RuntimeError):
    """Raised when a multi-GPU worker cannot initialize or evaluate safely."""

    def __init__(self, message: str, *, failures: Sequence[Mapping[str, Any]] = ()) -> None:
        super().__init__(message)
        self.failures = tuple(dict(item) for item in failures)

    def __str__(self) -> str:
        # The worker tracebacks are the only record of what failed; an
        # uncaught error must print them, not just the summary line.
        lines = [super().__str__()]
        for failure in self.failures:
            summary = {key: value for key, value in failure.items() if key != "traceback"}
            lines.append(f"  {summary}")
            if failure.get("traceback"):
                lines.append(str(failure["traceback"]).rstrip())
        return "\n".join(lines)


@dataclass(frozen=True)
class WorkerProvenance:
    """Stable worker layout recorded with a run manifest or search result."""

    backend: str
    devices: tuple[str, ...]
    worker_count: int
    start_method: str
    evaluator: str
    accounting_version: str = ACCOUNTING_VERSION
    process_isolated: bool = True

    def to_dict(self) -> dict[str, Any]:
        # Deliberately excludes the per-worker CPU thread caps.  ``search.py``
        # compares this dict for exact equality when resuming a checkpoint, and
        # retuning a host's thread budget between a run and its resume is a
        # legitimate operation that must not invalidate the population.  The
        # caps are reported on ``MultiGPUEvaluator.thread_limits`` and logged
        # when the workers come up.
        return {
            "backend": self.backend,
            "devices": list(self.devices),
            "worker_count": self.worker_count,
            "start_method": self.start_method,
            "evaluator": self.evaluator,
            "accounting_version": self.accounting_version,
            "process_isolated": self.process_isolated,
        }


def _config_with_device(config: Any, device: str) -> Any:
    """Copy a dataclass/mapping config while selecting one worker device."""

    if config is None:
        return config
    if hasattr(config, "device"):
        try:
            return replace(config, device=str(device))
        except TypeError:
            # A simple test config may expose a mutable attribute rather than a
            # dataclass.  Do not mutate the parent-owned instance.
            try:
                clone = type(config)(**vars(config))
                clone.device = str(device)
                return clone
            except Exception:
                pass
    if isinstance(config, Mapping):
        copied = dict(config)
        copied["device"] = str(device)
        if isinstance(copied.get("evaluation"), Mapping):
            nested = dict(copied["evaluation"])
            nested["device"] = str(device)
            copied["evaluation"] = nested
        return copied
    return config


def _call_factory(
    factory: Callable[..., Any],
    config: Any,
    prompt_split: Any,
    output_dir: str | None,
) -> Any:
    """Call factories with common one-, two-, or three-argument signatures."""

    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory(config, prompt_split, output_dir)
    params = tuple(signature.parameters.values())
    if any(item.kind == inspect.Parameter.VAR_POSITIONAL for item in params):
        return factory(config, prompt_split, output_dir)
    if any(item.kind == inspect.Parameter.VAR_KEYWORD for item in params):
        return factory(config, prompt_split=prompt_split, output_dir=output_dir)
    positional = [
        item
        for item in params
        if item.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 3:
        return factory(config, prompt_split, output_dir)
    if len(positional) == 2:
        return factory(config, prompt_split)
    if len(positional) == 1:
        return factory(config)
    return factory()


def _default_factory(config: Any, prompt_split: Any, output_dir: str | None) -> Any:
    """Construct the configured evaluator inside a child process."""

    from jello.models.families import registered_adapters
    from jello.search.evaluator import DiffusionEvaluator, DummyEvaluator, EvaluationConfig
    from jello.search.evaluator_specs import build_external_evaluator, is_dummy_kind
    from jello.genome.topology import canonical_model_id

    if not isinstance(config, EvaluationConfig):
        config = EvaluationConfig.from_mapping(config or {})
    kind = str(config.evaluator).lower()
    if is_dummy_kind(kind):
        return DummyEvaluator(config, prompt_split=prompt_split)
    # Same rule as ``run_search.build_evaluator``: an out-of-tree evaluator
    # named by alias or ``module:callable`` builds itself in the worker.
    external = build_external_evaluator(
        kind, config, prompt_split=prompt_split, output_dir=output_dir
    )
    if external is not None:
        return external
    # Same selection rule as ``run_search.build_evaluator``: the family comes
    # from ``model_name``, and a family name is accepted as the evaluator kind
    # for backward compatibility with ``evaluator: pixart`` configs.
    if kind in {"real", "diffusion", "model"} or canonical_model_id(
        kind
    ) in registered_adapters():
        return DiffusionEvaluator(config, prompt_split=prompt_split, output_dir=output_dir)
    raise ValueError(
        f"unknown evaluator {config.evaluator!r}; expected 'dummy', 'real', or "
        f"one of {registered_adapters()}"
    )


def _adapt_then_evaluate(
    evaluator: Any, genome: Any, context: Any, kwargs: Mapping[str, Any]
) -> dict[str, Any]:
    """One child's inner loop and scoring, back to back on this worker.

    The state handed to ``evaluate_with_state`` is normalized exactly as the
    search normalizes an ``adapt_many`` result before ``evaluate_many_with_state``,
    so the evaluation is the one the two-phase dispatch would have run.
    """

    from jello.search.evolution import _normalize_adaptation_result

    adapt = getattr(evaluator, "adapt", None)
    evaluate = getattr(evaluator, "evaluate_with_state", None)
    if not callable(adapt) or not callable(evaluate):
        raise TypeError(
            f"{type(evaluator).__name__} needs adapt() and evaluate_with_state()"
        )
    raw = adapt(genome, context, **kwargs)
    state, _, _ = _normalize_adaptation_result(raw, parent_state=kwargs.get("parent_state"))
    return {"adapt": raw, "evaluate": evaluate(genome, context, dict(state or {}))}


def _worker_main(
    worker_index: int,
    device: str,
    command_queue: Any,
    result_queue: Any,
    config: Any,
    prompt_split: Any,
    output_dir: str | None,
    evaluator_factory: Callable[..., Any] | None,
    thread_limits: tuple[int, int] | None = None,
    shared_queue: Any | None = None,
) -> None:
    """Persistent worker entrypoint; all model/CUDA construction happens here.

    Work items are taken from ``shared_queue`` when one is given (dynamic
    load balancing: a worker that finishes a cheap candidate immediately
    picks up the next one) and from the private ``command_queue`` otherwise.
    Five commands are understood -- ``evaluate``, ``evaluate_state``,
    ``adapt``, ``adapt_evaluate`` (one candidate's inner loop followed by
    its scoring on the same worker) and ``shared_gradient`` (one shard of a
    shared-backbone step) -- so a pool can drive a stateful (Lamarckian or
    shared) evaluator with the same protocol as the in-process one.
    """

    evaluator: Any | None = None
    threads_applied: dict[str, Any] = {}
    try:
        # Cap the BLAS/OpenMP pools first, before any import pulls torch in.
        # This module is deliberately torch-free at import time, so under the
        # spawn start method nothing in the child has built a thread pool yet.
        if thread_limits is not None:
            threads_applied = _apply_worker_thread_limits(*thread_limits)


        # Set CUDA's current device before importing model code.  This is
        # harmless for CPU tests and ensures every unqualified CUDA allocation
        # in a model factory lands on the worker's assigned device.
        if str(device).startswith("cuda"):
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError(f"worker {worker_index} requested {device}, CUDA is unavailable")
            torch.cuda.set_device(torch.device(str(device)))
        worker_config = _config_with_device(config, device)
        factory = evaluator_factory or _default_factory
        evaluator = _call_factory(factory, worker_config, prompt_split, output_dir)
        result_queue.put(
            {
                "kind": "ready",
                "worker": worker_index,
                "device": str(device),
                "threads": threads_applied,
            }
        )
    except BaseException as exc:
        result_queue.put(
            {
                "kind": "init_error",
                "worker": worker_index,
                "device": str(device),
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            }
        )
        return

    source = shared_queue if shared_queue is not None else command_queue
    try:
        while True:
            command = source.get()
            if command is None or command.get("kind") == "close":
                break
            kind = command.get("kind")
            index = int(command.get("index", -1))
            try:
                genome = command["genome"]
                context = command["context"]
                if kind == "evaluate":
                    evaluate = getattr(evaluator, "evaluate", evaluator)
                    value = evaluate(genome, context)
                elif kind == "evaluate_state":
                    function = getattr(evaluator, "evaluate_with_state", None)
                    if not callable(function):
                        raise TypeError(
                            f"{type(evaluator).__name__} does not implement evaluate_with_state()"
                        )
                    value = function(genome, context, command.get("state") or {})
                elif kind == "adapt":
                    function = getattr(evaluator, "adapt", None)
                    if not callable(function):
                        raise TypeError(
                            f"{type(evaluator).__name__} does not implement adapt()"
                        )
                    value = function(genome, context, **dict(command.get("kwargs") or {}))
                elif kind == "adapt_evaluate":
                    value = _adapt_then_evaluate(evaluator, genome, context, dict(command.get("kwargs") or {}))
                elif kind == "shared_gradient":
                    function = getattr(evaluator, "shared_gradient", None)
                    if not callable(function):
                        raise TypeError(
                            f"{type(evaluator).__name__} does not implement shared_gradient()"
                        )
                    value = function(genome, context, **dict(command.get("kwargs") or {}))
                else:
                    raise ValueError(f"unknown worker command {kind!r}")
                result_queue.put(
                    {
                        "kind": "result",
                        "worker": worker_index,
                        "index": index,
                        "device": str(device),
                        "value": value,
                    }
                )
            except BaseException as exc:
                result_queue.put(
                    {
                        "kind": "error",
                        "worker": worker_index,
                        "index": index,
                        "device": str(device),
                        "error": repr(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
    finally:
        close = getattr(evaluator, "close", None)
        shutdown = getattr(evaluator, "shutdown", None)
        try:
            if callable(close):
                close()
            elif callable(shutdown):
                shutdown()
        finally:
            if str(device).startswith("cuda"):
                try:
                    import torch

                    torch.cuda.empty_cache()
                except Exception:
                    pass


def _job_commands(kind: str, jobs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    commands = []
    for job in jobs:
        payload = dict(job)
        genome = payload.pop("genome")
        context = payload.pop("context")
        commands.append({"kind": kind, "genome": genome, "context": context, "kwargs": payload})
    return commands


class MultiGPUEvaluator:
    """Dispatch loop-DiT evaluations to one persistent process per device.

    Parameters
    ----------
    config:
        ``EvaluationConfig`` or a compatible mapping.  The object is copied
        per worker with its ``device`` field set to that worker's device.
    devices:
        Explicit device strings, such as ``("cuda:0", "cuda:1")``.  Duplicate
        devices are rejected because two model processes on one GPU usually
        cause an accidental memory oversubscription, unless
        ``allow_shared_devices`` says the caller sized for it.
    evaluator_factory:
        Optional picklable callable for CPU tests or alternate evaluators.  It
        receives ``(config)`` by default; two-/three-argument factories also
        receive ``prompt_split`` and ``output_dir``.
    """

    def __init__(
        self,
        config: Any,
        devices: Sequence[str],
        *,
        prompt_split: Any | None = None,
        output_dir: str | Path | None = None,
        evaluator_factory: Callable[..., Any] | None = None,
        start_method: str = "spawn",
        worker_timeout_s: float = 3600.0,
        allow_shared_devices: bool = False,
    ) -> None:
        values = tuple(str(device) for device in devices)
        if not values:
            raise ValueError("MultiGPUEvaluator requires at least one device")
        if len(set(values)) != len(values) and not allow_shared_devices:
            raise ValueError(f"devices must be unique, got {values!r}")
        if float(worker_timeout_s) <= 0:
            raise ValueError("worker_timeout_s must be positive")
        try:
            mp.get_context(start_method)
        except ValueError as exc:
            raise ValueError(f"unsupported multiprocessing start method {start_method!r}") from exc

        self.config = config
        self.devices = values
        self.prompt_split = prompt_split
        self.output_dir = str(output_dir) if output_dir is not None else None
        self.evaluator_factory = evaluator_factory
        self.start_method = str(start_method)
        self.worker_timeout_s = float(worker_timeout_s)
        evaluator_name = str(getattr(config, "evaluator", "custom"))
        self._thread_limits = resolve_worker_threads(len(values))
        self._provenance = WorkerProvenance(
            backend="process_isolated_multi_gpu",
            devices=values,
            worker_count=len(values),
            start_method=self.start_method,
            evaluator=evaluator_name,
        )
        if any(device.startswith("cuda") for device in values) and self.start_method != "spawn":
            raise ValueError(
                "CUDA multi-GPU evaluation requires start_method='spawn' to avoid "
                "inheriting a parent CUDA context"
            )
        self._ctx: Any | None = None
        self._workers: list[Any] = []
        self._queues: list[Any] = []
        self._shared: Any | None = None
        self._results: Any | None = None
        self._closed = False
        self._ready = False

    #: The pool forwards ``adapt``/``evaluate_with_state`` to its resident
    #: workers, so a Lamarckian search may use it.  Learned-state trees must
    #: be picklable and small (Scale-RAE and PixelUMM pass adapter tensors by
    #: file).
    supports_learned_state = True
    #: ``*_many`` accept ``priorities``: the shared queue is filled highest
    #: first (longest-processing-time order), results stay in input order.
    supports_priorities = True

    @property
    def provenance(self) -> dict[str, Any]:
        value = self._provenance.to_dict()
        value["lifecycle"] = "persistent_until_close"
        value["deterministic_result_order"] = True
        return value

    @property
    def thread_limits(self) -> tuple[int, int]:
        """Per-worker (intra-op, inter-op) CPU thread caps in effect.

        Not part of :attr:`provenance` on purpose -- see
        :meth:`WorkerProvenance.to_dict`.
        """

        return self._thread_limits

    def _ensure_started(self) -> None:
        if self._closed:
            raise RuntimeError("MultiGPUEvaluator has been closed")
        if self._ready:
            return
        # Spawn cannot serialize a local lambda/closure.  Fail with an
        # actionable message before creating half of a worker pool.
        if self.evaluator_factory is not None and self.start_method == "spawn":
            import pickle

            try:
                pickle.dumps(self.evaluator_factory)
            except Exception as exc:
                raise TypeError(
                    "evaluator_factory must be picklable with start_method='spawn'; "
                    "use a module-level callable or start_method='fork' for a CPU test"
                ) from exc
        self._ctx = mp.get_context(self.start_method)
        self._results = self._ctx.Queue()
        self._shared = self._ctx.Queue()
        thread_limits = self._thread_limits
        print(
            f"[workers] {len(self.devices)} x {self.devices[0].split(':')[0]}: "
            f"{thread_limits[0]} CPU thread(s) and {thread_limits[1]} inter-op "
            f"thread(s) each (CPU budget {_cpu_budget()})",
            flush=True,
        )
        try:
            for index, device in enumerate(self.devices):
                command_queue = self._ctx.Queue()
                process = self._ctx.Process(
                    target=_worker_main,
                    args=(
                        index,
                        device,
                        command_queue,
                        self._results,
                        self.config,
                        self.prompt_split,
                        self.output_dir,
                        self.evaluator_factory,
                        thread_limits,
                        self._shared,
                    ),
                    name=f"loop-dit-evaluator-{device}",
                )
                process.start()
                self._queues.append(command_queue)
                self._workers.append(process)
        except BaseException:
            self._terminate_workers()
            raise

        failures: list[dict[str, Any]] = []
        try:
            for _ in self.devices:
                message = self._get_message()
                if message.get("kind") == "init_error":
                    failures.append(message)
                elif message.get("kind") != "ready":
                    failures.append(
                        {
                            "worker": message.get("worker"),
                            "error": f"unexpected worker startup message {message!r}",
                        }
                    )
        except BaseException:
            self._terminate_workers()
            raise
        if failures:
            self._terminate_workers()
            raise ParallelEvaluationError(
                "one or more evaluator workers failed to initialize",
                failures=failures,
            )
        self._ready = True

    def _get_message(self) -> dict[str, Any]:
        if self._results is None:
            raise RuntimeError("worker result queue is not initialized")
        deadline = time.monotonic() + self.worker_timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                dead = [
                    {"worker": i, "device": device, "exitcode": process.exitcode}
                    for i, (device, process) in enumerate(zip(self.devices, self._workers))
                    if not process.is_alive()
                ]
                raise ParallelEvaluationError(
                    "timed out waiting for evaluator worker",
                    failures=dead or [{"error": "result queue timeout"}],
                )
            try:
                return dict(self._results.get(timeout=min(1.0, remaining)))
            except queue.Empty:
                dead = [
                    {"worker": i, "device": device, "exitcode": process.exitcode}
                    for i, (device, process) in enumerate(zip(self.devices, self._workers))
                    if not process.is_alive()
                ]
                if dead:
                    raise ParallelEvaluationError(
                        "evaluator worker exited before returning a result",
                        failures=dead,
                    )

    def _dispatch(
        self,
        commands: Sequence[Mapping[str, Any]],
        priorities: Sequence[float] | None = None,
    ) -> tuple[Any, ...]:
        """Run ``commands`` on the pool and return their results in input order.

        Items go through one shared queue, so assignment is dynamic: the
        first free worker takes the next item.  ``priorities`` (one per
        command) only changes the order the queue is filled in, highest
        first; results are matched back by index, which keeps the returned
        order deterministic regardless of which device ran what.
        """

        values = tuple(commands)
        if not values:
            return ()
        order = list(range(len(values)))
        if priorities is not None:
            if len(priorities) != len(values):
                raise ValueError("priorities must have one entry per command")
            order.sort(key=lambda index: (-float(priorities[index]), index))
        self._ensure_started()
        assert self._results is not None
        assert self._shared is not None
        for index in order:
            payload = dict(values[index])
            payload["index"] = index
            self._shared.put(payload)

        ordered: list[Any | None] = [None] * len(values)
        seen: list[bool] = [False] * len(values)
        failures: list[dict[str, Any]] = []
        received = 0
        try:
            while received < len(values):
                message = self._get_message()
                kind = message.get("kind")
                if kind == "result":
                    index = int(message["index"])
                    if index < 0 or index >= len(values) or seen[index]:
                        failures.append({"error": f"invalid/duplicate worker result {message!r}"})
                    else:
                        ordered[index] = message.get("value")
                        seen[index] = True
                        received += 1
                elif kind == "error":
                    failures.append(message)
                    # A failed model/scorer can leave later queue entries in an
                    # undefined state (and an OOM worker may already be dead).
                    # Stop immediately and terminate the whole pool so callers
                    # receive a bounded, actionable error.
                    raise ParallelEvaluationError(
                        "one or more evaluator workers failed during evaluation",
                        failures=failures,
                    )
                else:
                    failures.append({"error": f"unexpected worker message {message!r}"})
        except BaseException:
            self._terminate_workers()
            raise
        if failures:
            self._terminate_workers()
            raise ParallelEvaluationError(
                "one or more evaluator workers failed during evaluation",
                failures=failures,
            )
        return tuple(ordered)

    def evaluate_many(self, genomes: Sequence[Any], context: Any) -> tuple[Any, ...]:
        """Evaluate all genomes in input order across the pool."""

        return self._dispatch(
            [
                {"kind": "evaluate", "genome": genome, "context": context}
                for genome in genomes
            ]
        )

    def evaluate_many_contexts(
        self, items: Sequence[tuple[Any, Any]]
    ) -> tuple[Any, ...]:
        """Evaluate ``(genome, context)`` pairs in input order across the pool.

        ``evaluate_many`` takes one shared context, which under variable-K
        search forces the caller to dispatch one K group at a time and leaves
        most workers idle.  Per-item contexts let a whole generation go out
        as one batch.
        """

        return self._dispatch(
            [
                {"kind": "evaluate", "genome": genome, "context": context}
                for genome, context in items
            ]
        )

    def evaluate_many_with_state(
        self,
        items: Sequence[tuple[Any, Any, Mapping[str, Any] | None]],
        priorities: Sequence[float] | None = None,
    ) -> tuple[Any, ...]:
        """Evaluate ``(genome, context, learned_state)`` triples in input order."""

        return self._dispatch(
            [
                {
                    "kind": "evaluate_state",
                    "genome": genome,
                    "context": context,
                    "state": dict(state or {}),
                }
                for genome, context, state in items
            ],
            priorities,
        )

    def evaluate_with_state(
        self, genome: Any, context: Any, state: Mapping[str, Any] | None = None
    ) -> Any:
        return self.evaluate_many_with_state(((genome, context, state),))[0]

    def adapt_many(
        self,
        jobs: Sequence[Mapping[str, Any]],
        priorities: Sequence[float] | None = None,
    ) -> tuple[Any, ...]:
        """Run every candidate's inner loop across the pool.

        Each job carries ``genome`` and ``context`` plus the keyword
        arguments of the evaluator's ``adapt`` hook (``parent_state``,
        ``steps``, ``learning_rate``, ...).
        """

        return self._dispatch(_job_commands("adapt", jobs), priorities)

    def adapt_evaluate_many(
        self,
        jobs: Sequence[Mapping[str, Any]],
        priorities: Sequence[float] | None = None,
    ) -> tuple[Any, ...]:
        """``adapt_many`` then ``evaluate_many_with_state``, one job per candidate.

        Each result is ``{"adapt": <adapt result>, "evaluate": <evaluation>}``.
        A candidate's scoring runs right after its inner loop on the same
        worker, so a generation has one barrier instead of two.
        """

        return self._dispatch(_job_commands("adapt_evaluate", jobs), priorities)

    def shared_gradient_many(
        self,
        jobs: Sequence[Mapping[str, Any]],
        priorities: Sequence[float] | None = None,
    ) -> tuple[Any, ...]:
        """Every shard of one shared-backbone step across the pool.

        Each job carries ``genome`` and ``context`` plus the keyword arguments
        of the evaluator's ``shared_gradient`` hook; gradients come back as
        file paths, so only small payloads cross the process boundary.
        """

        return self._dispatch(_job_commands("shared_gradient", jobs), priorities)

    def adapt(self, genome: Any, context: Any, **kwargs: Any) -> Any:
        return self.adapt_many(({"genome": genome, "context": context, **kwargs},))[0]

    def evaluate(self, genome: Any, context: Any) -> Any:
        """Single-genome protocol adapter."""

        return self.evaluate_many((genome,), context)[0]

    def evaluate_reference(
        self, steps: int, split: str = "train", seed_offset: int = 0
    ) -> Any:
        """Evaluate the dense no-loop reference on the requested step count.

        ``seed_offset`` must match the offset the candidates use on this split.
        A held-out baseline generated in the train seed block would be compared
        against candidates generated in a different one, making every paired
        delta meaningless.
        """

        from jello.genome.representation import LoopGenome

        num_blocks = int(getattr(self.config, "num_blocks", 0))
        if num_blocks <= 0 and isinstance(self.config, Mapping):
            num_blocks = int(self.config.get("num_blocks", self.config.get("evaluation", {}).get("num_blocks", 0)))
        if num_blocks <= 0:
            raise ValueError("config must provide a positive num_blocks for references")
        context_type = None
        try:
            from jello.search.evaluator import EvaluationContext as RunnerContext

            context_type = RunnerContext
        except Exception:
            pass
        if context_type is None:
            context = {
                "denoising_steps": int(steps),
                "split": split,
                "seed_offset": int(seed_offset),
            }
        else:
            context = context_type(
                denoising_steps=int(steps),
                split=split,
                seed_offset=int(seed_offset),
            )
        return self.evaluate(LoopGenome(num_blocks=num_blocks, loops=()), context)

    def _terminate_workers(self) -> None:
        for process in self._workers:
            if process.is_alive():
                process.terminate()
        for process in self._workers:
            process.join(timeout=5.0)
        # Undelivered commands are abandoned: with no reader left, joining a
        # feeder thread still blocked on a full pipe would hang forever and
        # hide the worker error being raised.
        for pending in (*self._queues, self._shared):
            if pending is not None:
                pending.cancel_join_thread()
        for command_queue in self._queues:
            try:
                command_queue.close()
                command_queue.join_thread()
            except (AttributeError, OSError):
                pass
        if self._results is not None:
            try:
                self._results.close()
                self._results.join_thread()
            except (AttributeError, OSError):
                pass
        if self._shared is not None:
            try:
                self._shared.close()
                self._shared.join_thread()
            except (AttributeError, OSError):
                pass
        self._workers.clear()
        self._queues.clear()
        self._results = None
        self._shared = None
        self._ready = False

    def close(self) -> None:
        """Stop workers and release their model/CUDA resources."""

        if self._closed:
            return
        if self._ready:
            for command_queue in self._queues:
                try:
                    command_queue.put({"kind": "close"})
                except Exception:
                    pass
            if self._shared is not None:
                for _ in self._workers:
                    try:
                        self._shared.put({"kind": "close"})
                    except Exception:
                        pass
            for process in self._workers:
                process.join(timeout=30.0)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5.0)
            for command_queue in self._queues:
                try:
                    command_queue.close()
                    command_queue.join_thread()
                except (AttributeError, OSError):
                    pass
            if self._results is not None:
                try:
                    self._results.close()
                    self._results.join_thread()
                except (AttributeError, OSError):
                    pass
            if self._shared is not None:
                try:
                    self._shared.close()
                    self._shared.join_thread()
                except (AttributeError, OSError):
                    pass
        else:
            self._terminate_workers()
        self._workers.clear()
        self._queues.clear()
        self._results = None
        self._shared = None
        self._ready = False
        self._closed = True

    shutdown = close

    def __enter__(self) -> "MultiGPUEvaluator":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - interpreter shutdown path
        try:
            self.close()
        except Exception:
            pass


# A shorter name is convenient for configs and preserves discoverability for
# callers that refer to the backend as a parallel evaluator.
ParallelEvaluator = MultiGPUEvaluator


__all__ = [
    "MultiGPUEvaluator",
    "ParallelEvaluator",
    "ParallelEvaluationError",
    "WorkerProvenance",
    "resolve_worker_threads",
]
