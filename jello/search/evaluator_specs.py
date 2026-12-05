"""Evaluator selection shared by the single-process and multi-GPU runners.

``runner.build_evaluator`` and ``parallel._default_factory`` share this one
selection rule, so an experiment that is not a Diffusers-style text-to-image
model can be plugged in without touching either.  An evaluator kind is
either

* a built-in name (``dummy``/``real``/a registered model family), or
* a dotted factory spec ``"package.module:callable"``, or
* a short alias registered in :data:`EVALUATOR_SPECS`, which maps to such a
  spec and is resolved lazily, so naming an out-of-tree evaluator in a
  config costs no import until that config is actually run.

A factory is called with ``(config)``, ``(config, prompt_split)`` or
``(config, prompt_split, output_dir)`` -- whichever its signature accepts,
matching the worker-factory contract in
:mod:`jello.search.parallel`.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any, Callable


#: Short names for evaluators that live outside this package.  The value is a
#: ``"module:callable"`` spec; nothing is imported until it is resolved.
EVALUATOR_SPECS: Mapping[str, str] = {
}

DUMMY_KINDS = frozenset({"dummy", "synthetic", "smoke", "proxy"})
REAL_KINDS = frozenset({"real", "diffusion", "model"})


def is_dummy_kind(kind: Any) -> bool:
    """Whether ``kind`` selects the model-free smoke evaluator."""

    return str(kind).strip().lower() in DUMMY_KINDS


def evaluator_spec(kind: Any) -> str | None:
    """Return the dotted factory spec for ``kind``, or ``None``.

    ``None`` means "not an external evaluator": the caller falls back to its
    built-in dummy/diffusion selection.
    """

    key = str(kind).strip()
    if not key:
        return None
    lowered = key.lower()
    if lowered in DUMMY_KINDS or lowered in REAL_KINDS:
        return None
    if lowered in EVALUATOR_SPECS:
        return EVALUATOR_SPECS[lowered]
    if ":" in key:
        return key
    return None


def load_factory(spec: str) -> Callable[..., Any]:
    """Import a ``"module:callable"`` spec and return the callable."""

    module_name, _, attribute = str(spec).partition(":")
    if not module_name or not attribute:
        raise ValueError(f"evaluator spec must be 'module:callable', got {spec!r}")
    module = importlib.import_module(module_name)
    target: Any = module
    for part in attribute.split("."):
        target = getattr(target, part)
    if not callable(target):
        raise TypeError(f"evaluator spec {spec!r} does not name a callable")
    return target


class EvaluatorSpecFactory:
    """Picklable worker factory for a dotted evaluator spec.

    ``MultiGPUEvaluator`` sends its factory to a spawned child process, so
    the factory must be picklable: a module-level class holding the spec
    string is, while a closure over an imported callable is not reliably so.
    """

    __slots__ = ("spec",)

    def __init__(self, spec: str) -> None:
        self.spec = str(spec)

    def __call__(
        self, config: Any, prompt_split: Any = None, output_dir: Any = None
    ) -> Any:
        from jello.search.parallel import _call_factory

        return _call_factory(load_factory(self.spec), config, prompt_split, output_dir)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"EvaluatorSpecFactory({self.spec!r})"


def build_external_evaluator(
    kind: Any,
    config: Any,
    *,
    prompt_split: Any = None,
    output_dir: Any = None,
) -> Any | None:
    """Build the evaluator named by ``kind``, or return ``None``.

    ``None`` keeps the caller's built-in selection in charge; it is not an
    error.
    """

    spec = evaluator_spec(kind)
    if spec is None:
        return None
    return EvaluatorSpecFactory(spec)(config, prompt_split, output_dir)


__all__ = [
    "DUMMY_KINDS",
    "EVALUATOR_SPECS",
    "EvaluatorSpecFactory",
    "REAL_KINDS",
    "build_external_evaluator",
    "evaluator_spec",
    "is_dummy_kind",
    "load_factory",
]
