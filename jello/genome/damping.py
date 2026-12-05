"""Loop damping modes shared by the graph builders and the loop representation.

A looped segment ``g = B_b o ... o B_a`` executed ``K`` times can combine its
traversals in three ways.  Reading a residual block sequence as a forward Euler
step on a depth-indexed ODE, the modes differ in *where* the Euler step size
``alpha = 1 / K`` is applied:

``"none"``
    Naive ``g(x)^K``.  Each traversal feeds its full output into the next, so
    the hidden state travels ``K`` times the depth the un-looped forward pass
    would travel and the frozen downstream blocks receive an activation far
    outside their calibration.  This is what the search used before damping.

``"segment"``
    One damped sub-step per complete traversal::

        for k in 1..K:  x <- x + alpha * (g(x) - x)

    The endpoint moves one segment's worth regardless of ``K``, which is the
    invariant that keeps the downstream blocks in distribution.  This is the
    form taken from the training-free looped-transformer literature and the
    behaviour of every run recorded before ``loop_damping`` existed.

``"block"``
    One damped sub-step per *block*::

        for k in 1..K:  for i in a..b:  x <- x + alpha * (B_i(x) - x)

    Identical block-call count and the same total displacement as
    ``"segment"``; the step size is applied inside the segment rather than to
    its chord.  Two consequences motivate it as the default:

    * ``"segment"`` integrates ``g(x) - x``, the chord of an ``L``-block
      composition, as though it were one autonomous vector field.  Treating an
      ``L``-block step as a single Euler step carries an ``O(L^2)`` truncation
      term that ``K`` sub-steps reduce only to ``O(L^2 / K)``; damping per
      block integrates each block's own residual instead, leaving ``O(L / K)``.
    * A traversal under ``"segment"`` runs all ``L`` blocks at full strength
      before the blend applies, so with ``Lip(B_i) <= 1 + eps`` the ``K``
      damped traversals compose to ``exp(exp(L eps) - 1)``.  Under ``"block"``
      each sub-step has ``Lip <= 1 + eps / K`` and the whole loop composes to
      ``exp(L eps)`` -- the amplification of the un-looped segment itself.
      Raising ``K`` therefore buys stability along the span axis, which
      ``"segment"`` does not provide at any ``K``.

All three modes issue exactly the same number of block calls, so a mode change
is compute-neutral and only the value flowing between traversals differs.  At
``K = 1`` every mode degenerates to the ordinary forward pass.

One name collision is worth stating outright, because the older comments in
this repository use "block-mode" for the opposite thing.  ``"block"`` here
describes *what gets damped* (each block's own residual), not the recurrence
structure: a traversal still runs the whole segment in order, so ``K = 2`` over
``[a, b]`` executes ``a..b, a..b``.  Layer-mode recurrence -- repeating one
block ``K`` times before moving to the next, ``a, a, b, b`` -- is a different
scheme and is not what any mode here does.

``damped: bool`` is the legacy spelling and remains accepted everywhere a mode
is: ``True`` means :data:`SEGMENT` (what it did when it was written) and
``False`` means :data:`NONE`.  Old schedule JSON therefore keeps reproducing
the semantics it was recorded under, while anything that specifies neither
gets :data:`DEFAULT_LOOP_DAMPING`.
"""

from __future__ import annotations

from typing import Any


BLOCK = "block"
SEGMENT = "segment"
NONE = "none"

#: Every accepted mode, in decreasing order of how much structure it preserves.
LOOP_DAMPING_MODES: tuple[str, ...] = (BLOCK, SEGMENT, NONE)

#: Mode used when a caller specifies neither ``loop_damping`` nor ``damped``.
DEFAULT_LOOP_DAMPING = BLOCK

#: Mode that the legacy ``damped=True`` flag selects.
LEGACY_DAMPED_MODE = SEGMENT

#: Mode that the legacy ``damped=False`` flag selects.
LEGACY_UNDAMPED_MODE = NONE

_ALIASES: dict[str, str] = {
    BLOCK: BLOCK,
    "per_block": BLOCK,
    "per-block": BLOCK,
    SEGMENT: SEGMENT,
    "per_segment": SEGMENT,
    "per-segment": SEGMENT,
    "traversal": SEGMENT,
    NONE: NONE,
    "off": NONE,
    "naive": NONE,
    "false": NONE,
}


def normalize_loop_damping(
    loop_damping: Any = None,
    *,
    damped: Any = None,
    default: str = DEFAULT_LOOP_DAMPING,
) -> str:
    """Resolve a damping mode from the canonical and legacy spellings.

    ``loop_damping`` wins when both are given, but a legacy ``damped`` that
    disagrees with it is rejected rather than silently ignored: a call site
    that still forwards a stale ``damped=True`` alongside a new mode is a
    wiring bug, and a run whose schedule does not match its config is exactly
    the failure this setting exists to make visible.

    Passing neither returns ``default``, so a caller that has not been updated
    picks up :data:`DEFAULT_LOOP_DAMPING` rather than a mode frozen at the time
    its signature was written.
    """

    resolved: str | None = None
    if loop_damping is not None:
        if isinstance(loop_damping, bool):
            raise TypeError(
                "loop_damping must be a mode name, not a bool; pass damped= "
                "for the legacy flag"
            )
        key = str(loop_damping).strip().lower()
        if key not in _ALIASES:
            raise ValueError(
                f"unknown loop_damping {loop_damping!r}; expected one of "
                f"{list(LOOP_DAMPING_MODES)}"
            )
        resolved = _ALIASES[key]

    if damped is not None:
        if not isinstance(damped, bool):
            raise TypeError(
                f"damped must be a bool, got {type(damped).__name__}; pass "
                "loop_damping= for a mode name"
            )
        legacy = LEGACY_DAMPED_MODE if damped else LEGACY_UNDAMPED_MODE
        if resolved is not None and resolved != legacy:
            raise ValueError(
                f"conflicting damping settings: loop_damping={resolved!r} and "
                f"damped={damped!r} (which means {legacy!r}); pass only one"
            )
        resolved = legacy

    if resolved is None:
        resolved = _ALIASES.get(str(default).strip().lower(), None)
        if resolved is None:
            raise ValueError(
                f"unknown default loop damping {default!r}; expected one of "
                f"{list(LOOP_DAMPING_MODES)}"
            )
    return resolved


def legacy_damped_flag(loop_damping: str) -> bool:
    """Best-effort ``damped`` bool for a mode, for compatibility payloads.

    ``"block"`` and ``"segment"`` both report ``True``: a reader that only
    understands the flag should know the loop is damped.  Which of the two it
    is can only be recovered from ``loop_damping``, so anything that needs the
    distinction must read that field.
    """

    return normalize_loop_damping(loop_damping) != NONE


__all__ = [
    "BLOCK",
    "DEFAULT_LOOP_DAMPING",
    "LEGACY_DAMPED_MODE",
    "LEGACY_UNDAMPED_MODE",
    "LOOP_DAMPING_MODES",
    "NONE",
    "SEGMENT",
    "legacy_damped_flag",
    "normalize_loop_damping",
]
