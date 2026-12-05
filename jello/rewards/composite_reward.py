"""HPSv3 + weighted Soft-TIFA outer fitness on the same images.

Per image the reward is ``HPSv3 mu + weight * Soft-TIFA``, so a candidate's
mean is ``mean HPSv3 + weight * mean Soft-TIFA``.  Soft-TIFA alone was reward
hacked on PixelUMM (patch mosaics, isolated objects on plain backgrounds:
+0.04 Soft-TIFA at -4 to -6 HPSv3); HPSv3 in the same sum prices that out.
``weight`` 25 values a 0.04 Soft-TIFA gain (the MiniT2I gap to Best-of-N/PSP
on the targeted GenEval 2 skills) at one HPSv3 point.

Both judges run as they would alone (their own processes when a separate
interpreter is configured); ``last_components`` records both per-image scores
and the Soft-TIFA atoms so either objective can be recovered from the records.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

NAME = "HPSv3+Soft-TIFA"


def is_hpsv3_soft_tifa(name: str) -> bool:
    key = str(name).strip().lower().replace(" ", "")
    return key in {"hpsv3+soft-tifa", "hpsv3+soft_tifa", "hpsv3+softtifa"}


class WeightedHPSv3SoftTIFA:
    """``score_many`` over two judges: ``hpsv3 + weight * soft_tifa``."""

    def __init__(self, hpsv3: Any, soft_tifa: Any, *, weight: float) -> None:
        weight = float(weight)
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("composite Soft-TIFA weight must be a positive finite number")
        self.hpsv3 = hpsv3
        self.soft_tifa = soft_tifa
        self.weight = weight
        self.last_components: list[dict[str, Any]] = []

    def score_many(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        self.last_components = []
        if not pairs:
            return []
        hps = [float(s) for s in self.hpsv3.score_many(pairs)]
        tifa = [float(s) for s in self.soft_tifa.score_many(pairs)]
        if len(hps) != len(pairs) or len(tifa) != len(pairs):
            raise ValueError("composite judges returned the wrong number of scores")
        atoms = list(getattr(self.soft_tifa, "last_components", []) or [])
        if len(atoms) != len(pairs):
            atoms = [{} for _ in pairs]
        self.last_components = [
            {"hpsv3": h, "soft_tifa": t, "soft_tifa_atoms": a.get("atom_scores")}
            for h, t, a in zip(hps, tifa, atoms)
        ]
        return [h + self.weight * t for h, t in zip(hps, tifa)]

    def close(self) -> None:
        for judge in (self.hpsv3, self.soft_tifa):
            close = getattr(judge, "close", None)
            if callable(close):
                close()


__all__ = ["NAME", "WeightedHPSv3SoftTIFA", "is_hpsv3_soft_tifa"]
