"""Qwen3-VL's vision patch embed as the equivalent matmul (the GenEval 2 / Soft-TIFA judge).

``Qwen3VLVisionPatchEmbed`` is a ``Conv3d`` whose kernel equals its stride, i.e. a
linear map of each flattened (C, T, P, P) patch.  In bf16 that Conv3d takes a slow
cuDNN path on every GPU we have measured (RTX 5090 ~1.9 s/call, A100, H100 PCIe
31 s/prompt), which is nearly all of the judge's time.  The same weights applied
with ``F.linear`` give a 14-70x faster judge; outputs differ only by bf16
rounding (validated on 22 official questions: mean |dprob| 0.004).

Used in two places, so both always run the same computation:

* ``jello/rewards/soft_tifa_reward.py`` (in-process Soft-TIFA reward);
* ``scripts/eval_geneval2.py`` (official ``evaluation.py`` subprocesses), through
  ``jello/rewards/geneval2_sitecustomize/sitecustomize.py``, which calls
  :func:`install_on_import`.

Only torch is imported here (lazily), never the ``experiments`` package, so the
sitecustomize can load this file by path inside the separate GenEval 2 venv.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import sys
from typing import Any

MODULE = "transformers.models.qwen3_vl.modeling_qwen3_vl"
#: Printed to stderr when the patch is installed; ``eval_geneval2.py`` checks
#: each scorer log for it.
MARKER = "[qwen3vl-fast-patch-embed] installed"


def linear_patch_embed(proj: Any, hidden_states: Any) -> Any:
    """``proj`` (kernel == stride Conv3d) applied to flattened patches as a matmul."""

    import torch.nn.functional as F

    weight = proj.weight
    flat = hidden_states.reshape(-1, weight[0].numel()).to(weight.dtype)
    return F.linear(flat, weight.reshape(weight.shape[0], -1), proj.bias)


def _forward(self: Any, hidden_states: Any) -> Any:
    return linear_patch_embed(self.proj, hidden_states).view(-1, self.embed_dim)


_forward._jello_linear_patch_embed = True  # type: ignore[attr-defined]


def patch_module(module: Any) -> bool:
    """Replace ``Qwen3VLVisionPatchEmbed.forward`` in ``module``; False if already done."""

    cls = module.Qwen3VLVisionPatchEmbed
    if getattr(cls.forward, "_jello_linear_patch_embed", False):
        return False
    cls.forward = _forward
    print(MARKER, file=sys.stderr, flush=True)
    return True


class _PatchOnImport(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Patches the Qwen3-VL modeling module right after it is first imported."""

    def find_spec(self, fullname, path, target=None):
        if fullname != MODULE:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        self._wrapped = spec.loader
        spec.loader = self
        return spec

    def create_module(self, spec):
        return self._wrapped.create_module(spec)

    def exec_module(self, module):
        self._wrapped.exec_module(module)
        patch_module(module)


def install_on_import() -> None:
    """Patch now if the module is loaded, else as soon as it is imported."""

    if MODULE in sys.modules:
        patch_module(sys.modules[MODULE])
        return
    if not any(isinstance(finder, _PatchOnImport) for finder in sys.meta_path):
        sys.meta_path.insert(0, _PatchOnImport())
