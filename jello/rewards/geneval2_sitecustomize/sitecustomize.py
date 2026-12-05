"""Loaded automatically by the GenEval 2 scorer processes ``scripts/eval_geneval2.py`` starts.

The wrapper puts this directory first on the subprocesses' ``PYTHONPATH`` (opt out
with ``--official-patch-embed``), so the official, unmodified ``evaluation.py``
runs Qwen3-VL's vision patch embed as the equivalent matmul.  See
``jello/rewards/qwen3vl_fast_patch_embed.py``.  Nothing is imported until
the Qwen3-VL modeling module itself is.
"""

import importlib.util
import sys
from pathlib import Path

try:
    _path = Path(__file__).resolve().parents[1] / "qwen3vl_fast_patch_embed.py"
    _spec = importlib.util.spec_from_file_location("_jello_qwen3vl_fast_patch_embed", _path)
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    _module.install_on_import()
except Exception as exc:  # noqa: BLE001 - never break the scorer; eval_geneval2.py warns on a missing marker
    print(f"[qwen3vl-fast-patch-embed] NOT installed: {exc!r}", file=sys.stderr, flush=True)
