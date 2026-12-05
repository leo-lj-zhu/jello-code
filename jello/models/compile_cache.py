"""Local torch.compile caches for the Scale-RAE wrapper."""

from __future__ import annotations

import os
from pathlib import Path

# Inductor and Triton read these at import/compile time, so they must be set
# before the first ``torch.compile`` call in a process -- and, because workers
# inherit ``os.environ`` across ``spawn``, before the workers are created.
INDUCTOR_CACHE_ENV = "TORCHINDUCTOR_CACHE_DIR"
TRITON_CACHE_ENV = "TRITON_CACHE_DIR"

# Name of the portable Mega-Cache blob inside the cache directory.
ARTIFACT_FILENAME = "mega_cache.bin"

# Sub-directories so the two caches stay separable when we tar the tree.
_INDUCTOR_SUBDIR = "inductor"
_TRITON_SUBDIR = "triton"


def configure_cache_dir(cache_dir: str | os.PathLike[str]) -> Path:
    """Point Inductor and Triton at ``cache_dir`` and create the tree.

    Returns the resolved directory.  Safe to call repeatedly; callers that
    spawn workers should call this in the parent so the children inherit the
    variables.
    """

    root = Path(cache_dir).expanduser().resolve()
    inductor = root / _INDUCTOR_SUBDIR
    triton = root / _TRITON_SUBDIR
    inductor.mkdir(parents=True, exist_ok=True)
    triton.mkdir(parents=True, exist_ok=True)
    os.environ[INDUCTOR_CACHE_ENV] = str(inductor)
    os.environ[TRITON_CACHE_ENV] = str(triton)
    return root


def artifact_path(cache_dir: str | os.PathLike[str]) -> Path:
    return Path(cache_dir).expanduser().resolve() / ARTIFACT_FILENAME


def save_artifacts(cache_dir: str | os.PathLike[str]) -> Path | None:
    """Serialise this process's compiled artifacts to a portable blob.

    Returns the written path, or ``None`` when nothing has been compiled yet
    or the running torch has no Mega-Cache API.  Both are non-fatal: the
    filesystem caches remain valid for this host regardless.
    """

    import torch

    saver = getattr(torch.compiler, "save_cache_artifacts", None)
    if saver is None:  # pragma: no cover - torch < 2.6
        return None

    result = saver()
    if not result:
        return None
    # torch returns ``(bytes, cache_info)``; older points returned just bytes.
    payload = result[0] if isinstance(result, tuple) else result
    if not payload:
        return None

    target = artifact_path(cache_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    return target


def load_artifacts(cache_dir: str | os.PathLike[str]) -> bool:
    """Populate the compile caches from a previously saved blob.

    Returns ``True`` when a blob was found and accepted.  A stale blob (built
    for another GPU, torch, or Triton version) is ignored by torch rather than
    raising, which correctly degrades to a cold compile.
    """

    import torch

    loader = getattr(torch.compiler, "load_cache_artifacts", None)
    if loader is None:  # pragma: no cover - torch < 2.6
        return False

    source = artifact_path(cache_dir)
    if not source.is_file():
        return False

    payload = source.read_bytes()
    if not payload:
        return False
    try:
        info = loader(payload)
    except Exception:
        # A mismatched blob must never take the run down; the compile simply
        # happens from scratch and a fresh blob is written at the end.
        return False
    # torch does not raise on a corrupt or foreign blob -- it logs a warning
    # and returns None.  Without this check a stale cache would be reported as
    # a hit and the (real) cold compile would look like a cache failure.
    return info is not None
