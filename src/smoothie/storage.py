"""How training weights and feature caches are written.

The newest weights go to last. A separate best file is kept only when an
earlier step was better, so the final epoch is not stored a second time.
Metrics for the other epochs stay in the json or jsonl log.

A feature cache is written to a temporary file and renamed into place.
Replacing the name leaves any other hard link or the target of a symlink
unchanged. Opening an existing cache with truncate would not.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np


def epoch_weight_epochs(checkpoint_epochs, retain_intermediate: bool) -> set[int]:
    """Epochs that need their own weight file.

    The final epoch is already stored as last.pt, so it is not included.
    """
    marked = {int(epoch) for epoch in checkpoint_epochs}
    if not marked:
        return set()
    final = max(marked)
    if not retain_intermediate:
        return set()
    return marked - {final}


def ensure_free_bytes(required: int, purpose: str, path: Path | str = "/") -> int:
    free = shutil.disk_usage(path).free
    if required < 0:
        raise ValueError("required free space cannot be negative")
    if free < required:
        raise RuntimeError(
            f"{purpose} needs at least {required / 1e9:.2f} GB free. {free / 1e9:.2f} GB is available."
        )
    return free


def published_path(root: Path, *parts: str) -> Path:
    """Research weights live under weights/published, not in /tmp."""
    path = Path(root) / "weights" / "published"
    for part in parts:
        path = path / part
    legacy = Path("/tmp")
    for part in parts:
        legacy = legacy / part
    if path.exists():
        return path
    if legacy.exists():
        return legacy
    raise FileNotFoundError(f"Missing published weights at {path}. Also looked at {legacy}.")


def keep_best_and_last(save, last: Path, best: Path, is_best: bool) -> Path:
    """Save the newest weights once. Copy the previous best aside only when it would be overwritten."""
    last = Path(last)
    best = Path(best)
    if is_best:
        save(last)
        if best.exists() and best.resolve() != last.resolve():
            best.unlink()
        return last
    if not best.exists():
        if not last.exists():
            raise FileNotFoundError(f"Cannot preserve the best checkpoint before replacing {last}")
        best.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(last, best)
    save(last)
    return best


def exclusive_memmap(path: Path, dtype, shape):
    path = Path(path)
    partial = path.with_name(path.name + ".partial")
    if partial.exists():
        partial.unlink()
    array = np.lib.format.open_memmap(partial, mode="w+", dtype=dtype, shape=shape)
    return array, partial


def publish_memmap(array, partial: Path, path: Path) -> None:
    array.flush()
    os.replace(partial, Path(path))
