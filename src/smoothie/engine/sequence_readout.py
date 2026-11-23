"""One centered 16-frame window per frame.

The window for frame t contains the eight frames before it and the seven
frames after it. Its output is stored only at t. A frame without that full
window is left undefined, and a pair is scored only when both ends are defined.
"""

from __future__ import annotations

import numpy as np

from smoothie.metrics.common import l2_normalize_rows

WIDTH = 16
CENTER = WIDTH // 2
LONG_OFFSET = 18


def centered_starts(count: int) -> list[tuple[int, int]]:
    last = count - (WIDTH - CENTER)
    if last < CENTER:
        return []
    return [(index, index - CENTER) for index in range(CENTER, last + 1)]


def apply_filter(window: np.ndarray, weights: np.ndarray) -> np.ndarray:
    vector = np.asarray(weights, dtype=np.float64) @ np.asarray(window, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        return np.zeros(window.shape[1], dtype=np.float64)
    return vector / norm


def centered_readouts(features: np.ndarray, learned: np.ndarray, quadratic: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Return representations aligned to ``features`` and a valid-frame mask.

    ``features`` must already be one contiguous object or spin run. Gaps are
    the caller's responsibility.
    """
    unit = l2_normalize_rows(np.asarray(features, dtype=np.float64))
    valid = np.zeros(len(unit), dtype=bool)
    output = {name: np.zeros_like(unit) for name in ("frozen", "quadratic", "learned")}
    for index, start in centered_starts(len(unit)):
        window = unit[start : start + WIDTH]
        if window.shape[0] != WIDTH:
            raise RuntimeError("centered window was clipped")
        valid[index] = True
        output["frozen"][index] = unit[index]
        output["quadratic"][index] = apply_filter(window, quadratic)
        output["learned"][index] = apply_filter(window, learned)
        if not np.allclose(output["frozen"][index], window[CENTER]):
            raise RuntimeError("frozen frame is not the center of its own window")
    return output, valid
