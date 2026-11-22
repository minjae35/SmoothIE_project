"""DAVIS 2017 geometry on synthetic or sealed official validation shots.

Motion bins use full-scene flow magnitude divided by the image diagonal.
Distances are frame lags. They are not rotation angles or identity scores.
"""

from __future__ import annotations

import numpy as np

OFFICIAL_VAL_SEQUENCES = 30


def normalized_flow(magnitude: float, height: int, width: int) -> float:
    diagonal = float(np.hypot(height, width))
    if diagonal <= 0:
        raise ValueError("image diagonal must be positive")
    return float(magnitude) / diagonal


def motion_tertiles(values: list[float]) -> tuple[float, float]:
    if len(values) < 3:
        raise ValueError("tertiles need at least three motion values")
    low, high = np.quantile(np.asarray(values, dtype=np.float64), [1.0 / 3.0, 2.0 / 3.0])
    return float(low), float(high)


def motion_bin(value: float, low: float, high: float) -> str:
    if value <= low:
        return "low"
    if value <= high:
        return "moderate"
    return "high"


def adjacent_shot_pairs(shots: list[list[dict]]) -> list[tuple[dict, dict]]:
    """Stride-1 pairs that stay inside a shot."""
    pairs = []
    for frames in shots:
        for index in range(len(frames) - 1):
            pairs.append((frames[index], frames[index + 1]))
    return pairs


def assert_davis_open(protocol: dict) -> None:
    if protocol.get("split") != "val":
        raise RuntimeError("DAVIS evaluation accepts the official validation split only")
    if protocol.get("official") and not protocol.get("final_unlocked"):
        raise RuntimeError("DAVIS official validation is sealed until final evaluation")
    if protocol.get("official") and protocol.get("n_sequences") != OFFICIAL_VAL_SEQUENCES:
        raise RuntimeError("DAVIS uses the 30 official validation sequences")
