"""16-view quadratic targets on consecutive azimuth runs.

The fit is the existing quadratic_sequence. A target is kept only where the
centered window has eight frames before it and seven after it, then the
fitted vector is L2-normalized.
"""

from __future__ import annotations

import numpy as np

from smoothie.metrics.common import l2_normalize_rows

WIDTH = 16


def consecutive_runs(azimuths: np.ndarray) -> list[np.ndarray]:
    if len(azimuths) == 0:
        return []
    runs = []
    start = 0
    values = np.asarray(azimuths)
    for index in range(1, len(values)):
        if int(values[index] - values[index - 1]) != 1:
            runs.append(np.arange(start, index))
            start = index
    runs.append(np.arange(start, len(values)))
    return runs


def design_poly(count: int) -> np.ndarray:
    position = np.linspace(-1.0, 1.0, count)
    return np.stack([np.ones(count), position, position ** 2], axis=1)


def quadratic_sequence(features: np.ndarray, width: int = WIDTH) -> np.ndarray:
    """Same centered fit as the sequence baseline, including its edge shift."""
    count = len(features)
    if count < 3:
        return features.copy()
    if count < width:
        basis = design_poly(count)
        return basis @ (np.linalg.pinv(basis) @ features)
    basis = design_poly(width)
    inverter = np.linalg.pinv(basis)
    output = np.empty_like(features)
    for index in range(count):
        start = min(max(0, index - width // 2), count - width)
        fitted = basis @ (inverter @ features[start : start + width])
        output[index] = fitted[index - start]
    return output


def valid_centered_mask(azimuths: np.ndarray, width: int = WIDTH) -> np.ndarray:
    mask = np.zeros(len(azimuths), dtype=bool)
    before = width // 2
    after = width - before - 1
    for run in consecutive_runs(azimuths):
        if len(run) < width:
            continue
        for local in range(before, len(run) - after):
            mask[int(run[local])] = True
    return mask


def quadratic_targets(features: np.ndarray, azimuths: np.ndarray, width: int = WIDTH) -> tuple[np.ndarray, np.ndarray]:
    """Fit each consecutive run and keep full centered windows only."""
    unit = l2_normalize_rows(features)
    targets = np.zeros_like(unit)
    valid = valid_centered_mask(azimuths, width)
    for run in consecutive_runs(azimuths):
        if len(run) < width:
            continue
        fitted = quadratic_sequence(unit[run], width)
        for local, index in enumerate(run):
            if not valid[int(index)]:
                continue
            norm = float(np.linalg.norm(fitted[local]))
            if norm <= 1e-12:
                valid[int(index)] = False
                continue
            targets[int(index)] = fitted[local] / norm
    return targets, valid
