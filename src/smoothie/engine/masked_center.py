"""5-frame masked-center geometry.

Neighbors are exactly two steps on either side of the anchor. A missing
azimuth is not replaced by a later frame, and a non-closed spin does not wrap.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.optimize import minimize

from smoothie.data.abo import ROI_AZIMUTHS
from smoothie.metrics.common import l2_normalize_rows

NEIGHBOR_OFFSETS = (-2, -1, 1, 2)
PAIR_INDEX = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
CENTER_BLEND = 0.75
NEIGHBOR_BLEND = 0.25
FIXED_INITIAL = np.asarray([1, 1, 12, 1, 1], dtype=np.float64) / 16.0
MOVING_AVERAGE = np.full(5, 1.0 / 5.0)
QUADRATIC = np.asarray([-3, 12, 17, 12, -3], dtype=np.float64) / 35.0
FROZEN_WEIGHTS = np.asarray([0.0, 0.0, 1.0, 0.0, 0.0])


def learning_rate(step: int, total: int = 1000, warmup: int = 50, base: float = 1e-3, floor: float = 1e-4) -> float:
    """Linear warm-up, then cosine from the base rate down to the floor."""
    if step < 0 or step >= total:
        raise ValueError(f"step {step} is outside 0..{total - 1}")
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup - 1, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return floor + (base - floor) * cosine


def window_neighbors(center: int, closed: bool, available: set[int]) -> tuple[int, int, int, int] | None:
    """Return t-2, t-1, t+1, t+2 when every step exists and none is an ROI view."""
    center = int(center)
    if center in ROI_AZIMUTHS or center not in available:
        return None
    found = []
    for offset in NEIGHBOR_OFFSETS:
        azimuth = center + int(offset)
        if closed:
            azimuth %= 72
        elif azimuth < 0 or azimuth > 71:
            return None
        if azimuth not in available or azimuth in ROI_AZIMUTHS or azimuth == center:
            return None
        found.append(int(azimuth))
    if len(set(found)) != 4:
        return None
    return tuple(found)  # type: ignore[return-value]


def pairwise_distances(neighbors: np.ndarray) -> np.ndarray:
    """Six cosine distances in a fixed pair order. Neighbors are unit rows."""
    rows = np.asarray(neighbors, dtype=np.float64)
    if rows.shape != (4, 768):
        raise ValueError(f"expected four 768-d neighbors, got {rows.shape}")
    return np.asarray([1.0 - float(np.dot(rows[left], rows[right])) for left, right in PAIR_INDEX], dtype=np.float64)


def distance_statistics(samples: np.ndarray) -> dict[str, list[float]]:
    matrix = np.asarray(samples, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != 6 or len(matrix) == 0:
        raise ValueError("statistics need at least one 6-d distance row")
    deviation = matrix.std(axis=0)
    deviation = np.maximum(deviation, 1e-6)
    return {"mean": matrix.mean(axis=0).tolist(), "std": deviation.tolist(), "n": int(len(matrix))}


def normalize_distances(samples: np.ndarray, stats: dict) -> np.ndarray:
    mean = np.asarray(stats["mean"], dtype=np.float64)
    deviation = np.asarray(stats["std"], dtype=np.float64)
    return (np.asarray(samples, dtype=np.float64) - mean) / deviation


def blend_from_neighbor_weights(weights: np.ndarray) -> np.ndarray:
    """Map four neighbor weights to [t-2, t-1, t, t+1, t+2] with a 0.75 center."""
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (4,):
        raise ValueError(f"expected 4 neighbor weights, got {weights.shape}")
    scale = NEIGHBOR_BLEND
    return np.asarray(
        [scale * weights[0], scale * weights[1], CENTER_BLEND, scale * weights[2], scale * weights[3]],
        dtype=np.float64,
    )


def apply_five(center: np.ndarray, neighbors: np.ndarray, weights: np.ndarray) -> np.ndarray:
    mixed = (
        weights[0] * neighbors[0]
        + weights[1] * neighbors[1]
        + weights[2] * center
        + weights[3] * neighbors[2]
        + weights[4] * neighbors[3]
    )
    return l2_normalize_rows(mixed.reshape(1, -1))[0]


def prediction_loss(neighbors: torch.Tensor, weights: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    """Mean squared error of the unnormalized neighbor mixture against the center."""
    if neighbors.ndim != 3 or weights.ndim != 2:
        raise ValueError("neighbors are (N, 4, D) and weights are (N, 4)")
    prediction = (weights.unsqueeze(-1) * neighbors).sum(dim=1)
    residual = prediction - center.detach()
    return residual.square().sum(dim=-1).mean()


def fit_global_weights(neighbors: np.ndarray, centers: np.ndarray) -> dict:
    """Nonnegative 4-vector summing to one, fit by the same center MSE."""
    matrix = np.asarray(neighbors, dtype=np.float64)
    target = np.asarray(centers, dtype=np.float64)
    if matrix.ndim != 3 or matrix.shape[1:] != (4, 768) or target.shape != (len(matrix), 768):
        raise ValueError("global fit expects (N, 4, 768) neighbors and (N, 768) centers")

    def objective(weights: np.ndarray) -> tuple[float, np.ndarray]:
        prediction = np.einsum("njd,j->nd", matrix, weights)
        residual = prediction - target
        loss = float(np.mean(np.sum(residual * residual, axis=1)))
        gradient = (2.0 / len(matrix)) * np.einsum("nd,njd->j", residual, matrix)
        return loss, gradient

    result = minimize(
        objective,
        np.full(4, 0.25),
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * 4,
        constraints=({"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0, "jac": lambda _weights: np.ones(4)}),
        options={"maxiter": 200, "ftol": 1e-12},
    )
    weights = np.clip(result.x, 0.0, None)
    weights = weights / weights.sum()
    final, _gradient = objective(weights)
    uniform, _uniform_gradient = objective(np.full(4, 0.25))
    return {
        "weights": weights.tolist(),
        "loss": final,
        "uniform_loss": uniform,
        "success": bool(result.success),
        "n": int(len(matrix)),
    }
