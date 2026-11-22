"""Shared feature geometry. Metrics L2-normalize internally."""

from __future__ import annotations

import numpy as np


def l2_normalize_rows(features: np.ndarray) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"expected (N, D), got {matrix.shape}")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    normalized = np.zeros_like(matrix)
    np.divide(matrix, norms, out=normalized, where=norms > 0)
    return normalized


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.sum(left * right, axis=-1)


def cosine_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return 1.0 - cosine_similarity(left, right)
