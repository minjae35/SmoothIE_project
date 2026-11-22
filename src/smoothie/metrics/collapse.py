"""Normalized effective rank of the feature covariance."""

from __future__ import annotations

import numpy as np

from smoothie.metrics.common import l2_normalize_rows


def collapse_stats(features: np.ndarray) -> dict[str, float]:
    """Return normalized effective rank and mean per-dimension variance.

    Sample covariance is centered, so its rank is at most ``min(n - 1, d)``.
    A constant representation has zero variance and rank 0, not NaN.
    """
    normalized = l2_normalize_rows(features)
    n_samples, dim = normalized.shape
    if n_samples < 2:
        return {
            "normalized_effective_rank": 0.0,
            "effective_rank": 0.0,
            "mean_variance": 0.0,
            "max_rank": 0.0,
        }

    centered = normalized - normalized.mean(axis=0, keepdims=True)
    variance = np.mean(centered ** 2, axis=0) * (n_samples / (n_samples - 1))
    mean_variance = float(np.mean(variance))
    max_rank = float(min(n_samples - 1, dim))
    # Exact constants leave only solver noise. Total variance of zero is a
    # complete collapse: the entropy statistic stays undefined.
    if (not np.isfinite(mean_variance)) or mean_variance <= 1e-8:
        return {
            "collapsed": True,
            "normalized_effective_rank": None,
            "effective_rank": None,
            "entropy": None,
            "mean_variance": 0.0 if mean_variance <= 1e-8 else mean_variance,
            "max_rank": max_rank,
        }

    covariance = (centered.T @ centered) / (n_samples - 1)
    eigenvalues = np.linalg.eigvalsh(covariance)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    largest = float(eigenvalues.max()) if len(eigenvalues) else 0.0
    if largest > 0.0:
        eigenvalues[eigenvalues < 1e-8 * largest] = 0.0
    weight = float(np.sum(eigenvalues))
    if weight <= 0.0:
        return {
            "collapsed": True,
            "normalized_effective_rank": None,
            "effective_rank": None,
            "entropy": None,
            "mean_variance": 0.0,
            "max_rank": max_rank,
        }
    probabilities = eigenvalues / weight
    positive = probabilities > 0
    entropy = float(-np.sum(probabilities[positive] * np.log(probabilities[positive])))
    rank = float(np.exp(entropy))
    return {
        "collapsed": False,
        "normalized_effective_rank": rank / dim,
        "effective_rank": rank,
        "entropy": entropy,
        "mean_variance": weight / dim,
        "max_rank": max_rank,
    }
