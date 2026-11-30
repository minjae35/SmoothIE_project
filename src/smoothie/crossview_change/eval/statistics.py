"""Paired cluster bootstrap used by the pilot gate."""

from __future__ import annotations

import numpy as np


def cluster_means(values: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(clusters)
    clusters = clusters[order]
    values = values[order]
    unique, starts = np.unique(clusters, return_index=True)
    means = np.add.reduceat(values, starts) / np.diff(np.append(starts, len(values)))
    return unique, means


def paired_bootstrap(difference: np.ndarray, clusters: np.ndarray, repeats: int = 10000, seed: int = 20261129) -> dict:
    """Resample clusters and return the mean difference plus the 5/10/90/95 percentiles."""
    _, means = cluster_means(np.asarray(difference, dtype=np.float64), np.asarray(clusters))
    generator = np.random.default_rng(seed)
    draws = means[generator.integers(0, len(means), size=(repeats, len(means)))].mean(axis=1)
    percentiles = np.percentile(draws, [5, 10, 90, 95])
    return {
        "mean": float(means.mean()),
        "p05": float(percentiles[0]),
        "p10": float(percentiles[1]),
        "p90": float(percentiles[2]),
        "p95": float(percentiles[3]),
        "clusters": int(len(means)),
    }
