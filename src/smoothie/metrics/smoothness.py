"""Adjacent-frame smoothness. Pairs never cross a sequence boundary."""

from __future__ import annotations

import numpy as np

from smoothie.metrics.common import cosine_distance, l2_normalize_rows


def adjacent_distances(features: np.ndarray) -> np.ndarray:
    """Cosine distances between consecutive rows. ``features`` is (T, D)."""
    if len(features) < 2:
        return np.zeros((0,), dtype=np.float64)
    normalized = l2_normalize_rows(features)
    return cosine_distance(normalized[:-1], normalized[1:])


def summarize_distances(distances: np.ndarray) -> dict[str, float]:
    if len(distances) == 0:
        raise ValueError("no adjacent pairs")
    return {
        "D(1)": float(np.mean(distances)),
        "D(1)_p95": float(np.quantile(distances, 0.95)),
        "n_pairs": int(len(distances)),
    }


def smoothness_from_sequences(sequence_features: list[np.ndarray]) -> dict[str, float]:
    chunks = [adjacent_distances(features) for features in sequence_features]
    distances = np.concatenate(chunks) if chunks else np.zeros((0,), dtype=np.float64)
    return summarize_distances(distances)
