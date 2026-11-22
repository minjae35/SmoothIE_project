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


STEP_NORM_MIN = 1e-6
ABO_OFFSETS = (5, 10, 20, 90)
ABO_BINS = ("small", "moderate", "high")


def turning_angle(step_a: np.ndarray, step_b: np.ndarray, min_norm: float = STEP_NORM_MIN) -> float | None:
    """Angle between two feature steps, in radians. A tiny step is omitted."""
    left = np.asarray(step_a, dtype=np.float64)
    right = np.asarray(step_b, dtype=np.float64)
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm < min_norm or right_norm < min_norm:
        return None
    cosine = float(np.dot(left, right) / (left_norm * right_norm))
    cosine = min(1.0, max(-1.0, cosine))
    return float(np.arccos(cosine))


def _spin_summary(distances: list[float]) -> dict[str, float] | None:
    if not distances:
        return None
    values = np.asarray(distances, dtype=np.float64)
    return {"mean": float(values.mean()), "p95": float(np.quantile(values, 0.95)), "n": int(len(values))}


def group_equal_smoothness(groups: list[dict]) -> dict:
    """Equal weight per linked group, after averaging spins inside the group.

    ``groups`` contain spins, and each spin contains distance records
    ``{"offset", "bin", "distance"}`` plus optional triplet step pairs
    ``{"steps": (vector, vector)}``.
    """
    by_key: dict[tuple[int, str], list[float]] = {}
    turning_means = []
    omitted = 0
    evaluated = 0
    for group in groups:
        spin_stats: dict[tuple[int, str], list[dict]] = {}
        spin_angles = []
        for spin in group["spins"]:
            pooled: dict[tuple[int, str], list[float]] = {}
            for pair in spin.get("pairs", []):
                pooled.setdefault((int(pair["offset"]), pair["bin"]), []).append(float(pair["distance"]))
            for key, distances in pooled.items():
                summary = _spin_summary(distances)
                if summary is not None:
                    spin_stats.setdefault(key, []).append(summary)
            angles = []
            for triplet in spin.get("triplets", []):
                evaluated += 1
                angle = turning_angle(*triplet["steps"])
                if angle is None:
                    omitted += 1
                else:
                    angles.append(angle)
            if angles:
                spin_angles.append(float(np.mean(angles)))
        for key, stats in spin_stats.items():
            by_key.setdefault(key, []).append(float(np.mean([item["mean"] for item in stats])))
            by_key.setdefault((key[0], key[1], "p95"), []).append(float(np.mean([item["p95"] for item in stats])))
        if spin_angles:
            turning_means.append(float(np.mean(spin_angles)))
    curve = {}
    for offset in ABO_OFFSETS:
        for name in ABO_BINS:
            means = by_key.get((offset, name), [])
            tails = by_key.get((offset, name, "p95"), [])
            curve[f"{offset}_{name}"] = {
                "mean": None if not means else float(np.mean(means)),
                "p95": None if not tails else float(np.mean(tails)),
                "n_groups": len(means),
            }
    primary = curve["5_small"]["mean"]
    return {
        "primary_mean_d": primary,
        "curve": curve,
        "turning_angle": None if not turning_means else float(np.mean(turning_means)),
        "turning_omitted": omitted,
        "turning_evaluated": evaluated,
        "n_groups": len(groups),
    }
