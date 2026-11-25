"""Direction and speed scores for a short feature window.

E alone is not a decision statistic. A candidate must also reduce the paired
score that keeps the reference representation's coarse angle fixed. The older
speed coefficient of variation stays available as a reference only.
"""

from __future__ import annotations

import numpy as np

FAIL_ANGLE_DEG = 180.0
STEP_FLOOR = 1e-6


def _unit_rows(features: np.ndarray) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def chord_angle_deg(left: np.ndarray, right: np.ndarray) -> float | None:
    """Angle between two chords, in degrees. A tiny chord is missing."""
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm < STEP_FLOOR or right_norm < STEP_FLOOR:
        return None
    cosine = float(np.dot(left, right) / (left_norm * right_norm))
    cosine = min(1.0, max(-1.0, cosine))
    return float(np.degrees(np.arccos(cosine)))


def log_speed_ratio(left: np.ndarray, right: np.ndarray) -> float | None:
    """Absolute log ratio of chord lengths. The shared angle gap cancels."""
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm < STEP_FLOOR or right_norm < STEP_FLOOR:
        return None
    return float(abs(np.log(right_norm / left_norm)))


def log_speed_jerk(points: np.ndarray) -> float | None:
    """Mean absolute second difference of log chord length.

    Four successive chords give two second differences. A constant ratio has
    none. This is separate from ``log_speed_ratio``, which measures whether
    neighboring chords match.
    """
    rows = _unit_rows(np.asarray(points, dtype=np.float64))
    if rows.shape[0] != 5:
        raise ValueError("a speed window needs five positions")
    lengths = np.linalg.norm(np.diff(rows, axis=0), axis=1)
    if np.any(lengths < STEP_FLOOR):
        return None
    return float(np.mean(np.abs(np.diff(np.log(lengths), n=2))))


def excess_deg(alpha_h: float, alpha_coarse: float) -> float:
    return float(max(0.0, alpha_h - alpha_coarse / 2.0))


def paired_excess_deg(alpha_h: float, reference_coarse: float) -> float:
    return excess_deg(alpha_h, reference_coarse)


def window_scores(vectors: np.ndarray) -> dict[str, float] | None:
    """Score the center of five ordered samples at t-2h, t-h, t, t+h, t+2h."""
    points = _unit_rows(np.asarray(vectors, dtype=np.float64))
    if points.shape[0] != 5:
        raise ValueError("a direction window needs five positions")
    fine_left = points[2] - points[1]
    fine_right = points[3] - points[2]
    coarse_left = points[2] - points[0]
    coarse_right = points[4] - points[2]
    alpha_h = chord_angle_deg(fine_left, fine_right)
    alpha_coarse = chord_angle_deg(coarse_left, coarse_right)
    speed = log_speed_ratio(fine_left, fine_right)
    if alpha_h is None or alpha_coarse is None or speed is None:
        return None
    return {
        "alpha_h": alpha_h,
        "alpha_coarse": alpha_coarse,
        "excess": excess_deg(alpha_h, alpha_coarse),
        "speed_ratio": speed,
        "fine_left_norm": float(np.linalg.norm(fine_left)),
        "fine_right_norm": float(np.linalg.norm(fine_right)),
        "coarse_left_norm": float(np.linalg.norm(coarse_left)),
        "coarse_right_norm": float(np.linalg.norm(coarse_right)),
    }


def circle_points(steps_deg: list[float]) -> np.ndarray:
    """Points on a unit circle. ``steps_deg`` are the four successive arcs."""
    if len(steps_deg) != 4:
        raise ValueError("the synthetic path has four steps and five points")
    angles = np.cumsum([0.0, *steps_deg])
    radians = np.radians(angles)
    return np.stack([np.cos(radians), np.sin(radians)], axis=1)


def contract_points(points: np.ndarray, scale: float = 0.1) -> np.ndarray:
    """Append one shared coordinate so every row stays unit length."""
    extra = float(np.sqrt(max(0.0, 1.0 - scale * scale)))
    shrunk = scale * np.asarray(points, dtype=np.float64)
    tail = np.full((len(points), 1), extra, dtype=np.float64)
    return np.concatenate([shrunk, tail], axis=1)


def cosine_distances(points: np.ndarray) -> np.ndarray:
    rows = _unit_rows(points)
    return 1.0 - np.sum(rows[:-1] * rows[1:], axis=1)


def failure_speed(tau: float) -> float:
    if tau <= 0:
        raise ValueError("the chord floor must be positive")
    return float(np.log(2.0 / tau))


def chord_floor(lengths: np.ndarray) -> float:
    values = np.asarray(lengths, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        raise ValueError("the reference chord sample is empty")
    return float(max(1e-6, np.quantile(values, 0.01)))


def speed_cv(distances: np.ndarray) -> float | None:
    """Reference only: std/mean of cosine distances, not of chord lengths."""
    values = np.asarray(distances, dtype=np.float64)
    if len(values) == 0 or float(values.mean()) == 0.0:
        return None
    return float(values.std() / values.mean())


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(values))


def _p90(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.quantile(values, 0.90))


def summarize_windows(records: list[dict], tau_fine: float, tau_coarse: float) -> dict:
    """Aggregate windows that were fixed before any candidate was scored.

    Each record has proposed and candidate score dicts, or None when that
    representation misses the chord floor. The candidate cannot drop a window.
    """
    if tau_fine <= 0 or tau_coarse <= 0:
        raise ValueError("chord floors must be positive")
    fail_v = failure_speed(tau_fine)
    conservative_e = []
    conservative_paired = []
    conservative_v = []
    common_e = []
    common_paired = []
    common_v = []
    coarse = []
    proposed_coarse = []
    new_miss = 0
    proposed_valid = 0
    for record in records:
        proposed = record.get("proposed")
        candidate = record.get("candidate")
        proposed_ok = proposed is not None and proposed["fine_left_norm"] >= tau_fine and proposed["fine_right_norm"] >= tau_fine and proposed["coarse_left_norm"] >= tau_coarse and proposed["coarse_right_norm"] >= tau_coarse
        candidate_ok = candidate is not None and candidate["fine_left_norm"] >= tau_fine and candidate["fine_right_norm"] >= tau_fine and candidate["coarse_left_norm"] >= tau_coarse and candidate["coarse_right_norm"] >= tau_coarse
        if not proposed_ok:
            continue
        proposed_valid += 1
        proposed_coarse.append(proposed["alpha_coarse"])
        if candidate_ok:
            excess = candidate["excess"]
            paired = paired_excess_deg(candidate["alpha_h"], proposed["alpha_coarse"])
            speed = candidate["speed_ratio"]
            coarse.append(candidate["alpha_coarse"])
            common_e.append(excess)
            common_paired.append(paired)
            common_v.append(speed)
        else:
            new_miss += 1
            excess = FAIL_ANGLE_DEG
            paired = FAIL_ANGLE_DEG
            speed = fail_v
        conservative_e.append(excess)
        conservative_paired.append(paired)
        conservative_v.append(speed)
    miss_rate = None if proposed_valid == 0 else new_miss / proposed_valid
    return {
        "proposed_valid": proposed_valid,
        "new_miss_rate": miss_rate,
        "conservative": {"excess": _mean(conservative_e), "paired_excess": _mean(conservative_paired), "speed_ratio": _mean(conservative_v), "excess_p90": _p90(conservative_e)},
        "common": {"excess": _mean(common_e), "paired_excess": _mean(common_paired), "speed_ratio": _mean(common_v), "excess_p90": _p90(common_e)},
        "coarse_mean": _mean(coarse),
        "coarse_p90": _p90(coarse),
        "proposed_coarse_mean": _mean(proposed_coarse),
        "proposed_coarse_p90": _p90(proposed_coarse),
        "failure_angle": FAIL_ANGLE_DEG,
        "failure_speed": fail_v,
    }


def complete_centers(positions: list[int]) -> list[int]:
    """Centers whose five samples exist. A gap does not create a window."""
    present = set(int(position) for position in positions)
    return sorted(position for position in present if all(position + offset in present for offset in (-2, -1, 0, 1, 2)))


def direction_passes(summary: dict, proposed_summary: dict, coarse_limit_deg: float = 2.0, miss_limit: float = 0.02) -> bool:
    """Both aggregations must improve, and the coarse angle must not grow by more than the allowance."""
    if summary["new_miss_rate"] is None or summary["new_miss_rate"] > miss_limit:
        return False
    for key in ("excess", "paired_excess", "speed_ratio"):
        if summary["conservative"][key] is None or summary["common"][key] is None:
            return False
        if summary["conservative"][key] > proposed_summary["conservative"][key]:
            return False
        if summary["common"][key] > proposed_summary["common"][key]:
            return False
    if summary["coarse_mean"] is None or summary["proposed_coarse_mean"] is None:
        return False
    if summary["coarse_mean"] - summary["proposed_coarse_mean"] > coarse_limit_deg:
        return False
    if summary["coarse_p90"] - summary["proposed_coarse_p90"] > coarse_limit_deg:
        return False
    return True
