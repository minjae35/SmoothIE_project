"""Check the locked smoothness scores on cases the unit tests do not cover.

The official metric is not modified. Failure substitution stays in the saved
experiment reports. Numbers here are diagnostic.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from smoothie.metrics.trajectory import (  # noqa: E402
    FAIL_ANGLE_DEG,
    circle_points,
    contract_points,
    cosine_distances,
    failure_speed,
    summarize_windows,
    window_scores,
)

OUT = ROOT / "outputs" / "smoothie_analysis" / "metric_validity"
TAU_FINE = 0.06416342566235317
TAU_COARSE = 0.09362282450225264


def sequence(steps: list[float]) -> np.ndarray:
    angles = np.radians(np.cumsum([0.0, *steps]))
    return np.stack([np.cos(angles), np.sin(angles)], axis=1)


def step_lengths(points: np.ndarray) -> np.ndarray:
    rows = points / np.maximum(np.linalg.norm(points, axis=1, keepdims=True), 1e-12)
    return np.linalg.norm(np.diff(rows, axis=0), axis=1)


def speed_jerk(lengths: np.ndarray) -> float | None:
    """Mean absolute second difference of log chord length. Zero under a constant ratio."""
    if np.any(lengths <= 1e-12):
        return None
    first = np.diff(np.log(lengths))
    if len(first) < 2:
        return None
    return float(np.mean(np.abs(np.diff(first))))


def geometric(points: np.ndarray) -> dict:
    score = window_scores(points[:5] if len(points) > 5 else points)
    lengths = step_lengths(points[:5])
    return {
        "defined": score is not None,
        "excess": None if score is None else score["excess"],
        "speed_ratio": None if score is None else score["speed_ratio"],
        "fine_chord": None if score is None else score["fine_left_norm"],
        "adjacent_d": float(np.mean(cosine_distances(points[:5]))),
        "endpoint_chord": float(np.linalg.norm(points[-1] - points[0])),
        "speed_jerk": speed_jerk(lengths),
    }


def official_penalty(points: np.ndarray) -> dict:
    score = window_scores(points)
    proposed = window_scores(circle_points([5, 5, 5, 5]))
    record = {"proposed": proposed, "candidate": score}
    summary = summarize_windows([record], TAU_FINE, TAU_COARSE)
    return {
        "geometric_defined": score is not None,
        "below_tau": summary["new_miss_rate"] == 1.0,
        "conservative_excess": summary["conservative"]["excess"],
        "common_excess": summary["common"]["excess"],
    }


def scale_series() -> list[dict]:
    rows = []
    for scale in (1.0, 0.5, 0.25, 0.1):
        points = circle_points([5, 5, 5, 5]) if scale == 1.0 else contract_points(circle_points([5, 5, 5, 5]), scale)
        row = geometric(points)
        row.update(official_penalty(points))
        row["scale"] = scale
        row["shape"] = "uniform_curve"
        rows.append(row)
    return rows


def case_table() -> list[dict]:
    irregular = contract_points(circle_points([8, -2, 8, -2]), 0.25)
    gentle = circle_points([4, 5, 6, 7])
    doubling = sequence([4, 8, 16, 32])[:5]
    abrupt = circle_points([5, 5, 20, 20])
    alternating = circle_points([2, 8, 2, 8])
    constant = np.ones((5, 2))
    per_object = np.stack([np.array([1.0, 0.0])] * 5)
    rows = []
    for name, points in (
        ("small_irregular", irregular),
        ("gentle_speed_ramp", gentle),
        ("constant_ratio_acceleration", doubling),
        ("abrupt_speed_step", abrupt),
        ("alternating_speed", alternating),
        ("global_constant", constant),
        ("per_object_constant", per_object),
    ):
        row = geometric(points)
        if points.shape[0] == 5 and points.shape[1] == 2:
            row.update(official_penalty(points))
        row["shape"] = name
        rows.append(row)
    return rows


def long_small_steps() -> dict:
    raw = sequence([5.0] * 18)
    small = contract_points(raw, 0.5)
    center = window_scores(small[6:11])
    endpoint = float(np.linalg.norm(small[-1] - small[0]))
    collapsed = np.repeat(small[:1], len(small), axis=0)
    return {
        "steps": 18,
        "visual_span_deg": 90.0,
        "fine_chord": None if center is None else center["fine_left_norm"],
        "excess": None if center is None else center["excess"],
        "speed_ratio": None if center is None else center["speed_ratio"],
        "endpoint_chord": endpoint,
        "collapsed_endpoint_chord": float(np.linalg.norm(collapsed[-1] - collapsed[0])),
        "below_locked_tau": center is not None and center["fine_left_norm"] < TAU_FINE,
        "variance": float(np.mean(np.sum((small - small.mean(axis=0)) ** 2, axis=1))),
        "collapsed_variance": 0.0,
    }


def sampling() -> dict:
    smooth = sequence([5.0] * 16)
    kinked = sequence([20.0, -10.0] * 8)
    def centers(points, stride):
        scores = []
        for index in range(0, len(points) - 4 * stride, stride):
            window = points[index : index + 4 * stride + 1 : stride]
            score = window_scores(window)
            if score is not None:
                scores.append(score["excess"])
        return float(np.mean(scores)) if scores else None
    return {
        "smooth_stride1_excess": centers(smooth, 1),
        "smooth_stride2_excess": centers(smooth, 2),
        "kinked_stride1_excess": centers(kinked, 1),
        "kinked_stride2_excess": centers(kinked, 2),
    }


def angle_noise() -> list[dict]:
    rng = np.random.default_rng(0)
    rows = []
    for scale, sigma in ((1.0, 1e-3), (0.5, 1e-3), (0.25, 1e-3), (1.0, 1e-2)):
        base = circle_points([5, 5, 5, 5]) if scale == 1.0 else contract_points(circle_points([5, 5, 5, 5]), scale)
        angles = []
        for _ in range(400):
            score = window_scores(base + rng.normal(0.0, sigma, base.shape))
            if score is not None:
                angles.append(score["alpha_h"])
        clean = window_scores(base)
        rows.append({
            "scale": scale,
            "noise_sigma": sigma,
            "fine_chord": None if clean is None else clean["fine_left_norm"],
            "angle_std": float(np.std(angles)) if angles else None,
            "defined_fraction": len(angles) / 400,
        })
    return rows


def temporal_geometric() -> dict:
    from cache_anchor_motion import choose_families, family_rows, load_pair_table
    from eval_temporal_cache import apply_filter, load_proposed
    from pilot_second_order import TERTILES, collect_windows, window_vector
    from smoothie.engine.masked_center import MOVING_AVERAGE, QUADRATIC

    rows = family_rows(choose_families()["internal_dev"])
    raw = load_proposed()
    edges = json.loads(Path(TERTILES).read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    windows = collect_windows(rows, load_pair_table({row["spin_id"] for row in rows}), low, high)
    filters = {
        "proposed": raw,
        "centered_ma5": apply_filter(raw, rows, MOVING_AVERAGE, (-2, -1, 0, 1, 2), False)[0],
        "centered_quadratic5": apply_filter(raw, rows, QUADRATIC, (-2, -1, 0, 1, 2), False)[0],
    }
    out = {}
    for name, table in filters.items():
        excess, speed, jerk, below = [], [], [], 0
        for window in windows:
            points = window_vector(table, window)
            score = window_scores(points)
            if score is None:
                continue
            proposed = window_scores(window_vector(raw, window))
            if proposed is None or min(proposed["fine_left_norm"], proposed["fine_right_norm"]) < TAU_FINE or min(proposed["coarse_left_norm"], proposed["coarse_right_norm"]) < TAU_COARSE:
                continue
            short = min(score["fine_left_norm"], score["fine_right_norm"], score["coarse_left_norm"], score["coarse_right_norm"])
            below += int(short < TAU_FINE or min(score["coarse_left_norm"], score["coarse_right_norm"]) < TAU_COARSE)
            excess.append(score["excess"])
            speed.append(score["speed_ratio"])
            lengths = step_lengths(points)
            value = speed_jerk(lengths)
            if value is not None:
                jerk.append(value)
        out[name] = {
            "windows": len(excess),
            "geometric_excess": float(np.mean(excess)),
            "geometric_speed": float(np.mean(speed)),
            "geometric_speed_jerk": float(np.mean(jerk)),
            "fraction_below_tau": below / len(excess),
        }
    return out


def saved_penalty() -> dict:
    pilot = json.loads((ROOT / "outputs" / "smoothie_analysis" / "second_order" / "pilot_report.json").read_text())
    wise = json.loads((ROOT / "outputs" / "smoothie_analysis" / "second_order" / "wise_ft.json").read_text())
    proposed_e = 46.96526625115859
    proposed_v = 0.18269689343202156
    fail_v = failure_speed(TAU_FINE)
    candidate = pilot["gains_versus_proposed"]["candidate"]
    conservative_e = proposed_e + candidate["conservative_excess"]["absolute"]
    common_e = proposed_e + candidate["common_excess"]["absolute"]
    conservative_v = proposed_v + candidate["conservative_speed"]["absolute"]
    common_v = proposed_v + candidate["common_speed"]["absolute"]
    return {
        "second_order_candidate": {
            "features_cached": False,
            "d5": pilot["runs"]["candidate"]["distances"]["d5"],
            "rank_ratio": pilot["runs"]["candidate"]["structure"]["rank_ratio"],
            "measurable_excess_delta": candidate["common_excess"]["absolute"],
            "measurable_speed_delta": candidate["common_speed"]["absolute"],
            "measurable_speed_ci": candidate["common_speed"]["contrast"]["ci95"],
            "failure_substituted_excess": conservative_e,
            "geometric_excess_estimate": common_e,
            "failure_substituted_speed": conservative_v,
            "geometric_speed_estimate": common_v,
            "implied_miss_from_excess": (conservative_e - common_e) / (FAIL_ANGLE_DEG - common_e),
            "implied_miss_from_speed": (conservative_v - common_v) / (fail_v - common_v),
        },
        "wise": {
            "features_cached": False,
            "alphas": {
                key: {
                    "d5": item["distances"]["d5"],
                    "miss_rate": item["coverage"]["new_miss_rate"],
                    "measurable_speed_delta": item["gains"]["common_speed"]["absolute"],
                    "measurable_speed_ci": item["gains"]["common_speed"]["contrast"]["ci95"],
                    "failure_substituted_speed_delta": item["gains"]["conservative_speed"]["absolute"],
                    "rank_ratio": item["preservation"]["rank_ratio"],
                }
                for key, item in wise["results"].items()
            }
        },
    }


def main() -> None:
    report = {
        "official_metric_modified": False,
        "tau_fine": TAU_FINE,
        "tau_coarse": TAU_COARSE,
        "failure_angle": FAIL_ANGLE_DEG,
        "failure_speed": failure_speed(TAU_FINE),
        "already_tested": [
            "uniform 5 degree steps",
            "alternating speed",
            "reversed step",
            "one contraction scale preserves E and V",
            "raising only the coarse angle",
            "time reversal",
            "gaps",
            "deleted candidate scores fail the gate",
        ],
        "scale_series": scale_series(),
        "shapes": case_table(),
        "long_small_curve": long_small_steps(),
        "sampling": sampling(),
        "angle_noise": angle_noise(),
        "temporal_geometric": temporal_geometric(),
        "saved_experiments": saved_penalty(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "diagnosis.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"scales": report["scale_series"], "long": report["long_small_curve"], "sampling": report["sampling"], "temporal": report["temporal_geometric"]}, indent=2))


if __name__ == "__main__":
    main()
