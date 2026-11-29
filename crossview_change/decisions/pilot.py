"""Pilot gate A/B/C. Thresholds are the frozen spec, not fitted to a result."""

from __future__ import annotations


def _upper_below(record: dict, limit: float) -> bool:
    return record["p95"] < limit


def _lower_above(record: dict, limit: float) -> bool:
    return record["p10"] > limit


def decide(metrics: dict) -> dict:
    """metrics uses paired differences proposed-minus-baseline, except MSE which is a relative drop."""
    learn = metrics["target_mse_drop"] >= 0.05
    distance = _upper_below(metrics["camera_distance_vs_single"], 0.0)
    ratio = _upper_below(metrics["rview_vs_single"], 0.0)
    variance_ok = metrics["variance_ratio"] >= 0.9 and metrics["rank_ratio"] >= 0.9
    hand_ok = metrics["mpjpe_relative_vs_frozen"]["p95"] <= 0.05
    stable = distance and ratio and variance_ok and hand_ok
    tasks = {}
    utility = False
    harm = False
    for name, task in metrics["tasks"].items():
        point = (
            task["proposed"] > task["frozen"]
            and task["proposed"] > task["single_view"]
            and task["proposed"] > task["level_mcca"]
        )
        intervals = _lower_above(task["vs_single"], 0.0) and _lower_above(task["vs_level"], 0.0)
        harmed = (
            task["vs_frozen"]["p95"] < -0.02
            or task["vs_single"]["p95"] < -0.02
            or task["vs_level"]["p95"] < -0.02
        )
        tasks[name] = {"point": point, "intervals": intervals, "harm": harmed}
        utility = utility or (point and intervals)
        harm = harm or harmed
    if harm:
        status = "no_go"
    elif learn and stable and utility:
        status = "go"
    elif learn and stable and any(item["point"] for item in tasks.values()):
        status = "inconclusive_utility"
    else:
        status = "no_go"
    return {
        "status": status,
        "A_learnable": learn,
        "B_stable": stable,
        "B_distance": distance,
        "B_rview": ratio,
        "B_variance": variance_ok,
        "B_hand": hand_ok,
        "C_utility": utility,
        "C_harm": harm,
        "tasks": tasks,
    }
