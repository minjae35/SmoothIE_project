"""Stage 1 gate. This file does not launch a new search or a new loss."""

from __future__ import annotations


def _positive(task: dict) -> bool:
    return task["track"] > task["frozen"] and task["track"] > task["framewise"]


def _clear_harm(contrast: dict, margin: float) -> bool:
    """True when the upper end of the interval is still below -margin."""
    return contrast["p95"] < -margin


def stage1_decision(report: dict) -> dict:
    """Apply the preregistered 1,000-update rule.

    report["tasks"] maps a higher-is-better task to point estimates and the
    paired Track-Framewise / Track-Frozen bootstrap. Smoothness metrics are
    lower-is-better point estimates. Hand relative change uses the frozen
    denominator and is substantial when its upper end exceeds the 5% limit.
    """
    tasks = report["tasks"]
    wins = [name for name, task in tasks.items() if _positive(task) and task["versus_framewise"]["p10"] > 0]
    positive_points = [name for name, task in tasks.items() if _positive(task)]
    harmed = []
    for name, task in tasks.items():
        if _clear_harm(task["versus_framewise"], report["harm_margin"]) or _clear_harm(task["versus_frozen"], report["harm_margin"]):
            harmed.append(name)
    smooth = report["vobs_track"] < report["vobs_framewise"] or report["dlocal_track"] < report["dlocal_framewise"]
    preserved = report["rank_ratio"] >= 0.9 and report["variance_ratio"] >= 0.9
    hand_ok = report["hand_relative_p95"] <= report["hand_limit"]
    geometry_ok = preserved and hand_ok and not harmed
    expand = bool(wins) and smooth and geometry_ok
    # A full pass still stops here. The user reviews before 10,000 updates.
    defer = (not expand) and bool(positive_points) and geometry_ok and any(
        tasks[name]["versus_framewise"]["p10"] <= 0 <= tasks[name]["versus_framewise"]["p90"] for name in positive_points
    )
    if expand:
        status = "stage1_pass_await_review"
    elif defer:
        status = "defer_3000"
    else:
        status = "stop"
    return {
        "status": status,
        "winning_tasks": wins,
        "positive_point_tasks": positive_points,
        "harmed_tasks": harmed,
        "smooth_vs_framewise": smooth,
        "preserved": preserved,
        "hand_ok": hand_ok,
    }
