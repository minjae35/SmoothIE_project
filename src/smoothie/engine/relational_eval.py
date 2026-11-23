"""Holdout geometry for the relational readout. This is not official selection."""

from __future__ import annotations

import numpy as np

from smoothie.metrics.collapse import collapse_stats
from smoothie.metrics.common import l2_normalize_rows
from smoothie.metrics.retrieval import average_precision


def offset_pairs(passed: list[int], step: int) -> list[tuple[int, int]]:
    """Forward pairs. Intermediate azimuths do not have to be present."""
    available = {int(azimuth) for azimuth in passed}
    pairs = []
    for azimuth in sorted(available):
        other = (azimuth + int(step)) % 72
        if other in available:
            pairs.append((azimuth, other))
    return pairs


def _group_stats(pairs: dict[str, list[tuple[int, int]]], features: dict[str, np.ndarray]) -> dict[str, dict]:
    stats = {}
    for group_id, group_pairs in pairs.items():
        if not group_pairs:
            continue
        distances = []
        table = features[group_id]
        for left, right in group_pairs:
            distances.append(float(1.0 - np.dot(table[int(left)], table[int(right)])))
        values = np.asarray(distances, dtype=np.float64)
        stats[group_id] = {
            "mean": float(values.mean()),
            "p95": float(np.quantile(values, 0.95)),
            "n": int(len(values)),
        }
    return stats


def summarize_groups(stats: dict[str, dict]) -> dict:
    if not stats:
        return {"mean": None, "p95": None, "n_groups": 0, "n_pairs": 0}
    means = np.asarray([row["mean"] for row in stats.values()], dtype=np.float64)
    tails = np.asarray([row["p95"] for row in stats.values()], dtype=np.float64)
    return {
        "mean": float(means.mean()),
        "p95": float(tails.mean()),
        "n_groups": int(len(stats)),
        "n_pairs": int(sum(row["n"] for row in stats.values())),
    }


def paired_bootstrap(frozen: dict[str, dict], learned: dict[str, dict], seed: int = 0, draws: int = 2000) -> dict:
    """Resample groups. A positive delta means the learned distance is smaller."""
    groups = sorted(set(frozen) & set(learned))
    if not groups:
        raise ValueError("bootstrap has no paired groups")
    delta = np.asarray([frozen[group]["mean"] - learned[group]["mean"] for group in groups], dtype=np.float64)
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(groups), size=(draws, len(groups)))
    samples = delta[index].mean(axis=1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    leave = []
    for skip in range(len(groups)):
        kept = np.delete(delta, skip)
        leave.append(float(kept.mean()))
    leave_values = np.asarray(leave)
    return {
        "n_groups": len(groups),
        "mean_delta": float(delta.mean()),
        "ci95": [float(lo), float(hi)],
        "fraction_improved": float(np.mean(delta > 0)),
        "leave_one_group_min": float(leave_values.min()),
        "leave_one_group_max": float(leave_values.max()),
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "direction_clear": bool(lo > 0),
    }


def cross_group_cosine(features: dict[str, np.ndarray], views: dict[str, int]) -> dict:
    groups = sorted(views)
    vectors = np.stack([features[group][int(views[group])] for group in groups])
    vectors = l2_normalize_rows(vectors)
    similarity = vectors @ vectors.T
    upper = similarity[np.triu_indices(len(groups), k=1)]
    return {"mean": float(upper.mean()), "n_pairs": int(len(upper)), "n_groups": len(groups)}


def representation_stats(features: dict[str, np.ndarray], views: dict[str, list[int]]) -> dict:
    rows = []
    for group_id, azimuths in views.items():
        table = features[group_id]
        for azimuth in azimuths:
            rows.append(table[int(azimuth)])
    if len(rows) < 2:
        raise ValueError("rank needs at least two views")
    stats = collapse_stats(np.stack(rows).astype(np.float64))
    stats["n_views"] = len(rows)
    return stats


def neighbor_diagnostics(pairs: dict[str, list[tuple[int, int]]], features: dict[str, np.ndarray]) -> dict:
    """Margin and top-1 flip on the same 5° pairs. Gallery is every holdout view."""
    groups = sorted(features)
    rows = []
    owners = []
    for group_id in groups:
        for azimuth in range(features[group_id].shape[0]):
            vector = features[group_id][azimuth]
            if np.all(vector == 0):
                continue
            rows.append(vector)
            owners.append((group_id, azimuth))
    matrix = l2_normalize_rows(np.stack(rows))
    similarity = matrix @ matrix.T
    np.fill_diagonal(similarity, -np.inf)
    owner_groups = np.asarray([owner[0] for owner in owners])
    flips = 0
    correct_to_wrong = 0
    margins = []
    evaluated = 0
    for group_id, group_pairs in pairs.items():
        for left, right in group_pairs:
            try:
                left_index = owners.index((group_id, int(left)))
                right_index = owners.index((group_id, int(right)))
            except ValueError:
                continue
            evaluated += 1
            left_group = owner_groups[int(np.argmax(similarity[left_index]))]
            right_group = owner_groups[int(np.argmax(similarity[right_index]))]
            left_correct = left_group == group_id
            right_correct = right_group == group_id
            flips += int(left_group != right_group)
            correct_to_wrong += int(left_correct and not right_correct)
            other = owner_groups != group_id
            nearest_other = float(similarity[left_index, other].max())
            margins.append(float(similarity[left_index, right_index] - nearest_other))
    if evaluated == 0:
        raise ValueError("no neighbor pairs were scored")
    return {
        "n_pairs": evaluated,
        "top1_flip": flips / evaluated,
        "correct_to_wrong": correct_to_wrong / evaluated,
        "margin": float(np.mean(margins)),
    }


def holdout_retrieval(features: dict[str, np.ndarray]) -> dict:
    """Same-group retrieval inside this holdout. A view is not its own hit."""
    rows = []
    owners = []
    for group_id in sorted(features):
        for azimuth in range(features[group_id].shape[0]):
            vector = features[group_id][azimuth]
            if np.all(vector == 0):
                continue
            rows.append(vector)
            owners.append(group_id)
    matrix = l2_normalize_rows(np.stack(rows))
    similarity = matrix @ matrix.T
    np.fill_diagonal(similarity, -np.inf)
    order = np.argsort(-similarity, axis=1, kind="mergesort")
    labels = np.asarray(owners)
    scores = []
    recall = []
    for index, label in enumerate(labels):
        relevance = labels[order[index]] == label
        scores.append(average_precision(relevance))
        recall.append(float(relevance[0]))
    return {
        "mAP": float(np.mean(scores)),
        "recall_at_1": float(np.mean(recall)),
        "n_queries": len(labels),
        "scope": "internal holdout, not ABO validation",
    }


def judge_pilot(frozen: dict, learned: dict, bootstrap: dict, fit_ratio: float) -> dict:
    """Point rules fixed before the run. Step 1000 is the only decision point."""
    d_ratio = learned["d5"] / frozen["d5"]
    rank_ratio = learned["normalized_effective_rank"] / frozen["normalized_effective_rank"]
    variance_ratio = learned["mean_variance"] / frozen["mean_variance"]
    cross_rise = learned["cross_cosine"] - frozen["cross_cosine"]
    smoother = bool(d_ratio <= 0.95)
    rank_ok = bool(rank_ratio >= 0.90)
    variance_ok = bool(variance_ratio >= 0.90)
    cross_ok = bool(cross_rise <= 0.02)
    gates = smoother and rank_ok and variance_ok and cross_ok
    if gates and bootstrap["direction_clear"]:
        verdict = "pass"
    elif gates:
        verdict = "uncertain"
    elif d_ratio < 1.0 and not (rank_ok and variance_ok and cross_ok):
        verdict = "collapse"
    elif fit_ratio <= 0.95 and not smoother:
        verdict = "generalization"
    elif smoother:
        verdict = "no_go"
    else:
        verdict = "no_transfer"
    return {
        "verdict": verdict,
        "d5_ratio": float(d_ratio),
        "rank_ratio": float(rank_ratio),
        "variance_ratio": float(variance_ratio),
        "cross_rise": float(cross_rise),
        "smoother": smoother,
        "rank_ok": rank_ok,
        "variance_ok": variance_ok,
        "cross_ok": cross_ok,
        "gates_pass": gates,
    }


def compare_locality(main_ratio: float, control_ratio: float) -> str:
    """Fixed reading of whether the nonlocal arm matches the main arm."""
    if abs(main_ratio - control_ratio) <= 0.02:
        return "similar"
    if main_ratio < control_ratio:
        return "main_lower"
    return "control_lower"
