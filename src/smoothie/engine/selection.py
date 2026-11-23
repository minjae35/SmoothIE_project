"""Checkpoint rule from the stage notes.

Collapse and identity screens come first. Among checkpoints that also lower
the 5° small-change distance, the lowest mean wins, then the lowest p95.
ABO retrieval does not enter this decision.
"""

from __future__ import annotations


def select_checkpoint(candidates: list[dict], frozen: dict) -> dict:
    if len(candidates) > 5:
        raise ValueError("at most five checkpoints are compared")
    eligible = []
    rejected = []
    for row in candidates:
        reasons = []
        if row["normalized_effective_rank"] is None or row["mean_variance"] is None:
            reasons.append("collapsed")
        else:
            if row["normalized_effective_rank"] < 0.9 * frozen["normalized_effective_rank"]:
                reasons.append("rank")
            if row["mean_variance"] < 0.9 * frozen["mean_variance"]:
                reasons.append("variance")
        if row["same_category_mAP"] < frozen["same_category_mAP"] - 0.03:
            reasons.append("mAP")
        if row["same_category_recall_at_1"] < frozen["same_category_recall_at_1"] - 0.03:
            reasons.append("recall")
        if row["primary_mean_d"] >= frozen["primary_mean_d"]:
            reasons.append("not_smoother")
        if reasons:
            rejected.append({"epoch": row["epoch"], "reasons": reasons})
            continue
        eligible.append(row)
    if not eligible:
        return {"selected": "frozen_dinov2", "epoch": None, "rejected": rejected}
    eligible.sort(key=lambda row: (row["primary_mean_d"], row["primary_p95"], row["epoch"]))
    chosen = eligible[0]
    return {"selected": f"epoch_{chosen['epoch']}", "epoch": chosen["epoch"], "rejected": rejected, "chosen": chosen}
