"""One balanced CO3Dv2 objective on the final CLS.

Viewpoint and background positives are cosine distances. Their weights make
the two terms equal at the distances measured before this pilot, so the
larger background shift does not drown the 2–5° term. The negative is a
hinge against one other sequence: it is silent while that cosine stays at or
below the measured same-category separation, and it is stop-gradient so a
bank of negatives cannot drive the update.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

# Medians from the CO3Dv2 signal probe, fixed before this pilot.
PROBE_VIEW_DISTANCE = 0.032
PROBE_BACKGROUND_DISTANCE = 0.278
VIEW_WEIGHT = 1.0
BACKGROUND_WEIGHT = PROBE_VIEW_DISTANCE / PROBE_BACKGROUND_DISTANCE
NEGATIVE_CEILING = 0.50
NEGATIVE_WEIGHT = 1.0


def _unit(features: torch.Tensor) -> torch.Tensor:
    return F.normalize(features.float(), dim=-1)


def balanced_pair_loss(
    anchor: torch.Tensor,
    view: torch.Tensor,
    background: torch.Tensor,
    negative: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Mean loss over a batch. `negative` is detached inside the hinge."""
    if not (anchor.shape == view.shape == background.shape == negative.shape):
        raise ValueError("anchor, view, background, and negative must share a shape")
    if anchor.ndim != 2:
        raise ValueError("expected a batch of CLS vectors")
    anchor_n = _unit(anchor)
    view_n = _unit(view)
    background_n = _unit(background)
    negative_n = _unit(negative).detach()
    view_distance = (1.0 - (anchor_n * view_n).sum(dim=-1)).mean()
    background_distance = (1.0 - (anchor_n * background_n).sum(dim=-1)).mean()
    negative_cosine = (anchor_n * negative_n).sum(dim=-1)
    negative_hinge = torch.relu(negative_cosine - NEGATIVE_CEILING).mean()
    total = VIEW_WEIGHT * view_distance + BACKGROUND_WEIGHT * background_distance + NEGATIVE_WEIGHT * negative_hinge
    return {
        "loss": total,
        "view_distance": view_distance.detach(),
        "background_distance": background_distance.detach(),
        "negative_hinge": negative_hinge.detach(),
        "negative_cosine": negative_cosine.mean().detach(),
    }


def holdout_promising(frozen: dict, learned: dict) -> dict:
    """Whether the holdout is strong enough to open ABO validation and CORe50 development.

    Fixed before training. Loss or background distance is not an input.
    """
    reasons = []
    if not learned["small_distance"] < frozen["small_distance"]:
        reasons.append("not_smoother")
    if learned["large_distance"] < 0.5 * frozen["large_distance"]:
        reasons.append("large_viewpoint_collapsed")
    if learned["different_sequence_cosine"] > frozen["different_sequence_cosine"] + 0.05:
        reasons.append("objects_merged")
    if learned["normalized_effective_rank"] < 0.9 * frozen["normalized_effective_rank"]:
        reasons.append("rank")
    if learned["mean_variance"] < 0.9 * frozen["mean_variance"]:
        reasons.append("variance")
    return {"promising": len(reasons) == 0, "reasons": reasons}


def downstream_go(frozen: dict, learned: dict) -> dict:
    """Scale only if single-image smoothness and a real retrieval gain both hold."""
    reasons = []
    if not learned["primary_mean_d"] < frozen["primary_mean_d"]:
        reasons.append("not_smoother")
    if learned["normalized_effective_rank"] < 0.9 * frozen["normalized_effective_rank"]:
        reasons.append("rank")
    if learned["mean_variance"] < 0.9 * frozen["mean_variance"]:
        reasons.append("variance")
    if learned["same_category_mAP"] < frozen["same_category_mAP"] - 0.03:
        reasons.append("mAP")
    if learned["same_category_recall_at_1"] < frozen["same_category_recall_at_1"] - 0.03:
        reasons.append("recall")
    if not (
        learned["same_category_mAP"] > frozen["same_category_mAP"]
        or learned["same_category_recall_at_1"] > frozen["same_category_recall_at_1"]
    ):
        reasons.append("no_downstream_gain")
    return {"go": len(reasons) == 0, "reasons": reasons}
