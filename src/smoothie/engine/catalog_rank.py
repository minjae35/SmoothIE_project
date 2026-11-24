"""Catalog-to-spin ranking on frozen CLS features.

The positive score is the best view of the same spin. Other views of that
spin are not pulled. Negatives are other families. Same-family spins are
left out of both sides.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from smoothie.engine.feature_scale import TEMPERATURE


def circular_separation(left: int, right: int, closed: bool, turn: int = 72) -> int:
    if closed:
        raw = (int(right) - int(left)) % turn
        return min(raw, turn - raw)
    return abs(int(right) - int(left))


def angle_pairs(azimuths, closed: bool, steps: int) -> list[tuple[int, int]]:
    ordered = sorted(int(azimuth) for azimuth in azimuths)
    found = []
    for index, left in enumerate(ordered):
        for right in ordered[index + 1 :]:
            if circular_separation(left, right, closed) == steps:
                found.append((left, right))
    return found


def best_view_cosine(query: torch.Tensor, views: torch.Tensor) -> torch.Tensor:
    """Max cosine between each query and its own candidate views."""
    if query.ndim != 2 or views.ndim != 3 or query.shape[0] != views.shape[0] or query.shape[-1] != views.shape[-1]:
        raise ValueError("expected query (B, D) and views (B, V, D)")
    return (query.unsqueeze(1) * views).sum(dim=-1).max(dim=1).values


def masked_max_cosine(query: torch.Tensor, gallery: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """Max cosine against gallery rows marked True. Disallowed rows cannot win."""
    if query.ndim != 2 or gallery.ndim != 2 or allowed.shape != (query.shape[0], gallery.shape[0]):
        raise ValueError("allowed must be (batch, gallery)")
    scores = query @ gallery.transpose(0, 1)
    return scores.masked_fill(~allowed, -2.0).max(dim=1).values


def catalog_ranking_loss(query: torch.Tensor, own_views: torch.Tensor, gallery: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """softplus(-(best own view - best allowed negative) / 0.1), averaged over the batch."""
    margin = best_view_cosine(query, own_views) - masked_max_cosine(query, gallery, allowed)
    return F.softplus(-margin / TEMPERATURE).mean()


def cross_object_cosine(centroids: np.ndarray) -> float:
    """Mean off-diagonal cosine of one unit centroid per object."""
    matrix = np.asarray(centroids, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 2:
        raise ValueError("need at least two object centroids")
    similarity = matrix @ matrix.T
    return float(similarity[~np.eye(matrix.shape[0], dtype=bool)].mean())
