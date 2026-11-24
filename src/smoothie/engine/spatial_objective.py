"""One catalog-to-spin ranking loss on a 5° view pair.

The positive score is the worse of the two adjacent views. There is no
separate term that pulls those two views together, and no second loss.
Same-family frames are not negatives. The numbers below are the run, not a
search.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import functional as F

from smoothie.data.abo import ROI_AZIMUTHS
from smoothie.engine.catalog_rank import circular_separation, masked_max_cosine
from smoothie.engine.feature_scale import TEMPERATURE

EPOCHS = 8
BATCH = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.01
SEED = 0
SMOKE_STEPS = 5
BOOTSTRAP = 2000
D5_RELATIVE_REDUCTION = 0.05
STRUCTURE_FRACTION = 0.90
MAP_GAIN = 0.01
ATTENTION_ENTROPY_MAX = 0.95


def update_steps(n_queries: int, batch: int = BATCH, epochs: int = EPOCHS) -> int:
    """One fixed pass count. The step total follows the locked split size."""
    if n_queries < batch:
        raise ValueError(f"need at least {batch} training queries, found {n_queries}")
    if epochs != EPOCHS or batch != BATCH:
        raise ValueError("the update budget is fixed")
    return epochs * math.ceil(n_queries / batch)


def adjacent_views(azimuths, closed: bool) -> list[tuple[int, int]]:
    """Non-ROI frames whose circular separation is one 5° step."""
    usable = sorted(int(azimuth) for azimuth in azimuths if int(azimuth) not in ROI_AZIMUTHS)
    found = []
    for index, left in enumerate(usable):
        for right in usable[index + 1 :]:
            if circular_separation(left, right, closed) == 1:
                found.append((left, right))
    return found


def pair_ranking_loss(
    query: torch.Tensor,
    pair: torch.Tensor,
    gallery: torch.Tensor,
    allowed: torch.Tensor,
) -> torch.Tensor:
    """softplus(-(min cosine of the 5° pair - best allowed negative) / 0.1)."""
    if pair.ndim != 3 or pair.shape[1] != 2 or query.shape != (pair.shape[0], pair.shape[-1]):
        raise ValueError("the positive is exactly two views of the same product")
    positive = (query.unsqueeze(1) * pair).sum(dim=-1).min(dim=1).values
    negative = masked_max_cosine(query, gallery, allowed)
    return F.softplus(-(positive - negative) / TEMPERATURE).mean()


def family_mean_delta(left: np.ndarray, right: np.ndarray, families: list[str], rng: np.random.Generator, draws: int = BOOTSTRAP) -> dict:
    """Paired bootstrap that resamples families, each family weighted once."""
    if draws != BOOTSTRAP:
        raise ValueError("the bootstrap count is fixed")
    if len(left) != len(right) or len(left) != len(families):
        raise ValueError("paired scores need one family label per row")
    names = sorted(set(families))
    if len(names) < 2:
        raise ValueError("family bootstrap needs at least two families")
    labels = np.asarray(families)
    left_mean = np.asarray([left[labels == name].mean() for name in names], dtype=np.float64)
    right_mean = np.asarray([right[labels == name].mean() for name in names], dtype=np.float64)
    draw = rng.integers(0, len(names), size=(draws, len(names)))
    delta = right_mean[draw].mean(axis=1) - left_mean[draw].mean(axis=1)
    low, high = np.quantile(delta, [0.025, 0.975])
    return {
        "families": len(names),
        "point": float(right_mean.mean() - left_mean.mean()),
        "ci95": [float(low), float(high)],
        "entirely_positive": bool(low > 0.0),
        "entirely_negative": bool(high < 0.0),
    }
