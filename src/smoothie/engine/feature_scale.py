"""Ranking loss on fixed MA-5 windows.

A positive window is another view of the same spin and shares no source
frame with either query window. The hard negative is chosen from other
families by frozen MA-5 cosine, then the loss is applied to scaled features.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from smoothie.engine.masked_center import MOVING_AVERAGE, apply_five, window_neighbors

TEMPERATURE = 0.1
BATCH_FAMILIES = 64


def window_frames(center: int, closed: bool, available: set[int]) -> frozenset[int] | None:
    neighbors = window_neighbors(center, closed, available)
    if neighbors is None:
        return None
    return frozenset((int(center), *[int(item) for item in neighbors]))


def moving_average(center: np.ndarray, neighbors: np.ndarray) -> np.ndarray:
    """Unit mean of t-2, t-1, t, t+1, t+2. Neighbors are stored without t."""
    return apply_five(center, neighbors, MOVING_AVERAGE).astype(np.float32)


def positive_candidates(query_frames: frozenset[int], partner_frames: frozenset[int], windows: dict[int, frozenset[int]]) -> list[int]:
    blocked = query_frames | partner_frames
    return sorted(azimuth for azimuth, frames in windows.items() if frames.isdisjoint(blocked))


def assert_positive_separated(query_frames: frozenset[int], partner_frames: frozenset[int], positive_frames: frozenset[int]) -> None:
    if not positive_frames.isdisjoint(query_frames | partner_frames):
        raise RuntimeError("a positive window shares a source frame with a query")
    if positive_frames == query_frames or positive_frames == partner_frames:
        raise RuntimeError("the positive window is a query window")


def ranking_loss(query: torch.Tensor, partner: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
    """Batch mean of softplus(-min(m(q), m(q')) / 0.1)."""
    if query.shape != partner.shape or query.shape != positive.shape or query.shape != negative.shape:
        raise ValueError("query, partner, positive, and negative must share a shape")
    margin_query = (query * positive).sum(dim=-1) - (query * negative).sum(dim=-1)
    margin_partner = (partner * positive).sum(dim=-1) - (partner * negative).sum(dim=-1)
    return F.softplus(-torch.minimum(margin_query, margin_partner) / TEMPERATURE).mean()


def hard_negative_index(query: torch.Tensor, partner: torch.Tensor, gallery: torch.Tensor) -> torch.Tensor:
    """Most similar other-family gallery row under max cosine with either query."""
    if query.shape[0] != gallery.shape[0]:
        raise ValueError("each family contributes one gallery window")
    similarity = torch.maximum(query @ gallery.mT, partner @ gallery.mT)
    own = torch.eye(query.shape[0], dtype=torch.bool, device=similarity.device)
    similarity = similarity.masked_fill(own, -2.0)
    return similarity.argmax(dim=1)


def build_ranking_schedule(
    families: list[str],
    near: dict[str, list],
    mid: dict[str, list],
    candidates: dict[tuple, list[int]],
    steps: int = 1000,
    batch_families: int = BATCH_FAMILIES,
    seed: int = 0,
) -> dict:
    """64 distinct families per update, with a 4:1 small/moderate cycle when both exist."""
    eligible = [family for family in families if near.get(family) or mid.get(family)]
    if len(eligible) < batch_families:
        raise RuntimeError(f"need at least {batch_families} families with a valid example")
    rng = np.random.default_rng(seed)
    batches: list[list[str]] = []
    while len(batches) < steps:
        permutation = [eligible[int(index)] for index in rng.permutation(len(eligible))]
        for start in range(0, len(permutation) - batch_families + 1, batch_families):
            batches.append(permutation[start : start + batch_families])
            if len(batches) == steps:
                break
    cursors = {family: 0 for family in eligible}
    family_rows = []
    spins = []
    query = []
    partner = []
    positive = []
    kind = []
    substituted = 0
    for batch in batches:
        if len(set(batch)) != batch_families:
            raise RuntimeError("a batch repeated a family")
        for family in batch:
            pair, pair_kind, was_substituted = _pair_at(near[family], mid[family], cursors[family])
            cursors[family] += 1
            key = (str(pair[0]), int(pair[1]), int(pair[2]))
            pool = candidates[key]
            if not pool:
                raise RuntimeError("a scheduled pair has no separated positive")
            chosen = int(pool[int(rng.integers(0, len(pool)))])
            family_rows.append(family)
            spins.append(key[0])
            query.append(key[1])
            partner.append(key[2])
            positive.append(chosen)
            kind.append(0 if pair_kind == "near" else 1)
            substituted += int(was_substituted)
    counts = np.asarray(list(cursors.values()))
    return {
        "family": np.asarray(family_rows),
        "spin": np.asarray(spins),
        "query": np.asarray(query, dtype=np.int16),
        "partner": np.asarray(partner, dtype=np.int16),
        "positive": np.asarray(positive, dtype=np.int16),
        "kind": np.asarray(kind, dtype=np.int8),
        "eligible_families": eligible,
        "near_fraction": float(np.mean(np.asarray(kind) == 0)),
        "substituted_draws": int(substituted),
        "draws_per_family_min": int(counts.min()),
        "draws_per_family_max": int(counts.max()),
    }


def _pair_at(near: list, mid: list, cursor: int) -> tuple[list, str, bool]:
    if near and mid:
        pattern = ("near", "near", "near", "near", "mid")
    elif near:
        pattern = ("near",)
    elif mid:
        pattern = ("mid",)
    else:
        raise RuntimeError("a family has no usable pair")
    pair_kind = pattern[cursor % len(pattern)]
    pool = near if pair_kind == "near" else mid
    if pattern == ("near", "near", "near", "near", "mid"):
        occurrence = (cursor - cursor // 5) if pair_kind == "near" else (cursor // 5)
    else:
        occurrence = cursor
    return pool[occurrence % len(pool)], pair_kind, pattern != ("near", "near", "near", "near", "mid")
