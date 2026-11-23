"""Fit, holdout, bank, and pair schedule for the relational readout.

Sampling does not look at category labels. A linked group contributes one
spin in this build; shared listings are rejected rather than repaired.
"""

from __future__ import annotations

import numpy as np

FIT_GROUPS = 192
HOLD_GROUPS = 48
BANK_VIEWS = 8
BATCH_GROUPS = 64
STEPS = 1000
SEED = 0
AZIMUTHS = 72


def circular_distance(left: int, right: int) -> int:
    gap = abs(int(left) - int(right)) % AZIMUTHS
    return min(gap, AZIMUTHS - gap)


def choose_split(
    candidate_ids: list[str],
    excluded_ids: set[str],
    seed: int = SEED,
    n_fit: int = FIT_GROUPS,
    n_hold: int = HOLD_GROUPS,
) -> dict:
    """Seed the draw only after the previously used groups are removed."""
    pool = sorted(set(candidate_ids) - set(excluded_ids))
    if len(pool) < n_fit + n_hold:
        raise RuntimeError(f"need {n_fit + n_hold} unused groups, found {len(pool)}")
    rng = np.random.default_rng(seed)
    order = [pool[int(index)] for index in rng.permutation(len(pool))]
    holdout = order[:n_hold]
    fit = order[n_hold : n_hold + n_fit]
    if set(holdout) & set(fit):
        raise RuntimeError("fit and holdout overlap")
    if (set(holdout) | set(fit)) & set(excluded_ids):
        raise RuntimeError("an excluded group re-entered the split")
    return {
        "seed": int(seed),
        "fit_groups": fit,
        "holdout_groups": holdout,
        "n_pool": len(pool),
        "n_excluded": len(set(candidate_ids) & set(excluded_ids)),
        "n_unused": len(pool) - n_fit - n_hold,
    }


def leakage_issues(meta: dict[str, dict], fit: list[str], holdout: list[str], bank_groups: list[str]) -> list[str]:
    """Object and listing leaks. ``meta`` maps a group to split, spins, and listings."""
    issues = []
    fit_set = set(fit)
    hold_set = set(holdout)
    if fit_set & hold_set:
        issues.append("fit and holdout share a group")
    if set(bank_groups) != fit_set:
        issues.append("the reference bank is not exactly the fit groups")
    if len(bank_groups) != len(fit_set):
        issues.append("a fit group is repeated in the bank")
    listings: dict[str, str] = {}
    for group_id in list(fit_set | hold_set):
        row = meta.get(group_id)
        if row is None:
            issues.append(f"missing metadata for {group_id}")
            continue
        if row.get("split") != "train":
            issues.append(f"{group_id} is not a train group")
        spins = list(row.get("spin_ids") or [])
        if spins != [group_id]:
            issues.append(f"{group_id} is not a singleton spin")
        for listing in row.get("listing_ids") or []:
            owner = listings.get(listing)
            if owner is not None and owner != group_id:
                issues.append(f"listing {listing} is in {owner} and {group_id}")
            listings[listing] = group_id
    return issues


def select_bank(fit_groups: list[str], passed: dict[str, list[int]], seed: int = SEED, n_views: int = BANK_VIEWS) -> dict[str, list[int]]:
    """Fixed views. The generator advances in fit order and is then stored."""
    rng = np.random.default_rng(seed)
    chosen = {}
    for group_id in fit_groups:
        views = sorted(int(azimuth) for azimuth in passed[group_id])
        if len(views) < n_views:
            raise RuntimeError(f"{group_id} has {len(views)} passed views, need {n_views}")
        pick = [views[int(index)] for index in rng.choice(len(views), size=n_views, replace=False)]
        chosen[group_id] = sorted(pick)
    return chosen


def _pattern(has_near: bool, has_mid: bool) -> tuple[str, ...]:
    if has_near and has_mid:
        return ("near", "near", "near", "near", "mid")
    if has_near:
        return ("near",)
    if has_mid:
        return ("mid",)
    raise RuntimeError("a group has no catalog pair")


def pair_at(near: list, mid: list, cursor: int) -> tuple[list[int], str, bool]:
    """Cycle valid pairs. The flag is true when the 4:1 pattern cannot be met."""
    pattern = _pattern(bool(near), bool(mid))
    kind = pattern[cursor % len(pattern)]
    pool = near if kind == "near" else mid
    if pattern == ("near", "near", "near", "near", "mid"):
        occurrence = (cursor - cursor // 5) if kind == "near" else (cursor // 5)
    else:
        occurrence = cursor
    pair = pool[occurrence % len(pool)]
    substituted = pattern != ("near", "near", "near", "near", "mid")
    return [int(pair[0]), int(pair[1])], kind, substituted


def build_schedule(
    fit_groups: list[str],
    catalog: dict[str, dict],
    steps: int = STEPS,
    batch_groups: int = BATCH_GROUPS,
    seed: int = SEED,
) -> dict:
    """Group-uniform draws. Each batch contains distinct groups."""
    if steps < 1 or batch_groups < 1:
        raise ValueError("steps and batch size must be positive")
    if len(fit_groups) % batch_groups != 0:
        raise ValueError("batch size must divide the number of fit groups")
    rng = np.random.default_rng(seed)
    needed = steps * batch_groups
    sequence: list[str] = []
    while len(sequence) < needed:
        permutation = [fit_groups[int(index)] for index in rng.permutation(len(fit_groups))]
        sequence.extend(permutation)
    sequence = sequence[:needed]
    cursors = {group_id: 0 for group_id in fit_groups}
    groups = []
    anchor = []
    partner = []
    kind = []
    substituted = 0
    for group_id in sequence:
        row = catalog[group_id]
        pair, pair_kind, was_substituted = pair_at(row["near"], row["mid"], cursors[group_id])
        cursors[group_id] += 1
        groups.append(group_id)
        anchor.append(pair[0])
        partner.append(pair[1])
        kind.append(0 if pair_kind == "near" else 1)
        substituted += int(was_substituted)
    group_array = np.asarray(groups)
    for start in range(0, needed, batch_groups):
        batch = group_array[start : start + batch_groups]
        if len(set(batch.tolist())) != batch_groups:
            raise RuntimeError("a batch repeated a group")
    counts = {group_id: int(cursors[group_id]) for group_id in fit_groups}
    count_values = np.asarray(list(counts.values()))
    return {
        "group": group_array,
        "anchor": np.asarray(anchor, dtype=np.int16),
        "partner": np.asarray(partner, dtype=np.int16),
        "kind": np.asarray(kind, dtype=np.int8),
        "near_fraction": float(np.mean(np.asarray(kind) == 0)),
        "substituted_draws": int(substituted),
        "draws_per_group_min": int(count_values.min()),
        "draws_per_group_max": int(count_values.max()),
    }


def nonlocal_candidates(anchor: int, partner: int, passed: list[int]) -> list[int]:
    found = []
    blocked = {int(anchor), int(partner)}
    for azimuth in sorted(int(value) for value in passed):
        if azimuth in blocked:
            continue
        if circular_distance(anchor, azimuth) in (4, 18):
            found.append(azimuth)
    return found


def pick_nonlocal(anchor: int, partner: int, passed: list[int], vectors: dict[int, np.ndarray]) -> dict | None:
    """Pick the 20° or 90° view whose frozen distance is closest to the main pair."""
    chosen = None
    main = vectors[int(anchor)]
    partner_vector = vectors[int(partner)]
    main_distance = float(1.0 - np.dot(main, partner_vector))
    for azimuth in nonlocal_candidates(anchor, partner, passed):
        vector = vectors.get(azimuth)
        if vector is None:
            continue
        distance = float(1.0 - np.dot(main, vector))
        gap = abs(distance - main_distance)
        rank = (gap, distance, azimuth)
        if chosen is None or rank < chosen[0]:
            chosen = (
                rank,
                {
                    "azimuth": azimuth,
                    "main_distance": main_distance,
                    "nonlocal_distance": distance,
                    "gap": gap,
                    "offset": circular_distance(anchor, azimuth),
                },
            )
    if chosen is None:
        return None
    return chosen[1]


def _first_with_candidate(row: dict, vectors: dict[int, np.ndarray]) -> tuple[list[int], str, dict] | None:
    for pair_kind, pool in (("near", row["near"]), ("mid", row["mid"])):
        for pair in pool:
            candidate = pick_nonlocal(int(pair[0]), int(pair[1]), row["passed"], vectors)
            if candidate is not None:
                return [int(pair[0]), int(pair[1])], pair_kind, candidate
    return None


def assign_nonlocal(schedule: dict, catalog: dict[str, dict], vectors: dict[str, dict[int, np.ndarray]]) -> dict:
    """Keep the main anchor. A draw without a 20°/90° view is replaced in both arms."""
    groups = schedule["group"]
    anchor = schedule["anchor"].astype(np.int16).copy()
    partner = schedule["partner"].astype(np.int16).copy()
    kind = schedule["kind"].astype(np.int8).copy()
    nonlocal_partner = np.full(len(groups), -1, dtype=np.int16)
    gaps = np.empty(len(groups), dtype=np.float64)
    offsets = np.empty(len(groups), dtype=np.int16)
    replaced = 0
    for index, group_id in enumerate(groups.tolist()):
        row = catalog[group_id]
        group_vectors = vectors[group_id]
        pick = pick_nonlocal(int(anchor[index]), int(partner[index]), row["passed"], group_vectors)
        if pick is None:
            found = _first_with_candidate(row, group_vectors)
            if found is None:
                raise RuntimeError(f"{group_id} has no 20°/90° partner for any catalog pair")
            pair, pair_kind, pick = found
            anchor[index] = pair[0]
            partner[index] = pair[1]
            kind[index] = 0 if pair_kind == "near" else 1
            replaced += 1
        nonlocal_partner[index] = int(pick["azimuth"])
        gaps[index] = float(pick["gap"])
        offsets[index] = int(pick["offset"])
    return {
        "group": groups,
        "anchor": anchor,
        "partner": partner,
        "nonlocal": nonlocal_partner,
        "kind": kind,
        "gap": gaps.astype(np.float32),
        "replaced_draws": int(replaced),
        "near_fraction": float(np.mean(kind == 0)),
        "gap_mean": float(gaps.mean()),
        "gap_median": float(np.median(gaps)),
        "offset_20": int(np.sum(offsets == 4)),
        "offset_90": int(np.sum(offsets == 18)),
        "coverage": float(np.mean(nonlocal_partner >= 0)),
    }
