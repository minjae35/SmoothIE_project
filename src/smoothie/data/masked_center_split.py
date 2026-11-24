"""Family-aware ABO train split for the masked-center pilot.

A shared model number does not by itself merge two listings. A family is
merged only when brand, model number, and product type are each unambiguous
and identical. Item identity stays on item_id.
"""

from __future__ import annotations

import numpy as np

FIT_FAMILIES = 192
HOLD_FAMILIES = 48
BATCH_FAMILIES = 64
SEED = 0


def family_key(record: dict) -> str:
    brands = sorted(set(record.get("brands") or []))
    numbers = sorted(set(record.get("numbers") or []))
    types = sorted(set(record.get("types") or []))
    if len(brands) == 1 and len(numbers) == 1 and len(types) == 1:
        return f"{brands[0]}|{numbers[0]}|{types[0]}"
    return f"singleton:{record['spin_id']}"


def group_families(records: dict[str, dict]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for spin_id, record in records.items():
        grouped.setdefault(family_key(record), []).append(spin_id)
    return {key: sorted(members) for key, members in grouped.items()}


def choose_families(
    families: dict[str, list[str]],
    seed: int = SEED,
    n_fit: int = FIT_FAMILIES,
    n_hold: int = HOLD_FAMILIES,
) -> dict:
    keys = sorted(families)
    if len(keys) < n_fit + n_hold:
        raise RuntimeError(f"need {n_fit + n_hold} families, found {len(keys)}")
    rng = np.random.default_rng(seed)
    order = [keys[int(index)] for index in rng.permutation(len(keys))]
    hold = order[:n_hold]
    fit = order[n_hold : n_hold + n_fit]
    hold_spins = [spin for key in hold for spin in families[key]]
    fit_spins = [spin for key in fit for spin in families[key]]
    if set(hold_spins) & set(fit_spins):
        raise RuntimeError("a spin is in both fit and holdout")
    return {
        "seed": int(seed),
        "fit_families": fit,
        "holdout_families": hold,
        "fit_spins": fit_spins,
        "holdout_spins": hold_spins,
        "n_families": len(keys),
    }


def _cycle(has_near: bool, has_mid: bool) -> tuple[str, ...]:
    if has_near and has_mid:
        return ("near", "near", "near", "near", "mid")
    if has_near:
        return ("near",)
    if has_mid:
        return ("mid",)
    raise RuntimeError("a family has no usable pair")


def pair_at(near: list, mid: list, cursor: int) -> tuple[list, str, bool]:
    pattern = _cycle(bool(near), bool(mid))
    kind = pattern[cursor % len(pattern)]
    pool = near if kind == "near" else mid
    if pattern == ("near", "near", "near", "near", "mid"):
        occurrence = (cursor - cursor // 5) if kind == "near" else (cursor // 5)
    else:
        occurrence = cursor
    pair = pool[occurrence % len(pool)]
    return [str(pair[0]), int(pair[1]), int(pair[2])], kind, pattern != ("near", "near", "near", "near", "mid")


def build_schedule(fit_families: list[str], pairs: dict[str, dict], steps: int = 1000, batch_families: int = BATCH_FAMILIES, seed: int = SEED) -> dict:
    """One pair from each of 64 distinct families per update."""
    if len(fit_families) % batch_families != 0:
        raise ValueError("batch size must divide the number of fit families")
    rng = np.random.default_rng(seed)
    needed = steps * batch_families
    sequence: list[str] = []
    while len(sequence) < needed:
        permutation = [fit_families[int(index)] for index in rng.permutation(len(fit_families))]
        sequence.extend(permutation)
    sequence = sequence[:needed]
    cursors = {family: 0 for family in fit_families}
    families = []
    spins = []
    anchor = []
    partner = []
    kind = []
    substituted = 0
    for family in sequence:
        row = pairs[family]
        pair, pair_kind, was_substituted = pair_at(row["near"], row["mid"], cursors[family])
        cursors[family] += 1
        families.append(family)
        spins.append(pair[0])
        anchor.append(pair[1])
        partner.append(pair[2])
        kind.append(0 if pair_kind == "near" else 1)
        substituted += int(was_substituted)
    family_array = np.asarray(families)
    for start in range(0, needed, batch_families):
        batch = family_array[start : start + batch_families].tolist()
        if len(set(batch)) != batch_families:
            raise RuntimeError("a batch repeated a family")
    counts = np.asarray(list(cursors.values()))
    return {
        "family": family_array,
        "spin": np.asarray(spins),
        "anchor": np.asarray(anchor, dtype=np.int16),
        "partner": np.asarray(partner, dtype=np.int16),
        "kind": np.asarray(kind, dtype=np.int8),
        "near_fraction": float(np.mean(np.asarray(kind) == 0)),
        "substituted_draws": int(substituted),
        "draws_per_family_min": int(counts.min()),
        "draws_per_family_max": int(counts.max()),
    }


def leakage_issues(records: dict[str, dict], split: dict) -> list[str]:
    issues = []
    fit = set(split["fit_spins"])
    hold = set(split["holdout_spins"])
    if fit & hold:
        issues.append("fit and holdout share a spin")
    items: dict[str, str] = {}
    family_of = {}
    for spin_id in fit | hold:
        record = records.get(spin_id)
        if record is None:
            issues.append(f"missing metadata for {spin_id}")
            continue
        if record.get("split") != "train":
            issues.append(f"{spin_id} is not train")
        for item_id in record.get("items") or []:
            owner = items.get(item_id)
            if owner is not None and owner != spin_id:
                issues.append(f"item {item_id} is in {owner} and {spin_id}")
            items[item_id] = spin_id
        family_of[spin_id] = family_key(record)
    fit_families = {family_of[spin_id] for spin_id in fit if spin_id in family_of}
    hold_families = {family_of[spin_id] for spin_id in hold if spin_id in family_of}
    if fit_families & hold_families:
        issues.append("a brand-model-type family crosses fit and holdout")
    return issues
