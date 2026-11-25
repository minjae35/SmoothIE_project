"""Lock 64 mesh families before any SH render or score.

The pool is the 162 Proposed training families. Order is the existing seed-0
eligible permutation. A family is linked only when a listing in its saved
split group has a 3dmodel_id present in the official 3D index. Same GLB,
shared listing, and same split-group variants keep the earliest family.
Seats are then Hamilton-allocated by product type. This script does not
download meshes or render.
"""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LISTINGS = Path("/tmp/abo_meta/listings/metadata")
INDEX = Path("/workspace/datasets/ABO/metadata_3d/3dmodels.csv.gz")
SPLIT = ROOT / "outputs/abo_prep/split.json"
WHOLE = ROOT / "outputs/smoothie_analysis/whole_partial/manifest.json"
SPATIAL = ROOT / "outputs/smoothie_analysis/spatial_readout/split_manifest.json"
OLD = ROOT / "outputs/smoothie_analysis/masked_center/manifest.json"
PROTOCOL = ROOT / "outputs/smoothie_analysis/metric_validity/protocol.json"
OUT = ROOT / "outputs/smoothie_analysis/sh64_fit64/cohort.json"
SEED = 0
TARGET = 64


def values(row: dict, key: str) -> list[str]:
    found = []
    for entry in row.get(key) or []:
        if isinstance(entry, dict) and entry.get("value"):
            found.append(str(entry["value"]))
    return sorted(set(found))


def family_key(brands: list[str], numbers: list[str], types: list[str], spin_id: str) -> str:
    if len(brands) == 1 and len(numbers) == 1 and len(types) == 1:
        return f"{brands[0]}|{numbers[0]}|{types[0]}"
    return f"singleton:{spin_id}"


def eligible_order() -> list[str]:
    spatial = json.loads(SPATIAL.read_text())
    old = json.loads(OLD.read_text())
    eligible = sorted(
        {row["family"] for row in spatial["train_rows"]}
        - set(old["holdout_families"])
        - {row["family"] for row in spatial["hold_rows"]}
    )
    if len(eligible) != 1171:
        raise RuntimeError(f"expected 1171 eligible families, found {len(eligible)}")
    permutation = np.random.default_rng(SEED).permutation(len(eligible))
    return [eligible[int(index)] for index in permutation]


def hamilton(counts: dict[str, int], seats: int) -> dict[str, int]:
    total = sum(counts.values())
    if total < seats:
        raise RuntimeError(f"need {seats} families, found {total}")
    raw = {key: seats * count / total for key, count in counts.items()}
    base = {key: int(raw[key]) for key in counts}
    left = seats - sum(base.values())
    rank = sorted(counts, key=lambda key: (-(raw[key] - base[key]), -counts[key], key))
    for key in rank[:left]:
        base[key] += 1
    if sum(base.values()) != seats:
        raise RuntimeError("seat allocation did not sum to 64")
    return base


def main() -> None:
    whole = json.loads(WHOLE.read_text())
    train = {family: row["spin_id"] for family, row in whole["families"].items()}
    if len(train) != 162:
        raise RuntimeError(f"expected 162 training families, found {len(train)}")
    order = eligible_order()
    rank = {family: index for index, family in enumerate(order)}
    missing_order = sorted(set(train) - set(rank))
    if missing_order:
        raise RuntimeError(f"{len(missing_order)} training families are outside the eligible order")
    blocked = set(whole["internal_holdout_families"])
    protocol = json.loads(PROTOCOL.read_text())
    confirmation = protocol["protocol"]["confirmation_split"]["families"]
    if len(confirmation) != 32:
        raise RuntimeError("confirmation list is not the saved 32")
    blocked.update(confirmation)

    split = json.loads(SPLIT.read_text())
    group_of_spin = {}
    official = {"train": set(), "val": set(), "test": set()}
    for group in split["groups"]:
        for spin_id in group["spin_ids"]:
            group_of_spin[spin_id] = group
        if group.get("split") in official:
            official[group["split"]].update(group["spin_ids"])

    wanted_spins = set(train.values())
    models = {}
    with gzip.open(INDEX, "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            models[row["3dmodel_id"]] = row

    linked = defaultdict(list)
    for path in sorted(LISTINGS.glob("*.json.gz")):
        with gzip.open(path, "rt") as handle:
            for line in handle:
                row = json.loads(line)
                spin_id = row.get("spin_id")
                if spin_id not in wanted_spins:
                    continue
                model_id = row.get("3dmodel_id") or ""
                brands = [value.strip().lower() for value in values(row, "brand")]
                numbers = [value.strip() for value in values(row, "model_number")]
                types = values(row, "product_type")
                linked[spin_id].append(
                    {
                        "item_id": row["item_id"],
                        "spin_id": spin_id,
                        "model_id": model_id,
                        "in_index": model_id in models,
                        "family_key": family_key(brands, numbers, types, spin_id or ""),
                        "brand": brands,
                        "number": numbers,
                        "type": types,
                    }
                )

    excluded = []
    candidates = []
    for family, spin_id in train.items():
        group = group_of_spin.get(spin_id)
        listings = linked.get(spin_id, [])
        indexed = [row for row in listings if row["in_index"]]
        reason = None
        if family in blocked:
            reason = "internal_dev_or_confirmation"
        elif spin_id in official["test"] or spin_id in official["val"]:
            reason = "official_val_or_test"
        elif group is None:
            reason = "missing_split_group"
        elif not indexed:
            reason = "no_indexed_3d_model"
        if reason:
            excluded.append({"family": family, "spin_id": spin_id, "reason": reason, "listings": len(listings)})
            continue
        chosen_listing = sorted(indexed, key=lambda row: (row["model_id"], row["item_id"]))[0]
        model = models[chosen_listing["model_id"]]
        candidates.append(
            {
                "family": family,
                "category": family.split("|")[-1],
                "spin_id": spin_id,
                "group_id": group["group_id"],
                "listing_ids": group["listing_ids"],
                "item_id": chosen_listing["item_id"],
                "model_id": chosen_listing["model_id"],
                "path": model["path"],
                "vertices": int(model["vertices"]),
                "faces": int(model["faces"]),
                "order": rank[family],
                "alternate_model_ids": sorted({row["model_id"] for row in indexed if row["model_id"] != chosen_listing["model_id"]}),
            }
        )

    candidates.sort(key=lambda row: row["order"])
    kept = []
    seen_model = {}
    seen_listing = {}
    seen_group = {}
    for row in candidates:
        reason = None
        if row["model_id"] in seen_model:
            reason = "same_glb"
        elif any(item in seen_listing for item in row["listing_ids"]):
            reason = "shared_listing"
        elif row["group_id"] in seen_group:
            reason = "linked_variant"
        if reason:
            excluded.append({**{key: row[key] for key in ("family", "spin_id", "model_id")}, "reason": reason})
            continue
        seen_model[row["model_id"]] = row["family"]
        seen_group[row["group_id"]] = row["family"]
        for item in row["listing_ids"]:
            seen_listing[item] = row["family"]
        kept.append(row)

    by_category = defaultdict(list)
    for row in kept:
        by_category[row["category"]].append(row)
    counts = {key: len(value) for key, value in by_category.items()}
    allocation = hamilton(counts, TARGET)
    selected = []
    not_seated = []
    for category, rows in by_category.items():
        take = allocation[category]
        selected.extend(rows[:take])
        for row in rows[take:]:
            not_seated.append({**{key: row[key] for key in ("family", "spin_id", "category", "model_id")}, "reason": "outside_category_quota"})
    selected.sort(key=lambda row: row["order"])
    if len(selected) != TARGET:
        raise RuntimeError(f"selected {len(selected)}")
    selected_counts = defaultdict(int)
    for row in selected:
        selected_counts[row["category"]] += 1
    retrieval_undefined = sorted(key for key, count in selected_counts.items() if count < 2)
    for index, row in enumerate(selected):
        row["cohort_index"] = index
        row["same_category_distractors"] = selected_counts[row["category"]] - 1
        row["retrieval_defined"] = row["category"] not in retrieval_undefined
        row.pop("order")

    payload = {
        "locked_before_render": True,
        "pool": "proposed_training_families",
        "pool_size": 162,
        "order": "eligible_order seed 0",
        "allocation": "hamilton by product type",
        "target": TARGET,
        "indexed_models": len(models),
        "linked_before_dedup": len(candidates),
        "after_dedup": len(kept),
        "category_counts_after_dedup": dict(sorted(counts.items())),
        "allocation_seats": dict(sorted(allocation.items())),
        "selected_category_counts": dict(sorted(selected_counts.items())),
        "retrieval_undefined_categories": retrieval_undefined,
        "overlap_internal_dev": sorted(set(row["family"] for row in selected) & set(whole["internal_holdout_families"])),
        "overlap_confirmation": sorted(set(row["family"] for row in selected) & set(confirmation)),
        "excluded": excluded,
        "outside_quota": not_seated,
        "families": selected,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({
        "linked_before_dedup": len(candidates),
        "after_dedup": len(kept),
        "selected": len(selected),
        "categories": len(selected_counts),
        "retrieval_undefined": retrieval_undefined,
        "no_model": sum(row["reason"] == "no_indexed_3d_model" for row in excluded),
    }, indent=2))


if __name__ == "__main__":
    main()
