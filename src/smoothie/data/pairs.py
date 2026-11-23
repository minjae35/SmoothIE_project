"""Eligible ABO train pairs for the 80/20 SmoothIE mixture.

5° small pairs come from the stored measurements. 10° moderate pairs are
measured once with the same crop, mask, and frozen tertiles, then cached.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from smoothie.data.abo import (
    ROI_AZIMUTHS,
    appearance_change,
    change_bin,
    crop_square,
    fit_white_canvas,
    foreground_mask,
)
from smoothie.data.store import abo_training_image_path, load_spin_buckets, select_eligible_manifest

ROOT = Path(__file__).resolve().parents[3]


def _edges() -> tuple[float, float]:
    payload = json.loads((ROOT / "outputs" / "abo_prep" / "train_tertiles.json").read_text())
    return float(payload["edges"]["small_max"]), float(payload["edges"]["moderate_max"])


def _train_records() -> list[dict]:
    chosen = {row["spin_id"] for row in select_eligible_manifest(load_spin_buckets()) if row["split"] == "train"}
    if len(chosen) != 1972:
        raise RuntimeError(f"expected 1972 eligible train spins, found {len(chosen)}")
    found = []
    with (ROOT / "outputs" / "abo_prep" / "spin_records.jsonl").open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record["spin_id"] not in chosen:
                continue
            if record.get("split") != "train" or record.get("status") != "ok":
                raise RuntimeError(f"eligible train spin {record['spin_id']} is not an ok train record")
            found.append(record)
    if len(found) != 1972:
        raise RuntimeError(f"pair records cover {len(found)} of 1972 train spins")
    return found


def passed_azimuths(record: dict) -> set[int]:
    """Views that passed the stored truncation and occupancy check.

    A measured 5° pair means both endpoints passed. A rejected pair means at
    least one endpoint failed. Views that stay ambiguous are left out.
    """
    known: dict[int, bool] = {}
    rejected = []
    for pair in record.get("pairs", []):
        left, right = int(pair["a0"]), int(pair["a1"])
        if (right - left) % 72 != 1:
            continue
        if pair.get("reason") == "view_rejected":
            rejected.append((left, right))
            continue
        if pair.get("reason") == "measured" or pair.get("valid") or pair.get("change") is not None:
            known[left] = True
            known[right] = True
    changed = True
    while changed:
        changed = False
        for left, right in rejected:
            if known.get(left) is True and right not in known:
                known[right] = False
                changed = True
            elif known.get(right) is True and left not in known:
                known[left] = False
                changed = True
    return {azimuth for azimuth, passed in known.items() if passed and azimuth not in ROI_AZIMUTHS}


def _keep_pairs(pairs: list, allowed: set[int]) -> list[list[int]]:
    kept = []
    for pair in pairs:
        left, right = int(pair[0]), int(pair[1])
        if left in allowed and right in allowed:
            kept.append([left, right])
    return kept


def _small_pairs(record: dict, low: float, high: float) -> list[list[int]]:
    pairs = []
    for pair in record["pairs"]:
        change = pair.get("change")
        if not pair.get("valid") or change is None or pair.get("near_static"):
            continue
        left, right = int(pair["a0"]), int(pair["a1"])
        if left in ROI_AZIMUTHS or right in ROI_AZIMUTHS:
            continue
        if (right - left) % 72 != 1:
            continue
        if change_bin(float(change), low, high) != "small":
            continue
        pairs.append([left, right])
    return pairs


_BUCKETS = None


def _buckets():
    global _BUCKETS
    if _BUCKETS is None:
        _BUCKETS = load_spin_buckets()
    return _BUCKETS


def _crop(spin_id: str, azimuth: int, square: list[float]) -> np.ndarray:
    relative = f"{spin_id[:2]}/{spin_id}/{spin_id}_{azimuth:02d}.jpg"
    path = abo_training_image_path(relative, buckets=_buckets())
    if "eligible/train" not in path.as_posix():
        raise RuntimeError(f"refusing a non-train image: {path}")
    with Image.open(path) as image:
        canvas = fit_white_canvas(image.convert("RGB"))
    origin_x, origin_y, side = (float(value) for value in square)
    return np.asarray(crop_square(canvas, origin_x, origin_y, side), dtype=np.uint8)


def moderate_pairs_for_record(record: dict, low: float, high: float, allowed: set[int] | None = None) -> list[list[int]]:
    if not record.get("closed_index"):
        return []
    square = record.get("square")
    if not square or len(square) != 3:
        raise RuntimeError(f"{record['spin_id']} has no stored crop square")
    passed = set(range(72)) if allowed is None else set(allowed)
    spin_id = record["spin_id"]
    crops = {}
    masks = {}
    for azimuth in range(72):
        if azimuth in ROI_AZIMUTHS or azimuth not in passed:
            continue
        rgb = _crop(spin_id, azimuth, square)
        crops[azimuth] = rgb
        masks[azimuth] = foreground_mask(rgb)
    found = []
    for left in range(72):
        right = (left + 2) % 72
        if left not in crops or right not in crops:
            continue
        measured = appearance_change(crops[left], masks[left], crops[right], masks[right])
        if not measured["valid"] or measured["change"] is None or measured["near_static"]:
            continue
        if change_bin(float(measured["change"]), low, high) != "moderate":
            continue
        found.append([left, right])
    return found


def _moderate_task(record: dict) -> tuple[str, list[list[int]]]:
    low, high = _edges()
    return record["spin_id"], moderate_pairs_for_record(record, low, high, passed_azimuths(record))


def build_catalog(destination: Path, workers: int = 16) -> dict:
    from concurrent.futures import ProcessPoolExecutor

    records = _train_records()
    low, high = _edges()
    small = {record["spin_id"]: _small_pairs(record, low, high) for record in records}
    squares = {record["spin_id"]: record["square"] for record in records}
    moderate: dict[str, list] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, (spin_id, pairs) in enumerate(pool.map(_moderate_task, records), start=1):
            moderate[spin_id] = pairs
            if index % 100 == 0 or index == len(records):
                print(f"moderate pairs {index}/{len(records)}", flush=True)
    catalog = []
    missing_small = 0
    missing_moderate = 0
    for record in records:
        spin_id = record["spin_id"]
        near = small[spin_id]
        mid = moderate[spin_id]
        if not near:
            missing_small += 1
        if not mid:
            missing_moderate += 1
        if not near and not mid:
            continue
        catalog.append(
            {
                "spin_id": spin_id,
                "square": squares[spin_id],
                "near": near,
                "mid": mid,
            }
        )
    payload = {
        "n_eligible_train": 1972,
        "n_catalog": len(catalog),
        "missing_small": missing_small,
        "missing_moderate": missing_moderate,
        "near_pairs": int(sum(len(row["near"]) for row in catalog)),
        "moderate_pairs": int(sum(len(row["mid"]) for row in catalog)),
        "edges": {"small_max": low, "moderate_max": high},
        "spins": catalog,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload))
    print(
        f"catalog spins {len(catalog)} near {payload['near_pairs']} moderate {payload['moderate_pairs']} "
        f"missing_moderate {missing_moderate}",
        flush=True,
    )
    return payload


def load_catalog(path: Path) -> dict:
    payload = json.loads(path.read_text())
    if payload["n_eligible_train"] != 1972:
        raise RuntimeError("pair catalog was not built from the 1972 train spins")
    if not payload.get("views_filtered"):
        raise RuntimeError("pair catalog still includes views that failed the stored view check")
    return payload


def restrict_catalog(path: Path) -> dict:
    """Drop pair endpoints that failed the stored view check. Does not reopen JPEGs."""
    payload = json.loads(path.read_text())
    by_id = {record["spin_id"]: record for record in _train_records()}
    near_before = int(sum(len(row["near"]) for row in payload["spins"]))
    mid_before = int(sum(len(row["mid"]) for row in payload["spins"]))
    spins = []
    missing_small = 0
    missing_moderate = 0
    for row in payload["spins"]:
        allowed = passed_azimuths(by_id[row["spin_id"]])
        near = _keep_pairs(row["near"], allowed)
        mid = _keep_pairs(row["mid"], allowed)
        if not near:
            missing_small += 1
        if not mid:
            missing_moderate += 1
        if not near and not mid:
            continue
        spins.append({**row, "near": near, "mid": mid, "passed": sorted(allowed)})
    filtered = {
        **{key: value for key, value in payload.items() if key != "spins"},
        "n_catalog": len(spins),
        "missing_small": missing_small,
        "missing_moderate": missing_moderate,
        "near_pairs": int(sum(len(row["near"]) for row in spins)),
        "moderate_pairs": int(sum(len(row["mid"]) for row in spins)),
        "near_pairs_before_view_filter": near_before,
        "moderate_pairs_before_view_filter": mid_before,
        "views_filtered": True,
        "view_rule": "5° pair with reason measured, or a valid stored change, marks both views as passed",
        "spins": spins,
    }
    path.write_text(json.dumps(filtered))
    print(
        f"filtered near {near_before}->{filtered['near_pairs']} "
        f"moderate {mid_before}->{filtered['moderate_pairs']} "
        f"missing_moderate {missing_moderate}",
        flush=True,
    )
    return filtered
