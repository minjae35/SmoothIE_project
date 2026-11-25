"""Score existing temporal filters on the cached Proposed CLS sequences.

No training and no new encoding. The filters are the fixed 5-frame weights
already used by the masked-center and feature-scale runs. A causal average
and a same-spin random-neighbor average are controls, not new methods.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import choose_families, family_rows, load_pair_table  # noqa: E402
from pilot_second_order import (  # noqa: E402
    LOCK,
    PROPOSED_SHA,
    SELECTION,
    TERTILES,
    column,
    family_direction,
    paired_interval,
    ratio_upper,
    relative_gain,
    sha256,
    structure_report,
    window_vector,
)
from smoothie.data.abo import ROI_AZIMUTHS  # noqa: E402
from smoothie.engine.masked_center import MOVING_AVERAGE, QUADRATIC  # noqa: E402
from smoothie.metrics.trajectory import window_scores  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "temporal_multiframe"
CACHE = ROOT / "outputs" / "smoothie_analysis" / "vjepa_b" / "features.npz"
PILOT = ROOT / "outputs" / "smoothie_analysis" / "second_order" / "pilot_report.json"
B_KEYS = ("conservative_excess", "conservative_paired", "conservative_speed", "common_excess", "common_paired", "common_speed")
CAUSAL = np.full(5, 0.2)


def load_proposed() -> dict[tuple[str, int], np.ndarray]:
    payload = np.load(CACHE, allow_pickle=True)
    table = {}
    for spin, azimuth, vector in zip(payload["spins"], payload["azimuths"], payload["proposed_cls"]):
        table[(str(spin), int(azimuth))] = np.asarray(vector, dtype=np.float64)
    return table


def context(center: int, closed: bool, available: set[int], offsets: tuple[int, ...]) -> tuple[int, ...] | None:
    if center in ROI_AZIMUTHS or center not in available:
        return None
    found = []
    for offset in offsets:
        azimuth = center + int(offset)
        if closed:
            azimuth %= 72
        elif azimuth < 0 or azimuth > 71:
            return None
        if azimuth not in available or azimuth in ROI_AZIMUTHS:
            return None
        found.append(int(azimuth))
    if len(set(found)) != len(offsets):
        return None
    return tuple(found)


def mix(vectors: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, float]:
    mixed = np.tensordot(np.asarray(weights, dtype=np.float64), vectors, axes=(0, 0))
    norm = float(np.linalg.norm(mixed))
    if norm <= 1e-12:
        return vectors[len(vectors) // 2], 0.0
    return mixed / norm, norm


def apply_filter(raw: dict, rows: list[dict], weights: np.ndarray, offsets: tuple[int, ...], random_neighbors: bool) -> tuple[dict, dict]:
    rng = np.random.default_rng(0)
    output = dict(raw)
    norms = []
    replaced = 0
    eligible = 0
    for row in rows:
        available = {azimuth for azimuth in range(72) if (row["spin_id"], azimuth) in raw and azimuth not in ROI_AZIMUTHS}
        for center in sorted(available):
            chosen = context(center, row["closed"], available, offsets)
            eligible += 1
            if chosen is None:
                continue
            if random_neighbors:
                pool = sorted(available - {center})
                if len(pool) < len(offsets) - 1:
                    continue
                picked = [int(item) for item in rng.choice(pool, size=len(offsets) - 1, replace=False)]
                slots = picked[:2] + [center] + picked[2:]
            else:
                slots = list(chosen)
            vector, norm = mix(np.stack([raw[(row["spin_id"], azimuth)] for azimuth in slots]), weights)
            output[(row["spin_id"], center)] = vector
            norms.append(norm)
            replaced += 1
    return output, {"replaced": replaced, "eligible": eligible, "prenorm_mean": float(np.mean(norms)) if norms else None}


def safe_gain(reference: dict, candidate: dict) -> dict:
    if len(set(reference) & set(candidate)) < 2:
        return {"detectable": False, "relative": None, "passed": False, "units": len(set(reference) & set(candidate))}
    return relative_gain(reference, candidate)


def score(name: str, table: dict, raw: dict, rows, pairs, low, high, windows, tau_fine, tau_coarse, reference_direction, raw_structure) -> dict:
    structure = structure_report(table, rows, pairs, low, high)
    direction = family_direction(raw, table, windows, tau_fine, tau_coarse)
    gains = {key: safe_gain(column(reference_direction, key), column(direction, key)) for key in B_KEYS}
    chords = []
    for window in windows:
        current = window_scores(window_vector(table, window))
        if current is not None:
            chords.append(current["fine_left_norm"])
    return {
        "name": name,
        "distances": {key: float(np.mean([row[key] for row in structure["distances"].values()])) for key in ("d5", "p95", "d90")},
        "d5_ratio_vs_proposed": ratio_upper(column(raw_structure["distances"], "d5"), column(structure["distances"], "d5")),
        "rank": structure["rank"],
        "within_family_mean": float(np.mean(list(structure["within_family_variance"].values()))),
        "direction_mean": {
            key: (float(np.mean(values)) if (values := [row[key] for row in direction.values() if row.get(key) is not None]) else None)
            for key in B_KEYS
        },
        "gains_versus_proposed": gains,
        "fine_chord_p50": float(np.median(chords)) if chords else None,
        "families": len(direction),
    }


def lag_profile(raw: dict, filtered: dict, rows: list[dict]) -> dict:
    totals = {offset: [] for offset in (-2, -1, 0, 1, 2)}
    for row in rows:
        available = {azimuth for azimuth in range(72) if (row["spin_id"], azimuth) in raw}
        for center in available:
            current = filtered[(row["spin_id"], center)]
            for offset in totals:
                other = center - offset
                if row["closed"]:
                    other %= 72
                elif other < 0 or other > 71:
                    continue
                if (row["spin_id"], other) not in raw:
                    continue
                totals[offset].append(float(np.dot(current, raw[(row["spin_id"], other)])))
    means = {str(offset): float(np.mean(values)) for offset, values in totals.items() if values}
    peak = max(means, key=means.get)
    return {"cosine_to_raw": means, "peak_lag": int(peak)}


def separation(table: dict, rows: list[dict], stride: int) -> dict:
    adjacent = []
    stepped = []
    for row in rows:
        available = sorted(azimuth for azimuth in range(72) if (row["spin_id"], azimuth) in table and azimuth not in ROI_AZIMUTHS)
        present = set(available)
        for azimuth in available:
            other = (azimuth + 1) % 72 if row["closed"] else azimuth + 1
            if other in present and other not in ROI_AZIMUTHS:
                adjacent.append(float(1.0 - np.dot(table[(row["spin_id"], azimuth)], table[(row["spin_id"], other)])))
            far = (azimuth + stride) % 72 if row["closed"] else azimuth + stride
            if far in present and far not in ROI_AZIMUTHS:
                stepped.append(float(1.0 - np.dot(table[(row["spin_id"], azimuth)], table[(row["spin_id"], far)])))
    return {"adjacent_mean": float(np.mean(adjacent)), "stride5_mean": float(np.mean(stepped)), "n_adjacent": len(adjacent), "n_stride5": len(stepped)}


def stride_direction(table: dict, rows: list[dict]) -> dict[str, float]:
    grouped: dict[str, list] = {}
    for row in rows:
        present = {azimuth for azimuth in range(72) if (row["spin_id"], azimuth) in table and azimuth not in ROI_AZIMUTHS}
        values = []
        for center in sorted(present):
            slots = [center + 5 * offset for offset in (-2, -1, 0, 1, 2)]
            if row["closed"]:
                slots = [slot % 72 for slot in slots]
            elif any(slot < 0 or slot > 71 for slot in slots):
                continue
            if any(slot not in present for slot in slots):
                continue
            score = window_scores(np.stack([table[(row["spin_id"], slot)] for slot in slots]))
            if score is not None:
                values.append(score)
        if values:
            grouped[row["family"]] = values
    return {
        "families": len(grouped),
        "excess": float(np.mean([np.mean([item["excess"] for item in values]) for values in grouped.values()])),
        "speed": float(np.mean([np.mean([item["speed_ratio"] for item in values]) for values in grouped.values()])),
    }


def main() -> None:
    before = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    if sha256(ROOT / "outputs" / "smoothie_analysis" / "smooth_distill" / "proposed.pt") != PROPOSED_SHA:
        raise RuntimeError("Proposed checkpoint hash changed")
    if json.loads(LOCK.read_text())["models"]["proposed"]["sha256"] != PROPOSED_SHA:
        raise RuntimeError("locked Proposed hash changed")
    saved = json.loads(PILOT.read_text())
    partitions = choose_families()
    rows = family_rows(partitions["internal_dev"])
    raw = load_proposed()
    spins = {row["spin_id"] for row in rows}
    if spins - {key[0] for key in raw}:
        raise RuntimeError("the Proposed cache does not cover internal-dev")
    edges = json.loads(TERTILES.read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    pairs = load_pair_table(spins)
    from pilot_second_order import collect_windows

    windows = collect_windows(rows, pairs, low, high)
    if len(windows) != saved["dev_windows"]:
        raise RuntimeError(f"window count {len(windows)} is not the locked {saved['dev_windows']}")
    tau_fine, tau_coarse = saved["tau_fine"], saved["tau_coarse"]
    filters = {
        "proposed": (raw, {"replaced": 0, "eligible": 0, "prenorm_mean": 1.0}),
        "centered_ma5": apply_filter(raw, rows, MOVING_AVERAGE, (-2, -1, 0, 1, 2), False),
        "causal_ma5": apply_filter(raw, rows, CAUSAL, (-4, -3, -2, -1, 0), False),
        "centered_quadratic5": apply_filter(raw, rows, QUADRATIC, (-2, -1, 0, 1, 2), False),
        "random_neighbor_ma5": apply_filter(raw, rows, MOVING_AVERAGE, (-2, -1, 0, 1, 2), True),
    }
    raw_structure = structure_report(raw, rows, pairs, low, high)
    reference = family_direction(raw, raw, windows, tau_fine, tau_coarse)
    report = {
        "encoder": "cached Proposed CLS, frozen",
        "trained": False,
        "dev_windows": len(windows),
        "tau_fine": tau_fine,
        "tau_coarse": tau_coarse,
        "methods": {},
    }
    raw_stride = stride_direction(raw, rows)
    raw_gap = separation(raw, rows, 5)
    for name, (table, coverage) in filters.items():
        item = score(name, table, raw, rows, pairs, low, high, windows, tau_fine, tau_coarse, reference, raw_structure)
        item["coverage"] = coverage
        item["lag"] = lag_profile(raw, table, rows)
        gap = separation(table, rows, 5)
        item["separation"] = gap
        item["separation_ratio_vs_proposed"] = {
            "adjacent": gap["adjacent_mean"] / raw_gap["adjacent_mean"],
            "stride5": gap["stride5_mean"] / raw_gap["stride5_mean"],
        }
        stepped = stride_direction(table, rows)
        item["stride5_direction"] = stepped
        item["stride5_direction_delta"] = {
            "excess": stepped["excess"] - raw_stride["excess"],
            "speed": stepped["speed"] - raw_stride["speed"],
        }
        report["methods"][name] = item
    report["proposed_stride5_direction"] = raw_stride
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != before:
        raise RuntimeError("selection.json changed")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cache_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({name: {"d5": item["distances"]["d5"], "E": item["direction_mean"]["common_excess"], "V": item["direction_mean"]["common_speed"]} for name, item in report["methods"].items()}))


if __name__ == "__main__":
    main()
