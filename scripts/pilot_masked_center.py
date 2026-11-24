"""One 1,000-step masked-center pilot.

The audit uses ABO train only. Official ABO validation and CORe50 development
are scored after the checkpoint is fixed. Test and DAVIS stay closed.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_frozen_baseline import DEV_OBJECTS, _collapse_sample, _load_features, _protocol_from_cache  # noqa: E402
from select_smoothie import core50_protocol  # noqa: E402
from smoothie.data.abo import ROI_AZIMUTHS  # noqa: E402
from smoothie.data.core50 import DEV_GALLERY_SESSION, DEV_QUERY_SESSIONS, assert_development  # noqa: E402
from smoothie.data.masked_center_split import (  # noqa: E402
    BATCH_FAMILIES,
    FIT_FAMILIES,
    HOLD_FAMILIES,
    build_schedule,
    choose_families,
    group_families,
    leakage_issues,
)
from smoothie.data.pairs import _crop  # noqa: E402
from smoothie.engine.benchmarks import average_object_then_session, evaluate_abo  # noqa: E402
from smoothie.engine.masked_center import (  # noqa: E402
    FIXED_INITIAL,
    FROZEN_WEIGHTS,
    MOVING_AVERAGE,
    QUADRATIC,
    apply_five,
    blend_from_neighbor_weights,
    distance_statistics,
    fit_global_weights,
    learning_rate,
    normalize_distances,
    pairwise_distances,
    prediction_loss,
    window_neighbors,
)
from smoothie.metrics.common import l2_normalize_rows  # noqa: E402
from smoothie.metrics.retrieval import retrieval_scores  # noqa: E402
from smoothie.models.frozen import FrozenEncoder  # noqa: E402
from smoothie.models.masked_center import MaskedCenterMLP  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "masked_center"
CATALOG = ROOT / "outputs" / "smoothie_train" / "pair_catalog.json"
RECORDS = ROOT / "outputs" / "abo_prep" / "spin_records.jsonl"
LISTINGS = Path("/tmp/abo_meta/listings/metadata")
SPIN_TABLE = Path("/tmp/abo_meta/spins.csv.gz")
RELATIONAL = ROOT / "outputs" / "smoothie_analysis" / "relational_readout" / "features.npz"
BASELINE = ROOT / "outputs" / "frozen_baseline"
SELECTION = ROOT / "outputs" / "smoothie_train" / "selection.json"
STEPS = 1000
SEED = 0
METHODS = (
    "frozen",
    "fixed_initial",
    "moving_average",
    "quadratic",
    "global_weights",
    "adaptive",
    "adaptive_mean",
)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def flat(value):
    if isinstance(value, list) and value:
        item = value[0]
        return item.get("value") if isinstance(item, dict) else item
    if isinstance(value, dict):
        return value.get("value")
    return value


def load_catalog() -> dict[str, dict]:
    payload = json.loads(CATALOG.read_text())
    return {row["spin_id"]: row for row in payload["spins"]}


def load_records(spin_ids: set[str]) -> dict[str, dict]:
    found = {}
    with RECORDS.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["spin_id"] in spin_ids:
                found[row["spin_id"]] = row
    return found


def load_listing_fields(spin_ids: set[str]) -> dict[str, dict]:
    records = {
        spin_id: {"spin_id": spin_id, "brands": set(), "numbers": set(), "types": set(), "items": set()}
        for spin_id in spin_ids
    }
    for path in sorted(LISTINGS.glob("*.json.gz")):
        with gzip.open(path, "rt") as handle:
            for line in handle:
                row = json.loads(line)
                spin_id = row.get("spin_id")
                if spin_id not in records:
                    continue
                slot = records[spin_id]
                if row.get("item_id"):
                    slot["items"].add(row["item_id"])
                brand = flat(row.get("brand"))
                number = flat(row.get("model_number"))
                product_type = flat(row.get("product_type"))
                if brand:
                    slot["brands"].add(str(brand).strip().lower())
                if number:
                    slot["numbers"].add(str(number).strip())
                if product_type:
                    slot["types"].add(str(product_type))
    return records


def shared_spin_images(spin_ids: set[str]) -> int:
    import csv

    owners: dict[str, set[str]] = defaultdict(set)
    with gzip.open(SPIN_TABLE, "rt") as handle:
        for row in csv.DictReader(handle):
            spin_id = row["spin_id"]
            if spin_id in spin_ids and row.get("image_id"):
                owners[row["image_id"]].add(spin_id)
    return sum(len(spins) > 1 for spins in owners.values())


def attach_split(records: dict[str, dict], stored: dict[str, dict]) -> None:
    for spin_id, record in records.items():
        row = stored.get(spin_id, {})
        record["split"] = row.get("split")
        record["closed"] = bool(row.get("closed_index"))
        record["record_type"] = row.get("product_type")


def windows_for(catalog: dict, spin_id: str, closed: bool) -> dict[int, tuple[int, int, int, int] | None]:
    available = {int(azimuth) for azimuth in catalog[spin_id]["passed"]}
    return {azimuth: window_neighbors(azimuth, closed, available) for azimuth in sorted(available)}


def usable_pairs(catalog: dict, spins: list[str], closed: dict[str, bool]) -> dict[str, list]:
    near = []
    mid = []
    both = []
    for spin_id in spins:
        windows = windows_for(catalog, spin_id, closed[spin_id])
        for kind, pool in (("near", catalog[spin_id]["near"]), ("mid", catalog[spin_id]["mid"])):
            for pair in pool:
                left, right = int(pair[0]), int(pair[1])
                valid = (windows.get(left) is not None, windows.get(right) is not None)
                if not any(valid):
                    continue
                item = (spin_id, left, right)
                (near if kind == "near" else mid).append(item)
                if kind == "near" and all(valid):
                    both.append(item)
    return {"near": near, "mid": mid, "both_near": both}


def audit(catalog: dict) -> dict:
    stored = load_records(set(catalog))
    records = load_listing_fields(set(catalog))
    attach_split(records, stored)
    missing = [spin_id for spin_id, row in records.items() if not row["items"] or row.get("split") != "train"]
    families = group_families(records)
    split = choose_families(families)
    issues = leakage_issues(records, split)
    image_conflicts = shared_spin_images(set(split["fit_spins"]) | set(split["holdout_spins"]))
    if image_conflicts:
        issues.append(f"{image_conflicts} spin-view images are shared inside fit/holdout")
    closed = {spin_id: records[spin_id]["closed"] for spin_id in records}
    hold_pairs = usable_pairs(catalog, split["holdout_spins"], closed)
    fit_pairs = usable_pairs(catalog, split["fit_spins"], closed)
    hold_near_total = sum(len(catalog[spin_id]["near"]) for spin_id in split["holdout_spins"])
    both_fraction = (len(hold_pairs["both_near"]) / hold_near_total) if hold_near_total else 0.0
    hold_family_of = {}
    for key in split["holdout_families"]:
        for spin_id in families[key]:
            hold_family_of[spin_id] = key
    covered_families = {hold_family_of[item[0]] for item in hold_pairs["both_near"]}
    fit_family_of = {}
    for key in split["fit_families"]:
        for spin_id in families[key]:
            fit_family_of[spin_id] = key
    fit_usable = {fit_family_of[item[0]] for item in fit_pairs["near"] + fit_pairs["mid"]}
    model_only = defaultdict(set)
    for spin_id in set(split["fit_spins"]) | set(split["holdout_spins"]):
        numbers = records[spin_id]["numbers"]
        if len(numbers) == 1:
            model_only[next(iter(numbers))].add(family_key_of(records[spin_id]))
    shared_model_numbers = sum(len(families_for_number) > 1 for families_for_number in model_only.values())
    multi = sum(len(families[key]) > 1 for key in split["fit_families"] + split["holdout_families"])
    passed = {spin_id: [int(azimuth) for azimuth in catalog[spin_id]["passed"]] for spin_id in catalog}
    roi_in_passed = sum(any(azimuth in ROI_AZIMUTHS for azimuth in values) for values in passed.values())
    coverage_ok = len(covered_families) >= 30 and both_fraction >= 0.5 and len(fit_usable) == FIT_FAMILIES
    report = {
        "fit_families": len(split["fit_families"]),
        "holdout_families": len(split["holdout_families"]),
        "fit_spins": len(split["fit_spins"]),
        "holdout_spins": len(split["holdout_spins"]),
        "multi_spin_families_in_split": multi,
        "listing_records_missing_or_not_train": missing,
        "leakage_issues": issues,
        "shared_spin_view_images": image_conflicts,
        "model_number_only_is_not_identity": True,
        "model_numbers_spanning_distinct_families": shared_model_numbers,
        "roi_azimuths_inside_passed": roi_in_passed,
        "holdout_near_pairs": hold_near_total,
        "holdout_near_pairs_with_both_windows": len(hold_pairs["both_near"]),
        "holdout_both_window_fraction": both_fraction,
        "holdout_families_with_both_windows": len(covered_families),
        "fit_families_with_a_usable_anchor": len(fit_usable),
        "fit_usable_near": len(fit_pairs["near"]),
        "fit_usable_mid": len(fit_pairs["mid"]),
        "coverage_ok": bool(coverage_ok and not issues and not missing and roi_in_passed == 0),
        "uses_validation": False,
        "uses_test_or_davis": False,
    }
    return {"report": report, "records": records, "families": families, "split": split, "closed": closed, "fit_pairs": fit_pairs}


def family_key_of(record: dict) -> str:
    from smoothie.data.masked_center_split import family_key

    return family_key(record)


def cache_features(catalog: dict, spin_ids: list[str], device: torch.device) -> np.ndarray:
    path = OUT / "features.npz"
    if path.exists():
        payload = np.load(path, allow_pickle=False)
        stored = [str(item) for item in payload["spin_id"].tolist()]
        if stored == spin_ids:
            table = np.array(payload["cls"], dtype=np.float32, copy=True)
            payload.close()
            return table
        payload.close()
    reused = {}
    if RELATIONAL.exists():
        payload = np.load(RELATIONAL, allow_pickle=False)
        stored = [str(item) for item in payload["spin_id"].tolist()]
        matrix = payload["cls"]
        index = {spin_id: position for position, spin_id in enumerate(stored)}
        for spin_id in spin_ids:
            if spin_id in index:
                reused[spin_id] = np.array(matrix[index[spin_id]], dtype=np.float32, copy=True)
        payload.close()
    missing = [spin_id for spin_id in spin_ids if spin_id not in reused]
    encoded = {}
    if missing:
        encoder = FrozenEncoder("dinov2_vitb14", str(device))
        if any(parameter.requires_grad for parameter in encoder.model.parameters()):
            raise RuntimeError("DINOv2 is trainable")
        for spin_id in tqdm(missing, desc="encode CLS", unit="spin"):
            row = catalog[spin_id]
            azimuths = [int(azimuth) for azimuth in row["passed"]]
            images = [_crop(spin_id, azimuth, row["square"]) for azimuth in azimuths]
            batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()
            raw = encoder.encode(batch, batch_size=128).numpy()
            unit = l2_normalize_rows(raw.astype(np.float64)).astype(np.float32)
            table = np.zeros((72, 768), dtype=np.float32)
            for azimuth, vector in zip(azimuths, unit):
                table[azimuth] = vector
            encoded[spin_id] = table
    ordered = []
    for spin_id in spin_ids:
        # The default argument of dict.get is evaluated immediately, so the
        # reused row must be chosen before indexing the newly encoded table.
        if spin_id in reused:
            table = reused[spin_id]
        else:
            table = encoded[spin_id]
        ordered.append(table)
    stacked = np.stack(ordered)
    np.savez(path, spin_id=np.asarray(spin_ids), cls=stacked)
    return stacked


def feature_issues(table: np.ndarray, spin_ids: list[str], catalog: dict) -> list[str]:
    issues = []
    if table.shape != (len(spin_ids), 72, 768) or table.dtype != np.float32:
        issues.append(f"unexpected cache shape {table.shape} {table.dtype}")
    if not np.isfinite(table).all():
        issues.append("cache has non-finite values")
    for index, spin_id in enumerate(spin_ids):
        azimuths = [int(azimuth) for azimuth in catalog[spin_id]["passed"]]
        if azimuths != sorted(azimuths) or len(set(azimuths)) != len(azimuths):
            issues.append(f"{spin_id} azimuths are not a sorted unique sequence")
        rows = table[index, azimuths]
        norms = np.linalg.norm(rows, axis=1)
        if np.any(np.abs(norms - 1.0) > 1e-4):
            issues.append(f"{spin_id} CLS rows are not unit length")
            break
        present = np.linalg.norm(table[index], axis=1) > 0
        if int(present.sum()) != len(azimuths):
            issues.append(f"{spin_id} stored a view outside its passed azimuths")
            break
    return issues


def collect_windows(table: np.ndarray, spin_ids: list[str], catalog: dict, closed: dict[str, bool]) -> dict:
    neighbors = []
    centers = []
    owner = []
    for index, spin_id in enumerate(spin_ids):
        windows = windows_for(catalog, spin_id, closed[spin_id])
        for azimuth, neighbor_ids in windows.items():
            if neighbor_ids is None:
                continue
            neighbors.append(np.stack([table[index, azimuth_id] for azimuth_id in neighbor_ids]))
            centers.append(table[index, azimuth])
            owner.append((spin_id, azimuth))
    return {
        "neighbors": np.stack(neighbors).astype(np.float64),
        "centers": np.stack(centers).astype(np.float64),
        "owner": owner,
    }


def train(model: MaskedCenterMLP, table: np.ndarray, spin_index: dict[str, int], schedule: dict, closed: dict[str, bool], catalog: dict, stats: dict, device: torch.device) -> None:
    mean = torch.tensor(stats["mean"], dtype=torch.float32, device=device)
    deviation = torch.tensor(stats["std"], dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate(0), weight_decay=1e-4)
    history = OUT / "history.jsonl"
    if history.exists():
        history.unlink()
    progress = tqdm(range(STEPS), desc="masked-center", unit="step", mininterval=0.5, dynamic_ncols=True)
    started = time.time()
    for step in progress:
        rate = learning_rate(step)
        for group in optimizer.param_groups:
            group["lr"] = rate
        start = step * BATCH_FAMILIES
        neighbor_rows = []
        center_rows = []
        near = 0
        used = 0
        for offset in range(BATCH_FAMILIES):
            index = start + offset
            spin_id = str(schedule["spin"][index])
            kind = int(schedule["kind"][index])
            row = table[spin_index[spin_id]]
            windows = windows_for(catalog, spin_id, closed[spin_id])
            anchors = 0
            for azimuth in (int(schedule["anchor"][index]), int(schedule["partner"][index])):
                neighbor_ids = windows.get(azimuth)
                if neighbor_ids is None:
                    continue
                neighbor_rows.append(row[list(neighbor_ids)])
                center_rows.append(row[azimuth])
                anchors += 1
            if anchors:
                used += 1
                near += int(kind == 0)
        if not neighbor_rows:
            raise RuntimeError(f"step {step} has no valid anchor")
        neighbors = torch.from_numpy(np.stack(neighbor_rows)).to(device)
        centers = torch.from_numpy(np.stack(center_rows)).to(device)
        raw = []
        for item in neighbors.detach().cpu().numpy():
            raw.append(pairwise_distances(item))
        distances = torch.from_numpy(np.stack(raw)).to(device=device, dtype=torch.float32)
        distances = (distances - mean) / deviation
        optimizer.zero_grad(set_to_none=True)
        weights = model(distances)
        loss = prediction_loss(neighbors, weights, centers)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        weight_mean = weights.detach().mean(dim=0)
        record = {
            "step": step + 1,
            "loss": float(loss.detach()),
            "lr": rate,
            "anchors": int(len(neighbor_rows)),
            "families_used": used,
            "near_draws": near,
            "weight_mean": [float(value) for value in weight_mean],
        }
        with history.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        progress.set_postfix(loss=f"{record['loss']:.5f}", anchors=record["anchors"], lr=f"{rate:.1e}")
    progress.close()
    torch.save({"updates": STEPS, "model": model.state_dict()}, OUT / "checkpoint_01000.pt")
    write_json(OUT / "train_time.json", {"seconds": time.time() - started, "updates": STEPS})


def five_for_method(mode: str, neighbor_weights: np.ndarray) -> np.ndarray:
    if mode == "frozen":
        return np.repeat(FROZEN_WEIGHTS[None], len(neighbor_weights), axis=0)
    if mode == "fixed_initial":
        return np.repeat(FIXED_INITIAL[None], len(neighbor_weights), axis=0)
    if mode == "moving_average":
        return np.repeat(MOVING_AVERAGE[None], len(neighbor_weights), axis=0)
    if mode == "quadratic":
        return np.repeat(QUADRATIC[None], len(neighbor_weights), axis=0)
    return np.stack([blend_from_neighbor_weights(row) for row in neighbor_weights])


def transform_map(vectors: dict[int, np.ndarray], closed: bool, mode: str, model: MaskedCenterMLP, stats: dict, neighbor_weights: np.ndarray | None, device: torch.device) -> tuple[dict[int, np.ndarray], dict[int, bool]]:
    available = {azimuth for azimuth in vectors if azimuth not in ROI_AZIMUTHS}
    output = {}
    valid = {}
    pending = []
    for azimuth, center in vectors.items():
        if azimuth in ROI_AZIMUTHS:
            continue
        neighbors = window_neighbors(azimuth, closed, available)
        if neighbors is None:
            output[azimuth] = center
            valid[azimuth] = False
            continue
        pending.append((azimuth, center, np.stack([vectors[item] for item in neighbors])))
    if not pending:
        return output, valid
    if mode == "adaptive":
        distances = normalize_distances(np.stack([pairwise_distances(item[2]) for item in pending]), stats)
        with torch.no_grad():
            weights = model(torch.from_numpy(distances.astype(np.float32)).to(device)).cpu().numpy()
    elif neighbor_weights is not None:
        weights = np.repeat(neighbor_weights[None], len(pending), axis=0)
    else:
        weights = np.zeros((len(pending), 4), dtype=np.float64)
    five = five_for_method(mode, weights)
    for index, (azimuth, center, neighbors) in enumerate(pending):
        output[azimuth] = apply_five(center, neighbors, five[index]).astype(np.float32)
        valid[azimuth] = True
    return output, valid


def summarize_curve(report: dict) -> dict:
    def bins(offset: int) -> dict:
        rows = []
        for name in ("small", "moderate", "high"):
            item = report["curve"][f"{offset}_{name}"]
            if item["mean"] is not None:
                rows.append(item["mean"])
        return {"mean_of_bin_means": None if not rows else float(np.mean(rows)), "bins": {name: report["curve"][f"{offset}_{name}"] for name in ("small", "moderate", "high")}}

    return {
        "d5_small_mean": report["primary_mean_d"],
        "d5_small_p95": report["curve"]["5_small"]["p95"],
        "d5_small_groups": report["curve"]["5_small"]["n_groups"],
        "d20": bins(20),
        "d90": bins(90),
    }


def score_abo(feature_maps: dict[str, dict], covered_pairs: set[tuple[str, str]]) -> dict:
    protocol = _protocol_from_cache()
    metas = [json.loads(path.read_text()) for path in sorted((BASELINE / "abo_cache").glob("*.json"))]
    whole = {}
    covered = {}
    for name, features in feature_maps.items():
        report = evaluate_abo(protocol, features)
        report.pop("pair_index", None)
        collapse = _collapse_sample(features, metas)
        whole[name] = {**summarize_curve(report), "normalized_effective_rank": collapse["normalized_effective_rank"], "effective_rank": collapse["effective_rank"], "mean_variance": collapse["mean_variance"]}
        subset = {"split": "val", "groups": []}
        for group in protocol["groups"]:
            spins = []
            for spin in group["spins"]:
                pairs = [pair for pair in spin["pairs"] if (pair["key_a"], pair["key_b"]) in covered_pairs]
                spins.append({"spin_id": spin["spin_id"], "pairs": pairs, "triplets": []})
            subset["groups"].append({"group_id": group["group_id"], "spins": spins})
        subset_report = evaluate_abo(subset, features)
        subset_report.pop("pair_index", None)
        covered[name] = summarize_curve(subset_report)
    return {"whole_set": whole, "complete_context": covered}


def same_category_rows(protocol: dict, features: dict[str, np.ndarray]) -> list[dict]:
    assert_development(protocol)
    rows = []
    for session in protocol["query_sessions"]:
        for members in protocol["by_category"].values():
            subset = [item for item in protocol["gallery"] if item["object_id"] in members]
            subset_features = np.stack([features[item["frame"]] for item in subset])
            subset_ids = [item["object_id"] for item in subset]
            for object_id in members:
                frames = protocol["queries"][session][object_id]
                queries = np.stack([features[frame] for frame in frames])
                score = retrieval_scores(queries, [object_id] * len(frames), subset_features, subset_ids)
                rows.append({"session": session, "object_id": object_id, "mAP": score["mAP"], "recall_at_1": score["recall_at_1"]})
    return rows


def object_bootstrap(rows: list[dict], draws: int = 2000, seed: int = SEED) -> dict:
    by_object = defaultdict(list)
    for row in rows:
        by_object[row["object_id"]].append(row)
    objects = sorted(by_object)
    sessions = sorted({row["session"] for row in rows})
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(objects), size=(draws, len(objects)))

    def official(chosen: list[str]) -> tuple[float, float]:
        pooled = [row for object_id in chosen for row in by_object[object_id]]
        maps = []
        recalls = []
        for session in sessions:
            session_rows = [row for row in pooled if row["session"] == session]
            present = sorted({row["object_id"] for row in session_rows})
            maps.append(float(np.mean([next(row["mAP"] for row in session_rows if row["object_id"] == object_id) for object_id in present])))
            recalls.append(float(np.mean([next(row["recall_at_1"] for row in session_rows if row["object_id"] == object_id) for object_id in present])))
        return float(np.mean(maps)), float(np.mean(recalls))

    point_map, point_recall = official(objects)
    maps = np.empty(draws)
    recalls = np.empty(draws)
    for draw in range(draws):
        maps[draw], recalls[draw] = official([objects[item] for item in index[draw]])
    def pack(samples: np.ndarray, point: float) -> dict:
        low, high = np.quantile(samples, [0.025, 0.975])
        return {"point": point, "ci95": [float(low), float(high)], "ci_entirely_positive": bool(low > 0)}
    return {"n_objects": len(objects), "mAP": pack(maps, point_map), "recall_at_1": pack(recalls, point_recall)}


def sequence_tables(features: dict[str, np.ndarray], frames: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in frames:
        grouped[(row["session"], row["object_id"], row["category"])].append(row)
    sequences = []
    for (session, object_id, category), rows in sorted(grouped.items()):
        ordered = sorted(rows, key=lambda item: int(item["frame"].rsplit("_", 1)[1]))
        indices = [int(item["frame"].rsplit("_", 1)[1]) for item in ordered]
        vectors = np.stack([features[item["frame"]] for item in ordered])
        present = set(indices)
        valid = []
        for index in indices:
            needed = {index - 2, index - 1, index + 1, index + 2}
            valid.append(needed <= present)
        sequences.append({"session": session, "object_id": object_id, "category": category, "indices": indices, "features": vectors, "valid": np.asarray(valid)})
    return sequences


def apply_sequence(sequence: dict, mode: str, model, stats, neighbor_weights, device: torch.device) -> np.ndarray:
    vectors = {int(index): sequence["features"][position] for position, index in enumerate(sequence["indices"])}
    output = np.zeros_like(sequence["features"])
    pending = []
    for position, index in enumerate(sequence["indices"]):
        needed = [index - 2, index - 1, index + 1, index + 2]
        if any(item not in vectors for item in needed):
            output[position] = sequence["features"][position]
            continue
        pending.append((position, sequence["features"][position], np.stack([vectors[item] for item in needed])))
    if not pending:
        return l2_normalize_rows(output)
    if mode == "adaptive":
        distances = normalize_distances(np.stack([pairwise_distances(item[2]) for item in pending]), stats)
        with torch.no_grad():
            weights = model(torch.from_numpy(distances.astype(np.float32)).to(device)).cpu().numpy()
    elif neighbor_weights is not None:
        weights = np.repeat(np.asarray(neighbor_weights)[None], len(pending), axis=0)
    else:
        weights = np.zeros((len(pending), 4))
    five = five_for_method(mode, weights)
    for index, (position, center, neighbors) in enumerate(pending):
        output[position] = apply_five(center, neighbors, five[index])
    return l2_normalize_rows(output)


def lag_means(sequences: list[dict], outputs: dict[str, list[np.ndarray]], lag: int, covered_only: bool) -> dict:
    scored = {name: [] for name in METHODS}
    kept = 0
    for index, sequence in enumerate(sequences):
        index_of = {int(frame_index): position for position, frame_index in enumerate(sequence["indices"])}
        distances = {name: [] for name in METHODS}
        for position, frame_index in enumerate(sequence["indices"]):
            other = index_of.get(int(frame_index) + lag)
            if other is None:
                continue
            if covered_only and not (sequence["valid"][position] and sequence["valid"][other]):
                continue
            kept += 1
            for name in METHODS:
                left = outputs[name][index][position]
                right = outputs[name][index][other]
                distances[name].append(float(1.0 - np.dot(left, right)))
        for name in METHODS:
            if distances[name]:
                scored[name].append(float(np.mean(distances[name])))
    return {name: {"mean": None if not scored[name] else float(np.mean(scored[name])), "n_sequences": len(scored[name])} for name in METHODS} | {"pairs": kept}


def cross_object(features: dict[str, np.ndarray], metas: list[dict]) -> float:
    rows = []
    for meta in metas:
        prefix = meta["spin_id"] + ":"
        azimuths = sorted(int(key.split(":", 1)[1]) for key in features if key.startswith(prefix) and int(key.split(":", 1)[1]) not in ROI_AZIMUTHS)
        rows.append(features[f"{meta['spin_id']}:{azimuths[0]}"])
    matrix = l2_normalize_rows(np.stack(rows))
    similarity = matrix @ matrix.T
    upper = similarity[np.triu_indices(len(matrix), k=1)]
    return float(upper.mean())


def write_report(payload: dict) -> None:
    decision = payload["decision"]
    lines = [
        "# Masked-center 1,000-step pilot",
        "",
        "이 실행은 설계 문서의 pilot 하나다. 공식 selection 파일은 바꾸지 않았다.",
        "",
        f"판정: `{decision['verdict']}`.",
        f"공식 gate: `{decision['official_gate_met']}`. Downstream 향상 입증: `{decision['downstream_gain_demonstrated']}`.",
        "",
        decision["summary"],
        "",
        "수치는 `comparison.json`에 있다.",
    ]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog()
    prepared = audit(catalog)
    split = prepared["split"]
    write_json(OUT / "audit.json", prepared["report"])
    write_json(
        OUT / "manifest.json",
        {
            "fit_families": split["fit_families"],
            "holdout_families": split["holdout_families"],
            "fit_spins": split["fit_spins"],
            "holdout_spins": split["holdout_spins"],
        },
    )
    if not prepared["report"]["coverage_ok"]:
        write_json(OUT / "comparison.json", {"trained": False, "audit": prepared["report"], "verdict": "stopped_before_training"})
        write_report({"decision": {"verdict": "stopped_before_training", "official_gate_met": False, "downstream_gain_demonstrated": False, "summary": "Holdout context coverage 또는 leakage 조건이 학습 전에 충족되지 않았다."}})
        print("stopped before training", flush=True)
        return
    if not args.train:
        print("audit passed; pass --train to run the pilot", flush=True)
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spin_ids = split["fit_spins"] + split["holdout_spins"]
    table = cache_features(catalog, spin_ids, device)
    issues = feature_issues(table, spin_ids, catalog)
    if issues:
        raise RuntimeError("; ".join(issues[:6]))
    closed = prepared["closed"]
    fit_windows = collect_windows(table, split["fit_spins"], catalog, closed)
    distances = np.stack([pairwise_distances(item) for item in fit_windows["neighbors"]])
    stats = distance_statistics(distances)
    write_json(OUT / "distance_stats.json", stats)
    global_fit = fit_global_weights(fit_windows["neighbors"], fit_windows["centers"])
    write_json(OUT / "global_weights.json", global_fit)
    family_pairs = {}
    fit_family_spins = defaultdict(list)
    for key in split["fit_families"]:
        fit_family_spins[key] = prepared["families"][key]
    for key, spins in fit_family_spins.items():
        usable = usable_pairs(catalog, spins, closed)
        family_pairs[key] = {"near": usable["near"], "mid": usable["mid"]}
    schedule = build_schedule(split["fit_families"], family_pairs, steps=STEPS, batch_families=BATCH_FAMILIES, seed=SEED)
    np.savez(OUT / "schedule.npz", family=schedule["family"], spin=schedule["spin"], anchor=schedule["anchor"], partner=schedule["partner"], kind=schedule["kind"])
    write_json(OUT / "schedule_summary.json", {key: schedule[key] for key in ("near_fraction", "substituted_draws", "draws_per_family_min", "draws_per_family_max")})
    torch.manual_seed(SEED)
    model = MaskedCenterMLP().to(device)
    if model.trainable_parameter_count() != 180:
        raise RuntimeError("the MLP does not have 180 parameters")
    initial = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    probe = MaskedCenterMLP().to(device)
    probe.load_state_dict(model.state_dict())
    with torch.no_grad():
        uniform = probe(torch.zeros(4, 6, device=device))
    if not torch.allclose(uniform, torch.full_like(uniform, 0.25)):
        raise RuntimeError("initialization is not the uniform neighbor blend")
    spin_index = {spin_id: index for index, spin_id in enumerate(spin_ids)}
    train(model, table, spin_index, schedule, closed, catalog, stats, device)
    with torch.no_grad():
        fit_distances = torch.from_numpy(normalize_distances(distances, stats).astype(np.float32)).to(device)
        fit_weights = model(fit_distances).cpu().numpy()
    mean_weights = fit_weights.mean(axis=0)
    mean_weights = mean_weights / mean_weights.sum()
    write_json(
        OUT / "adaptive_weights.json",
        {
            "fit_mean": mean_weights.tolist(),
            "fit_std": fit_weights.std(axis=0).tolist(),
            "n_windows": int(len(fit_weights)),
        },
    )
    evaluate(model, stats, np.asarray(global_fit["weights"]), mean_weights, device)


def evaluate(model: MaskedCenterMLP, stats: dict, global_weights: np.ndarray, mean_weights: np.ndarray, device: torch.device) -> None:
    model.eval()
    # Validation closed flags come from every record, not only the train catalog.
    all_closed = {}
    with RECORDS.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            all_closed[row["spin_id"]] = bool(row.get("closed_index"))
    raw = _load_features(BASELINE / "features/dinov2_vitb14/fixed.npz")
    by_spin = defaultdict(dict)
    for key, vector in raw.items():
        spin_id, azimuth = key.split(":")
        by_spin[spin_id][int(azimuth)] = l2_normalize_rows(np.asarray(vector, dtype=np.float64).reshape(1, -1))[0].astype(np.float32)
    protocol = _protocol_from_cache()
    covered_pairs = set()
    for group in protocol["groups"]:
        for spin in group["spins"]:
            available = {azimuth for azimuth in by_spin[spin["spin_id"]] if azimuth not in ROI_AZIMUTHS}
            for pair in spin["pairs"]:
                if int(pair["offset"]) != 5 or pair["bin"] != "small":
                    continue
                left, right = int(pair["a"]), int(pair["b"])
                if window_neighbors(left, all_closed.get(spin["spin_id"], False), available) and window_neighbors(right, all_closed.get(spin["spin_id"], False), available):
                    covered_pairs.add((pair["key_a"], pair["key_b"]))
    feature_maps = {}
    weight_of = {
        "frozen": None,
        "fixed_initial": None,
        "moving_average": None,
        "quadratic": None,
        "global_weights": global_weights,
        "adaptive": None,
        "adaptive_mean": mean_weights,
    }
    for mode in METHODS:
        mapped = {}
        for spin_id, vectors in by_spin.items():
            transformed, _valid = transform_map(vectors, all_closed.get(spin_id, False), mode, model, stats, weight_of[mode], device)
            for azimuth, vector in transformed.items():
                mapped[f"{spin_id}:{azimuth}"] = vector
        feature_maps[mode] = mapped
    abo = score_abo(feature_maps, covered_pairs)
    published = json.loads(SELECTION.read_text())["frozen"]["primary_mean_d"]
    if abs(abo["whole_set"]["frozen"]["d5_small_mean"] - published) > 1e-8:
        raise RuntimeError("frozen ABO D(5) did not reproduce the saved official score")
    metas = [json.loads(path.read_text()) for path in sorted((BASELINE / "abo_cache").glob("*.json"))]
    for mode in METHODS:
        abo["whole_set"][mode]["cross_object_cosine"] = cross_object(feature_maps[mode], metas)
    core_features = _load_features(BASELINE / "features/dinov2_vitb14/core50.npz")
    core_features = {key: l2_normalize_rows(np.asarray(value, dtype=np.float64).reshape(1, -1))[0].astype(np.float32) for key, value in core_features.items()}
    protocol = core50_protocol()
    manifest = json.loads((BASELINE / "core50_manifest.json").read_text())
    sequences = sequence_tables(core_features, manifest["frames"])
    frame_of = {
        (row["session"], row["object_id"], int(row["frame"].rsplit("_", 1)[1])): row["frame"]
        for row in manifest["frames"]
    }
    outputs = {name: [] for name in METHODS}
    retrieval_features = {name: {} for name in METHODS}
    for sequence in tqdm(sequences, desc="CORe50 windows", unit="seq"):
        for mode in METHODS:
            transformed = apply_sequence(sequence, mode, model, stats, weight_of[mode], device)
            outputs[mode].append(transformed)
            for position, row_index in enumerate(sequence["indices"]):
                frame = frame_of[(sequence["session"], sequence["object_id"], int(row_index))]
                retrieval_features[mode][frame] = transformed[position]
    retrieval = {}
    object_rows = {}
    for mode in METHODS:
        rows = same_category_rows(protocol, retrieval_features[mode])
        object_rows[mode] = rows
        retrieval[mode] = average_object_then_session(rows)
    lags = {}
    for lag in (1, 16, 64):
        lags[str(lag)] = {
            "whole_set": lag_means(sequences, outputs, lag, covered_only=False),
            "complete_context": lag_means(sequences, outputs, lag, covered_only=True),
        }
    frozen_map = retrieval["frozen"]["mAP"]
    comparators = [name for name in METHODS if name not in ("frozen", "adaptive")]
    best = max(comparators, key=lambda name: (retrieval[name]["mAP"], retrieval[name]["recall_at_1"], -abo["whole_set"][name]["d5_small_mean"]))
    adaptive_minus_frozen = object_delta(object_rows["frozen"], object_rows["adaptive"])
    adaptive_minus_best = object_delta(object_rows[best], object_rows["adaptive"])
    frozen_boot = object_bootstrap(adaptive_minus_frozen)
    best_boot = object_bootstrap(adaptive_minus_best)
    official = official_gate(abo["whole_set"]["adaptive"], abo["whole_set"]["frozen"], retrieval["adaptive"], retrieval["frozen"])
    downstream = bool(
        retrieval["adaptive"]["mAP"] - frozen_map >= 0.005
        and retrieval["adaptive"]["mAP"] - retrieval[best]["mAP"] >= 0.005
        and frozen_boot["mAP"]["ci_entirely_positive"]
        and best_boot["mAP"]["ci_entirely_positive"]
    )
    mean_same = abs(abo["whole_set"]["adaptive"]["d5_small_mean"] - abo["whole_set"]["adaptive_mean"]["d5_small_mean"]) < 1e-4 and abs(retrieval["adaptive"]["mAP"] - retrieval["adaptive_mean"]["mAP"]) < 0.005
    if not official:
        verdict = "no_go"
        summary = "공식 gate를 통과하지 못했다. 이 방법으로 추가 학습하지 않는다."
    elif downstream:
        verdict = "go"
        summary = "공식 gate와 matched-context downstream 기준을 모두 통과했다."
    else:
        verdict = "no_go_no_downstream_gain"
        summary = "공식 gate는 점추정에서 통과할 수 있어도, adaptive가 frozen과 가장 좋은 matched comparator보다 downstream 향상을 입증하지 못했다. 추가 학습은 하지 않는다."
    if mean_same:
        summary += " Fit 평균 가중치로 바꾼 결과와 adaptive가 같으므로, window별 가중치가 필요하다는 증거는 없다."
    payload = {
        "trained": True,
        "updates": STEPS,
        "selection_modified": False,
        "test_or_davis_opened": False,
        "schedule": json.loads((OUT / "schedule_summary.json").read_text()),
        "global_weights": global_weights.tolist(),
        "adaptive_mean_weights": mean_weights.tolist(),
        "abo": abo,
        "core50_development": {"same_category": retrieval, "lag": lags},
        "bootstrap": {"adaptive_minus_frozen": frozen_boot, "adaptive_minus_best_comparator": {"comparator": best, **best_boot}},
        "decision": {
            "verdict": verdict,
            "official_gate_met": official,
            "downstream_gain_demonstrated": downstream,
            "best_matched_comparator": best,
            "mean_weights_match_adaptive": mean_same,
            "summary": summary,
        },
    }
    write_json(OUT / "comparison.json", payload)
    write_report(payload)
    print(verdict, flush=True)


def object_delta(base_rows: list[dict], learned_rows: list[dict]) -> list[dict]:
    base = {(row["session"], row["object_id"]): row for row in base_rows}
    learned = {(row["session"], row["object_id"]): row for row in learned_rows}
    return [
        {
            "session": key[0],
            "object_id": key[1],
            "mAP": learned[key]["mAP"] - base[key]["mAP"],
            "recall_at_1": learned[key]["recall_at_1"] - base[key]["recall_at_1"],
        }
        for key in base
    ]


def official_gate(learned_abo: dict, frozen_abo: dict, learned_retrieval: dict, frozen_retrieval: dict) -> bool:
    return bool(
        learned_abo["d5_small_mean"] < frozen_abo["d5_small_mean"]
        and learned_abo["normalized_effective_rank"] >= 0.9 * frozen_abo["normalized_effective_rank"]
        and learned_abo["mean_variance"] >= 0.9 * frozen_abo["mean_variance"]
        and learned_retrieval["mAP"] >= frozen_retrieval["mAP"] - 0.03
        and learned_retrieval["recall_at_1"] >= frozen_retrieval["recall_at_1"] - 0.03
    )


if __name__ == "__main__":
    main()
