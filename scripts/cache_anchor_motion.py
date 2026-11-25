"""Cache check for anchor and motion losses. No transformer update.

The three linear maps start from the same Proposed features and are discarded
after the check. ABO test, CORe50 test, DAVIS, and selection.json stay closed.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_core50_trajectory import load_frame  # noqa: E402
from pilot_equivariant_split import eligible_order  # noqa: E402
from pilot_smooth_distill import BlockStudent  # noqa: E402
from pilot_whole_partial import (  # noqa: E402
    SELECTION,
    SHIFTS,
    encode_numpy,
    frame_path,
    load_records,
    official_crop,
    shift_white,
)
from readout_data import list_sequences  # noqa: E402
from smoothie.data.abo import (  # noqa: E402
    NEAR_STATIC,
    ROI_AZIMUTHS,
    appearance_change,
    change_bin,
    foreground_mask,
)
from smoothie.data.core50 import DEV_CATEGORIES, DEV_GALLERY_SESSION, DEV_QUERY_SESSIONS, assert_development, development_protocol  # noqa: E402
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.metrics.retrieval import retrieval_scores_tie_aware  # noqa: E402
from smoothie.metrics.trajectory import (  # noqa: E402
    chord_floor,
    circle_points,
    complete_centers,
    contract_points,
    cosine_distances,
    summarize_windows,
    window_scores,
)
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "anchor_motion"
DISTILL = ROOT / "outputs" / "smoothie_analysis" / "smooth_distill"
WHOLE = ROOT / "outputs" / "smoothie_analysis" / "whole_partial" / "manifest.json"
RECORDS = ROOT / "outputs" / "abo_prep" / "spin_records.jsonl"
TERTILES = ROOT / "outputs" / "abo_prep" / "train_tertiles.json"
LOCK = ROOT / "configs" / "task3_final.json"
FROZEN_CORE = ROOT / "outputs" / "smoothie_analysis" / "core50_consecutive_cls.npz"
PROPOSED_SHA = "be42e3ca1a6bdfcdae873397bc3f258d7c57c1785ac49d872ca6334b4149a571"
SEED = 0
FIT_POOL = 128
CACHE_FIT = 32
CACHE_CHECK = 32
INTERNAL_DEV = 64
DRAWS = 10000


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_plain(payload), indent=2) + "\n")


def progress(stage: str, **extra) -> None:
    payload = {"stage": stage, **extra}
    write_json(OUT / "progress.json", payload)
    print(json.dumps(payload), flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_order(names: list[str]) -> list[str]:
    return sorted(names, key=lambda name: hashlib.sha256(name.encode()).hexdigest())


def paired_interval(reference: dict[str, float], candidate: dict[str, float]) -> dict:
    keys = sorted(set(reference) & set(candidate))
    if len(keys) < 2:
        raise RuntimeError("a paired interval needs at least two units")
    left = np.array([reference[key] for key in keys])
    right = np.array([candidate[key] for key in keys])
    draw = np.random.default_rng(SEED).integers(0, len(keys), size=(DRAWS, len(keys)))
    delta = right[draw].mean(axis=1) - left[draw].mean(axis=1)
    return {
        "units": len(keys),
        "point": float(right.mean() - left.mean()),
        "ci95": [float(np.quantile(delta, 0.025)), float(np.quantile(delta, 0.975))],
        "lower95_one_sided": float(np.quantile(delta, 0.05)),
        "upper95_one_sided": float(np.quantile(delta, 0.95)),
    }


def choose_families() -> dict:
    order = eligible_order()
    manifest = json.loads(WHOLE.read_text())
    trained = set(manifest["families"])
    holdout = list(manifest["internal_holdout_families"])
    if holdout != order[:INTERNAL_DEV]:
        raise RuntimeError("the saved 64-family holdout is not the seed-0 prefix")
    if set(trained) & set(holdout):
        raise RuntimeError("a trained family is also in the internal holdout")
    pilot_fit = hash_order(list(trained))[:FIT_POOL]
    cache_fit = pilot_fit[:CACHE_FIT]
    blocked = set(trained) | set(pilot_fit) | set(holdout) | set(order[:416])
    check_pool = [family for family in hash_order(order) if family not in blocked]
    if len(check_pool) < CACHE_CHECK:
        raise RuntimeError(f"only {len(check_pool)} families are left for the cache check")
    cache_check = check_pool[:CACHE_CHECK]
    if set(cache_fit) & set(cache_check) or set(cache_check) & set(holdout):
        raise RuntimeError("the cache partitions overlap")
    return {
        "pilot_fit": pilot_fit,
        "cache_fit": cache_fit,
        "cache_check": cache_check,
        "internal_dev": holdout,
        "trained_families": len(trained),
        "check_pool": len(check_pool),
    }


def family_rows(names: list[str]) -> list[dict]:
    records = load_records()
    spatial = json.loads((ROOT / "outputs" / "smoothie_analysis" / "spatial_readout" / "split_manifest.json").read_text())
    spins_for = defaultdict(list)
    for spin_id, family in spatial["spin_family"].items():
        spins_for[family].append(spin_id)
    rows = []
    seen = set()
    for family in names:
        spins = [spin_id for spin_id in sorted(spins_for.get(family, [])) if spin_id in records and records[spin_id].get("split") == "train" and frame_path(spin_id, 0).exists()]
        if not spins:
            raise RuntimeError(f"{family} has no train spin on disk")
        spin_id = spins[0]
        if spin_id in seen:
            raise RuntimeError(f"duplicate spin {spin_id}")
        seen.add(spin_id)
        rows.append({"family": family, "spin_id": spin_id, "square": records[spin_id]["square"], "closed": bool(records[spin_id].get("closed_index"))})
    return rows


def load_pair_table(spin_ids: set[str]) -> dict[str, dict[tuple[int, int], dict]]:
    found = {}
    with RECORDS.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("spin_id") not in spin_ids:
                continue
            pairs = {}
            for pair in row.get("pairs", []):
                if pair.get("reason") != "measured" or not pair.get("valid") or pair.get("change") is None:
                    continue
                pairs[(int(pair["a0"]), int(pair["a1"]))] = pair
            found[row["spin_id"]] = pairs
    missing = spin_ids - set(found)
    if missing:
        raise RuntimeError(f"{len(missing)} selected spins have no measured pairs")
    return found


def bin_of(pair: dict, low: float, high: float) -> str:
    return change_bin(float(pair["change"]), low, high)


def load_model(device: torch.device, proposed: bool) -> BlockStudent:
    model = BlockStudent().to(device).eval()
    if proposed:
        state = torch.load(DISTILL / "proposed.pt", map_location="cpu", weights_only=True)
        model.load_trainable(state["trainable"])
        model.eval()
    return model


def encode_list(model, device: torch.device, images: list[np.ndarray]) -> np.ndarray:
    def encode(batch):
        with torch.inference_mode():
            return model.encode_cls(normalize_uint8(batch, device))

    with torch.inference_mode():
        return encode_numpy(encode, images)


def encode_spins(rows: list[dict], shift: tuple[int, int] | None, model, device: torch.device) -> dict[tuple[str, int], np.ndarray]:
    encoded = {}
    for row in rows:
        azimuths = [azimuth for azimuth in range(72) if frame_path(row["spin_id"], azimuth).exists()]
        images = [official_crop(row["spin_id"], azimuth, row["square"]) for azimuth in azimuths]
        if shift is not None:
            images = [shift_white(image, *shift) for image in images]
        vectors = encode_list(model, device, images)
        if vectors.shape != (len(azimuths), 768):
            raise RuntimeError("Proposed features are not 768-d")
        norms = np.linalg.norm(vectors, axis=1)
        if float(np.max(np.abs(norms - 1.0))) > 1e-3:
            raise RuntimeError("a cached row is not unit length")
        for azimuth, vector in zip(azimuths, vectors):
            encoded[(row["spin_id"], azimuth)] = vector.astype(np.float32)
        progress("encoded_spin", spin=row["spin_id"], views=len(azimuths), shifted=shift is not None)
    return encoded


def ten_degree_bins(rows: list[dict], low: float, high: float) -> dict[str, dict[tuple[int, int], str]]:
    found = {}
    for row in rows:
        labels = {}
        azimuths = [azimuth for azimuth in range(72) if frame_path(row["spin_id"], azimuth).exists()]
        images = {azimuth: official_crop(row["spin_id"], azimuth, row["square"]) for azimuth in azimuths}
        masks = {azimuth: foreground_mask(image) for azimuth, image in images.items()}
        for azimuth in azimuths:
            other = (azimuth + 2) % 72
            if other not in images:
                continue
            if azimuth in ROI_AZIMUTHS or other in ROI_AZIMUTHS:
                continue
            measured = appearance_change(images[azimuth], masks[azimuth], images[other], masks[other])
            if not measured["valid"] or measured["change"] is None:
                continue
            labels[(azimuth, other)] = change_bin(float(measured["change"]), low, high)
        found[row["spin_id"]] = labels
    return found


def link(spin_id: str, left: int, right: int, pairs: dict, closed: bool) -> dict | None:
    if right == 0 and left == 71 and closed:
        return pairs.get((71, 0))
    if right == left + 1:
        return pairs.get((left, right))
    return None


def motion_windows(row: dict, pairs: dict, low: float, high: float) -> list[dict]:
    present = {azimuth for azimuth in range(72) if frame_path(row["spin_id"], azimuth).exists()}
    closed = 0 in present and 71 in present
    windows = []
    centers = list(present)
    for center in centers:
        slots = [center + offset for offset in (-2, -1, 0, 1, 2, 3)]
        if closed:
            slots = [slot % 72 for slot in slots]
        elif any(slot < 0 or slot > 71 for slot in slots):
            continue
        if any(slot not in present for slot in slots):
            continue
        if any(slot in ROI_AZIMUTHS for slot in slots):
            continue
        links = []
        valid = True
        for left, right in zip(slots, slots[1:]):
            pair = link(row["spin_id"], left, right, pairs, closed)
            if pair is None:
                valid = False
                break
            links.append(bin_of(pair, low, high))
        if not valid:
            continue
        center_bins = (links[1], links[2])
        outer = (links[0], links[3], links[4])
        if any(name == "high" for name in outer):
            continue
        if center_bins != ("small", "small"):
            continue
        windows.append({"family": row["family"], "spin_id": row["spin_id"], "slots": slots, "center": slots[2]})
    return windows


def vector_at(table: dict, spin_id: str, azimuth: int) -> np.ndarray:
    return np.asarray(table[(spin_id, azimuth)], dtype=np.float64)


def window_vectors(window: dict, table: dict) -> np.ndarray:
    return np.stack([vector_at(table, window["spin_id"], azimuth) for azimuth in window["slots"][:5]])


def displacement(window: dict, table: dict) -> dict | None:
    slots = window["slots"]
    points = [vector_at(table, window["spin_id"], azimuth) for azimuth in slots]
    v3 = (points[4] - points[1]) / 3.0
    v5 = (points[5] - points[0]) / 5.0
    step = points[3] - points[2]
    n3 = float(np.linalg.norm(v3))
    n5 = float(np.linalg.norm(v5))
    if n3 < 1e-8 or n5 < 1e-8 or float(np.linalg.norm(step)) < 1e-8:
        return None
    return {
        "v3": v3,
        "v5": v5,
        "step": step,
        "agreement": float(np.dot(v3, v5) / (n3 * n5)),
        "step_cosine": float(np.dot(v3, step) / (n3 * float(np.linalg.norm(step)))),
        "norm_ratio": n3 / n5,
        "norm3": n3,
        "norm5": n5,
        "radius": float(np.linalg.norm(v3 - v5)),
        "family": window["family"],
        "center": window["center"],
        "slots": slots,
        "spin_id": window["spin_id"],
    }


def gate_row(row: dict, floor3: float, floor5: float) -> bool:
    return row["agreement"] >= 0.8 and 2.0 / 3.0 <= row["norm_ratio"] <= 1.5 and row["norm3"] > floor3 and row["norm5"] > floor5


def family_lower(real: dict[str, float], other: dict[str, float]) -> dict:
    return paired_interval(other, real)


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)))


def pairing_contrast(rows: list[dict], left_key: str, right_key: str) -> dict:
    """Compare a real vector pair with one seed-0 permutation of the partner."""
    partner = [rows[int(index)] for index in np.random.default_rng(SEED).permutation(len(rows))]
    real = defaultdict(list)
    shuffled = defaultdict(list)
    for row, other in zip(rows, partner):
        real[row["family"]].append(_cosine(row[left_key], row[right_key]))
        shuffled[row["family"]].append(_cosine(row[left_key], other[right_key]))
    real_mean = {family: float(np.mean(values)) for family, values in real.items()}
    shuffled_mean = {family: float(np.mean(values)) for family, values in shuffled.items()}
    return family_lower(real_mean, shuffled_mean)


def sequence_contrast(rows: list[dict], key: str) -> dict:
    families = sorted({row["family"] for row in rows})
    real = {}
    shuffled = {}
    order = np.random.default_rng(SEED).permutation(len(rows))
    partner = [rows[int(index)] for index in order]
    for family in families:
        own = [row for row in rows if row["family"] == family]
        real[family] = float(np.mean([row[key] for row in own]))
        shuffled[family] = float(np.mean([row[key] for row in partner if row["family"] == family])) if any(row["family"] == family for row in partner) else real[family]
    # The permutation moves values across families, so the family mean of the
    # permuted partner is computed from the partner assigned to each window.
    grouped = defaultdict(list)
    for row, other in zip(rows, partner):
        grouped[row["family"]].append(other[key])
    shuffled = {family: float(np.mean(values)) for family, values in grouped.items()}
    return family_lower(real, shuffled)


def angular_contrast(rows: list[dict]) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["family"]].append(row)
    real = {}
    other = {}
    used = 0
    for family, items in grouped.items():
        scores = []
        controls = []
        for row in items:
            away = [candidate for candidate in items if min((row["center"] - candidate["center"]) % 72, (candidate["center"] - row["center"]) % 72) >= 9]
            if not away:
                continue
            partner = away[0]
            scores.append(row["agreement"])
            controls.append(float(np.dot(row["v3"], partner["v5"]) / (row["norm3"] * partner["norm5"])))
            used += 1
        if scores:
            real[family] = float(np.mean(scores))
            other[family] = float(np.mean(controls))
    return {"pairs": used, "interval": family_lower(real, other) if len(real) >= 2 else None}


def build_examples(clean: dict, rows: list[dict], pairs: dict, low: float, high: float) -> list[dict]:
    examples = []
    for row in rows:
        for window in motion_windows(row, pairs[row["spin_id"]], low, high):
            item = displacement(window, clean)
            if item is not None:
                examples.append(item)
    return examples


def fit_objective(name: str, features: torch.Tensor, pairs: list[dict], device: torch.device) -> dict:
    weight = torch.zeros((768, 768), device=device, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight], lr=1.0, max_iter=1, history_size=20, line_search_fn="strong_wolfe")
    index0 = torch.tensor([pair["i0"] for pair in pairs], device=device)
    index1 = torch.tensor([pair["i1"] for pair in pairs], device=device)
    target0 = torch.tensor(np.stack([pair["p0"] for pair in pairs]), device=device)
    target1 = torch.tensor(np.stack([pair["p1"] for pair in pairs]), device=device)
    motion = torch.tensor(np.stack([pair["v3"] for pair in pairs]), device=device)
    radius = torch.tensor([pair["radius"] for pair in pairs], dtype=torch.float32, device=device)
    active = torch.tensor([pair["active"] for pair in pairs], dtype=torch.bool, device=device)
    sample_weight = torch.tensor([pair["weight"] for pair in pairs], dtype=torch.float32, device=device)

    def loss_of() -> torch.Tensor:
        transformed = F.normalize(features + features @ weight.T, dim=-1)
        left = transformed[index0]
        right = transformed[index1]
        anchor = 0.5 * ((left - target0).square().sum(-1) + (right - target1).square().sum(-1))
        anchor_loss = (anchor * sample_weight).sum() / sample_weight.sum()
        if name == "anchor":
            return anchor_loss
        mask = active
        if name == "average":
            mask = torch.tensor([pair["kind"] == "small" for pair in pairs], dtype=torch.bool, device=device)
            penalty_radius = torch.zeros_like(radius)
        else:
            penalty_radius = radius
        if not bool(mask.any()):
            return anchor_loss
        residual = (right - left - motion).norm(dim=-1)
        penalty = F.relu(residual - penalty_radius).square()
        motion_loss = (penalty[mask] * sample_weight[mask]).sum() / sample_weight[mask].sum()
        return anchor_loss + motion_loss

    history = []
    stable = 0
    reason = "iteration_limit"
    for step in range(50):
        def closure():
            optimizer.zero_grad(set_to_none=True)
            value = loss_of()
            value.backward()
            return value

        value = optimizer.step(closure)
        current = float(value.detach())
        gradient = float(weight.grad.detach().abs().max()) if weight.grad is not None else float("inf")
        history.append({"step": step + 1, "loss": current, "grad_max": gradient})
        if len(history) >= 2:
            previous = history[-2]["loss"]
            relative = abs(previous - current) / max(abs(previous), 1e-12)
            stable = stable + 1 if relative < 1e-5 else 0
        if not np.isfinite(current):
            reason = "non_finite"
            break
        if gradient < 1e-6 or stable >= 3:
            reason = "converged"
            break
    indeterminate = reason == "iteration_limit" and len(history) >= 4 and abs(history[-1]["loss"] - history[-4]["loss"]) / max(abs(history[-4]["loss"]), 1e-12) > 1e-4
    return {"name": name, "loss_start": history[0]["loss"], "loss_end": history[-1]["loss"], "reason": reason, "indeterminate": indeterminate, "steps": len(history), "grad_end": history[-1]["grad_max"], "weight": weight.detach()}


def apply_map(features: np.ndarray, weight: torch.Tensor) -> np.ndarray:
    source = torch.tensor(features, dtype=weight.dtype, device=weight.device)
    with torch.no_grad():
        mapped = F.normalize(source + source @ weight.T, dim=-1)
    return mapped.cpu().numpy().astype(np.float32)


def local_distances(table: dict, rows: list[dict], pairs: dict, low: float, high: float) -> dict[str, dict[str, float]]:
    scored = {}
    for row in rows:
        small = []
        ninety = []
        present = [azimuth for azimuth in range(72) if (row["spin_id"], azimuth) in table]
        for (left, right), pair in pairs[row["spin_id"]].items():
            if left in ROI_AZIMUTHS or right in ROI_AZIMUTHS:
                continue
            if (row["spin_id"], left) not in table or (row["spin_id"], right) not in table:
                continue
            if bin_of(pair, low, high) != "small":
                continue
            small.append(float(1.0 - np.dot(vector_at(table, row["spin_id"], left), vector_at(table, row["spin_id"], right))))
        for azimuth in present:
            other = (azimuth + 18) % 72
            if other not in present or azimuth in ROI_AZIMUTHS or other in ROI_AZIMUTHS:
                continue
            ninety.append(float(1.0 - np.dot(vector_at(table, row["spin_id"], azimuth), vector_at(table, row["spin_id"], other))))
        if not small:
            continue
        values = np.asarray(small)
        scored[row["family"]] = {"d5": float(values.mean()), "p95": float(np.quantile(values, 0.95)), "d90": float(np.mean(ninety)) if ninety else None}
    return scored


def within_family_variance(table: dict, rows: list[dict]) -> dict[str, float]:
    scored = {}
    for row in rows:
        vectors = np.stack([vector_at(table, row["spin_id"], azimuth) for azimuth in range(72) if (row["spin_id"], azimuth) in table])
        center = vectors.mean(axis=0)
        scored[row["family"]] = float(np.mean(np.sum((vectors - center) ** 2, axis=1)))
    return scored


def retrieval_by_object(features: dict[str, np.ndarray], rows: list[dict]) -> dict[str, dict[str, float]]:
    gallery = [row for row in rows if row["session"] == DEV_GALLERY_SESSION]
    by_category = defaultdict(list)
    for row in gallery:
        by_category[row["category"]].append(row)
    queries = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["session"] in DEV_QUERY_SESSIONS:
            queries[row["session"]][row["object_id"]].append(row["frame"])
    collected = defaultdict(lambda: {"mAP": [], "recall_at_1": []})
    for _session, objects in queries.items():
        for category, members in by_category.items():
            object_ids = sorted({row["object_id"] for row in members})
            if len(object_ids) < 2:
                continue
            gallery_matrix = np.stack([features[row["frame"]] for row in members])
            gallery_ids = [row["object_id"] for row in members]
            for object_id in object_ids:
                if object_id not in objects:
                    continue
                query = np.stack([features[frame] for frame in objects[object_id]])
                score = retrieval_scores_tie_aware(query, [object_id] * len(query), gallery_matrix, gallery_ids)
                collected[object_id]["mAP"].append(score["mAP"])
                collected[object_id]["recall_at_1"].append(score["recall_at_1"])
    return {object_id: {key: float(np.mean(values)) for key, values in metrics.items()} for object_id, metrics in collected.items()}


def metric_document() -> dict:
    rows = {}
    for name, steps in (("uniform", [5, 5, 5, 5]), ("alternating", [2, 8, 2, 8]), ("reversed_step", [8, -2, 8, -2])):
        score = window_scores(circle_points(steps))
        contracted = window_scores(contract_points(circle_points(steps)))
        rows[name] = {"measured": score, "contracted_excess": contracted["excess"], "contracted_speed": contracted["speed_ratio"], "distance_ratio": float(cosine_distances(contract_points(circle_points(steps))).mean() / cosine_distances(circle_points(steps)).mean())}
    return {"synthetic": rows, "gap_creates_no_window": complete_centers([0, 1, 2, 3, 4, 6, 7, 8, 9, 10]) == [2, 8]}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    selection_before = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    proposed_path = DISTILL / "proposed.pt"
    digest = sha256(proposed_path)
    if digest != PROPOSED_SHA or digest != json.loads(LOCK.read_text())["models"]["proposed"]["sha256"]:
        raise RuntimeError("Proposed checkpoint does not match the locked hash")
    protocol = development_protocol()
    assert_development(protocol)
    partitions = choose_families()
    fit_rows = family_rows(partitions["cache_fit"])
    check_rows = family_rows(partitions["cache_check"])
    edges = json.loads(TERTILES.read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    pairs = load_pair_table({row["spin_id"] for row in fit_rows + check_rows})
    shift_index = int(np.random.default_rng(SEED).integers(0, len(SHIFTS)))
    shift = tuple(SHIFTS[shift_index])
    manifest = {
        "proposed_sha256": digest,
        "selection_bytes": selection_before[1],
        "cache_sources": {
            "whole_partial_cache": "RGB crops, not Proposed CLS",
            "smooth_distill_teacher_features": "Frozen and Frozen 5-view targets",
            "equivariant_split_frozen_train": "Frozen CLS",
            "core50_consecutive_cls": "Frozen CORe50 development CLS",
            "proposed_unit_cls_reused": False,
        },
        "partitions": {key: partitions[key] for key in ("cache_fit", "cache_check", "internal_dev")},
        "pilot_fit_count": len(partitions["pilot_fit"]),
        "trained_families": partitions["trained_families"],
        "check_pool": partitions["check_pool"],
        "shift": list(shift),
        "seed": SEED,
        "official_test_opened": False,
    }
    write_json(OUT / "cache_manifest.json", manifest)
    write_json(OUT / "metric_checks.json", metric_document())
    device = torch.device("cuda:0")
    model = load_model(device, True)
    progress("encode_fit")
    clean_fit = encode_spins(fit_rows, None, model, device)
    shifted_fit = encode_spins(fit_rows, shift, model, device)
    progress("encode_check")
    clean_check = encode_spins(check_rows, None, model, device)
    frozen_model = load_model(device, False)
    clean_check_frozen = encode_spins(check_rows, None, frozen_model, device)
    probe_keys = list(clean_fit)[:128]
    probe_images = []
    probe_shifted = []
    for spin_id, azimuth in probe_keys:
        row = next(item for item in fit_rows if item["spin_id"] == spin_id)
        image = official_crop(spin_id, azimuth, row["square"])
        probe_images.append(image)
        probe_shifted.append(shift_white(image, 3, 0))
    probe_clean = encode_list(model, device, probe_images)
    probe_move = encode_list(model, device, probe_shifted)
    displacement_norm = np.linalg.norm(probe_move - probe_clean, axis=1)
    noise_p95 = float(np.quantile(displacement_norm, 0.95))
    floor3 = max(noise_p95 / 3.0, 1e-6)
    floor5 = max(noise_p95 / 5.0, 1e-6)
    fit_examples = build_examples(clean_fit, fit_rows, pairs, low, high)
    for row in fit_examples:
        row["gated"] = gate_row(row, floor3, floor5)
        row["outside"] = float(np.linalg.norm(row["step"] - row["v3"])) > row["radius"]
    by_family = defaultdict(int)
    for row in fit_examples:
        by_family[row["family"]] += 1
    covered = sum(count >= 10 for count in by_family.values())
    gated = [row for row in fit_examples if row["gated"]]
    outside_rate = float(np.mean([row["outside"] for row in gated])) if gated else 0.0
    agreement = pairing_contrast(fit_examples, "v3", "v5") if len(fit_examples) >= 2 else None
    step_match = pairing_contrast(fit_examples, "v3", "step") if len(fit_examples) >= 2 else None
    angular = angular_contrast(fit_examples) if fit_examples else None
    signal = {
        "windows": len(fit_examples),
        "families_with_10": covered,
        "gate_rate": float(len(gated) / len(fit_examples)) if fit_examples else 0.0,
        "outside_rate": outside_rate,
        "noise_p95": noise_p95,
        "floor3": floor3,
        "floor5": floor5,
        "agreement_vs_permutation": agreement,
        "step_vs_permutation": step_match,
        "agreement_vs_distant_center": angular,
    }
    signal_ok = covered >= 30 and signal["gate_rate"] >= 0.30 and outside_rate >= 0.10 and agreement and agreement["ci95"][0] > 0 and step_match and step_match["ci95"][0] > 0 and angular and angular["interval"] and angular["interval"]["ci95"][0] > 0
    manifest["signal"] = {key: signal[key] for key in ("windows", "families_with_10", "gate_rate", "outside_rate", "noise_p95")}
    write_json(OUT / "cache_manifest.json", manifest)

    # Linear maps use the shifted central frames and the clean teacher.
    moderate = ten_degree_bins(fit_rows, low, high)
    needed = {(row["spin_id"], azimuth) for row in fit_examples for azimuth in row["slots"][2:4]}
    for row in fit_rows:
        for (left, right), label in moderate[row["spin_id"]].items():
            if label == "moderate":
                needed.add((row["spin_id"], left))
                needed.add((row["spin_id"], right))
    row_keys = sorted(key for key in needed if key in shifted_fit and key in clean_fit)
    index = {key: position for position, key in enumerate(row_keys)}
    feature_matrix = torch.tensor(np.stack([shifted_fit[key] for key in row_keys]), dtype=torch.float32, device=device)
    pair_rows = []
    per_family_small = defaultdict(list)
    per_family_moderate = defaultdict(list)
    for row in fit_examples:
        per_family_small[row["family"]].append(row)
    for row in fit_rows:
        for (left, right), label in moderate[row["spin_id"]].items():
            if label != "moderate":
                continue
            if (row["spin_id"], left) not in index or (row["spin_id"], right) not in index:
                continue
            per_family_moderate[row["family"]].append((row["spin_id"], left, right))
    for family in partitions["cache_fit"]:
        small = per_family_small[family]
        mid = per_family_moderate[family]
        if not small:
            continue
        small_weight = 0.8 / len(small) if mid else 1.0 / len(small)
        mid_weight = 0.2 / len(mid) if mid else 0.0
        for row in small:
            slots = row["slots"]
            pair_rows.append({"i0": index[(row["spin_id"], slots[2])], "i1": index[(row["spin_id"], slots[3])], "p0": clean_fit[(row["spin_id"], slots[2])], "p1": clean_fit[(row["spin_id"], slots[3])], "v3": row["v3"].astype(np.float32), "radius": float(row["radius"]), "active": bool(row["gated"]), "kind": "small", "weight": small_weight, "family": family})
        for spin_id, left, right in mid:
            pair_rows.append({"i0": index[(spin_id, left)], "i1": index[(spin_id, right)], "p0": clean_fit[(spin_id, left)], "p1": clean_fit[(spin_id, right)], "v3": np.zeros(768, dtype=np.float32), "radius": 0.0, "active": False, "kind": "moderate", "weight": mid_weight, "family": family})
    if not pair_rows:
        raise RuntimeError("the fit split produced no anchor pairs")
    progress("optimize", pairs=len(pair_rows), small=sum(pair["kind"] == "small" for pair in pair_rows), moderate=sum(pair["kind"] == "moderate" for pair in pair_rows))
    maps = {name: fit_objective(name, feature_matrix, pair_rows, device) for name in ("anchor", "average", "motion")}
    for item in maps.values():
        item["weight_norm"] = float(item["weight"].norm())

    fine_lengths, coarse_lengths = [], []
    for row in fit_examples:
        score = window_scores(window_vectors({"spin_id": row["spin_id"], "slots": row["slots"]}, clean_fit))
        if score is None:
            continue
        fine_lengths.extend((score["fine_left_norm"], score["fine_right_norm"]))
        coarse_lengths.extend((score["coarse_left_norm"], score["coarse_right_norm"]))
    tau_fine = chord_floor(np.asarray(fine_lengths))
    tau_coarse = chord_floor(np.asarray(coarse_lengths))
    check_windows = []
    for row in check_rows:
        check_windows.extend(motion_windows(row, pairs[row["spin_id"]], low, high))

    def mapped_table(table: dict, weight: torch.Tensor | None) -> dict:
        if weight is None:
            return table
        keys = list(table)
        matrix = apply_map(np.stack([table[key] for key in keys]), weight)
        return {key: matrix[position] for position, key in enumerate(keys)}

    tables = {"proposed": clean_check, "frozen": clean_check_frozen}
    for name, item in maps.items():
        tables[name] = mapped_table(clean_check, item["weight"])
    proposed_groups = defaultdict(list)
    grouped = {name: defaultdict(list) for name in tables if name != "frozen"}
    for window in check_windows:
        holder = {}
        skip = False
        for name in grouped:
            try:
                holder[name] = window_scores(window_vectors(window, tables[name]))
            except KeyError:
                skip = True
        if skip:
            continue
        for name in grouped:
            grouped[name][window["family"]].append(holder[name])
            if name == "proposed":
                proposed_groups[window["family"]].append(holder[name])
    family_metrics = {}
    window_summary = {}
    for name, families in grouped.items():
        per_family = {}
        records = []
        for family, scores in families.items():
            valid = [(index, score) for index, score in enumerate(scores) if score is not None and proposed_groups[family][index] is not None]
            if not valid:
                continue
            per_family[family] = {
                "excess": float(np.mean([score["excess"] for _index, score in valid])),
                "paired_excess": float(np.mean([max(0.0, score["alpha_h"] - proposed_groups[family][index]["alpha_coarse"] / 2.0) for index, score in valid])),
                "speed_ratio": float(np.mean([score["speed_ratio"] for _index, score in valid])),
            }
            for index, score in enumerate(scores):
                records.append({"proposed": proposed_groups[family][index], "candidate": score})
        family_metrics[name] = per_family
        if name != "proposed":
            window_summary[name] = summarize_windows(records, tau_fine, tau_coarse)
    distances = {name: local_distances(table, check_rows, pairs, low, high) for name, table in tables.items()}
    variances = {name: within_family_variance(table, check_rows) for name, table in tables.items() if name != "frozen"}
    rank = {}
    for name, table in tables.items():
        stacked = np.stack([vector for row in check_rows for azimuth in range(72) if (row["spin_id"], azimuth) in table for vector in (vector_at(table, row["spin_id"], azimuth),)])
        rank[name] = collapse_stats(stacked)

    sequences = list_sequences()
    with np.load(FROZEN_CORE, allow_pickle=True) as payload:
        stored = [str(key) for key in payload["sequence_id"]]
        wanted = [f"s{row['session']}/{row['object_id']}" for row in sequences]
        if stored != wanted:
            raise RuntimeError("the frozen CORe50 cache does not match development")
        frozen_bank = [np.array(payload["features"][index], dtype=np.float32, copy=True) for index in range(len(sequences))]
    core_rows = []
    core_images = []
    for sequence in sequences:
        if int(sequence["category"]) not in DEV_CATEGORIES or int(sequence["session"]) not in (DEV_GALLERY_SESSION, *DEV_QUERY_SESSIONS):
            raise RuntimeError("a CORe50 sequence left development")
        for path in sequence["paths"]:
            core_rows.append({"frame": f"s{sequence['session']}/{sequence['object_id']}/{path.stem}", "object_id": sequence["object_id"], "session": int(sequence["session"]), "category": int(sequence["category"])})
            core_images.append(load_frame(path))
    progress("encode_core50", frames=len(core_images))
    core_proposed = encode_list(model, device, core_images)
    flat_frozen = []
    for sequence, bank in zip(sequences, frozen_bank):
        if len(bank) != len(sequence["paths"]):
            raise RuntimeError("frozen CORe50 cache length does not match the frames")
        flat_frozen.append(bank)
    core_frozen = np.concatenate(flat_frozen)
    core_features = {
        "proposed": {row["frame"]: core_proposed[index] for index, row in enumerate(core_rows)},
        "frozen": {row["frame"]: core_frozen[index] for index, row in enumerate(core_rows)},
    }
    for name, item in maps.items():
        core_features[name] = {row["frame"]: vector for row, vector in zip(core_rows, apply_map(core_proposed, item["weight"]))}
    retrieval = {name: retrieval_by_object(features, core_rows) for name, features in core_features.items()}

    def family_numbers(source: dict[str, dict[str, float]], metric: str) -> dict[str, float]:
        return {family: values[metric] for family, values in source.items() if values.get(metric) is not None}

    contrasts = {}
    stability = {}
    for name in ("anchor", "average", "motion"):
        contrasts[name] = {metric: paired_interval(family_numbers(family_metrics["proposed"], metric), family_numbers(family_metrics[name], metric)) for metric in ("excess", "paired_excess", "speed_ratio")}
        stability[name] = {
            "d5": paired_interval(family_numbers(distances["proposed"], "d5"), family_numbers(distances[name], "d5")),
            "p95": paired_interval(family_numbers(distances["proposed"], "p95"), family_numbers(distances[name], "p95")),
            "d90": paired_interval(family_numbers(distances["proposed"], "d90"), family_numbers(distances[name], "d90")),
            "variance": paired_interval(variances["proposed"], variances[name]),
            "mAP": paired_interval({key: value["mAP"] for key, value in retrieval["proposed"].items()}, {key: value["mAP"] for key, value in retrieval[name].items()}),
            "recall_at_1": paired_interval({key: value["recall_at_1"] for key, value in retrieval["proposed"].items()}, {key: value["recall_at_1"] for key, value in retrieval[name].items()}),
        }
    diagnosis = {
        "signal": signal,
        "signal_passed": bool(signal_ok),
        "solver": {name: {key: value for key, value in item.items() if key != "weight"} for name, item in maps.items()},
        "tau_fine": tau_fine,
        "tau_coarse": tau_coarse,
        "family_metrics": family_metrics,
        "windows": window_summary,
        "distances": {name: {family: values for family, values in scored.items()} for name, scored in distances.items()},
        "within_family_variance": variances,
        "rank": rank,
        "retrieval": retrieval,
        "contrasts_minus_proposed": contrasts,
        "stability_minus_proposed": stability,
        "core50_repeated_use": True,
        "core50_external_replication": False,
        "frozen_core_frames_checked": len(frozen_bank),
    }
    motion = contrasts["motion"]
    motion_gain = []
    for metric in ("excess", "paired_excess", "speed_ratio"):
        base = float(np.mean(list(family_numbers(family_metrics["proposed"], metric).values())))
        change = motion[metric]["point"]
        motion_gain.append(base > 1e-6 and -change / base >= 0.05 and motion[metric]["ci95"][1] < 0)
    separated = motion["paired_excess"]["ci95"][1] < min(contrasts["anchor"]["paired_excess"]["ci95"][1], contrasts["average"]["paired_excess"]["ci95"][1]) and motion["paired_excess"]["point"] < contrasts["average"]["paired_excess"]["point"] and motion["speed_ratio"]["point"] <= contrasts["average"]["speed_ratio"]["point"]
    if any(item["indeterminate"] or item["reason"] == "non_finite" for item in maps.values()):
        status = "입력/수치 검증 실패"
        interpretation = "solver"
    elif not signal_ok:
        status = "근거 부족"
        interpretation = "insufficient_signal"
    elif all(motion_gain) and separated:
        status = "진행"
        interpretation = "cache_go"
    elif motion["paired_excess"]["ci95"][0] > 0:
        status = "효과 기준 미달"
        interpretation = "measured_degradation"
    else:
        status = "근거 부족" if motion["paired_excess"]["ci95"][0] <= 0 <= motion["paired_excess"]["ci95"][1] else "효과 기준 미달"
        interpretation = "linear_map_not_separated" if not separated else "below_effect_bar"
    diagnosis["status"] = status
    diagnosis["interpretation"] = interpretation
    diagnosis["seconds"] = time.perf_counter() - started
    diagnosis["pilot_started"] = False
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection_before:
        raise RuntimeError("selection.json changed")
    write_json(OUT / "cache_diagnosis.json", diagnosis)
    progress("done", status=status)


if __name__ == "__main__":
    main()
