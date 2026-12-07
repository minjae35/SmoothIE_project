"""Stage A only: multi-positive temporal contrastive feasibility.

The encoder stays the existing SmoothIE DINOv2. Blocks 10-11 and the final
LayerNorm are trained. The projector is unused. No relational distillation,
LoRA, or adapter is implemented.

The AdamW probe and, if it qualifies, the one-epoch pilot both score a
diagnostic holdout drawn from ABO train. The 80-spin validation slice, ABO
validation, ABO test, CORe50 test, and DAVIS are not opened. Official
checkpoints and selection files are not read or written.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from smoothie.data.pairs import _crop  # noqa: E402
from smoothie.data.store import load_spin_buckets  # noqa: E402
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.metrics.common import l2_normalize_rows  # noqa: E402
from smoothie.models.smoothie import SmoothIE, normalize_uint8  # noqa: E402

OUT_DIR = ROOT / "outputs" / "smoothie_analysis" / "contrastive_stage_a"
CATALOG = ROOT / "outputs" / "smoothie_train" / "pair_catalog.json"
RECORDS = ROOT / "outputs" / "abo_prep" / "spin_records.jsonl"
FROZEN_CORE50 = ROOT / "outputs" / "frozen_baseline" / "comparison.json"

SEED = 0
N_TYPES = 8
SPINS_PER_TYPE = 4
UPDATE_SPINS = 32
HOLDOUT_TRIPLETS = 4
TAU = 0.1
WEIGHT_5 = 1.0
WEIGHT_10 = 0.25
LR = 1e-5
WEIGHT_DECAY = 0.0
MAX_STEPS = 8
PILOT_BATCH_SPINS = 32
DISTANCE_DROP = 0.001
CROSS_SLACK = 0.01
RANK_FLOOR = 0.9
WITHIN_DROP = 0.02
GAP_FLOOR = 0.5
GAP_MIN = 0.01
PILOT_CROSS_STOP = 0.03
PILOT_WITHIN_STOP = 0.05
CORE50_DROP = 0.03


def _plain(value):
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def small_triplets(spin: dict) -> list[tuple[int, int, int]]:
    edges = {(int(pair[0]), int(pair[1])) for pair in spin["near"]}
    found = []
    for left, right in edges:
        if (right - left) % 72 != 1:
            continue
        third = (right + 1) % 72
        if (right, third) in edges:
            found.append((left, right, third))
    return sorted(found)


def product_types() -> dict[str, str]:
    found = {}
    with RECORDS.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("split") == "train" and record.get("status") == "ok" and record.get("product_type"):
                found[record["spin_id"]] = record["product_type"]
    return found


def choose_splits(spins: list[dict], types: dict[str, str]) -> dict:
    buckets = load_spin_buckets()
    val_ids = {spin_id for spin_id, kind in buckets.items() if kind == "val"}
    subset80 = sorted(path.stem for path in (ROOT / "outputs" / "frozen_baseline" / "abo_cache").glob("*.npz"))[:80]
    usable = []
    by_type: dict[str, list[dict]] = {}
    for spin in spins:
        if not small_triplets(spin):
            continue
        kind = types.get(spin["spin_id"])
        if not kind:
            continue
        usable.append(spin)
        by_type.setdefault(kind, []).append(spin)
    rich = sorted(kind for kind, rows in by_type.items() if len(rows) >= 8)
    rng = np.random.default_rng(SEED)
    type_order = [rich[int(index)] for index in rng.permutation(len(rich))]
    chosen_types = type_order[:N_TYPES]
    holdout = []
    held_ids = set()
    for kind in chosen_types:
        rows = by_type[kind]
        order = rng.permutation(len(rows))
        for index in order[:SPINS_PER_TYPE]:
            spin = rows[int(index)]
            holdout.append(spin)
            held_ids.add(spin["spin_id"])
    complement = [spin for spin in usable if spin["spin_id"] not in held_ids]
    order = rng.permutation(len(complement))
    update = [complement[int(index)] for index in order[:UPDATE_SPINS]]
    update_ids = {spin["spin_id"] for spin in update}
    info = {
        "catalog_spins": len(spins),
        "usable_spins": len(usable),
        "types_with_at_least_8": len(rich),
        "holdout_types": chosen_types,
        "train_val_overlap": len({spin["spin_id"] for spin in spins} & val_ids),
        "train_subset80_overlap": len({spin["spin_id"] for spin in spins} & set(subset80)),
        "holdout_in_val": len(held_ids & val_ids),
        "holdout_in_subset80": len(held_ids & set(subset80)),
        "update_holdout_overlap": len(update_ids & held_ids),
        "product_type_in_training_catalog": "product_type" in spins[0],
        "product_type_source": str(RECORDS.relative_to(ROOT)),
    }
    if info["update_holdout_overlap"] or info["holdout_in_val"] or info["holdout_in_subset80"]:
        raise RuntimeError(f"split is not isolated: {info}")
    return {"update": update, "holdout": holdout, "info": info, "types": types}


def spaced(triplets: list[tuple[int, int, int]], count: int) -> list[tuple[int, int, int]]:
    if len(triplets) <= count:
        return triplets
    indexes = np.linspace(0, len(triplets) - 1, count)
    return [triplets[int(index)] for index in indexes]


def load_views(spins: list[dict], triplets_per_spin: int, cache: dict) -> dict:
    triplets = []
    for index, spin in enumerate(spins, start=1):
        chosen = spaced(small_triplets(spin), triplets_per_spin)
        for azimuths in chosen:
            keys = []
            for azimuth in azimuths:
                key = f"{spin['spin_id']}:{azimuth}"
                if key not in cache:
                    image = np.array(_crop(spin["spin_id"], azimuth, spin["square"]), dtype=np.uint8, copy=True)
                    cache[key] = torch.from_numpy(image).permute(2, 0, 1).contiguous()
                keys.append(key)
            triplets.append({"spin_id": spin["spin_id"], "keys": keys, "azimuths": [int(item) for item in azimuths]})
        if index % 200 == 0:
            print(f"loaded {index}/{len(spins)} spins", flush=True)
    return {"triplets": triplets, "spin_ids": [spin["spin_id"] for spin in spins]}


def batch_from_triplets(packed: dict, cache: dict) -> dict:
    spin_ids = []
    azimuths = []
    frames = []
    for triplet in packed["triplets"]:
        for key, azimuth in zip(triplet["keys"], triplet["azimuths"]):
            spin_ids.append(triplet["spin_id"])
            azimuths.append(int(azimuth))
            frames.append(cache[key])
    return {"frames": torch.stack(frames), "spin_ids": spin_ids, "azimuths": azimuths}


def positive_weights(spin_ids: list[str], azimuths: list[int], device: torch.device) -> torch.Tensor:
    count = len(spin_ids)
    weights = torch.zeros(count, count, device=device)
    for left in range(count):
        for right in range(count):
            if left == right or spin_ids[left] != spin_ids[right]:
                continue
            delta = (azimuths[left] - azimuths[right]) % 72
            delta = min(delta, 72 - delta)
            if delta == 1:
                weights[left, right] = WEIGHT_5
            elif delta == 2:
                weights[left, right] = WEIGHT_10
    if float(weights.sum()) <= 0:
        raise RuntimeError("contrastive batch has no temporal positives")
    return weights


def contrastive_loss(features: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    unit = F.normalize(features.float(), dim=-1)
    logits = unit @ unit.T / TAU
    logits = logits.masked_fill(torch.eye(unit.shape[0], device=unit.device, dtype=torch.bool), -1e4)
    log_prob = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    per_anchor = -(weights * log_prob).sum(dim=-1) / weights.sum(dim=-1).clamp_min(1e-8)
    return per_anchor.mean()


def positive_distance_loss(features: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    unit = F.normalize(features.float(), dim=-1)
    distance = 1.0 - (unit @ unit.T)
    return (weights * distance).sum() / weights.sum()


def encode_map(model: SmoothIE, cache: dict, keys: list[str], device: torch.device) -> dict[str, np.ndarray]:
    features = {}
    was = model.training
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(keys), 64):
            chunk = keys[start : start + 64]
            tensor = torch.stack([cache[key] for key in chunk])
            encoded = model.embed(normalize_uint8(tensor, device)).float().cpu().numpy()
            features.update(zip(chunk, encoded))
    if was:
        model.train()
    return features


def _centroids(features: dict[str, np.ndarray], keys_by_spin: dict[str, list[str]]) -> dict[str, np.ndarray]:
    centroids = {}
    for spin_id, keys in keys_by_spin.items():
        rows = l2_normalize_rows(np.stack([features[key] for key in keys]))
        centroid = rows.mean(axis=0)
        centroids[spin_id] = centroid / max(float(np.linalg.norm(centroid)), 1e-12)
    return centroids


def measure(features: dict[str, np.ndarray], packed: dict, types: dict[str, str]) -> dict:
    distances = []
    far = []
    angles = []
    step_norms = []
    keys_by_spin: dict[str, list[str]] = {}
    seen = set()
    for triplet in packed["triplets"]:
        views = l2_normalize_rows(np.stack([features[key] for key in triplet["keys"]]))
        distances.append(float(1.0 - np.dot(views[0], views[1])))
        distances.append(float(1.0 - np.dot(views[1], views[2])))
        far.append(float(1.0 - np.dot(views[0], views[2])))
        step_a = views[1] - views[0]
        step_b = views[2] - views[1]
        norm_a = float(np.linalg.norm(step_a))
        norm_b = float(np.linalg.norm(step_b))
        step_norms.extend((norm_a, norm_b))
        cosine = float(np.dot(step_a, step_b) / max(norm_a, 1e-6) / max(norm_b, 1e-6))
        angles.append(float(np.arccos(np.clip(cosine, -1.0, 1.0))))
        for key in triplet["keys"]:
            if key in seen:
                continue
            seen.add(key)
            keys_by_spin.setdefault(triplet["spin_id"], []).append(key)
    centroids = _centroids(features, keys_by_spin)
    order = list(centroids)
    matrix = np.stack([centroids[spin_id] for spin_id in order])
    similarity = matrix @ matrix.T
    within = []
    between = []
    for left in range(len(order)):
        for right in range(left + 1, len(order)):
            value = float(similarity[left, right])
            if types[order[left]] == types[order[right]]:
                within.append(value)
            else:
                between.append(value)
    keys = [key for spin_keys in keys_by_spin.values() for key in spin_keys]
    stats = collapse_stats(np.stack([features[key] for key in keys]))
    within_mean = float(np.mean(within))
    between_mean = float(np.mean(between))
    return {
        "distance": float(np.mean(distances)),
        "distance_10": float(np.mean(far)),
        "turning": float(np.mean(angles)),
        "step_norm": float(np.mean(step_norms)),
        "cross_spin_cosine": float(np.mean(similarity[~np.eye(len(order), dtype=bool)])),
        "within_type_cosine": within_mean,
        "between_type_cosine": between_mean,
        "category_gap": within_mean - between_mean,
        "n_within_pairs": len(within),
        "n_between_pairs": len(between),
        "normalized_effective_rank": stats.get("normalized_effective_rank"),
        "effective_rank": stats.get("effective_rank"),
        "mean_variance": stats.get("mean_variance"),
        "n_images": len(keys),
        "n_spins": len(order),
        "n_triplets": len(packed["triplets"]),
    }


def gate_failures(current: dict, frozen: dict) -> list[str]:
    reasons = []
    if current["distance"] > frozen["distance"] - DISTANCE_DROP:
        reasons.append("distance")
    if current["cross_spin_cosine"] > frozen["cross_spin_cosine"] + CROSS_SLACK:
        reasons.append("cross_spin")
    rank = current["normalized_effective_rank"]
    if rank is None or rank < RANK_FLOOR * frozen["normalized_effective_rank"]:
        reasons.append("rank")
    variance = current["mean_variance"]
    if variance is None or variance < RANK_FLOOR * frozen["mean_variance"]:
        reasons.append("variance")
    if current["within_type_cosine"] < frozen["within_type_cosine"] - WITHIN_DROP:
        reasons.append("within_type")
    if frozen["category_gap"] > GAP_MIN and current["category_gap"] < GAP_FLOOR * frozen["category_gap"]:
        reasons.append("category_gap")
    return reasons


def pilot_stop_reasons(current: dict, frozen: dict) -> list[str]:
    reasons = []
    rank = current["normalized_effective_rank"]
    variance = current["mean_variance"]
    if rank is None or rank < RANK_FLOOR * frozen["normalized_effective_rank"]:
        reasons.append("rank")
    if variance is None or variance < RANK_FLOOR * frozen["mean_variance"]:
        reasons.append("variance")
    if current["cross_spin_cosine"] > frozen["cross_spin_cosine"] + PILOT_CROSS_STOP:
        reasons.append("cross_spin")
    if current["within_type_cosine"] < frozen["within_type_cosine"] - PILOT_WITHIN_STOP:
        reasons.append("within_type")
    if frozen["category_gap"] > GAP_MIN and current["category_gap"] < GAP_FLOOR * frozen["category_gap"]:
        reasons.append("category_gap")
    return reasons


def encoder_parameters(model: SmoothIE) -> list[torch.nn.Parameter]:
    parameters = [parameter for block in model.backbone.blocks[10:] for parameter in block.parameters()]
    parameters.extend(model.backbone.norm.parameters())
    for parameter in model.projector.parameters():
        parameter.requires_grad_(False)
    return parameters


def clone_state(model: SmoothIE) -> dict:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def restore_state(model: SmoothIE, state: dict) -> None:
    model.load_state_dict(state)


def forward_batch(model: SmoothIE, batch: dict, device: torch.device) -> torch.Tensor:
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        return model.encode_cls(normalize_uint8(batch["frames"], device))


def run_steps(model, batch, weights, holdout_keys, holdout_packed, cache, types, device, kind: str) -> list[dict]:
    parameters = encoder_parameters(model)
    optimizer = torch.optim.AdamW(parameters, lr=LR, weight_decay=WEIGHT_DECAY)
    rows = []
    model.train()
    for step in range(1, MAX_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        features = forward_batch(model, batch, device)
        loss = contrastive_loss(features, weights) if kind == "contrastive" else positive_distance_loss(features, weights)
        loss.backward()
        optimizer.step()
        encoded = encode_map(model, cache, holdout_keys, device)
        current = measure(encoded, holdout_packed, types)
        current["step"] = step
        current["train_loss"] = float(loss.detach())
        rows.append(current)
        print(f"{kind} step {step} loss {current['train_loss']:.4f} D {current['distance']:.5f} cross {current['cross_spin_cosine']:.4f} within {current['within_type_cosine']:.4f} gap {current['category_gap']:.4f} var {current['mean_variance']:.6f}", flush=True)
    return rows


def attach_failures(rows: list[dict], frozen: dict) -> None:
    for row in rows:
        row["failures"] = gate_failures(row, frozen)
        row["passes"] = not row["failures"]


def negative_composition(batch: dict, types: dict[str, str]) -> dict:
    same = 0
    different = 0
    spins = {}
    for spin_id in batch["spin_ids"]:
        spins[spin_id] = types[spin_id]
    ids = list(spins)
    for left in range(len(ids)):
        for right in range(left + 1, len(ids)):
            if spins[ids[left]] == spins[ids[right]]:
                same += 1
            else:
                different += 1
    return {
        "update_spins": len(ids),
        "same_type_spin_pairs": same,
        "different_type_spin_pairs": different,
        "type_counts": {kind: sum(1 for value in spins.values() if value == kind) for kind in sorted(set(spins.values()))},
    }


def load_pilot_triplets(spins: list[dict], cache: dict) -> list[dict]:
    packed = load_views(spins, 1, cache)
    return packed["triplets"]


def run_pilot(model, train_spins, holdout_packed, holdout_keys, cache, types, frozen, device) -> dict:
    triplets = load_pilot_triplets(train_spins, cache)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(triplets))
    usable = len(triplets) - (len(triplets) % PILOT_BATCH_SPINS)
    parameters = encoder_parameters(model)
    optimizer = torch.optim.AdamW(parameters, lr=LR, weight_decay=WEIGHT_DECAY)
    history = []
    stopped = None
    model.train()
    step = 0
    for start in range(0, usable, PILOT_BATCH_SPINS):
        step += 1
        chosen = [triplets[int(index)] for index in order[start : start + PILOT_BATCH_SPINS]]
        batch = batch_from_triplets({"triplets": chosen}, cache)
        weights = positive_weights(batch["spin_ids"], batch["azimuths"], device)
        optimizer.zero_grad(set_to_none=True)
        features = forward_batch(model, batch, device)
        loss = contrastive_loss(features, weights)
        loss.backward()
        optimizer.step()
        if step % 15 == 0 or start + PILOT_BATCH_SPINS >= usable:
            current = measure(encode_map(model, cache, holdout_keys, device), holdout_packed, types)
            current["step"] = step
            current["train_loss"] = float(loss.detach())
            reasons = pilot_stop_reasons(current, frozen)
            current["stop_reasons"] = reasons
            history.append(current)
            print(f"pilot step {step} D {current['distance']:.5f} cross {current['cross_spin_cosine']:.4f} rank {current['effective_rank']} reasons {reasons}", flush=True)
            if reasons:
                stopped = {"step": step, "reasons": reasons}
                break
    final = history[-1]
    return {"steps_completed": step, "triplets": len(triplets), "used_triplets": usable, "history": history, "stopped": stopped, "final": final}


def core50_report(model, device) -> dict:
    from eval_frozen_baseline import DEV_OBJECTS
    from select_smoothie import core50_protocol, encode_core50
    from smoothie.data.core50 import DEV_CATEGORIES, DEV_GALLERY_SESSION, DEV_QUERY_SESSIONS
    from smoothie.engine.benchmarks import evaluate_core50

    manifest = json.loads((ROOT / "outputs" / "frozen_baseline" / "core50_manifest.json").read_text())
    sessions = {row["session"] for row in manifest["frames"]}
    categories = {row["category"] for row in manifest["frames"]}
    if sessions != {DEV_GALLERY_SESSION, *DEV_QUERY_SESSIONS} or categories != set(DEV_CATEGORIES):
        raise RuntimeError(f"refusing a non-development CORe50 cache: sessions={sessions} categories={categories}")
    features = encode_core50(model, device)
    retrieval = evaluate_core50(core50_protocol(), features)
    frames = manifest["frames"]
    labels = []
    rows = []
    by_object: dict[str, list[np.ndarray]] = {}
    object_category = {}
    for row in frames:
        if row["frame"] not in features:
            raise RuntimeError(f"missing CORe50 feature {row['frame']}")
        vector = l2_normalize_rows(features[row["frame"]].reshape(1, -1))[0]
        if row["session"] == DEV_GALLERY_SESSION:
            labels.append(int(row["category"]))
            rows.append(vector)
            by_object.setdefault(row["object_id"], []).append(vector)
            object_category[row["object_id"]] = int(row["category"])
    classifier = LogisticRegression(C=1.0, max_iter=400)
    classifier.fit(np.stack(rows), np.asarray(labels))
    query_rows = []
    query_labels = []
    for row in frames:
        if row["session"] in DEV_QUERY_SESSIONS:
            query_rows.append(l2_normalize_rows(features[row["frame"]].reshape(1, -1))[0])
            query_labels.append(int(row["category"]))
    predicted = classifier.predict(np.stack(query_rows))
    query_labels = np.asarray(query_labels)
    per_category = {}
    for category in DEV_CATEGORIES:
        mask = query_labels == category
        per_category[str(category)] = float(np.mean(predicted[mask] == query_labels[mask]))
    centroids = {}
    for object_id, vectors in by_object.items():
        centroid = np.mean(np.stack(vectors), axis=0)
        centroids[object_id] = centroid / max(float(np.linalg.norm(centroid)), 1e-12)
    objects = list(centroids)
    within = []
    between = []
    for left in range(len(objects)):
        for right in range(left + 1, len(objects)):
            value = float(np.dot(centroids[objects[left]], centroids[objects[right]]))
            if object_category[objects[left]] == object_category[objects[right]]:
                within.append(value)
            else:
                between.append(value)
    return {
        "same_category_mAP": retrieval["same_category"]["mAP"],
        "same_category_recall_at_1": retrieval["same_category"]["recall_at_1"],
        "identity_auroc": retrieval["identity"]["identity_auroc"],
        "full_mAP": retrieval["full_gallery"]["mAP"],
        "full_recall_at_1": retrieval["full_gallery"]["recall_at_1"],
        "category_accuracy": float(np.mean(predicted == query_labels)),
        "category_accuracy_by_class": per_category,
        "object_within_category_cosine": float(np.mean(within)),
        "object_between_category_cosine": float(np.mean(between)),
        "object_category_gap": float(np.mean(within) - np.mean(between)),
        "n_objects": len(objects),
        "dev_objects": {str(category): list(objects_) for category, objects_ in DEV_OBJECTS.items()},
    }


def frozen_core50_reference() -> dict:
    saved = json.loads(FROZEN_CORE50.read_text())
    core = saved["core50_development"]["dinov2_vitb14"]
    return {
        "source": str(FROZEN_CORE50.relative_to(ROOT)),
        "same_category_mAP": core["same_category"]["mAP"],
        "same_category_recall_at_1": core["same_category"]["recall_at_1"],
        "identity_auroc": core["identity"]["identity_auroc"],
        "full_mAP": core["full_gallery"]["mAP"],
        "full_recall_at_1": core["full_gallery"]["recall_at_1"],
    }


def promising(final: dict, frozen_holdout: dict, core: dict, frozen_core: dict, category_reference: dict) -> tuple[bool, list[str]]:
    reasons = gate_failures(final, frozen_holdout)
    if core["same_category_mAP"] < frozen_core["same_category_mAP"] - CORE50_DROP:
        reasons.append("core50_mAP")
    if core["same_category_recall_at_1"] < frozen_core["same_category_recall_at_1"] - CORE50_DROP:
        reasons.append("core50_recall")
    if core["category_accuracy"] < category_reference["category_accuracy"] - CORE50_DROP:
        reasons.append("core50_category_accuracy")
    if core["object_category_gap"] < GAP_FLOOR * category_reference["object_category_gap"]:
        reasons.append("core50_category_gap")
    return not reasons, reasons


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    catalog = json.loads(CATALOG.read_text())
    types = product_types()
    split = choose_splits(catalog["spins"], types)
    cache: dict[str, torch.Tensor] = {}
    print("loading probe images", flush=True)
    update_packed = load_views(split["update"], 1, cache)
    holdout_packed = load_views(split["holdout"], HOLDOUT_TRIPLETS, cache)
    update_batch = batch_from_triplets(update_packed, cache)
    weights = positive_weights(update_batch["spin_ids"], update_batch["azimuths"], device)
    holdout_keys = sorted({key for triplet in holdout_packed["triplets"] for key in triplet["keys"]})
    model = SmoothIE().to(device)
    initial = clone_state(model)
    frozen_features = encode_map(model, cache, holdout_keys, device)
    frozen = measure(frozen_features, holdout_packed, types)
    print("frozen holdout", json.dumps(_plain(frozen)), flush=True)
    composition = negative_composition(update_batch, types)
    contrastive_rows = run_steps(model, update_batch, weights, holdout_keys, holdout_packed, cache, types, device, "contrastive")
    attach_failures(contrastive_rows, frozen)
    restore_state(model, initial)
    cosine_rows = run_steps(model, update_batch, weights, holdout_keys, holdout_packed, cache, types, device, "cosine")
    attach_failures(cosine_rows, frozen)
    justified = any(row["passes"] for row in contrastive_rows)
    report = {
        "stage": "A",
        "objective": "multi-positive temporal contrastive on L2-normalized CLS",
        "temperature": TAU,
        "positive_weights": {"5_degree": WEIGHT_5, "10_degree": WEIGHT_10},
        "optimizer": {"name": "AdamW", "lr": LR, "weight_decay": WEIGHT_DECAY},
        "architecture": "existing SmoothIE DINOv2, blocks 10-11 and final LayerNorm; projector frozen",
        "not_implemented": ["relational_distillation", "lora", "adapter", "trust_region"],
        "loss_definition": "per-anchor mean of weighted log-softmax over other views; same-spin 5 degree weight 1, 10 degree weight 0.25; other spins are the denominator only",
        "gates": {
            "distance_drop": DISTANCE_DROP,
            "cross_spin_slack": CROSS_SLACK,
            "rank_and_variance_floor": RANK_FLOOR,
            "within_type_drop": WITHIN_DROP,
            "category_gap_floor": GAP_FLOOR,
            "category_gap_applies_when_frozen_gap_above": GAP_MIN,
        },
        "split": split["info"],
        "update_spins": [spin["spin_id"] for spin in split["update"]],
        "holdout_spins": [spin["spin_id"] for spin in split["holdout"]],
        "holdout_types": {spin["spin_id"]: types[spin["spin_id"]] for spin in split["holdout"]},
        "negative_composition": composition,
        "frozen_holdout": frozen,
        "contrastive": contrastive_rows,
        "cosine_control": cosine_rows,
        "pilot_justified": justified,
    }
    if not justified:
        report["pilot_ran"] = False
        report["stage_b"] = "not_proposed"
        report["conclusion"] = "no AdamW step met the precommitted holdout gates"
    else:
        print("pilot justified, starting one epoch", flush=True)
        restore_state(model, initial)
        train_spins = [spin for spin in catalog["spins"] if spin["spin_id"] not in {item["spin_id"] for item in split["holdout"]}]
        pilot = run_pilot(model, train_spins, holdout_packed, holdout_keys, cache, types, frozen, device)
        print("encoding CORe50 development for frozen and pilot", flush=True)
        restore_features = clone_state(model)
        restore_state(model, initial)
        frozen_category = core50_report(model, device)
        restore_state(model, restore_features)
        pilot_category = core50_report(model, device)
        frozen_core = frozen_core50_reference()
        ok, reasons = promising(pilot["final"], frozen, pilot_category, frozen_core, frozen_category)
        torch.save(
            {"run": "stage-a-temporal-contrastive", "model": {key: value.detach().cpu() for key, value in model.state_dict().items()}, "config": {"tau": TAU, "lr": LR, "weight_decay": WEIGHT_DECAY}},
            OUT_DIR / "epoch_0001.pt",
        )
        report["pilot_ran"] = True
        report["pilot"] = pilot
        report["frozen_core50_published"] = frozen_core
        report["frozen_core50_reencoded"] = frozen_category
        report["pilot_core50"] = pilot_category
        report["pilot_promising"] = ok
        report["pilot_failures"] = reasons
        report["stage_b"] = "proposed_next" if ok else "not_proposed"
        report["conclusion"] = "pilot met the precommitted utility gates" if ok else "pilot did not meet the precommitted utility gates"
    (OUT_DIR / "stage_a.json").write_text(json.dumps(_plain(report), indent=2) + "\n")
    print(json.dumps(_plain({
        "pilot_justified": report["pilot_justified"],
        "pilot_ran": report["pilot_ran"],
        "stage_b": report["stage_b"],
        "conclusion": report["conclusion"],
        "contrastive_step8_failures": contrastive_rows[-1]["failures"],
        "cosine_step8_failures": cosine_rows[-1]["failures"],
    }), indent=2), flush=True)


if __name__ == "__main__":
    main()
