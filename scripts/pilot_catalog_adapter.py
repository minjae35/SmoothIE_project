"""One 500-step catalog-to-spin residual adapter pilot.

Fit catalog images are the only training queries. Holdout is scored after
the run and is not used to choose the step count, batch, learning rate, or
loss. Official ABO validation, CORe50, and DAVIS are not read.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smoothie.data.masked_center_split import family_key  # noqa: E402
from smoothie.engine.catalog_rank import (  # noqa: E402
    angle_pairs,
    best_view_cosine,
    catalog_ranking_loss,
    cross_object_cosine,
    masked_max_cosine,
)
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.models.residual_adapter import MAX_DELTA, RANK, ResidualAdapter  # noqa: E402

CACHE = ROOT / "outputs" / "smoothie_analysis" / "catalog_spin"
OUT = ROOT / "outputs" / "smoothie_analysis" / "catalog_adapter"
SELECTION = ROOT / "outputs" / "smoothie_train" / "selection.json"
RECORDS = ROOT / "outputs" / "abo_prep" / "spin_records.jsonl"
BASELINE = CACHE / "pilot_baseline.json"
STEPS = 500
SMOKE_STEPS = 5
BATCH = 64
SEED = 0
LR = 1e-3
WEIGHT_DECAY = 0.01


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def unit_rows(features: np.ndarray) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


def pack(values) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p25": float(np.quantile(array, 0.25)),
        "p75": float(np.quantile(array, 0.75)),
    }


def load_split():
    payload = np.load(CACHE / "pilot_features.npz", allow_pickle=False)
    manifest = [json.loads(line) for line in (CACHE / "pilot_manifest.jsonl").open()]
    image_ids = [str(item) for item in payload["query_image_id"].tolist()]
    if image_ids != [row["image_id"] for row in manifest]:
        raise RuntimeError("manifest and feature cache are not in the same order")
    query_spin = [str(item) for item in payload["query_spin_id"].tolist()]
    query_split = [str(item) for item in payload["query_split"].tolist()]
    if query_spin != [row["spin_id"] for row in manifest] or query_split != [row["split"] for row in manifest]:
        raise RuntimeError("query metadata does not match the manifest")
    gallery_spin = [str(item) for item in payload["gallery_spin_id"].tolist()]
    gallery_azimuth = [int(item) for item in payload["gallery_azimuth"].tolist()]
    gallery_split = [str(item) for item in payload["gallery_split"].tolist()]
    family = {row["spin_id"]: row["family"] for row in manifest}
    item = {row["spin_id"]: row["item_id"] for row in manifest}
    closed = {}
    with RECORDS.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            closed[row["spin_id"]] = bool(row.get("closed_index"))
    missing = set(gallery_spin) - set(closed)
    if missing:
        raise RuntimeError(f"{len(missing)} gallery spins have no closed flag")
    missing_family = {spin for spin in gallery_spin if spin not in family}
    if missing_family:
        family.update(families_for(missing_family))
        item.update(items_for(missing_family))
    data = {
        "query_cls": np.array(payload["query_cls"], dtype=np.float32, copy=True),
        "gallery_cls": np.array(payload["gallery_cls"], dtype=np.float32, copy=True),
        "query_spin": query_spin,
        "query_split": query_split,
        "query_family": [family[spin] for spin in query_spin],
        "query_item": [item[spin] for spin in query_spin],
        "gallery_spin": gallery_spin,
        "gallery_azimuth": gallery_azimuth,
        "gallery_split": gallery_split,
        "gallery_family": [family[spin] for spin in gallery_spin],
        "family": family,
        "item": item,
        "closed": closed,
    }
    payload.close()
    return data


def families_for(spin_ids: set[str]) -> dict[str, str]:
    found = {}
    for spin_id, record in listing_fields(spin_ids).items():
        record["spin_id"] = spin_id
        found[spin_id] = family_key(record)
    if set(found) != spin_ids:
        raise RuntimeError("a gallery spin has no listing family")
    return found


def items_for(spin_ids: set[str]) -> dict[str, str]:
    split = json.loads((ROOT / "outputs/abo_prep/split.json").read_text())
    found = {}
    for group in split["groups"]:
        for spin_id in group["spin_ids"]:
            if spin_id in spin_ids:
                found[spin_id] = group["listing_ids"][0]
    if set(found) != spin_ids:
        raise RuntimeError("a gallery spin has no item id")
    return found


def listing_fields(spin_ids: set[str]) -> dict[str, dict]:
    """Listing brand, model number, and product type for spins outside the manifest."""
    import gzip

    split = json.loads((ROOT / "outputs/abo_prep/split.json").read_text())
    wanted = {}
    for group in split["groups"]:
        for spin_id in group["spin_ids"]:
            if spin_id in spin_ids:
                wanted[group["listing_ids"][0]] = spin_id
    records = {spin_id: {"brands": set(), "numbers": set(), "types": set()} for spin_id in spin_ids}
    root = Path("/tmp/abo_meta/listings/metadata")
    for path in sorted(root.glob("*.json.gz")):
        with gzip.open(path, "rt") as handle:
            for line in handle:
                row = json.loads(line)
                spin_id = wanted.get(row.get("item_id"))
                if spin_id is None:
                    continue
                slot = records[spin_id]
                for key, name in (("brand", "brands"), ("model_number", "numbers"), ("product_type", "types")):
                    for entry in row.get(key) or []:
                        if isinstance(entry, dict) and entry.get("value"):
                            value = str(entry["value"]).strip()
                            slot[name].add(value.lower() if key == "brand" else value)
    return records


def retrieval(query: np.ndarray, gallery: np.ndarray, query_spin, gallery_spin, query_family, gallery_family) -> dict:
    query = unit_rows(query)
    gallery = unit_rows(gallery)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, spin_id in enumerate(gallery_spin):
        groups[spin_id].append(index)
    banks = {spin_id: gallery[indexes] for spin_id, indexes in groups.items()}
    margins = []
    average_precision = []
    hits = []
    for index, spin_id in enumerate(query_spin):
        family = query_family[index]
        vector = query[index]
        own = float((banks[spin_id] @ vector).max())
        scores = [(spin_id, own)]
        best_negative = -2.0
        for other, bank in banks.items():
            if other == spin_id or gallery_family[groups[other][0]] == family:
                continue
            score = float((bank @ vector).max())
            scores.append((other, score))
            best_negative = max(best_negative, score)
        margin = own - best_negative
        ahead = sum(score > own for _, score in scores)
        rank = ahead + 1
        margins.append(margin)
        average_precision.append(1.0 / rank)
        hits.append(rank == 1)
    margins = np.asarray(margins, dtype=np.float64)
    return {
        "queries": int(len(query_spin)),
        "gallery_views": int(len(gallery_spin)),
        "candidate_spins_per_query": int(len(scores)),
        "error_rate": float(np.mean(margins <= 0.0)),
        "mAP": float(np.mean(average_precision)),
        "recall_at_1": float(np.mean(hits)),
        "margin": pack(margins),
    }


def subset(data, split: str) -> dict:
    query_index = [index for index, name in enumerate(data["query_split"]) if name == split]
    gallery_index = [index for index, name in enumerate(data["gallery_split"]) if name == split]
    return {
        "query": data["query_cls"][query_index],
        "gallery": data["gallery_cls"][gallery_index],
        "query_spin": [data["query_spin"][index] for index in query_index],
        "query_family": [data["query_family"][index] for index in query_index],
        "query_item": [data["query_item"][index] for index in query_index],
        "gallery_spin": [data["gallery_spin"][index] for index in gallery_index],
        "gallery_azimuth": [data["gallery_azimuth"][index] for index in gallery_index],
        "gallery_family": [data["gallery_family"][index] for index in gallery_index],
    }


def geometry(gallery: np.ndarray, spins, azimuths, families, closed) -> dict:
    normalized = unit_rows(gallery)
    by_spin: dict[str, dict[int, np.ndarray]] = defaultdict(dict)
    order = []
    for vector, spin_id, azimuth in zip(normalized, spins, azimuths):
        by_spin[spin_id][int(azimuth)] = vector
        order.append(vector)
    distances = {}
    for name, steps in (("5", 1), ("20", 4), ("90", 18)):
        values = []
        for spin_id, frames in by_spin.items():
            for left, right in angle_pairs(frames, closed[spin_id], steps):
                values.append(1.0 - float(np.dot(frames[left], frames[right])))
        distances[name] = {"n": len(values), "mean": float(np.mean(values))}
    centroids = []
    for frames in by_spin.values():
        stacked = np.stack(list(frames.values()))
        centroid = stacked.mean(axis=0)
        centroids.append(centroid / max(float(np.linalg.norm(centroid)), 1e-12))
    stats = collapse_stats(np.stack(order).astype(np.float64))
    return {
        "spins": len(by_spin),
        "views": len(order),
        "d5": distances["5"],
        "d20": distances["20"],
        "d90": distances["90"],
        "normalized_effective_rank": stats["normalized_effective_rank"],
        "effective_rank": stats["effective_rank"],
        "mean_variance": stats["mean_variance"],
        "cross_object_cosine": cross_object_cosine(np.stack(centroids)),
        "families": len(set(families)),
    }


def apply_adapter(model: ResidualAdapter, features: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    outputs = []
    source = torch.from_numpy(np.asarray(features, dtype=np.float32))
    with torch.no_grad():
        for start in range(0, len(source), 4096):
            outputs.append(model(source[start : start + 4096].to(device)).cpu())
    return torch.cat(outputs).numpy()


def run_steps(model, tensors, steps: int, seed: int, desc: str, history: list | None) -> None:
    query, gallery, own_index, query_family, gallery_family = tensors
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(seed)
    model.train()
    bar = tqdm(range(steps), desc=desc, unit="step", dynamic_ncols=True, mininterval=0.5)
    for step in bar:
        choice = rng.choice(query.shape[0], size=BATCH, replace=False)
        chosen = torch.as_tensor(choice, device=query.device, dtype=torch.long)
        adapted_query = model(query[chosen])
        own = model(torch.stack([gallery.index_select(0, own_index[int(index)]) for index in choice]))
        adapted_gallery = model(gallery)
        allowed = gallery_family.unsqueeze(0) != query_family[chosen].unsqueeze(1)
        loss = catalog_ranking_loss(adapted_query, own, adapted_gallery, allowed)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            positive = best_view_cosine(adapted_query, own)
            negative = masked_max_cosine(adapted_query, adapted_gallery, allowed)
            residual = model.residual(F.normalize(query[chosen], dim=-1)).norm(dim=-1)
        row = {
            "step": step + 1,
            "loss": float(loss.detach()),
            "margin_mean": float((positive - negative).mean()),
            "positive_mean": float(positive.mean()),
            "negative_mean": float(negative.mean()),
            "residual_mean": float(residual.mean()),
            "residual_max": float(residual.max()),
        }
        if history is not None:
            history.append(row)
        bar.set_postfix(loss=f"{row['loss']:.4f}", margin=f"{row['margin_mean']:.4f}")
    optimizer.zero_grad(set_to_none=True)


def training_tensors(split_rows, device: torch.device):
    query = torch.from_numpy(split_rows["query"]).to(device)
    gallery = torch.from_numpy(split_rows["gallery"]).to(device)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, spin_id in enumerate(split_rows["gallery_spin"]):
        groups[spin_id].append(index)
    own_index = {}
    for spin_id, indexes in groups.items():
        if len(indexes) != 72:
            raise RuntimeError(f"{spin_id} has {len(indexes)} frames, expected 72")
        own_index[spin_id] = torch.tensor(indexes, device=device, dtype=torch.long)
    query_spins = split_rows["query_spin"]
    own_for_query = [own_index[spin_id] for spin_id in query_spins]
    families = sorted(set(split_rows["gallery_family"]))
    codes = {family: index for index, family in enumerate(families)}
    query_family = torch.tensor([codes[family] for family in split_rows["query_family"]], device=device)
    gallery_family = torch.tensor([codes[family] for family in split_rows["gallery_family"]], device=device)
    items = split_rows["query_item"]
    if any(split_rows["item"][spin_id] != item_id for spin_id, item_id in zip(query_spins, items)):
        raise RuntimeError("a query item does not match its spin")
    return query, gallery, own_for_query, query_family, gallery_family


def smoke(device: torch.device, tensors) -> dict:
    model = ResidualAdapter().to(device)
    probe = tensors[0][:8]
    with torch.no_grad():
        output = model(probe)
        base = F.normalize(probe, dim=-1)
    if not torch.allclose(output, base, atol=1e-6):
        raise RuntimeError("adapter is not identity before the smoke update")
    before = model.up.weight.detach().clone()
    run_steps(model, tensors, SMOKE_STEPS, seed=SEED + 1, desc="smoke", history=None)
    after = model.up.weight.detach()
    if torch.equal(before, after) or not torch.isfinite(after).all():
        raise RuntimeError("AdamW smoke did not produce a finite adapter update")
    with torch.no_grad():
        residual = model.residual(F.normalize(tensors[0][:64], dim=-1))
        if float(residual.norm(dim=-1).max()) > MAX_DELTA + 1e-5:
            raise RuntimeError("smoke residual exceeded the CLS cap")
        if not torch.isfinite(model(tensors[0][:64])).all():
            raise RuntimeError("smoke output is not finite")
    result = {"steps": SMOKE_STEPS, "up_changed": True, "residual_capped": True, "identity_at_init": True}
    del model
    torch.cuda.empty_cache()
    return result


def main() -> None:
    started = time.time()
    selection_mtime = SELECTION.stat().st_mtime
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        "method": "identity_residual_adapter",
        "backbone": "frozen DINOv2 CLS cache; backbone weights are not loaded or updated",
        "adapter": "768 -> 8 -> 768, up projection initialized at 0",
        "residual_cap_l2": MAX_DELTA,
        "rank": RANK,
        "trainable_parameters": 2 * 768 * RANK,
        "loss": "softplus(-(best own-spin view cosine - best other-family view cosine) / 0.1)",
        "positive": "one selected view, the maximum cosine among the 72 frames of the same item spin",
        "negative": "hardest frame from another family in the fit gallery",
        "same_family": "excluded from positives and negatives",
        "train_queries": "fit catalog images only",
        "holdout_used_for_training_or_selection": False,
        "optimizer": {"name": "AdamW", "lr": LR, "weight_decay": WEIGHT_DECAY},
        "steps": STEPS,
        "batch_images": BATCH,
        "seed": SEED,
        "smoke_steps": SMOKE_STEPS,
        "dtype": "float32",
        "feature_cache": str((CACHE / "pilot_features.npz").relative_to(ROOT)),
        "manifest": str((CACHE / "pilot_manifest.jsonl").relative_to(ROOT)),
        "official_datasets": False,
    }
    write_json(OUT / "protocol.json", protocol)

    data = load_split()
    fit = subset(data, "fit")
    hold = subset(data, "holdout")
    if len(fit["query_spin"]) != 735 or len(hold["query_spin"]) != 173:
        raise RuntimeError(f"expected 735 fit and 173 holdout queries, got {len(fit['query_spin'])} and {len(hold['query_spin'])}")
    if len(set(fit["query_spin"]) & set(hold["query_spin"])):
        raise RuntimeError("a spin is in both fit and holdout")
    saved = json.loads(BASELINE.read_text())["holdout"]["retrieval"]
    frozen_hold = retrieval(
        hold["query"], hold["gallery"], hold["query_spin"], hold["gallery_spin"], hold["query_family"], hold["gallery_family"]
    )
    if abs(frozen_hold["error_rate"] - saved["error_rate"]) > 1e-5:
        raise RuntimeError(f"frozen holdout error {frozen_hold['error_rate']} does not match the saved baseline {saved['error_rate']}")
    if abs(frozen_hold["margin"]["median"] - saved["margin"]["median"]) > 1e-5:
        raise RuntimeError("frozen holdout margin does not match the saved baseline")
    if abs(frozen_hold["recall_at_1"] - (1.0 - frozen_hold["error_rate"])) > 1e-8:
        raise RuntimeError("R@1 and error rate disagree")

    device = torch.device("cuda:0")
    tensors = training_tensors({**fit, "item": data["item"]}, device)
    smoke_result = smoke(device, tensors)
    model = ResidualAdapter().to(device)
    with torch.no_grad():
        fresh = model(tensors[0][:4])
        base = F.normalize(tensors[0][:4], dim=-1)
    if not torch.allclose(fresh, base, atol=1e-6):
        raise RuntimeError("pilot model is not identity after the smoke reset")
    history: list[dict] = []
    run_steps(model, tensors, STEPS, seed=SEED, desc="catalog-adapter", history=history)
    with (OUT / "history.jsonl").open("w") as handle:
        for row in history:
            handle.write(json.dumps(row) + "\n")
    torch.save({"adapter": model.state_dict(), "steps": STEPS, "rank": RANK, "max_delta": MAX_DELTA}, OUT / "checkpoint_00500.pt")

    learned_hold_gallery = apply_adapter(model, hold["gallery"], device)
    learned_hold_query = apply_adapter(model, hold["query"], device)
    learned_fit_gallery = apply_adapter(model, fit["gallery"], device)
    learned_hold = retrieval(
        learned_hold_query,
        learned_hold_gallery,
        hold["query_spin"],
        hold["gallery_spin"],
        hold["query_family"],
        hold["gallery_family"],
    )
    frozen_geometry = geometry(fit["gallery"], fit["gallery_spin"], fit["gallery_azimuth"], fit["gallery_family"], data["closed"])
    learned_geometry = geometry(learned_fit_gallery, fit["gallery_spin"], fit["gallery_azimuth"], fit["gallery_family"], data["closed"])
    retrieval_improved = (
        learned_hold["error_rate"] < frozen_hold["error_rate"]
        and learned_hold["mAP"] > frozen_hold["mAP"]
        and learned_hold["recall_at_1"] > frozen_hold["recall_at_1"]
        and learned_hold["margin"]["median"] > frozen_hold["margin"]["median"]
    )
    d5_improved = learned_geometry["d5"]["mean"] < frozen_geometry["d5"]["mean"]
    material = (
        frozen_hold["error_rate"] - learned_hold["error_rate"] >= 0.02
        and learned_geometry["d5"]["mean"] <= 0.98 * frozen_geometry["d5"]["mean"]
    )
    structure_ok = (
        learned_geometry["normalized_effective_rank"] >= 0.9 * frozen_geometry["normalized_effective_rank"]
        and learned_geometry["mean_variance"] >= 0.9 * frozen_geometry["mean_variance"]
        and learned_geometry["cross_object_cosine"] <= frozen_geometry["cross_object_cosine"] + 0.01
        and learned_geometry["d20"]["mean"] >= 0.9 * frozen_geometry["d20"]["mean"]
        and learned_geometry["d90"]["mean"] >= 0.9 * frozen_geometry["d90"]["mean"]
    )
    suggest = bool(retrieval_improved and d5_improved and material and structure_ok)
    if SELECTION.stat().st_mtime != selection_mtime:
        raise RuntimeError("selection.json was modified")
    comparison = {
        "smoke": smoke_result,
        "holdout_retrieval": {"frozen": frozen_hold, "learned": learned_hold},
        "fit_geometry": {"frozen": frozen_geometry, "learned": learned_geometry},
        "retrieval_improved": retrieval_improved,
        "d5_improved": d5_improved,
        "material_improvement": material,
        "structure_maintained": structure_ok,
        "suggest_official_eval": suggest,
        "elapsed_sec": time.time() - started,
        "final_residual_mean": history[-1]["residual_mean"],
        "final_loss": history[-1]["loss"],
    }
    write_json(OUT / "comparison.json", comparison)
    (OUT / "report.md").write_text(report(comparison))
    print(json.dumps({key: comparison[key] for key in ("retrieval_improved", "d5_improved", "material_improvement", "structure_maintained", "suggest_official_eval")}, indent=2))


def report(comparison: dict) -> str:
    frozen = comparison["holdout_retrieval"]["frozen"]
    learned = comparison["holdout_retrieval"]["learned"]
    before = comparison["fit_geometry"]["frozen"]
    after = comparison["fit_geometry"]["learned"]
    lines = [
        "# Catalog residual adapter pilot",
        "",
        "Fit 735 catalog images, 500 AdamW steps, holdout untouched until scoring.",
        "",
        "| | error | mAP | R@1 | margin median |",
        "|---|---:|---:|---:|---:|",
        f"| Frozen | {frozen['error_rate']:.4f} | {frozen['mAP']:.4f} | {frozen['recall_at_1']:.4f} | {frozen['margin']['median']:.4f} |",
        f"| Learned | {learned['error_rate']:.4f} | {learned['mAP']:.4f} | {learned['recall_at_1']:.4f} | {learned['margin']['median']:.4f} |",
        "",
        "| | D(5°) | D(20°) | D(90°) | rank | variance | cross-object |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Frozen | {before['d5']['mean']:.6f} | {before['d20']['mean']:.6f} | {before['d90']['mean']:.6f} | {before['normalized_effective_rank']:.6f} | {before['mean_variance']:.6g} | {before['cross_object_cosine']:.6f} |",
        f"| Learned | {after['d5']['mean']:.6f} | {after['d20']['mean']:.6f} | {after['d90']['mean']:.6f} | {after['normalized_effective_rank']:.6f} | {after['mean_variance']:.6g} | {after['cross_object_cosine']:.6f} |",
        "",
        f"Retrieval improved: {comparison['retrieval_improved']}. D(5°) improved: {comparison['d5_improved']}.",
        f"Material joint gain: {comparison['material_improvement']}. Structure maintained: {comparison['structure_maintained']}.",
        f"Suggest official evaluation: {comparison['suggest_official_eval']}.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
