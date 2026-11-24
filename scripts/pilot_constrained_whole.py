"""Whole+whole spin classification plus one 5° distance hinge.

The hinge is active only when a real 5° pair is farther than 95% of its
frozen distance. The loss weight is the initial LoRA gradient-scale ratio
on ABO fit. It is not searched, and a failed run is not retrained.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pilot_whole_partial import (  # noqa: E402
    BATCH,
    CLIP,
    CLASSIFIER_LR,
    DEVICE,
    LORA_LR,
    SELECTION,
    WEIGHT_DECAY,
    ViewCache,
    build_models,
    catalog_canvas,
    encode_numpy,
    frame_path,
    geometry,
    load_manifest,
    official_crop,
    pack_vectors,
    pair_cross_entropy,
    retrieval,
    score_method,
    shift_white,
    spin_logits,
    to_tensor,
    uniform_average,
    write_json,
)
from smoothie.data.abo import ROI_AZIMUTHS  # noqa: E402
from smoothie.engine.spatial_objective import family_mean_delta  # noqa: E402
from smoothie.models.frozen import FrozenEncoder  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "constrained_whole"
PREVIOUS = ROOT / "outputs" / "smoothie_analysis" / "whole_partial"
TARGET = 0.95
SCALE_BATCHES = 8
CLEAR_D5_INCREASE = 1.10
GUARDED = (
    SELECTION,
    ROOT / "outputs" / "smoothie_analysis" / "catalog_adapter" / "checkpoint_00500.pt",
    ROOT / "outputs" / "smoothie_analysis" / "spatial_readout" / "checkpoint.pt",
    PREVIOUS / "whole_whole_step500.pt",
    PREVIOUS / "whole_whole_step250.pt",
    PREVIOUS / "batches.json",
)


def five_degree_hinge(left: torch.Tensor, right: torch.Tensor, frozen_distance: torch.Tensor) -> torch.Tensor:
    """One-sided penalty above 95% of the frozen 5° distance. Closer pairs are free."""
    if left.shape[0] == 0:
        return left.new_zeros(())
    learned = 1.0 - (left * right).sum(dim=-1)
    return torch.relu(learned - TARGET * frozen_distance).mean()


def guard_mtimes() -> dict[str, float]:
    return {str(path): path.stat().st_mtime for path in GUARDED}


def assert_guards(before: dict[str, float]) -> None:
    if guard_mtimes() != before:
        raise RuntimeError("selection.json or an existing checkpoint changed")


def flat_grad(parameters) -> torch.Tensor:
    pieces = [parameter.grad.detach().reshape(-1) for parameter in parameters if parameter.grad is not None]
    if not pieces:
        raise RuntimeError("a measured term produced no LoRA gradient")
    return torch.cat(pieces)


def batch_views(cache: ViewCache, batch: list[dict], device: torch.device):
    left = [cache.get(row["spin_id"], row["views"][0], "w") for row in batch]
    right = [cache.get(row["spin_id"], row["views"][1], "w") for row in batch]
    images = torch.stack(left + right)
    labels = torch.tensor([row["class_index"] for row in batch], device=device)
    small = [index for index, row in enumerate(batch) if row["small"]]
    return images, labels, small


def terms(model, classifier, images, labels, small, frozen_distance, device):
    features = F.normalize(model.encode_cls(normalize_uint8(images, device)), dim=-1)
    logits = spin_logits(classifier, features)
    classification = pair_cross_entropy(logits[:BATCH], logits[BATCH:], labels)
    if small:
        left = features[small]
        right = features[[BATCH + index for index in small]]
        hinge = five_degree_hinge(left, right, frozen_distance)
        learned = 1.0 - (left * right).sum(dim=-1)
    else:
        hinge = features.new_zeros(())
        learned = features.new_zeros((0,))
    return classification, hinge, learned


def cached_frozen_distances(model, batches, cache, device) -> list[torch.Tensor]:
    needed = {}
    for batch in batches:
        for row in batch:
            if not row["small"]:
                continue
            needed.setdefault(row["spin_id"], set()).update(int(azimuth) for azimuth in row["views"])
    vectors = {}
    model.eval()
    with torch.no_grad():
        for spin_id, azimuths in tqdm(needed.items(), desc="frozen 5°", unit="spin"):
            ordered = sorted(azimuths)
            images = torch.stack([cache.get(spin_id, azimuth, "w") for azimuth in ordered])
            encoded = F.normalize(model.encode_cls(normalize_uint8(images, device)), dim=-1)
            for azimuth, vector in zip(ordered, encoded):
                vectors[(spin_id, azimuth)] = vector
    distances = []
    for batch in batches:
        small = [row for row in batch if row["small"]]
        if not small:
            distances.append(torch.zeros(0, device=device))
            continue
        values = []
        for row in small:
            left = vectors[(row["spin_id"], int(row["views"][0]))]
            right = vectors[(row["spin_id"], int(row["views"][1]))]
            values.append(1.0 - torch.dot(left, right))
        distances.append(torch.stack(values).detach())
    model.train()
    return distances


def measure_weight(model, classifier, batches, distances, cache, device) -> dict:
    lora = model.trainable_parameters()
    ce_norms = []
    hinge_norms = []
    cosines = []
    model.train()
    for batch, frozen_distance in zip(batches[:SCALE_BATCHES], distances[:SCALE_BATCHES]):
        images, labels, small = batch_views(cache, batch, device)
        classification, _hinge, _learned = terms(model, classifier, images, labels, small, frozen_distance, device)
        model.zero_grad(set_to_none=True)
        classification.backward()
        ce_grad = flat_grad(lora)
        model.zero_grad(set_to_none=True)
        _classification, hinge, _learned = terms(model, classifier, images, labels, small, frozen_distance, device)
        hinge.backward()
        hinge_grad = flat_grad(lora)
        model.zero_grad(set_to_none=True)
        ce_norms.append(float(torch.linalg.vector_norm(ce_grad)))
        hinge_norms.append(float(torch.linalg.vector_norm(hinge_grad)))
        cosines.append(float(torch.dot(ce_grad, hinge_grad) / (torch.linalg.vector_norm(ce_grad) * torch.linalg.vector_norm(hinge_grad))))
    ce_mean = float(np.mean(ce_norms))
    hinge_mean = float(np.mean(hinge_norms))
    if hinge_mean <= 0:
        raise RuntimeError("the hinge gradient is zero at initialization, so no scale can be fixed")
    weight = ce_mean / hinge_mean
    return {
        "scale_batches": SCALE_BATCHES,
        "ce_grad_norm_mean": ce_mean,
        "hinge_grad_norm_mean": hinge_mean,
        "loss_weight": weight,
        "gradient_cosine_mean": float(np.mean(cosines)),
        "gradient_cosine_per_batch": cosines,
        "rule": "loss weight = mean LoRA gradient norm of cross-entropy / mean LoRA gradient norm of the hinge, measured once on the first 8 fit batches",
    }


def clear_deterioration(frozen_d5: float, learned_d5: float, frozen_d90: float, learned_d90: float) -> dict:
    ratio = learned_d90 / frozen_d90
    d5_worse = learned_d5 > frozen_d5 * CLEAR_D5_INCREASE
    d90_outside = ratio < 0.90 or ratio > 1.10
    return {
        "d5_more_than_10_percent_worse": d5_worse,
        "d90_outside_band": d90_outside,
        "d90_ratio": ratio,
        "stop": bool(d5_worse or d90_outside),
    }


def load_eval_images(manifest: dict):
    meta = {}
    closed = {}
    images = []
    order = []
    for row in manifest["hold_spins"]:
        closed[row["spin_id"]] = bool(row["closed"])
        meta[row["spin_id"]] = {}
        for azimuth in range(72):
            if azimuth in ROI_AZIMUTHS or not frame_path(row["spin_id"], azimuth).exists():
                continue
            images.append(official_crop(row["spin_id"], azimuth, row["square"]))
            order.append((row["spin_id"], azimuth))
            meta[row["spin_id"]][azimuth] = {"family": row["family"]}
    queries = []
    query_spins = []
    query_families = []
    for row in manifest["catalog"]:
        if row["spin_id"] not in meta or not Path(row["path"]).exists():
            continue
        queries.append(catalog_canvas(row["path"]))
        query_spins.append(row["spin_id"])
        query_families.append(row["family"])
    gallery_spins = [spin_id for spin_id, _azimuth in order]
    gallery_families = [meta[spin_id][azimuth]["family"] for spin_id, azimuth in order]
    return images, order, meta, closed, queries, query_spins, query_families, gallery_spins, gallery_families


def encode_model(model, images, device):
    def encode(batch):
        return model.encode_cls(normalize_uint8(batch, device))

    was = model.training
    model.eval()
    with torch.no_grad():
        matrix = encode_numpy(encode, images)
    if was:
        model.train()
    return matrix


def public(scored: dict) -> dict:
    return {key: value for key, value in scored.items() if not key.startswith("_")}


def go_decision(scored: dict) -> dict:
    recall = scored["recall_delta_vs_frozen"]
    checks = {
        "d5_at_least_5_percent_lower": scored["d5_relative_reduction"] >= 0.05,
        "d90_within_90_to_110": 0.90 <= scored["d90_ratio"] <= 1.10,
        "rank_at_least_90": scored["rank_fraction_of_frozen"] >= 0.90,
        "variance_at_least_90": scored["variance_fraction_of_frozen"] >= 0.90,
        "map_ci_lower_above_zero": bool(scored["map_delta_vs_frozen"]["entirely_positive"]),
        "recall_not_worse": recall["point"] >= 0.0 and not recall["entirely_negative"],
    }
    return {"checks": checks, "passed": all(checks.values())}


def main() -> None:
    before = guard_mtimes()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    batches = json.loads((PREVIOUS / "batches.json").read_text())["batches"]
    if len(batches) != 500 or len(manifest["class_names"]) != 162:
        raise RuntimeError("the saved whole+whole batches are not the 500-update fit run")
    device = torch.device(DEVICE)
    model, classifier = build_models(len(manifest["class_names"]), device)
    init_lora = torch.load(PREVIOUS / "init_lora.pt", map_location="cpu", weights_only=True)
    current = model.lora_state()
    for name, value in init_lora.items():
        if not torch.equal(current[name].cpu(), value.cpu()):
            raise RuntimeError("initialization does not match the previous whole+whole run")
    cache = ViewCache()
    lora = model.trainable_parameters()
    probe = cache.get(batches[0][0]["spin_id"], batches[0][0]["views"][0], "w").unsqueeze(0)
    with torch.no_grad():
        student = F.normalize(model.encode_cls(normalize_uint8(probe, device)), dim=-1)
        frozen_probe = F.normalize(FrozenEncoder("dinov2_vitb14", str(device)).encode(probe), dim=-1).to(device)
    match = float((student * frozen_probe).sum())
    del frozen_probe
    torch.cuda.empty_cache()
    if match < 0.999:
        raise RuntimeError("LoRA does not match frozen DINOv2 at initialization")
    distances = cached_frozen_distances(model, batches, cache, device)
    scale = measure_weight(model, classifier, batches, distances, cache, device)
    protocol = {
        "architecture": "DINOv2 ViT-B/14, rank-4 LoRA on Q and V of the last block, temporary spin classifier",
        "classification": "equal-weight cross-entropy on the two whole views",
        "hinge": "mean relu(learned 5° cosine distance - 0.95 * frozen 5° cosine distance), only on measured small pairs",
        "target_fraction_of_frozen": TARGET,
        "early_stop": "stop at step 250 if holdout D(5°) is more than 10% above Frozen or D(90°) leaves 90–110% of Frozen",
        "no_retune": True,
        "official_eval_before_internal_go": False,
        "init_cosine_with_frozen": match,
        **scale,
    }
    write_json(OUT / "protocol.json", protocol)
    print(json.dumps({"loss_weight": scale["loss_weight"], "gradient_cosine": scale["gradient_cosine_mean"]}, indent=2), flush=True)

    print("loading holdout", flush=True)
    images, order, meta, closed, queries, query_spins, query_families, gallery_spins, gallery_families = load_eval_images(manifest)
    frozen_matrix = encode_model(model, images, device)
    frozen_query = encode_model(model, queries, device)
    model.eval()
    with torch.no_grad():
        uniform_matrix = uniform_average(lambda batch: model.encode_cls(normalize_uint8(batch, device)), images)
        uniform_query = uniform_average(lambda batch: model.encode_cls(normalize_uint8(batch, device)), queries)
    frozen_score, frozen_retrieval, frozen_geometry = score_method(
        "frozen", frozen_matrix, frozen_query, order, meta, closed, query_spins, query_families, gallery_spins, gallery_families, None, None
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": lora, "lr": LORA_LR, "weight_decay": WEIGHT_DECAY},
            {"params": [classifier], "lr": CLASSIFIER_LR, "weight_decay": WEIGHT_DECAY},
        ]
    )
    weight = scale["loss_weight"]
    history = []
    stopped_at = None
    model.train()
    for step, batch in enumerate(tqdm(batches, desc="constrained", unit="update"), start=1):
        images_batch, labels, small = batch_views(cache, batch, device)
        classification, hinge, learned = terms(model, classifier, images_batch, labels, small, distances[step - 1], device)
        loss = classification + weight * hinge
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora + [classifier], CLIP)
        optimizer.step()
        row = {
            "step": step,
            "loss": float(loss.detach()),
            "classification": float(classification.detach()),
            "hinge": float(hinge.detach()),
            "learned_d5": float(learned.detach().mean()) if learned.numel() else None,
            "target_d5": float((TARGET * distances[step - 1]).mean()) if distances[step - 1].numel() else None,
        }
        history.append(row)
        if not np.isfinite(row["loss"]):
            raise RuntimeError(f"loss is not finite at step {step}")
        if step == 250:
            torch.save({"lora": model.lora_state(), "step": 250, "loss_weight": weight}, OUT / "checkpoint_step250.pt")
            snap_images, snap_labels, snap_small = batch_views(cache, batch, device)
            snap_ce, snap_hinge, _snap_learned = terms(model, classifier, snap_images, snap_labels, snap_small, distances[step - 1], device)
            model.zero_grad(set_to_none=True)
            snap_ce.backward()
            snap_ce_grad = flat_grad(lora)
            model.zero_grad(set_to_none=True)
            _snap_ce, snap_hinge, _snap_learned = terms(model, classifier, snap_images, snap_labels, snap_small, distances[step - 1], device)
            snap_hinge.backward()
            snap_hinge_grad = flat_grad(lora)
            model.zero_grad(set_to_none=True)
            denom = torch.linalg.vector_norm(snap_ce_grad) * torch.linalg.vector_norm(snap_hinge_grad)
            conflict = None if float(denom) == 0.0 else float(torch.dot(snap_ce_grad, snap_hinge_grad) / denom)
            mid = encode_model(model, images, device)
            mid_geo = geometry(pack_vectors(mid, order, meta), meta, closed)
            decision = clear_deterioration(frozen_geometry["d5"], mid_geo["d5"], frozen_geometry["d90"], mid_geo["d90"])
            decision["gradient_cosine"] = conflict
            write_json(OUT / "step250_geometry.json", {"d5": mid_geo["d5"], "d5_p95": mid_geo["d5_p95"], "d90": mid_geo["d90"], "frozen_d5": frozen_geometry["d5"], "frozen_d90": frozen_geometry["d90"], **decision})
            print(json.dumps({"step": 250, "d5": mid_geo["d5"], "stop": decision["stop"]}, indent=2), flush=True)
            if decision["stop"]:
                stopped_at = 250
                final_matrix = mid
                final_query = encode_model(model, queries, device)
                break
    if stopped_at is None:
        torch.save({"lora": model.lora_state(), "step": 500, "loss_weight": weight}, OUT / "checkpoint_step500.pt")
        stopped_at = 500
    with (OUT / "history.jsonl").open("w") as handle:
        for row in history:
            handle.write(json.dumps(row) + "\n")
    final_step = stopped_at
    if final_step == 500:
        final_matrix = encode_model(model, images, device)
        final_query = encode_model(model, queries, device)
    del model, classifier
    torch.cuda.empty_cache()
    final_score, _final_retrieval, _final_geo = score_method(
        "constrained", final_matrix, final_query, order, meta, closed, query_spins, query_families, gallery_spins, gallery_families, frozen_geometry, frozen_retrieval
    )
    uniform_score, _uniform_retrieval, _uniform_geo = score_method(
        "uniform_5view", uniform_matrix, uniform_query, order, meta, closed, query_spins, query_families, gallery_spins, gallery_families, frozen_geometry, frozen_retrieval
    )
    previous_model, _previous_classifier = build_models(len(manifest["class_names"]), device)
    previous_state = torch.load(PREVIOUS / "whole_whole_step500.pt", map_location="cpu", weights_only=False)
    previous_model.load_lora_state(previous_state["lora"])
    previous_matrix = encode_model(previous_model, images, device)
    previous_query = encode_model(previous_model, queries, device)
    del previous_model
    previous_score, _previous_retrieval, _previous_geo = score_method(
        "whole_whole", previous_matrix, previous_query, order, meta, closed, query_spins, query_families, gallery_spins, gallery_families, frozen_geometry, frozen_retrieval
    )
    decision = go_decision(final_score)
    report = {
        "training": True,
        "official_eval": False,
        "checkpoint_step": final_step,
        "early_stopped": final_step == 250,
        "loss_weight": weight,
        "initial_gradient_cosine": scale["gradient_cosine_mean"],
        "holdout_families": len({row["family"] for row in manifest["hold_spins"]}),
        "holdout_frames": len(images),
        "catalog_queries": len(queries),
        "frozen": public(frozen_score),
        "whole_whole_step500": public(previous_score),
        "constrained": public(final_score),
        "uniform_5view": public(uniform_score),
        "go": decision,
        "open_official_eval": False,
    }
    write_json(OUT / "comparison.json", report)
    assert_guards(before)
    print(json.dumps({"step": final_step, "go": decision, "d5_reduction": final_score["d5_relative_reduction"], "map": final_score["map_delta_vs_frozen"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
