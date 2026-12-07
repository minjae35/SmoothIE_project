"""Read-only audit of Constrained plus the fixed 5-view average.

Reproduces the reported aggregation gap on the existing 64-family holdout,
then scores a disjoint unused ABO Train holdout. No training and no writes
to checkpoints or selection.json.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pilot_constrained_whole import load_eval_images  # noqa: E402
from pilot_whole_partial import (  # noqa: E402
    DEVICE,
    OLD,
    SEED,
    SHIFTS,
    SPATIAL,
    SPLIT,
    build_models,
    load_manifest,
    load_records,
    score_method,
    shift_white,
    uniform_average,
    write_json,
)
from smoothie.engine.spatial_objective import family_mean_delta  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "constrained_whole"
PREVIOUS = ROOT / "outputs" / "smoothie_analysis" / "whole_partial"
CHECKPOINT = OUT / "checkpoint_step500.pt"
SELECTION = ROOT / "outputs" / "smoothie_train" / "selection.json"
GUARDED = (
    SELECTION,
    CHECKPOINT,
    PREVIOUS / "manifest.json",
    PREVIOUS / "whole_whole_step500.pt",
    PREVIOUS / "batches.json",
    OUT / "comparison.json",
    OUT / "combo_5view.json",
    OUT / "protocol.json",
    OUT / "history.jsonl",
    ROOT / "outputs" / "smoothie_analysis" / "catalog_adapter" / "checkpoint_00500.pt",
    ROOT / "outputs" / "smoothie_analysis" / "spatial_readout" / "checkpoint.pt",
)


def fingerprint(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    stat = path.stat()
    return {"sha256": digest.hexdigest(), "size": stat.st_size, "mtime": stat.st_mtime}


def guards() -> dict[str, dict]:
    return {str(path): fingerprint(path) for path in GUARDED}


def public(scored: dict) -> dict:
    keep = (
        "d5", "d5_p95", "d5_n", "d90", "d90_n", "rank", "variance", "map", "recall_at_1",
        "forwards_per_image", "d5_relative_reduction", "d90_ratio", "rank_fraction_of_frozen",
        "variance_fraction_of_frozen", "d5_family_delta", "d90_family_delta",
        "map_delta_vs_frozen", "recall_delta_vs_frozen",
    )
    return {key: scored[key] for key in keep if key in scored}


def shift_audit() -> dict:
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    image[4, 4] = (9, 8, 7)
    right = shift_white(image, 3, 0)
    left = shift_white(image, -3, 0)
    down = shift_white(image, 0, 3)
    up = shift_white(image, 0, -3)
    center = shift_white(image, 0, 0)
    checks = {
        "shifts": [list(pair) for pair in SHIFTS],
        "center_and_four_axis_shifts": SHIFTS == ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)),
        "step_pixels": 3,
        "fill_value": 255,
        "center_unchanged": bool(np.array_equal(center, image)),
        "content_moves_right_and_left_edge_is_white": bool(np.array_equal(right[4, 7], np.array([9, 8, 7])) and np.all(right[:, :3] == 255)),
        "content_moves_left_and_right_edge_is_white": bool(np.array_equal(left[4, 1], np.array([9, 8, 7])) and np.all(left[:, 5:] == 255)),
        "content_moves_down_and_top_edge_is_white": bool(np.array_equal(down[7, 4], np.array([9, 8, 7])) and np.all(down[:3] == 255)),
        "content_moves_up_and_bottom_edge_is_white": bool(np.array_equal(up[1, 4], np.array([9, 8, 7])) and np.all(up[5:] == 255)),
    }
    flags = (
        "center_and_four_axis_shifts",
        "center_unchanged",
        "content_moves_right_and_left_edge_is_white",
        "content_moves_left_and_right_edge_is_white",
        "content_moves_down_and_top_edge_is_white",
        "content_moves_up_and_bottom_edge_is_white",
    )
    checks["passed"] = all(checks[key] is True for key in flags) and checks["fill_value"] == 255 and checks["step_pixels"] == 3
    return checks


def chunk_identity() -> dict:
    images = [np.full((16, 16, 3), fill, dtype=np.uint8) for fill in (0, 40, 90, 140, 200)]

    def encode(batch: torch.Tensor) -> torch.Tensor:
        flat = batch.float().mean(dim=(2, 3))
        return flat.repeat(1, 256)

    full = uniform_average(encode, images)
    parts = [uniform_average(encode, images[:2]), uniform_average(encode, images[2:])]
    chunked = np.concatenate(parts, axis=0)
    return {"max_abs_diff": float(np.max(np.abs(full - chunked))), "matches": bool(np.allclose(full, chunked))}


def aggregates(left: np.ndarray, right: np.ndarray, labels: list[str]) -> dict:
    labels_array = np.asarray(labels)
    names = sorted(set(labels))
    counts = np.asarray([(labels_array == name).sum() for name in names], dtype=np.float64)
    left_mean = np.asarray([left[labels_array == name].mean() for name in names], dtype=np.float64)
    right_mean = np.asarray([right[labels_array == name].mean() for name in names], dtype=np.float64)
    delta = right_mean - left_mean
    pooled = float(right.mean() - left.mean())
    equal = float(delta.mean())
    weighted = float((delta * counts).sum() / counts.sum())
    count_centered = counts - counts.mean()
    delta_centered = delta - delta.mean()
    covariance = float((count_centered * delta_centered).mean())
    return {
        "rows": int(left.size),
        "families": len(names),
        "pooled_mean_difference": pooled,
        "equal_family_difference": equal,
        "count_weighted_family_difference": weighted,
        "pooled_matches_count_weighted": abs(pooled - weighted) <= 1e-10,
        "gap_equal_minus_pooled": equal - pooled,
        "count_min": int(counts.min()),
        "count_median": float(np.median(counts)),
        "count_max": int(counts.max()),
        "covariance_of_count_and_family_delta": covariance,
    }


def permutation() -> list[str]:
    spatial = json.loads(SPATIAL.read_text())
    old = json.loads(OLD.read_text())
    eligible = sorted({row["family"] for row in spatial["train_rows"]} - set(old["holdout_families"]) - {row["family"] for row in spatial["hold_rows"]})
    if len(eligible) != 1171:
        raise RuntimeError(f"expected 1171 eligible families, found {len(eligible)}")
    return [eligible[int(index)] for index in np.random.default_rng(SEED).permutation(len(eligible))]


def build_independent(order: list[str], trained: set[str], reported: set[str]) -> dict:
    spatial = json.loads(SPATIAL.read_text())
    records = load_records()
    spins_for = defaultdict(list)
    for spin_id, family in spatial["spin_family"].items():
        spins_for[family].append(spin_id)
    catalog_for = defaultdict(list)
    for row in spatial["train_rows"]:
        catalog_for[row["family"]].append(row)
    hold_spins = []
    catalog = []
    dropped_frames = 0
    for family in order[256:]:
        spins = [spin_id for spin_id in sorted(spins_for[family]) if spin_id in records]
        if not spins:
            raise RuntimeError(f"{family} has no train square")
        for spin_id in spins:
            hold_spins.append({"family": family, "spin_id": spin_id, "square": records[spin_id]["square"], "closed": bool(records[spin_id].get("closed_index"))})
        for row in catalog_for[family]:
            if row["spin_id"] in set(spins) and Path(row["path"]).exists():
                catalog.append({key: row[key] for key in ("family", "spin_id", "image_id", "path")})
            else:
                dropped_frames += 1
    families = {row["family"] for row in hold_spins}
    if families & reported or families & trained or families & set(order[64:256]):
        raise RuntimeError("the independent holdout overlaps the reported holdout or the fit pool")
    split = json.loads(SPLIT.read_text())
    official = {spin_id for group in split["groups"] if group["split"] in {"val", "test"} for spin_id in group["spin_ids"]}
    if {row["spin_id"] for row in hold_spins} & official:
        raise RuntimeError("an independent spin is in ABO validation or test")
    return {
        "hold_spins": hold_spins,
        "catalog": catalog,
        "families": sorted(families),
        "dropped_catalog_rows": dropped_frames,
        "fit_pool_excluded": sorted(set(order[64:256]) - trained),
    }


def encode_pair(model, images, queries, device):
    del device
    from smoothie.engine.parallel_encode import encode_cls_rows, encode_uniform_rows

    return (
        encode_cls_rows(model, images),
        encode_cls_rows(model, queries),
        encode_uniform_rows(model, images),
        encode_uniform_rows(model, queries),
    )


def score_all(frozen_images, frozen_queries, frozen5_images, frozen5_queries, learned_images, learned_queries, learned5_images, learned5_queries, bundle):
    _images, order, meta, closed, _queries, query_spins, query_families, gallery_spins, gallery_families = bundle
    args = (order, meta, closed, query_spins, query_families, gallery_spins, gallery_families)
    frozen_score, frozen_retrieval, frozen_geometry = score_method("frozen", frozen_images, frozen_queries, *args, None, None)
    frozen5_score, frozen5_retrieval, frozen5_geometry = score_method("uniform_5view", frozen5_images, frozen5_queries, *args, frozen_geometry, frozen_retrieval)
    learned_score, learned_retrieval, learned_geometry = score_method("constrained", learned_images, learned_queries, *args, frozen_geometry, frozen_retrieval)
    combo_score, combo_retrieval, combo_geometry = score_method("uniform_5view", learned5_images, learned5_queries, *args, frozen_geometry, frozen_retrieval)
    return {
        "scores": (frozen_score, frozen5_score, learned_score, combo_score),
        "retrieval": (frozen_retrieval, frozen5_retrieval, learned_retrieval, combo_retrieval),
        "geometry": (frozen_geometry, frozen5_geometry, learned_geometry, combo_geometry),
        "query_families": query_families,
    }


def paired_against_frozen5(scored) -> dict:
    frozen5_retrieval, combo_retrieval = scored["retrieval"][1], scored["retrieval"][3]
    frozen5_geometry, combo_geometry = scored["geometry"][1], scored["geometry"][3]
    families = scored["query_families"]
    return {
        "map": family_mean_delta(frozen5_retrieval[0], combo_retrieval[0], families, np.random.default_rng(SEED)),
        "recall_at_1": family_mean_delta(frozen5_retrieval[1], combo_retrieval[1], families, np.random.default_rng(SEED)),
        "d5": family_mean_delta(frozen5_geometry["_d5_values"], combo_geometry["_d5_values"], combo_geometry["_d5_labels"], np.random.default_rng(SEED)),
        "d90": family_mean_delta(frozen5_geometry["_d90_values"], combo_geometry["_d90_values"], combo_geometry["_d90_labels"], np.random.default_rng(SEED)),
    }


def main() -> None:
    before = guards()
    shift = shift_audit()
    chunks = chunk_identity()
    if not shift["passed"] or not chunks["matches"]:
        raise RuntimeError("the 5-view implementation failed its identity checks")
    published = json.loads((OUT / "combo_5view.json").read_text())
    manifest = load_manifest()
    order = permutation()
    if set(manifest["internal_holdout_families"]) != set(order[:64]):
        raise RuntimeError("the saved 64-family holdout is not the seed-0 prefix")
    trained = set(manifest["families"])
    independent = build_independent(order, trained, set(order[:64]))
    write_json(OUT / "independent_holdout_families.json", {"families": independent["families"], "source": "seed 0 permutation of 1171 eligible families, positions 256 onward", "excluded_fit_pool_not_trained": independent["fit_pool_excluded"]})

    device = torch.device(DEVICE)
    model, _classifier = build_models(len(manifest["class_names"]), device)
    init_lora = torch.load(PREVIOUS / "init_lora.pt", map_location="cpu", weights_only=True)
    for name, value in init_lora.items():
        if not torch.equal(model.lora_state()[name].cpu(), value.cpu()):
            raise RuntimeError("initialization does not match frozen DINOv2")
    model.eval()
    print("reproducing the reported 64-family scores", flush=True)
    reported_bundle = load_eval_images(manifest)
    reported_encoded = encode_pair(model, reported_bundle[0], reported_bundle[4], device)
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if int(state["step"]) != 500:
        raise RuntimeError("the checkpoint is not the constrained 500-step model")
    model.load_lora_state(state["lora"])
    model.eval()
    reported_learned = encode_pair(model, reported_bundle[0], reported_bundle[4], device)
    reported = score_all(*reported_encoded, *reported_learned, reported_bundle)
    for index, key in enumerate(("frozen", "frozen_5view", "constrained", "constrained_5view")):
        for metric in ("d5", "d5_p95", "d90", "rank", "variance", "map", "recall_at_1"):
            left = reported["scores"][index][metric]
            right = published[key][metric]
            if abs(left - right) > 1e-8:
                raise RuntimeError(f"reported {key} {metric} was not reproduced: {left} vs {right}")
    map_gap = aggregates(reported["retrieval"][1][0], reported["retrieval"][3][0], reported["query_families"])
    d5_gap = aggregates(reported["geometry"][1]["_d5_values"], reported["geometry"][3]["_d5_values"], reported["geometry"][3]["_d5_labels"])
    if abs(map_gap["pooled_mean_difference"] - (published["constrained_5view"]["map"] - published["frozen_5view"]["map"])) > 1e-8:
        raise RuntimeError("the mAP table difference was not reproduced")
    if abs(map_gap["equal_family_difference"] - published["retrieval_constrained_5view_minus_frozen_5view"]["map"]["point"]) > 1e-8:
        raise RuntimeError("the mAP paired point was not reproduced")
    if abs(d5_gap["equal_family_difference"] - published["smoothness_source"]["combination_minus_frozen_5view_d5_family_delta"]["point"]) > 1e-8:
        raise RuntimeError("the D(5°) paired point was not reproduced")
    reproduction = {"map_constrained_5view_minus_frozen_5view": map_gap, "d5_constrained_5view_minus_frozen_5view": d5_gap}
    write_json(OUT / "aggregation_reproduction.json", reproduction)
    print(json.dumps(reproduction, indent=2), flush=True)
    del reported, reported_encoded, reported_learned, reported_bundle

    print(f"independent families {len(independent['families'])}", flush=True)
    fresh = {"hold_spins": independent["hold_spins"], "catalog": independent["catalog"]}
    # Reload frozen weights before the second encode. The checkpoint remains the learned model.
    model.load_lora_state(init_lora)
    model.eval()
    independent_bundle = load_eval_images(fresh)
    print(f"independent frames {len(independent_bundle[0])} queries {len(independent_bundle[4])}", flush=True)
    independent_frozen = encode_pair(model, independent_bundle[0], independent_bundle[4], device)
    model.load_lora_state(state["lora"])
    model.eval()
    independent_learned = encode_pair(model, independent_bundle[0], independent_bundle[4], device)
    del model
    torch.cuda.empty_cache()
    held = score_all(*independent_frozen, *independent_learned, independent_bundle)
    versus = paired_against_frozen5(held)
    frozen_score, frozen5_score, learned_score, combo_score = held["scores"]
    checks = {
        "d5_at_least_5_percent_lower_than_frozen": combo_score["d5_relative_reduction"] >= 0.05,
        "d90_within_90_to_110_of_frozen": 0.90 <= combo_score["d90_ratio"] <= 1.10,
        "rank_at_least_90_of_frozen": combo_score["rank_fraction_of_frozen"] >= 0.90,
        "variance_at_least_90_of_frozen": combo_score["variance_fraction_of_frozen"] >= 0.90,
        "map_above_frozen_5view_ci_lower_above_zero": bool(versus["map"]["entirely_positive"]),
    }
    query_counts = Counter(held["query_families"])
    frame_families = {row["family"] for row in independent_bundle[2].values() for row in row.values()}
    report = {
        "training": False,
        "official_eval": False,
        "implementation": {
            "shifts": shift,
            "chunking_matches_full_average": chunks,
            "feature_normalization": "ImageNet normalization inside DINOv2; each CLS is L2-normalized; the 5-view vector is the L2-normalized uniform mean of the five unit CLS vectors",
            "same_scorer": True,
            "query_and_gallery_both_receive_the_same_transform": True,
            "query_crop": "catalog fit_white_canvas then bicubic 224",
            "gallery_crop": "stored official square crop, ROI azimuths excluded",
            "distance": "1 - cosine",
            "retrieval": "positive is the max cosine to the query's own spin; negatives are other families; AP is 1 / (number ranked ahead + 1)",
        },
        "split": {
            "eligible_families": 1171,
            "reported_holdout_families": 64,
            "fit_families": 192,
            "trained_families": len(trained),
            "independent_families": len(independent["families"]),
            "independent_source": "seed-0 permutation positions 256 onward",
            "reported_holdout_reused_as_independent": False,
            "overlap_trained": 0,
            "overlap_reported_holdout": 0,
            "fit_assigned_but_not_trained_excluded": len(independent["fit_pool_excluded"]),
            "dropped_catalog_rows": independent["dropped_catalog_rows"],
            "independent_spins": len(independent["hold_spins"]),
            "independent_frames": len(independent_bundle[0]),
            "independent_queries": len(independent_bundle[4]),
            "queries_per_family_min": int(min(query_counts.values())),
            "queries_per_family_max": int(max(query_counts.values())),
            "frame_families_without_a_query": sorted(frame_families - set(query_counts)),
        },
        "reported_64_reproduction": reproduction,
        "independent": {
            "frozen": public(frozen_score),
            "frozen_5view": public(frozen5_score),
            "constrained": public(learned_score),
            "constrained_5view": public(combo_score),
            "constrained_5view_minus_frozen_5view": versus,
            "checks": checks,
            "checks_passed": all(checks.values()),
        },
        "open_official_eval": False,
    }
    write_json(OUT / "independent_holdout.json", report)
    after = guards()
    if after != before:
        raise RuntimeError("selection.json or an existing checkpoint changed")
    print(json.dumps({"checks": checks, "map": versus["map"], "d5": versus["d5"], "recall": versus["recall_at_1"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
