"""No-training check: constrained step-500 CLS with the fixed 5-view average.

Reads the existing checkpoint. Does not train, and does not write selection.json
or any checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pilot_constrained_whole import load_eval_images  # noqa: E402
from pilot_whole_partial import (  # noqa: E402
    DEVICE,
    SEED,
    SHIFTS,
    build_models,
    load_manifest,
    score_method,
    write_json,
)
from smoothie.engine.parallel_encode import encode_cls_rows, encode_uniform_rows  # noqa: E402
from smoothie.engine.spatial_objective import family_mean_delta  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "constrained_whole"
PREVIOUS = ROOT / "outputs" / "smoothie_analysis" / "whole_partial"
CHECKPOINT = OUT / "checkpoint_step500.pt"
SELECTION = ROOT / "outputs" / "smoothie_train" / "selection.json"
GUARDED = (
    SELECTION,
    CHECKPOINT,
    PREVIOUS / "whole_whole_step500.pt",
    PREVIOUS / "batches.json",
    OUT / "comparison.json",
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
    return {key: value for key, value in scored.items() if not key.startswith("_")}


def main() -> None:
    if SHIFTS != ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)):
        raise RuntimeError("the 5-view offsets are not the shift-probe shifts")
    before = guards()
    manifest = load_manifest()
    images, order, meta, closed, queries, query_spins, query_families, gallery_spins, gallery_families = load_eval_images(manifest)
    families = len({row["family"] for row in manifest["hold_spins"]})
    if families != 64 or len(images) == 0 or len(queries) == 0:
        raise RuntimeError("the internal holdout did not load")
    device = torch.device(DEVICE)
    model, _classifier = build_models(len(manifest["class_names"]), device)
    init_lora = torch.load(PREVIOUS / "init_lora.pt", map_location="cpu", weights_only=True)
    current = model.lora_state()
    for name, value in init_lora.items():
        if not torch.equal(current[name].cpu(), value.cpu()):
            raise RuntimeError("initialization does not match the frozen-matched LoRA")
    model.eval()
    frozen_matrix = encode_cls_rows(model, images)
    frozen_query = encode_cls_rows(model, queries)
    frozen5_matrix = encode_uniform_rows(model, images)
    frozen5_query = encode_uniform_rows(model, queries)
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if int(state["step"]) != 500:
        raise RuntimeError("the checkpoint is not the constrained 500-step model")
    model.load_lora_state(state["lora"])
    model.eval()
    constrained_matrix = encode_cls_rows(model, images)
    constrained_query = encode_cls_rows(model, queries)
    combo_matrix = encode_uniform_rows(model, images)
    combo_query = encode_uniform_rows(model, queries)
    del model
    torch.cuda.empty_cache()

    args = (order, meta, closed, query_spins, query_families, gallery_spins, gallery_families)
    frozen_score, frozen_retrieval, frozen_geometry = score_method("frozen", frozen_matrix, frozen_query, *args, None, None)
    frozen5_score, frozen5_retrieval, frozen5_geometry = score_method("uniform_5view", frozen5_matrix, frozen5_query, *args, frozen_geometry, frozen_retrieval)
    constrained_score, constrained_retrieval, constrained_geometry = score_method("constrained", constrained_matrix, constrained_query, *args, frozen_geometry, frozen_retrieval)
    combo_score, combo_retrieval, combo_geometry = score_method("uniform_5view", combo_matrix, combo_query, *args, frozen_geometry, frozen_retrieval)

    published = json.loads((OUT / "comparison.json").read_text())
    for key, scored, published_key in (
        ("frozen", frozen_score, "frozen"),
        ("frozen_5view", frozen5_score, "uniform_5view"),
        ("constrained", constrained_score, "constrained"),
    ):
        for metric in ("d5", "d5_p95", "d90", "rank", "variance", "map", "recall_at_1"):
            left = scored[metric]
            right = published[published_key][metric]
            if abs(left - right) > 1e-8:
                raise RuntimeError(f"{key} {metric} changed from the saved comparison: {left} vs {right}")

    map_vs_frozen5 = family_mean_delta(frozen5_retrieval[0], combo_retrieval[0], query_families, np.random.default_rng(SEED))
    recall_vs_frozen5 = family_mean_delta(frozen5_retrieval[1], combo_retrieval[1], query_families, np.random.default_rng(SEED))
    d5_vs_frozen = family_mean_delta(frozen_geometry["_d5_values"], combo_geometry["_d5_values"], combo_geometry["_d5_labels"], np.random.default_rng(SEED))
    d5_vs_frozen5 = family_mean_delta(frozen5_geometry["_d5_values"], combo_geometry["_d5_values"], combo_geometry["_d5_labels"], np.random.default_rng(SEED))
    d5_average_vs_frozen = family_mean_delta(frozen_geometry["_d5_values"], frozen5_geometry["_d5_values"], frozen5_geometry["_d5_labels"], np.random.default_rng(SEED))
    d5_training_vs_frozen = family_mean_delta(frozen_geometry["_d5_values"], constrained_geometry["_d5_values"], constrained_geometry["_d5_labels"], np.random.default_rng(SEED))
    d90_vs_frozen5 = family_mean_delta(frozen5_geometry["_d90_values"], combo_geometry["_d90_values"], combo_geometry["_d90_labels"], np.random.default_rng(SEED))

    checks = {
        "d5_at_least_5_percent_lower_than_frozen": combo_score["d5_relative_reduction"] >= 0.05,
        "d90_within_90_to_110_of_frozen": 0.90 <= combo_score["d90_ratio"] <= 1.10,
        "rank_at_least_90_of_frozen": combo_score["rank_fraction_of_frozen"] >= 0.90,
        "variance_at_least_90_of_frozen": combo_score["variance_fraction_of_frozen"] >= 0.90,
        "map_above_frozen_5view_ci_lower_above_zero": bool(map_vs_frozen5["entirely_positive"]),
    }
    report = {
        "training": False,
        "official_eval": False,
        "checkpoint": "outputs/smoothie_analysis/constrained_whole/checkpoint_step500.pt",
        "checkpoint_step": 500,
        "shifts": [list(pair) for pair in SHIFTS],
        "fill": 255,
        "average": "uniform mean of five unit CLS, then L2-normalized",
        "holdout_families": families,
        "holdout_frames": len(images),
        "catalog_queries": len(queries),
        "frozen": public(frozen_score),
        "frozen_5view": public(frozen5_score),
        "constrained": public(constrained_score),
        "constrained_5view": public(combo_score),
        "retrieval_constrained_5view_minus_frozen_5view": {
            "map": map_vs_frozen5,
            "recall_at_1": recall_vs_frozen5,
        },
        "smoothness_source": {
            "training_alone_d5_relative_reduction": constrained_score["d5_relative_reduction"],
            "training_alone_d5_family_delta": d5_training_vs_frozen,
            "spatial_average_alone_d5_relative_reduction": frozen5_score["d5_relative_reduction"],
            "spatial_average_alone_d5_family_delta": d5_average_vs_frozen,
            "combination_d5_relative_reduction": combo_score["d5_relative_reduction"],
            "combination_minus_frozen_d5_family_delta": d5_vs_frozen,
            "combination_minus_frozen_5view_d5_family_delta": d5_vs_frozen5,
            "combination_minus_frozen_5view_d90_family_delta": d90_vs_frozen5,
        },
        "go": {"checks": checks, "passed": all(checks.values())},
        "open_official_eval": False,
    }
    write_json(OUT / "combo_5view.json", report)
    after = guards()
    if after != before:
        raise RuntimeError("selection.json or an existing checkpoint changed")
    print(json.dumps({"go": report["go"], "d5_reduction": combo_score["d5_relative_reduction"], "map_vs_frozen5": map_vs_frozen5, "d5_vs_frozen5": d5_vs_frozen5}, indent=2), flush=True)


if __name__ == "__main__":
    main()
