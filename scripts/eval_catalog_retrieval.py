"""Catalog retrieval for the saved internal-dev feature optimization.

Queries are the 64 spins already optimized. The gallery is existing
product-exclusive catalog photos of those same product IDs. Catalog pixels
and product IDs are not fed back into the optimization.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import choose_families, family_rows, paired_interval  # noqa: E402
from eval_temporal_cache import apply_filter, load_proposed  # noqa: E402
from pilot_smooth_distill import BlockStudent  # noqa: E402
from pilot_whole_partial import catalog_canvas, encode_numpy, official_crop  # noqa: E402
from smoothie.data.abo import ROI_AZIMUTHS  # noqa: E402
from smoothie.engine.masked_center import MOVING_AVERAGE, QUADRATIC  # noqa: E402
from smoothie.metrics.common import l2_normalize_rows  # noqa: E402
from smoothie.metrics.retrieval import TIE_TOLERANCE, average_precision, retrieval_scores_tie_aware  # noqa: E402
from smoothie.models.frozen import FrozenEncoder  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "catalog_retrieval"
TARGET = ROOT / "outputs" / "smoothie_analysis" / "target_features" / "target.pt"
CACHE = ROOT / "outputs" / "smoothie_analysis" / "vjepa_b" / "features.npz"
PROTOCOL = ROOT / "outputs" / "smoothie_analysis" / "metric_validity" / "protocol.json"
SELECTION = ROOT / "outputs" / "smoothie_train" / "selection.json"
MANIFEST = ROOT / "outputs" / "smoothie_analysis" / "spatial_readout" / "split_manifest.json"
SPLIT = ROOT / "outputs" / "abo_prep" / "split.json"
PROPOSED = ROOT / "outputs" / "smoothie_analysis" / "smooth_distill" / "proposed.pt"
OFFSETS = (-2, -1, 0, 1, 2)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def plain(value):
        if isinstance(value, dict):
            return {str(key): plain(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        return value

    path.write_text(json.dumps(plain(payload), indent=2) + "\n")


def listing_of(spin_ids: set[str]) -> dict[str, str]:
    found = {}
    for group in json.loads(SPLIT.read_text())["groups"]:
        item = group["listing_ids"][0]
        for spin_id in group["spin_ids"]:
            if spin_id in spin_ids:
                found[spin_id] = item
    missing = spin_ids - set(found)
    if missing:
        raise RuntimeError(f"{len(missing)} spins have no product ID")
    return found


def catalog_for(families: set[str], item_of_spin: dict[str, str]) -> list[dict]:
    manifest = json.loads(MANIFEST.read_text())
    wanted = set(item_of_spin.values())
    kept = {}
    extra = []
    for row in manifest["train_rows"] + manifest["hold_rows"]:
        if row["family"] not in families:
            continue
        path = Path(row["path"])
        if "catalog_small" not in path.parts or not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"catalog image is missing: {path}")
        if float(row["max_pixel_cosine"]) >= 0.98:
            raise RuntimeError("a catalog image failed the saved near-copy screen")
        if row["item_id"] not in wanted:
            extra.append(row)
            continue
        if row["item_id"] != item_of_spin[row["spin_id"]] and row["spin_id"] in item_of_spin:
            raise RuntimeError("a representative spin points at two product IDs")
        previous = kept.get(row["image_id"])
        if previous is not None and previous["item_id"] != row["item_id"]:
            raise RuntimeError(f"catalog image {row['image_id']} belongs to two products")
        kept[row["image_id"]] = row
    if extra and any(row["item_id"] in wanted for row in extra):
        raise RuntimeError("an excluded listing is also a query product")
    return list(kept.values()), extra


def stack_table(table: dict, rows: list[dict]) -> np.ndarray:
    return np.stack(
        [
            np.stack([np.asarray(table[(row["spin_id"], azimuth)], dtype=np.float64) for azimuth in range(72)])
            for row in rows
        ]
    )


def load_frozen(rows: list[dict]) -> np.ndarray:
    payload = np.load(CACHE, allow_pickle=True)
    table = {
        (str(spin), int(azimuth)): np.asarray(vector, dtype=np.float64)
        for spin, azimuth, vector in zip(payload["spins"], payload["azimuths"], payload["frozen_cls"])
    }
    return stack_table(table, rows)


def family_retrieval(queries: np.ndarray, item_ids: list[str], gallery: np.ndarray, gallery_ids: list[str]) -> dict[str, dict[str, float]]:
    scored = {}
    for index, item_id in enumerate(item_ids):
        result = retrieval_scores_tie_aware(queries[index], [item_id] * queries.shape[1], gallery, gallery_ids)
        scored[item_id] = {"mAP": result["mAP"], "recall_at_1": result["recall_at_1"]}
    return scored


def macro(scored: dict[str, dict[str, float]]) -> dict[str, float]:
    return {
        "mAP": float(np.mean([row["mAP"] for row in scored.values()])),
        "recall_at_1": float(np.mean([row["recall_at_1"] for row in scored.values()])),
        "families": len(scored),
    }


def contrast(reference: dict[str, dict[str, float]], candidate: dict[str, dict[str, float]]) -> dict:
    return {
        metric: paired_interval(
            {key: row[metric] for key, row in reference.items()},
            {key: row[metric] for key, row in candidate.items()},
        )
        for metric in ("mAP", "recall_at_1")
    }


def leave_one_out(features: np.ndarray, item_ids: list[str]) -> dict[str, dict[str, float]]:
    flat = l2_normalize_rows(features.reshape(-1, 768))
    owners = np.repeat(np.asarray(item_ids), features.shape[1])
    similarity = flat @ flat.T
    np.fill_diagonal(similarity, -np.inf)
    per_item = defaultdict(lambda: {"mAP": [], "recall_at_1": []})
    width = features.shape[1]
    for index in range(len(flat)):
        keep = np.ones(len(flat), dtype=bool)
        keep[index] = False
        scores = similarity[index, keep]
        labels = owners[keep]
        relevant = labels == owners[index]
        buckets = np.round(scores / TIE_TOLERANCE) * TIE_TOLERANCE
        order = np.lexsort((relevant.astype(np.int8), -buckets))
        top = float(scores.max())
        per_item[str(owners[index])]["mAP"].append(average_precision(relevant[order]))
        per_item[str(owners[index])]["recall_at_1"].append(float(np.all(labels[scores >= top - TIE_TOLERANCE] == owners[index])))
        if index % (width * 16) == width * 16 - 1:
            print(json.dumps({"stage": "auxiliary", "families": (index + 1) // width}), flush=True)
    return {item: {key: float(np.mean(values)) for key, values in metrics.items()} for item, metrics in per_item.items()}


def encode_pair(images: list[np.ndarray], probe: np.ndarray, cached: np.ndarray, kind: str) -> tuple[np.ndarray, float]:
    device = torch.device("cuda:0")
    if kind == "frozen":
        encoder = FrozenEncoder("dinov2_vitb14", "cuda:0")

        def encode(batch):
            return encoder.encode(batch, batch_size=64)

        holder = encoder
    else:
        model = BlockStudent().to(device).eval()
        state = torch.load(PROPOSED, map_location="cpu", weights_only=True)
        model.load_trainable(state["trainable"])
        model.eval()

        def encode(batch, model=model):
            with torch.inference_mode():
                return model.encode_cls(normalize_uint8(batch, device))

        holder = model
    gallery = encode_numpy(encode, images)
    fresh = encode_numpy(encode, [probe])[0]
    del holder
    torch.cuda.empty_cache()
    return gallery, float(np.dot(fresh, l2_normalize_rows(cached.reshape(1, -1))[0]))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    selection_before = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    proposed_before = (PROPOSED.stat().st_mtime, PROPOSED.stat().st_size)
    target_before = (TARGET.stat().st_mtime, TARGET.stat().st_size)
    confirmation = set(json.loads(PROTOCOL.read_text())["protocol"]["confirmation_split"]["families"])
    families = choose_families()["internal_dev"]
    if set(families) & confirmation:
        raise RuntimeError("internal-dev overlaps the confirmation split")
    rows = family_rows(families)
    if [row["family"] for row in rows] != list(families):
        raise RuntimeError("family order is not the locked internal-dev order")
    items = listing_of({row["spin_id"] for row in rows})
    gallery_rows, excluded = catalog_for(set(families), {row["spin_id"]: items[row["spin_id"]] for row in rows})
    by_item = defaultdict(int)
    for row in gallery_rows:
        by_item[row["item_id"]] += 1
    query_items = [items[row["spin_id"]] for row in rows]
    if any(by_item[item] < 1 for item in query_items):
        raise RuntimeError("a query product has no separate catalog image")
    if len(set(query_items)) != len(rows):
        raise RuntimeError("two families share one product ID")
    proposed = stack_table(load_proposed(), rows)
    frozen = load_frozen(rows)
    optimized = torch.load(TARGET, map_location="cpu", weights_only=True).numpy().astype(np.float64)
    if optimized.shape != proposed.shape:
        raise RuntimeError(f"optimized features are {optimized.shape}, expected {proposed.shape}")
    cosine = float(np.mean(np.sum(l2_normalize_rows(optimized.reshape(-1, 768)) * l2_normalize_rows(proposed.reshape(-1, 768)), axis=1)))
    if cosine < 0.99:
        raise RuntimeError("optimized features are not the saved edit of these Proposed spins")
    raw = {(row["spin_id"], azimuth): proposed[index, azimuth] for index, row in enumerate(rows) for azimuth in range(72)}
    moving, moving_stats = apply_filter(raw, rows, MOVING_AVERAGE, OFFSETS, False)
    quadratic, quadratic_stats = apply_filter(raw, rows, QUADRATIC, OFFSETS, False)
    if moving_stats["eligible"] != quadratic_stats["eligible"] or moving_stats["replaced"] != quadratic_stats["replaced"]:
        raise RuntimeError("moving average and quadratic did not see the same windows")
    queries = {
        "frozen": frozen,
        "proposed": proposed,
        "moving_average": stack_table(moving, rows),
        "quadratic": stack_table(quadratic, rows),
        "optimized": optimized,
    }
    images = [catalog_canvas(row["path"]) for row in gallery_rows]
    gallery_ids = [row["item_id"] for row in gallery_rows]
    probe = official_crop(rows[0]["spin_id"], 0, rows[0]["square"])
    print(json.dumps({"stage": "encode", "gallery": len(images)}), flush=True)
    frozen_gallery, frozen_match = encode_pair(images, probe, frozen[0, 0], "frozen")
    proposed_gallery, proposed_match = encode_pair(images, probe, proposed[0, 0], "proposed")
    if frozen_match < 0.999 or proposed_match < 0.999:
        raise RuntimeError(f"encoder does not match the cache: frozen {frozen_match}, proposed {proposed_match}")
    galleries = {"frozen": frozen_gallery, "proposed": proposed_gallery}
    space = {
        "frozen": "frozen",
        "proposed": "proposed",
        "moving_average": "proposed",
        "quadratic": "proposed",
        "optimized": "proposed",
    }
    primary = {}
    for name, matrix in queries.items():
        primary[name] = family_retrieval(matrix, query_items, galleries[space[name]], gallery_ids)
        print(json.dumps({"stage": "primary", "method": name, **macro(primary[name])}), flush=True)
    reference = primary["proposed"]
    paired = {name: contrast(reference, scored) for name, scored in primary.items() if name != "proposed"}
    print(json.dumps({"stage": "auxiliary_start"}), flush=True)
    auxiliary = {}
    for name, matrix in queries.items():
        auxiliary[name] = leave_one_out(matrix, query_items)
        print(json.dumps({"stage": "auxiliary_done", "method": name, **macro(auxiliary[name])}), flush=True)
    auxiliary_paired = {name: contrast(auxiliary["proposed"], scored) for name, scored in auxiliary.items() if name != "proposed"}
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection_before:
        raise RuntimeError("selection.json changed")
    if (PROPOSED.stat().st_mtime, PROPOSED.stat().st_size) != proposed_before:
        raise RuntimeError("proposed.pt changed")
    if (TARGET.stat().st_mtime, TARGET.stat().st_size) != target_before:
        raise RuntimeError("target.pt changed")
    per_product = [by_item[item] for item in query_items]
    report = {
        "task": "internal-dev spin features retrieve separately photographed catalog images of the same product ID",
        "optimization_reused": True,
        "gallery_used_in_optimization": False,
        "labels_used_in_optimization": False,
        "confirmation_used": False,
        "official_test_used": False,
        "families": len(rows),
        "queries_per_family": 72,
        "gallery_images": len(gallery_rows),
        "gallery_products": len(set(gallery_ids)),
        "catalog_images_per_product": {
            "min": int(min(per_product)),
            "median": float(np.median(per_product)),
            "max": int(max(per_product)),
        },
        "excluded_other_listings": len(excluded),
        "near_copy_screen": "saved max pixel cosine below 0.98",
        "cache_match_cosine": {"frozen": frozen_match, "proposed": proposed_match},
        "optimized_to_proposed_cosine": cosine,
        "multi_view": {
            "offsets": list(OFFSETS),
            "roi_azimuths_excluded_from_windows": sorted(ROI_AZIMUTHS),
            "moving_average": moving_stats,
            "quadratic": quadratic_stats,
            "unfiltered_centers_keep_proposed": True,
        },
        "primary": {name: macro(scored) for name, scored in primary.items()},
        "primary_minus_proposed": paired,
        "auxiliary_same_capture": {name: macro(scored) for name, scored in auxiliary.items()},
        "auxiliary_minus_proposed": auxiliary_paired,
        "seconds": time.perf_counter() - started,
    }
    write_json(OUT / "report.json", report)
    print(json.dumps({"primary": report["primary"], "seconds": round(report["seconds"], 1)}), flush=True)


if __name__ == "__main__":
    main()
