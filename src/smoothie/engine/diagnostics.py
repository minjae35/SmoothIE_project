"""ABO shortcut diagnostics on features that are already extracted.

Nuisance controls are aspect ratio, box geometry, and box-only images.
Those framing controls do not use image texture. A background image is
built separately, on the fixed crop, by the evaluation script.
"""

from __future__ import annotations

import numpy as np

from smoothie.metrics.common import l2_normalize_rows
from smoothie.metrics.retrieval import retrieval_scores

RETRIEVAL_PAIRS = ((0, 90), (180, 270))
PERMUTATION_DRAWS = 2000
PERMUTATION_SEED = 0


def train_geometry_scale(rows: list[dict]) -> np.ndarray:
    """Std of train gallery geometry. Zero std is left as 1, matching framing_rank1."""
    values = np.asarray(
        [[row["log_aspect"], row["box_w"], row["box_h"]] for row in rows],
        dtype=np.float64,
    )
    if len(values) < 2:
        raise ValueError("training geometry scale needs at least two products")
    scale = values.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return scale


def _standardize(rows: list[dict], scale: np.ndarray) -> np.ndarray:
    values = np.asarray(
        [[row["log_aspect"], row["box_w"], row["box_h"]] for row in rows],
        dtype=np.float64,
    )
    return values / scale


def geometry_rank1(gallery: list[dict], queries: list[dict], scale: np.ndarray) -> dict:
    """Nearest gallery box, excluding the query's own row from the distractors."""
    if len(gallery) != len(queries):
        raise ValueError("gallery and queries must list the same products")
    if len(gallery) < 2:
        return {"rank1": None, "n": len(gallery), "ties": 0}
    gallery_xy = _standardize(gallery, scale)
    query_xy = _standardize(queries, scale)
    hits = 0
    ties = 0
    for index in range(len(queries)):
        distance = np.linalg.norm(gallery_xy - query_xy[index], axis=1)
        own = float(np.linalg.norm(gallery_xy[index] - query_xy[index]))
        others = np.delete(distance, index)
        nearest = float(others.min())
        n_tied = int(np.sum(np.isclose(others, nearest)))
        if n_tied > 1:
            ties += 1
        if own < nearest and not np.isclose(own, nearest):
            hits += 1
        elif np.isclose(own, nearest):
            ties += 1
    return {"rank1": hits / len(queries), "hits": hits, "n": len(queries), "ties": ties}


def _rank1_from_features(query: np.ndarray, gallery: np.ndarray, query_ids: list[str], gallery_ids: list[str]):
    score = retrieval_scores(query, query_ids, gallery, gallery_ids)
    query_unit = l2_normalize_rows(query)
    gallery_unit = l2_normalize_rows(gallery)
    similarity = query_unit @ gallery_unit.T
    columns = np.arange(similarity.shape[1])
    gallery_ids_arr = np.asarray(gallery_ids)
    hits = []
    for row, object_id in enumerate(query_ids):
        ranking = np.lexsort((columns, -similarity[row]))
        hits.append(bool(gallery_ids_arr[ranking[0]] == object_id))
    return np.asarray(hits, dtype=bool), score


def within_type_retrieval(items: list[dict], feature_key: str) -> dict:
    """0°→90° and 180°→270° retrieval inside each product type.

    ``items`` have product_type, spin_id, and features[angle][feature_key].
    """
    by_type: dict[str, list[dict]] = {}
    for item in items:
        by_type.setdefault(item["product_type"], []).append(item)
    per_type = []
    hits = []
    maps = []
    recalls = []
    for product_type, rows in sorted(by_type.items()):
        usable = []
        for row in rows:
            features = row["features"]
            if all(angle in features and feature_key in features[angle] for pair in RETRIEVAL_PAIRS for angle in pair):
                usable.append(row)
        if len(usable) < 2:
            per_type.append({"product_type": product_type, "n": len(usable), "rank1": None, "claim": False})
            continue
        type_hits = []
        type_map = []
        type_recall = []
        for gallery_angle, query_angle in RETRIEVAL_PAIRS:
            query = np.stack([row["features"][query_angle][feature_key] for row in usable])
            gallery = np.stack([row["features"][gallery_angle][feature_key] for row in usable])
            ids = [row["spin_id"] for row in usable]
            row_hits, score = _rank1_from_features(query, gallery, ids, ids)
            type_hits.append(row_hits)
            type_map.append(score["mAP"])
            type_recall.append(score["recall_at_1"])
        both = np.concatenate(type_hits)
        per_type.append(
            {
                "product_type": product_type,
                "n": len(usable),
                "rank1": float(both.mean()),
                "mAP": float(np.mean(type_map)),
                "recall_at_1": float(np.mean(type_recall)),
                "claim": len(usable) >= 5,
            }
        )
        hits.append(both)
        maps.append((float(np.mean(type_map)), len(usable)))
        recalls.append((float(np.mean(type_recall)), len(usable)))
    if not hits:
        overall = {"rank1": None, "mAP": None, "recall_at_1": None, "n_products": 0}
    else:
        pooled = np.concatenate(hits)
        weight = sum(count for _score, count in maps)
        overall = {
            "rank1": float(pooled.mean()),
            "mAP": float(sum(score * count for score, count in maps) / weight),
            "recall_at_1": float(sum(score * count for score, count in recalls) / weight),
            "n_products": int(weight),
        }
    return {"overall": overall, "by_type": per_type}


def permutation_null(items: list[dict], feature_key: str, draws: int = PERMUTATION_DRAWS, seed: int = PERMUTATION_SEED) -> dict:
    """Within-type label shuffles. Both rotations share one permutation."""
    observed = within_type_retrieval(items, feature_key)
    by_type: dict[str, list[dict]] = {}
    for item in items:
        by_type.setdefault(item["product_type"], []).append(item)
    groups = []
    for rows in by_type.values():
        usable = [
            row
            for row in rows
            if all(angle in row["features"] and feature_key in row["features"][angle] for pair in RETRIEVAL_PAIRS for angle in pair)
        ]
        if len(usable) >= 2:
            groups.append(usable)
    if observed["overall"]["rank1"] is None or not groups:
        return {"observed_rank1": None, "null_p95": None, "flagged": False, "draws": 0}
    rng = np.random.default_rng(seed)
    null = np.empty(draws, dtype=np.float64)
    prepared = []
    for usable in groups:
        prepared.append(
            {
                "ids": [row["spin_id"] for row in usable],
                "views": {
                    angle: l2_normalize_rows(np.stack([row["features"][angle][feature_key] for row in usable]))
                    for angle in (0, 90, 180, 270)
                },
            }
        )
    for draw in range(draws):
        hit_chunks = []
        for group in prepared:
            # Shuffle labels only. The two gallery angles keep the same shuffle.
            order = rng.permutation(len(group["ids"]))
            gallery_ids = np.asarray(group["ids"])[order]
            query_ids = np.asarray(group["ids"])
            penalty = np.arange(len(gallery_ids), dtype=np.float64) * 1e-12
            for gallery_angle, query_angle in RETRIEVAL_PAIRS:
                similarity = group["views"][query_angle] @ group["views"][gallery_angle].T
                picked = (similarity - penalty).argmax(axis=1)
                hit_chunks.append(gallery_ids[picked] == query_ids)
        null[draw] = float(np.concatenate(hit_chunks).mean())
    p95 = float(np.quantile(null, 0.95))
    observed_rank = float(observed["overall"]["rank1"])
    return {
        "observed_rank1": observed_rank,
        "null_mean": float(null.mean()),
        "null_p95": p95,
        "flagged": bool(observed_rank > p95),
        "draws": draws,
        "seed": seed,
        "specified_by_design": False,
        "note": "The 95th percentile is the specified flag. The draw count is an operating sample, not a locked design constant.",
    }


def framing_matched_rank1(items: list[dict], feature_key: str, scale: np.ndarray, neighbors: int = 4) -> dict:
    """True product plus the nearest same-type distractors in gallery geometry."""
    by_type: dict[str, list[dict]] = {}
    for item in items:
        by_type.setdefault(item["product_type"], []).append(item)
    hits = []
    covered = 0
    queried = 0
    tie_notes = 0
    for rows in by_type.values():
        for gallery_angle, query_angle in RETRIEVAL_PAIRS:
            usable = []
            for row in rows:
                geometry = row["geometry"].get(gallery_angle)
                features = row["features"]
                if geometry is None:
                    continue
                if gallery_angle not in features or query_angle not in features:
                    continue
                if feature_key not in features[gallery_angle] or feature_key not in features[query_angle]:
                    continue
                usable.append(row)
            if len(usable) < 2:
                continue
            gallery_xy = _standardize(
                [{"log_aspect": row["geometry"][gallery_angle]["log_aspect"], "box_w": row["geometry"][gallery_angle]["box_w"], "box_h": row["geometry"][gallery_angle]["box_h"]} for row in usable],
                scale,
            )
            query_feat = l2_normalize_rows(np.stack([row["features"][query_angle][feature_key] for row in usable]))
            gallery_feat = l2_normalize_rows(np.stack([row["features"][gallery_angle][feature_key] for row in usable]))
            for index in range(len(usable)):
                queried += 1
                distance = np.linalg.norm(gallery_xy - gallery_xy[index], axis=1)
                distance[index] = np.inf
                order = np.argsort(distance, kind="mergesort")
                take = min(neighbors, len(usable) - 1)
                chosen = order[:take]
                if take == neighbors:
                    covered += 1
                    cutoff = distance[chosen[-1]]
                    extra = [int(other) for other in order[take:] if np.isclose(distance[other], cutoff)]
                    if extra:
                        tie_notes += 1
                        chosen = np.concatenate([chosen, np.asarray(extra, dtype=int)])
                subset = np.concatenate([np.asarray([index]), chosen])
                similarity = gallery_feat[subset] @ query_feat[index]
                # Tie-break on the original product index, not the local column.
                ranking = np.lexsort((subset, -similarity))
                hits.append(bool(subset[ranking[0]] == index))
    if not hits:
        return {"rank1": None, "n_queries": 0, "coverage": None, "ties": 0}
    return {
        "rank1": float(np.mean(hits)),
        "n_queries": queried,
        "coverage": covered / queried if queried else None,
        "ties": tie_notes,
        "neighbors": neighbors,
    }
