"""Cross-view retrieval. Full gallery and same-category gallery share one AP."""

from __future__ import annotations

import numpy as np

from smoothie.metrics.common import l2_normalize_rows


def average_precision(relevance_in_rank_order: np.ndarray) -> float:
    relevance = np.asarray(relevance_in_rank_order, dtype=bool)
    n_relevant = int(relevance.sum())
    if n_relevant == 0:
        return 0.0
    hits = np.cumsum(relevance)
    precision = hits / np.arange(1, len(relevance) + 1)
    return float(precision[relevance].mean())


def rank_gallery(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """Highest cosine first. Ties break toward the earlier gallery row."""
    similarity = gallery @ query
    return np.lexsort((np.arange(len(similarity)), -similarity))


def retrieval_scores(
    query_features: np.ndarray,
    query_object_ids: list[str],
    gallery_features: np.ndarray,
    gallery_object_ids: list[str],
) -> dict[str, float]:
    if len(query_features) == 0 or len(gallery_features) == 0:
        raise ValueError("query and gallery must be non-empty")
    queries = l2_normalize_rows(query_features)
    gallery = l2_normalize_rows(gallery_features)
    gallery_ids = np.asarray(gallery_object_ids)
    similarity = queries @ gallery.T
    # Stable sort keeps the earlier gallery row when cosine scores tie.
    order = np.argsort(-similarity, axis=1, kind="mergesort")
    average_precisions = []
    recall_at_1 = []
    for row, object_id in enumerate(query_object_ids):
        relevance = gallery_ids[order[row]] == object_id
        average_precisions.append(average_precision(relevance))
        recall_at_1.append(float(relevance[0]))
    return {
        "mAP": float(np.mean(average_precisions)),
        "recall_at_1": float(np.mean(recall_at_1)),
        "n_queries": int(len(query_object_ids)),
    }


def macro_average(object_scores: list[dict[str, float]]) -> dict[str, float]:
    if not object_scores:
        return {"mAP": float("nan"), "recall_at_1": float("nan"), "n_objects": 0}
    return {
        "mAP": float(np.mean([score["mAP"] for score in object_scores])),
        "recall_at_1": float(np.mean([score["recall_at_1"] for score in object_scores])),
        "n_objects": int(len(object_scores)),
    }
