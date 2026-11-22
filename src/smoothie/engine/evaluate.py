"""Run Stage 1 metrics on a prepared protocol and a feature table."""

from __future__ import annotations

import numpy as np

from smoothie.data.protocol import category_members
from smoothie.metrics.collapse import collapse_stats
from smoothie.metrics.identity import identity_auroc
from smoothie.metrics.retrieval import macro_average, retrieval_scores
from smoothie.metrics.smoothness import smoothness_from_sequences


def _stack(features: dict[str, np.ndarray], paths: list[str]) -> np.ndarray:
    missing = [path for path in paths if path not in features]
    if missing:
        raise KeyError(f"missing features for {missing[:3]}")
    return np.stack([np.asarray(features[path], dtype=np.float64) for path in paths])


def _gallery(protocol: dict, object_ids: list[str]) -> list[str]:
    sequence = protocol["gallery_sequence"]
    paths = []
    for object_id in object_ids:
        paths.extend(protocol["objects"][object_id]["retrieval"][sequence])
    return paths


def evaluate_split(protocol: dict, features: dict[str, np.ndarray]) -> dict:
    if protocol.get("split") != "val":
        raise RuntimeError("evaluate_split currently accepts the validation protocol only")

    object_ids = sorted(protocol["objects"])
    gallery_sequence = protocol["gallery_sequence"]
    query_sequences = list(protocol["query_sequences"])

    sequence_matrices = []
    for object_id in object_ids:
        for sequence, paths in protocol["objects"][object_id]["sequences"].items():
            sequence_matrices.append(_stack(features, paths))
    smoothness = smoothness_from_sequences(sequence_matrices)

    retrieval_paths = []
    retrieval_objects = []
    retrieval_sequences = []
    for object_id in object_ids:
        for sequence, paths in protocol["objects"][object_id]["retrieval"].items():
            retrieval_paths.extend(paths)
            retrieval_objects.extend([object_id] * len(paths))
            retrieval_sequences.extend([sequence] * len(paths))
    identity = identity_auroc(
        _stack(features, retrieval_paths),
        retrieval_objects,
        retrieval_sequences,
    )
    collapse = collapse_stats(_stack(features, retrieval_paths))

    full_gallery_paths = _gallery(protocol, object_ids)
    full_gallery_ids = []
    for object_id in object_ids:
        full_gallery_ids.extend([object_id] * protocol["k"])
    full_gallery = _stack(features, full_gallery_paths)

    per_sequence = {}
    for sequence in query_sequences:
        query_paths = []
        query_ids = []
        for object_id in object_ids:
            paths = protocol["objects"][object_id]["retrieval"][sequence]
            query_paths.extend(paths)
            query_ids.extend([object_id] * len(paths))
        per_sequence[sequence] = retrieval_scores(
            _stack(features, query_paths),
            query_ids,
            full_gallery,
            full_gallery_ids,
        )
    full_gallery_score = {
        "mAP": float(np.mean([per_sequence[sequence]["mAP"] for sequence in query_sequences])),
        "recall_at_1": float(
            np.mean([per_sequence[sequence]["recall_at_1"] for sequence in query_sequences])
        ),
        "per_sequence": per_sequence,
    }

    members = category_members(protocol)
    eligible = {category: ids for category, ids in members.items() if len(ids) >= 2}
    object_scores = []
    for category, ids in sorted(eligible.items()):
        category_paths = _gallery(protocol, ids)
        category_ids = []
        for object_id in ids:
            category_ids.extend([object_id] * protocol["k"])
        category_gallery = _stack(features, category_paths)
        for object_id in ids:
            query_paths = []
            for sequence in query_sequences:
                query_paths.extend(protocol["objects"][object_id]["retrieval"][sequence])
            query_ids = [object_id] * len(query_paths)
            object_scores.append(
                retrieval_scores(
                    _stack(features, query_paths),
                    query_ids,
                    category_gallery,
                    category_ids,
                )
            )
    same_category = macro_average(object_scores)
    same_category["n_categories"] = len(eligible)
    same_category["n_objects_in_split"] = len(object_ids)
    same_category["coverage_objects"] = same_category["n_objects"] / len(object_ids)

    return {
        "split": protocol["split"],
        "k": protocol["k"],
        "gallery_sequence": gallery_sequence,
        "query_sequences": query_sequences,
        "smoothness": smoothness,
        "identity": identity,
        "collapse": collapse,
        "full_gallery": {
            "mAP": full_gallery_score["mAP"],
            "recall_at_1": full_gallery_score["recall_at_1"],
        },
        "full_gallery_per_sequence": {
            sequence: {"mAP": score["mAP"], "recall_at_1": score["recall_at_1"]}
            for sequence, score in per_sequence.items()
        },
        "same_category": {
            "mAP": same_category["mAP"],
            "recall_at_1": same_category["recall_at_1"],
            "n_objects": same_category["n_objects"],
            "n_categories": same_category["n_categories"],
            "n_objects_in_split": same_category["n_objects_in_split"],
            "coverage_objects": same_category["coverage_objects"],
        },
    }
