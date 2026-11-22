"""Cross-sequence identity verification AUROC."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from smoothie.metrics.common import cosine_similarity, l2_normalize_rows


def cross_sequence_pairs(frames_by_sequence: dict[str, list[int]]) -> list[tuple[int, int]]:
    sequences = sorted(frames_by_sequence)
    pairs = []
    for left_index, left_name in enumerate(sequences):
        for right_name in sequences[left_index + 1 :]:
            for left in frames_by_sequence[left_name]:
                for right in frames_by_sequence[right_name]:
                    pairs.append((left, right))
    return pairs


def identity_auroc(
    features: np.ndarray,
    object_ids: list[str],
    sequence_ids: list[str],
    seed: int = 0,
) -> dict[str, float]:
    """Positives are cross-sequence pairs of one object. Negatives match that count."""
    if len(features) != len(object_ids) or len(features) != len(sequence_ids):
        raise ValueError("features, object ids, and sequence ids must align")
    normalized = l2_normalize_rows(features)
    by_object: dict[str, dict[str, list[int]]] = {}
    for index, (object_id, sequence) in enumerate(zip(object_ids, sequence_ids)):
        by_object.setdefault(object_id, {}).setdefault(sequence, []).append(index)

    positives = []
    for sequences in by_object.values():
        positives.extend(cross_sequence_pairs(sequences))
    if not positives:
        raise ValueError("no cross-sequence positive pairs")

    object_array = np.asarray(object_ids)
    rng = np.random.default_rng(seed)
    negative_partners = []
    n_frames = len(features)
    for left, _right in positives:
        partner = int(rng.integers(0, n_frames))
        while object_array[partner] == object_array[left]:
            partner = int(rng.integers(0, n_frames))
        negative_partners.append(partner)

    left_index = np.array([pair[0] for pair in positives])
    right_index = np.array([pair[1] for pair in positives])
    negative_index = np.array(negative_partners)
    positive_scores = cosine_similarity(normalized[left_index], normalized[right_index])
    negative_scores = cosine_similarity(normalized[left_index], normalized[negative_index])
    labels = np.concatenate([np.ones(len(positives)), np.zeros(len(positives))])
    scores = np.concatenate([positive_scores, negative_scores])
    return {
        "identity_auroc": float(roc_auc_score(labels, scores)),
        "n_positive_pairs": int(len(positives)),
        "n_negative_pairs": int(len(positives)),
    }


def same_category_auroc(
    features: np.ndarray,
    object_ids: list[str],
    session_ids: list[str],
    categories: list[str],
    seed: int = 0,
) -> dict[str, float]:
    """Positives share an object across sessions. Negatives stay in the category."""
    if not (len(features) == len(object_ids) == len(session_ids) == len(categories)):
        raise ValueError("features and labels must align")
    normalized = l2_normalize_rows(features)
    by_object: dict[str, dict[str, list[int]]] = {}
    category_of = {}
    members: dict[str, list[int]] = {}
    for index, (object_id, session, category) in enumerate(zip(object_ids, session_ids, categories)):
        by_object.setdefault(object_id, {}).setdefault(session, []).append(index)
        category_of[object_id] = category
        members.setdefault(category, []).append(index)
    positives = []
    for sequences in by_object.values():
        positives.extend(cross_sequence_pairs(sequences))
    if not positives:
        raise ValueError("no cross-session positive pairs")
    object_array = np.asarray(object_ids)
    category_array = np.asarray(categories)
    rng = np.random.default_rng(seed)
    negative_index = []
    for left, _right in positives:
        pool = [
            index
            for index in members[category_array[left]]
            if object_array[index] != object_array[left]
        ]
        if not pool:
            raise ValueError("a category has no different-object negative")
        negative_index.append(int(rng.choice(pool)))
    left_index = np.array([pair[0] for pair in positives])
    right_index = np.array([pair[1] for pair in positives])
    negatives = np.array(negative_index)
    labels = np.concatenate([np.ones(len(positives)), np.zeros(len(positives))])
    scores = np.concatenate(
        [
            cosine_similarity(normalized[left_index], normalized[right_index]),
            cosine_similarity(normalized[left_index], normalized[negatives]),
        ]
    )
    return {
        "identity_auroc": float(roc_auc_score(labels, scores)),
        "n_positive_pairs": int(len(positives)),
        "n_negative_pairs": int(len(positives)),
    }
