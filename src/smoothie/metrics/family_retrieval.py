"""Family retrieval that does not treat a tie as a unique hit.

The older spin-max scorer counts another family as ahead only when its cosine
is strictly larger. Identical features then score as perfect retrieval.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np


TIE_TOLERANCE = 1e-5


def family_max_retrieval(
    query: np.ndarray,
    gallery: np.ndarray,
    query_spin,
    gallery_spin,
    query_family,
    gallery_family,
    tie_tolerance: float = TIE_TOLERANCE,
):
    """Return per-query AP, unique R@1, and margin.

    A negative family counts as ahead when it matches the correct family
    within ``tie_tolerance``. R@1 is 1 only when the correct family is strictly
    closer than every other family.
    """
    if tie_tolerance < 0:
        raise ValueError("tie tolerance must be non-negative")
    groups = defaultdict(list)
    for index, spin_id in enumerate(gallery_spin):
        groups[spin_id].append(index)
    banks = {spin_id: gallery[indexes] for spin_id, indexes in groups.items()}
    family_of = {spin_id: gallery_family[indexes[0]] for spin_id, indexes in groups.items()}
    average_precision = []
    hits = []
    margins = []
    for index, spin_id in enumerate(query_spin):
        vector = query[index]
        own = float((banks[spin_id] @ vector).max())
        negative_scores = [
            float((bank @ vector).max())
            for other, bank in banks.items()
            if family_of[other] != query_family[index]
        ]
        if not negative_scores:
            raise ValueError("retrieval needs at least one negative family")
        ranked_ahead = sum(score >= own - tie_tolerance for score in negative_scores)
        average_precision.append(1.0 / (ranked_ahead + 1))
        hits.append(float(ranked_ahead == 0))
        margins.append(own - max(negative_scores))
    return np.asarray(average_precision), np.asarray(hits), np.asarray(margins)
