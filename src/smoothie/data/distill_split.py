"""Object-disjoint ABO train split for the temporal-distillation pilot.

Groups are the stored linked-product ids. This build's eligible train groups
are singletons, so a group split is a spin split. Validation, test, and
CORe50 ids are never accepted.
"""

from __future__ import annotations

import numpy as np

FIT_GROUPS = 192
HOLD_GROUPS = 48
SEED = 0


def pilot_groups(group_ids: list[str], seed: int = SEED) -> dict:
    groups = sorted(set(group_ids))
    if len(groups) < FIT_GROUPS + HOLD_GROUPS:
        raise RuntimeError(f"need {FIT_GROUPS + HOLD_GROUPS} train groups, found {len(groups)}")
    if len(groups) != len(group_ids):
        # Duplicate ids would let one product enter both sides.
        raise RuntimeError("group ids must already be unique")
    rng = np.random.default_rng(seed)
    order = [groups[int(index)] for index in rng.permutation(len(groups))]
    holdout = order[:HOLD_GROUPS]
    fit = order[HOLD_GROUPS : HOLD_GROUPS + FIT_GROUPS]
    if set(holdout) & set(fit):
        raise RuntimeError("fit and holdout groups overlap")
    return {
        "seed": seed,
        "fit_groups": fit,
        "holdout_groups": holdout,
        "unused_groups": len(groups) - FIT_GROUPS - HOLD_GROUPS,
        "n_candidate_groups": len(groups),
    }
