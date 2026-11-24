"""Family-disjoint split for the spatial readout.

The caller passes families that already survived the catalog filters:
product-exclusive other images, no shared image, no near-copy, and no family
key that also appears in official ABO val or test. This function only assigns
those families. It does not read images.
"""

from __future__ import annotations

import numpy as np

SEED = 0
HOLD_DIVISOR = 5


def split_families(family_keys: list[str], seed: int = SEED) -> dict:
    """Hold out one fifth of the sorted unique families. Seed 0 is the run."""
    if seed != SEED:
        raise ValueError("the holdout seed is fixed")
    keys = sorted(set(family_keys))
    if len(keys) < HOLD_DIVISOR * 2:
        raise ValueError(f"need at least {HOLD_DIVISOR * 2} families, found {len(keys)}")
    rng = np.random.default_rng(seed)
    order = [keys[int(index)] for index in rng.permutation(len(keys))]
    n_hold = len(keys) // HOLD_DIVISOR
    hold = order[:n_hold]
    train = order[n_hold:]
    if set(hold) & set(train) or len(hold) + len(train) != len(keys):
        raise RuntimeError("the family split overlaps or drops a family")
    return {
        "seed": seed,
        "hold_divisor": HOLD_DIVISOR,
        "n_families": len(keys),
        "train_families": train,
        "holdout_families": hold,
    }
