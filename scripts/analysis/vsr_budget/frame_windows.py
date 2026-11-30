"""Select five-frame windows with evenly spaced source timestamps."""

import numpy as np


def valid_windows(sampled, step):
    sampled = np.asarray(sampled)
    edges = np.diff(sampled)
    good = (edges > 0) & (np.abs(edges - step) <= max(0.01 * step, 1))
    centers = np.arange(4, len(sampled) - 4)
    return centers[np.all(good[centers[:, None] + np.arange(-2, 2)], axis=1)]
