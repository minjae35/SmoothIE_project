"""Target PSD, unit diagonal, and the observation-distance floor."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from smoothie.crossview_change.targets.linalg import (
    kernel_features,
    scale_directions,
    squared_distance_from_gram,
    target_kernel,
    weighted_pca,
)


def _unit(rows: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.maximum(norm, 1e-8)


class KernelTests(unittest.TestCase):
    def test_kernel_and_distance_floor(self):
        rng = np.random.default_rng(20261129)
        codes = rng.normal(size=(12, 5))
        shared = kernel_features(codes)
        observation = _unit(rng.normal(size=(12, 8)))
        alpha = 0.4
        kernel = target_kernel(observation, shared, alpha)
        self.assertLess(np.max(np.abs(np.diag(kernel) - 1.0)), 1e-8)
        eigenvalues = np.linalg.eigvalsh(kernel)
        self.assertGreater(np.min(eigenvalues), -1e-8)
        distance = squared_distance_from_gram(kernel)
        observed = squared_distance_from_gram(observation @ observation.T)
        self.assertTrue(np.all(distance + 1e-8 >= (1.0 - alpha) * observed))
        self.assertTrue(np.all(distance + 1e-8 >= 0.5 * observed))

    def test_backprojection_matches_score_projection(self):
        rng = np.random.default_rng(2)
        views, rows, dim, width = 3, 30, 16, 4
        values = [rng.normal(size=(rows, dim)) for _ in range(views)]
        weights = np.ones(rows)
        fits = [weighted_pca(block, weights, width) for block in values]
        scores = [fit["scores"] for fit in fits]
        from smoothie.crossview_change.targets.linalg import regularized_mcca

        mcca = regularized_mcca(scores, weights, n_components=3)
        scaled = scale_directions([fit["components"] for fit in fits], mcca["vectors"], scores, weights, 0.0)
        for view in range(views):
            centered = values[view] - fits[view]["mean"]
            mapped = centered @ scaled["directions"][view]
            self.assertTrue(np.allclose(mapped, scaled["projected"][view], atol=1e-8))


if __name__ == "__main__":
    unittest.main()
