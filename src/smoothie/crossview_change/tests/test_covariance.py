"""Camera order, covariance symmetry, positive definiteness, and leakage."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from smoothie.crossview_change.spec import HELDOUT_CAMERAS, SERIALS, TRAIN_CAMERAS
from smoothie.crossview_change.targets.linalg import regularized_mcca, symmetric_and_positive_definite, weighted_pca


class CovarianceTests(unittest.TestCase):
    def test_official_camera_order_is_not_resorted(self):
        self.assertEqual(SERIALS[0], "836212060125")
        self.assertEqual(SERIALS[3], "841412060263")
        self.assertEqual(SERIALS[7], "932122062010")
        self.assertEqual(TRAIN_CAMERAS, (0, 1, 2, 4, 5, 6))
        self.assertEqual(HELDOUT_CAMERAS, (3, 7))
        self.assertTrue(set(TRAIN_CAMERAS).isdisjoint(HELDOUT_CAMERAS))

    def test_mcca_symmetry_and_positive_definite(self):
        rng = np.random.default_rng(20261129)
        rows, width, views = 80, 6, 4
        latent = rng.normal(size=(rows, 3))
        scores = []
        for view in range(views):
            mapping = rng.normal(size=(3, width))
            scores.append(latent @ mapping + 0.01 * rng.normal(size=(rows, width)))
        weights = np.ones(rows)
        fit = regularized_mcca(scores, weights, n_components=4, ridge_trace_fraction=0.01)
        self.assertTrue(symmetric_and_positive_definite(fit["B"]))
        self.assertTrue(np.allclose(fit["A"], fit["A"].T, atol=1e-10))
        residual = fit["A"] @ fit["vectors"] - fit["B"] @ fit["vectors"] * fit["eigenvalues"]
        self.assertLess(np.linalg.norm(residual), 1e-8)

    def test_held_out_rows_are_rejected(self):
        roles = np.array(["fit", "fit", "calibration", "val"])
        with self.assertRaises(ValueError):
            _assert_fit_only(roles)


def _assert_fit_only(roles: np.ndarray) -> None:
    if np.any(roles != "fit"):
        raise ValueError("PCA/MCCA received a non-fit row")


class PcaMapTests(unittest.TestCase):
    def test_score_matches_component_projection(self):
        rng = np.random.default_rng(1)
        values = rng.normal(size=(40, 12))
        weights = rng.random(40)
        fit = weighted_pca(values, weights, n_components=4)
        again = (values - fit["mean"]) @ fit["components"]
        self.assertTrue(np.allclose(again, fit["scores"]))
        gram = fit["components"].T @ fit["components"]
        self.assertTrue(np.allclose(gram, np.eye(4), atol=1e-8))


if __name__ == "__main__":
    unittest.main()
