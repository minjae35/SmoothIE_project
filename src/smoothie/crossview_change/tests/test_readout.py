"""The video-probe weight is (class, feature) and both prediction paths must agree."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from smoothie.crossview_change.eval.readout import fit_adam_linear, predict_linear


class ReadoutTests(unittest.TestCase):
    def test_train_prediction_matches_validation_orientation(self):
        generator = np.random.default_rng(0)
        features = generator.normal(size=(40, 7)).astype(np.float32)
        labels = generator.integers(0, 4, size=40)
        model = fit_adam_linear(features, labels, 4, epochs=2, batch_size=8, device="cpu")
        expected = predict_linear(features, model, device="cpu")
        self.assertEqual(tuple(model["prediction_train"].shape), (40,))
        self.assertTrue(np.array_equal(model["prediction_train"], expected))


if __name__ == "__main__":
    unittest.main()
