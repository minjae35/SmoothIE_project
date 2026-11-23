"""Each frame keeps the window centered on itself."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smoothie.engine.sequence_readout import CENTER, WIDTH, centered_readouts, centered_starts  # noqa: E402
from smoothie.models.temporal_readout import quadratic_center_weights  # noqa: E402


class SequenceReadoutTest(unittest.TestCase):
    def test_adjacent_frames_do_not_share_a_window(self):
        starts = dict(centered_starts(20))
        self.assertEqual(starts[8], 0)
        self.assertEqual(starts[9], 1)
        self.assertNotIn(7, starts)
        self.assertNotIn(13, starts)
        features = np.arange(20 * 4, dtype=np.float64).reshape(20, 4)
        weights = quadratic_center_weights()
        output, valid = centered_readouts(features, weights, weights)
        self.assertTrue(valid[8] and valid[9] and valid[12] and not valid[7] and not valid[13])
        self.assertFalse(np.allclose(output["learned"][8], output["learned"][9]))
        window = features[0:WIDTH]
        window = window / np.linalg.norm(window, axis=1, keepdims=True)
        manual = weights @ window
        manual = manual / np.linalg.norm(manual)
        self.assertLess(float(np.max(np.abs(output["learned"][CENTER] - manual))), 1e-8)
        self.assertTrue(np.allclose(output["learned"][8], output["quadratic"][8]))


if __name__ == "__main__":
    unittest.main()
