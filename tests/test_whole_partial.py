"""CPU checks for the partial-view classifier and the fixed shift. No training."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from pilot_constrained_whole import five_degree_hinge  # noqa: E402
from pilot_whole_partial import pair_cross_entropy, shift_white, spin_logits  # noqa: E402


class WholePartialTest(unittest.TestCase):
    def test_logits_are_normalized_dots_over_temperature(self):
        weight = torch.tensor([[3.0, 0.0], [0.0, 4.0]])
        features = torch.tensor([[1.0, 0.0]])
        logits = spin_logits(weight, features)
        self.assertAlmostEqual(float(logits[0, 0]), 10.0, places=5)
        self.assertAlmostEqual(float(logits[0, 1]), 0.0, places=5)

    def test_both_views_have_equal_weight(self):
        left = torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        right = torch.tensor([[0.0, 2.0, 0.0], [2.0, 0.0, 0.0]])
        target = torch.tensor([0, 1])
        loss = pair_cross_entropy(left, right, target)
        expected = 0.5 * (torch.nn.functional.cross_entropy(left, target) + torch.nn.functional.cross_entropy(right, target))
        self.assertAlmostEqual(float(loss), float(expected), places=6)

    def test_hinge_is_one_sided_around_the_frozen_target(self):
        same = torch.tensor([[1.0, 0.0]])
        apart = torch.tensor([[0.0, 1.0]])
        inactive = five_degree_hinge(same, same, torch.tensor([0.2]))
        self.assertEqual(float(inactive), 0.0)
        active = five_degree_hinge(same, apart, torch.tensor([0.2]))
        self.assertAlmostEqual(float(active), 1.0 - 0.95 * 0.2, places=5)
        left = torch.nn.Parameter(same.clone())
        loss = five_degree_hinge(torch.nn.functional.normalize(left, dim=-1), same, torch.tensor([0.2]))
        loss.backward()
        self.assertIsNotNone(left.grad)
        self.assertEqual(int(torch.count_nonzero(left.grad)), 0)

    def test_shift_fills_the_vacated_edge_with_white(self):
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        image[0, 0] = (1, 2, 3)
        moved = shift_white(image, 1, 0)
        self.assertTrue(np.array_equal(moved[0, 1], np.array([1, 2, 3], dtype=np.uint8)))
        self.assertTrue(np.all(moved[0, 0] == 255))


if __name__ == "__main__":
    unittest.main()
