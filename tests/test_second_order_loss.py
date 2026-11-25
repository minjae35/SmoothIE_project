"""Geometry of the second-order terms. No images and no training."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from smoothie.metrics.trajectory import circle_points, contract_points
from smoothie.models.second_order import second_order_terms


def _batch(points: np.ndarray) -> torch.Tensor:
    return torch.tensor(points, dtype=torch.float32).unsqueeze(0)


class SecondOrderLossTest(unittest.TestCase):
    def test_equal_curve_has_no_direction_or_speed_penalty(self):
        points = circle_points([5, 5, 5, 5])
        terms = second_order_terms(_batch(points), _batch(points))
        self.assertGreater(float(terms["fine_angle"]), 0.05)
        self.assertAlmostEqual(float(terms["direction"]), 0.0, places=5)
        self.assertAlmostEqual(float(terms["speed"]), 0.0, places=5)
        self.assertAlmostEqual(float(terms["anchor"]), 0.0, places=5)
        self.assertAlmostEqual(float(terms["keep"]), 0.0, places=5)

    def test_alternating_speed_penalizes_ratio_not_direction(self):
        points = circle_points([2, 8, 2, 8])
        terms = second_order_terms(_batch(points), _batch(points))
        self.assertAlmostEqual(float(terms["direction"]), 0.0, places=5)
        self.assertGreater(float(terms["speed"]), 1.0)

    def test_reversed_step_penalizes_direction(self):
        points = circle_points([8, -2, 8, -2])
        terms = second_order_terms(_batch(points), _batch(points))
        self.assertGreater(float(terms["direction"]), 1.0)

    def test_contraction_hits_the_chord_floor(self):
        points = circle_points([5, 5, 5, 5])
        padded = np.concatenate([points, np.zeros((len(points), 1))], axis=1)
        terms = second_order_terms(_batch(contract_points(points)), _batch(padded))
        self.assertGreater(float(terms["keep"]), 0.0)
        self.assertGreater(float(terms["anchor"]), 0.0)

    def test_far_pair_stays_quiet_inside_the_band_and_fires_outside_it(self):
        left = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        same = left.clone()
        shrunk = torch.tensor([[1.0, 0.0], [0.95, 0.3122]])
        quiet = second_order_terms(_batch(circle_points([5, 5, 5, 5])), _batch(circle_points([5, 5, 5, 5])), left.unsqueeze(0), same.unsqueeze(0))
        loud = second_order_terms(_batch(circle_points([5, 5, 5, 5])), _batch(circle_points([5, 5, 5, 5])), left.unsqueeze(0), shrunk.unsqueeze(0))
        self.assertAlmostEqual(float(quiet["far"]), 0.0, places=4)
        self.assertGreater(float(loud["far"]), 0.0)

    def test_direction_gradient_is_finite_on_a_kink(self):
        student = _batch(circle_points([8, -2, 8, -2])).requires_grad_(True)
        reference = student.detach().clone()
        terms = second_order_terms(student, reference)
        terms["direction"].backward()
        self.assertIsNotNone(student.grad)
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertGreater(float(student.grad.norm()), 0.0)


if __name__ == "__main__":
    unittest.main()
