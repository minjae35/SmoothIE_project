"""Checks for the CLS residual adapter and catalog ranking loss. No dataset is read."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smoothie.engine.catalog_rank import (  # noqa: E402
    angle_pairs,
    best_view_cosine,
    catalog_ranking_loss,
    circular_separation,
    masked_max_cosine,
)
from smoothie.models.residual_adapter import MAX_DELTA, RANK, ResidualAdapter  # noqa: E402


class ResidualAdapterTests(unittest.TestCase):
    def test_initialization_is_identity_and_small(self) -> None:
        model = ResidualAdapter()
        self.assertEqual(model.trainable_parameter_count(), 2 * 768 * RANK)
        self.assertTrue(torch.count_nonzero(model.up.weight) == 0)
        base = torch.nn.functional.normalize(torch.randn(6, 768), dim=-1)
        with torch.no_grad():
            output = model(base)
            residual = model.residual(base)
        self.assertTrue(torch.allclose(output, base, atol=1e-6))
        self.assertTrue(torch.allclose(residual, torch.zeros_like(residual)))

    def test_residual_norm_stays_inside_the_cap(self) -> None:
        model = ResidualAdapter()
        with torch.no_grad():
            model.down.weight.fill_(3.0)
            model.up.weight.fill_(3.0)
            base = torch.nn.functional.normalize(torch.randn(5, 768), dim=-1)
            residual = model.residual(base)
            output = model(base)
        norms = residual.norm(dim=-1)
        self.assertTrue(torch.all(norms <= MAX_DELTA + 1e-5))
        self.assertTrue(torch.all(torch.isfinite(output)))
        self.assertTrue(torch.allclose(output.norm(dim=-1), torch.ones(5), atol=1e-5))
        shift = (output - base).norm(dim=-1)
        self.assertTrue(torch.all(shift <= MAX_DELTA + 1e-4))

    def test_gradient_reaches_both_projections(self) -> None:
        model = ResidualAdapter()
        base = torch.nn.functional.normalize(torch.randn(4, 768), dim=-1)
        loss = model(base).square().mean()
        loss.backward()
        self.assertIsNotNone(model.down.weight.grad)
        self.assertIsNotNone(model.up.weight.grad)
        self.assertTrue(torch.isfinite(model.down.weight.grad).all())
        self.assertGreater(float(model.up.weight.grad.norm()), 0.0)

    def test_only_the_matching_view_receives_the_positive_gradient(self) -> None:
        query = torch.tensor([[1.0, 0.0, 0.0]])
        views = torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]], requires_grad=True)
        best_view_cosine(query, views).backward()
        self.assertAlmostEqual(float(views.grad[0, 0].abs().sum()), 0.0)
        self.assertAlmostEqual(float(views.grad[0, 2].abs().sum()), 0.0)
        self.assertGreater(float(views.grad[0, 1].abs().sum()), 0.0)

    def test_negative_mask_ignores_the_same_family(self) -> None:
        query = torch.tensor([[1.0, 0.0]])
        gallery = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
        allowed = torch.tensor([[False, True, True]])
        score = masked_max_cosine(query, gallery, allowed)
        self.assertAlmostEqual(float(score), 0.6, places=5)
        blocked = torch.zeros(1, 3, dtype=torch.bool)
        blocked[0, 1] = True
        self.assertAlmostEqual(float(masked_max_cosine(query, gallery, blocked)), 0.0, places=5)

    def test_loss_is_finite_and_uses_temperature(self) -> None:
        query = torch.nn.functional.normalize(torch.randn(3, 8), dim=-1)
        own = torch.nn.functional.normalize(torch.randn(3, 4, 8), dim=-1)
        gallery = torch.nn.functional.normalize(torch.randn(6, 8), dim=-1)
        allowed = torch.ones(3, 6, dtype=torch.bool)
        allowed[:, 0] = False
        loss = catalog_ranking_loss(query, own, gallery, allowed)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss), 0.0)

    def test_closed_spin_counts_each_five_degree_pair_once(self) -> None:
        self.assertEqual(circular_separation(0, 71, closed=True), 1)
        self.assertEqual(circular_separation(0, 71, closed=False), 71)
        self.assertEqual(circular_separation(0, 4, closed=True), 4)
        self.assertEqual(circular_separation(0, 18, closed=True), 18)
        pairs = angle_pairs(range(72), closed=True, steps=1)
        self.assertEqual(len(pairs), 72)
        self.assertEqual(len(angle_pairs(range(72), closed=True, steps=4)), 72)
        self.assertEqual(len(angle_pairs(range(72), closed=True, steps=18)), 72)
        self.assertEqual(len(angle_pairs(range(72), closed=False, steps=1)), 71)


if __name__ == "__main__":
    unittest.main()
