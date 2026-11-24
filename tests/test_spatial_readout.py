"""Locks the spatial readout, the 5° ranking loss, and the family split. No data and no training."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smoothie.data.spatial_split import split_families  # noqa: E402
from smoothie.engine.spatial_objective import (  # noqa: E402
    BATCH,
    EPOCHS,
    TEMPERATURE,
    adjacent_views,
    family_mean_delta,
    pair_ranking_loss,
    update_steps,
)
from smoothie.models.spatial_readout import PATCHES, RANK, WIDTH, SpatialReadout, normalized_attention_entropy  # noqa: E402


class SpatialReadoutTests(unittest.TestCase):
    def test_initialization_matches_the_cls_and_caps_the_patch_residual(self) -> None:
        model = SpatialReadout()
        self.assertEqual(model.trainable_parameter_count(), 4 * WIDTH * RANK)
        self.assertEqual(int(torch.count_nonzero(model.up.weight)), 0)
        cls = torch.randn(4, WIDTH)
        patches = torch.randn(4, PATCHES, WIDTH)
        with torch.no_grad():
            output, weights = model(cls, patches)
        self.assertTrue(torch.allclose(output, F.normalize(cls, dim=-1), atol=1e-6))
        self.assertTrue(torch.allclose(weights.sum(dim=-1), torch.ones(4), atol=1e-5))
        with torch.no_grad():
            model.up.weight.fill_(2.0)
            model.down.weight.fill_(2.0)
            delta, _weights = model.residual(cls, patches)
        self.assertTrue(torch.all(delta.norm(dim=-1) <= 0.1 + 1e-5))

    def test_other_parameters_receive_gradient_after_up_opens(self) -> None:
        model = SpatialReadout()
        cls = torch.randn(2, WIDTH)
        patches = torch.randn(2, PATCHES, WIDTH)
        initial, _weights = model(cls, patches)
        self.assertTrue(torch.allclose(initial, F.normalize(cls, dim=-1), atol=1e-6))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        initial[:, 0].sum().backward()
        self.assertGreater(float(model.up.weight.grad.norm()), 0.0)
        self.assertEqual(float(model.query.weight.grad.norm()), 0.0)
        self.assertEqual(float(model.key.weight.grad.norm()), 0.0)
        self.assertEqual(float(model.down.weight.grad.norm()), 0.0)
        optimizer.step()
        self.assertGreater(float(model.up.weight.norm()), 0.0)
        model.zero_grad(set_to_none=True)
        model(cls, patches)[0][:, 0].sum().backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(float(parameter.grad.norm()), 0.0, name)

    def test_uniform_attention_is_detectable(self) -> None:
        uniform = torch.full((3, PATCHES), 1.0 / PATCHES)
        peaked = torch.zeros(3, PATCHES)
        peaked[:, 0] = 1.0
        self.assertTrue(torch.allclose(normalized_attention_entropy(uniform), torch.ones(3), atol=1e-5))
        self.assertTrue(torch.all(normalized_attention_entropy(peaked) < 0.95))

    def test_loss_uses_the_worse_view_of_the_pair(self) -> None:
        query = torch.tensor([[1.0, 0.0, 0.0]])
        pair = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        gallery = torch.tensor([[0.0, 0.0, 1.0]])
        allowed = torch.ones(1, 1, dtype=torch.bool)
        loss = pair_ranking_loss(query, pair, gallery, allowed)
        expected = F.softplus(torch.tensor(0.0 / TEMPERATURE))
        self.assertTrue(torch.allclose(loss, expected, atol=1e-5))
        easy = torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
        self.assertLess(float(pair_ranking_loss(query, easy, gallery, allowed)), float(loss))

    def test_five_degree_pairs_skip_roi_and_large_steps(self) -> None:
        pairs = adjacent_views([0, 1, 2, 9, 10], closed=False)
        self.assertIn((0, 1), pairs)
        self.assertIn((1, 2), pairs)
        self.assertNotIn((8, 9), pairs)
        self.assertNotIn((9, 10), pairs)
        self.assertNotIn((0, 2), pairs)

    def test_split_is_family_disjoint_and_budget_follows_the_query_count(self) -> None:
        keys = [f"family-{index}" for index in range(20)]
        first = split_families(keys)
        second = split_families(list(reversed(keys)))
        self.assertEqual(first, second)
        self.assertEqual(len(first["holdout_families"]), 4)
        self.assertEqual(set(first["holdout_families"]) & set(first["train_families"]), set())
        self.assertEqual(update_steps(640), EPOCHS * (640 // BATCH))
        self.assertEqual(update_steps(641), EPOCHS * 11)

    def test_bootstrap_weights_each_family_once(self) -> None:
        left = np.array([0.0, 0.0, 1.0])
        right = np.array([1.0, 1.0, 1.0])
        result = family_mean_delta(left, right, ["a", "a", "b"], np.random.default_rng(0))
        self.assertEqual(result["families"], 2)
        self.assertAlmostEqual(result["point"], 0.5)


if __name__ == "__main__":
    unittest.main()
