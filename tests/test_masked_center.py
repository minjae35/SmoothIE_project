import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smoothie.data.masked_center_split import (  # noqa: E402
    build_schedule,
    choose_families,
    family_key,
    group_families,
    leakage_issues,
)
from smoothie.engine.masked_center import (  # noqa: E402
    FIXED_INITIAL,
    blend_from_neighbor_weights,
    fit_global_weights,
    learning_rate,
    pairwise_distances,
    prediction_loss,
    window_neighbors,
)
from smoothie.models.masked_center import MaskedCenterMLP  # noqa: E402


class MaskedCenterTest(unittest.TestCase):
    def test_window_does_not_bridge_a_gap_or_wrap_an_open_spin(self):
        available = {0, 1, 2, 4}
        self.assertIsNone(window_neighbors(2, closed=True, available=available))
        self.assertEqual(window_neighbors(2, closed=False, available={0, 1, 2, 3, 4}), (0, 1, 3, 4))
        self.assertIsNone(window_neighbors(0, closed=False, available={70, 71, 0, 1, 2}))
        self.assertEqual(window_neighbors(0, closed=True, available={70, 71, 0, 1, 2}), (70, 71, 1, 2))
        self.assertIsNone(window_neighbors(9, closed=True, available=set(range(72))))

    def test_initial_weights_match_the_fixed_neighbor_blend(self):
        torch.manual_seed(0)
        model = MaskedCenterMLP()
        self.assertEqual(model.trainable_parameter_count(), 180)
        distances = torch.zeros(8, 6)
        weights = model(distances)
        self.assertTrue(torch.allclose(weights, torch.full_like(weights, 0.25)))
        blend = blend_from_neighbor_weights(np.full(4, 0.25))
        self.assertTrue(np.allclose(blend, FIXED_INITIAL))

    def test_center_is_not_an_mlp_input_and_loss_uses_the_mixture(self):
        torch.manual_seed(0)
        model = MaskedCenterMLP()
        neighbors = torch.nn.functional.normalize(torch.randn(5, 4, 768), dim=-1)
        center = torch.nn.functional.normalize(torch.randn(5, 768), dim=-1)
        distances = torch.stack(
            [torch.tensor(pairwise_distances(neighbors[index].numpy()), dtype=torch.float32) for index in range(5)]
        )
        weights = model(distances)
        loss = prediction_loss(neighbors, weights, center)
        mixture = (weights.detach().unsqueeze(-1) * neighbors).sum(dim=1)
        expected = (mixture - center).square().sum(dim=-1).mean()
        self.assertTrue(torch.allclose(loss, expected))
        self.assertEqual(tuple(model.fc1.weight.shape), (16, 6))

    def test_family_split_keeps_brand_model_type_together(self):
        records = {
            "aaaa": {"spin_id": "aaaa", "brands": ["stone & beam"], "numbers": ["72710-050"], "types": ["BED"], "items": ["A"], "split": "train"},
            "bbbb": {"spin_id": "bbbb", "brands": ["stone & beam"], "numbers": ["72710-050"], "types": ["BED"], "items": ["B"], "split": "train"},
            "cccc": {"spin_id": "cccc", "brands": ["rivet"], "numbers": ["72710-050"], "types": ["BED"], "items": ["C"], "split": "train"},
        }
        self.assertEqual(family_key(records["aaaa"]), family_key(records["bbbb"]))
        self.assertNotEqual(family_key(records["aaaa"]), family_key(records["cccc"]))
        families = group_families(records)
        self.assertEqual(len(families), 2)
        extra = {
            f"{index:04x}": {
                "spin_id": f"{index:04x}",
                "brands": [f"brand{index}"],
                "numbers": [f"model{index}"],
                "types": ["CHAIR"],
                "items": [f"item{index}"],
                "split": "train",
            }
            for index in range(240)
        }
        extra.update(records)
        grouped = group_families(extra)
        split = choose_families(grouped, seed=0)
        self.assertEqual(len(split["holdout_families"]), 48)
        self.assertEqual(len(split["fit_families"]), 192)
        self.assertFalse(set(split["fit_families"]) & set(split["holdout_families"]))
        self.assertEqual(leakage_issues(extra, split), [])

    def test_schedule_uses_distinct_families_and_reports_the_mixture(self):
        families = [f"f{index:03d}" for index in range(192)]
        pairs = {
            family: {"near": [(family, 0, 1), (family, 2, 3)], "mid": [(family, 4, 6)]}
            for family in families
        }
        schedule = build_schedule(families, pairs, steps=5, batch_families=64, seed=0)
        self.assertEqual(len(schedule["family"]), 320)
        self.assertGreater(schedule["near_fraction"], 0.75)
        for start in range(0, 320, 64):
            self.assertEqual(len(set(schedule["family"][start : start + 64].tolist())), 64)

    def test_learning_rate_and_global_simplex(self):
        self.assertAlmostEqual(learning_rate(0), 1e-3 / 50)
        self.assertAlmostEqual(learning_rate(49), 1e-3)
        self.assertAlmostEqual(learning_rate(999), 1e-4)
        generator = np.random.default_rng(0)
        neighbors = generator.normal(size=(32, 4, 768))
        centers = neighbors[:, 0].copy()
        fit = fit_global_weights(neighbors, centers)
        self.assertAlmostEqual(sum(fit["weights"]), 1.0, places=6)
        self.assertTrue(all(weight >= -1e-8 for weight in fit["weights"]))
        self.assertGreater(fit["weights"][0], 0.9)
        self.assertLess(fit["loss"], fit["uniform_loss"])


if __name__ == "__main__":
    unittest.main()
