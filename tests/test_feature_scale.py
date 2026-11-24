"""Checks for the fixed MA-5 feature-scale pilot. No dataset is read."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smoothie.engine.feature_scale import (
    assert_positive_separated,
    build_ranking_schedule,
    hard_negative_index,
    positive_candidates,
    ranking_loss,
    window_frames,
)
from smoothie.models.feature_scale import FeatureScale


class FeatureScaleTests(unittest.TestCase):
    def test_gap_is_not_bridged_and_queries_may_overlap(self) -> None:
        available = {0, 1, 2, 3, 4}
        self.assertIsNone(window_frames(2, closed=False, available=available - {3}))
        self.assertIsNone(window_frames(0, closed=False, available=set(range(72))))
        wrapped = window_frames(0, closed=True, available=set(range(72)) - {9, 27, 45, 63})
        self.assertEqual(wrapped, frozenset({70, 71, 0, 1, 2}))
        windows = {
            0: frozenset({70, 71, 0, 1, 2}),
            1: frozenset({71, 0, 1, 2, 3}),
            20: frozenset({18, 19, 20, 21, 22}),
        }
        candidates = positive_candidates(windows[0], windows[1], windows)
        self.assertEqual(candidates, [20])
        assert_positive_separated(windows[0], windows[1], windows[20])
        with self.assertRaises(RuntimeError):
            assert_positive_separated(windows[0], windows[1], windows[0])

    def test_initial_scale_matches_moving_average(self) -> None:
        torch.manual_seed(0)
        model = FeatureScale()
        self.assertEqual(model.trainable_parameter_count(), 768)
        base = torch.nn.functional.normalize(torch.randn(6, 768), dim=-1)
        with torch.no_grad():
            output = model(base)
            scales = model.scales()
        self.assertTrue(torch.allclose(scales, torch.ones_like(scales)))
        self.assertTrue(torch.allclose(output, base, atol=1e-6))
        left = output @ output.T
        right = base @ base.T
        self.assertTrue(torch.equal(torch.argsort(-left, dim=1), torch.argsort(-right, dim=1)))

    def test_loss_is_symmetric_and_gradient_stays_on_scales(self) -> None:
        model = FeatureScale()
        generator = torch.Generator().manual_seed(0)
        bases = torch.nn.functional.normalize(torch.randn(4, 4, 768, generator=generator), dim=-1)
        query = model(bases[0])
        partner = model(bases[1])
        positive = model(bases[2])
        gallery = model(bases[3])
        index = hard_negative_index(query.detach(), partner.detach(), gallery.detach())
        self.assertTrue(torch.all(index != torch.arange(4)))
        negative = gallery[index]
        loss = ranking_loss(query, partner, positive, negative)
        swapped = ranking_loss(partner, query, positive, negative)
        self.assertTrue(torch.allclose(loss, swapped))
        loss.backward()
        self.assertEqual(list(model.parameters()), [model.a])
        self.assertTrue(torch.isfinite(model.a.grad).all())
        self.assertGreater(float(model.a.grad.norm()), 0.0)

    def test_schedule_keeps_families_distinct_and_separated(self) -> None:
        families = [f"f{index}" for index in range(80)]
        near = {}
        mid = {}
        candidates = {}
        windows = {azimuth: frozenset(range(azimuth, azimuth + 5)) for azimuth in (0, 10, 20)}
        for family in families:
            near[family] = [[family, 0, 10]]
            mid[family] = [[family, 0, 20]] if family != "f0" else []
            candidates[(family, 0, 10)] = [20]
            candidates[(family, 0, 20)] = [10]
            assert_positive_separated(windows[0], windows[10], windows[20])
        schedule = build_ranking_schedule(families, near, mid, candidates, steps=5, batch_families=64, seed=0)
        self.assertEqual(len(schedule["family"]), 320)
        self.assertGreater(schedule["near_fraction"], 0.75)
        for start in range(0, 320, 64):
            self.assertEqual(len(set(schedule["family"][start : start + 64].tolist())), 64)
        self.assertTrue(np.all(schedule["positive"] != schedule["query"]))
        self.assertGreaterEqual(schedule["draws_per_family_min"], 0)
        self.assertLessEqual(schedule["draws_per_family_max"] - schedule["draws_per_family_min"], 5)


if __name__ == "__main__":
    unittest.main()
