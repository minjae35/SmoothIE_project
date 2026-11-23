"""Relational readout: init, mask, split, nonlocal partner, and the pilot gates."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smoothie.data.relational_split import (  # noqa: E402
    assign_nonlocal,
    build_schedule,
    choose_split,
    leakage_issues,
    pair_at,
    pick_nonlocal,
    select_bank,
)
from smoothie.engine.relational_eval import compare_locality, judge_pilot, paired_bootstrap  # noqa: E402
from smoothie.engine.relational_objective import (  # noqa: E402
    bank_keep,
    learning_rate,
    relational_loss,
)
from smoothie.models.residual_readout import ResidualReadout  # noqa: E402


def _unit_rows(count: int, dim: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(count, dim, generator=generator), dim=-1)


class ResidualReadoutTest(unittest.TestCase):
    def test_init_matches_frozen_and_clips_the_residual(self):
        torch.manual_seed(0)
        model = ResidualReadout()
        self.assertEqual(model.trainable_parameter_count(), 196608)
        self.assertIsNone(model.fc1.bias)
        self.assertIsNone(model.fc2.bias)
        self.assertEqual(float(model.fc2.weight.detach().abs().max()), 0.0)
        unit = _unit_rows(5, 768, 1)
        output = model(unit)
        self.assertTrue(torch.allclose(output, unit, atol=1e-6))
        with torch.no_grad():
            model.fc2.weight.add_(3.0)
        residual = model.residual(unit)
        norms = torch.linalg.vector_norm(residual, dim=-1)
        self.assertTrue(torch.all(norms <= 0.1 + 1e-6))

    def test_preserve_is_zero_and_temporal_can_move_w2(self):
        torch.manual_seed(0)
        model = ResidualReadout(dim=16, hidden=4)
        frozen_i = _unit_rows(4, 16, 2)
        frozen_j = _unit_rows(4, 16, 3)
        bank = _unit_rows(9, 16, 4)
        keep = torch.ones(4, 9, dtype=torch.bool)
        keep[:, :2] = False
        student_i = model(frozen_i)
        student_j = model(frozen_j)
        _loss, terms = relational_loss(student_i, student_j, frozen_i, frozen_j, bank, keep, tau=0.1, mix=0.25)
        self.assertLess(float(terms["preserve"]), 1e-6)
        self.assertGreater(float(terms["temporal"]), 0.0)
        terms["temporal"].backward()
        self.assertGreater(float(model.fc2.weight.grad.abs().sum()), 0.0)
        self.assertLess(float(model.fc1.weight.grad.abs().sum()), 1e-5)

    def test_teacher_and_student_share_the_group_mask(self):
        frozen = _unit_rows(2, 8, 5)
        bank = _unit_rows(5, 8, 6)
        groups = torch.tensor([0, 1])
        bank_groups = torch.tensor([0, 0, 1, 2, 3])
        keep = bank_keep(groups[:1], bank_groups)
        self.assertEqual(keep.tolist(), [[False, False, True, True, True]])
        log_probs = torch.nn.functional.log_softmax(frozen[:1] @ bank.T / 0.1, dim=-1)
        masked = torch.nn.functional.log_softmax(
            (frozen[:1] @ bank.T / 0.1).masked_fill(~keep, torch.finfo(torch.float32).min),
            dim=-1,
        )
        self.assertLess(float(masked[0, 0]), -1e4)
        self.assertFalse(torch.allclose(log_probs, masked))


class SplitAndControlTest(unittest.TestCase):
    def test_split_drops_used_groups_and_rejects_a_shared_listing(self):
        ids = [f"g{index:03d}" for index in range(20)]
        excluded = {ids[0], ids[1]}
        split = choose_split(ids, excluded, seed=0, n_fit=6, n_hold=4)
        chosen = set(split["fit_groups"]) | set(split["holdout_groups"])
        self.assertTrue(chosen.isdisjoint(excluded))
        self.assertTrue(set(split["fit_groups"]).isdisjoint(split["holdout_groups"]))
        meta = {
            group: {"split": "train", "spin_ids": [group], "listing_ids": [f"L{group}"]}
            for group in split["fit_groups"] + split["holdout_groups"]
        }
        self.assertEqual(leakage_issues(meta, split["fit_groups"], split["holdout_groups"], split["fit_groups"]), [])
        meta[split["holdout_groups"][0]]["listing_ids"] = meta[split["fit_groups"][0]]["listing_ids"]
        self.assertTrue(leakage_issues(meta, split["fit_groups"], split["holdout_groups"], split["fit_groups"]))

    def test_schedule_is_group_uniform_and_nonlocal_tracks_distance(self):
        groups = [f"g{index}" for index in range(8)]
        catalog = {}
        for index, group in enumerate(groups):
            catalog[group] = {
                "near": [[0, 1], [1, 2], [2, 3], [3, 4]],
                "mid": [[0, 2], [2, 4]],
                "passed": list(range(12)),
            }
        schedule = build_schedule(groups, catalog, steps=6, batch_groups=4, seed=0)
        self.assertEqual(len(schedule["group"]), 24)
        self.assertLessEqual(schedule["draws_per_group_max"] - schedule["draws_per_group_min"], 1)
        self.assertGreater(schedule["near_fraction"], 0.7)
        for start in range(0, 24, 4):
            self.assertEqual(len(set(schedule["group"][start : start + 4].tolist())), 4)
        pair, kind, substituted = pair_at(catalog["g0"]["near"], catalog["g0"]["mid"], 4)
        self.assertEqual(kind, "mid")
        self.assertFalse(substituted)
        vectors = {}
        base = np.zeros(4, dtype=np.float64)
        base[0] = 1.0
        for azimuth in range(12):
            vector = base.copy()
            vector[1] = azimuth / 100.0
            vectors[azimuth] = vector / np.linalg.norm(vector)
        # A 20° view is farther than the 5° partner, and the smaller gap wins.
        pick = pick_nonlocal(0, 1, list(range(12)), vectors)
        self.assertIsNotNone(pick)
        self.assertIn(pick["offset"], (4, 18))
        packed = {group: vectors for group in groups}
        assigned = assign_nonlocal(schedule, catalog, packed)
        self.assertEqual(assigned["coverage"], 1.0)
        self.assertTrue(np.all(assigned["nonlocal"] >= 0))
        self.assertEqual(assigned["group"].tolist(), schedule["group"].tolist())

    def test_bank_ignores_holdout_and_is_fixed(self):
        fit = ["a", "b"]
        passed = {"a": list(range(10)), "b": list(range(10, 20))}
        first = select_bank(fit, passed, seed=0, n_views=8)
        second = select_bank(fit, passed, seed=0, n_views=8)
        self.assertEqual(first, second)
        self.assertEqual(len(first["a"]), 8)
        self.assertTrue(set(first["a"]).isdisjoint(first["b"]))


class DecisionTest(unittest.TestCase):
    def test_gates_and_locality_use_the_fixed_cutoffs(self):
        frozen = {"d5": 0.02, "normalized_effective_rank": 0.1, "mean_variance": 0.001, "cross_cosine": 0.2}
        learned = {"d5": 0.018, "normalized_effective_rank": 0.095, "mean_variance": 0.00095, "cross_cosine": 0.21}
        groups = {f"g{index}": {"mean": 0.02} for index in range(10)}
        moved = {f"g{index}": {"mean": 0.018} for index in range(10)}
        bootstrap = paired_bootstrap(groups, moved, seed=0, draws=200)
        decision = judge_pilot(frozen, learned, bootstrap, fit_ratio=0.9)
        self.assertEqual(decision["verdict"], "pass")
        self.assertLessEqual(decision["d5_ratio"], 0.95)
        collapsed = dict(learned, normalized_effective_rank=0.05, mean_variance=0.0004, cross_cosine=0.25)
        self.assertEqual(judge_pilot(frozen, collapsed, bootstrap, fit_ratio=0.9)["verdict"], "collapse")
        self.assertEqual(compare_locality(0.90, 0.91), "similar")
        self.assertEqual(compare_locality(0.90, 0.97), "main_lower")
        self.assertAlmostEqual(learning_rate(0), 1e-3 / 50)
        self.assertAlmostEqual(learning_rate(49), 1e-3)
        self.assertAlmostEqual(learning_rate(999), 1e-4)


if __name__ == "__main__":
    unittest.main()
