import ast
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smoothie.data.pairs import passed_azimuths  # noqa: E402
from smoothie.data.train_pairs import apply_jitter, plan_epoch, sample_jitter  # noqa: E402
from smoothie.engine.selection import select_checkpoint  # noqa: E402
from smoothie.models.vicreg import temporal_vicreg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _reference(left: np.ndarray, right: np.ndarray) -> float:
    invariance = float(np.mean((left - right) ** 2))

    def variance(values: np.ndarray) -> float:
        centered = values - values.mean(axis=0)
        std = np.sqrt(centered.var(axis=0, ddof=1) + 1e-4)
        return float(np.mean(np.maximum(0.0, 1.0 - std)))

    def covariance(values: np.ndarray) -> float:
        centered = values - values.mean(axis=0)
        count, width = centered.shape
        matrix = (centered.T @ centered) / (count - 1)
        np.fill_diagonal(matrix, 0.0)
        return float(np.sum(matrix**2) / width)

    return 25 * invariance + 25 * (variance(left) / 2 + variance(right) / 2) + covariance(left) + covariance(right)


class TrainPipelineTest(unittest.TestCase):
    def test_vicreg_matches_the_reference_and_has_a_gradient(self):
        generator = torch.Generator().manual_seed(4)
        left = torch.randn(8, 6, generator=generator)
        right = torch.randn(8, 6, generator=generator)
        expected = _reference(left.numpy(), right.numpy())
        trainable_left = left.clone().requires_grad_(True)
        trainable_right = right.clone().requires_grad_(True)
        parts = temporal_vicreg(trainable_left, trainable_right)
        self.assertAlmostEqual(float(parts["loss"].detach()), expected, places=5)
        parts["loss"].backward()
        self.assertTrue(torch.isfinite(trainable_left.grad).all())
        self.assertGreater(float(trainable_left.grad.abs().sum()), 0)

    def test_rejected_view_is_not_passed(self):
        record = {
            "pairs": [
                {"a0": 0, "a1": 1, "reason": "measured", "valid": True, "change": 0.01},
                {"a0": 1, "a1": 2, "reason": "view_rejected"},
                {"a0": 2, "a1": 3, "reason": "view_rejected"},
            ]
        }
        passed = passed_azimuths(record)
        self.assertEqual(passed, {0, 1})

    def test_shared_jitter_is_identical_for_both_views(self):
        from PIL import Image

        image = Image.new("RGB", (8, 8), (40, 80, 120))
        params = sample_jitter(np.random.default_rng(1), {"brightness": 0.2, "contrast": 0.2, "saturation": 0.1, "hue": 0.02})
        left = apply_jitter(image, params)
        right = apply_jitter(image, params)
        self.assertTrue(torch.equal(left, right))

    def test_epochs_change_the_plan_and_cover_spins_evenly(self):
        spins = []
        for index in range(300):
            spins.append(
                {
                    "spin_id": f"s{index}",
                    "square": [0, 0, 10],
                    "near": [[0, 1]],
                    "mid": [] if index < 40 else [[0, 2]],
                }
            )
        omissions = {row["spin_id"]: 0 for row in spins}
        previous = None
        for epoch in range(30):
            plan = plan_epoch(spins, epoch, 0, 32, 0.8)
            repeated = plan_epoch(spins, epoch, 0, 32, 0.8)
            ids = [draw["spin_id"] for draw in plan["draws"]]
            self.assertEqual(ids, [draw["spin_id"] for draw in repeated["draws"]])
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(len(ids) % 32, 0)
            self.assertEqual(plan["used_near"], plan["requested_near"])
            self.assertAlmostEqual(plan["near_fraction"], 0.8, delta=0.01)
            left, right = ids[0::2], ids[1::2]
            self.assertFalse(set(left) & set(right))
            self.assertEqual(sorted(left + right), sorted(ids))
            self.assertNotEqual(tuple(ids), previous)
            previous = tuple(ids)
            present = set(ids)
            for spin_id in omissions:
                omissions[spin_id] += int(spin_id not in present)
        no_mid = [omissions[f"s{index}"] for index in range(40)]
        both = [omissions[f"s{index}"] for index in range(40, 300)]
        self.assertLess(abs(sum(no_mid) / len(no_mid) - sum(both) / len(both)), 0.35)

    def test_progress_bar_reports_the_requested_fields(self):
        sys.path.insert(0, str(ROOT / "scripts" / "experiments" / "smoothie_train"))
        from train_smoothie import progress_postfix

        class Group:
            def __init__(self, lr):
                self.param_groups = [{"lr": lr}]

        parts = {
            "loss": torch.tensor(1.25, requires_grad=True),
            "invariance": torch.tensor(0.1),
            "variance": torch.tensor(0.2),
            "covariance": torch.tensor(0.3),
        }
        posted = progress_postfix(12, parts, Group(1e-5), 16.5, 2800.0)
        self.assertEqual(
            set(posted),
            {"step", "loss", "inv", "var", "cov", "lr", "pair_s", "mem"},
        )
        self.assertEqual(posted["step"], 12)

    def test_mixture_stays_near_eighty_twenty_and_batches_are_unique(self):
        spins = [{"spin_id": f"s{index}", "square": [0, 0, 10], "near": [[0, 1]], "mid": [[0, 2]]} for index in range(400)]
        plan = plan_epoch(spins, 0, 0, 16, 0.8)
        self.assertEqual(len(plan["draws"]), 400)
        self.assertAlmostEqual(plan["near_fraction"], 0.8, delta=0.05)
        self.assertEqual(len({draw["spin_id"] for draw in plan["draws"]}), 400)

    def test_real_catalog_pairs_use_passed_views(self):
        path = ROOT / "outputs" / "smoothie_train" / "pair_catalog.json"
        if not path.is_file():
            self.skipTest("requires the separately retained training pair catalog")
        catalog = json.loads(path.read_text())
        self.assertTrue(catalog["views_filtered"])
        for row in catalog["spins"]:
            allowed = set(row["passed"])
            for pair in row["near"] + row["mid"]:
                self.assertIn(pair[0], allowed)
                self.assertIn(pair[1], allowed)
                self.assertNotIn(pair[0], {9, 27, 45, 63})
                self.assertNotIn(pair[1], {9, 27, 45, 63})
        plan = plan_epoch(catalog["spins"], 0, 0, 64, 0.8)
        self.assertGreater(plan["near_fraction"], 0.75)
        self.assertLess(plan["near_fraction"], 0.85)
        ids = [draw["spin_id"] for draw in plan["draws"]]
        self.assertEqual(len(ids), len(set(ids)))

    def test_selection_prefers_the_smoother_eligible_checkpoint(self):
        frozen = {
            "primary_mean_d": 0.02,
            "normalized_effective_rank": 0.1,
            "mean_variance": 0.001,
            "same_category_mAP": 0.4,
            "same_category_recall_at_1": 0.5,
        }
        base = {
            "normalized_effective_rank": 0.095,
            "mean_variance": 0.00095,
            "same_category_mAP": 0.39,
            "same_category_recall_at_1": 0.49,
        }
        rows = [
            {**base, "epoch": 5, "primary_mean_d": 0.019, "primary_p95": 0.05},
            {**base, "epoch": 10, "primary_mean_d": 0.015, "primary_p95": 0.06},
            {**base, "epoch": 15, "primary_mean_d": 0.015, "primary_p95": 0.04},
            {**base, "epoch": 20, "primary_mean_d": 0.03, "primary_p95": 0.01},
            {**base, "epoch": 25, "primary_mean_d": 0.01, "primary_p95": 0.02, "normalized_effective_rank": 0.01},
        ]
        decision = select_checkpoint(rows, frozen)
        self.assertEqual(decision["epoch"], 15)
        self.assertEqual(select_checkpoint([{**rows[3], "epoch": 5}], frozen)["selected"], "frozen_dinov2")

    def test_training_files_do_not_use_the_old_datasets(self):
        files = [
            ROOT / "scripts" / "experiments" / "smoothie_train" / "train_smoothie.py",
            ROOT / "scripts" / "select_smoothie.py",
            ROOT / "src" / "smoothie" / "models" / "smoothie.py",
            ROOT / "src" / "smoothie" / "models" / "vicreg.py",
            ROOT / "src" / "smoothie" / "data" / "pairs.py",
            ROOT / "src" / "smoothie" / "data" / "train_pairs.py",
            ROOT / "src" / "smoothie" / "engine" / "selection.py",
        ]
        banned = ("uw_rgbd", "uco3d", "RGBCropDataset", "evaluate_split")
        for path in files:
            tree = ast.parse(path.read_text())
            names = " ".join(node.id for node in ast.walk(tree) if isinstance(node, ast.Name))
            modules = " ".join(
                alias.name
                for node in ast.walk(tree)
                if isinstance(node, (ast.Import, ast.ImportFrom))
                for alias in node.names
            )
            text = names + " " + modules
            for word in banned:
                self.assertNotIn(word, text, path.name)


if __name__ == "__main__":
    unittest.main()
