"""Synthetic checks for metrics and the validation protocol."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smoothie.data.protocol import build_protocol, uniform_positions  # noqa: E402
from smoothie.engine.evaluate import evaluate_split  # noqa: E402
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.metrics.identity import identity_auroc  # noqa: E402
from smoothie.metrics.retrieval import average_precision, retrieval_scores  # noqa: E402
from smoothie.metrics.smoothness import smoothness_from_sequences  # noqa: E402


def _one_hot(index: int, dim: int) -> np.ndarray:
    vector = np.zeros(dim, dtype=np.float64)
    vector[index] = 1.0
    return vector


class MetricTests(unittest.TestCase):
    def test_uniform_positions_are_unique(self):
        positions = uniform_positions(23, 20)
        self.assertEqual(len(positions), 20)
        self.assertEqual(len(set(positions)), 20)
        self.assertEqual(positions, sorted(positions))

    def test_smoothness_ignores_sequence_boundary(self):
        same = np.array([[1.0, 0.0], [1.0, 0.0]])
        other = np.array([[0.0, 1.0], [0.0, 1.0]])
        stats = smoothness_from_sequences([same, other])
        self.assertEqual(stats["D(1)"], 0.0)
        self.assertEqual(stats["D(1)_p95"], 0.0)
        self.assertEqual(stats["n_pairs"], 2)

    def test_average_precision_known_ranking(self):
        relevance = np.array([True, False, True, False])
        self.assertAlmostEqual(average_precision(relevance), (1.0 + 2.0 / 3.0) / 2.0)

    def test_identity_auroc_separated_objects(self):
        features = np.stack(
            [
                _one_hot(0, 4),
                _one_hot(0, 4),
                _one_hot(0, 4),
                _one_hot(1, 4),
                _one_hot(1, 4),
                _one_hot(1, 4),
            ]
        )
        objects = ["a", "a", "a", "b", "b", "b"]
        sequences = ["1", "2", "4", "1", "2", "4"]
        score = identity_auroc(features, objects, sequences, seed=0)
        self.assertGreater(score["identity_auroc"], 0.99)
        self.assertEqual(score["n_positive_pairs"], score["n_negative_pairs"])

    def test_constant_representation_has_zero_rank(self):
        features = np.ones((12, 8), dtype=np.float64)
        stats = collapse_stats(features)
        self.assertEqual(stats["normalized_effective_rank"], 0.0)
        self.assertEqual(stats["effective_rank"], 0.0)
        self.assertEqual(stats["mean_variance"], 0.0)
        self.assertTrue(np.isfinite(stats["normalized_effective_rank"]))

    def test_zero_vectors_do_not_nan(self):
        stats = collapse_stats(np.zeros((6, 5)))
        self.assertEqual(stats["normalized_effective_rank"], 0.0)
        self.assertFalse(np.isnan(stats["normalized_effective_rank"]))

    def test_effective_rank_respects_sample_cap(self):
        n_samples, dim = 8, 32
        generator = np.random.default_rng(0)
        draw = generator.normal(size=(n_samples, n_samples))
        orthogonal, _ = np.linalg.qr(draw)
        coords = orthogonal[:, : n_samples - 1]
        features = np.zeros((n_samples, dim), dtype=np.float64)
        features[:, : n_samples - 1] = coords
        stats = collapse_stats(features)
        cap = min(n_samples - 1, dim)
        self.assertAlmostEqual(stats["max_rank"], cap)
        self.assertLessEqual(stats["effective_rank"], cap + 1e-6)
        self.assertGreater(stats["effective_rank"], 0.8 * cap)
        self.assertLess(stats["normalized_effective_rank"], 0.5)
        self.assertAlmostEqual(stats["normalized_effective_rank"], stats["effective_rank"] / dim)

    def test_retrieval_separates_objects_and_category_gallery(self):
        protocol = _toy_protocol()
        features = {}
        for index, object_id in enumerate(sorted(protocol["objects"])):
            direction = _one_hot(index, 4)
            for paths in protocol["objects"][object_id]["sequences"].values():
                for path in paths:
                    features[path] = direction
        report = evaluate_split(protocol, features)
        self.assertEqual(report["full_gallery"]["mAP"], 1.0)
        self.assertEqual(report["full_gallery"]["recall_at_1"], 1.0)
        self.assertEqual(report["same_category"]["mAP"], 1.0)
        self.assertEqual(report["same_category"]["n_categories"], 2)
        self.assertEqual(report["same_category"]["n_objects"], 4)
        self.assertEqual(report["smoothness"]["D(1)"], 0.0)
        self.assertGreater(report["identity"]["identity_auroc"], 0.99)
        self.assertGreater(report["collapse"]["normalized_effective_rank"], 0.0)

    def test_same_category_gallery_is_not_the_full_gallery(self):
        queries = np.stack([_one_hot(0, 4), _one_hot(0, 4)])
        full_gallery = np.stack([_one_hot(i, 4) for i in range(4)])
        category_gallery = np.stack([_one_hot(0, 4), _one_hot(1, 4)])
        full = retrieval_scores(queries, ["a", "a"], full_gallery, ["a", "b", "c", "d"])
        category = retrieval_scores(queries, ["a", "a"], category_gallery, ["a", "b"])
        self.assertEqual(full["mAP"], 1.0)
        self.assertEqual(category["mAP"], 1.0)
        self.assertEqual(len(category_gallery), 2)
        self.assertEqual(len(full_gallery), 4)

    def test_protocol_builder_uses_only_given_ids(self):
        index = {
            "objects": {
                "cup_1": _object("cup"),
                "cup_2": _object("cup"),
                "heldout_1": _object("heldout"),
            }
        }
        protocol = build_protocol(index, ["cup_1", "cup_2"], k_cap=2, min_gallery_frames=1)
        self.assertEqual(protocol["split"], "val")
        self.assertEqual(set(protocol["objects"]), {"cup_1", "cup_2"})
        self.assertNotIn("heldout_1", protocol["objects"])
        self.assertEqual(protocol["gallery_sequence"], "1")
        self.assertEqual(protocol["query_sequences"], ["2", "4"])
        self.assertEqual(protocol["k"], 2)


def _object(category: str) -> dict:
    return {
        "category": category,
        "sequences": {
            "1": [f"{category}_s1_{i}" for i in range(4)],
            "2": [f"{category}_s2_{i}" for i in range(4)],
            "4": [f"{category}_s4_{i}" for i in range(4)],
        },
    }


def _toy_protocol() -> dict:
    index = {
        "objects": {
            "apple_1": _object("apple"),
            "apple_2": _object("apple"),
            "banana_1": _object("banana"),
            "banana_2": _object("banana"),
        }
    }
    # Paths collide across objects because _object uses the category name.
    # Give each object its own paths.
    for object_id, record in index["objects"].items():
        record["sequences"] = {
            sequence: [f"{object_id}_s{sequence}_{i}" for i in range(4)]
            for sequence in ("1", "2", "4")
        }
    return build_protocol(index, sorted(index["objects"]), k_cap=2, min_gallery_frames=1)


if __name__ == "__main__":
    unittest.main()
