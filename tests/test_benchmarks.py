import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smoothie.data.core50 import assert_development, development_protocol, test_protocol  # noqa: E402
from smoothie.data.davis import adjacent_shot_pairs, assert_davis_open, normalized_flow  # noqa: E402
from smoothie.engine.benchmarks import (  # noqa: E402
    abo_pair_index,
    average_object_then_session,
    compare_abo,
    evaluate_abo,
    evaluate_core50,
    evaluate_davis,
)
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.metrics.common import l2_normalize_rows  # noqa: E402
from smoothie.metrics.retrieval import rank_gallery  # noqa: E402
from smoothie.metrics.smoothness import group_equal_smoothness, turning_angle  # noqa: E402


def _one_hot(index: int, dim: int = 4) -> np.ndarray:
    vector = np.zeros(dim, dtype=np.float64)
    vector[index] = 1.0
    return vector


class BenchmarkTests(unittest.TestCase):
    def test_group_equal_mean_is_not_the_pooled_mean(self):
        groups = [
            {"spins": [{"pairs": [{"offset": 5, "bin": "small", "distance": 0.0}, {"offset": 5, "bin": "small", "distance": 0.0}]}]},
            {"spins": [{"pairs": [{"offset": 5, "bin": "small", "distance": 1.0}]}]},
        ]
        report = group_equal_smoothness(groups)
        self.assertAlmostEqual(report["primary_mean_d"], 0.5)
        self.assertAlmostEqual(report["curve"]["5_small"]["p95"], 0.5)

    def test_spin_p95_is_averaged_across_groups(self):
        distances = [0.0, 1.0, 2.0, 3.0, 4.0]
        expected = float(np.quantile(np.asarray(distances), 0.95))
        groups = [{"spins": [{"pairs": [{"offset": 5, "bin": "small", "distance": value} for value in distances]}]}]
        report = group_equal_smoothness(groups)
        self.assertAlmostEqual(report["curve"]["5_small"]["p95"], expected)

    def test_tiny_step_is_omitted_from_turning_angle(self):
        self.assertIsNone(turning_angle(np.array([1e-8, 0.0]), np.array([1.0, 0.0])))
        angle = turning_angle(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
        self.assertAlmostEqual(angle, np.pi / 2)
        groups = [
            {
                "spins": [
                    {
                        "pairs": [],
                        "triplets": [
                            {"steps": (np.array([1e-8, 0.0]), np.array([1.0, 0.0]))},
                            {"steps": (np.array([1.0, 0.0]), np.array([0.0, 1.0]))},
                        ],
                    }
                ]
            }
        ]
        report = group_equal_smoothness(groups)
        self.assertEqual(report["turning_omitted"], 1)
        self.assertAlmostEqual(report["turning_angle"], np.pi / 2)

    def test_collapse_entropy_is_undefined_when_variance_is_zero(self):
        stats = collapse_stats(np.ones((5, 3)))
        self.assertTrue(stats["collapsed"])
        self.assertIsNone(stats["entropy"])
        self.assertIsNone(stats["normalized_effective_rank"])

    def test_retrieval_tie_keeps_the_earlier_gallery_row(self):
        gallery = l2_normalize_rows(np.array([[1.0, 0.0], [1.0, 0.0]]))
        query = l2_normalize_rows(np.array([[1.0, 0.0]]))[0]
        order = rank_gallery(query, gallery)
        self.assertEqual(int(order[0]), 0)

    def test_abo_encoders_share_one_pair_list_and_reject_test(self):
        protocol = {
            "split": "val",
            "groups": [
                {
                    "group_id": "g",
                    "spins": [
                        {
                            "spin_id": "s",
                            "pairs": [{"a": 0, "b": 5, "offset": 5, "bin": "small", "key_a": "a", "key_b": "b"}],
                            "triplets": [],
                        }
                    ],
                }
            ],
        }
        features_a = {"a": _one_hot(0), "b": _one_hot(0)}
        features_b = {"a": _one_hot(0), "b": _one_hot(1)}
        compared = compare_abo(protocol, {"one": features_a, "two": features_b})
        self.assertEqual(compared["encoders"]["one"]["pair_index"], compared["encoders"]["two"]["pair_index"])
        self.assertEqual(compared["pair_index"], abo_pair_index(protocol))
        self.assertAlmostEqual(compared["encoders"]["one"]["primary_mean_d"], 0.0)
        self.assertAlmostEqual(compared["encoders"]["two"]["primary_mean_d"], 1.0)
        sealed = {**protocol, "split": "test"}
        with self.assertRaises(RuntimeError):
            evaluate_abo(sealed, features_a)
        reserved = {
            "split": "val",
            "groups": [
                {
                    "group_id": "g",
                    "spins": [
                        {
                            "spin_id": "s",
                            "pairs": [{"a": 45, "b": 50, "offset": 5, "bin": "small", "key_a": "a", "key_b": "b"}],
                        }
                    ],
                }
            ],
        }
        with self.assertRaises(ValueError):
            abo_pair_index(reserved)

    def test_core50_rejects_test_categories_and_sessions(self):
        assert_development(development_protocol())
        with self.assertRaises(RuntimeError):
            assert_development(test_protocol())
        leaked = development_protocol()
        leaked["categories"] = [1, 2, 5]
        with self.assertRaises(RuntimeError):
            assert_development(leaked)
        wrong_session = development_protocol()
        wrong_session["query_sessions"] = [3, 7, 10]
        with self.assertRaises(RuntimeError):
            evaluate_core50(wrong_session, {})

    def test_core50_averages_objects_before_sessions(self):
        rows = [
            {"session": 4, "object_id": "a", "mAP": 1.0, "recall_at_1": 1.0},
            {"session": 4, "object_id": "a", "mAP": 1.0, "recall_at_1": 1.0},
            {"session": 4, "object_id": "b", "mAP": 0.0, "recall_at_1": 0.0},
            {"session": 6, "object_id": "a", "mAP": 1.0, "recall_at_1": 1.0},
            {"session": 6, "object_id": "b", "mAP": 1.0, "recall_at_1": 1.0},
        ]
        summary = average_object_then_session(rows)
        self.assertAlmostEqual(summary["mAP"], 0.75)
        protocol = development_protocol()
        protocol.update(
            {
                "gallery": [{"frame": "ga", "object_id": "a"}, {"frame": "gb", "object_id": "b"}],
                "queries": {4: {"a": ["qa"], "b": ["qb"]}, 6: {"a": ["qa6"], "b": ["qb6"]}},
                "by_category": {2: ["a", "b"], 5: [], 8: []},
                "enrollment": [
                    {"frame": "ga", "object_id": "a", "session": "2", "category": "2"},
                    {"frame": "qa", "object_id": "a", "session": "4", "category": "2"},
                    {"frame": "gb", "object_id": "b", "session": "2", "category": "2"},
                    {"frame": "qb", "object_id": "b", "session": "4", "category": "2"},
                ],
            }
        )
        features = {"ga": _one_hot(0), "qa": _one_hot(0), "qa6": _one_hot(0), "gb": _one_hot(1), "qb": _one_hot(1), "qb6": _one_hot(1)}
        report = evaluate_core50(protocol, features)
        self.assertEqual(report["full_gallery"]["mAP"], 1.0)
        self.assertEqual(report["same_category"]["recall_at_1"], 1.0)
        self.assertGreater(report["identity"]["identity_auroc"], 0.99)
        self.assertEqual(development_protocol()["full_gallery"], 15)
        self.assertEqual(development_protocol()["same_category_gallery"], 5)

    def test_davis_stays_inside_shots_and_uses_frame_lag(self):
        shots = [
            [{"key": "a0", "flow": 0.0}, {"key": "a1", "flow": 10.0}, {"key": "a2", "flow": 10.0}],
            [{"key": "b0", "flow": 0.0}, {"key": "b1", "flow": 80.0}],
        ]
        pairs = adjacent_shot_pairs(shots)
        self.assertEqual([(left["key"], right["key"]) for left, right in pairs], [("a0", "a1"), ("a1", "a2"), ("b0", "b1")])
        self.assertAlmostEqual(normalized_flow(10.0, 3, 4), 10.0 / 5.0)
        protocol = {"split": "val", "official": False, "height": 3, "width": 4, "shots": shots}
        features = {frame["key"]: _one_hot(index % 2) for index, frame in enumerate([frame for shot in shots for frame in shot])}
        report = evaluate_davis(protocol, features)
        self.assertEqual(report["unit"], "frame_lag")
        self.assertIsNone(report["rotation_angle"])
        self.assertIsNone(report["identity"])
        self.assertEqual(report["n_pairs"], 3)
        sealed = {"split": "val", "official": True, "final_unlocked": False, "n_sequences": 30}
        with self.assertRaises(RuntimeError):
            assert_davis_open(sealed)
        with self.assertRaises(RuntimeError):
            evaluate_davis({"split": "test", "official": False, "shots": shots, "height": 3, "width": 4}, features)


if __name__ == "__main__":
    unittest.main()
