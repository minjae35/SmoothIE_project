"""Identical features must not look like a successful retrieval."""

from __future__ import annotations

import unittest

import numpy as np

from smoothie.metrics.family_retrieval import family_max_retrieval


class FamilyRetrievalTieTest(unittest.TestCase):
    def test_identical_features_are_not_a_hit(self):
        gallery = np.ones((6, 4), dtype=np.float64)
        gallery = gallery / np.linalg.norm(gallery, axis=1, keepdims=True)
        query = gallery[:2]
        spins = ["a", "a", "b", "b", "c", "c"]
        families = ["a", "a", "b", "b", "c", "c"]
        ap, hit, margin = family_max_retrieval(query, gallery, ["a", "a"], spins, ["a", "a"], families)
        self.assertTrue(np.all(hit == 0.0))
        self.assertTrue(np.all(np.abs(ap - 1.0 / 3.0) < 1e-8))
        self.assertTrue(np.all(np.abs(margin) < 1e-6))

    def test_a_strict_winner_is_a_hit(self):
        gallery = np.eye(3, dtype=np.float64)
        query = gallery[:1]
        ap, hit, margin = family_max_retrieval(query, gallery, ["a"], ["a", "b", "c"], ["a"], ["a", "b", "c"])
        self.assertEqual(float(hit[0]), 1.0)
        self.assertEqual(float(ap[0]), 1.0)
        self.assertGreater(float(margin[0]), 0.5)

    def test_an_exact_tie_is_not_first(self):
        vector = np.array([[1.0, 0.0]])
        gallery = np.vstack([vector, vector])
        ap, hit, _margin = family_max_retrieval(vector, gallery, ["a"], ["a", "b"], ["a"], ["a", "b"])
        self.assertEqual(float(hit[0]), 0.0)
        self.assertEqual(float(ap[0]), 0.5)


if __name__ == "__main__":
    unittest.main()
