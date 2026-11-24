"""Tie-aware retrieval and the locked video readout. No dataset images."""

from __future__ import annotations

import unittest

import numpy as np

from smoothie.metrics.retrieval import retrieval_scores_tie_aware


def propagate(previous_tokens: np.ndarray, previous_labels: np.ndarray, tokens: np.ndarray) -> np.ndarray:
    previous = previous_tokens / np.linalg.norm(previous_tokens, axis=1, keepdims=True)
    current = tokens / np.linalg.norm(tokens, axis=1, keepdims=True)
    return previous_labels[(current @ previous.T).argmax(axis=1)]


class TieAwareRetrievalTest(unittest.TestCase):
    def test_identical_gallery_is_not_a_hit(self):
        vector = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        gallery = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        score = retrieval_scores_tie_aware(vector, ["a", "a"], gallery, ["a", "a", "b", "b"])
        self.assertEqual(score["recall_at_1"], 0.0)
        self.assertLess(score["mAP"], 1.0)

    def test_unique_nearest_object_is_a_hit(self):
        queries = np.array([[1.0, 0.0]])
        gallery = np.eye(2)
        score = retrieval_scores_tie_aware(queries, ["a"], gallery, ["a", "b"])
        self.assertEqual(score["recall_at_1"], 1.0)
        self.assertEqual(score["mAP"], 1.0)

    def test_a_tied_incorrect_object_is_not_first(self):
        vector = np.array([[1.0, 0.0]])
        gallery = np.array([[1.0, 0.0], [1.0, 0.0]])
        score = retrieval_scores_tie_aware(vector, ["a"], gallery, ["a", "b"])
        self.assertEqual(score["recall_at_1"], 0.0)
        self.assertEqual(score["mAP"], 0.5)


class MaskPropagationTest(unittest.TestCase):
    def test_matching_tokens_keep_the_mask(self):
        tokens = np.eye(4, dtype=np.float64)
        labels = np.array([1, 0, 1, 0])
        copied = propagate(tokens, labels, tokens.copy())
        self.assertTrue(np.array_equal(copied, labels))


if __name__ == "__main__":
    unittest.main()
