"""Frozen splits and nonempty pair groups at the batch of 64."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from smoothie.crossview_change.objectives.relational import batch_layout, upper_group_masks
from smoothie.crossview_change.spec import CALIBRATION_SUBJECTS, FIT_SUBJECTS, S1_TEST, S1_TRAIN, S1_VAL


class SplitTests(unittest.TestCase):
    def test_s1_matches_the_official_toolkit(self):
        self.assertEqual(S1_TRAIN, (0, 1, 2, 3, 4, 5, 9))
        self.assertEqual(S1_VAL, (6,))
        self.assertEqual(S1_TEST, (7, 8))
        self.assertEqual(FIT_SUBJECTS, (0, 1, 2, 3, 4))
        self.assertEqual(CALIBRATION_SUBJECTS, (5, 9))
        self.assertTrue(set(FIT_SUBJECTS).isdisjoint(CALIBRATION_SUBJECTS))
        self.assertTrue(set(FIT_SUBJECTS).union(CALIBRATION_SUBJECTS) == set(S1_TRAIN))
        self.assertTrue(set(S1_VAL).isdisjoint(S1_TRAIN))

    def test_batch64_groups_are_nonempty(self):
        layout = batch_layout()
        self.assertEqual(layout["state"].shape[0], 64)
        masks = upper_group_masks(layout)
        self.assertEqual(len(masks), 3)
        self.assertTrue(all(mask.any() for mask in masks))
        self.assertEqual(int(masks[0].sum()), 32)


if __name__ == "__main__":
    unittest.main()
