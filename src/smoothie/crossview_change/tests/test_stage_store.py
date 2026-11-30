"""A finished evaluation stage stays readable, and a half-written one does not."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from smoothie.crossview_change.eval.stage_store import read_stage, write_stage


class StageStoreTests(unittest.TestCase):
    def test_roundtrip_keeps_vectors_exact(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            values = np.arange(5, dtype=np.float64)
            write_stage("sop/single_view", {"recall_at_1": 0.25}, {"correct": values}, root=folder)
            loaded = read_stage("sop/single_view", root=folder)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["recall_at_1"], 0.25)
            self.assertTrue(np.array_equal(loaded["_arrays"]["correct"], values))

    def test_incomplete_file_is_ignored(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            path = folder / "stages" / "video" / "concat.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"complete": False, "top1": 0.1}))
            self.assertIsNone(read_stage("video/concat", root=folder))


if __name__ == "__main__":
    unittest.main()
