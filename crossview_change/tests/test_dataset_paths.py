"""Dataset roots come from configs/datasets.yaml and stay outside the repo."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from crossview_change.paths import (
    DEX_ARCHIVES,
    DEX_ROOT,
    FEATURE_DIR,
    ROOT,
    SOP_ROOT,
    SSV2_ROOT,
    dataset_roots,
)


class DatasetPathTests(unittest.TestCase):
    def test_config_is_outside_the_repository(self):
        roots = dataset_roots()
        self.assertEqual(set(roots), {"dexycb", "sop", "ssv2"})
        for path in roots.values():
            self.assertTrue(path.is_absolute())
            self.assertFalse(path.is_relative_to(ROOT))
        self.assertEqual(DEX_ROOT, roots["dexycb"] / "extracted")
        self.assertEqual(DEX_ARCHIVES, roots["dexycb"] / "archives")
        self.assertEqual(SOP_ROOT, roots["sop"])
        self.assertEqual(SSV2_ROOT, roots["ssv2"])
        self.assertTrue(FEATURE_DIR.is_relative_to(ROOT))

    def test_yaml_matches_the_loader(self):
        loaded = yaml.safe_load((ROOT / "configs" / "datasets.yaml").read_text())
        roots = dataset_roots()
        for key in ("dexycb", "sop", "ssv2"):
            self.assertEqual(roots[key], Path(loaded[key]))

    def test_moved_files_still_open(self):
        if not DEX_ROOT.exists():
            self.skipTest("dexycb is not on this machine")
        label = next(DEX_ROOT.glob("20200709-subject-01/*/*/labels_000000.npz"))
        self.assertGreater(label.stat().st_size, 0)
        self.assertTrue((SOP_ROOT / "Stanford_Online_Products" / "Ebay_train.txt").is_file())
        self.assertTrue((SSV2_ROOT / "labels" / "train.json").is_file())
        cached = FEATURE_DIR / "20200709-subject-01__20200709_141754.npz"
        self.assertTrue(cached.is_file())
        checkpoint = ROOT / "data" / "crossview_v1" / "runs" / "smoothie_crossview_change_v1" / "pilot" / "crossview_change" / "seed17" / "final.pt"
        self.assertTrue(checkpoint.is_file())


if __name__ == "__main__":
    unittest.main()
