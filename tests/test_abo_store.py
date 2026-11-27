import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smoothie.data.dataset import ABOTrainDataset  # noqa: E402
from smoothie.data.store import (  # noqa: E402
    abo_image_path,
    abo_training_image_path,
    geometry_eligible,
    jpeg_is_intact,
    load_json,
    load_pair_eligibility,
    load_spin_buckets,
    select_eligible_manifest,
    select_spins_to_store,
    training_spin_ids,
)


class AboStoreTest(unittest.TestCase):
    def test_test_and_excluded_spins_are_not_stored(self):
        measurements = {
            "spins": [
                {"spin_id": "trainok", "split": "train", "status": "ok", "group_id": "trainok"},
                {"spin_id": "valok", "split": "val", "status": "ok", "group_id": "valok"},
                {"spin_id": "failed", "split": "train", "status": "roi_failed", "group_id": "failed"},
                {"spin_id": "heldout", "split": "test", "status": "ok", "group_id": "heldout"},
                {"spin_id": "pilot1", "split": "train", "status": "ok", "group_id": "pilot1"},
                {"spin_id": "short", "split": "train", "status": "ok", "group_id": "short"},
            ]
        }
        split_doc = {
            "groups": [
                {"spin_ids": ["trainok"], "split": "train"},
                {"spin_ids": ["valok"], "split": "val"},
                {"spin_ids": ["failed"], "split": "train"},
                {"spin_ids": ["heldout"], "split": "test"},
                {"spin_ids": ["pilot1"], "split": "train"},
                {"spin_ids": ["short"], "split": "train"},
            ]
        }
        excluded = {"groups": [{"spin_ids": ["pilot1"]}]}
        quality = {
            "trainok": {"small_pairs": 12, "triplets": 10},
            "valok": {"small_pairs": 40, "triplets": 20},
            "short": {"small_pairs": 11, "triplets": 40},
            "pilot1": {"small_pairs": 30, "triplets": 30},
            "heldout": {"small_pairs": 30, "triplets": 30},
            "failed": {"small_pairs": 30, "triplets": 30},
        }
        chosen = select_spins_to_store(measurements, split_doc, excluded, quality)
        self.assertEqual({row["spin_id"] for row in chosen}, {"trainok", "valok"})
        self.assertEqual(training_spin_ids(chosen), {"trainok"})
        self.assertTrue(geometry_eligible(12, 10))
        self.assertFalse(geometry_eligible(11, 40))
        self.assertFalse(geometry_eligible(12, 9))

    def test_jpeg_integrity_and_root_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {
                "abo": str(root),
                "core50": str(root / "c"),
                "davis2017": str(root / "d"),
                "abo_dirs": {"train": "eligible/train", "val": "eligible/val", "ineligible": "ineligible"},
            }
            buckets = {"abcd": "train", "valspin": "val"}
            dest = abo_image_path("ab/abcd/abcd_00.jpg", config, buckets)
            self.assertEqual(dest, root / "eligible" / "train" / "ab" / "abcd" / "abcd_00.jpg")
            dest.parent.mkdir(parents=True)
            Image.new("RGB", (6, 4), (255, 255, 255)).save(dest, format="JPEG")
            self.assertTrue(jpeg_is_intact(dest, 6, 4))
            self.assertFalse(jpeg_is_intact(dest, 7, 4))
            truncated = dest.with_name("abcd_01.jpg")
            truncated.write_bytes(dest.read_bytes()[:-8])
            self.assertFalse(jpeg_is_intact(truncated, 6, 4))
            with self.assertRaises(ValueError):
                abo_image_path("../outside.jpg", config, buckets)
            train_path = abo_training_image_path("ab/abcd/abcd_00.jpg", config, buckets)
            self.assertEqual(train_path, dest)
            with self.assertRaises(ValueError):
                abo_training_image_path("va/valspin/valspin_00.jpg", config, buckets)
            dataset = ABOTrainDataset([{"path": "ab/abcd/abcd_00.jpg", "spin_id": "abcd"}], {"abcd"}, config, buckets)
            self.assertEqual(dataset[0]["spin_id"], "abcd")
            self.assertEqual(dataset[0]["image"].size, (6, 4))
            chosen = [{"spin_id": "abcd", "split": "train"}]
            rows = [
                {"spin_id": "abcd", "path": "ab/abcd/abcd_00.jpg"},
                {"spin_id": "short", "path": "sh/short/short_00.jpg"},
            ]
            selected = ABOTrainDataset.from_selection(chosen, rows, config, buckets)
            self.assertEqual([record["spin_id"] for record in selected.records], ["abcd"])
            with self.assertRaises(ValueError):
                ABOTrainDataset(rows, {"abcd"}, config, buckets)

    def test_saved_filter_selects_1972_train_and_418_val(self):
        prep = Path(__file__).resolve().parents[1] / "outputs" / "abo_prep"
        if not (prep / "spin_records.jsonl").is_file():
            self.skipTest("requires the separately retained ABO per-spin quality records")
        quality = load_pair_eligibility(prep / "spin_records.jsonl", prep / "train_tertiles.json")
        chosen = select_spins_to_store(
            load_json(prep / "spin_measurements.json"),
            load_json(prep / "split.json"),
            load_json(prep / "excluded_spins.json"),
            quality,
        )
        counts = {}
        for row in chosen:
            counts[row["split"]] = counts.get(row["split"], 0) + 1
        self.assertEqual(counts, {"train": 1972, "val": 418})
        self.assertTrue(all(geometry_eligible(row["small_pairs"], row["triplets"]) for row in chosen))
        buckets = load_spin_buckets()
        selected = {row["spin_id"] for row in chosen}
        self.assertEqual(selected, {spin_id for spin_id, kind in buckets.items() if kind in ("train", "val")})
        self.assertEqual(training_spin_ids(chosen), {spin_id for spin_id, kind in buckets.items() if kind == "train"})
        self.assertTrue(selected.isdisjoint(spin_id for spin_id, kind in buckets.items() if kind == "ineligible"))
        manifest_choice = select_eligible_manifest(buckets)
        manifest_counts = {}
        for row in manifest_choice:
            manifest_counts[row["split"]] = manifest_counts.get(row["split"], 0) + 1
        self.assertEqual(manifest_counts, {"train": 1972, "val": 418})
        self.assertEqual(training_spin_ids(manifest_choice), training_spin_ids(chosen))
        self.assertTrue(all(row["split"] in ("train", "val") for row in manifest_choice))


if __name__ == "__main__":
    unittest.main()
