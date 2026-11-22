import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smoothie.data.abo import (  # noqa: E402
    ROI_AZIMUTHS,
    view_is_truncated,
    appearance_change,
    assign_splits,
    crop_square,
    endpoint_pairs,
    endpoint_triplets,
    exclude_pilot_groups,
    fit_white_canvas,
    foreground_mask,
    index_is_closed,
    link_groups,
    occupancy,
    roi_azimuths_from_index,
    weighted_tertiles,
)


class AboPrepTest(unittest.TestCase):
    def test_closed_index_links_last_to_first_and_open_index_does_not(self):
        closed = list(range(72))
        self.assertTrue(index_is_closed(closed))
        self.assertEqual(roi_azimuths_from_index(closed), (9, 27, 45, 63))
        pairs = endpoint_pairs([(71, 0), (0, 1), (9, 10)])
        self.assertIn((71, 0), pairs)
        self.assertNotIn((9, 10), pairs)
        self.assertFalse(index_is_closed([0, 1, 2]))
        self.assertIsNone(roi_azimuths_from_index([0, 1, 2]))

    def test_roi_angles_are_absent_from_pairs_and_triplets(self):
        triplets = endpoint_triplets(range(72))
        for a, b, c in triplets:
            self.assertTrue(ROI_AZIMUTHS.isdisjoint((a, b, c)))
        self.assertNotIn((8, 9, 10), triplets)
        self.assertIn((0, 1, 2), triplets)

    def test_occupancy_rejects_a_tiny_foreground(self):
        rgb = np.full((32, 32, 3), 255, dtype=np.uint8)
        rgb[10:14, 10:14] = 0
        mask = foreground_mask(rgb)
        self.assertLess(occupancy(mask), 0.05)

    def test_pair_is_invalid_without_overlap_or_interior(self):
        mask = np.zeros((40, 40), dtype=bool)
        mask[5:30, 5:30] = True
        rgb = np.zeros((40, 40, 3), dtype=np.uint8)
        rgb[mask] = 20
        same = appearance_change(rgb, mask, rgb, mask)
        self.assertTrue(same["valid"])
        self.assertEqual(same["change"], 0.0)
        shifted = np.zeros_like(mask)
        shifted[5:30, 15:40] = True
        low = appearance_change(rgb, mask, rgb, shifted)
        self.assertLess(low["iou"], 0.50)
        self.assertFalse(low["valid"])
        tiny = np.zeros((40, 40), dtype=bool)
        tiny[1:5, 1:5] = True
        small = appearance_change(rgb, tiny, rgb, tiny)
        self.assertLess(small["interior"], 64)
        self.assertFalse(small["valid"])

    def test_pilot_group_is_removed_before_split(self):
        listings = {
            "aaaa": [{"item_id": "1", "product_type": "CHAIR"}],
            "bbbb": [{"item_id": "2", "product_type": "CHAIR"}],
            "cccc": [{"item_id": "3", "product_type": "LAMP"}],
        }
        groups = link_groups(listings, [("aaaa", "bbbb")])
        kept, excluded = exclude_pilot_groups(groups, {"bbbb"})
        self.assertEqual(len(excluded), 1)
        self.assertEqual(set(excluded[0]["spin_ids"]), {"aaaa", "bbbb"})
        assigned, quarantined = assign_splits(kept, seed=0)
        used = {spin for group in assigned.values() for spin in group["spin_ids"]}
        self.assertNotIn("aaaa", used)
        self.assertNotIn("bbbb", used)
        self.assertEqual(quarantined, [])

    def test_one_rim_pixel_is_not_truncation(self):
        mask = np.zeros((20, 20), dtype=bool)
        mask[5, 2] = True
        self.assertFalse(view_is_truncated(mask, (2, 2, 18, 18)))
        mask[2, 2:12] = True
        self.assertTrue(view_is_truncated(mask, (2, 2, 18, 18)))

    def test_canvas_is_white_and_tertiles_weight_spins(self):
        image = Image.new("RGB", (10, 40), (0, 0, 0))
        canvas = fit_white_canvas(image, side=20)
        self.assertEqual(canvas.size, (20, 20))
        self.assertEqual(canvas.getpixel((0, 0)), (255, 255, 255))
        patch = crop_square(canvas, -2, -2, 8, output=8)
        self.assertEqual(patch.size, (8, 8))
        edges = weighted_tertiles([[1, 100], [2]])
        self.assertIsNotNone(edges)
        low, high = edges
        self.assertLessEqual(low, high)


if __name__ == "__main__":
    unittest.main()
