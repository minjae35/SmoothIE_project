"""The object-frame transform has to undo the official camera pose."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from smoothie.crossview_change.eval.geometry import camera_to_object, object_to_camera, project_points


class GeometryTests(unittest.TestCase):
    def test_roundtrip(self):
        pose = np.array([[0.0, -1.0, 0.0, 0.2], [1.0, 0.0, 0.0, -0.1], [0.0, 0.0, 1.0, 0.8]])
        points = np.array([[0.1, 0.2, 0.9], [0.0, -0.2, 1.1], [0.3, 0.0, 0.7]])
        restored = object_to_camera(camera_to_object(points, pose), pose)
        self.assertTrue(np.allclose(restored, points))

    def test_projection_matches_the_pinhole_formula(self):
        intrinsics = {"fx": 600.0, "fy": 500.0, "ppx": 320.0, "ppy": 240.0}
        pixels = project_points(np.array([[0.1, -0.2, 2.0]]), intrinsics)[0]
        self.assertAlmostEqual(pixels[0], 600.0 * 0.1 / 2.0 + 320.0)
        self.assertAlmostEqual(pixels[1], 500.0 * -0.2 / 2.0 + 240.0)


if __name__ == "__main__":
    unittest.main()
