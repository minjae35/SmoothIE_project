"""Checks for the untrained viewpoint oracle. No images and no training."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "viewpoint"))

from analyze_oracle_viewpoint import combine, ideal_codes, step_view_fraction  # noqa: E402
from analyze_representation_geometry import geometry  # noqa: E402


class OracleViewpointTest(unittest.TestCase):
    def test_constant_identity_preserves_the_periodic_curve(self):
        azimuths = list(range(72))
        codes = ideal_codes(np.asarray(azimuths))
        pure = geometry(azimuths, codes)
        identity = np.zeros((72, 8))
        identity[:, 0] = 1.0
        mixed = geometry(azimuths, combine(identity, codes, 0.25))
        self.assertGreater(pure["extrap_gain"], 0.0)
        self.assertLess(abs(mixed["turning_deg"] - pure["turning_deg"]), 0.05)
        self.assertGreater(step_view_fraction(identity, codes, np.asarray(azimuths), 0.25), 0.99)


if __name__ == "__main__":
    unittest.main()
