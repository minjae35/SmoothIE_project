"""CPU checks for the cyclic viewpoint slot. No training."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from pilot_equivariant_split import HARMONICS, rotate_harmonics, split_losses  # noqa: E402


class CyclicViewpointTest(unittest.TestCase):
    def test_full_turn_is_the_identity(self):
        pairs = torch.nn.functional.normalize(torch.randn(6, len(HARMONICS), 2), dim=-1)
        delta = torch.full((6,), 2.0 * math.pi)
        rotated = rotate_harmonics(pairs, delta)
        self.assertLess(float((rotated - pairs).abs().max()), 1e-5)

    def test_quarter_turn_moves_the_first_harmonic(self):
        pairs = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
        rotated = rotate_harmonics(pairs, torch.tensor([math.pi / 2.0]))
        self.assertLess(float((rotated[0, 0] - torch.tensor([0.0, 1.0])).abs().max()), 1e-5)
        self.assertLess(float((rotated[0, 1] - torch.tensor([-1.0, 0.0])).abs().max()), 1e-5)

    def test_a_constant_code_cannot_satisfy_a_quarter_turn(self):
        identity = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
        pairs = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]]).repeat(4, 1, 1)
        delta = torch.full((4,), math.pi / 2.0)
        _loss, parts = split_losses(identity, identity, pairs, pairs, delta, equivariant=True)
        self.assertGreater(parts["equivariance"], 0.1)
        matched = rotate_harmonics(pairs, delta)
        loss, matched_parts = split_losses(identity, identity, pairs, matched, delta, equivariant=True)
        self.assertLess(matched_parts["equivariance"], 1e-6)
        self.assertGreater(float(loss), 0.0)


if __name__ == "__main__":
    unittest.main()
