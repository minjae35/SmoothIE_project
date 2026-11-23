"""The 16-tap readout starts at identity and can match the quadratic filter."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smoothie.engine.quadratic_target import quadratic_targets  # noqa: E402
from smoothie.metrics.common import l2_normalize_rows  # noqa: E402
from smoothie.models.temporal_readout import (  # noqa: E402
    CENTER,
    TemporalReadout,
    quadratic_center_weights,
)


class TemporalReadoutTest(unittest.TestCase):
    def test_identity_reads_the_current_frame(self):
        model = TemporalReadout()
        windows = torch.randn(6, 16, 8)
        output = model(windows)
        current = torch.nn.functional.normalize(windows[:, CENTER], dim=-1)
        self.assertTrue(torch.allclose(output, current, atol=1e-6))
        self.assertEqual(int((model.weight < 0).sum()), 0)
        self.assertEqual(float(model.weight[CENTER]), 1.0)

    def test_quadratic_center_filter_matches_the_target(self):
        azimuths = np.arange(20)
        features = np.random.default_rng(0).normal(size=(20, 8))
        targets, valid = quadratic_targets(features, azimuths)
        unit = l2_normalize_rows(features)
        weights = quadratic_center_weights()
        self.assertGreater(int(np.sum(weights < 0)), 0)
        for index in np.flatnonzero(valid):
            window = unit[index - CENTER : index - CENTER + 16]
            predicted = weights @ window
            predicted = predicted / np.linalg.norm(predicted)
            self.assertLess(float(np.max(np.abs(predicted - targets[index]))), 1e-6)

    def test_adam_from_identity_reproduces_the_filter(self):
        torch.manual_seed(0)
        weights = torch.tensor(quadratic_center_weights(), dtype=torch.float32)
        windows = torch.randn(128, 16, 32)
        target = torch.nn.functional.normalize(torch.einsum("bwd,w->bd", windows, weights), dim=-1)
        model = TemporalReadout()
        optimizer = torch.optim.Adam([model.weight], lr=1e-2)
        for _ in range(100):
            loss = (1.0 - (model(windows) * target).sum(dim=-1)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        cosine = float((model(windows) * target).sum(dim=-1).mean())
        self.assertGreater(cosine, 0.99)
        self.assertGreater(int((model.weight < 0).sum()), 0)


if __name__ == "__main__":
    unittest.main()
