"""Checks for the MA-5 residual gate. No dataset is read."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smoothie.models.residual_gate import BIAS_INIT, RANK, ResidualGate  # noqa: E402


def unit(rows: int) -> torch.Tensor:
    return torch.nn.functional.normalize(torch.randn(rows, 768), dim=-1)


class ResidualGateTests(unittest.TestCase):
    def test_initialization_stays_near_the_moving_average(self) -> None:
        model = ResidualGate()
        self.assertEqual(model.trainable_parameter_count(), 768 * RANK + RANK * 768 + 768)
        self.assertTrue(torch.count_nonzero(model.up.weight) == 0)
        frozen = unit(6)
        smoothed = torch.nn.functional.normalize(frozen + 0.05 * torch.randn(6, 768), dim=-1)
        with torch.no_grad():
            output, opened = model(smoothed, frozen)
        expected = torch.full_like(opened, 1.0 / (1.0 + math.exp(-BIAS_INIT)))
        self.assertTrue(torch.allclose(opened, expected, atol=1e-6))
        cosine = (output * torch.nn.functional.normalize(smoothed, dim=-1)).sum(dim=-1)
        self.assertTrue(torch.all(cosine > 0.999))
        self.assertTrue(torch.allclose(output.norm(dim=-1), torch.ones(6), atol=1e-5))

    def test_full_gate_restores_the_frozen_vector(self) -> None:
        model = ResidualGate()
        with torch.no_grad():
            model.up.weight.zero_()
            model.up.bias.fill_(30.0)
            frozen = unit(4)
            smoothed = torch.nn.functional.normalize(frozen + 0.2 * torch.randn(4, 768), dim=-1)
            output, opened = model(smoothed, frozen)
        self.assertTrue(torch.all(opened > 0.999))
        self.assertTrue(torch.allclose(output, frozen, atol=1e-5))

    def test_closed_gate_keeps_the_moving_average(self) -> None:
        model = ResidualGate()
        with torch.no_grad():
            model.up.weight.zero_()
            model.up.bias.fill_(-40.0)
            frozen = unit(4)
            smoothed = torch.nn.functional.normalize(frozen + 0.2 * torch.randn(4, 768), dim=-1)
            output, opened = model(smoothed, frozen)
        self.assertTrue(torch.all(opened < 1e-6))
        self.assertTrue(torch.allclose(output, smoothed, atol=1e-5))

    def test_gradient_reaches_the_output_projection(self) -> None:
        model = ResidualGate()
        frozen = unit(4)
        smoothed = torch.nn.functional.normalize(frozen + 0.1 * torch.randn(4, 768), dim=-1)
        output, _ = model(smoothed, frozen)
        output.square().mean().backward()
        self.assertIsNotNone(model.up.weight.grad)
        self.assertGreater(float(model.up.weight.grad.norm()), 0.0)
        self.assertTrue(torch.isfinite(model.up.bias.grad).all())
        self.assertTrue(torch.all((model.gate(torch.nn.functional.normalize(smoothed, dim=-1)) > 0) & (model.gate(torch.nn.functional.normalize(smoothed, dim=-1)) < 1)))
