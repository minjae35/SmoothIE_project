"""Identity initialization, analytic gradient, and resume of the optimizer."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from smoothie.crossview_change.models.linear_representation import identity_weight, representation
from smoothie.crossview_change.objectives.relational import batch_layout, loss_from_cached, upper_group_masks


class ResumeTests(unittest.TestCase):
    def test_identity_matches_frozen_features(self):
        torch.manual_seed(0)
        cls = torch.nn.functional.normalize(torch.randn(6, 8), dim=-1)
        patch = torch.nn.functional.normalize(torch.randn(6, 8), dim=-1)
        weight = identity_weight(8)
        got = representation(cls, patch, weight)
        expected = torch.cat([cls, patch], dim=-1) / (2 ** 0.5)
        self.assertTrue(torch.allclose(got, expected, atol=1e-6))

    def test_gradient_matches_finite_difference(self):
        torch.manual_seed(1)
        dim = 4
        count = 8
        cls = torch.nn.functional.normalize(torch.randn(count, dim, dtype=torch.float64), dim=-1)
        patch = torch.nn.functional.normalize(torch.randn(count, dim, dtype=torch.float64), dim=-1)
        teacher = torch.nn.functional.normalize(torch.randn(count, dim * 2, dtype=torch.float64), dim=-1)
        shared = torch.nn.functional.normalize(torch.randn(4, 3, dtype=torch.float64), dim=-1)
        state = torch.arange(count) // 2
        weight = identity_weight(dim, dtype=torch.float64)
        layout = batch_layout(n_sequences=2, n_times=2, n_cameras=2)
        masks = [torch.as_tensor(mask) for mask in upper_group_masks(layout)]
        loss = loss_from_cached(cls, patch, weight, teacher, shared, state, 0.25, masks)
        loss.backward()
        analytic = weight.grad.detach().clone()
        epsilon = 1e-4
        numerical = torch.zeros_like(weight)
        with torch.no_grad():
            for index in [(0, 1), (2, 2), (3, 0)]:
                original = weight[index].item()
                weight[index] = original + epsilon
                plus = loss_from_cached(cls, patch, weight, teacher, shared, state, 0.25, masks)
                weight[index] = original - epsilon
                minus = loss_from_cached(cls, patch, weight, teacher, shared, state, 0.25, masks)
                weight[index] = original
                numerical[index] = (plus - minus) / (2 * epsilon)
        self.assertLess(
            (analytic[0, 1] - numerical[0, 1]).abs().item() / (analytic[0, 1].abs().item() + 1e-8),
            1e-4,
        )

    def test_resume_reproduces_the_next_update(self):
        torch.manual_seed(17)
        weight = identity_weight(4)
        other = identity_weight(4)
        optimizer = torch.optim.AdamW([weight], lr=1e-4, betas=(0.9, 0.999), weight_decay=0.0)
        resumed = torch.optim.AdamW([other], lr=1e-4, betas=(0.9, 0.999), weight_decay=0.0)
        grad = torch.randn_like(weight)
        for _ in range(3):
            optimizer.zero_grad()
            weight.grad = grad.clone()
            optimizer.step()
        checkpoint = {"weight": weight.detach().clone(), "optimizer": optimizer.state_dict()}
        other.data.copy_(checkpoint["weight"])
        resumed.load_state_dict(checkpoint["optimizer"])
        optimizer.zero_grad()
        weight.grad = grad.clone()
        optimizer.step()
        resumed.zero_grad()
        other.grad = grad.clone()
        resumed.step()
        self.assertTrue(torch.allclose(weight, other))


if __name__ == "__main__":
    unittest.main()
