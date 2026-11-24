"""Order and batch-split checks for evaluation encoding. No checkpoint and no GPU required."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smoothie.engine.parallel_encode import _encode_batches, batch_starts, encode_cls_rows  # noqa: E402


class FakeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def encode_cls(self, images: torch.Tensor) -> torch.Tensor:
        color = images.mean(dim=(2, 3))
        return color[:, :1].repeat(1, 768) * self.scale


class ParallelEncodeTest(unittest.TestCase):
    def test_batches_cover_every_image_once(self):
        starts = batch_starts(130, 64)
        self.assertEqual(starts, [0, 64, 128])

    def test_two_workers_keep_the_original_order(self):
        images = [np.full((8, 8, 3), fill, dtype=np.uint8) for fill in (0, 40, 90, 140, 200, 255)]
        model = FakeEncoder()
        single = _encode_batches(model, images, [torch.device("cpu")], batch_size=2)
        paired = encode_cls_rows(model, images, devices=["cpu", "cpu"], batch_size=2)
        single = torch.nn.functional.normalize(single, dim=-1).numpy()
        self.assertEqual(paired.shape, (6, 768))
        self.assertTrue(np.allclose(single, paired))
        self.assertGreater(abs(float(paired[0, 0] - paired[-1, 0])), 0.01)


if __name__ == "__main__":
    unittest.main()
