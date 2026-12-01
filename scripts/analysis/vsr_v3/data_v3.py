"""Frame schedules and byte-identical augmentation for a resumed adaptation stage."""

import numpy as np
from prepare import OUT, ROOT
import sys

sys.path.insert(0, str(ROOT / "scripts/analysis/vsr_budget"))
from vsr_runtime import BatchStream
import torch
import torch.nn.functional as F


def augmentation(pixels, epoch, i):
    rgb = (
        torch.from_numpy(pixels.reshape(-1, 336, 336, 3))
        .cuda()
        .permute(0, 3, 1, 2)
        .float()
    )
    rng = np.random.default_rng([515, 0, epoch, i])
    b = len(pixels)
    size = np.sqrt(rng.uniform(0.5, 1, b)).astype("f")
    xy = rng.uniform(-1, 1, (b, 2)).astype("f") * (1 - size[:, None])
    affine = np.zeros((b, 2, 3), "f")
    affine[:, 0, 0] = affine[:, 1, 1] = size
    affine[:, :, 2] = xy
    grid = F.affine_grid(
        torch.from_numpy(affine.repeat(6, 0)).cuda(), rgb.shape, align_corners=False
    )
    rgb = F.grid_sample(rgb, grid, padding_mode="border", align_corners=False)

    def jitter():
        p = rng.uniform(0.9, 1.1, (b, 2)).astype("f")
        return torch.from_numpy(p[:, [0, 0, 0, 0, 0, 1]].reshape(-1, 1, 1, 1)).cuda()

    return (
        (((rgb - 127.5) * jitter() + 127.5) * jitter())
        .clamp_(0, 255)
        .round_()
        .byte()
        .permute(0, 2, 3, 1)
    )


class StageStream(BatchStream):
    def __init__(self, epoch):
        super().__init__(epoch)
        with np.load(OUT / f"schedule_{epoch}.npz") as f:
            self.stride, self.local, self.reference = [
                f[k] for k in ("stride", "local", "reference")
            ]
        self.raw = np.load(OUT / "renderer_rgb.npy", mmap_mode="r")

    def item(self, i):
        c = self.groups[i]
        c = c[c >= 0]
        stride = self.stride[c]
        ix = np.column_stack(
            [c[:, None] + stride[:, None] * np.arange(-2, 3), c + 4 * self.signs[c, 0]]
        )
        raw = np.column_stack(
            [np.repeat(self.local[c, None], 5, axis=1), self.reference[c]]
        )
        pixels = np.empty((*ix.shape, 336, 336, 3), dtype="u1")
        pixels[~raw] = self.pixels[ix[~raw]]
        pixels[raw] = self.raw[ix[raw]]
        return (
            augmentation(pixels, self.epoch, i),
            torch.from_numpy(stride.astype("int64")).cuda(),
            torch.from_numpy(raw[:, 0]).cuda(),
        )
