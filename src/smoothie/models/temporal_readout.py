"""16-tap readout on a frozen CLS sequence.

The backbone is not part of this module. A window is sixteen frozen CLS
vectors, and the only trained values are signed coefficients. Identity puts
weight 1 on the current frame, which is the middle tap of a window that has
eight frames before it and seven after it.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from smoothie.engine.quadratic_target import WIDTH, design_poly

CENTER = WIDTH // 2


def identity_weights(width: int = WIDTH) -> torch.Tensor:
    weights = torch.zeros(width, dtype=torch.float32)
    weights[width // 2] = 1.0
    return weights


def quadratic_center_weights(width: int = WIDTH) -> np.ndarray:
    """Linear filter that the centered quadratic readout applies."""
    basis = design_poly(width)
    return np.asarray(basis[width // 2] @ np.linalg.pinv(basis), dtype=np.float64)


class TemporalReadout(nn.Module):
    def __init__(self, width: int = WIDTH):
        super().__init__()
        if width % 2 != 0:
            raise RuntimeError("the centered window needs an even width")
        self.width = width
        self.weight = nn.Parameter(identity_weights(width))

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        if windows.ndim != 3 or windows.shape[1] != self.width:
            raise RuntimeError(f"expected (batch, {self.width}, dim) windows")
        mixed = torch.einsum("bwd,w->bd", windows, self.weight)
        return nn.functional.normalize(mixed, dim=-1)
