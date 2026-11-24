"""Identity residual adapter on a frozen CLS.

The backbone is not part of this module. A zero output projection makes the
adapter the identity at initialization. The added vector is capped in L2, so
one update cannot move the unit CLS by more than that radius.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 768
RANK = 8
MAX_DELTA = 0.1


class ResidualAdapter(nn.Module):
    def __init__(self, width: int = WIDTH, rank: int = RANK, max_delta: float = MAX_DELTA) -> None:
        super().__init__()
        if width != WIDTH:
            raise ValueError("the adapter reads the 768-d DINOv2 CLS")
        if rank < 1:
            raise ValueError("rank must be positive")
        if max_delta <= 0:
            raise ValueError("the CLS residual cap must be positive")
        self.max_delta = float(max_delta)
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def residual(self, features: torch.Tensor) -> torch.Tensor:
        raw = self.up(self.down(features))
        norm = raw.norm(dim=-1, keepdim=True)
        scale = self.max_delta / norm.clamp(min=self.max_delta)
        return raw * scale

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.shape[-1] != WIDTH:
            raise ValueError(f"expected 768 features, got {tuple(features.shape)}")
        base = F.normalize(features, dim=-1)
        return F.normalize(base + self.residual(base), dim=-1)

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
