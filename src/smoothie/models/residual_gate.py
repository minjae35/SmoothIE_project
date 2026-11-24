"""Content-conditioned gate on the residual that MA-5 removes.

The backbone and the moving average stay fixed. At initialization the gate
is near zero, so the output matches MA-5. A gate of one restores the frozen
CLS along that residual and cannot go past it.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 768
RANK = 8
BIAS_INIT = -4.0


class ResidualGate(nn.Module):
    def __init__(self, width: int = WIDTH, rank: int = RANK, bias_init: float = BIAS_INIT) -> None:
        super().__init__()
        if width != WIDTH:
            raise ValueError("the gate reads the 768-d DINOv2 CLS")
        if rank < 1:
            raise ValueError("rank must be positive")
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=True)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        nn.init.constant_(self.up.bias, float(bias_init))

    def gate(self, content: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(self.down(content))
        return torch.sigmoid(self.up(hidden))

    def forward(self, smoothed: torch.Tensor, frozen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if smoothed.shape != frozen.shape or smoothed.shape[-1] != WIDTH:
            raise ValueError(f"expected matching 768-d features, got {tuple(smoothed.shape)} and {tuple(frozen.shape)}")
        content = F.normalize(smoothed, dim=-1)
        base = F.normalize(frozen, dim=-1)
        residual = base - content
        opened = self.gate(content)
        restored = F.normalize(content + opened * residual, dim=-1)
        return restored, opened

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
