"""Feature-wise scales on a fixed 5-frame average.

Each coordinate is multiplied by 2^tanh(a_j). At a = 0 every scale is 1, so
the output matches the unit moving average. Scales stay inside (0.5, 2).
"""

from __future__ import annotations

import torch
from torch import nn


class FeatureScale(nn.Module):
    def __init__(self, width: int = 768) -> None:
        super().__init__()
        if width != 768:
            raise ValueError("the pilot learns exactly 768 scales")
        self.a = nn.Parameter(torch.zeros(width))

    def scales(self) -> torch.Tensor:
        return torch.pow(2.0, torch.tanh(self.a))

    def forward(self, base: torch.Tensor) -> torch.Tensor:
        if base.shape[-1] != 768:
            raise ValueError(f"expected 768 features, got {tuple(base.shape)}")
        scaled = base * self.scales()
        return nn.functional.normalize(scaled, dim=-1)

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
