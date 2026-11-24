"""Masked-center neighbor weights.

The MLP sees six pairwise distances among the four neighbors. The center CLS
is not an input. A zero last layer makes the initial softmax uniform.
"""

from __future__ import annotations

import torch
from torch import nn


class MaskedCenterMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(6, 16)
        self.fc2 = nn.Linear(16, 4)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        if distances.shape[-1] != 6:
            raise ValueError(f"expected 6 distances, got {tuple(distances.shape)}")
        hidden = torch.nn.functional.gelu(self.fc1(distances.to(dtype=self.fc1.weight.dtype)))
        return torch.nn.functional.softmax(self.fc2(hidden), dim=-1)

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
