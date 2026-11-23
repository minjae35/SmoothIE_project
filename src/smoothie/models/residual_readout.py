"""CLS residual readout. The frozen unit CLS stays the input.

z = normalize(u + clip_l2(MLP(u), 0.1)). W2 starts at zero, so z = u.
"""

from __future__ import annotations

import torch
from torch import nn


DIM = 768
HIDDEN = 128
MAX_RESIDUAL_NORM = 0.1


def clip_l2(residual: torch.Tensor, max_norm: float) -> torch.Tensor:
    """Scale each row so its L2 norm is at most ``max_norm``."""
    norm = torch.linalg.vector_norm(residual, dim=-1, keepdim=True)
    factor = (max_norm / norm.clamp_min(1e-12)).clamp(max=1.0)
    factor = torch.where(norm > 0, factor, torch.ones_like(factor))
    return residual * factor


class ResidualReadout(nn.Module):
    def __init__(self, dim: int = DIM, hidden: int = HIDDEN, max_norm: float = MAX_RESIDUAL_NORM):
        super().__init__()
        self.max_norm = float(max_norm)
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc2.weight)

    def residual(self, unit: torch.Tensor) -> torch.Tensor:
        hidden = torch.nn.functional.gelu(self.fc1(unit))
        return clip_l2(self.fc2(hidden), self.max_norm)

    def forward(self, unit: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(unit + self.residual(unit), dim=-1)

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
