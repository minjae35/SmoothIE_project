"""CLS-conditioned spatial readout on frozen DINOv2 tokens.

The final vector is normalize(CLS + capped residual). The residual is a
function of the 16×16 patch tokens, not of the CLS. The output projection
starts at zero, so the vector equals the unit CLS until it is trained.
Uniform patch averaging is not this representation.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 768
PATCHES = 256
GRID = 16
RANK = 8
MAX_DELTA = 0.1


class SpatialReadout(nn.Module):
    def __init__(self, width: int = WIDTH, rank: int = RANK, max_delta: float = MAX_DELTA) -> None:
        super().__init__()
        if width != WIDTH or rank != RANK:
            raise ValueError("the readout is fixed at 768-d tokens and rank 8")
        if max_delta <= 0:
            raise ValueError("the residual cap must be positive")
        self.max_delta = float(max_delta)
        self.query = nn.Linear(width, rank, bias=False)
        self.key = nn.Linear(width, rank, bias=False)
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        for layer in (self.query, self.key, self.down):
            nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def attention(self, cls: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        """CLS-conditioned weights over 256 patches. Rows sum to one."""
        base, tokens = _units(cls, patches)
        query = self.query(base)
        key = self.key(tokens)
        logits = (key * query.unsqueeze(1)).sum(dim=-1) / math.sqrt(RANK)
        return torch.softmax(logits, dim=-1)

    def residual(self, cls: torch.Tensor, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _base, tokens = _units(cls, patches)
        weights = self.attention(cls, patches)
        pooled = (weights.unsqueeze(-1) * tokens).sum(dim=1)
        raw = self.up(self.down(pooled))
        norm = raw.norm(dim=-1, keepdim=True)
        scale = self.max_delta / norm.clamp(min=self.max_delta)
        return raw * scale, weights

    def forward(self, cls: torch.Tensor, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        base, _tokens = _units(cls, patches)
        delta, weights = self.residual(cls, patches)
        return F.normalize(base + delta, dim=-1), weights


def normalized_attention_entropy(weights: torch.Tensor) -> torch.Tensor:
    """Entropy divided by log(256). One is uniform attention."""
    if weights.ndim != 2 or weights.shape[1] != PATCHES:
        raise ValueError(f"expected (batch, 256) attention, got {tuple(weights.shape)}")
    safe = weights.clamp_min(1e-12)
    entropy = -(safe.log() * weights).sum(dim=-1)
    return entropy / math.log(PATCHES)


def _units(cls: torch.Tensor, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if cls.ndim != 2 or patches.ndim != 3 or cls.shape[1] != WIDTH or patches.shape[1:] != (PATCHES, WIDTH):
        raise ValueError(f"expected CLS (B, 768) and patches (B, 256, 768), got {tuple(cls.shape)} and {tuple(patches.shape)}")
    if cls.shape[0] != patches.shape[0]:
        raise ValueError("CLS and patches describe different batches")
    return F.normalize(cls, dim=-1), F.normalize(patches, dim=-1)
