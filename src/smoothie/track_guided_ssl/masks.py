"""Region masks from the last-block attention, following DoRA's assignment scale.

The public MOT code L2-normalizes the softmax map and keeps patches strictly
above that normalized map's own mean. Prototypes stay on the Sinkhorn scale
and are not unit-normalized. The commented-out second global view and the
frame-loss accumulator outside the region loop in the public trainer are not
copied.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _replace_infs(values: torch.Tensor) -> torch.Tensor:
    inf = torch.isinf(values)
    if not bool(inf.any()):
        return values
    finite = values.masked_fill(inf, 0)
    if values.ndim == 3:
        peak = finite.amax(dim=(-1, -2))
        values = torch.where(inf, peak[:, None, None], values)
    else:
        values = torch.where(inf, finite.max(), values)
    return values


@torch.no_grad()
def sinkhorn(scores: torch.Tensor, epsilon: float = 0.05, iterations: int = 30) -> torch.Tensor:
    """scores (B, N, K) -> assignment (B, N, K). Each patch sums to 1 over K."""
    scaled = scores.float() / epsilon
    scaled = scaled - scaled.amax(dim=(-1, -2), keepdim=True)
    matrix = _replace_infs(torch.exp(scaled).transpose(-2, -1))
    matrix = matrix / matrix.sum(dim=(-1, -2), keepdim=True)
    regions = matrix.shape[1]
    patches = matrix.shape[2]
    for _ in range(iterations):
        matrix = matrix / matrix.sum(dim=2, keepdim=True)
        matrix = matrix / regions
        matrix = matrix / matrix.sum(dim=1, keepdim=True)
        matrix = matrix / patches
    matrix = matrix * patches
    return matrix.transpose(-2, -1)


def _concat_heads(tensor: torch.Tensor) -> torch.Tensor:
    """(B, heads, tokens, dim) including CLS -> (B, patches, heads*dim)."""
    patches = tensor[:, :, 1:, :]
    batch, heads, count, dim = patches.shape
    return patches.permute(0, 2, 1, 3).reshape(batch, count, heads * dim)


def prototypes(attn: torch.Tensor, query: torch.Tensor, patches: torch.Tensor, heads: torch.Tensor) -> torch.Tensor:
    """One frame. attn/query (B, heads, tokens, ...), patches (B, N, C) -> R (B, K, C)."""
    selected = attn[:, heads, 0, 1:]
    queries = _concat_heads(query)
    features = patches / patches.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    initial = torch.einsum("bkn,bnd->bkd", selected, queries)
    assignment = sinkhorn(features @ initial.transpose(-1, -2))
    # Do not unit-normalize. The public assignment already sets the scale.
    return torch.einsum("bnk,bnd->bkd", assignment, features)


def masks_from_prototypes(prototypes_r: torch.Tensor, key: torch.Tensor, size: int = 224) -> torch.Tensor:
    keys = _concat_heads(key)
    scale = keys.shape[-1] ** -0.5
    scores = torch.einsum("bkd,bnd->bkn", prototypes_r, keys) * scale
    attention = torch.softmax(scores.float(), dim=-1)
    attention = attention / attention.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    keep = attention > attention.mean(dim=-1, keepdim=True)
    grid = int(math.sqrt(keep.shape[-1]))
    maps = keep.float().reshape(keep.shape[0], keep.shape[1], grid, grid)
    return F.interpolate(maps, size=(size, size), mode="nearest")


def build_masks(
    attn: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    patches: torch.Tensor,
    heads: torch.Tensor,
    mode: str,
    size: int = 224,
) -> torch.Tensor:
    """attn/query/key (B, T, ...), patches (B, T, N, C) -> (B, T, K, H, W)."""
    batch, time = attn.shape[:2]
    if mode == "framewise_mask":
        frames = []
        for index in range(time):
            region = prototypes(attn[:, index], query[:, index], patches[:, index], heads)
            frames.append(masks_from_prototypes(region, key[:, index], size))
        return torch.stack(frames, dim=1)
    if mode not in ("track_mask", "cross_time_target"):
        raise ValueError(mode)
    anchor = prototypes(attn[:, 0], query[:, 0], patches[:, 0], heads)
    frames = [masks_from_prototypes(anchor, key[:, index], size) for index in range(time)]
    return torch.stack(frames, dim=1)


def apply_masks(images: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """images (B, T, V, 3, H, W), masks (B, T, V, K, H, W) -> (B, T, V, K, 3, H, W)."""
    return images[:, :, :, None] * masks[:, :, :, :, None]
