"""Three equal-weight upper-triangular pair groups. No extra regularizers."""

from __future__ import annotations

import numpy as np
import torch

from smoothie.crossview_change.models.linear_representation import representation


def batch_layout(n_sequences: int = 8, n_times: int = 4, n_cameras: int = 2) -> dict[str, np.ndarray]:
    count = n_sequences * n_times * n_cameras
    index = np.arange(count)
    per_sequence = n_times * n_cameras
    sequence = index // per_sequence
    time = (index % per_sequence) // n_cameras
    camera = index % n_cameras
    state = sequence * n_times + time
    return {"sequence": sequence, "time": time, "camera": camera, "state": state}


def upper_group_masks(layout: dict[str, np.ndarray] | None = None) -> list[np.ndarray]:
    layout = batch_layout() if layout is None else layout
    count = layout["state"].shape[0]
    left, right = np.triu_indices(count, k=1)
    same_state = layout["state"][left] == layout["state"][right]
    same_sequence = layout["sequence"][left] == layout["sequence"][right]
    groups = [
        same_state,
        same_sequence & ~same_state,
        ~same_sequence,
    ]
    masks = []
    for group in groups:
        mask = np.zeros((count, count), dtype=bool)
        mask[left[group], right[group]] = True
        if not mask.any():
            raise RuntimeError("a pair group is empty")
        masks.append(mask)
    return masks


def relational_loss(embedding: torch.Tensor, target: torch.Tensor, masks: list[torch.Tensor]) -> torch.Tensor:
    gram = embedding @ embedding.T
    error = (gram - target).square()
    terms = []
    for mask in masks:
        if int(mask.sum()) == 0:
            raise RuntimeError("a pair group is empty")
        terms.append(error[mask].mean())
    return torch.stack(terms).mean()


def build_target(
    teacher: torch.Tensor,
    shared_rows: torch.Tensor,
    state_index: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    if alpha < 0.0 or alpha > 0.5 + 1e-6:
        raise ValueError(f"alpha must stay within the frozen cap, got {alpha}")
    observation = teacher.detach()
    kernel = (1.0 - alpha) * (observation @ observation.T)
    if alpha > 0.0:
        shared = shared_rows[state_index]
        kernel = kernel + alpha * (shared @ shared.T)
    return kernel


def loss_from_cached(
    cls_tokens: torch.Tensor,
    patch_means: torch.Tensor,
    weight: torch.Tensor,
    teacher: torch.Tensor,
    shared_rows: torch.Tensor,
    state_index: torch.Tensor,
    alpha: float,
    masks: list[torch.Tensor],
) -> torch.Tensor:
    embedding = representation(cls_tokens, patch_means, weight)
    target = build_target(teacher, shared_rows, state_index, alpha)
    return relational_loss(embedding, target, masks)
