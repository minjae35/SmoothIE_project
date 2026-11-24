"""CPU checks for the CO3Dv2 LoRA objective and pair rules."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smoothie.data.co3d_pairs import (  # noqa: E402
    camera_center,
    composite_foreground,
    pairwise_ray_angles,
    select_viewpoint_pairs,
    valid_mask_mass,
)
from smoothie.engine.co3d_objective import (  # noqa: E402
    BACKGROUND_WEIGHT,
    NEGATIVE_CEILING,
    PROBE_BACKGROUND_DISTANCE,
    PROBE_VIEW_DISTANCE,
    balanced_pair_loss,
    downstream_go,
    holdout_promising,
)
from smoothie.models.lora_student import QVLoRALinear  # noqa: E402


def test_ray_angle_is_object_centric():
    centers = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    angles = pairwise_ray_angles(centers)
    assert abs(angles[0, 1] - 90.0) < 1e-6


def test_camera_center_roundtrip():
    rotation = np.eye(3)
    translation = np.asarray([0.2, -0.4, 1.5])
    center = camera_center(rotation, translation)
    assert np.allclose(center, -translation)


def test_pairs_stay_inside_two_to_five_degrees():
    angles = np.array(
        [
            [0, 1.5, 3.0, 8.0],
            [1.5, 0, 4.5, 30.0],
            [3.0, 4.5, 0, 2.2],
            [8.0, 30.0, 2.2, 0],
        ],
        dtype=np.float64,
    )
    chosen = select_viewpoint_pairs(angles, limit=10, rng=np.random.default_rng(0))
    assert chosen
    assert all(2.0 <= angle < 5.0 for _i, _j, angle in chosen)


def test_empty_masks_are_rejected():
    assert valid_mask_mass(1200.0)
    assert not valid_mask_mass(0)
    assert not valid_mask_mass(1_000_000)
    assert not valid_mask_mass(None)


def test_composite_keeps_opaque_foreground():
    image = np.zeros((6, 8, 3), dtype=np.uint8)
    image[:, :] = (10, 20, 30)
    mask = np.zeros((6, 8), dtype=np.uint8)
    mask[1:4, 2:5] = 255
    plate = np.full_like(image, 200)
    mixed = composite_foreground(image, mask, plate)
    assert np.array_equal(mixed[1:4, 2:5], image[1:4, 2:5])
    assert np.array_equal(mixed[0, 0], plate[0, 0])


def test_lora_b_zero_matches_frozen_qkv():
    linear = nn.Linear(4, 12)
    wrapped = QVLoRALinear(linear, rank=2, alpha=2.0)
    source = torch.randn(3, 4)
    with torch.no_grad():
        assert torch.allclose(wrapped(source), linear(source))


def test_negative_hinge_is_silent_below_the_ceiling():
    anchor = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    view = anchor.clone()
    background = anchor.clone()
    side = float(np.sqrt(1 - 0.4**2))
    negative = torch.tensor([[0.4, side], [side, 0.4]])
    # each row has cosine 0.4 with the anchor, under the 0.50 ceiling
    out = balanced_pair_loss(anchor, view, background, negative)
    assert float(out["negative_hinge"]) == 0.0
    assert float(out["view_distance"]) == 0.0


def test_negative_hinge_fires_only_above_the_ceiling():
    anchor = torch.ones(2, 2)
    out = balanced_pair_loss(anchor, anchor, anchor, anchor.clone())
    assert abs(float(out["negative_hinge"]) - (1.0 - NEGATIVE_CEILING)) < 1e-5


def test_background_weight_balances_the_probe_distances():
    assert abs(BACKGROUND_WEIGHT * PROBE_BACKGROUND_DISTANCE - PROBE_VIEW_DISTANCE) < 1e-8


def test_holdout_gate_rejects_a_merge_and_accepts_a_small_gain():
    frozen = {
        "small_distance": 0.04,
        "large_distance": 0.20,
        "different_sequence_cosine": 0.10,
        "normalized_effective_rank": 0.10,
        "mean_variance": 0.001,
    }
    better = dict(frozen)
    better["small_distance"] = 0.03
    assert holdout_promising(frozen, better)["promising"]
    merged = dict(better)
    merged["different_sequence_cosine"] = 0.20
    assert "objects_merged" in holdout_promising(frozen, merged)["reasons"]


def test_downstream_go_needs_a_retrieval_gain():
    frozen = {
        "primary_mean_d": 0.02,
        "normalized_effective_rank": 0.1,
        "mean_variance": 0.001,
        "same_category_mAP": 0.38,
        "same_category_recall_at_1": 0.53,
    }
    smoother_only = dict(frozen)
    smoother_only["primary_mean_d"] = 0.015
    assert "no_downstream_gain" in downstream_go(frozen, smoother_only)["reasons"]
    gained = dict(smoother_only)
    gained["same_category_mAP"] = 0.39
    assert downstream_go(frozen, gained)["go"]
