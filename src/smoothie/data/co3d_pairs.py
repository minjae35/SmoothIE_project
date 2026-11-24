"""CO3Dv2 train pairs. Holdout sequences are rejected, not sampled."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from PIL import Image

from smoothie.data.transforms import POLICY_PAD_SQUARE, geometry

ANGLE_LOW = 2.0
ANGLE_HIGH = 5.0


def valid_mask_mass(mass) -> bool:
    return mass not in (None, 0, 1_000_000)


def camera_center(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """World position of the camera. X_cam = X_world @ R + T."""
    rotation = np.asarray(rotation, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64)
    return -translation @ rotation.T


def pairwise_ray_angles(centers: np.ndarray) -> np.ndarray:
    """Angle at the origin between camera positions, in degrees."""
    centers = np.asarray(centers, dtype=np.float64)
    if centers.ndim != 2 or centers.shape[1] != 3:
        raise ValueError("centers must be (N, 3)")
    directions = centers / np.linalg.norm(centers, axis=1, keepdims=True)
    cosine = np.clip(directions @ directions.T, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def select_viewpoint_pairs(
    angles: np.ndarray,
    limit: int,
    rng: np.random.Generator,
    low: float = ANGLE_LOW,
    high: float = ANGLE_HIGH,
) -> list[tuple[int, int, float]]:
    """Pairs whose object-centric angle is in [low, high). Each frame is used at most four times."""
    if angles.ndim != 2 or angles.shape[0] != angles.shape[1]:
        raise ValueError("angles must be square")
    first, second = np.triu_indices(angles.shape[0], 1)
    keep = (angles[first, second] >= low) & (angles[first, second] < high)
    candidates = np.stack([first[keep], second[keep]], axis=1)
    if len(candidates) == 0 or limit <= 0:
        return []
    order = rng.permutation(len(candidates))
    chosen = []
    uses: dict[int, int] = defaultdict(int)
    for index in order:
        left = int(candidates[index, 0])
        right = int(candidates[index, 1])
        if uses[left] >= 4 or uses[right] >= 4:
            continue
        chosen.append((left, right, float(angles[left, right])))
        uses[left] += 1
        uses[right] += 1
        if len(chosen) >= limit:
            break
    return chosen


def natural_plate(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Real background with the donor object removed, then a mild blur.

    Foreground pixels are filled with the median background color and the
    plate is softened by 8x so the donor object does not remain as a second
    object. Scene color stays; this is not a flat gray field.
    """
    if mask.ndim == 3:
        mask = mask[..., 0]
    alpha = mask.astype(np.float32) / 255.0
    background = alpha < 0.25
    plate = np.array(image, copy=True)
    if int(background.sum()) > 50:
        plate[~background] = np.median(image[background], axis=0)
    height, width = plate.shape[:2]
    small = Image.fromarray(plate).resize((max(8, width // 8), max(8, height // 8)), Image.Resampling.BILINEAR)
    return np.asarray(small.resize((width, height), Image.Resampling.BILINEAR), dtype=np.uint8)


def composite_foreground(image: np.ndarray, mask: np.ndarray, plate: np.ndarray) -> np.ndarray:
    """Keep the foreground and replace the background. The plate is resized to the image."""
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask.shape[:2] != image.shape[:2]:
        raise ValueError("mask and image sizes differ")
    if plate.shape[:2] != image.shape[:2]:
        plate = np.asarray(
            Image.fromarray(plate).resize((image.shape[1], image.shape[0]), Image.Resampling.BICUBIC),
            dtype=np.uint8,
        )
    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    mixed = image.astype(np.float32) * alpha + plate.astype(np.float32) * (1.0 - alpha)
    return np.clip(np.rint(mixed), 0, 255).astype(np.uint8)


def model_input(rgb: np.ndarray) -> np.ndarray:
    """Pad-to-square 224 NCHW uint8, the same geometry as official evaluation."""
    image = geometry(Image.fromarray(np.asarray(rgb, dtype=np.uint8)), POLICY_PAD_SQUARE)
    return np.transpose(np.asarray(image, dtype=np.uint8), (2, 0, 1))


def assert_train_only(sequence_names: set[str], holdout_names: set[str]) -> None:
    shared = sequence_names & holdout_names
    if shared:
        raise RuntimeError(f"holdout sequences entered the train pool: {sorted(shared)[:5]}")
