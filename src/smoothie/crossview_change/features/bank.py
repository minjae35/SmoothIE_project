"""In-memory view of cached CLS, patch means, teacher q, and center features."""

from __future__ import annotations

import math

import numpy as np

from smoothie.crossview_change.features.cache_frozen import cache_path
from smoothie.crossview_change.spec import TRAIN_CAMERAS


def teacher_from_shifts(cls_shifts: np.ndarray, patch_shifts: np.ndarray) -> np.ndarray:
    """cls/patch [..., 5, 768] unit vectors -> teacher [..., 1536]."""
    cls_mean = cls_shifts.astype(np.float32).mean(axis=-2)
    patch_mean = patch_shifts.astype(np.float32).mean(axis=-2)
    cls_mean /= np.maximum(np.linalg.norm(cls_mean, axis=-1, keepdims=True), 1e-8)
    patch_mean /= np.maximum(np.linalg.norm(patch_mean, axis=-1, keepdims=True), 1e-8)
    return np.concatenate([cls_mean, patch_mean], axis=-1) / math.sqrt(2.0)


def center_from_shift0(cls_shifts: np.ndarray, patch_shifts: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [cls_shifts[..., 0, :].astype(np.float32), patch_shifts[..., 0, :].astype(np.float32)],
        axis=-1,
    ) / math.sqrt(2.0)


class SequenceCache:
    def __init__(self, relative: str):
        path = cache_path(relative)
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path) as stored:
            self.frames = stored["frames"].astype(np.int32)
            self.cameras = stored["cameras"].astype(np.int32)
            self.cls = stored["cls"]
            self.patch = stored["patch"]
            failed_camera = stored["failed_camera"] if "failed_camera" in stored.files else np.zeros(0, np.int32)
            failed_frame = stored["failed_frame"] if "failed_frame" in stored.files else np.zeros(0, np.int32)
        self.frame_index = {int(frame): index for index, frame in enumerate(self.frames)}
        self.camera_index = {int(camera): index for index, camera in enumerate(self.cameras)}
        self.failed = {(int(camera), int(frame)) for camera, frame in zip(failed_camera, failed_frame)}
        self.teacher = teacher_from_shifts(self.cls, self.patch).astype(np.float32)
        self.center = center_from_shift0(self.cls, self.patch).astype(np.float32)

    def usable(self, camera: int, frame: int) -> bool:
        """A decode failure is stored as zeros and must not enter a covariance."""
        camera, frame = int(camera), int(frame)
        if (camera, frame) in self.failed:
            return False
        if camera not in self.camera_index or frame not in self.frame_index:
            return False
        vector = self.q(camera, frame)
        return bool(np.isfinite(vector).all() and np.linalg.norm(vector) > 1e-6)

    def q(self, camera: int, frame: int) -> np.ndarray:
        return self.teacher[self.camera_index[camera], self.frame_index[frame]]

    def z0(self, camera: int, frame: int) -> np.ndarray:
        return self.center[self.camera_index[camera], self.frame_index[frame]]

    def shift(self, camera: int, frame: int, shift_index: int) -> tuple[np.ndarray, np.ndarray]:
        row = self.camera_index[camera]
        column = self.frame_index[frame]
        return self.cls[row, column, shift_index].astype(np.float32), self.patch[row, column, shift_index].astype(np.float32)


def unique_slots(sequence: dict) -> list[tuple[int, int]]:
    seen = []
    for slot in sequence["sampled"]:
        key = (int(slot["t"]), int(slot["sign"]))
        if key not in seen:
            seen.append(key)
    return seen


def ordered_slots(sequence: dict) -> list[tuple[int, int]]:
    return sorted(((int(slot["t"]), int(slot["sign"])) for slot in sequence["sampled"]), key=lambda item: (item[0], item[1]))


def train_cameras(sequence: dict) -> list[int]:
    return [camera for camera in sequence["cameras"] if camera in TRAIN_CAMERAS]
