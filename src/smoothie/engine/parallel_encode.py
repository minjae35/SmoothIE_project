"""Evaluation-only CLS encoding across one or two GPUs.

Training stays on its original device. This splits the existing batch list,
runs an independent replica on each GPU, and concatenates rows in the
original order. Five-view shifts are built once and keep the same batch
boundaries as the single-GPU encoder.
"""

from __future__ import annotations

import copy
from threading import Thread

import numpy as np
import torch
from torch.nn import functional as F

from smoothie.models.smoothie import normalize_uint8


def encoding_devices(requested: list[str] | None = None) -> list[torch.device]:
    if requested is not None:
        return [torch.device(name) for name in requested]
    if not torch.cuda.is_available():
        return [torch.device("cpu")]
    return [torch.device(f"cuda:{index}") for index in range(torch.cuda.device_count())]


def batch_starts(count: int, batch_size: int) -> list[int]:
    if count < 0 or batch_size < 1:
        raise ValueError("a batch needs a non-negative image count and a positive size")
    return list(range(0, count, batch_size))


def replicas(model: torch.nn.Module, devices: list[torch.device]) -> list[torch.nn.Module]:
    """One independent module per device. The original is reused only once."""
    clones = []
    used_original = False
    current = next(model.parameters()).device
    for device in devices:
        if current == device and not used_original:
            model.eval()
            clones.append(model)
            used_original = True
            continue
        clone = copy.deepcopy(model).to(device)
        clone.eval()
        clones.append(clone)
    return clones


def _rows_for_starts(model, device: torch.device, images: list[np.ndarray], starts: list[int], batch_size: int) -> list[torch.Tensor]:
    if device.type == "cuda":
        torch.cuda.set_device(device)
    rows = []
    for start in starts:
        batch = torch.stack([_to_tensor(image) for image in images[start : start + batch_size]])
        with torch.no_grad():
            rows.append(model.encode_cls(normalize_uint8(batch, device)).float().cpu())
    return rows


def _to_tensor(image: np.ndarray) -> torch.Tensor:
    array = np.asarray(image, dtype=np.uint8)
    return torch.from_numpy(np.array(array, copy=True)).permute(2, 0, 1).contiguous()


def _encode_batches(model, images: list[np.ndarray], devices: list[torch.device], batch_size: int) -> torch.Tensor:
    starts = batch_starts(len(images), batch_size)
    if not starts:
        return torch.empty(0, 768)
    groups = [starts[index::len(devices)] for index in range(len(devices))]
    clones = replicas(model, devices)
    buckets: list[list[torch.Tensor] | None] = [None] * len(devices)
    errors: list[BaseException] = []

    def run(index: int) -> None:
        try:
            buckets[index] = _rows_for_starts(clones[index], devices[index], images, groups[index], batch_size)
        except BaseException as exc:  # noqa: BLE001 - re-raised after the workers join
            errors.append(exc)

    workers = [Thread(target=run, args=(index,)) for index in range(len(devices))]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    if errors:
        raise errors[0]
    by_start = {}
    for starts_for_device, rows in zip(groups, buckets):
        if rows is None or len(rows) != len(starts_for_device):
            raise RuntimeError("a GPU worker returned the wrong number of batches")
        for start, row in zip(starts_for_device, rows):
            by_start[start] = row
    ordered = [by_start[start] for start in starts]
    return torch.cat(ordered, dim=0)


def encode_cls_rows(model, images: list[np.ndarray], devices: list[str] | None = None, batch_size: int = 64) -> np.ndarray:
    """L2-normalized CLS rows in the same order as the input images."""
    chosen = encoding_devices(devices)
    if len(chosen) == 1 and next(model.parameters()).device == chosen[0]:
        from pilot_constrained_whole import encode_model

        return encode_model(model, images, chosen[0])
    encoded = _encode_batches(model, images, chosen, batch_size)
    if encoded.numel() == 0:
        return encoded.numpy()
    return F.normalize(encoded, dim=-1).numpy()


def encode_uniform_rows(model, images: list[np.ndarray], devices: list[str] | None = None, batch_size: int = 64) -> np.ndarray:
    """Fixed 5-view average. Shifts are created once, then encoded in the original batch order."""
    from pilot_whole_partial import SHIFTS, shift_white

    chosen = encoding_devices(devices)
    if len(chosen) == 1 and next(model.parameters()).device == chosen[0]:
        from pilot_whole_partial import uniform_average

        def encode(batch):
            return model.encode_cls(normalize_uint8(batch, chosen[0]))

        was = model.training
        model.eval()
        with torch.no_grad():
            averaged = uniform_average(encode, images)
        if was:
            model.train()
        return averaged
    shifted = [shift_white(image, dx, dy) for image in images for dx, dy in SHIFTS]
    encoded = _encode_batches(model, shifted, chosen, batch_size)
    if encoded.numel() == 0:
        return np.empty((0, 768), dtype=np.float32)
    normalized = F.normalize(encoded, dim=-1).numpy().reshape(len(images), len(SHIFTS), -1)
    mean = normalized.mean(axis=1)
    return mean / np.linalg.norm(mean, axis=1, keepdims=True)
