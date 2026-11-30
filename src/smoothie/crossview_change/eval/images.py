"""Center-image DINOv2 cache for datasets that are not DexYCB."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from smoothie.crossview_change.features.cache_frozen import _encode, load_backbone
from smoothie.crossview_change.features.preprocess import resize_white
from smoothie.crossview_change.spec import IMAGENET_MEAN, IMAGENET_STD


def encode_center(paths: list[Path], destination: Path, device: torch.device, batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        with np.load(destination) as stored:
            if len(stored["cls"]) == len(paths):
                return stored["cls"].copy(), stored["patch"].copy()
    model = load_backbone(device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    cls_out = np.zeros((len(paths), 768), dtype=np.float16)
    patch_out = np.zeros_like(cls_out)
    cursor = 0
    while cursor < len(paths):
        images = []
        for path in paths[cursor : cursor + batch_size]:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(path)
            images.append(resize_white(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
        batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(device, non_blocking=True)
        with torch.inference_mode():
            cls, patch = _encode(model, batch, mean, std)
        cls_out[cursor : cursor + len(images)] = cls.cpu().numpy().astype(np.float16)
        patch_out[cursor : cursor + len(images)] = patch.cpu().numpy().astype(np.float16)
        cursor += len(images)
        if cursor % 2048 < batch_size:
            print(f"encoded {cursor}/{len(paths)} {destination.name}", flush=True)
    np.savez(destination, cls=cls_out, patch=patch_out)
    return cls_out, patch_out
