"""Long-side 224, white pad, then the five frozen pixel shifts."""

from __future__ import annotations

import cv2
import numpy as np

from smoothie.crossview_change.spec import SHIFTS


def resize_white(image: np.ndarray, size: int = 224) -> np.ndarray:
    height, width = image.shape[:2]
    if height >= width:
        resized_h = size
        resized_w = max(1, int(round(width * size / height)))
    else:
        resized_w = size
        resized_h = max(1, int(round(height * size / width)))
    interpolation = cv2.INTER_AREA if max(height, width) > size else cv2.INTER_LINEAR
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=interpolation)
    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    y0 = (size - resized_h) // 2
    x0 = (size - resized_w) // 2
    canvas[y0 : y0 + resized_h, x0 : x0 + resized_w] = resized
    return canvas


def shift_white(image: np.ndarray, dx: int, dy: int) -> np.ndarray:
    if dx == 0 and dy == 0:
        return image
    output = np.full_like(image, 255)
    height, width = image.shape[:2]
    src_x0, src_x1 = max(0, -dx), min(width, width - dx)
    src_y0, src_y1 = max(0, -dy), min(height, height - dy)
    dst_x0, dst_y0 = max(0, dx), max(0, dy)
    output[dst_y0 : dst_y0 + (src_y1 - src_y0), dst_x0 : dst_x0 + (src_x1 - src_x0)] = image[src_y0:src_y1, src_x0:src_x1]
    return output


def five_shifts(image: np.ndarray) -> np.ndarray:
    base = resize_white(image)
    frames = [shift_white(base, dx, dy) for dx, dy in SHIFTS]
    return np.stack(frames, axis=0)
