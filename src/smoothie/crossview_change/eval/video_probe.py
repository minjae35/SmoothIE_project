"""SSv2 pilot probe: 50 fit and 10 validation clips per class, 8-frame concat."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch

from smoothie.crossview_change.eval.images import encode_center
from smoothie.crossview_change.eval.readout import fit_adam_linear, predict_linear, project_readouts
from smoothie.crossview_change.io_utils import read_json, write_json
from smoothie.crossview_change.paths import FEATURE_DIR, SSV2_ROOT


def _norm(text: str) -> str:
    text = text.lower().replace("[something]", "something").replace("[some substance]", "some substance")
    return " ".join(re.sub(r"[^a-z ]", "", text).split())


def _hash(clip_id: str) -> int:
    return int.from_bytes(hashlib.sha256(f"ssv2-probe|{clip_id}".encode()).digest()[:8], "little")


def pilot_split() -> dict:
    destination = SSV2_ROOT / "pilot_split.json"
    if destination.is_file():
        return read_json(destination)
    labels = json.loads((SSV2_ROOT / "labels" / "labels.json").read_text())
    by_norm = {_norm(name): int(index) for name, index in labels.items()}
    train = json.loads((SSV2_ROOT / "labels" / "train.json").read_text())
    grouped: dict[int, list[tuple[int, str]]] = {index: [] for index in range(174)}
    for item in train:
        class_index = by_norm[_norm(item["template"])]
        grouped[class_index].append((_hash(item["id"]), item["id"]))
    fit, validation, short = [], [], []
    for class_index in range(174):
        rows = sorted(grouped[class_index])
        heldout = [clip_id for digest, clip_id in rows if (digest / 2**64) >= 0.9]
        development = [clip_id for digest, clip_id in rows if (digest / 2**64) < 0.9]
        chosen_fit = development[:50]
        chosen_val = heldout[:10]
        if len(chosen_fit) < 50 or len(chosen_val) < 10:
            short.append({"class": class_index, "fit": len(chosen_fit), "validation": len(chosen_val)})
        fit.extend({"id": clip_id, "class": class_index} for clip_id in chosen_fit)
        validation.extend({"id": clip_id, "class": class_index} for clip_id in chosen_val)
    payload = {"fit": fit, "validation": validation, "short_classes": short, "hash": "sha256(ssv2-probe|clip_id)"}
    write_json(destination, payload)
    return payload


def sample_frames(path: Path, count: int = 8) -> list[np.ndarray] | None:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if len(frames) < count:
        return None
    indices = np.linspace(0, len(frames) - 1, count)
    return [frames[int(round(index))] for index in indices]


def _temporary_images(clips: list[dict], root: Path) -> list[Path]:
    paths = []
    for clip in clips:
        frame_paths = [root / "_frames" / clip["id"] / f"{index:02d}.jpg" for index in range(8)]
        if all(path.is_file() for path in frame_paths):
            paths.extend(frame_paths)
            continue
        video = root / f"{clip['id']}.webm"
        frames = sample_frames(video)
        if frames is None:
            raise FileNotFoundError(video)
        for path, frame in zip(frame_paths, frames):
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), frame)
        paths.extend(frame_paths)
    return paths


def clip_matrix(cls: np.ndarray, patch: np.ndarray, weight: np.ndarray, readout: str) -> np.ndarray:
    projected = project_readouts(cls.astype(np.float32), patch.astype(np.float32), weight)[readout]
    return projected.reshape(-1, 8 * projected.shape[-1])


def prepare_video(device: torch.device) -> dict:
    split = pilot_split()
    root = SSV2_ROOT / "clips"
    fit_paths = _temporary_images(split["fit"], root)
    val_paths = _temporary_images(split["validation"], root)
    fit_cls, fit_patch = encode_center(fit_paths, FEATURE_DIR / "ssv2_pilot_fit.npz", device)
    val_cls, val_patch = encode_center(val_paths, FEATURE_DIR / "ssv2_pilot_val.npz", device)
    return {
        "fit_cls": fit_cls,
        "fit_patch": fit_patch,
        "val_cls": val_cls,
        "val_patch": val_patch,
        "fit_y": np.asarray([item["class"] for item in split["fit"]], dtype=np.int64),
        "val_y": np.asarray([item["class"] for item in split["validation"]], dtype=np.int64),
        "clip": np.asarray([item["id"] for item in split["validation"]]),
        "short_classes": len(split["short_classes"]),
    }


def evaluate_video(prepared: dict, weight: np.ndarray, readout: str, device: torch.device) -> dict:
    fit_x = clip_matrix(prepared["fit_cls"], prepared["fit_patch"], weight, readout)
    val_x = clip_matrix(prepared["val_cls"], prepared["val_patch"], weight, readout)
    model = fit_adam_linear(fit_x, prepared["fit_y"], 174, device=str(device))
    prediction = predict_linear(val_x, model, device=str(device))
    correct = (prediction == prepared["val_y"]).astype(np.float64)
    return {
        "top1": float(correct.mean()),
        "correct": correct,
        "clip": prepared["clip"],
        "short_classes": prepared["short_classes"],
    }
