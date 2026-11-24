"""Lag-1 geometry on CORe50 development videos. No training.

Sequences are the development object-sessions already used for retrieval.
Adjacent distance is the cosine distance between consecutive frames. It is
not the ABO 5° small-bin distance.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pilot_smooth_distill import BlockStudent  # noqa: E402
from pilot_whole_partial import SELECTION, encode_numpy, uniform_average  # noqa: E402
from readout_data import list_sequences  # noqa: E402
from smoothie.data.core50 import DEV_CATEGORIES, DEV_GALLERY_SESSION, DEV_QUERY_SESSIONS, assert_development, development_protocol  # noqa: E402
from smoothie.engine.spatial_objective import family_mean_delta  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "core50_trajectory"
CACHE = ROOT / "outputs" / "smoothie_analysis" / "core50_consecutive_cls.npz"
DISTILL = ROOT / "outputs" / "smoothie_analysis" / "smooth_distill"
SEED = 0
METHODS = ("pixels", "frozen", "frozen_5view", "proposed", "control")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def progress(stage: str, **extra) -> None:
    payload = {"stage": stage, **extra}
    write_json(OUT / "progress.json", payload)
    print(json.dumps(payload), flush=True)


def load_frame(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    if rgb.size != (128, 128):
        side = max(rgb.size)
        canvas = Image.new("RGB", (side, side), (255, 255, 255))
        canvas.paste(rgb, ((side - rgb.size[0]) // 2, (side - rgb.size[1]) // 2))
        rgb = canvas
    return np.asarray(rgb.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8)


def trajectory(vectors: np.ndarray) -> dict:
    z = np.asarray(vectors, dtype=np.float64)
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    step = z[1:] - z[:-1]
    norm = np.linalg.norm(step, axis=1)
    adjacent = 1.0 - np.sum(z[1:] * z[:-1], axis=1)
    turns = []
    for position in range(len(step) - 1):
        if norm[position] < 1e-6 or norm[position + 1] < 1e-6:
            continue
        cosine = float(np.dot(step[position], step[position + 1]) / (norm[position] * norm[position + 1]))
        turns.append(float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))))
    hat = 2.0 * z[1:-1] - z[:-2]
    hat = hat / np.linalg.norm(hat, axis=1, keepdims=True)
    extrap = 1.0 - np.sum(hat * z[2:], axis=1)
    persist = 1.0 - np.sum(z[1:-1] * z[2:], axis=1)
    return {
        "adjacent": float(adjacent.mean()),
        "turning_deg": float(np.mean(turns)),
        "extrap_gain": float(persist.mean() - extrap.mean()),
        "n_steps": int(adjacent.size),
        "n_turns": int(len(turns)),
    }


def main() -> None:
    if (OUT / "report.json").exists():
        raise RuntimeError("the CORe50 trajectory report already exists")
    protocol = development_protocol()
    assert_development(protocol)
    selection = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    started = time.perf_counter()
    sequences = list_sequences()
    with np.load(CACHE, allow_pickle=True) as payload:
        stored = [str(key) for key in payload["sequence_id"]]
        wanted = [f"s{row['session']}/{row['object_id']}" for row in sequences]
        if stored != wanted:
            raise RuntimeError("frozen cache order does not match development sequences")
        frozen_bank = [np.array(payload["features"][index], dtype=np.float32, copy=True) for index in range(len(sequences))]
    for row, features in zip(sequences, frozen_bank):
        if features.shape[0] != len(row["paths"]):
            raise RuntimeError(f"{row['session']} {row['object_id']} cache length does not match the video")
        if int(row["category"]) not in DEV_CATEGORIES or int(row["session"]) not in (DEV_GALLERY_SESSION, *DEV_QUERY_SESSIONS):
            raise RuntimeError("a sequence left CORe50 development")
    progress("encode", sequences=len(sequences), frames=sum(len(row["paths"]) for row in sequences))
    device = torch.device("cuda:0")
    student = BlockStudent().to(device).eval()
    initial = {name: value.detach().cpu().clone() for name, value in student.trainable_state().items()}
    def encode(batch):
        with torch.inference_mode():
            return student.encode_cls(normalize_uint8(batch, device))

    probe = load_frame(sequences[0]["paths"][0])
    encoded = encode_numpy(encode, [probe])
    cached = frozen_bank[0][:1]
    cached = cached / np.linalg.norm(cached, axis=1, keepdims=True)
    if float(np.dot(encoded[0], cached[0])) < 0.999:
        raise RuntimeError("frozen cache does not match the current encoder")
    rows = []
    for index, row in enumerate(sequences):
        student.load_trainable(initial)
        student.eval()
        images = [load_frame(path) for path in row["paths"]]
        pixels = np.stack([image.reshape(-1).astype(np.float32) for image in images])
        banks = {
            "pixels": pixels,
            "frozen": frozen_bank[index],
            "frozen_5view": uniform_average(encode, images),
        }
        for name in ("proposed", "control"):
            student.load_trainable(torch.load(DISTILL / f"{name}.pt", map_location="cpu", weights_only=True)["trainable"])
            student.eval()
            banks[name] = encode_numpy(encode, images)
        scored = {name: trajectory(bank) for name, bank in banks.items()}
        rows.append({"object_id": row["object_id"], "session": int(row["session"]), "category": int(row["category"]), "frames": len(images), **{name: scored[name] for name in METHODS}})
        if index in {0, 14, 44}:
            progress("scored", index=index + 1)
        del images, pixels, banks
    labels = None
    means = {}
    contrasts = {}
    for name in METHODS:
        collected = defaultdict(list)
        for row in rows:
            collected[row["object_id"]].append(row[name])
        object_labels = sorted(collected)
        if labels is None:
            labels = object_labels
        if object_labels != labels:
            raise RuntimeError("object order changed")
        means[name] = {
            key: float(np.mean([np.mean([item[key] for item in collected[label]]) for label in labels]))
            for key in ("adjacent", "turning_deg", "extrap_gain")
        }
    for name in METHODS:
        if name == "frozen":
            continue
        contrasts[f"{name}_minus_frozen"] = {}
        for key in ("adjacent", "turning_deg", "extrap_gain"):
            left = np.asarray([float(np.mean([row[name][key] for row in rows if row["object_id"] == label])) for label in labels])
            right = np.asarray([float(np.mean([row["frozen"][key] for row in rows if row["object_id"] == label])) for label in labels])
            # family_mean_delta reports right minus left when called as (baseline, candidate)? Check call sites.
            contrasts[f"{name}_minus_frozen"][key] = family_mean_delta(right, left, labels, np.random.default_rng(SEED))
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection:
        raise RuntimeError("selection.json changed")
    report = {
        "training": False,
        "split": "development",
        "test_or_davis": False,
        "selection_json_updated": False,
        "sequences": len(rows),
        "objects": len(labels),
        "frames": int(sum(row["frames"] for row in rows)),
        "unit": "object-equal mean of its three development sessions",
        "adjacent_definition": "mean cosine distance between consecutive video frames",
        "means": means,
        "contrasts_minus_frozen": contrasts,
        "seconds": time.perf_counter() - started,
    }
    write_json(OUT / "report.json", report)
    progress("done")


if __name__ == "__main__":
    main()
