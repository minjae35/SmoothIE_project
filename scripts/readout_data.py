"""Cached CLS and CORe50 development sequences for the 16-tap readout."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from smoothie.data.distill_split import SEED
from smoothie.engine.quadratic_target import consecutive_runs, quadratic_targets
from smoothie.metrics.common import l2_normalize_rows

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "outputs" / "smoothie_train" / "pair_catalog.json"
SPLIT_DIR = ROOT / "outputs" / "smoothie_analysis" / "temporal_distill_pilot"
CORE_DATA = Path("/workspace/datasets/CORe50")
CORE_CACHE = ROOT / "outputs" / "smoothie_analysis" / "core50_consecutive_cls.npz"
DEV_OBJECTS = {2: (6, 7, 8, 9, 10), 5: (21, 22, 23, 24, 25), 8: (36, 37, 38, 39, 40)}
DEV_CATEGORIES = (2, 5, 8)
DEV_GALLERY_SESSION = 2
DEV_QUERY_SESSIONS = (4, 6)


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def load_catalog() -> dict[str, dict]:
    payload = json.loads(CATALOG.read_text())
    return {row["spin_id"]: row for row in payload["spins"]}


def pack_arrays(azimuths: np.ndarray, raw: np.ndarray) -> dict:
    targets, valid = quadratic_targets(raw, azimuths)
    run_id = np.full(len(azimuths), -1, dtype=np.int64)
    for number, run in enumerate(consecutive_runs(azimuths)):
        run_id[run] = number
    return {
        "azimuths": np.asarray(azimuths, dtype=np.int64),
        "raw": np.asarray(raw, dtype=np.float32),
        "unit": l2_normalize_rows(raw).astype(np.float32),
        "target": targets.astype(np.float32),
        "valid": valid,
        "run_id": run_id,
        "index": {int(azimuth): index for index, azimuth in enumerate(azimuths)},
    }


def teacher_cache(catalog: dict[str, dict], split: dict) -> dict[str, dict]:
    path = SPLIT_DIR / "teacher_cls.npz"
    wanted = split["fit_spins"] + split["holdout_spins"]
    if path.exists():
        payload = np.load(path, allow_pickle=True)
        stored_ids = [str(item) for item in payload["spin_id"].tolist()]
        if stored_ids == wanted:
            packed = {}
            for index, spin_id in enumerate(stored_ids):
                packed[spin_id] = pack_arrays(
                    np.array(payload["azimuths"][index], copy=True),
                    np.array(payload["raw"][index], dtype=np.float32, copy=True),
                )
            payload.close()
            print(f"reused teacher cache {len(packed)}", flush=True)
            return packed
        payload.close()
    raise RuntimeError(f"missing teacher cache at {path}")


def list_sequences() -> list[dict]:
    sequences = []
    allowed_sessions = {DEV_GALLERY_SESSION, *DEV_QUERY_SESSIONS}
    for category, objects in DEV_OBJECTS.items():
        for object_id in objects:
            for session in (DEV_GALLERY_SESSION, *DEV_QUERY_SESSIONS):
                folder = CORE_DATA / f"s{session}" / f"o{object_id}"
                paths = sorted(folder.glob("*.png"), key=lambda path: int(path.stem.split("_")[-1]))
                if not paths:
                    raise RuntimeError(f"missing development frames in {folder}")
                indexes = [int(path.stem.split("_")[-1]) for path in paths]
                if any(right - left != 1 for left, right in zip(indexes, indexes[1:])):
                    raise RuntimeError(f"temporal gap inside {folder}")
                sequences.append(
                    {
                        "category": category,
                        "object_id": f"o{object_id}",
                        "session": session,
                        "paths": paths,
                        "frame_index": indexes,
                    }
                )
    if {row["session"] for row in sequences} != allowed_sessions:
        raise RuntimeError("development sessions were not all found")
    if {row["category"] for row in sequences} != set(DEV_CATEGORIES):
        raise RuntimeError("development categories were not all found")
    return sequences


def category_gap(sequences: list[dict]) -> dict:
    centroids = []
    labels = []
    for object_id in sorted({row["object_id"] for row in sequences}):
        rows = [row for row in sequences if row["object_id"] == object_id]
        stacked = np.concatenate([row["features"] for row in rows])
        mean = stacked.mean(axis=0)
        centroids.append(mean / max(float(np.linalg.norm(mean)), 1e-12))
        labels.append(rows[0]["category"])
    points = np.stack(centroids)
    within = []
    between = []
    for left in range(len(labels)):
        for right in range(left + 1, len(labels)):
            value = float(np.dot(points[left], points[right]))
            if labels[left] == labels[right]:
                within.append(value)
            else:
                between.append(value)
    return {
        "category_gap": float(np.mean(within) - np.mean(between)),
        "within_category_cosine": float(np.mean(within)),
        "between_category_cosine": float(np.mean(between)),
        "n_within": len(within),
        "n_between": len(between),
    }
