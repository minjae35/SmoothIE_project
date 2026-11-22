"""Index the UW RGB-D evaluation set. RGB crops only."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


def category_of(object_id: str) -> str:
    category, instance = object_id.rsplit("_", 1)
    if not instance.isdigit():
        raise ValueError(f"object id does not end with an instance number: {object_id}")
    return category


def iter_rgb_crops(root: Path):
    """Yield RGB crop paths. Depth and mask crops are skipped."""
    for path in root.rglob("*.png"):
        name = path.name
        if name.endswith("_depthcrop.png") or name.endswith("_maskcrop.png"):
            continue
        if not name.endswith("_crop.png"):
            continue
        yield path


def parse_crop_name(path: Path) -> tuple[str, str, int]:
    """Return object id, sequence id, frame index.

    Official names look like ``coffee_mug_3_2_15_crop.png``:
    object ``coffee_mug_3``, sequence ``2``, frame ``15``.
    Sequence and frame are the last two integer tokens.
    """
    stem = path.name[: -len("_crop.png")]
    parts = stem.split("_")
    if len(parts) < 4 or not parts[-1].isdigit() or not parts[-2].isdigit():
        raise ValueError(f"unexpected RGB crop name: {path.name}")
    frame = int(parts[-1])
    sequence = parts[-2]
    object_id = "_".join(parts[:-2])
    category_of(object_id)
    return object_id, sequence, frame


def build_index(root: Path) -> dict:
    root = root.resolve()
    grouped: dict[str, dict[str, list[tuple[int, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for path in iter_rgb_crops(root):
        object_id, sequence, frame = parse_crop_name(path)
        rel = path.relative_to(root).as_posix()
        grouped[object_id][sequence].append((frame, rel))

    objects = {}
    for object_id in sorted(grouped):
        sequences = {}
        for sequence in sorted(grouped[object_id], key=int):
            frames = sorted(grouped[object_id][sequence], key=lambda item: item[0])
            frame_ids = [frame for frame, _ in frames]
            if len(frame_ids) != len(set(frame_ids)):
                raise ValueError(f"duplicate frame ids in {object_id} sequence {sequence}")
            sequences[sequence] = [rel for _, rel in frames]
        objects[object_id] = {
            "category": category_of(object_id),
            "sequences": sequences,
        }
    return {"root": str(root), "objects": objects}


def summarize(index: dict) -> dict:
    objects = index["objects"]
    categories = defaultdict(list)
    sequence_counts = []
    frame_counts = []
    bad_sequence_count = []
    for object_id, record in objects.items():
        categories[record["category"]].append(object_id)
        n_seq = len(record["sequences"])
        sequence_counts.append(n_seq)
        if n_seq != 3:
            bad_sequence_count.append((object_id, sorted(record["sequences"], key=int)))
        for sequence, frames in record["sequences"].items():
            frame_counts.append(len(frames))

    frame_counts_sorted = sorted(frame_counts)
    def percentile(values: list[int], q: float) -> int:
        if not values:
            return 0
        idx = min(len(values) - 1, max(0, round((len(values) - 1) * q)))
        return values[idx]

    per_category = {name: len(ids) for name, ids in sorted(categories.items())}
    return {
        "n_objects": len(objects),
        "n_categories": len(categories),
        "n_rgb_images": sum(frame_counts),
        "sequences_per_object_min": min(sequence_counts) if sequence_counts else 0,
        "sequences_per_object_max": max(sequence_counts) if sequence_counts else 0,
        "objects_without_3_sequences": bad_sequence_count,
        "frames_per_sequence_min": frame_counts_sorted[0] if frame_counts_sorted else 0,
        "frames_per_sequence_median": percentile(frame_counts_sorted, 0.5),
        "frames_per_sequence_max": frame_counts_sorted[-1] if frame_counts_sorted else 0,
        "instances_per_category_min": min(per_category.values()) if per_category else 0,
        "instances_per_category_max": max(per_category.values()) if per_category else 0,
        "categories_with_at_least_3": sum(1 for n in per_category.values() if n >= 3),
        "per_category": per_category,
    }


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
