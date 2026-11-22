"""Validation retrieval protocol. Does not read the test split."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


def read_object_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def uniform_positions(n_frames: int, k: int) -> list[int]:
    """Deterministic unique positions spread across a sequence."""
    if k <= 0:
        raise ValueError("k must be positive")
    if n_frames < k:
        raise ValueError(f"sequence has {n_frames} frames, need {k}")
    positions = [int(i * n_frames / k) for i in range(k)]
    if len(set(positions)) != k or positions != sorted(positions):
        raise ValueError(f"uniform positions collided for n={n_frames}, k={k}: {positions}")
    return positions


def _sequence_order(sequences: dict) -> list[str]:
    return sorted(sequences, key=int)


def build_protocol(
    index: dict,
    object_ids: list[str],
    k_cap: int = 20,
    min_gallery_frames: int = 10,
) -> dict:
    objects = index["objects"]
    missing = [object_id for object_id in object_ids if object_id not in objects]
    if missing:
        raise KeyError(f"objects missing from index: {missing[:5]}")

    gallery_lengths = []
    for object_id in object_ids:
        sequences = objects[object_id]["sequences"]
        gallery_sequence = _sequence_order(sequences)[0]
        gallery_lengths.append(len(sequences[gallery_sequence]))
    n_min = min(gallery_lengths)
    if n_min < min_gallery_frames:
        raise RuntimeError(
            f"shortest validation gallery sequence has {n_min} frames. "
            "Not lowering K below the planned minimum."
        )
    k = min(k_cap, n_min)

    protocol_objects = {}
    for object_id in object_ids:
        record = objects[object_id]
        order = _sequence_order(record["sequences"])
        if len(order) != 3:
            raise RuntimeError(f"{object_id} does not have 3 sequences: {order}")
        sequences = {}
        retrieval = {}
        for sequence in order:
            paths = record["sequences"][sequence]
            sequences[sequence] = list(paths)
            positions = uniform_positions(len(paths), k)
            retrieval[sequence] = [paths[position] for position in positions]
        protocol_objects[object_id] = {
            "category": record["category"],
            "sequences": sequences,
            "retrieval": retrieval,
        }

    gallery_sequence = _sequence_order(next(iter(protocol_objects.values()))["retrieval"])[0]
    # Gallery id is the smallest sequence id. Confirm it is the same for every object.
    for object_id, record in protocol_objects.items():
        order = _sequence_order(record["retrieval"])
        if order[0] != gallery_sequence:
            raise RuntimeError(f"{object_id} gallery sequence is {order[0]}, expected {gallery_sequence}")

    return {
        "split": "val",
        "k": k,
        "k_cap": k_cap,
        "n_min_gallery_sequence": n_min,
        "gallery_sequence": gallery_sequence,
        "query_sequences": _sequence_order(next(iter(protocol_objects.values()))["retrieval"])[1:],
        "objects": protocol_objects,
    }


def load_index(path: Path) -> dict:
    return json.loads(path.read_text())


def category_members(protocol: dict) -> dict[str, list[str]]:
    grouped = defaultdict(list)
    for object_id, record in protocol["objects"].items():
        grouped[record["category"]].append(object_id)
    return {category: sorted(members) for category, members in grouped.items()}
