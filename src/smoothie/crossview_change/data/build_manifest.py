"""Fixed DexYCB manifest. One seed, no motion or confidence filtering."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import yaml

from smoothie.crossview_change.io_utils import sha256_json, write_json
from smoothie.crossview_change.paths import DEX_ROOT, MANIFEST
from smoothie.crossview_change.spec import (
    CALIBRATION_SUBJECTS,
    FIT_SUBJECTS,
    HELDOUT_CAMERAS,
    LAGS,
    S1_TEST,
    S1_TRAIN,
    S1_VAL,
    SERIALS,
    SUBJECTS,
    TRAIN_CAMERAS,
)


def role_of(subject_index: int) -> str:
    if subject_index in FIT_SUBJECTS:
        return "fit"
    if subject_index in CALIBRATION_SUBJECTS:
        return "calibration"
    if subject_index in S1_VAL:
        return "val"
    if subject_index in S1_TEST:
        return "test"
    if subject_index in S1_TRAIN:
        return "train"
    return "unused"


def cameras_for(role: str) -> tuple[int, ...]:
    if role == "val":
        return tuple(range(len(SERIALS)))
    if role in {"fit", "calibration", "train"}:
        return TRAIN_CAMERAS
    return tuple(range(len(SERIALS)))


def sequence_rng(subject_index: int, sequence_name: str, manifest_seed: int = 20261129) -> np.random.Generator:
    token = f"{manifest_seed}|{subject_index}|{sequence_name}".encode()
    seed = int.from_bytes(hashlib.sha256(token).digest()[:8], "little") % (2**32)
    return np.random.default_rng(seed)


def _stride_frames(camera_dir: Path, num_frames: int, stride: int) -> set[int]:
    found = set()
    for frame in range(0, num_frames, stride):
        path = camera_dir / f"color_{frame:06d}.jpg"
        if path.is_file() and path.stat().st_size > 0:
            found.add(frame)
    return found


def _quartet_ok(frame_set: set[int], anchor: int, sign: int) -> bool:
    return all(anchor + sign * lag in frame_set for lag in (0, *LAGS))


def build_sequence(subject_index: int, sequence_dir: Path, manifest_seed: int, anchors: int, stride: int) -> dict:
    meta_path = sequence_dir / "meta.yml"
    with open(meta_path) as handle:
        meta = yaml.safe_load(handle)
    num_frames = int(meta["num_frames"])
    role = role_of(subject_index)
    required = cameras_for(role)
    per_camera = {}
    for camera in required:
        per_camera[camera] = _stride_frames(sequence_dir / SERIALS[camera], num_frames, stride)
    common = set.intersection(*(per_camera[camera] for camera in required)) if required else set()
    valid = [(frame, sign) for frame in sorted(common) for sign in (1, -1) if _quartet_ok(common, frame, sign)]
    record = {
        "subject_index": subject_index,
        "subject": SUBJECTS[subject_index],
        "sequence": sequence_dir.name,
        "relative": f"{SUBJECTS[subject_index]}/{sequence_dir.name}",
        "role": role,
        "num_frames": num_frames,
        "ycb_ids": [int(item) for item in meta["ycb_ids"]],
        "ycb_grasp_ind": int(meta["ycb_grasp_ind"]),
        "grasp_ycb_id": int(meta["ycb_ids"][int(meta["ycb_grasp_ind"])]),
        "mano_side": meta["mano_sides"][0],
        "valid_anchor_count": len(valid),
        "cameras": list(required),
        "common_stride_frames": len(common),
    }
    if not valid:
        record["excluded"] = "no_complete_quartet"
        record["sampled"] = []
        return record
    generator = sequence_rng(subject_index, sequence_dir.name, manifest_seed)
    replace = len(valid) < anchors
    picked = generator.choice(len(valid), size=anchors, replace=replace)
    seen = set()
    sampled = []
    duplicate_count = 0
    for choice in picked.tolist():
        frame, sign = valid[choice]
        key = (int(frame), int(sign))
        duplicate = key in seen
        if duplicate:
            duplicate_count += 1
        seen.add(key)
        sampled.append({"t": key[0], "sign": key[1], "duplicate": duplicate})
    record["sampled"] = sampled
    record["duplicate_slots"] = duplicate_count
    record["replaced"] = replace
    record["excluded"] = None
    return record


def build_manifest(root: Path = DEX_ROOT, manifest_seed: int = 20261129, anchors: int = 16, stride: int = 3) -> dict:
    sequences = []
    missing = []
    for subject_index, subject in enumerate(SUBJECTS):
        if role_of(subject_index) not in {"fit", "calibration", "val"}:
            continue
        subject_dir = root / subject
        if not subject_dir.is_dir():
            missing.append(subject)
            continue
        for sequence_dir in sorted(path for path in subject_dir.iterdir() if path.is_dir()):
            if not (sequence_dir / "meta.yml").is_file():
                continue
            sequences.append(build_sequence(subject_index, sequence_dir, manifest_seed, anchors, stride))
    payload = {
        "design_id": "smoothie_crossview_change_v1",
        "manifest_seed": manifest_seed,
        "sampling": "sha256(manifest_seed|subject_index|sequence_name) -> numpy Generator choice of 16 (t, sign)",
        "nominal_fps": 30,
        "fps_note": "DexYCB does not store per-frame timestamps here; lags use nominal 30 fps.",
        "serials": list(SERIALS),
        "train_cameras": list(TRAIN_CAMERAS),
        "heldout_cameras": list(HELDOUT_CAMERAS),
        "lags_frames": list(LAGS),
        "frame_stride": stride,
        "missing_subjects": missing,
        "sequences": sequences,
        "excluded_sequences": sum(1 for item in sequences if item["excluded"]),
        "duplicate_sequences": sum(1 for item in sequences if item.get("duplicate_slots", 0) > 0),
    }
    payload["hash"] = sha256_json({key: value for key, value in payload.items() if key != "hash"})
    return payload


def main() -> None:
    payload = build_manifest()
    if payload["missing_subjects"]:
        raise SystemExit(f"missing subjects: {payload['missing_subjects']}")
    write_json(MANIFEST, payload)
    print(f"wrote {MANIFEST} sequences={len(payload['sequences'])} hash={payload['hash'][:12]}")


if __name__ == "__main__":
    main()
