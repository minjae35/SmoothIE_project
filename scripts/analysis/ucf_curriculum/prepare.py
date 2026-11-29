"""Build one adjacent pair per official split-1 training video. Labels are not stored."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from common import CUT, ROOT_OUT

OUT = Path(ROOT_OUT)
VIDEOS = Path("/dev/shm/ucf101_dl/UCF-101")
PAIRS = OUT / "pairs"


def choose(count: int, name: str) -> int:
    digest = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    return digest % (count - 1)


def read_frame(capture, index: int):
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    if not ok or frame is None:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def main() -> None:
    rows = []
    for line in (OUT / "ucfTrainTestlist" / "trainlist01.txt").read_text().splitlines():
        if line.strip():
            rows.append(line.split()[0])
    PAIRS.mkdir(parents=True, exist_ok=True)
    meta = []
    missing = []
    for index, name in enumerate(rows):
        path = VIDEOS / name
        capture = cv2.VideoCapture(str(path))
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_index = choose(count, name) if count >= 2 else None
        first = read_frame(capture, frame_index) if frame_index is not None else None
        second = read_frame(capture, frame_index + 1) if first is not None else None
        capture.release()
        if first is None or second is None:
            missing.append(name)
            continue
        small_a = cv2.resize(cv2.cvtColor(first, cv2.COLOR_RGB2GRAY), (32, 32)).astype(np.float32) / 255
        small_b = cv2.resize(cv2.cvtColor(second, cv2.COLOR_RGB2GRAY), (32, 32)).astype(np.float32) / 255
        difference = float(np.abs(small_a - small_b).mean())
        stored = []
        for suffix, frame in (("a", first), ("b", second)):
            image = Image.fromarray(frame).resize((256, 256), Image.Resampling.BILINEAR)
            target = PAIRS / f"{index:05d}_{suffix}.jpg"
            image.save(target, quality=90)
            stored.append(str(target))
        meta.append({"index": index, "video": name, "frame": frame_index, "difference": difference, "eligible": difference <= CUT})
        if index % 500 == 0:
            print(json.dumps({"done": index, "eligible_so_far": sum(row["eligible"] for row in meta)}), flush=True)
    passed = sum(row["eligible"] for row in meta) / max(len(meta), 1)
    summary = {"videos": len(rows), "pairs": len(meta), "missing": missing, "pass_rate": passed, "cut": CUT}
    (OUT / "pairs.json").write_text(json.dumps(meta))
    (OUT / "pair_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    if passed < 0.5:
        raise SystemExit("too many scene-cut pairs")


if __name__ == "__main__":
    main()
