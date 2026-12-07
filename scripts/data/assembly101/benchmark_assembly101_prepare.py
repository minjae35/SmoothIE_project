"""Time one camera and print the prepare command that matched it.

This does not scan the dataset and does not write training frames. It checks
that a faster reader still returns the same 224 images, and whether Mac
VideoToolbox matches the software decoder.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pilot_assembly101_state import decode_center, ffmpeg_hwaccels, probe_size  # noqa: E402
from prepare_assembly101_rgb import decode_indices, decode_indices_sparse, probe_timeline  # noqa: E402
from smoothie.data.assembly101 import CAMERAS  # noqa: E402


def gray_prefix(path: Path, width: int, height: int, frames: int, prefix: list[str]) -> np.ndarray:
    from smoothie.data.assembly101 import center_square

    left, top, side = center_square(width, height)
    command = [
        "ffmpeg",
        "-v",
        "error",
        *prefix,
        "-i",
        str(path),
        "-vf",
        f"crop={side}:{side}:{left}:{top},scale=64:64,format=gray",
        "-frames:v",
        str(frames),
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]
    result = subprocess.run(command, capture_output=True)
    if result.returncode != 0 or len(result.stdout) != frames * 64 * 64:
        raise RuntimeError(result.stderr.decode(errors="replace")[-200:] or "short decode failed")
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(frames, 64, 64)


def gray_seconds(path: Path, width: int, height: int, count: int, prefix: list[str]) -> float:
    started = time.perf_counter()
    decode_center(path, width, height, count, prefix)
    return time.perf_counter() - started


def sample_indices(count: int) -> list[int]:
    fractions = (0.1, 0.3, 0.5, 0.7, 0.9)
    return sorted({min(count - 1, int(count * fraction)) for fraction in fractions})


def same_images(left: dict[int, np.ndarray], right: dict[int, np.ndarray]) -> bool:
    if sorted(left) != sorted(right):
        return False
    return all(np.array_equal(left[index], right[index]) for index in left)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark one Assembly101 camera. Does not train or write the cache.")
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--recording", required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--match-only", action="store_true", help="Compare keyframe extraction with a full decode and do not time the gray scan.")
    args = parser.parse_args()
    path = args.videos / "recordings" / args.recording / CAMERAS[0]
    if not path.exists():
        raise SystemExit(f"video is missing: {path}")
    width, height = probe_size(path)
    pts, _keys = probe_timeline(path)
    count = len(pts)
    if args.match_only:
        wanted = sample_indices(count)
        full = decode_indices(path, wanted, width, height)
        sparse = decode_indices_sparse(path, wanted, width, height)
        matched = same_images(full, sparse)
        print(json.dumps({"frames": wanted, "keyframe_matches_full_decode": matched}), flush=True)
        if not matched:
            raise SystemExit("keyframe extract did not match the full reader")
        return
    if args.cache is None:
        raise SystemExit("pass --cache when choosing a prepare command")
    software = gray_seconds(path, width, height, count, [])
    print(f"software decode {software:.1f}s", flush=True)
    hardware = None
    if "videotoolbox" in ffmpeg_hwaccels():
        frames = min(30, count)
        if np.array_equal(gray_prefix(path, width, height, frames, []), gray_prefix(path, width, height, frames, ["-hwaccel", "videotoolbox"])):
            hardware = gray_seconds(path, width, height, count, ["-hwaccel", "videotoolbox"])
            print(f"videotoolbox decode {hardware:.1f}s pixels match", flush=True)
        else:
            print("videotoolbox changes pixels, leave it off", flush=True)
    else:
        print("videotoolbox is not available on this machine", flush=True)
    wanted = sample_indices(count)
    started = time.perf_counter()
    full = decode_indices(path, wanted, width, height)
    full_seconds = time.perf_counter() - started
    started = time.perf_counter()
    sparse = decode_indices_sparse(path, wanted, width, height)
    sparse_seconds = time.perf_counter() - started
    matched = same_images(full, sparse)
    print(f"full extract {full_seconds:.1f}s", flush=True)
    print(f"keyframe extract {sparse_seconds:.1f}s match {matched}", flush=True)
    if not matched:
        raise SystemExit("keyframe extract did not match the full reader; do not use it")
    command = [
        "python3",
        "scripts/data/assembly101/prepare_assembly101_state.py",
        "--videos",
        str(args.videos),
        "--cache",
        str(args.cache),
    ]
    if sparse_seconds > full_seconds:
        command.append("--full-extract")
    print("recommended", " ".join(command), flush=True)
    if hardware is not None and hardware < software:
        print("VideoToolbox matched and was faster. The prepare script uses it automatically.", flush=True)


if __name__ == "__main__":
    main()
