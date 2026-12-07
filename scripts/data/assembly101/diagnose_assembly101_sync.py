"""Inspect one Assembly101 recording for a real synchronization signal.

The paper recorded the cameras with SMPTE. The released MP4s did not carry
that tag on the pilot. This script reads container metadata and a few frames
from each camera's own timestamps. It does not treat equal start PTS as a
shared clock, and it does not write a preprocess partial.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from smoothie.data.assembly101 import CAMERAS  # noqa: E402

CORNERS = ("top_left", "top_right", "bottom_left", "bottom_right", "center")


def _timecode_entries(tags: dict, where: str) -> list[dict]:
    found = []
    for key, value in (tags or {}).items():
        if "timecode" in str(key).lower() and value:
            found.append({"where": where, "key": str(key), "value": str(value)})
    return found


def container_signals(payload: dict) -> dict:
    """Read ffprobe JSON. A missing tag stays missing; nothing is invented."""
    timecode = _timecode_entries((payload.get("format") or {}).get("tags") or {}, "format")
    streams = []
    for index, stream in enumerate(payload.get("streams") or []):
        tags = stream.get("tags") or {}
        timecode.extend(_timecode_entries(tags, f"stream:{index}"))
        codec_name = str(stream.get("codec_name") or "")
        codec_tag = str(stream.get("codec_tag_string") or "")
        if codec_name == "tmcd" or codec_tag == "tmcd":
            timecode.append({"where": f"stream:{index}", "key": "tmcd", "value": codec_name or codec_tag})
        streams.append(
            {
                "index": index,
                "codec_type": stream.get("codec_type"),
                "codec_name": stream.get("codec_name"),
                "codec_tag_string": stream.get("codec_tag_string"),
                "width": stream.get("width"),
                "height": stream.get("height"),
                "r_frame_rate": stream.get("r_frame_rate"),
                "avg_frame_rate": stream.get("avg_frame_rate"),
                "start_time": stream.get("start_time"),
                "duration": stream.get("duration"),
                "nb_frames": stream.get("nb_frames"),
                "tags": tags,
            }
        )
    return {
        "container_smpte_present": bool(timecode),
        "timecode": timecode,
        "streams": streams,
        "format_tags": (payload.get("format") or {}).get("tags") or {},
        "format_start_time": (payload.get("format") or {}).get("start_time"),
        "format_duration": (payload.get("format") or {}).get("duration"),
        "shared_clock_assumed": False,
        "start_pts_equated": False,
        "sync_verified": False,
    }


def probe_container(path: Path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return container_signals(json.loads(result.stdout))


def video_stream(report: dict) -> dict:
    for stream in report["streams"]:
        if stream["codec_type"] == "video" and stream.get("width") and stream.get("height"):
            return stream
    raise RuntimeError("no video stream")


def float_or_none(value) -> float | None:
    if value is None or value == "N/A":
        return None
    return float(value)


def crop_box(width: int, height: int, kind: str) -> tuple[int, int, int, int]:
    corner_w = min(480, width)
    corner_h = min(120, height)
    side = min(480, width, height)
    if kind == "top_left":
        return 0, 0, corner_w, corner_h
    if kind == "top_right":
        return width - corner_w, 0, corner_w, corner_h
    if kind == "bottom_left":
        return 0, height - corner_h, corner_w, corner_h
    if kind == "bottom_right":
        return width - corner_w, height - corner_h, corner_w, corner_h
    if kind == "center":
        return (width - side) // 2, (height - side) // 2, side, side
    raise ValueError(kind)


def read_frame(path: Path, pts: float, width: int, height: int) -> np.ndarray:
    """Decode one frame at this file's container timestamp."""
    result = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-copyts",
            "-i",
            str(path),
            "-ss",
            f"{pts:.6f}",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        check=True,
        capture_output=True,
    )
    frame_bytes = width * height * 3
    if len(result.stdout) != frame_bytes:
        raise RuntimeError(f"could not read a frame at PTS {pts:.6f} from {path.name}")
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(height, width, 3)


def region_change(before: np.ndarray, after: np.ndarray) -> dict[str, float]:
    scores = {}
    height, width = before.shape[:2]
    for kind in CORNERS:
        left, top, box_w, box_h = crop_box(width, height, kind)
        first = before[top : top + box_h, left : left + box_w].astype(np.float64)
        second = after[top : top + box_h, left : left + box_w].astype(np.float64)
        scores[kind] = float(np.mean(np.abs(first - second)))
    return scores


def overlay_hint(scores: dict[str, float]) -> str | None:
    """A bright changing corner is only a hint to look at the saved crops."""
    center = scores["center"]
    corners = {name: value for name, value in scores.items() if name != "center"}
    name = max(corners, key=corners.get)
    if corners[name] >= 8.0 and corners[name] >= center * 3.0:
        return name
    return None


def sample_times(start: float, duration: float | None) -> tuple[float, float]:
    """Two timestamps on this file, both before the last frame."""
    if duration is None or duration > 2.5:
        return start + 1.0, start + 2.0
    end = start + max(duration - 0.2, 0.0)
    first = start + min(0.4, max(duration - 0.2, 0.0) * 0.3)
    later = min(end, first + min(1.0, duration * 0.4))
    if later <= first:
        later = end
    return first, later


def save_crops(frame: np.ndarray, folder: Path, stem: str) -> None:
    height, width = frame.shape[:2]
    for kind in CORNERS:
        left, top, box_w, box_h = crop_box(width, height, kind)
        image = Image.fromarray(frame[top : top + box_h, left : left + box_w])
        image.save(folder / f"{stem}_{kind}.png")


def diagnose_recording(videos: Path, recording: str, out: Path) -> dict:
    folder = videos / "recordings" / recording
    out.mkdir(parents=True, exist_ok=True)
    crops = out / "crops"
    crops.mkdir(exist_ok=True)
    cameras = []
    for camera in CAMERAS:
        path = folder / camera
        if not path.exists():
            raise SystemExit(f"video is missing: {path}")
        report = probe_container(path)
        stream = video_stream(report)
        width = int(stream["width"])
        height = int(stream["height"])
        start = float_or_none(stream["start_time"])
        if start is None:
            start = float_or_none(report["format_start_time"]) or 0.0
        duration = float_or_none(stream["duration"])
        if duration is None:
            duration = float_or_none(report["format_duration"])
        early, later = sample_times(start, duration)
        before = read_frame(path, early, width, height)
        after = read_frame(path, later, width, height)
        scores = region_change(before, after)
        save_crops(before, crops, f"{camera}_pts_{early:.3f}")
        save_crops(after, crops, f"{camera}_pts_{later:.3f}")
        cameras.append(
            {
                "camera": camera,
                "container_smpte_present": report["container_smpte_present"],
                "timecode": report["timecode"],
                "format_tags": report["format_tags"],
                "start_time": start,
                "duration": duration,
                "nb_frames": stream.get("nb_frames"),
                "r_frame_rate": stream.get("r_frame_rate"),
                "avg_frame_rate": stream.get("avg_frame_rate"),
                "streams": [
                    {
                        "index": item["index"],
                        "codec_type": item["codec_type"],
                        "codec_name": item["codec_name"],
                        "codec_tag_string": item["codec_tag_string"],
                        "tags": item["tags"],
                    }
                    for item in report["streams"]
                ],
                "sampled_pts": [early, later],
                "region_mean_abs_diff": scores,
                "overlay_hint": overlay_hint(scores),
            }
        )
    starts = [row["start_time"] for row in cameras]
    durations = [row["duration"] for row in cameras]
    payload = {
        "recording": recording,
        "sync_verified": False,
        "shared_clock_assumed": False,
        "start_pts_equated": False,
        "container_smpte_present": all(row["container_smpte_present"] for row in cameras),
        "start_times": starts,
        "start_time_span": max(starts) - min(starts),
        "durations": durations,
        "cameras": cameras,
        "crops": str(crops),
        "sources": {
            "capture": "The Assembly101 paper says the rig was synchronized with SMPTE timecode.",
            "released_files": "The pilot found no SMPTE tag in the released MP4. This report checks the container and the picture.",
            "assemblyhands": "AssemblyHands says the original Assembly101 views are not perfectly synced. Its rectified videos are a different release and are not a substitute for these files.",
            "annotations": "Official action frame numbers are a shared 30 fps index for a recording, not a measured per-camera offset.",
            "poses": "AssemblyPoses uses one 60 fps index per recording, but those files are not part of the 633 videos and are not used as a clock here.",
        },
    }
    (out / "sync_diagnosis.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect synchronization signals in one Assembly101 recording.")
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--recording", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = diagnose_recording(args.videos, args.recording, args.out)
    print(json.dumps({
        "sync_verified": payload["sync_verified"],
        "shared_clock_assumed": payload["shared_clock_assumed"],
        "container_smpte_present": payload["container_smpte_present"],
        "start_time_span": payload["start_time_span"],
        "overlay_hint": [row["overlay_hint"] for row in payload["cameras"]],
        "report": str(args.out / "sync_diagnosis.json"),
    }))


if __name__ == "__main__":
    main()
