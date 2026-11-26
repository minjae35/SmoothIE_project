"""Contact sheets for state-stable triplets.

Each row is the anchor, the positive from the other camera, and the negative
four seconds later on that camera. The sheets are for looking. They do not
decide that the correspondence spread bounds the true sync error.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pilot_assembly101_state import scan_recording  # noqa: E402
from smoothie.data.assembly101 import CAMERAS  # noqa: E402
from smoothie.data.assembly101_state import page_rows  # noqa: E402

CAMERA_LABEL = ("C10095", "C10119", "C10395")
PAGE_SIZE = 6
THUMB_WIDTH = 400


def decode_preview(path: Path, indices: set[int], width: int = THUMB_WIDTH) -> dict[int, np.ndarray]:
    wanted = sorted({int(index) for index in indices if index >= 0})
    if not wanted:
        return {}
    expression = "+".join(f"eq(n\\,{index})" for index in wanted)
    handle = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
    handle.write(f"select={expression},scale={width}:-2,format=rgb24\n")
    handle.close()
    script = Path(handle.name)
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-filter_script:v",
        str(script),
        "-vsync",
        "0",
        "-frames:v",
        str(len(wanted)),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    errors: list[bytes] = []

    def drain() -> None:
        assert process.stderr is not None
        errors.append(process.stderr.read())

    thread = threading.Thread(target=drain)
    thread.start()
    assert process.stdout is not None
    raw = process.stdout.read()
    process.stdout.close()
    thread.join()
    if process.stderr is not None:
        process.stderr.close()
    script.unlink(missing_ok=True)
    if process.wait() != 0:
        detail = b"".join(errors).decode(errors="replace").strip()
        raise RuntimeError(detail or f"ffmpeg failed on {path.name}")
    if not raw:
        raise RuntimeError(f"ffmpeg returned no preview frames for {path.name}")
    frame_width = width
    # The scaled height is constant, so the byte count fixes it.
    if len(raw) % (len(wanted) * frame_width * 3) != 0:
        raise RuntimeError(f"preview frame size is not consistent for {path.name}")
    frame_height = len(raw) // (len(wanted) * frame_width * 3)
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(len(wanted), frame_height, frame_width, 3)
    return {index: frames[order].copy() for order, index in enumerate(wanted)}


def render_page(rows: list[dict], pictures: list[dict[int, np.ndarray]], destination: Path) -> None:
    sample = next(iter(next(camera.values() for camera in pictures if camera)))
    thumb_h, thumb_w = sample.shape[0], sample.shape[1]
    label_h = 28
    gap = 8
    row_h = label_h + thumb_h + gap
    width = gap + 3 * (thumb_w + gap)
    canvas = Image.new("RGB", (width, gap + len(rows) * row_h), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    titles = ("anchor", "positive", "negative")
    for row_index, item in enumerate(rows):
        top = gap + row_index * row_h
        sign = int(item["sign"])
        caption = (
            f"t={item['t']}  anchor {CAMERA_LABEL[item['anchor']]}"
            f"   positive {CAMERA_LABEL[item['other']]}"
            f"   negative {CAMERA_LABEL[item['other']]} {sign * 4:+d}s"
        )
        draw.text((gap, top + 4), caption, fill=(20, 20, 20))
        picks = (
            (item["anchor"], item["anchor_frame"]),
            (item["other"], item["positive_frame"]),
            (item["other"], item["negative_frame"]),
        )
        for column, ((camera, frame), title) in enumerate(zip(picks, titles)):
            left = gap + column * (thumb_w + gap)
            image = pictures[camera].get(int(frame))
            if image is None:
                draw.rectangle((left, top + label_h, left + thumb_w, top + label_h + thumb_h), outline=(180, 40, 40))
                draw.text((left + 8, top + label_h + 8), f"missing {title}", fill=(180, 40, 40))
                continue
            canvas.paste(Image.fromarray(image), (left, top + label_h))
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)


def write_sheets(videos: Path, recording: str, triplets: list[dict], out: Path, page_size: int = PAGE_SIZE) -> dict:
    needed: list[set[int]] = [set(), set(), set()]
    for item in triplets:
        needed[item["anchor"]].add(int(item["anchor_frame"]))
        needed[item["other"]].add(int(item["positive_frame"]))
        needed[item["other"]].add(int(item["negative_frame"]))
    pictures = []
    folder = videos / "recordings" / recording
    for camera, indices in zip(CAMERAS, needed):
        pictures.append(decode_preview(folder / camera, indices))
    pages = page_rows(triplets, page_size)
    written = []
    for index, rows in enumerate(pages, start=1):
        path = out / f"sheet_{index:02d}.png"
        render_page(rows, pictures, path)
        written.append({"sheet": path.name, "triplets": [row["t"] for row in rows]})
    index_path = out / "index.json"
    index_path.write_text(
        json.dumps(
            {
                "recording": recording,
                "triplets": len(triplets),
                "sheets": written,
                "correspondence_spread_is_sync_error_bound": False,
                "training_allowed": False,
            },
            indent=2,
        )
        + "\n"
    )
    return {"sheets": len(written), "triplets": len(triplets), "index": str(index_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Write contact sheets for one recording's state-stable triplets.")
    parser.add_argument("--videos", type=Path, default=Path("/workspace/datasets/assembly101"))
    parser.add_argument("--recording", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scan", type=Path, default=None, help="Use a saved scan JSON instead of reading the videos twice.")
    args = parser.parse_args()
    if args.scan is not None:
        payload = json.loads(args.scan.read_text())
    else:
        payload = scan_recording(args.videos, args.recording, log=lambda message: print(message, flush=True))
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "scan.json").write_text(json.dumps(payload) + "\n")
    summary = write_sheets(args.videos, args.recording, payload["triplets"], args.out)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
