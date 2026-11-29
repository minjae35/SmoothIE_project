"""Rebuild the deleted formation crop cache without relaxing the receipt.

The locked crop script is left unchanged. This script repeats its render from
the saved id order, then accepts the new file only when its sha256 matches
receipt.json. A mismatch deletes the new file and leaves the receipt alone.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

from formation_abo_lock import MAIN, OUT, read, require  # noqa: E402
from formation_crop_cache import FOLDER, PIXELS, READY, file_sha  # noqa: E402
from smoothie.data.abo import crop_square, fit_white_canvas  # noqa: E402
from smoothie.storage import ensure_free_bytes  # noqa: E402

CROP_SHA = "290b75e75614e5e9f883433b155b8595f5e6eef9278a50a141a143e4d9a3ce04"


def render_one(rows, index: int) -> np.ndarray:
    row = rows[index]
    require(row["role"] == "fit" and row["source"] == "spin", "Not a fit spin")
    with Image.open(row["path"]) as image:
        canvas = fit_white_canvas(image.convert("RGB"))
    crop = crop_square(canvas, *row["square"], 224)
    return np.asarray(crop.resize((128, 128), Image.Resampling.BILINEAR))


def check_inputs():
    require(READY.is_file(), f"Missing formation receipt {READY}")
    receipt = read(READY)
    require(receipt.get("crop_sha") == CROP_SHA, "receipt crop hash is not the sealed value")
    source = MAIN / "data/manifest.json"
    windows = OUT / "abo_fit_windows.json"
    ids_path = FOLDER / "ids.npy"
    require(file_sha(source) == receipt["source_sha"], "manifest hash drifted from the receipt")
    require(file_sha(windows) == receipt["windows_sha"], "window hash drifted from the receipt")
    require(file_sha(ids_path) == receipt["ids_sha"], "id hash drifted from the receipt")
    rows = read(source)["rows"]
    ids = [int(item) for item in np.load(ids_path)]
    expected = sorted({int(slot) for window in read(windows) for slot in window["slots"]})
    require(ids == expected, "saved id order is not the sorted window slots")
    require(len(ids) == int(receipt["count"]), "saved id count does not match the receipt")
    return receipt, rows, ids


def check_sample() -> None:
    receipt, rows, ids = check_inputs()
    from pilot_whole_partial import official_crop

    for position in (0, len(ids) - 1):
        first = render_one(rows, ids[position])
        second = render_one(rows, ids[position])
        require(np.array_equal(first, second), "crop render is not repeatable")
        row = rows[ids[position]]
        official = Image.fromarray(official_crop(row["spin"], row["az"], row["square"]))
        old = np.asarray(official.resize((128, 128), Image.Resampling.BILINEAR))
        require(np.array_equal(first, old), "crop does not match official_crop")
    if PIXELS.exists():
        require(file_sha(PIXELS) == receipt["crop_sha"], "existing fit128.npy does not match the receipt")
        print("fit128.npy matches the receipt")
    else:
        print("fit128.npy is absent. python scripts/formation_crop_restore.py --restore rebuilds it and keeps it only when the receipt hash matches.")
    print(f"sample order and crop checks passed for {len(ids)} ids")


def restore() -> None:
    receipt, rows, ids = check_inputs()
    if PIXELS.exists():
        require(file_sha(PIXELS) == receipt["crop_sha"], "existing fit128.npy does not match the receipt")
        print("fit128.npy already matches the receipt")
        return
    ensure_free_bytes(1_200_000_000, "formation crop restore")
    temporary = PIXELS.with_name("fit128.restore.npy")
    if temporary.exists():
        temporary.unlink()
    target = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=(len(ids), 128, 128, 3))

    def render(item):
        position, index = item
        target[position] = render_one(rows, index)

    with ThreadPoolExecutor(12) as executor:
        for _ in executor.map(render, enumerate(ids)):
            pass
    target.flush()
    del target
    digest = file_sha(temporary)
    if digest != receipt["crop_sha"]:
        temporary.unlink()
        raise RuntimeError(f"restored crop hash {digest} does not match receipt {receipt['crop_sha']}")
    temporary.replace(PIXELS)
    require(file_sha(PIXELS) == receipt["crop_sha"], "published crop hash drifted")
    print("restored fit128.npy matches the receipt")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    if args.restore:
        restore()
    else:
        check_sample()


if __name__ == "__main__":
    main()
