"""Unzip the UW RGB-D eval set, index RGB crops, and write an audit."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smoothie.data.uw_rgbd import build_index, save_json, summarize  # noqa: E402


def find_extract_root(dest: Path) -> Path:
    pngs = list(dest.rglob("*_crop.png"))
    if not pngs:
        raise FileNotFoundError(f"no crop pngs under {dest}")
    # The archive unpacks to rgbd-dataset_eval/. Use that directory when present.
    for candidate in [dest / "rgbd-dataset_eval", dest]:
        if candidate.is_dir() and any(candidate.rglob("*_crop.png")):
            return candidate
    return dest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--zip",
        type=Path,
        default=ROOT / "data" / "raw" / "rgbd-dataset_eval.zip",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=ROOT / "data" / "raw",
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=ROOT / "data" / "manifests",
    )
    args = parser.parse_args()

    if not args.zip.is_file():
        raise FileNotFoundError(args.zip)
    marker = args.dest / ".extracted"
    if not marker.exists():
        print(f"extracting {args.zip} -> {args.dest}")
        with zipfile.ZipFile(args.zip) as archive:
            archive.extractall(args.dest)
        marker.write_text("ok\n")
    else:
        print("archive already extracted")

    dataset_root = find_extract_root(args.dest)
    print(f"indexing {dataset_root}")
    index = build_index(dataset_root)
    audit = summarize(index)
    save_json(args.manifest_dir / "index.json", index)
    save_json(args.manifest_dir / "audit.json", audit)

    print(f"objects {audit['n_objects']}")
    print(f"categories {audit['n_categories']}")
    print(f"rgb_images {audit['n_rgb_images']}")
    print(
        "frames/sequence "
        f"min {audit['frames_per_sequence_min']} "
        f"median {audit['frames_per_sequence_median']} "
        f"max {audit['frames_per_sequence_max']}"
    )
    print(
        "instances/category "
        f"min {audit['instances_per_category_min']} "
        f"max {audit['instances_per_category_max']} "
        f">=3 {audit['categories_with_at_least_3']}"
    )
    bad = audit["objects_without_3_sequences"]
    print(f"objects_without_3_sequences {len(bad)}")
    if bad:
        for object_id, sequences in bad[:20]:
            print(f"  {object_id} sequences={sequences}")
        raise SystemExit(1)
    if audit["n_objects"] != 300 or audit["n_categories"] != 51:
        raise SystemExit("object or category count does not match 300 / 51")
    print("audit passed")


if __name__ == "__main__":
    main()
