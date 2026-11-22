"""Evaluate a feature table on the validation protocol.

Test split is refused here. The one-shot test run is a later stage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smoothie.data.protocol import build_protocol, load_index, read_object_ids  # noqa: E402
from smoothie.engine.evaluate import evaluate_split  # noqa: E402


def load_feature_table(path: Path) -> dict[str, np.ndarray]:
    table = np.load(path, allow_pickle=False)
    paths = table["paths"].astype(str)
    features = table["features"]
    if len(paths) != len(features):
        raise ValueError("paths and features have different lengths")
    return {path: feature for path, feature in zip(paths, features)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=ROOT / "data" / "manifests" / "index.json")
    parser.add_argument("--manifest-dir", type=Path, default=ROOT / "data" / "manifests")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "val_metrics.json")
    args = parser.parse_args()
    if args.split != "val":
        raise SystemExit("This stage evaluates validation only. Test is reserved for the final run.")

    index = load_index(args.index)
    object_ids = read_object_ids(args.manifest_dir / "val.txt")
    protocol = build_protocol(index, object_ids)
    if set(protocol["objects"]) != set(object_ids):
        raise SystemExit("protocol objects do not match val.txt")
    report = evaluate_split(protocol, load_feature_table(args.features))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"D(1)": report["smoothness"]["D(1)"], "mAP": report["full_gallery"]["mAP"]}, indent=2))


if __name__ == "__main__":
    main()
