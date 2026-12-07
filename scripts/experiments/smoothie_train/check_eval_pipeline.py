"""Validate the evaluation protocol on synthetic features and a few val images.

Does not open the test split or run a model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from smoothie.data.dataset import RGBCropDataset  # noqa: E402
from smoothie.data.protocol import build_protocol, load_index, read_object_ids  # noqa: E402
from smoothie.data.transforms import POLICY_CENTER_CROP, POLICY_PAD_SQUARE, geometry  # noqa: E402
from smoothie.engine.evaluate import evaluate_split  # noqa: E402
from smoothie.data.uw_rgbd import save_json  # noqa: E402


def main() -> None:
    manifest_dir = ROOT / "data" / "manifests"
    index = load_index(manifest_dir / "index.json")
    val_ids = read_object_ids(manifest_dir / "val.txt")
    protocol = build_protocol(index, val_ids)
    if set(protocol["objects"]) != set(val_ids):
        raise SystemExit("validation protocol is not exactly val.txt")
    if protocol["k"] != 20:
        raise SystemExit(f"expected K=20 from val gallery length, got {protocol['k']}")
    if protocol["gallery_sequence"] != "1" or protocol["query_sequences"] != ["2", "4"]:
        raise SystemExit(
            f"unexpected sequences {protocol['gallery_sequence']} {protocol['query_sequences']}"
        )

    preprocess = yaml.safe_load((ROOT / "configs" / "preprocess.yaml").read_text())
    if preprocess["policy"] != POLICY_PAD_SQUARE:
        raise SystemExit("preprocess policy is not the frozen pad_square policy")

    save_json(manifest_dir / "val_protocol.json", protocol)

    image_root = Path(index["root"])
    records = []
    for object_id in val_ids[:4]:
        record = protocol["objects"][object_id]
        path = record["retrieval"]["1"][0]
        records.append(
            {
                "object_id": object_id,
                "category": record["category"],
                "sequence": "1",
                "path": path,
            }
        )
    dataset = RGBCropDataset(image_root, records, policy=preprocess["policy"])
    sample = dataset[0]
    if tuple(sample["image"].shape) != (3, 224, 224):
        raise SystemExit(f"unexpected tensor shape {tuple(sample['image'].shape)}")
    if sample["object_id"] not in val_ids:
        raise SystemExit("dataloader returned an object outside val")

    directions = {
        object_id: _direction(index, dim=64)
        for index, object_id in enumerate(sorted(val_ids))
    }
    features = {}
    for object_id, record in protocol["objects"].items():
        for paths in record["sequences"].values():
            for path in paths:
                features[path] = directions[object_id]
    report = evaluate_split(protocol, features)
    if report["smoothness"]["D(1)"] != 0.0:
        raise SystemExit("identical object frames should have D(1)=0")
    if report["full_gallery"]["mAP"] != 1.0 or report["full_gallery"]["recall_at_1"] != 1.0:
        raise SystemExit(f"full gallery was not perfect: {report['full_gallery']}")
    if not report["identity"]["identity_auroc"] > 0.99:
        raise SystemExit(f"identity AUROC too low: {report['identity']}")
    if report["same_category"]["n_objects"] < 2:
        raise SystemExit("validation has no same-category pair to exercise the diagnostic")
    if report["same_category"]["mAP"] != 1.0:
        raise SystemExit(f"same-category mAP was not perfect: {report['same_category']}")

    _write_crop_sheet(image_root, protocol, val_ids)
    summary = {
        "k": protocol["k"],
        "n_min_gallery_sequence": protocol["n_min_gallery_sequence"],
        "gallery_sequence": protocol["gallery_sequence"],
        "query_sequences": protocol["query_sequences"],
        "n_val_objects": len(val_ids),
        "preprocess": preprocess["policy"],
        "dataloader_shape": [3, 224, 224],
        "synthetic": {
            "D(1)": report["smoothness"]["D(1)"],
            "D(1)_p95": report["smoothness"]["D(1)_p95"],
            "identity_auroc": report["identity"]["identity_auroc"],
            "normalized_effective_rank": report["collapse"]["normalized_effective_rank"],
            "max_rank": report["collapse"]["max_rank"],
            "full_gallery_mAP": report["full_gallery"]["mAP"],
            "full_gallery_recall_at_1": report["full_gallery"]["recall_at_1"],
            "same_category_mAP": report["same_category"]["mAP"],
            "same_category_objects": report["same_category"]["n_objects"],
            "same_category_categories": report["same_category"]["n_categories"],
        },
    }
    output = ROOT / "outputs" / "eval_pipeline_check.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("eval pipeline check passed")


def _direction(index: int, dim: int) -> np.ndarray:
    vector = np.zeros(dim, dtype=np.float64)
    vector[index] = 1.0
    return vector


def _write_crop_sheet(image_root: Path, protocol: dict, val_ids: list[str]) -> None:
    chosen = []
    for object_id in val_ids:
        path = image_root / protocol["objects"][object_id]["retrieval"]["1"][0]
        with Image.open(path) as image:
            width, height = image.size
        ratio = max(width, height) / min(width, height)
        chosen.append((ratio, path))
    chosen.sort(reverse=True)
    picks = [path for _, path in chosen[:6]]
    tile = 224
    sheet = Image.new("RGB", (tile * 3, tile * len(picks)), (20, 20, 20))
    for row, path in enumerate(picks):
        with Image.open(path) as image:
            image = image.convert("RGB")
            original = image.copy()
            original.thumbnail((tile, tile))
            center = geometry(image, POLICY_CENTER_CROP)
            padded = geometry(image, POLICY_PAD_SQUARE)
        for column, panel in enumerate((original, center, padded)):
            x = column * tile + (tile - panel.size[0]) // 2
            y = row * tile + (tile - panel.size[1]) // 2
            sheet.paste(panel, (x, y))
    destination = ROOT / "outputs" / "val_preprocess_compare.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination)


if __name__ == "__main__":
    main()
