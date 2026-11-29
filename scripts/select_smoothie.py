"""Score the five prespecified checkpoints. Does not open test or DAVIS.

This script is the selection entry point. The smoke test does not run it.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_frozen_baseline import (  # noqa: E402
    DEV_OBJECTS,
    OUT as BASELINE_OUT,
    _collapse_sample,
    _protocol_from_cache,
)
from smoothie.data.core50 import DEV_GALLERY_SESSION, DEV_QUERY_SESSIONS, development_protocol  # noqa: E402
from smoothie.engine.benchmarks import evaluate_abo, evaluate_core50  # noqa: E402
from smoothie.engine.selection import select_checkpoint  # noqa: E402
from smoothie.models.smoothie import SmoothIE, normalize_uint8  # noqa: E402

TRAIN_OUT = ROOT / "outputs" / "smoothie_train"


def core50_protocol() -> dict:
    manifest = json.loads((BASELINE_OUT / "core50_manifest.json").read_text())
    frames = manifest["frames"]
    protocol = development_protocol()
    protocol["gallery"] = [
        {"frame": row["frame"], "object_id": row["object_id"]}
        for row in frames
        if row["session"] == DEV_GALLERY_SESSION
    ]
    protocol["queries"] = {session: {} for session in DEV_QUERY_SESSIONS}
    protocol["by_category"] = {category: [f"o{object_id}" for object_id in objects] for category, objects in DEV_OBJECTS.items()}
    protocol["enrollment"] = frames
    for row in frames:
        if row["session"] in protocol["queries"]:
            protocol["queries"][row["session"]].setdefault(row["object_id"], []).append(row["frame"])
    return protocol


def _encode(model: SmoothIE, device: torch.device, paths: list[Path], image_key: str, key_fn, total: int, desc: str) -> dict[str, np.ndarray]:
    features = {}
    batch = []
    keys = []
    progress = tqdm(total=total, desc=desc, unit="img", mininterval=0.5, dynamic_ncols=True)

    def flush() -> None:
        if not batch:
            return
        tensor = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).contiguous()
        encoded = model.embed(normalize_uint8(tensor, device)).float().cpu().numpy()
        for key, vector in zip(keys, encoded):
            features[key] = vector
        progress.update(len(batch))
        batch.clear()
        keys.clear()

    for path in paths:
        with np.load(path) as data:
            for image, marker in zip(data[image_key], key_fn(data, path)):
                batch.append(np.array(image, dtype=np.uint8, copy=True))
                keys.append(marker)
                if len(batch) == 128:
                    flush()
    flush()
    progress.close()
    return features


def encode_abo(model: SmoothIE, device: torch.device) -> dict[str, np.ndarray]:
    paths = sorted((BASELINE_OUT / "abo_cache").glob("*.npz"))
    total = 0
    for path in paths:
        with np.load(path) as data:
            total += len(data["fixed_az"])

    def markers(data, path):
        return [f"{path.stem}:{int(azimuth)}" for azimuth in data["fixed_az"].astype(int)]

    return _encode(model, device, paths, "fixed", markers, total, "ABO val")


def encode_core50(model: SmoothIE, device: torch.device) -> dict[str, np.ndarray]:
    paths = sorted((BASELINE_OUT / "core50_cache").glob("*.npz"))
    total = 0
    for path in paths:
        with np.load(path) as data:
            total += len(data["keys"])

    def markers(data, _path):
        return [str(key) for key in data["keys"]]

    return _encode(model, device, paths, "images", markers, total, "CORe50 dev")


def score_model(model: SmoothIE, device: torch.device, epoch: int) -> dict:
    abo_features = encode_abo(model, device)
    abo = evaluate_abo(_protocol_from_cache(), abo_features)
    core = evaluate_core50(core50_protocol(), encode_core50(model, device))
    metas = [json.loads(item.read_text()) for item in sorted((BASELINE_OUT / "abo_cache").glob("*.json"))]
    collapse = _collapse_sample(abo_features, metas)
    return {
        "epoch": epoch,
        "primary_mean_d": abo["primary_mean_d"],
        "primary_p95": abo["curve"]["5_small"]["p95"],
        "curve": abo["curve"],
        "turning_angle": abo["turning_angle"],
        "turning_omitted": abo["turning_omitted"],
        "turning_evaluated": abo["turning_evaluated"],
        "normalized_effective_rank": collapse.get("normalized_effective_rank"),
        "effective_rank": collapse.get("effective_rank"),
        "mean_variance": collapse.get("mean_variance"),
        "same_category_mAP": core["same_category"]["mAP"],
        "same_category_recall_at_1": core["same_category"]["recall_at_1"],
        "identity_auroc": core["identity"]["identity_auroc"],
        "full_mAP": core["full_gallery"]["mAP"],
        "full_recall_at_1": core["full_gallery"]["recall_at_1"],
    }


def _plain(value):
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def frozen_reference() -> dict:
    saved = json.loads((BASELINE_OUT / "comparison.json").read_text())
    report = saved["abo_validation"]["dinov2_vitb14"]
    core = saved["core50_development"]["dinov2_vitb14"]
    return {
        "epoch": None,
        "name": "frozen_dinov2",
        "primary_mean_d": report["smoothness"]["primary_mean_d"],
        "primary_p95": report["smoothness"]["curve"]["5_small"]["p95"],
        "curve": report["smoothness"]["curve"],
        "turning_angle": report["smoothness"]["turning_angle"],
        "turning_omitted": report["smoothness"]["turning_omitted"],
        "turning_evaluated": report["smoothness"]["turning_evaluated"],
        "normalized_effective_rank": report["collapse"]["normalized_effective_rank"],
        "effective_rank": report["collapse"]["effective_rank"],
        "mean_variance": report["collapse"]["mean_variance"],
        "same_category_mAP": core["same_category"]["mAP"],
        "same_category_recall_at_1": core["same_category"]["recall_at_1"],
        "identity_auroc": core["identity"]["identity_auroc"],
        "full_mAP": core["full_gallery"]["mAP"],
        "full_recall_at_1": core["full_gallery"]["recall_at_1"],
    }


def write_table(frozen: dict, rows: list[dict], decision: dict) -> None:
    path = TRAIN_OUT / "selection.csv"
    offsets = (5, 10, 20, 90)
    bins = ("small", "moderate", "high")
    header = [
        "model",
        "selected",
        "primary_5deg_small",
        "p95_5deg_small",
        *[f"mean_{offset}_{name}" for offset in offsets for name in bins],
        "turning_angle_rad",
        "normalized_effective_rank",
        "effective_rank",
        "mean_variance",
        "same_category_mAP",
        "same_category_recall_at_1",
        "identity_auroc",
    ]
    chosen = decision.get("epoch")
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in [frozen, *rows]:
            name = row.get("name") or f"epoch_{row['epoch']}"
            curve = row["curve"]
            writer.writerow(
                [
                    name,
                    name == "frozen_dinov2" and chosen is None or row.get("epoch") == chosen,
                    row["primary_mean_d"],
                    row["primary_p95"],
                    *[curve[f"{offset}_{name}"]["mean"] for offset in offsets for name in bins],
                    row["turning_angle"],
                    row["normalized_effective_rank"],
                    row["effective_rank"],
                    row["mean_variance"],
                    row["same_category_mAP"],
                    row["same_category_recall_at_1"],
                    row["identity_auroc"],
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not args.run:
        raise SystemExit("selection is implemented but not run. Pass --run only after the approved training.")
    device = torch.device("cuda:0")
    frozen = frozen_reference()
    model = SmoothIE().to(device)
    model.eval()
    rows = []
    for epoch in (5, 10, 15, 20, 25):
        path = TRAIN_OUT / f"epoch_{epoch:04d}.pt"
        if not path.exists():
            raise RuntimeError(
                f"missing prespecified checkpoint {path}. "
                "Intermediate epoch weights are not retained; selection.json holds the scored rows."
            )
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("run") != "train":
            raise RuntimeError(f"{path.name} is not a training checkpoint")
        model.load_state_dict(payload["model"])
        print(f"scoring epoch {epoch}", flush=True)
        rows.append(score_model(model, device, epoch))
        print(json.dumps({"epoch": epoch, "primary_mean_d": rows[-1]["primary_mean_d"], "same_category_mAP": rows[-1]["same_category_mAP"]}), flush=True)
    decision = select_checkpoint(rows, frozen)
    payload = _plain({"frozen": frozen, "rows": rows, "decision": decision})
    (TRAIN_OUT / "selection.json").write_text(json.dumps(payload, indent=2) + "\n")
    write_table(frozen, rows, decision)
    print(json.dumps(decision), flush=True)


if __name__ == "__main__":
    main()
