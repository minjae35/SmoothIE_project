"""Frozen DINOv2 and supervised ViT baselines.

Scores ABO validation and CORe50 development only. ABO test, CORe50 test,
and DAVIS are not opened. Nothing is trained.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smoothie.data.abo import (  # noqa: E402
    CANVAS,
    DEGREE_STEP,
    NEAR_STATIC,
    OUTPUT,
    ROI_AZIMUTHS,
    appearance_change,
    change_bin,
    crop_square,
    degree_of,
    endpoint_triplets,
    fit_white_canvas,
    foreground_mask,
    mask_bbox,
    occupancy,
    view_is_truncated,
)
from smoothie.data.core50 import DEV_CATEGORIES, DEV_GALLERY_SESSION, DEV_QUERY_SESSIONS, development_protocol  # noqa: E402
from smoothie.data.store import abo_image_path, dataset_root, load_spin_buckets, select_eligible_manifest  # noqa: E402
from smoothie.engine.benchmarks import evaluate_abo, evaluate_core50  # noqa: E402
from smoothie.engine.diagnostics import (  # noqa: E402
    RETRIEVAL_PAIRS,
    _rank1_from_features,
    framing_matched_rank1,
    geometry_rank1,
    permutation_null,
    train_geometry_scale,
    within_type_retrieval,
)
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.models.frozen import ENCODER_NAMES, FrozenEncoder, normalization_for  # noqa: E402

OFFSETS = {5: 1, 10: 2, 20: 4, 90: 18}
RETRIEVAL_ANGLES = (0, 90, 180, 270)
CONDITIONS = ("fixed", "object", "full", "background", "box")
# Official CORe50 numbering: five objects per category, category 1 starts at object 1.
DEV_OBJECTS = {2: (6, 7, 8, 9, 10), 5: (21, 22, 23, 24, 25), 8: (36, 37, 38, 39, 40)}
OUT = ROOT / "outputs" / "frozen_baseline"


def content_box(width: int, height: int, side: int = CANVAS) -> tuple[int, int, int, int]:
    scale = side / max(width, height)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    left = (side - new_w) // 2
    top = (side - new_h) // 2
    return left, top, left + new_w, top + new_h


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def load_edges() -> tuple[float, float]:
    payload = json.loads((ROOT / "outputs" / "abo_prep" / "train_tertiles.json").read_text())
    return float(payload["edges"]["small_max"]), float(payload["edges"]["moderate_max"])


def val_records() -> dict[str, dict]:
    chosen = {row["spin_id"] for row in select_eligible_manifest(load_spin_buckets()) if row["split"] == "val"}
    found = {}
    with (ROOT / "outputs" / "abo_prep" / "spin_records.jsonl").open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record["spin_id"] not in chosen:
                continue
            if record.get("split") != "val" or record.get("status") != "ok":
                raise RuntimeError(f"eligible val spin {record['spin_id']} is not an ok validation record")
            found[record["spin_id"]] = record
    missing = chosen - set(found)
    if missing:
        raise RuntimeError(f"{len(missing)} eligible validation spins have no measurement record")
    return found


def train_geometry_rows() -> list[dict]:
    rows = []
    with (ROOT / "outputs" / "abo_prep" / "spin_records.jsonl").open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("split") != "train" or record.get("status") != "ok":
                continue
            if record.get("log_aspect_0") is None:
                continue
            rows.append(
                {
                    "log_aspect": record["log_aspect_0"],
                    "box_w": record["box_w_0"],
                    "box_h": record["box_h_0"],
                }
            )
    return rows


def _resize224(image: Image.Image) -> np.ndarray:
    return np.asarray(image.resize((OUTPUT, OUTPUT), Image.Resampling.BICUBIC), dtype=np.uint8)


def _background_outside_square(canvas: Image.Image, origin_x: float, origin_y: float, side: float) -> np.ndarray:
    """Retired control. The expanded square covers the canvas, so this image is blank.

    Kept only so the original cache key can still be read. The diagnostic uses
    ``background_from_fixed_crop`` instead.
    """
    rgb = np.array(canvas)
    left = int(np.floor(origin_x))
    top = int(np.floor(origin_y))
    right = int(np.ceil(origin_x + side))
    bottom = int(np.ceil(origin_y + side))
    x0 = max(left, 0)
    y0 = max(top, 0)
    x1 = min(right, rgb.shape[1])
    y1 = min(bottom, rgb.shape[0])
    if x1 > x0 and y1 > y0:
        rgb[y0:y1, x0:x1] = 255
    return _resize224(Image.fromarray(rgb))


def background_from_fixed_crop(crop_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove the foreground mask from the fixed 224 crop and keep every other pixel."""
    mask = foreground_mask(crop_rgb)
    image = np.array(crop_rgb, dtype=np.uint8, copy=True)
    image[mask] = 255
    return image, mask


def _box_image(crop_rgb: np.ndarray) -> np.ndarray:
    mask = foreground_mask(crop_rgb)
    box = mask_bbox(mask)
    image = np.full((OUTPUT, OUTPUT, 3), 255, dtype=np.uint8)
    if box is not None:
        x0, y0, x1, y1 = box
        image[y0:y1, x0:x1] = 0
    return image


def prepare_one_spin(task: tuple) -> str:
    spin_id, record, low, high = task
    cache = OUT / "abo_cache"
    destination = cache / f"{spin_id}.npz"
    meta_path = cache / f"{spin_id}.json"
    square = record.get("square")
    if not square or len(square) != 3:
        raise RuntimeError(f"{spin_id} has no stored crop square")
    origin_x, origin_y, side = (float(value) for value in square)
    views = {}
    for azimuth in range(72):
        path = abo_image_path(f"{spin_id[:2]}/{spin_id}/{spin_id}_{azimuth:02d}.jpg")
        if "eligible/val" not in path.as_posix():
            raise RuntimeError(f"refusing to open a non-validation image: {path}")
        with Image.open(path) as image:
            rgb_image = image.convert("RGB")
            width, height = rgb_image.size
            canvas = fit_white_canvas(rgb_image)
        canvas_rgb = np.asarray(canvas)
        mask = foreground_mask(canvas_rgb)
        box = mask_bbox(mask)
        content = content_box(width, height)
        truncated = box is None or not mask.any() or view_is_truncated(mask, content)
        crop = crop_square(canvas, origin_x, origin_y, side)
        crop_rgb = np.asarray(crop, dtype=np.uint8)
        crop_mask = foreground_mask(crop_rgb)
        passed = (not truncated) and bool(crop_mask.any()) and occupancy(crop_mask) >= 0.05
        geometry = None
        if box is not None:
            geometry = {
                "log_aspect": float(np.log(max(width, 1) / max(height, 1))),
                "box_w": (box[2] - box[0]) / CANVAS,
                "box_h": (box[3] - box[1]) / CANVAS,
            }
        views[azimuth] = {
            "passed": passed,
            "crop": crop_rgb,
            "mask": crop_mask,
            "canvas": canvas,
            "geometry": geometry,
        }
    stored_valid = {
        (int(pair["a0"]), int(pair["a1"])): pair
        for pair in record["pairs"]
        if pair.get("valid") and pair.get("change") is not None
    }
    passed = {azimuth for azimuth, view in views.items() if view["passed"]}
    for left, right in stored_valid:
        passed.add(left)
        passed.add(right)
    pairs = []
    for offset, step in OFFSETS.items():
        for start in range(72):
            left = start
            right = (start + step) % 72
            if left in ROI_AZIMUTHS or right in ROI_AZIMUTHS:
                continue
            if left not in passed or right not in passed:
                continue
            if offset == 5 and (left, right) in stored_valid:
                measured = stored_valid[(left, right)]
                change = float(measured["change"])
                valid = True
                near = bool(measured.get("near_static")) or change <= NEAR_STATIC
            else:
                if offset == 5 and (left, right) not in stored_valid:
                    continue
                measured = appearance_change(
                    views[left]["crop"],
                    views[left]["mask"],
                    views[right]["crop"],
                    views[right]["mask"],
                )
                valid = bool(measured["valid"])
                change = measured["change"]
                near = bool(measured["near_static"])
            if not valid or change is None or near:
                continue
            name = change_bin(float(change), low, high)
            if name == "near_static":
                continue
            pairs.append(
                {
                    "a": degree_of(left),
                    "b": degree_of(right),
                    "offset": offset,
                    "bin": name,
                    "key_a": f"{spin_id}:{left}",
                    "key_b": f"{spin_id}:{right}",
                }
            )
    triplets = []
    valid_steps = {(int(pair["a0"]), int(pair["a1"])) for pair in record["pairs"] if pair.get("valid")}
    for first, second, third in endpoint_triplets(range(72)):
        if (first, second) in valid_steps and (second, third) in valid_steps:
            triplets.append({"keys": [f"{spin_id}:{first}", f"{spin_id}:{second}", f"{spin_id}:{third}"]})
    angles = {}
    arrays = {name: [] for name in CONDITIONS}
    azimuths = {name: [] for name in CONDITIONS}
    for azimuth, view in views.items():
        if azimuth not in passed or azimuth in ROI_AZIMUTHS:
            continue
        object_rgb = view["crop"].copy()
        object_rgb[~view["mask"]] = 255
        arrays["fixed"].append(view["crop"])
        arrays["object"].append(object_rgb)
        azimuths["fixed"].append(azimuth)
        azimuths["object"].append(azimuth)
        if degree_of(azimuth) in RETRIEVAL_ANGLES and view["geometry"] is not None:
            degree = degree_of(azimuth)
            angles[str(degree)] = view["geometry"]
            arrays["full"].append(_resize224(view["canvas"]))
            arrays["background"].append(_background_outside_square(view["canvas"], origin_x, origin_y, side))
            arrays["box"].append(_box_image(view["crop"]))
            azimuths["full"].append(azimuth)
            azimuths["background"].append(azimuth)
            azimuths["box"].append(azimuth)
    payload = {
        name: np.stack(arrays[name], axis=0) if arrays[name] else np.zeros((0, OUTPUT, OUTPUT, 3), dtype=np.uint8)
        for name in CONDITIONS
    }
    payload.update({f"{name}_az": np.asarray(azimuths[name], dtype=np.int16) for name in CONDITIONS})
    np.savez(destination, **payload)
    write_json(
        meta_path,
        {
            "spin_id": spin_id,
            "group_id": record["group_id"],
            "product_type": record["product_type"],
            "pairs": pairs,
            "triplets": triplets,
            "geometry": angles,
        },
    )
    return spin_id


def prepare_abo(limit: int = 0) -> None:
    records = val_records()
    spin_ids = sorted(records)
    if limit:
        spin_ids = spin_ids[:limit]
    low, high = load_edges()
    cache = OUT / "abo_cache"
    cache.mkdir(parents=True, exist_ok=True)
    geometry_rows = train_geometry_rows()
    scale = train_geometry_scale(geometry_rows)
    write_json(
        OUT / "geometry_scale.json",
        {"source": "train 0-degree gallery, status ok", "std": scale.tolist(), "n_train": len(geometry_rows)},
    )
    kept = []
    tasks = []
    for spin_id in spin_ids:
        if (cache / f"{spin_id}.npz").exists() and (cache / f"{spin_id}.json").exists():
            kept.append(spin_id)
            continue
        tasks.append((spin_id, records[spin_id], low, high))
    if tasks:
        with ProcessPoolExecutor(max_workers=16) as pool:
            for index, spin_id in enumerate(pool.map(prepare_one_spin, tasks), start=1):
                kept.append(spin_id)
                if index % 25 == 0 or index == len(tasks):
                    print(f"prepared {index}/{len(tasks)}", flush=True)
    scale_path = json.loads((OUT / "geometry_scale.json").read_text())
    scale_path["n_val"] = len(kept)
    write_json(OUT / "geometry_scale.json", scale_path)
    print(f"abo cache {len(kept)}", flush=True)


def _load_features(path: Path) -> dict[str, np.ndarray]:
    # NpzFile reads the whole array on every index, so copy it out once.
    with np.load(path) as payload:
        matrix = np.array(payload["features"], dtype=np.float32, copy=True)
        keys = [str(key) for key in payload["keys"]]
    return {key: matrix[index] for index, key in enumerate(keys)}


def encode_abo(encoder_name: str, device: str, batch_size: int) -> None:
    encoder = FrozenEncoder(encoder_name, device)
    cache = OUT / "abo_cache"
    feature_dir = OUT / "features" / encoder_name
    feature_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(cache.glob("*.npz"))
    for condition in CONDITIONS:
        destination = feature_dir / f"{condition}.npz"
        if destination.exists():
            print(f"skip encode {encoder_name} {condition}", flush=True)
            continue
        keys = []
        chunks = []
        batch_images = []
        batch_keys = []

        def flush() -> None:
            if not batch_images:
                return
            tensor = torch.from_numpy(np.stack(batch_images)).permute(0, 3, 1, 2).contiguous()
            chunks.append(encoder.encode(tensor, batch_size=batch_size).numpy())
            keys.extend(batch_keys)
            batch_images.clear()
            batch_keys.clear()

        for path in files:
            data = np.load(path)
            images = data[condition]
            azimuths = data[f"{condition}_az"]
            spin_id = path.stem
            for image, azimuth in zip(images, azimuths):
                batch_images.append(image)
                batch_keys.append(f"{spin_id}:{int(azimuth)}")
                if len(batch_images) >= batch_size:
                    flush()
        flush()
        features = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 768), dtype=np.float32)
        norms = np.linalg.norm(features, axis=1) if len(features) else np.zeros((0,))
        np.savez(destination, keys=np.asarray(keys), features=features.astype(np.float32))
        write_json(
            feature_dir / f"{condition}_norm.json",
            {
                "n": int(len(features)),
                "dim": int(features.shape[1]) if len(features) else 0,
                "zero_norms": int(np.sum(norms < 1e-6)),
                "mean_l2_before_metric_norm": float(norms.mean()) if len(norms) else None,
            },
        )
        print(f"encoded {encoder_name} {condition} {len(keys)}", flush=True)


def _protocol_from_cache() -> dict:
    groups: dict[str, dict] = {}
    for path in sorted((OUT / "abo_cache").glob("*.json")):
        meta = json.loads(path.read_text())
        group = groups.setdefault(meta["group_id"], {"group_id": meta["group_id"], "spins": []})
        group["spins"].append({"spin_id": meta["spin_id"], "pairs": meta["pairs"], "triplets": meta["triplets"]})
    return {"split": "val", "groups": list(groups.values())}


def _collapse_sample(features: dict[str, np.ndarray], metas: list[dict]) -> dict:
    """Same count of views from every spin, and the same frames for every encoder.

    No azimuth is present for every eligible spin. K is the smallest number of
    passed non-ROI views, and each spin contributes its K lowest azimuths.
    """
    chosen = []
    for meta in metas:
        prefix = meta["spin_id"] + ":"
        azimuths = sorted(
            int(key.split(":", 1)[1])
            for key in features
            if key.startswith(prefix) and int(key.split(":", 1)[1]) not in ROI_AZIMUTHS
        )
        chosen.append(azimuths)
    if not chosen or min(len(azimuths) for azimuths in chosen) == 0:
        return {"normalized_effective_rank": None, "mean_variance": None, "n_views_per_group": 0, "n_groups": len(metas)}
    count = min(len(azimuths) for azimuths in chosen)
    rows = []
    for meta, azimuths in zip(metas, chosen):
        for azimuth in azimuths[:count]:
            rows.append(features[f"{meta['spin_id']}:{azimuth}"])
    stats = collapse_stats(np.stack(rows))
    stats["n_views_per_group"] = count
    stats["n_groups"] = len(metas)
    stats["n_rows"] = len(rows)
    stats["sample_rule"] = (
        "K is the minimum number of passed non-ROI views across eligible validation spins. "
        "Each spin contributes its K lowest azimuths. Both encoders use that frame list."
    )
    return stats


def score_abo() -> dict:
    protocol = _protocol_from_cache()
    metas = [json.loads(path.read_text()) for path in sorted((OUT / "abo_cache").glob("*.json"))]
    scale = np.asarray(json.loads((OUT / "geometry_scale.json").read_text())["std"], dtype=np.float64)
    reports = {}
    for encoder_name in ENCODER_NAMES:
        feature_dir = OUT / "features" / encoder_name
        fixed = _load_features(feature_dir / "fixed.npz")
        smoothness = evaluate_abo(protocol, fixed)
        smoothness.pop("pair_index", None)
        object_features = _load_features(feature_dir / "object.npz")
        object_smooth = evaluate_abo(protocol, object_features)
        object_smooth.pop("pair_index", None)
        tables = {condition: _load_features(feature_dir / f"{condition}.npz") for condition in CONDITIONS}
        items = []
        for meta in metas:
            features = {angle: {} for angle in RETRIEVAL_ANGLES}
            for condition, table in tables.items():
                for angle in RETRIEVAL_ANGLES:
                    key = f"{meta['spin_id']}:{angle // DEGREE_STEP}"
                    if key in table:
                        features[angle][condition] = np.asarray(table[key], dtype=np.float64)
            items.append(
                {
                    "spin_id": meta["spin_id"],
                    "product_type": meta["product_type"],
                    "geometry": {int(angle): value for angle, value in meta["geometry"].items()},
                    "features": features,
                }
            )
        diagnostics = {}
        for condition in CONDITIONS:
            retrieval = within_type_retrieval(items, condition)
            retrieval["by_type"] = [row for row in retrieval["by_type"] if row.get("claim")]
            diagnostics[condition] = {
                "retrieval": retrieval,
                "permutation": permutation_null(items, condition),
                "framing_matched": framing_matched_rank1(items, condition, scale),
            }
        geometry = []
        by_type: dict[str, list] = {}
        for item in items:
            by_type.setdefault(item["product_type"], []).append(item)
        geometry_hits = []
        for rows in by_type.values():
            for gallery_angle, query_angle in ((0, 90), (180, 270)):
                gallery = []
                queries = []
                for row in rows:
                    left = row["geometry"].get(gallery_angle)
                    right = row["geometry"].get(query_angle)
                    if left is None or right is None:
                        continue
                    gallery.append(left)
                    queries.append(right)
                result = geometry_rank1(gallery, queries, scale)
                if result["rank1"] is not None:
                    geometry_hits.append(result)
        if geometry_hits:
            weight = sum(item["n"] for item in geometry_hits)
            geometry = {
                "rank1": sum(item["rank1"] * item["n"] for item in geometry_hits) / weight,
                "n": weight,
                "ties": sum(item["ties"] for item in geometry_hits),
            }
        else:
            geometry = {"rank1": None, "n": 0, "ties": 0}
        print(f"scored abo {encoder_name}", flush=True)
        reports[encoder_name] = {
            "normalization": normalization_for(encoder_name),
            "smoothness": {
                "primary_mean_d": smoothness["primary_mean_d"],
                "curve": smoothness["curve"],
                "turning_angle": smoothness["turning_angle"],
                "turning_omitted": smoothness["turning_omitted"],
                "turning_evaluated": smoothness["turning_evaluated"],
                "n_groups": smoothness["n_groups"],
            },
            "object_only_smoothness": {
                "primary_mean_d": object_smooth["primary_mean_d"],
                "curve": object_smooth["curve"],
                "turning_angle": object_smooth["turning_angle"],
                "turning_omitted": object_smooth["turning_omitted"],
            },
            "collapse": _collapse_sample(fixed, metas),
            "diagnostics": diagnostics,
            "aspect_and_box_geometry": geometry,
            "norm": {
                condition: json.loads((feature_dir / f"{condition}_norm.json").read_text()) for condition in CONDITIONS
            },
        }
        # Azimuth lists make the json large and are the same sample definition.
        reports[encoder_name]["collapse"].pop("azimuths", None)
    return reports


def extract_core50(zip_path: Path) -> Path:
    root = dataset_root("core50")
    root.mkdir(parents=True, exist_ok=True)
    objects = {object_id for values in DEV_OBJECTS.values() for object_id in values}
    sessions = {DEV_GALLERY_SESSION, *DEV_QUERY_SESSIONS}
    extracted = 0
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            parts = Path(info.filename).parts
            session = object_id = None
            for part in parts:
                if len(part) >= 2 and part[0] == "s" and part[1:].isdigit():
                    session = int(part[1:])
                if len(part) >= 2 and part[0] == "o" and part[1:].isdigit():
                    object_id = int(part[1:])
            if session not in sessions or object_id not in objects:
                continue
            destination = root / f"s{session}" / f"o{object_id}" / Path(info.filename).name
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(archive.read(info))
            extracted += 1
    print(f"core50 development frames {extracted}", flush=True)
    return root


def _uniform(paths: list[Path], count: int) -> list[Path]:
    ordered = sorted(paths, key=lambda path: path.name)
    if count >= len(ordered):
        return ordered
    if count <= 1:
        return ordered[:count]
    indexes = [int(round(i * (len(ordered) - 1) / (count - 1))) for i in range(count)]
    return [ordered[index] for index in indexes]


def core50_frame_table(root: Path) -> tuple[dict, int]:
    counts = []
    folders = {}
    for category, objects in DEV_OBJECTS.items():
        for object_id in objects:
            for session in (DEV_GALLERY_SESSION, *DEV_QUERY_SESSIONS):
                folder = root / f"s{session}" / f"o{object_id}"
                frames = list(folder.glob("*.png"))
                if not frames:
                    raise RuntimeError(f"missing CORe50 development frames in {folder}")
                counts.append(len(frames))
                folders[(category, object_id, session)] = frames
    count = min(counts)
    return folders, count


def prepare_core50_images(root: Path) -> int:
    folders, count = core50_frame_table(root)
    cache = OUT / "core50_cache"
    cache.mkdir(parents=True, exist_ok=True)
    manifest = {"count_per_object_session": count, "k_specified_by_design": False, "frames": []}
    for (category, object_id, session), frames in sorted(folders.items()):
        chosen = _uniform(frames, count)
        images = []
        keys = []
        for path in chosen:
            with Image.open(path) as image:
                rgb = image.convert("RGB")
            if rgb.size != (128, 128):
                side = max(rgb.size)
                canvas = Image.new("RGB", (side, side), (255, 255, 255))
                canvas.paste(rgb, ((side - rgb.size[0]) // 2, (side - rgb.size[1]) // 2))
                rgb = canvas
            images.append(np.asarray(rgb.resize((OUTPUT, OUTPUT), Image.Resampling.BICUBIC), dtype=np.uint8))
            keys.append(f"s{session}/o{object_id}/{path.stem}")
            manifest["frames"].append(
                {"frame": keys[-1], "object_id": f"o{object_id}", "session": session, "category": category}
            )
        np.savez(cache / f"s{session}_o{object_id}.npz", images=np.stack(images), keys=np.asarray(keys))
    write_json(OUT / "core50_manifest.json", manifest)
    return count


def encode_core50(encoder_name: str, device: str, batch_size: int) -> None:
    destination = OUT / "features" / encoder_name / "core50.npz"
    if destination.exists():
        print(f"skip encode {encoder_name} core50", flush=True)
        return
    encoder = FrozenEncoder(encoder_name, device)
    keys = []
    chunks = []
    batch_images = []
    batch_keys = []

    def flush() -> None:
        if not batch_images:
            return
        tensor = torch.from_numpy(np.stack(batch_images)).permute(0, 3, 1, 2).contiguous()
        chunks.append(encoder.encode(tensor, batch_size=batch_size).numpy())
        keys.extend(batch_keys)
        batch_images.clear()
        batch_keys.clear()

    for path in sorted((OUT / "core50_cache").glob("*.npz")):
        data = np.load(path)
        for image, key in zip(data["images"], data["keys"]):
            batch_images.append(image)
            batch_keys.append(str(key))
            if len(batch_images) >= batch_size:
                flush()
    flush()
    features = np.concatenate(chunks, axis=0)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(destination, keys=np.asarray(keys), features=features.astype(np.float32))
    print(f"encoded {encoder_name} core50 {len(keys)}", flush=True)


def score_core50() -> dict:
    manifest = json.loads((OUT / "core50_manifest.json").read_text())
    protocol = development_protocol()
    frames = manifest["frames"]
    if {row["category"] for row in frames} != set(DEV_CATEGORIES):
        raise RuntimeError("CORe50 cache is not the development category set")
    if {row["session"] for row in frames} != {DEV_GALLERY_SESSION, *DEV_QUERY_SESSIONS}:
        raise RuntimeError("CORe50 cache includes a session outside development")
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
    reports = {}
    for encoder_name in ENCODER_NAMES:
        features = _load_features(OUT / "features" / encoder_name / "core50.npz")
        print(f"scoring core50 {encoder_name}", flush=True)
        report = evaluate_core50(protocol, features)
        print(f"scored core50 {encoder_name}", flush=True)
        report["frames_per_object_session"] = manifest["count_per_object_session"]
        report["k_specified_by_design"] = False
        report["enrollment_note"] = (
            "Every development object and session contributes the same count, "
            "uniformly spaced. The count is the shortest recording in this partition, "
            "not a locked design constant."
        )
        reports[encoder_name] = report
    return reports


def _curve_mean(report: dict, offset: int, name: str) -> float | None:
    return report["smoothness"]["curve"][f"{offset}_{name}"]["mean"]


def write_tables(abo: dict, core50: dict) -> None:
    abo_path = OUT / "abo_validation.csv"
    with abo_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "primary_5deg_small",
                "p95_5deg_small",
                "mean_5_small",
                "mean_5_moderate",
                "mean_5_high",
                "mean_10_small",
                "mean_10_moderate",
                "mean_10_high",
                "mean_20_small",
                "mean_20_moderate",
                "mean_20_high",
                "mean_90_small",
                "mean_90_moderate",
                "mean_90_high",
                "turning_angle_rad",
                "turning_omitted",
                "normalized_effective_rank",
                "effective_rank",
                "mean_variance",
                "collapsed",
                "n_groups",
                "views_per_group",
            ]
        )
        for name, report in abo.items():
            curve = report["smoothness"]["curve"]
            collapse = report["collapse"]
            writer.writerow(
                [
                    name,
                    report["smoothness"]["primary_mean_d"],
                    curve["5_small"]["p95"],
                    *[_curve_mean(report, offset, bin_name) for offset in (5, 10, 20, 90) for bin_name in ("small", "moderate", "high")],
                    report["smoothness"]["turning_angle"],
                    report["smoothness"]["turning_omitted"],
                    collapse.get("normalized_effective_rank"),
                    collapse.get("effective_rank"),
                    collapse.get("mean_variance"),
                    collapse.get("collapsed"),
                    report["smoothness"]["n_groups"],
                    collapse.get("n_views_per_group"),
                ]
            )
    core_path = OUT / "core50_development.csv"
    with core_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "full_mAP", "full_recall_at_1", "same_category_mAP", "same_category_recall_at_1", "identity_auroc", "frames_per_object_session"])
        for name, report in core50.items():
            writer.writerow(
                [
                    name,
                    report["full_gallery"]["mAP"],
                    report["full_gallery"]["recall_at_1"],
                    report["same_category"]["mAP"],
                    report["same_category"]["recall_at_1"],
                    report["identity"]["identity_auroc"],
                    report["frames_per_object_session"],
                ]
            )
    diag_path = OUT / "abo_shortcuts.csv"
    with diag_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["model", "condition", "within_type_rank1", "within_type_mAP", "within_type_recall_at_1", "null_p95", "flagged", "framing_matched_rank1", "framing_coverage", "framing_ties"]
        )
        for name, report in abo.items():
            for condition, diagnostic in report["diagnostics"].items():
                retrieval = diagnostic["retrieval"]["overall"]
                null = diagnostic["permutation"]
                framing = diagnostic["framing_matched"]
                writer.writerow(
                    [
                        name,
                        condition,
                        retrieval["rank1"],
                        retrieval["mAP"],
                        retrieval["recall_at_1"],
                        null.get("null_p95"),
                        null.get("flagged"),
                        framing.get("rank1"),
                        framing.get("coverage"),
                        framing.get("ties"),
                    ]
                )
            geometry = report["aspect_and_box_geometry"]
            writer.writerow([name, "aspect_and_box_geometry", geometry["rank1"], "", "", "", "", "", "", geometry["ties"]])


def _summarize(values: np.ndarray) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "median": float(np.median(array)),
        "mean": float(array.mean()),
        "p95": float(np.quantile(array, 0.95)),
        "max": float(array.max()),
    }


def _mask_holes(kept: np.ndarray) -> np.ndarray:
    """Background pixels enclosed by the foreground, not connected to the border."""
    import cv2

    canvas = np.full((kept.shape[0] + 2, kept.shape[1] + 2), 255, dtype=np.uint8)
    canvas[1:-1, 1:-1] = np.where(kept, 255, 0)
    flood = canvas.copy()
    fill_mask = np.zeros((canvas.shape[0] + 2, canvas.shape[1] + 2), dtype=np.uint8)
    cv2.floodFill(flood, fill_mask, (0, 0), 128)
    enclosed = flood[1:-1, 1:-1] == 255
    return enclosed & kept


def _residual_record(crop: np.ndarray, image: np.ndarray, mask: np.ndarray) -> dict:
    kept = ~mask
    nonwhite = np.any(image != 255, axis=2)
    low = crop.min(axis=2)
    high = crop.max(axis=2)
    chroma = high - low
    ring = np.zeros(mask.shape, dtype=bool)
    ring[1:] |= mask[:-1]
    ring[:-1] |= mask[1:]
    ring[:, 1:] |= mask[:, :-1]
    ring[:, :-1] |= mask[:, 1:]
    ring[2:] |= mask[:-2]
    ring[:-2] |= mask[2:]
    ring[:, 2:] |= mask[:, :-2]
    ring[:, :-2] |= mask[:, 2:]
    ring &= kept
    holes = _mask_holes(kept)
    kept_pixels = crop[kept].astype(np.int16)
    deviation = (255 - kept_pixels).max(axis=1) if kept.any() else np.zeros(0, dtype=np.int16)
    return {
        "nonwhite_fraction": float(nonwhite.mean()),
        "kept_fraction": float(kept.mean()),
        "mask_fraction": float(mask.mean()),
        "nonwhite_count": int(nonwhite.sum()),
        "ring_nonwhite_count": int(np.logical_and(ring, nonwhite).sum()),
        "hole_count": int(holes.sum()),
        "hole_nonwhite_count": int(np.logical_and(holes, nonwhite).sum()),
        "shadow_removed_fraction": float((mask & (chroma <= 8) & (low < 250)).mean()),
        "colored_kept": int((kept & (chroma > 8)).sum()),
        "dark_kept": int((kept & (low < 250)).sum()),
        "max_deviation": int(deviation.max()) if len(deviation) else 0,
        "fully_white": bool(not nonwhite.any()),
    }


def diagnose_background(devices: dict[str, str], batch_size: int) -> None:
    """Rebuild background-only on the fixed crop and score that input only.

    Fixed, object, box, and geometry results are read back from the saved
    baseline. The blank canvas-wipe features are not reused as this condition.
    """
    metas = [json.loads(path.read_text()) for path in sorted((OUT / "abo_cache").glob("*.json"))]
    meta_by_spin = {meta["spin_id"]: meta for meta in metas}
    records = []
    images = []
    keys = []
    for path in sorted((OUT / "abo_cache").glob("*.npz")):
        data = np.load(path)
        for crop, azimuth in zip(data["fixed"], data["fixed_az"].astype(int)):
            if degree_of(int(azimuth)) not in RETRIEVAL_ANGLES:
                continue
            crop_rgb = np.asarray(crop, dtype=np.uint8)
            image, mask = background_from_fixed_crop(crop_rgb)
            record = _residual_record(crop_rgb, image, mask)
            record["spin_id"] = path.stem
            record["azimuth"] = int(azimuth)
            records.append(record)
            images.append(image)
            keys.append(f"{path.stem}:{int(azimuth)}")
    previous_keys = set()
    with np.load(OUT / "features" / "dinov2_vitb14" / "background.npz") as payload:
        previous_keys = {str(key) for key in payload["keys"]}
    if set(keys) != previous_keys:
        raise RuntimeError("corrected background views are not the same retrieval views as the saved baseline")
    nonwhite = np.array([row["nonwhite_fraction"] for row in records])
    nonwhite_count = int(sum(row["nonwhite_count"] for row in records))
    ring_count = int(sum(row["ring_nonwhite_count"] for row in records))
    hole_nonwhite = int(sum(row["hole_nonwhite_count"] for row in records))
    validity = {
        "definition": (
            "On the stored fixed 224 crop, pixels in the foreground mask are set to white. "
            "Every pixel outside that mask is copied unchanged."
        ),
        "n_views": len(records),
        "same_views_as_saved_background_features": True,
        "fully_white": int(sum(row["fully_white"] for row in records)),
        "nonwhite_fraction": _summarize(nonwhite),
        "views_below_1_percent_nonwhite": int(np.sum(nonwhite < 0.01)),
        "views_at_least_5_percent_nonwhite": int(np.sum(nonwhite >= 0.05)),
        "kept_fraction": _summarize([row["kept_fraction"] for row in records]),
        "max_channel_deviation_from_white": int(max(row["max_deviation"] for row in records)),
        "colored_pixels_kept": int(sum(row["colored_kept"] for row in records)),
        "dark_pixels_kept": int(sum(row["dark_kept"] for row in records)),
        "nonwhite_pixels_on_2px_mask_boundary": ring_count / nonwhite_count if nonwhite_count else None,
        "nonwhite_pixels_in_enclosed_mask_holes": hole_nonwhite / nonwhite_count if nonwhite_count else None,
        "shadow_removed_fraction": _summarize([row["shadow_removed_fraction"] for row in records]),
        "shadow_rule": "Low-chroma pixels darker than 250 are inside the foreground mask, so this control deletes them with the object.",
        "usable_background": False,
        "reason": (
            "Outside the mask, the white rule leaves only pixels with a minimum channel of at least 250 "
            "and a channel range of at most 8. The leftover nonwhite pixels are a faint boundary, not a studio background."
        ),
    }
    print(json.dumps(validity, indent=2), flush=True)
    scale = np.asarray(json.loads((OUT / "geometry_scale.json").read_text())["std"], dtype=np.float64)
    scored = {}
    for encoder_name, device in devices.items():
        destination = OUT / "features" / encoder_name / "background_crop.npz"
        if destination.exists():
            print(f"skip encode {encoder_name} background_crop", flush=True)
        else:
            encoder = FrozenEncoder(encoder_name, device)
            chunks = []
            for start in range(0, len(images), batch_size):
                batch = images[start : start + batch_size]
                tensor = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).contiguous()
                chunks.append(encoder.encode(tensor, batch_size=batch_size).numpy())
            features = np.concatenate(chunks, axis=0)
            norms = np.linalg.norm(features, axis=1)
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.savez(destination, keys=np.asarray(keys), features=features.astype(np.float32))
            write_json(
                OUT / "features" / encoder_name / "background_crop_norm.json",
                {
                    "n": int(len(features)),
                    "dim": int(features.shape[1]),
                    "zero_norms": int(np.sum(norms < 1e-6)),
                    "mean_l2_before_metric_norm": float(norms.mean()),
                },
            )
            del encoder
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"encoded {encoder_name} background_crop {len(keys)}", flush=True)
        table = _load_features(destination)
        items = []
        for meta in metas:
            features = {angle: {} for angle in RETRIEVAL_ANGLES}
            for angle in RETRIEVAL_ANGLES:
                key = f"{meta['spin_id']}:{angle // DEGREE_STEP}"
                if key in table:
                    features[angle]["background_crop"] = np.asarray(table[key], dtype=np.float64)
            items.append(
                {
                    "spin_id": meta["spin_id"],
                    "product_type": meta["product_type"],
                    "geometry": {int(angle): value for angle, value in meta["geometry"].items()},
                    "features": features,
                }
            )
        retrieval = within_type_retrieval(items, "background_crop")
        null = permutation_null(items, "background_crop")
        framing = framing_matched_rank1(items, "background_crop", scale)
        scored[encoder_name] = {
            "retrieval": retrieval["overall"],
            "permutation": {key: null[key] for key in ("observed_rank1", "null_mean", "null_p95", "flagged", "draws", "seed")},
            "framing_matched": framing,
            "n_spins_in_cache": len(meta_by_spin),
        }
        print(
            f"background_crop {encoder_name} rank1 {retrieval['overall']['rank1']} n {retrieval['overall']['n_products']}",
            flush=True,
        )
    previous = json.loads((OUT / "comparison.json").read_text())
    reference = {}
    for encoder_name, report in previous["abo_validation"].items():
        reference[encoder_name] = {
            "fixed_rank1": report["diagnostics"]["fixed"]["retrieval"]["overall"]["rank1"],
            "object_rank1": report["diagnostics"]["object"]["retrieval"]["overall"]["rank1"],
            "blank_background_rank1": report["diagnostics"]["background"]["retrieval"]["overall"]["rank1"],
            "box_framing_rank1": report["diagnostics"]["box"]["retrieval"]["overall"]["rank1"],
            "aspect_and_box_geometry_rank1": report["aspect_and_box_geometry"]["rank1"],
            "fixed_5deg_small": report["smoothness"]["primary_mean_d"],
            "object_5deg_small": report["object_only_smoothness"]["primary_mean_d"],
        }
    payload = {
        "interpretation": (
            "배경을 제거해도 Retrieval과 5° Feature Distance가 거의 유지되지만, "
            "물체를 제거하면 Retrieval 성능이 크게 하락한다. "
            "뒤의 하락은 배경이 보존된 입력에서 확인된 결과가 아니다."
        ),
        "validity": validity,
        "background_crop": scored,
        "reused_baseline": reference,
        "framing_only_is_separate": (
            "Box image and aspect/box geometry are the framing-only controls. "
            "They do not use the corrected background image."
        ),
        "limit": (
            "The corrected image does not retain enough background to test a background shortcut. "
            "A low rank-1 here is not evidence that background shortcuts are absent."
        ),
        "test_split_used": False,
        "trained": False,
        "full_baseline_rerun": False,
    }
    write_json(OUT / "background_crop_diagnostic.json", payload)
    csv_path = OUT / "background_crop_diagnostic.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "condition",
                "within_type_rank1",
                "within_type_mAP",
                "null_p95",
                "framing_matched_rank1",
                "source",
            ]
        )
        for encoder_name, report in previous["abo_validation"].items():
            for condition, source in (
                ("fixed", "reused"),
                ("object", "reused"),
                ("background_canvas_wipe", "reused_invalid"),
                ("box_framing_only", "reused"),
            ):
                key = {"background_canvas_wipe": "background", "box_framing_only": "box"}.get(condition, condition)
                diagnostic = report["diagnostics"][key]
                writer.writerow(
                    [
                        encoder_name,
                        condition,
                        diagnostic["retrieval"]["overall"]["rank1"],
                        diagnostic["retrieval"]["overall"]["mAP"],
                        diagnostic["permutation"]["null_p95"],
                        diagnostic["framing_matched"]["rank1"],
                        source,
                    ]
                )
            writer.writerow(
                [
                    encoder_name,
                    "aspect_and_box_geometry",
                    report["aspect_and_box_geometry"]["rank1"],
                    "",
                    "",
                    "",
                    "reused_framing_only",
                ]
            )
            current = scored[encoder_name]
            writer.writerow(
                [
                    encoder_name,
                    "background_crop",
                    current["retrieval"]["rank1"],
                    current["retrieval"]["mAP"],
                    current["permutation"]["null_p95"],
                    current["framing_matched"]["rank1"],
                    "recomputed",
                ]
            )
    print(f"wrote {OUT / 'background_crop_diagnostic.json'}", flush=True)


DILATION_RADII = (0, 2, 4, 8)


def _dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Square dilation. Radius r covers the Chebyshev neighborhood of r pixels."""
    if radius <= 0:
        return mask
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), dtype=np.uint8)
    import cv2

    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)


def _whiten_mask(crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
    image = np.array(crop, dtype=np.uint8, copy=True)
    image[mask] = 255
    return image


def _residual_bins(crop: np.ndarray, original: np.ndarray, removed: np.ndarray) -> dict:
    """Where nonwhite pixels sit after the dilated mask has been whitened."""
    import cv2

    image = _whiten_mask(crop, removed)
    nonwhite = np.any(image != 255, axis=2)
    kept = ~original
    holes = _mask_holes(kept)
    if original.any():
        distance = np.rint(cv2.distanceTransform(np.where(original, 0, 255).astype(np.uint8), cv2.DIST_C, 3))
    else:
        distance = np.full(original.shape, 999, dtype=np.float32)
    box = mask_bbox(original)
    inside = np.zeros(original.shape, dtype=bool)
    if box is not None:
        x0, y0, x1, y1 = box
        inside[y0:y1, x0:x1] = True
    outside = nonwhite & ~holes
    return {
        "image": image,
        "nonwhite": int(nonwhite.sum()),
        "fully_white": bool(not nonwhite.any()),
        "max_deviation": int((255 - image.astype(np.int16)).max()) if nonwhite.any() else 0,
        "holes": int((nonwhite & holes).sum()),
        "dist_1_to_2": int((outside & (distance <= 2)).sum()),
        "dist_3_to_4": int((outside & (distance > 2) & (distance <= 4)).sum()),
        "dist_5_to_8": int((outside & (distance > 4) & (distance <= 8)).sum()),
        "far_inside_bbox": int((outside & (distance > 8) & inside).sum()),
        "far_outside_bbox": int((outside & (distance > 8) & ~inside).sum()),
    }


def _retrieval_views():
    for path in sorted((OUT / "abo_cache").glob("*.npz")):
        data = np.load(path)
        for crop, azimuth in zip(data["fixed"], data["fixed_az"].astype(int)):
            azimuth = int(azimuth)
            if degree_of(azimuth) not in RETRIEVAL_ANGLES:
                continue
            yield path.stem, azimuth, np.array(crop, dtype=np.uint8, copy=True)


def _nonwhite_query_rank1(items: list[dict], feature_key: str) -> dict:
    """Same galleries as the protocol, but blank queries are counted apart."""
    hits = []
    kept = []
    blank = 0
    by_type: dict[str, list] = {}
    for item in items:
        by_type.setdefault(item["product_type"], []).append(item)
    for rows in by_type.values():
        usable = [
            row
            for row in rows
            if all(angle in row["features"] and feature_key in row["features"][angle] for pair in RETRIEVAL_PAIRS for angle in pair)
        ]
        if len(usable) < 2:
            continue
        for gallery_angle, query_angle in RETRIEVAL_PAIRS:
            query = np.stack([row["features"][query_angle][feature_key] for row in usable])
            gallery = np.stack([row["features"][gallery_angle][feature_key] for row in usable])
            ids = [row["spin_id"] for row in usable]
            row_hits, _score = _rank1_from_features(query, gallery, ids, ids)
            blank_query = np.asarray([row["blank"][query_angle] for row in usable], dtype=bool)
            hits.append(row_hits)
            kept.append(row_hits[~blank_query])
            blank += int(blank_query.sum())
    pooled = np.concatenate(hits) if hits else np.zeros(0, dtype=bool)
    kept_hits = np.concatenate(kept) if kept else np.zeros(0, dtype=bool)
    return {
        "blank_queries": blank,
        "nonblank_queries": int(kept_hits.size),
        "nonblank_rank1": float(kept_hits.mean()) if kept_hits.size else None,
        "protocol_rank1_check": float(pooled.mean()) if pooled.size else None,
    }


def _save_dilation_examples(chosen: list[tuple[str, int]]) -> None:
    from PIL import ImageDraw

    destination = OUT / "background_dilation_examples"
    destination.mkdir(parents=True, exist_ok=True)
    wanted = {(spin_id, azimuth) for spin_id, azimuth in chosen}
    found = {}
    for spin_id, azimuth, crop in _retrieval_views():
        if (spin_id, azimuth) not in wanted:
            continue
        original = foreground_mask(crop)
        panels = [crop]
        for radius in DILATION_RADII:
            panels.append(_whiten_mask(crop, _dilate_mask(original, radius)))
        found[(spin_id, azimuth)] = panels
    for spin_id, azimuth in chosen:
        panels = found[(spin_id, azimuth)]
        actual = np.concatenate(panels, axis=1)
        amplified = [panels[0]]
        for panel in panels[1:]:
            amplified.append(np.clip((255 - panel.astype(np.int16)) * 40, 0, 255).astype(np.uint8))
        sheet = np.concatenate([actual, np.concatenate(amplified, axis=1)], axis=0)
        image = Image.fromarray(sheet)
        draw = ImageDraw.Draw(image)
        labels = ("fixed", "r0", "r2", "r4", "r8")
        for index, label in enumerate(labels):
            draw.text((index * OUTPUT + 4, 4), label, fill=(0, 0, 0))
        draw.text((4, OUTPUT + 4), "x40 residual", fill=(255, 255, 255))
        image.save(destination / f"{spin_id}_{degree_of(azimuth):03d}.png")
    print(f"wrote {destination}", flush=True)


def diagnose_dilation(devices: dict[str, str], batch_size: int) -> None:
    """Dilate the background-only mask and encode only those new inputs."""
    bins = {
        radius: {
            "nonwhite_fraction": [],
            "fully_white": 0,
            "max_deviation": 0,
            "nonwhite_pixels": 0,
            "holes": 0,
            "dist_1_to_2": 0,
            "dist_3_to_4": 0,
            "dist_5_to_8": 0,
            "far_inside_bbox": 0,
            "far_outside_bbox": 0,
        }
        for radius in DILATION_RADII
    }
    keys = []
    blank = {radius: {} for radius in DILATION_RADII}
    best_far = ("", 0, -1)
    for spin_id, azimuth, crop in _retrieval_views():
        key = f"{spin_id}:{azimuth}"
        keys.append(key)
        original = foreground_mask(crop)
        for radius in DILATION_RADII:
            record = _residual_bins(crop, original, _dilate_mask(original, radius))
            fraction = record["nonwhite"] / crop.shape[0] / crop.shape[1]
            summary = bins[radius]
            summary["nonwhite_fraction"].append(fraction)
            summary["fully_white"] += int(record["fully_white"])
            summary["max_deviation"] = max(summary["max_deviation"], record["max_deviation"])
            summary["nonwhite_pixels"] += record["nonwhite"]
            for name in ("holes", "dist_1_to_2", "dist_3_to_4", "dist_5_to_8", "far_inside_bbox", "far_outside_bbox"):
                summary[name] += record[name]
            blank[radius][key] = record["fully_white"]
            if radius == 8 and record["nonwhite"] > best_far[2]:
                best_far = (spin_id, azimuth, record["nonwhite"])
    with np.load(OUT / "features" / "dinov2_vitb14" / "background_crop.npz") as payload:
        previous = [str(key) for key in payload["keys"]]
    if set(keys) != set(previous):
        raise RuntimeError("dilation views are not the saved background-only retrieval views")
    validity = {}
    original_pixels = bins[0]["nonwhite_pixels"]
    for radius, summary in bins.items():
        accounted = (
            summary["holes"]
            + summary["dist_1_to_2"]
            + summary["dist_3_to_4"]
            + summary["dist_5_to_8"]
            + summary["far_inside_bbox"]
            + summary["far_outside_bbox"]
        )
        if accounted != summary["nonwhite_pixels"]:
            raise RuntimeError(f"radius {radius} residual locations do not cover the nonwhite pixels")
        total = summary["nonwhite_pixels"]
        validity[str(radius)] = {
            "n_views": len(keys),
            "fully_white": summary["fully_white"],
            "nonwhite_fraction": _summarize(summary["nonwhite_fraction"]),
            "max_channel_deviation_from_white": summary["max_deviation"],
            "nonwhite_pixels": total,
            "share_of_undilated_nonwhite": (total / original_pixels) if original_pixels else None,
            "enclosed_holes": total and summary["holes"] / total,
            "boundary_dist_1_to_2": total and summary["dist_1_to_2"] / total,
            "boundary_dist_3_to_4": total and summary["dist_3_to_4"] / total,
            "boundary_dist_5_to_8": total and summary["dist_5_to_8"] / total,
            "far_inside_bbox": total and summary["far_inside_bbox"] / total,
            "far_outside_bbox": total and summary["far_outside_bbox"] / total,
        }
    print(json.dumps(validity, indent=2), flush=True)
    examples = [("a1ba7808", 0), ("ce82dd95", 36), ("eb4ae837", 54)]
    if best_far[2] > 0 and (best_far[0], best_far[1]) not in examples:
        examples.append((best_far[0], best_far[1]))
    _save_dilation_examples(examples)

    def build(radius: int) -> list[np.ndarray]:
        images = []
        built = []
        for spin_id, azimuth, crop in _retrieval_views():
            images.append(_whiten_mask(crop, _dilate_mask(foreground_mask(crop), radius)))
            built.append(f"{spin_id}:{azimuth}")
        if built != keys:
            raise RuntimeError("dilation image order changed")
        return images

    for encoder_name, device in devices.items():
        pending = [
            radius
            for radius in DILATION_RADII
            if radius > 0 and not (OUT / "features" / encoder_name / f"background_dilate{radius}.npz").exists()
        ]
        if not pending:
            print(f"skip encode {encoder_name} dilation", flush=True)
            continue
        encoder = FrozenEncoder(encoder_name, device)
        for radius in pending:
            images = build(radius)
            chunks = []
            for start in range(0, len(images), batch_size):
                tensor = torch.from_numpy(np.stack(images[start : start + batch_size])).permute(0, 3, 1, 2).contiguous()
                chunks.append(encoder.encode(tensor, batch_size=batch_size).numpy())
            features = np.concatenate(chunks, axis=0)
            destination = OUT / "features" / encoder_name / f"background_dilate{radius}.npz"
            np.savez(destination, keys=np.asarray(keys), features=features.astype(np.float32))
            print(f"encoded {encoder_name} dilate{radius} {len(keys)}", flush=True)
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    metas = [json.loads(path.read_text()) for path in sorted((OUT / "abo_cache").glob("*.json"))]
    scale = np.asarray(json.loads((OUT / "geometry_scale.json").read_text())["std"], dtype=np.float64)
    previous_report = json.loads((OUT / "background_crop_diagnostic.json").read_text())
    scored = {}
    for encoder_name in devices:
        scored[encoder_name] = {}
        for radius in DILATION_RADII:
            if radius == 0:
                path = OUT / "features" / encoder_name / "background_crop.npz"
                stored = previous_report["background_crop"][encoder_name]
                retrieval = stored["retrieval"]
                null = stored["permutation"]
                framing = stored["framing_matched"]
                source = "reused_background_crop"
            else:
                path = OUT / "features" / encoder_name / f"background_dilate{radius}.npz"
                source = "recomputed"
                retrieval = null = framing = None
            table = _load_features(path)
            items = []
            for meta in metas:
                features = {angle: {} for angle in RETRIEVAL_ANGLES}
                blanks = {}
                for angle in RETRIEVAL_ANGLES:
                    key = f"{meta['spin_id']}:{angle // DEGREE_STEP}"
                    if key in table:
                        features[angle]["dilated"] = np.asarray(table[key], dtype=np.float64)
                        blanks[angle] = bool(blank[radius][key])
                items.append(
                    {
                        "spin_id": meta["spin_id"],
                        "product_type": meta["product_type"],
                        "geometry": {int(angle): value for angle, value in meta["geometry"].items()},
                        "features": features,
                        "blank": blanks,
                    }
                )
            split = _nonwhite_query_rank1(items, "dilated")
            if radius > 0:
                retrieval = within_type_retrieval(items, "dilated")["overall"]
                null = permutation_null(items, "dilated")
                framing = framing_matched_rank1(items, "dilated", scale)
            if split["protocol_rank1_check"] is not None and abs(split["protocol_rank1_check"] - retrieval["rank1"]) > 1e-9:
                raise RuntimeError(f"{encoder_name} radius {radius} rank-1 changed between scorers")
            scored[encoder_name][str(radius)] = {
                "source": source,
                "retrieval": {key: retrieval[key] for key in ("rank1", "mAP", "recall_at_1", "n_products")},
                "permutation": {key: null[key] for key in ("observed_rank1", "null_p95", "flagged", "draws") if key in null},
                "framing_matched_rank1": framing["rank1"],
                "blank_queries": split["blank_queries"],
                "nonblank_queries": split["nonblank_queries"],
                "nonblank_rank1": split["nonblank_rank1"],
            }
            print(
                f"dilate {encoder_name} r{radius} rank1 {retrieval['rank1']} nonblank {split['nonblank_rank1']}",
                flush=True,
            )
    reused = {}
    for encoder_name, report in previous_report["reused_baseline"].items():
        reused[encoder_name] = {
            "fixed_rank1": report["fixed_rank1"],
            "object_rank1": report["object_rank1"],
            "box_framing_rank1": report["box_framing_rank1"],
            "aspect_and_box_geometry_rank1": report["aspect_and_box_geometry_rank1"],
        }
    payload = {
        "dilation": "Square kernel with side 2r+1. A pixel within Chebyshev distance r of the foreground mask is removed.",
        "same_views_as_background_crop": True,
        "validity": validity,
        "scores": scored,
        "reused_controls": reused,
        "examples": [f"{spin_id}_{degree_of(azimuth):03d}.png" for spin_id, azimuth in examples],
        "blank_inputs_are_uninformative": True,
        "test_split_used": False,
        "trained": False,
        "full_baseline_rerun": False,
    }
    destination = OUT / "background_dilation.json"
    destination.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    csv_path = OUT / "background_dilation.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "dilation_px",
                "within_type_rank1",
                "within_type_mAP",
                "null_p95",
                "framing_matched_rank1",
                "fully_white_views",
                "nonwhite_median",
                "nonblank_queries",
                "nonblank_rank1",
                "hole_share",
                "far_outside_bbox_share",
                "source",
            ]
        )
        for encoder_name, rows in scored.items():
            for radius, row in rows.items():
                pixel = validity[radius]
                writer.writerow(
                    [
                        encoder_name,
                        radius,
                        row["retrieval"]["rank1"],
                        row["retrieval"]["mAP"],
                        row["permutation"].get("null_p95"),
                        row["framing_matched_rank1"],
                        pixel["fully_white"],
                        pixel["nonwhite_fraction"]["median"],
                        row["nonblank_queries"],
                        row["nonblank_rank1"],
                        pixel["enclosed_holes"],
                        pixel["far_outside_bbox"],
                        row["source"],
                    ]
                )
    print(f"wrote {destination}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("prepare-abo", "encode-abo", "prepare-core50", "encode-core50", "score", "diagnose-background", "diagnose-dilation"),
        required=True,
    )
    parser.add_argument("--encoder", choices=ENCODER_NAMES)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--core50-zip", type=Path, default=Path("/tmp/core50_128x128.zip"))
    args = parser.parse_args()
    if args.stage == "prepare-abo":
        prepare_abo(args.limit)
    elif args.stage == "encode-abo":
        if not args.encoder:
            raise SystemExit("--encoder is required")
        encode_abo(args.encoder, args.device, args.batch_size)
    elif args.stage == "prepare-core50":
        extract_core50(args.core50_zip)
        count = prepare_core50_images(dataset_root("core50"))
        print(f"core50 equal frames {count}", flush=True)
    elif args.stage == "encode-core50":
        if not args.encoder:
            raise SystemExit("--encoder is required")
        encode_core50(args.encoder, args.device, args.batch_size)
    elif args.stage == "diagnose-background":
        diagnose_background({"dinov2_vitb14": "cuda:0", "supervised_vitb16": "cuda:1"}, args.batch_size)
    elif args.stage == "diagnose-dilation":
        diagnose_dilation({"dinov2_vitb14": "cuda:0", "supervised_vitb16": "cuda:1"}, args.batch_size)
    else:
        abo = score_abo()
        core50 = score_core50()
        write_json(OUT / "comparison.json", {"abo_validation": abo, "core50_development": core50, "test_split_used": False, "trained": False})
        write_tables(abo, core50)
        print(f"wrote {OUT / 'comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
