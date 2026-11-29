"""Frozen, high-resolution, five-crop, and stride-7 overlapping DINOv2.

No training. The patch kernel stays the pretrained 14x14 projection.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_core50_trajectory import load_frame  # noqa: E402
from cache_anchor_motion import choose_families, family_rows, load_pair_table, retrieval_by_object, sha256  # noqa: E402
from eval_fourier_proposed import family_scores  # noqa: E402
from eval_instance_aware_multiview import product_types, unit_mean  # noqa: E402
from eval_predictability import identify, predict  # noqa: E402
from pilot_second_order import collect_windows, structure_report  # noqa: E402
from pilot_whole_partial import frame_path, official_crop  # noqa: E402
from readout_data import list_sequences  # noqa: E402
from smoothie.data.abo import ROI_AZIMUTHS  # noqa: E402
from smoothie.data.core50 import assert_development, development_protocol  # noqa: E402
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402
from train_instance_aware import motion_thresholds  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "overlapping_patch"
PROTOCOL = OUT / "protocol.json"
OLD = ROOT / "outputs" / "smoothie_analysis" / "instance_aware"
CROP_OFFSETS = ((0, 0), (32, 0), (0, 32), (32, 32), (16, 16))
ARMS = ("frozen", "highres", "five_crop", "overlap")
LOWER = ("d5", "p95", "fixed_e", "jerk")


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_backbone(device: torch.device):
    model = torch.hub.load(
        "/root/.cache/torch/hub/facebookresearch_dinov2_main",
        "dinov2_vitb14",
        source="local",
        pretrained=True,
    ).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def center_positions(count: int, stride: int, size: int, device: torch.device) -> torch.Tensor:
    centers = 7 + stride * torch.arange(count, device=device)
    if int(centers[-1]) + 7 != size:
        raise RuntimeError(f"the patch grid does not cover {size}")
    return centers.float() / size


def positional_table(model, count: int, stride: int, size: int) -> torch.Tensor:
    pos = model.pos_embed.detach().float()
    if pos.shape[1] != 1 + 37 * 37:
        raise RuntimeError(f"expected the 518 training grid, found {tuple(pos.shape)}")
    grid = pos[:, 1:].reshape(1, 37, 37, -1).permute(0, 3, 1, 2)
    fraction = center_positions(count, stride, size, pos.device)
    ys, xs = torch.meshgrid(fraction, fraction, indexing="ij")
    coords = (torch.stack([xs, ys], -1) * 2 - 1).view(1, count, count, 2)
    sampled = F.grid_sample(grid, coords, mode="bicubic", align_corners=False, padding_mode="border")
    return torch.cat([pos[:, :1], sampled.flatten(2).transpose(1, 2)], dim=1)


def check_positions(model) -> None:
    pos = model.pos_embed.detach().float()
    grid = pos[:, 1:].reshape(1, 37, 37, -1).permute(0, 3, 1, 2)
    fraction = center_positions(37, 14, 518, pos.device)
    ys, xs = torch.meshgrid(fraction, fraction, indexing="ij")
    coords = (torch.stack([xs, ys], -1) * 2 - 1).view(1, 37, 37, 2)
    sampled = F.grid_sample(grid, coords, mode="bicubic", align_corners=False, padding_mode="border")
    error = float((sampled.permute(0, 2, 3, 1) - pos[:, 1:].reshape(1, 37, 37, -1)).abs().max())
    if error > 1e-4:
        raise RuntimeError(f"center sampling does not recover the training grid: {error}")
    overlap = positional_table(model, 31, 7, 224)
    highres = positional_table(model, 31, 14, 434)
    if overlap.shape[1] != 962 or highres.shape[1] != 962:
        raise RuntimeError("the dense arms do not have the same token count")


def cls_from_tokens(model, images: torch.Tensor, stride: int, table: torch.Tensor) -> torch.Tensor:
    tokens = F.conv2d(images, model.patch_embed.proj.weight, model.patch_embed.proj.bias, stride=stride)
    tokens = tokens.flatten(2).transpose(1, 2)
    sequence = torch.cat([model.cls_token.expand(images.shape[0], -1, -1), tokens], dim=1)
    sequence = sequence + table.to(dtype=sequence.dtype)
    for block in model.blocks:
        sequence = block(sequence)
    return model.norm(sequence)[:, 0]


def five_crops(image: np.ndarray) -> list[np.ndarray]:
    canvas = np.asarray(Image.fromarray(image, mode="RGB").resize((256, 256), Image.Resampling.BICUBIC), dtype=np.uint8)
    return [np.ascontiguousarray(canvas[top:top + 224, left:left + 224]) for left, top in CROP_OFFSETS]


def upsample(image: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(image, mode="RGB").resize((434, 434), Image.Resampling.BICUBIC), dtype=np.uint8)


def encode_arm(arm: str, images: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    model = load_backbone(device)
    check_positions(model)
    table = None
    if arm == "overlap":
        table = positional_table(model, 31, 7, 224)
    elif arm == "highres":
        table = positional_table(model, 31, 14, 434)
    rows = []
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for start in range(0, len(images), batch_size):
            chunk = images[start:start + batch_size]
            if arm == "five_crop":
                flat = np.stack([crop for image in chunk for crop in five_crops(image)])
                encoded = []
                for crop_start in range(0, len(flat), batch_size):
                    batch = torch.from_numpy(np.ascontiguousarray(flat[crop_start:crop_start + batch_size])).permute(0, 3, 1, 2)
                    encoded.append(model(normalize_uint8(batch, device)).float())
                packed = torch.cat(encoded, dim=0).reshape(len(chunk), 5, 768)
                rows.append(F.normalize(packed.mean(dim=1), dim=-1).cpu().numpy())
                continue
            source = chunk if arm != "highres" else np.stack([upsample(image) for image in chunk])
            batch = torch.from_numpy(np.ascontiguousarray(source)).permute(0, 3, 1, 2)
            prepared = normalize_uint8(batch, device)
            if arm == "frozen":
                raw = model(prepared)
            elif arm == "overlap":
                raw = cls_from_tokens(model, prepared, 7, table)
            else:
                raw = cls_from_tokens(model, prepared, 14, table)
            rows.append(F.normalize(raw.float(), dim=-1).cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.concatenate(rows, axis=0)


def viewpoint_error(rows: list[dict], bank: np.ndarray) -> tuple[float, int]:
    catalog = json.loads((ROOT / "outputs/smoothie_train/pair_catalog.json").read_text())
    present = {row["spin_id"]: {int(item) for item in row["passed"]} for row in catalog["spins"]}
    errors = []
    queries = 0
    for index, row in enumerate(rows):
        passed = present[row["spin_id"]]
        gallery = [azimuth for azimuth in range(0, 72, 6) if azimuth in passed]
        query = [
            azimuth for azimuth in range(0, 72, 2)
            if azimuth % 6 and azimuth in passed and (azimuth - azimuth % 6) in gallery and ((azimuth - azimuth % 6 + 6) % 72) in gallery
        ]
        if not gallery or not query:
            continue
        chosen = np.asarray(gallery)[(bank[index, query] @ bank[index, gallery].T).argmax(1)]
        delta = np.abs(chosen - np.asarray(query))
        errors.append(float(5.0 * np.minimum(delta, 72 - delta).mean()))
        queries += len(query)
    return float(np.mean(errors)), queries


def paired(reference: dict, candidate: dict, draw: np.ndarray) -> dict:
    keys = sorted(set(reference) & set(candidate))
    left = np.asarray([reference[key] for key in keys], dtype=np.float64)
    right = np.asarray([candidate[key] for key in keys], dtype=np.float64)
    delta = right[draw].mean(axis=1) - left[draw].mean(axis=1)
    return {
        "units": len(keys),
        "point": float(right.mean() - left.mean()),
        "ci95": [float(np.quantile(delta, 0.025)), float(np.quantile(delta, 0.975))],
    }


def geometry_images():
    names = choose_families()["internal_dev"]
    rows = family_rows(names)
    if len(rows) != 64:
        raise RuntimeError("internal-dev is not 64 families")
    pairs = load_pair_table({row["spin_id"] for row in rows})
    low, high = motion_thresholds()
    windows = collect_windows(rows, pairs, low, high)
    if len(windows) != 1199:
        raise RuntimeError(f"internal-dev windows changed: {len(windows)}")
    keys = [(row["spin_id"], azimuth) for row in rows for azimuth in range(72)]
    square = {row["spin_id"]: row["square"] for row in rows}

    def load_dev(key):
        spin, azimuth = key
        return official_crop(spin, azimuth, square[spin])

    with ThreadPoolExecutor(max_workers=16) as pool:
        images = np.stack(list(pool.map(load_dev, keys)))
    return names, rows, pairs, low, high, windows, keys, images


def core_images():
    assert_development(development_protocol())
    sequences = list_sequences()
    rows, paths = [], []
    for sequence in sequences:
        for path in sequence["paths"]:
            rows.append({
                "frame": f"s{sequence['session']}/{sequence['object_id']}/{path.stem}",
                "object_id": sequence["object_id"],
                "session": int(sequence["session"]),
                "category": int(sequence["category"]),
            })
            paths.append(path)
    with ThreadPoolExecutor(max_workers=16) as pool:
        images = np.stack(list(pool.map(load_frame, paths)))
    return rows, images


def multiview_images():
    from train_instance_aware import build_pool

    locked = json.loads((OLD / "multiview_lock.json").read_text())["eval"]
    pool = build_pool()
    types = product_types()
    catalog = json.loads((ROOT / "outputs/smoothie_train/pair_catalog.json").read_text())
    spatial = json.loads((ROOT / "outputs/smoothie_analysis/spatial_readout/split_manifest.json").read_text())
    square_of = {row["spin_id"]: row["square"] for row in catalog["spins"]}
    fit = set(pool["families"])
    spins_of = defaultdict(list)
    for row in catalog["spins"]:
        family = spatial["spin_family"].get(row["spin_id"])
        if family in fit:
            spins_of[family].append(row)
    fit_types, squares, fit_views = defaultdict(list), {}, defaultdict(list)
    for family, members in spins_of.items():
        found = sorted({types.get(row["spin_id"]) for row in members if types.get(row["spin_id"])})
        if len(found) != 1:
            continue
        fit_types[found[0]].append(family)
        for row in members:
            squares[row["spin_id"]] = row["square"]
            for azimuth in sorted(int(item) for item in row["passed"] if int(item) not in ROI_AZIMUTHS):
                if frame_path(row["spin_id"], azimuth).exists():
                    fit_views[family].append((row["spin_id"], azimuth))
    categories = sorted(fit_types)
    needed = {}
    for pairs in fit_views.values():
        for spin_id, azimuth in pairs:
            needed[(spin_id, azimuth)] = squares[spin_id]
    for row in locked:
        for azimuth in row["views"]:
            needed[(row["spin_id"], azimuth)] = square_of[row["spin_id"]]
    if len(needed) != 68850:
        raise RuntimeError(f"multiview views changed: {len(needed)}")

    def load_one(key):
        spin_id, azimuth = key
        return key, official_crop(spin_id, azimuth, needed[key])

    images = {}
    with ThreadPoolExecutor(max_workers=16) as pool_workers:
        for key, image in pool_workers.map(load_one, list(needed)):
            images[key] = image
    keys = list(images)
    stacked = np.stack([images[key] for key in keys])
    return locked, fit_types, fit_views, categories, keys, stacked


def hmdb_images():
    from eval_instance_aware_hmdb51 import grab
    from eval_task_vector import load_hmdb_rows

    lock = json.loads((OLD / "hmdb51_lock.json").read_text())
    order = load_hmdb_rows(lock)
    decoded = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for path_text, frames, _length in pool.map(grab, [row["path"] for row in order], chunksize=8):
            decoded[path_text] = frames
    frames = []
    for row in order:
        clip = decoded[row["path"]]
        if clip is None or len(clip) != 8:
            raise RuntimeError(f"locked clip unreadable: {row['filename']}")
        frames.extend(clip)
    return lock, order, np.stack(frames)


def save_split(arm: str, split: str, features: np.ndarray) -> None:
    path = OUT / f"{arm}_{split}.npy"
    np.save(path, features)
    print(json.dumps({"saved": path.name, "shape": list(features.shape)}), flush=True)


def encode_split(arm: str, split: str, device: torch.device) -> None:
    path = OUT / f"{arm}_{split}.npy"
    if path.exists():
        print(json.dumps({"skip": path.name}), flush=True)
        return
    batch = {"frozen": 64, "five_crop": 32, "overlap": 16, "highres": 8}[arm]
    started = time.perf_counter()
    if split == "geometry":
        _names, _rows, _pairs, _low, _high, _windows, _keys, images = geometry_images()
    elif split == "core50":
        _rows, images = core_images()
    elif split == "multiview":
        _locked, _types, _views, _categories, _keys, images = multiview_images()
    else:
        _lock, _order, images = hmdb_images()
    features = encode_arm(arm, images, device, batch)
    save_split(arm, split, features)
    print(json.dumps({"arm": arm, "split": split, "seconds": round(time.perf_counter() - started, 1)}), flush=True)


def score() -> dict:
    if sha256(PROTOCOL) != (OUT / "protocol.sha256").read_text().strip():
        raise RuntimeError("protocol changed after it was locked")
    names, rows, pairs, low, high, windows, keys, _images = geometry_images()
    banks = {arm: np.load(OUT / f"{arm}_geometry.npy") for arm in ARMS}
    proposed_path = ROOT / "outputs" / "smoothie_analysis" / "vjepa_b" / "features.npz"
    with np.load(proposed_path) as stored:
        lookup = {(str(spin), int(azimuth)): index for index, (spin, azimuth) in enumerate(zip(stored["spins"], stored["azimuths"]))}
        proposed = {key: np.asarray(stored["proposed_cls"][lookup[key]], dtype=np.float32) for key in keys}
    means, distances, trajectory = {}, {}, {}
    for arm, encoded in banks.items():
        table = {key: vector for key, vector in zip(keys, encoded)}
        structure = structure_report(table, rows, pairs, low, high)
        distances[arm] = {
            "d5": {family: row["d5"] for family, row in structure["distances"].items()},
            "p95": {family: row["p95"] for family, row in structure["distances"].items()},
            "d90": {family: row["d90"] for family, row in structure["distances"].items() if row["d90"] is not None},
        }
        scores = family_scores(proposed, table, windows, lambda _window: True)
        trajectory[arm] = {family: {"fixed_e": row["paired"], "jerk": row["jerk"]} for family, row in scores.items()}
        bank = encoded.reshape(64, 72, 768)
        detail = predict(bank)
        identity = float(identify(bank, detail["hat"]).mean())
        viewpoint, viewpoint_queries = viewpoint_error(rows, bank)
        collapse = collapse_stats(encoded.astype(np.float64))
        means[arm] = {
            "d5": float(np.mean(list(distances[arm]["d5"].values()))),
            "p95": float(np.mean(list(distances[arm]["p95"].values()))),
            "d90": float(np.mean(list(distances[arm]["d90"].values()))),
            "fixed_e": float(np.mean([row["fixed_e"] for row in trajectory[arm].values()])),
            "jerk": float(np.mean([row["jerk"] for row in trajectory[arm].values()])),
            "identity": identity,
            "viewpoint_mae": viewpoint,
            "viewpoint_queries": viewpoint_queries,
            "copy_error": float(detail["copy_error"].mean()),
            "extrap_error": float(detail["extrap_error"].mean()),
            "rank": collapse["normalized_effective_rank"],
            "variance": collapse["mean_variance"],
            "within": float(np.mean(list(structure["within_family_variance"].values()))),
        }
    core_rows, _core_images = core_images()
    core_scores = {}
    for arm in ARMS:
        encoded = np.load(OUT / f"{arm}_core50.npy")
        bank = {row["frame"]: vector for row, vector in zip(core_rows, encoded)}
        core_scores[arm] = retrieval_by_object(bank, core_rows)
    core_means = {
        arm: {metric: float(np.mean([row[metric] for row in table.values()])) for metric in ("mAP", "recall_at_1")}
        for arm, table in core_scores.items()
    }
    locked, fit_types, fit_views, categories, view_keys, _stacked = multiview_images()
    category = {}
    for arm in ARMS:
        encoded = np.load(OUT / f"{arm}_multiview.npy")
        found = dict(zip(view_keys, encoded))
        family_vectors = {}
        for family, pairs in fit_views.items():
            rows_here = [found[(spin_id, azimuth)] for spin_id, azimuth in pairs if (spin_id, azimuth) in found]
            if rows_here:
                family_vectors[family] = unit_mean(rows_here)
        prototypes = np.stack([
            unit_mean([family_vectors[family] for family in fit_types[name] if family in family_vectors])
            for name in categories
        ])
        labels = [row["product_type"] for row in locked]
        chosen = []
        for row in locked:
            views = np.stack([found[(row["spin_id"], azimuth)] for azimuth in row["views"]])
            chosen.append(categories[int(np.argmax((views @ prototypes.T).mean(axis=0)))])
        by_type = defaultdict(list)
        for choice, label in zip(chosen, labels):
            by_type[label].append(float(choice == label))
        category[arm] = {key: float(np.mean(value)) for key, value in by_type.items()}
    category_means = {arm: float(np.mean(list(table.values()))) for arm, table in category.items()}
    from sklearn.linear_model import LogisticRegression

    lock, order, _frames = hmdb_images()
    n_fit = len(lock["fit"])
    labels = np.asarray([row["class"] for row in order])
    video = {}
    for arm in ARMS:
        encoded = np.load(OUT / f"{arm}_hmdb.npy").reshape(len(order), 8, 768)
        matrix = np.concatenate([encoded[:, :4].mean(axis=1), encoded[:, 4:].mean(axis=1)], axis=1)
        classifier = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-4, fit_intercept=True, class_weight=None, random_state=0)
        classifier.fit(matrix[:n_fit], labels[:n_fit])
        predicted = classifier.predict(matrix[n_fit:])
        flags = predicted == labels[n_fit:]
        buckets = defaultdict(list)
        for flag, row in zip(flags, order[n_fit:]):
            buckets[row["class"]].append(float(flag))
        video[arm] = float(np.mean([np.mean(buckets[key]) for key in sorted(buckets)]))
    generator = np.random.default_rng(0)
    contrasts = {}
    for metric in LOWER:
        if metric in ("d5", "p95"):
            tables = {arm: distances[arm][metric] for arm in ARMS}
        else:
            tables = {arm: {family: row[metric] for family, row in trajectory[arm].items()} for arm in ARMS}
        shared = sorted(set.intersection(*(set(table) for table in tables.values())))
        draw = generator.integers(0, len(shared), size=(10000, len(shared)))
        contrasts[metric] = {
            "overlap_minus_frozen": paired(tables["frozen"], tables["overlap"], draw),
            "overlap_minus_highres": paired(tables["highres"], tables["overlap"], draw),
            "overlap_minus_five_crop": paired(tables["five_crop"], tables["overlap"], draw),
        }
    map_tables = {arm: {key: row["mAP"] for key, row in core_scores[arm].items()} for arm in ARMS}
    object_draw = np.random.default_rng(0).integers(0, len(map_tables["frozen"]), size=(10000, len(map_tables["frozen"])))
    contrasts["mAP"] = {
        "overlap_minus_frozen": paired(map_tables["frozen"], map_tables["overlap"], object_draw),
        "overlap_minus_highres": paired(map_tables["highres"], map_tables["overlap"], object_draw),
        "overlap_minus_five_crop": paired(map_tables["five_crop"], map_tables["overlap"], object_draw),
    }
    category_draw = np.random.default_rng(0).integers(0, len(category["frozen"]), size=(10000, len(category["frozen"])))
    contrasts["category"] = {
        "overlap_minus_frozen": paired(category["frozen"], category["overlap"], category_draw),
        "overlap_minus_highres": paired(category["highres"], category["overlap"], category_draw),
    }
    checks = {}
    for metric in LOWER:
        checks[f"{metric}_below_frozen"] = contrasts[metric]["overlap_minus_frozen"]["point"] < 0
        checks[f"{metric}_below_highres"] = contrasts[metric]["overlap_minus_highres"]["point"] < 0
    checks["category_within_1pp"] = contrasts["category"]["overlap_minus_frozen"]["point"] >= -0.01
    for name in ("frozen", "highres"):
        key = f"overlap_minus_{name}"
        checks[f"map_plus_0.005_versus_{name}"] = contrasts["mAP"][key]["point"] >= 0.005
        checks[f"map_ci_above_0_versus_{name}"] = contrasts["mAP"][key]["ci95"][0] > 0
    return {
        "passed": bool(all(checks.values())),
        "checks": checks,
        "geometry": means,
        "core50": core_means,
        "multiview": category_means,
        "hmdb": video,
        "contrasts": contrasts,
    }


def main() -> None:
    command = sys.argv[1]
    if command == "lock":
        digest = sha256(PROTOCOL)
        (OUT / "protocol.sha256").write_text(digest + "\n")
        print(digest, flush=True)
        return
    if command == "encode":
        arm, split, device_name = sys.argv[2], sys.argv[3], sys.argv[4]
        if sha256(PROTOCOL) != (OUT / "protocol.sha256").read_text().strip():
            raise RuntimeError("protocol changed after it was locked")
        encode_split(arm, split, torch.device(device_name))
        return
    if command == "score":
        result = score()
        write_json(OUT / "results.json", result)
        print(json.dumps({"passed": result["passed"], "checks": result["checks"], "geometry": result["geometry"], "core50": result["core50"], "multiview": result["multiview"], "hmdb": result["hmdb"]}, indent=2), flush=True)
        return
    raise RuntimeError(f"unknown command {command}")


if __name__ == "__main__":
    main()
