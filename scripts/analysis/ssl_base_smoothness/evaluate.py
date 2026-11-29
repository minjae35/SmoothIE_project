"""Locked readouts for the seed-0 InfoNCE x A+B comparison.

Metric definitions come from the existing internal-dev geometry, CORe50
development retrieval, multiview prototypes, and HMDB51 readout. This does
not update selection.json or the official winner.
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_core50_trajectory import load_frame  # noqa: E402
from cache_anchor_motion import choose_families, family_rows, load_pair_table, retrieval_by_object, sha256  # noqa: E402
from eval_fourier_proposed import family_scores  # noqa: E402
from eval_instance_aware_multiview import balanced, interval, product_types, unit_mean  # noqa: E402
from eval_predictability import identify, predict  # noqa: E402
from pilot_second_order import collect_windows, structure_report  # noqa: E402
from pilot_whole_partial import frame_path, official_crop  # noqa: E402
from readout_data import list_sequences  # noqa: E402
from smoothie.data.abo import ROI_AZIMUTHS  # noqa: E402
from smoothie.data.core50 import assert_development, development_protocol  # noqa: E402
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.models.lora_student import LoRAStudent  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402
from train_instance_aware import motion_thresholds  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "ssl_base_smoothness"
PROTOCOL = OUT / "protocol.json"
OLD = ROOT / "outputs" / "smoothie_analysis" / "instance_aware"
ROLES = ("frozen", "temporal_control", "temporal_smoothness", "image_control", "image_smoothness")
LOWER = ("d5", "p95", "fixed_e", "jerk")


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def assert_protocol() -> None:
    prepare = json.loads((OUT / "prepare.json").read_text())
    if sha256(PROTOCOL) != prepare["protocol_sha256"]:
        raise RuntimeError("protocol changed after it was locked")
    assert_development(development_protocol())


def load_role(role: str, device: torch.device) -> LoRAStudent:
    model = LoRAStudent(adapted_blocks=4, rank=4, alpha=4).to(device).eval()
    path = OUT / "init_lora.pt" if role == "frozen" else OUT / f"{role}.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_lora_state(state if role == "frozen" else state["lora"])
    return model


def encode_images(role: str, images: np.ndarray, device: torch.device) -> np.ndarray:
    model = load_role(role, device)
    rows = []
    with torch.no_grad():
        for start in range(0, len(images), 128):
            chunk = torch.from_numpy(np.ascontiguousarray(images[start : start + 128])).permute(0, 3, 1, 2).contiguous()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                raw = model.encode_cls(normalize_uint8(chunk, device))
            rows.append(torch.nn.functional.normalize(raw.float(), dim=-1).cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.concatenate(rows, axis=0)


def paired(reference: dict, candidate: dict, draw: np.ndarray) -> dict:
    keys = sorted(set(reference) & set(candidate))
    left = np.asarray([reference[key] for key in keys], dtype=np.float64)
    right = np.asarray([candidate[key] for key in keys], dtype=np.float64)
    delta = right[draw].mean(axis=1) - left[draw].mean(axis=1)
    return {
        "units": len(keys),
        "point": float(right.mean() - left.mean()),
        "reference": float(left.mean()),
        "candidate": float(right.mean()),
        "ci95": [float(np.quantile(delta, 0.025)), float(np.quantile(delta, 0.975))],
    }


def interaction(temporal_s, temporal_c, image_s, image_c, draw: np.ndarray) -> dict:
    keys = sorted(set(temporal_s) & set(temporal_c) & set(image_s) & set(image_c))
    delta = np.asarray([temporal_s[key] - temporal_c[key] - (image_s[key] - image_c[key]) for key in keys], dtype=np.float64)
    sampled = delta[draw].mean(axis=1)
    return {
        "units": len(keys),
        "point": float(delta.mean()),
        "temporal_effect": float(np.mean([temporal_s[key] - temporal_c[key] for key in keys])),
        "image_effect": float(np.mean([image_s[key] - image_c[key] for key in keys])),
        "ci95": [float(np.quantile(sampled, 0.025)), float(np.quantile(sampled, 0.975))],
    }


def geometry(device: torch.device) -> dict:
    names = choose_families()["internal_dev"]
    rows = family_rows(names)
    if len(rows) != 64:
        raise RuntimeError("internal-dev is not the locked 64 families")
    pairs = load_pair_table({row["spin_id"] for row in rows})
    low, high = motion_thresholds()
    windows = collect_windows(rows, pairs, low, high)
    if len(windows) != 1199:
        raise RuntimeError(f"internal-dev windows changed: {len(windows)}")
    keys = [(row["spin_id"], azimuth) for row in rows for azimuth in range(72)]

    def load_dev(key):
        spin, azimuth = key
        square = next(row["square"] for row in rows if row["spin_id"] == spin)
        return official_crop(spin, azimuth, square)

    print(json.dumps({"stage": "geometry_crops", "views": len(keys)}), flush=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        images = np.stack(list(pool.map(load_dev, keys)))
    print(json.dumps({"stage": "geometry_encode"}), flush=True)
    banks = {}
    for role in ROLES:
        print(json.dumps({"stage": "encode", "role": role}), flush=True)
        banks[role] = encode_images(role, images, device)
    tables = {}
    distances = {}
    trajectory = {}
    identity = {}
    collapse = {}
    for role, encoded in banks.items():
        table = {key: vector for key, vector in zip(keys, encoded)}
        tables[role] = table
        structure = structure_report(table, rows, pairs, low, high)
        distances[role] = {
            "d5": {family: row["d5"] for family, row in structure["distances"].items()},
            "p95": {family: row["p95"] for family, row in structure["distances"].items()},
            "d90": {family: row["d90"] for family, row in structure["distances"].items() if row["d90"] is not None},
            "within": structure["within_family_variance"],
        }
        bank = encoded.reshape(64, 72, 768)
        identified = identify(bank, predict(bank)["hat"]).mean(axis=1)
        identity[role] = {family: float(value) for family, value in zip(names, identified)}
        collapse[role] = collapse_stats(encoded.astype(np.float64))
    proposed_path = ROOT / "outputs" / "smoothie_analysis" / "vjepa_b" / "features.npz"
    with np.load(proposed_path) as stored:
        lookup = {(str(spin), int(azimuth)): index for index, (spin, azimuth) in enumerate(zip(stored["spins"], stored["azimuths"]))}
        missing = [key for key in keys if key not in lookup]
        if missing:
            raise RuntimeError(f"Proposed reference is missing {len(missing)} internal-dev views")
        proposed = {key: np.asarray(stored["proposed_cls"][lookup[key]], dtype=np.float32) for key in keys}
    for role in ROLES:
        scores = family_scores(proposed, tables[role], windows, lambda _window: True)
        trajectory[role] = {family: {"fixed_e": row["paired"], "jerk": row["jerk"]} for family, row in scores.items()}
    means = {}
    for role in ROLES:
        means[role] = {
            "d5": float(np.mean(list(distances[role]["d5"].values()))),
            "p95": float(np.mean(list(distances[role]["p95"].values()))),
            "d90": float(np.mean(list(distances[role]["d90"].values()))),
            "fixed_e": float(np.mean([row["fixed_e"] for row in trajectory[role].values()])),
            "jerk": float(np.mean([row["jerk"] for row in trajectory[role].values()])),
            "identity": float(np.mean(list(identity[role].values()))),
            "rank": collapse[role]["normalized_effective_rank"],
            "variance": collapse[role]["mean_variance"],
            "within": float(np.mean(list(distances[role]["within"].values()))),
        }
    return {"means": means, "distances": distances, "trajectory": trajectory, "identity": identity, "windows": len(windows)}


def core50(device: torch.device) -> dict:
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
    print(json.dumps({"stage": "core50_frames", "frames": len(paths)}), flush=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        images = list(pool.map(load_frame, paths))
    stacked = np.stack(images)
    scores = {}
    for role in ROLES:
        encoded = encode_images(role, stacked, device)
        bank = {row["frame"]: vector for row, vector in zip(rows, encoded)}
        scores[role] = retrieval_by_object(bank, rows)
    means = {
        role: {metric: float(np.mean([row[metric] for row in table.values()])) for metric in ("mAP", "recall_at_1")}
        for role, table in scores.items()
    }
    return {"means": means, "by_object": scores, "frames": len(rows), "objects": len(scores["frozen"])}


def multiview(device: torch.device) -> dict:
    from train_instance_aware import build_pool

    saved = json.loads((OLD / "multiview_exploratory.json").read_text())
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
    del images
    labels = [row["product_type"] for row in locked]
    flags = {}
    for role in ROLES:
        encoded_rows = encode_images(role, stacked, device)
        encoded = dict(zip(keys, encoded_rows))
        family_vectors = {}
        for family, pairs in fit_views.items():
            rows = [encoded[(spin_id, azimuth)] for spin_id, azimuth in pairs if (spin_id, azimuth) in encoded]
            if rows:
                family_vectors[family] = unit_mean(rows)
        prototypes = [unit_mean([family_vectors[family] for family in fit_types[category] if family in family_vectors]) for category in categories]
        matrix = np.stack(prototypes)
        chosen = []
        for row in locked:
            views = np.stack([encoded[(row["spin_id"], azimuth)] for azimuth in row["views"]])
            chosen.append(categories[int(np.argmax((views @ matrix.T).mean(axis=0)))])
        flags[role] = {row["family"]: float(choice == label) for row, choice, label in zip(locked, chosen, labels)}
        del encoded
        torch.cuda.empty_cache()
    del stacked
    saved_frozen = float(np.mean([pred == label for pred, label in zip(saved["predictions"]["frozen"], labels)]))
    by_category = {role: defaultdict(list) for role in ROLES}
    for row in locked:
        for role in ROLES:
            by_category[role][row["product_type"]].append(flags[role][row["family"]])
    means = {role: float(np.mean([np.mean(by_category[role][category]) for category in by_category[role]])) for role in ROLES}
    per_family = {role: flags[role] for role in ROLES}
    return {"means": means, "by_category": {role: {key: float(np.mean(value)) for key, value in rows.items()} for role, rows in by_category.items()}, "per_family": per_family, "saved_frozen_accuracy": saved_frozen}


def hmdb(device: torch.device) -> dict:
    from sklearn.linear_model import LogisticRegression

    from eval_instance_aware_hmdb51 import grab, group_curves
    from eval_task_vector import load_hmdb_rows

    lock = json.loads((OLD / "hmdb51_lock.json").read_text())
    order = load_hmdb_rows(lock)
    decoded = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for path_text, frames, _length in pool.map(grab, [row["path"] for row in order], chunksize=8):
            decoded[path_text] = frames
    images = {}
    for row_index, row in enumerate(order):
        frames = decoded[row["path"]]
        if frames is None:
            raise RuntimeError(f"locked clip unreadable: {row['filename']}")
        for frame_index, frame in enumerate(frames):
            images[(row_index, frame_index)] = frame
    del decoded
    keys = list(images)
    stacked = np.stack([images[key] for key in keys])
    del images
    index = {key: position for position, key in enumerate(keys)}
    n_fit = len(lock["fit"])
    labels = np.asarray([row["class"] for row in order])
    scores, per_class = {}, {}
    for role in ROLES:
        encoded_rows = encode_images(role, stacked, device)
        features = []
        for row_index in range(len(order)):
            bank = np.stack([encoded_rows[index[(row_index, frame_index)]] for frame_index in range(8)])
            features.append(np.concatenate([bank[:4].mean(axis=0), bank[4:].mean(axis=0)]))
        matrix = np.stack(features)
        classifier = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-4, fit_intercept=True, class_weight=None, random_state=0)
        classifier.fit(matrix[:n_fit], labels[:n_fit])
        predicted = classifier.predict(matrix[n_fit:])
        flags = (predicted == labels[n_fit:]).astype(np.float64)
        buckets = defaultdict(list)
        for flag, row in zip(flags, order[n_fit:]):
            buckets[row["class"]].append(float(flag))
        scores[role] = float(np.mean([np.mean(buckets[key]) for key in sorted(buckets)]))
        per_class[role] = {key: float(np.mean(value)) for key, value in buckets.items()}
        del encoded_rows
        torch.cuda.empty_cache()
    return {"means": scores, "per_class": per_class, "clips": len(order)}


def decide(geometry_payload: dict, core_payload: dict, view_payload: dict) -> dict:
    generator = np.random.default_rng(0)
    family_draw = generator.integers(0, 64, size=(10000, 64))
    object_keys = sorted(core_payload["by_object"]["frozen"])
    object_draw = generator.integers(0, len(object_keys), size=(10000, len(object_keys)))
    category_keys = sorted(view_payload["by_category"]["frozen"])
    category_draw = generator.integers(0, len(category_keys), size=(10000, len(category_keys)))
    contrasts = {}
    for metric in LOWER:
        source = geometry_payload["distances"] if metric in ("d5", "p95") else None
        if metric == "d5":
            tables = {role: geometry_payload["distances"][role]["d5"] for role in ROLES}
        elif metric == "p95":
            tables = {role: geometry_payload["distances"][role]["p95"] for role in ROLES}
        elif metric == "fixed_e":
            tables = {role: {family: row["fixed_e"] for family, row in geometry_payload["trajectory"][role].items()} for role in ROLES}
        else:
            tables = {role: {family: row["jerk"] for family, row in geometry_payload["trajectory"][role].items()} for role in ROLES}
        unit = min(len(tables["frozen"]), 64)
        draw = generator.integers(0, unit, size=(10000, unit)) if unit != 64 else family_draw
        # Rebuild the draw to the actual shared key count.
        shared = sorted(set.intersection(*(set(table) for table in tables.values())))
        draw = np.random.default_rng(0).integers(0, len(shared), size=(10000, len(shared)))
        contrasts[metric] = {
            "image_minus_frozen": paired(tables["frozen"], tables["image_smoothness"], draw),
            "image_minus_image_control": paired(tables["image_control"], tables["image_smoothness"], draw),
            "interaction": interaction(tables["temporal_smoothness"], tables["temporal_control"], tables["image_smoothness"], tables["image_control"], draw),
        }
    map_tables = {role: {key: row["mAP"] for key, row in core_payload["by_object"][role].items()} for role in ROLES}
    recall_tables = {role: {key: row["recall_at_1"] for key, row in core_payload["by_object"][role].items()} for role in ROLES}
    contrasts["mAP"] = {
        "image_minus_frozen": paired(map_tables["frozen"], map_tables["image_smoothness"], object_draw),
        "image_minus_image_control": paired(map_tables["image_control"], map_tables["image_smoothness"], object_draw),
        "interaction": interaction(map_tables["temporal_smoothness"], map_tables["temporal_control"], map_tables["image_smoothness"], map_tables["image_control"], object_draw),
    }
    contrasts["recall_at_1"] = {
        "image_minus_frozen": paired(recall_tables["frozen"], recall_tables["image_smoothness"], object_draw),
        "image_minus_image_control": paired(recall_tables["image_control"], recall_tables["image_smoothness"], object_draw),
        "interaction": interaction(recall_tables["temporal_smoothness"], recall_tables["temporal_control"], recall_tables["image_smoothness"], recall_tables["image_control"], object_draw),
    }
    category = {role: view_payload["by_category"][role] for role in ROLES}
    contrasts["category"] = {
        "image_minus_frozen": paired(category["frozen"], category["image_smoothness"], category_draw),
        "image_minus_image_control": paired(category["image_control"], category["image_smoothness"], category_draw),
        "interaction": interaction(category["temporal_smoothness"], category["temporal_control"], category["image_smoothness"], category["image_control"], category_draw),
    }
    checks = {}
    for metric in LOWER:
        checks[f"{metric}_below_frozen"] = contrasts[metric]["image_minus_frozen"]["point"] < 0
        checks[f"{metric}_below_image_control"] = contrasts[metric]["image_minus_image_control"]["point"] < 0
    checks["category_within_1pp"] = contrasts["category"]["image_minus_frozen"]["point"] >= -0.01
    for name in ("frozen", "image_control"):
        key = "image_minus_frozen" if name == "frozen" else "image_minus_image_control"
        checks[f"map_plus_0.005_versus_{name}"] = contrasts["mAP"][key]["point"] >= 0.005
        checks[f"map_ci_above_0_versus_{name}"] = contrasts["mAP"][key]["ci95"][0] > 0
    return {"contrasts": contrasts, "checks": checks, "passed": bool(all(checks.values()))}


def main() -> None:
    assert_protocol()
    for role in ROLES[1:]:
        if not (OUT / f"{role}.pt").exists():
            raise RuntimeError(f"missing checkpoint {role}")
    device = torch.device("cuda:0")
    started = time.perf_counter()
    clock = {}
    print(json.dumps({"stage": "geometry"}), flush=True)
    mark = time.perf_counter()
    geometry_payload = geometry(device)
    clock["geometry_seconds"] = time.perf_counter() - mark
    write_json(OUT / "geometry.json", {"means": geometry_payload["means"], "windows": geometry_payload["windows"]})
    print(json.dumps({"stage": "geometry_done", "seconds": clock["geometry_seconds"], "means": geometry_payload["means"]}), flush=True)
    print(json.dumps({"stage": "core50"}), flush=True)
    mark = time.perf_counter()
    core_payload = core50(device)
    clock["core50_seconds"] = time.perf_counter() - mark
    write_json(OUT / "core50.json", {"means": core_payload["means"], "frames": core_payload["frames"], "objects": core_payload["objects"]})
    print(json.dumps({"stage": "core50_done", "seconds": clock["core50_seconds"], "means": core_payload["means"]}), flush=True)
    print(json.dumps({"stage": "multiview"}), flush=True)
    mark = time.perf_counter()
    view_payload = multiview(device)
    clock["multiview_seconds"] = time.perf_counter() - mark
    write_json(OUT / "multiview.json", {"means": view_payload["means"], "saved_frozen_accuracy": view_payload["saved_frozen_accuracy"]})
    print(json.dumps({"stage": "multiview_done", "seconds": clock["multiview_seconds"], "means": view_payload["means"]}), flush=True)
    decision = decide(geometry_payload, core_payload, view_payload)
    print(json.dumps({"stage": "hmdb"}), flush=True)
    mark = time.perf_counter()
    video_payload = hmdb(device)
    clock["hmdb_seconds"] = time.perf_counter() - mark
    write_json(OUT / "hmdb.json", {"means": video_payload["means"]})
    clock["total_seconds"] = time.perf_counter() - started
    train = {}
    for role in ROLES[1:]:
        train[role] = json.loads((OUT / f"{role}_train.json").read_text())["seconds"]
    result = {
        "passed": decision["passed"],
        "checks": decision["checks"],
        "geometry": geometry_payload["means"],
        "core50": core_payload["means"],
        "multiview": view_payload["means"],
        "hmdb": video_payload["means"],
        "contrasts": decision["contrasts"],
        "train_seconds": train,
        "train_seconds_sum": float(sum(train.values())),
        "eval_seconds": clock,
    }
    write_json(OUT / "results.json", result)
    print(json.dumps({"passed": result["passed"], "checks": result["checks"], "train_seconds_sum": result["train_seconds_sum"], "eval_seconds": clock}, indent=2), flush=True)


if __name__ == "__main__":
    main()
