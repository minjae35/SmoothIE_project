"""Build the locked 64-family SH references and score them once.

Camera, color centers, and the family list stay as locked before any score.
Even/odd reproducibility is computed before Frozen or Proposed inference.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import encode_list, load_model, motion_windows, paired_interval  # noqa: E402
from check_sh64_math import basis_index, evaluate_basis, rotate_coefficients  # noqa: E402
from distill_target_features import score_candidate  # noqa: E402
from eval_fourier_proposed import family_scores  # noqa: E402
from pilot_second_order import (  # noqa: E402
    column,
    ratio_upper,
    structure_report,
    window_vector,
)
from sh64_render import (  # noqa: E402
    AMBIENT,
    AZIMUTH0_DEG,
    DIFFUSE,
    ELEVATION_DEG,
    FOV_Y_DEG,
    IMAGE_SIZE,
    LIGHT,
    SPHERE_DEG,
    load_mesh,
    render_view,
)
from smoothie.data.abo import NEAR_STATIC, ROI_AZIMUTHS, appearance_change, change_bin  # noqa: E402
from smoothie.metrics.retrieval import retrieval_scores_tie_aware  # noqa: E402
from smoothie.models.frozen import FrozenEncoder  # noqa: E402
from smoothie.metrics.trajectory import log_speed_jerk, window_scores  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "sh64_fit64"
MESH_ROOT = Path("/workspace/datasets/ABO/3dmodels/original")
COHORT = OUT / "cohort.json"
REFERENCES = OUT / "references"
EDGES = ROOT / "outputs" / "abo_prep" / "train_tertiles.json"


def color_centers() -> np.ndarray:
    centers = [np.full(3, value) for value in (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)]
    for hue in range(0, 360, 45):
        prime = hue / 60.0
        remainder = 1.0 - abs(prime % 2.0 - 1.0)
        sector = int(prime) % 6
        red, green, blue = [
            (1.0, remainder, 0.0),
            (remainder, 1.0, 0.0),
            (0.0, 1.0, remainder),
            (0.0, remainder, 1.0),
            (remainder, 0.0, 1.0),
            (1.0, 0.0, remainder),
        ][sector]
        centers.append(np.array([red, green, blue], dtype=np.float64))
    return np.stack(centers)


CENTERS = color_centers()


def downsample(view: dict) -> tuple[np.ndarray, np.ndarray]:
    rgb = Image.fromarray((np.clip(view["rgb"], 0, 1) * 255).astype(np.uint8)).resize((224, 224), Image.Resampling.BICUBIC)
    mask = Image.fromarray(view["mask"].astype(np.uint8) * 255).resize((224, 224), Image.Resampling.BOX)
    return np.asarray(rgb, dtype=np.uint8), np.asarray(mask) > 127


def ingest(store: dict[int, np.ndarray], gltf: np.ndarray, albedo: np.ndarray, radius: float) -> None:
    if len(gltf) == 0:
        return
    spherical = np.stack([gltf[:, 0], gltf[:, 2], gltf[:, 1]], axis=1)
    quantized = np.floor((spherical + radius) / (radius / 128.0)).astype(np.int64)
    quantized = np.clip(quantized, 0, 255)
    key = (quantized[:, 0] << 16) | (quantized[:, 1] << 8) | quantized[:, 2]
    order = np.argsort(key, kind="mergesort")
    key = key[order]
    color = albedo[order]
    start = 0
    while start < len(key):
        stop = start + 1
        while stop < len(key) and key[stop] == key[start]:
            stop += 1
        packed = key[start]
        store[packed] = store.get(packed, np.zeros(4, dtype=np.float64)) + np.array(
            [color[start:stop, 0].sum(), color[start:stop, 1].sum(), color[start:stop, 2].sum(), stop - start]
        )
        start = stop


def coefficients(store: dict[int, np.ndarray], radius: float) -> dict:
    if not store:
        return {"vector": None, "voxels": 0, "used": 0}
    keys = np.fromiter(store.keys(), dtype=np.int64)
    raw = np.stack([store[int(key)] for key in keys])
    mean = raw[:, :3] / raw[:, 3:4]
    quantized = np.stack([(keys >> 16) & 255, (keys >> 8) & 255, keys & 255], axis=1).astype(np.float64)
    center = (quantized + 0.5) * (radius / 128.0) - radius
    norm = np.linalg.norm(center, axis=1) / radius
    keep = (norm > 1e-8) & (norm <= 1.0 + 1e-4)
    center = center[keep]
    mean = np.clip(mean[keep], 0.0, 1.0)
    norm = np.clip(norm[keep], 0.0, 1.0)
    if len(center) == 0:
        return {"vector": None, "voxels": len(store), "used": 0}
    bins = np.digitize(norm, [0.25, 0.5, 0.75, 1.0], right=True)
    distance = ((mean[:, None, :] - CENTERS[None, :, :]) ** 2).sum(axis=2)
    colors = distance.argmin(axis=1)
    theta = np.arccos(np.clip(center[:, 2] / np.linalg.norm(center, axis=1), -1.0, 1.0))
    phi = np.arctan2(center[:, 1], center[:, 0]) % (2.0 * np.pi)
    basis = evaluate_basis(theta, phi)
    accumulator = np.zeros((4, 12, 16), dtype=np.float64)
    np.add.at(accumulator, (bins, colors), basis)
    vector = accumulator.reshape(-1) / len(center)
    scale = np.linalg.norm(vector)
    if scale <= 0:
        return {"vector": None, "voxels": len(store), "used": int(len(center))}
    return {"vector": vector / scale, "voxels": len(store), "used": int(len(center)), "scale": float(scale)}


def orbit_of(vector: np.ndarray) -> np.ndarray:
    rows = []
    for step in range(72):
        rotated = rotate_coefficients(vector, np.deg2rad(5.0 * step))
        rows.append(rotated / np.linalg.norm(rotated))
    return np.stack(rows).astype(np.float32)


def render_family(row: dict, device: torch.device) -> dict:
    mesh = load_mesh(MESH_ROOT / row["path"])
    rgb = np.empty((72, 224, 224, 3), dtype=np.uint8)
    mask = np.empty((72, 224, 224), dtype=bool)
    pools = [dict(), dict(), dict()]
    coverage = []
    started = time.time()
    for camera in range(72):
        view = render_view(mesh, AZIMUTH0_DEG + 5.0 * camera, device)
        rgb[camera], mask[camera] = downsample(view)
        hit = view["mask"]
        gltf = view["position"][hit]
        albedo = view["albedo"][hit]
        ingest(pools[0], gltf, albedo, mesh["radius"])
        ingest(pools[1 + (camera % 2)], gltf, albedo, mesh["radius"])
        coverage.append(view["coverage"])
    radius = float(mesh["radius"])
    built = [coefficients(pool, radius) for pool in pools]
    elapsed = time.time() - started
    del mesh
    return {
        "rgb": rgb,
        "mask": mask,
        "full": built[0],
        "even": built[1],
        "odd": built[2],
        "seconds": elapsed,
        "coverage_mean": float(np.mean(coverage)),
        "radius": radius,
    }


def pair_table(rgb: np.ndarray, mask: np.ndarray) -> dict:
    pairs = {}
    for azimuth in range(72):
        other = (azimuth + 1) % 72
        measured = appearance_change(rgb[azimuth], mask[azimuth], rgb[other], mask[other])
        if measured["valid"] and measured["change"] is not None:
            pairs[(azimuth, other)] = {"change": float(measured["change"])}
    return pairs


def bootstrap_mean(values: np.ndarray) -> dict:
    draw = np.random.default_rng(0).integers(0, len(values), size=(10000, len(values)))
    means = values[draw].mean(axis=1)
    return {
        "n": int(len(values)),
        "point": float(values.mean()),
        "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
    }


def frequency_weights(vector: np.ndarray) -> dict:
    names = basis_index()
    energy = np.zeros(4, dtype=np.float64)
    for block in range(48):
        chunk = vector[block * 16 : (block + 1) * 16]
        for index, (_degree, order) in enumerate(names):
            energy[abs(order)] += chunk[index] ** 2
    total = float(energy.sum())
    return {f"w{order}": float(energy[order] / total) for order in range(4)}


def query_cameras() -> list[int]:
    chosen = []
    for camera in range(72):
        if camera % 2 == 0:
            continue
        if min(camera, 72 - camera) * 5 >= 90:
            chosen.append(camera)
    return chosen


def build_references(cohort: dict, device: torch.device) -> list[dict]:
    REFERENCES.mkdir(parents=True, exist_ok=True)
    built = []
    for row in cohort["families"]:
        destination = REFERENCES / f"{row['cohort_index']:02d}.npz"
        meta_path = REFERENCES / f"{row['cohort_index']:02d}.json"
        if destination.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            built.append(meta)
            print(f"reuse {row['cohort_index']:02d} {row['family']}", flush=True)
            continue
        rendered = render_family(row, device)
        radius = rendered["radius"]
        if any(item["vector"] is None for item in (rendered["full"], rendered["even"], rendered["odd"])):
            meta = {"family": row["family"], "spin_id": row["spin_id"], "failed": True, "seconds": rendered["seconds"]}
            meta_path.write_text(json.dumps(meta, indent=2) + "\n")
            built.append(meta)
            print(f"failed {row['family']}", flush=True)
            continue
        orbit = orbit_of(rendered["full"]["vector"])
        np.savez_compressed(
            destination,
            rgb=rendered["rgb"],
            mask=rendered["mask"],
            full=rendered["full"]["vector"].astype(np.float32),
            even=rendered["even"]["vector"].astype(np.float32),
            odd=rendered["odd"]["vector"].astype(np.float32),
            orbit=orbit,
        )
        meta = {
            "family": row["family"],
            "category": row["category"],
            "spin_id": row["spin_id"],
            "model_id": row["model_id"],
            "cohort_index": row["cohort_index"],
            "retrieval_defined": row["retrieval_defined"],
            "same_category_distractors": row["same_category_distractors"],
            "radius": radius,
            "seconds": rendered["seconds"],
            "coverage_mean": rendered["coverage_mean"],
            "voxels": {name: rendered[name]["used"] for name in ("full", "even", "odd")},
            "failed": False,
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        built.append(meta)
        print(
            f"built {row['cohort_index']:02d} voxels {meta['voxels']['full']} coverage {meta['coverage_mean']:.3f} sec {meta['seconds']:.1f} {row['family']}",
            flush=True,
        )
        torch.cuda.empty_cache()
    return built


def reproducibility(cohort: dict) -> dict:
    deltas = []
    rows = []
    for row in cohort["families"]:
        path = REFERENCES / f"{row['cohort_index']:02d}.npz"
        if not path.exists():
            continue
        data = np.load(path)
        even = data["even"].astype(np.float64)
        odd = data["odd"].astype(np.float64)
        full = data["full"].astype(np.float64)
        repro = float(np.linalg.norm(even / np.linalg.norm(even) - odd / np.linalg.norm(odd)))
        rotated = rotate_coefficients(full, np.deg2rad(5.0))
        chord = float(np.linalg.norm(full - rotated / np.linalg.norm(rotated)))
        delta = repro - chord
        deltas.append(delta)
        rows.append({"family": row["family"], "repro_l2": repro, "chord_l2": chord, "delta": delta, **frequency_weights(full)})
    summary = bootstrap_mean(np.asarray(deltas, dtype=np.float64)) if len(deltas) >= 2 else None
    passed = bool(summary is not None and summary["ci95"][1] < 0.0 and len(deltas) == 64)
    return {"families": rows, "summary": summary, "passed": passed}


def score_geometry(cohort: dict, low: float, high: float, device: torch.device) -> dict:
    rows = []
    spins = []
    orbits = []
    images = []
    pairs = {}
    for row in cohort["families"]:
        data = np.load(REFERENCES / f"{row['cohort_index']:02d}.npz")
        rows.append({"family": row["family"], "spin_id": row["spin_id"]})
        spins.append(row["spin_id"])
        orbits.append(data["orbit"])
        images.append(data["rgb"])
        pairs[row["spin_id"]] = pair_table(data["rgb"], data["mask"])
    candidate = np.stack(orbits)
    windows = []
    for row in rows:
        windows.extend(motion_windows(row, pairs[row["spin_id"]], low, high))
    print(f"windows {len(windows)}", flush=True)
    represented = {window["family"] for window in windows}
    if len(windows) == 0:
        return {"coverage": False, "windows_locked": 0, "families_with_windows": [], "base": None}
    print(f"families_with_windows {len(represented)}", flush=True)
    frozen_encoder = FrozenEncoder("dinov2_vitb14", "cuda")
    proposed_model = load_model(device, proposed=True)
    frozen_table = {}
    proposed_table = {}

    for row, frames in zip(rows, images):
        tensor = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)
        frozen_vectors = torch.nn.functional.normalize(frozen_encoder.encode(tensor), dim=-1).numpy()
        proposed_vectors = encode_list(proposed_model, device, [frames[camera] for camera in range(72)])
        for camera in range(72):
            frozen_table[(row["spin_id"], camera)] = frozen_vectors[camera].astype(np.float32)
            proposed_table[(row["spin_id"], camera)] = proposed_vectors[camera].astype(np.float32)
        print(f"encoded {row['family']}", flush=True)
    base = score_candidate(proposed_table, candidate, frozen_table, rows, pairs, low, high, windows, spins)
    target_table = {(spin, camera): candidate[index, camera] for index, spin in enumerate(spins) for camera in range(72)}
    frozen_structure = structure_report(frozen_table, rows, pairs, low, high)
    target_structure = structure_report(target_table, rows, pairs, low, high)
    frozen_d5 = float(np.mean(list(column(frozen_structure["distances"], "d5").values())))
    target_d5 = float(np.mean(list(column(target_structure["distances"], "d5").values())))
    coarse = defaultdict(lambda: {"target": [], "proposed": []})
    common = 0
    for window in windows:
        target_score = window_scores(window_vector(target_table, window))
        proposed_score = window_scores(window_vector(proposed_table, window))
        frozen_score = window_scores(window_vector(frozen_table, window))
        jerk = log_speed_jerk(window_vector(target_table, window))
        if None in (target_score, proposed_score, frozen_score, jerk):
            continue
        common += 1
        coarse[window["family"]]["target"].append(target_score["alpha_coarse"])
        coarse[window["family"]]["proposed"].append(proposed_score["alpha_coarse"])
    family_target = {family: float(np.mean(values["target"])) for family, values in coarse.items() if values["target"]}
    family_proposed = {family: float(np.mean(values["proposed"])) for family, values in coarse.items() if values["proposed"]}
    turning = {
        "families": len(family_target),
        "target_mean": float(np.mean(list(family_target.values()))),
        "proposed_mean": float(np.mean(list(family_proposed.values()))),
        "target_p90": float(np.quantile(list(family_target.values()), 0.9)),
        "proposed_p90": float(np.quantile(list(family_proposed.values()), 0.9)),
    }
    turning["passed"] = bool(
        turning["target_mean"] <= turning["proposed_mean"] + 2.0 and turning["target_p90"] <= turning["proposed_p90"] + 2.0
    )
    d5_versus_frozen = {
        "target": target_d5,
        "frozen": frozen_d5,
        "ratio": target_d5 / frozen_d5,
        "passed": bool(target_d5 <= 0.95 * frozen_d5),
    }
    return {
        "base": base,
        "families_with_windows": len(represented),
        "windows_common": common,
        "turning": turning,
        "d5_versus_frozen": d5_versus_frozen,
        "pairs": {spin: {f"{left}-{right}": value["change"] for (left, right), value in table.items()} for spin, table in pairs.items()},
        "frozen_table": frozen_table,
        "proposed_table": proposed_table,
        "images": images,
        "rows": rows,
    }


def retrieval(cohort: dict, geometry: dict) -> dict:
    cameras = query_cameras()
    by_category = defaultdict(list)
    for row in cohort["families"]:
        if row["retrieval_defined"]:
            by_category[row["category"]].append(row)
    scores = {name: {} for name in ("target", "proposed", "frozen")}
    for category, members in by_category.items():
        data = {row["family"]: np.load(REFERENCES / f"{row['cohort_index']:02d}.npz") for row in members}
        gallery_ids = [row["family"] for row in members]
        galleries = {
            "target": np.stack([
                rotate_coefficients(data[row["family"]]["even"].astype(np.float64), 0.0) for row in members
            ]),
            "proposed": np.stack([geometry["proposed_table"][(row["spin_id"], 0)] for row in members]),
            "frozen": np.stack([geometry["frozen_table"][(row["spin_id"], 0)] for row in members]),
        }
        for name in galleries:
            galleries[name] = galleries[name] / np.linalg.norm(galleries[name], axis=1, keepdims=True)
        for row in members:
            per_camera = {name: [] for name in galleries}
            for camera in cameras:
                angle = np.deg2rad(5.0 * camera)
                queries = {
                    "target": rotate_coefficients(data[row["family"]]["odd"].astype(np.float64), angle),
                    "proposed": geometry["proposed_table"][(row["spin_id"], camera)],
                    "frozen": geometry["frozen_table"][(row["spin_id"], camera)],
                }
                for name, query in queries.items():
                    query = np.asarray(query, dtype=np.float64)
                    query = query / np.linalg.norm(query)
                    result = retrieval_scores_tie_aware(query[None, :], [row["family"]], galleries[name], gallery_ids)
                    per_camera[name].append(result)
            for name in galleries:
                scores[name][row["family"]] = {
                    "mAP": float(np.mean([item["mAP"] for item in per_camera[name]])),
                    "recall_at_1": float(np.mean([item["recall_at_1"] for item in per_camera[name]])),
                }
    contrast = {}
    for metric in ("mAP", "recall_at_1"):
        contrast[metric] = paired_interval(
            {family: value[metric] for family, value in scores["proposed"].items()},
            {family: value[metric] for family, value in scores["target"].items()},
        )
    means = {
        name: {metric: float(np.mean([row[metric] for row in values.values()])) for metric in ("mAP", "recall_at_1")}
        for name, values in scores.items()
    }
    passed = bool(
        contrast["mAP"]["lower95_one_sided"] > -0.002
        and contrast["recall_at_1"]["lower95_one_sided"] > -0.005
        and means["target"]["recall_at_1"] >= means["frozen"]["recall_at_1"] - 0.03
    )
    return {"queries": cameras, "means": means, "contrast": contrast, "passed": passed, "families": scores}


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def main() -> None:
    cohort = json.loads(COHORT.read_text())
    if len(cohort["families"]) != 64:
        raise SystemExit("cohort is not the locked 64")
    edges = json.loads(EDGES.read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    lock = {
        "elevation_deg": ELEVATION_DEG,
        "azimuth_deg": "2.5+5k",
        "fov_y_deg": FOV_Y_DEG,
        "sphere_half_angle_deg": SPHERE_DEG,
        "image_size": IMAGE_SIZE,
        "encoder_size": 224,
        "ambient": AMBIENT,
        "diffuse": DIFFUSE,
        "light_gltf": LIGHT.tolist(),
        "polar_axis": "gltf +Y stored as SH +Z via (x, z, y)",
        "crack_fill": "unhit pixel with at least five hit neighbors",
        "small_max": low,
        "moderate_max": high,
        "near_static": NEAR_STATIC,
        "color_centers": CENTERS.tolist(),
    }
    (OUT / "camera_lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    device = torch.device("cuda")
    started = time.time()
    metas = build_references(cohort, device)
    render_seconds = time.time() - started
    failed = [row for row in metas if row.get("failed")]
    repro = reproducibility(cohort)
    (OUT / "reproducibility.json").write_text(json.dumps(jsonable(repro), indent=2) + "\n")
    print("repro", json.dumps(jsonable(repro["summary"])), "passed", repro["passed"], flush=True)
    report = {
        "render_seconds": render_seconds,
        "mesh_bytes": 1896130380,
        "families_failed": [row["family"] for row in failed],
        "reproducibility_passed": repro["passed"],
        "encoder_ran": False,
    }
    if failed or not repro["passed"]:
        report["decision"] = "no-go" if repro["summary"] is not None and not failed else "undetermined"
        if repro["summary"] is not None and not repro["passed"] and not failed:
            report["decision"] = "no-go"
        elif failed or repro["summary"] is None:
            report["decision"] = "undetermined"
        (OUT / "report.json").write_text(json.dumps(jsonable(report), indent=2) + "\n")
        print(json.dumps(jsonable(report), indent=2), flush=True)
        return
    geometry = score_geometry(cohort, low, high, device)
    if geometry.get("base") is None:
        report["decision"] = "undetermined"
        report["geometry_coverage"] = False
        report["windows_locked"] = geometry.get("windows_locked")
        report["families_with_windows"] = len(geometry.get("families_with_windows") or [])
        (OUT / "report.json").write_text(json.dumps(jsonable(report), indent=2) + "\n")
        print(json.dumps(jsonable(report), indent=2), flush=True)
        return
    kept = {key: value for key, value in geometry.items() if key not in ("frozen_table", "proposed_table", "images", "pairs")}
    coverage = bool(geometry["base"]["windows_scored"] == geometry["base"]["windows_locked"] and geometry["base"]["windows_locked"] > 0)
    bars = bool(
        coverage
        and geometry["base"]["passed"]
        and geometry["d5_versus_frozen"]["passed"]
        and geometry["turning"]["passed"]
    )
    report["encoder_ran"] = True
    report["geometry_coverage"] = coverage
    report["geometry_bars_passed"] = bars
    (OUT / "geometry.json").write_text(json.dumps(jsonable(kept), indent=2) + "\n")
    if not coverage:
        report["decision"] = "undetermined"
        report["retrieval_ran"] = False
    elif not bars:
        report["decision"] = "no-go"
        report["retrieval_ran"] = False
    else:
        found = retrieval(cohort, geometry)
        report["retrieval_ran"] = True
        report["retrieval_passed"] = found["passed"]
        (OUT / "retrieval.json").write_text(json.dumps(jsonable(found), indent=2) + "\n")
        report["decision"] = "necessary_condition_passed" if found["passed"] else "no-go"
    (OUT / "report.json").write_text(json.dumps(jsonable(report), indent=2) + "\n")
    print(json.dumps(jsonable(report), indent=2), flush=True)


if __name__ == "__main__":
    main()
