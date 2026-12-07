"""Fixed-energy SH feasibility on the saved 64-family renders.

Each degree block is normalized on its own, then given one energy share.
The same shares are used for every object. Photo features are not read.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import encode_list, load_model, motion_windows, paired_interval  # noqa: E402
from check_sh64_math import rotate_coefficients  # noqa: E402
from distill_target_features import score_candidate  # noqa: E402
from pilot_second_order import column, structure_report  # noqa: E402
from review_sh64_preservation import (  # noqa: E402
    DEGREE_INDEX,
    M0,
    semantic_matrix,
)
from smoothie.data.abo import appearance_change  # noqa: E402
from smoothie.metrics.retrieval import retrieval_scores_tie_aware  # noqa: E402
from smoothie.metrics.trajectory import log_speed_jerk, window_scores  # noqa: E402
from smoothie.models.frozen import FrozenEncoder  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "sh64_fit64"
CACHE = OUT / "render_feature_cache.npz"
EDGES = json.loads((ROOT / "outputs" / "abo_prep" / "train_tertiles.json").read_text())["edges"]
LOW = float(EDGES["small_max"])
HIGH = float(EDGES["moderate_max"])
FROZEN_D5_RECORD = 0.03759922242848026


def pair_table(rgb: np.ndarray, mask: np.ndarray) -> dict:
    pairs = {}
    for azimuth in range(72):
        other = (azimuth + 1) % 72
        measured = appearance_change(rgb[azimuth], mask[azimuth], rgb[other], mask[other])
        if measured["valid"] and measured["change"] is not None:
            pairs[(azimuth, other)] = {"change": float(measured["change"])}
    return pairs


def orbit_of(vector: np.ndarray) -> np.ndarray:
    rows = [rotate_coefficients(vector, np.deg2rad(5.0 * step)) for step in range(72)]
    stacked = np.stack(rows)
    stacked /= np.linalg.norm(stacked, axis=1, keepdims=True)
    return stacked


def load_references():
    cohort = json.loads((OUT / "cohort.json").read_text())
    rows = []
    coefficients = []
    even = []
    odd = []
    images = []
    masks = []
    for row in cohort["families"]:
        data = np.load(OUT / "references" / f"{row['cohort_index']:02d}.npz")
        if "rgb" not in data.files or data["rgb"].shape != (72, 224, 224, 3):
            raise RuntimeError(f"missing render RGB for {row['family']}")
        rows.append({
            "family": row["family"],
            "spin_id": row["spin_id"],
            "category": row["category"],
            "retrieval_defined": row["retrieval_defined"],
            "cohort_index": row["cohort_index"],
        })
        coefficients.append(data["full"].astype(np.float64))
        even.append(data["even"].astype(np.float64))
        odd.append(data["odd"].astype(np.float64))
        images.append(data["rgb"])
        masks.append(data["mask"])
    coefficients = np.stack(coefficients)
    coefficients /= np.linalg.norm(coefficients, axis=1, keepdims=True)
    even = np.stack(even)
    even /= np.linalg.norm(even, axis=1, keepdims=True)
    odd = np.stack(odd)
    odd /= np.linalg.norm(odd, axis=1, keepdims=True)
    return rows, coefficients, even, odd, images, masks


def degree_diagnostics(coefficients: np.ndarray) -> dict:
    energies = []
    roundtrip = []
    for vector in coefficients:
        per_degree = []
        drift = []
        for degree in range(4):
            piece = vector[DEGREE_INDEX[degree]]
            energy = float(np.dot(piece, piece))
            per_degree.append(energy)
            if energy == 0.0:
                drift.append(None)
                continue
            unit = piece / np.sqrt(energy)
            stored = piece.astype(np.float32).astype(np.float64)
            stored_norm = float(np.linalg.norm(stored))
            drift.append(float(np.linalg.norm(unit - stored / stored_norm)) if stored_norm > 0.0 else None)
        energies.append(per_degree)
        roundtrip.append(drift)
    energies = np.asarray(energies)
    report = []
    for degree in range(4):
        drifts = [item[degree] for item in roundtrip if item[degree] is not None]
        report.append({
            "degree": degree,
            "min_energy": float(energies[:, degree].min()),
            "median_energy": float(np.median(energies[:, degree])),
            "zero_families": int(np.sum(energies[:, degree] == 0.0)),
            "max_float32_unit_drift": None if not drifts else float(np.max(drifts)),
        })
    return {"degrees": report, "usable": [item["zero_families"] == 0 for item in report]}


def encode_renders(rows, images) -> tuple[np.ndarray, np.ndarray]:
    if CACHE.exists():
        archive = np.load(CACHE)
        cached = [str(item) for item in archive["spins"].tolist()]
        if cached == [row["spin_id"] for row in rows]:
            print("reuse render feature cache", flush=True)
            return archive["frozen"].astype(np.float64), archive["proposed"].astype(np.float64)
    device = torch.device("cuda")
    frozen_encoder = FrozenEncoder("dinov2_vitb14", "cuda")
    proposed_model = load_model(device, proposed=True)
    frozen = np.empty((len(rows), 72, 768), dtype=np.float32)
    proposed = np.empty((len(rows), 72, 768), dtype=np.float32)
    for index, (row, frames) in enumerate(zip(rows, images)):
        tensor = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)
        frozen_vectors = torch.nn.functional.normalize(frozen_encoder.encode(tensor), dim=-1).numpy()
        proposed_vectors = encode_list(proposed_model, device, [frames[camera] for camera in range(72)])
        frozen[index] = frozen_vectors.astype(np.float32)
        proposed[index] = proposed_vectors.astype(np.float32)
        print(f"encoded {index:02d} {row['family']}", flush=True)
    np.savez_compressed(
        CACHE,
        spins=np.asarray([row["spin_id"] for row in rows]),
        frozen=frozen,
        proposed=proposed,
    )
    return frozen.astype(np.float64), proposed.astype(np.float64)


def table_of(features, rows) -> dict:
    found = {}
    for row, orbit in zip(rows, features):
        for azimuth in range(72):
            found[(row["spin_id"], azimuth)] = orbit[azimuth]
    return found


def unit_rates(block: np.ndarray, index: np.ndarray) -> dict:
    energy = float(np.dot(block, block))
    if energy == 0.0:
        return {"defined": False, "d5": None, "d90": None, "within": None}
    vector = np.zeros(768, dtype=np.float64)
    vector[index] = block / np.sqrt(energy)
    step = rotate_coefficients(vector, np.deg2rad(5.0))
    quarter = rotate_coefficients(vector, np.deg2rad(90.0))
    rotating = float(np.dot(vector, vector) - np.dot(vector[M0], vector[M0]))
    return {
        "defined": True,
        "d5": float(1.0 - np.dot(vector, step)),
        "d90": float(1.0 - np.dot(vector, quarter)),
        "within": rotating,
    }


def family_rates(coefficients: np.ndarray, semantic: np.ndarray) -> list:
    rates = []
    for vector, code in zip(coefficients, semantic):
        per_degree = [unit_rates(code, DEGREE_INDEX[0])]
        for degree in range(1, 4):
            per_degree.append(unit_rates(vector[DEGREE_INDEX[degree]], DEGREE_INDEX[degree]))
        rates.append(per_degree)
    return rates


def mean_over(rates, families, key: str) -> np.ndarray:
    chosen = [rates[index] for index in families]
    return np.asarray([float(np.mean([item[degree][key] for item in chosen])) for degree in range(4)])


def assemble(coefficients: np.ndarray, semantic: np.ndarray, weights: np.ndarray) -> np.ndarray:
    mixed = np.zeros_like(coefficients)
    for degree in range(4):
        if weights[degree] == 0.0:
            continue
        scale = np.sqrt(weights[degree])
        if degree == 0:
            block = semantic
        else:
            block = coefficients[:, DEGREE_INDEX[degree]]
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        if float(np.min(norms)) == 0.0:
            raise RuntimeError(f"degree {degree} has a zero block")
        mixed[:, DEGREE_INDEX[degree]] = block / norms * scale
    return mixed


def maximize_slack(d5: np.ndarray, d90: np.ndarray, within: np.ndarray, cap: float, low: float, high: float, floor: float) -> dict:
    # Variables: energy shares w0..w3 and absolute slack t.
    objective = np.array([0.0, 0.0, 0.0, 0.0, -1.0])
    constraints = np.stack([
        np.concatenate([-d90, [1.0]]),
        np.concatenate([d90, [1.0]]),
        np.concatenate([-within, [1.0]]),
        np.concatenate([d5, [1.0]]),
    ])
    limits = np.array([-low, high, -floor, cap])
    result = linprog(
        objective,
        A_ub=constraints,
        b_ub=limits,
        A_eq=np.array([[1.0, 1.0, 1.0, 1.0, 0.0]]),
        b_eq=np.array([1.0]),
        bounds=[(0.0, None)] * 4 + [(None, None)],
        method="highs",
    )
    weights = None if result.x is None else np.asarray(result.x[:4], dtype=np.float64)
    slack = None if result.x is None else float(result.x[4])
    if weights is not None:
        weights[weights < 0.0] = 0.0
        total = float(weights.sum())
        if total > 0.0:
            weights /= total
    return {
        "feasible": bool(result.success and slack is not None and slack >= -1e-8),
        "slack": slack,
        "weights": None if weights is None else [float(value) for value in weights],
        "message": result.message,
        "status": int(result.status),
    }


def query_cameras() -> list[int]:
    return [camera for camera in range(72) if camera % 2 == 1 and min(camera, 72 - camera) * 5 >= 90]


def retrieval(rows, even, odd, weights, proposed, frozen) -> dict:
    weight = semantic_matrix()
    even_code = even_semantic(frozen[:, 0::2], weight)
    odd_code = even_semantic(frozen[:, 1::2], weight)
    gallery_base = assemble(even, even_code, weights)
    query_base = assemble(odd, odd_code, weights)
    galleries = {}
    queries = {}
    for position, row in enumerate(rows):
        galleries[position] = orbit_of(gallery_base[position])
        queries[position] = orbit_of(query_base[position])
    by_category = {}
    for position, row in enumerate(rows):
        if row["retrieval_defined"]:
            by_category.setdefault(row["category"], []).append(position)
    scores = {name: {} for name in ("target", "proposed", "frozen")}
    for members in by_category.values():
        gallery_ids = [rows[position]["family"] for position in members]
        banks = {
            "target": np.stack([galleries[position][0] for position in members]),
            "proposed": np.stack([proposed[position, 0] for position in members]),
            "frozen": np.stack([frozen[position, 0] for position in members]),
        }
        for position in members:
            per_camera = {name: [] for name in banks}
            for camera in query_cameras():
                probes = {
                    "target": queries[position][camera],
                    "proposed": proposed[position, camera],
                    "frozen": frozen[position, camera],
                }
                for name, probe in probes.items():
                    per_camera[name].append(retrieval_scores_tie_aware(probe[None, :], [rows[position]["family"]], banks[name], gallery_ids))
            for name in banks:
                scores[name][rows[position]["family"]] = {
                    "mAP": float(np.mean([item["mAP"] for item in per_camera[name]])),
                    "recall_at_1": float(np.mean([item["recall_at_1"] for item in per_camera[name]])),
                }
    contrast = {
        metric: paired_interval(
            {family: value[metric] for family, value in scores["proposed"].items()},
            {family: value[metric] for family, value in scores["target"].items()},
        )
        for metric in ("mAP", "recall_at_1")
    }
    means = {name: {metric: float(np.mean([row[metric] for row in values.values()])) for metric in ("mAP", "recall_at_1")} for name, values in scores.items()}
    passed = bool(
        contrast["mAP"]["lower95_one_sided"] > -0.002
        and contrast["recall_at_1"]["lower95_one_sided"] > -0.005
        and means["target"]["recall_at_1"] >= means["frozen"]["recall_at_1"] - 0.03
    )
    return {"means": means, "contrast": contrast, "passed": passed}


def even_semantic(features: np.ndarray, weight: np.ndarray) -> np.ndarray:
    pooled = features.mean(axis=1)
    coded = pooled @ weight.T
    coded /= np.linalg.norm(coded, axis=1, keepdims=True)
    return coded


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def main() -> None:
    rows, coefficients, even, odd, images, masks = load_references()
    diagnostics = degree_diagnostics(coefficients)
    print(json.dumps(diagnostics), flush=True)
    pairs = {row["spin_id"]: pair_table(rgb, mask) for row, rgb, mask in zip(rows, images, masks)}
    windows = []
    for row in rows:
        windows.extend(motion_windows(row, pairs[row["spin_id"]], LOW, HIGH))
    print(f"windows {len(windows)}", flush=True)
    frozen, proposed = encode_renders(rows, images)
    frozen /= np.linalg.norm(frozen, axis=-1, keepdims=True)
    proposed /= np.linalg.norm(proposed, axis=-1, keepdims=True)
    frozen_table = table_of(frozen, rows)
    proposed_table = table_of(proposed, rows)
    frozen_structure = structure_report(frozen_table, rows, pairs, LOW, HIGH)
    proposed_structure = structure_report(proposed_table, rows, pairs, LOW, HIGH)
    frozen_d5 = float(np.mean(list(column(frozen_structure["distances"], "d5").values())))
    distance_families = [index for index, row in enumerate(rows) if row["family"] in frozen_structure["distances"]]
    within_families = list(range(len(rows)))
    semantic = even_semantic(frozen, semantic_matrix())
    rates = family_rates(coefficients, semantic)
    d5 = mean_over(rates, distance_families, "d5")
    d90 = mean_over(rates, distance_families, "d90")
    within = mean_over(rates, within_families, "within")
    stored = np.stack([orbit_of(vector) for vector in coefficients])
    stored_structure = structure_report(table_of(stored, rows), rows, pairs, LOW, HIGH)
    analytic_stored_d90 = float(np.mean([
        1.0 - np.dot(vector, rotate_coefficients(vector, np.deg2rad(90.0))) for vector in coefficients[distance_families]
    ]))
    scorer_stored_d90 = float(np.mean([row["d90"] for row in stored_structure["distances"].values()]))
    cap = 0.95 * frozen_d5
    low = 0.90 * float(np.mean([row["d90"] for row in frozen_structure["distances"].values()]))
    high = 1.10 * float(np.mean([row["d90"] for row in frozen_structure["distances"].values()]))
    floor = 0.90 * float(np.mean(list(proposed_structure["within_family_variance"].values())))
    solution = maximize_slack(d5, d90, within, cap, low, high, floor)
    report = {
        "render_rgb": True,
        "feature_source": "saved render RGB, frozen DINOv2 and Proposed, not photo features",
        "windows": len(windows),
        "distance_families": len(distance_families),
        "frozen_d5": frozen_d5,
        "frozen_d5_record": FROZEN_D5_RECORD,
        "frozen_d5_abs_diff": abs(frozen_d5 - FROZEN_D5_RECORD),
        "degree_diagnostics": diagnostics,
        "unit_rates_mean": {"d5": d5.tolist(), "d90": d90.tolist(), "within": within.tolist()},
        "stored_orbit_match": {"analytic_d90": analytic_stored_d90, "scorer_d90": scorer_stored_d90},
        "targets": {"d5_cap": cap, "d90_low": low, "d90_high": high, "within_floor": floor},
        "solution": solution,
    }
    if not solution["feasible"]:
        report["decision"] = "stop"
        report["retrieval_ran"] = False
        (OUT / "fixed_energy_review.json").write_text(json.dumps(jsonable(report), indent=2) + "\n")
        print(json.dumps(jsonable({"decision": "stop", "solution": solution, "frozen_d5": frozen_d5}), indent=2), flush=True)
        return
    weights = np.asarray(solution["weights"], dtype=np.float64)
    mixed = assemble(coefficients, semantic, weights)
    orbits = np.stack([orbit_of(vector) for vector in mixed])
    candidate_table = table_of(orbits, rows)
    candidate_structure = structure_report(candidate_table, rows, pairs, LOW, HIGH)
    predicted = {
        "d5": float(d5 @ weights),
        "d90": float(d90 @ weights),
        "within": float(within @ weights),
    }
    scored = {
        "d5": float(np.mean(list(column(candidate_structure["distances"], "d5").values()))),
        "d90": float(np.mean([row["d90"] for row in candidate_structure["distances"].values()])),
        "within": float(np.mean(list(candidate_structure["within_family_variance"].values()))),
    }
    report["prediction_match"] = {
        "predicted": predicted,
        "scorer": scored,
        "abs_diff": {key: abs(predicted[key] - scored[key]) for key in predicted},
    }
    spins = [row["spin_id"] for row in rows]
    base = score_candidate(proposed_table, orbits, frozen_table, rows, pairs, LOW, HIGH, windows, spins)
    common = 0
    coarse_target = {}
    coarse_proposed = {}
    for window in windows:
        target_score = window_scores(np.stack([candidate_table[(window["spin_id"], slot)] for slot in window["slots"][:5]]))
        proposed_score = window_scores(np.stack([proposed_table[(window["spin_id"], slot)] for slot in window["slots"][:5]]))
        frozen_score = window_scores(np.stack([frozen_table[(window["spin_id"], slot)] for slot in window["slots"][:5]]))
        jerk = log_speed_jerk(np.stack([candidate_table[(window["spin_id"], slot)] for slot in window["slots"][:5]]))
        if None in (target_score, proposed_score, frozen_score, jerk):
            continue
        common += 1
        coarse_target.setdefault(window["family"], []).append(target_score["alpha_coarse"])
        coarse_proposed.setdefault(window["family"], []).append(proposed_score["alpha_coarse"])
    family_target = {family: float(np.mean(values)) for family, values in coarse_target.items()}
    family_proposed = {family: float(np.mean(values)) for family, values in coarse_proposed.items()}
    turning = {
        "families": len(family_target),
        "target_mean": float(np.mean(list(family_target.values()))),
        "proposed_mean": float(np.mean(list(family_proposed.values()))),
        "target_p90": float(np.quantile(list(family_target.values()), 0.9)),
        "proposed_p90": float(np.quantile(list(family_proposed.values()), 0.9)),
    }
    turning["passed"] = bool(turning["target_mean"] <= turning["proposed_mean"] + 2.0 and turning["target_p90"] <= turning["proposed_p90"] + 2.0)
    target_d5 = scored["d5"]
    d5_versus_frozen = {"target": target_d5, "frozen": frozen_d5, "ratio": target_d5 / frozen_d5, "passed": bool(target_d5 <= 0.95 * frozen_d5)}
    geometry_pass = bool(base["passed"] and d5_versus_frozen["passed"] and turning["passed"] and common == len(windows))
    report.update({
        "windows_common": common,
        "base": base,
        "turning": turning,
        "d5_versus_frozen": d5_versus_frozen,
        "geometry_pass": geometry_pass,
    })
    if not geometry_pass:
        report["decision"] = "stop"
        report["retrieval_ran"] = False
        (OUT / "fixed_energy_review.json").write_text(json.dumps(jsonable(report), indent=2) + "\n")
        print(json.dumps(jsonable({"decision": "stop", "weights": solution["weights"], "slack": solution["slack"], "preservation": base["preservation"], "d5": base["d5"], "direction_pass": {key: value["passes_10"] for key, value in base["direction"].items()}, "turning": turning["passed"]}), indent=2), flush=True)
        return
    found = retrieval(rows, even, odd, weights, proposed, frozen)
    report["retrieval_ran"] = True
    report["retrieval"] = found
    report["decision"] = "pass" if found["passed"] else "stop"
    (OUT / "fixed_energy_review.json").write_text(json.dumps(jsonable(report), indent=2) + "\n")
    print(json.dumps(jsonable({"decision": report["decision"], "retrieval": found["means"], "passed": found["passed"]}), indent=2), flush=True)


if __name__ == "__main__":
    main()
