"""Check whether degree scales can keep D90 and within-object variance together.

Uses the saved SH coefficients and the saved Frozen and Proposed features.
No rendering and no encoder update. A common degree scale is accepted only
when the linear system and the existing scorer agree.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import load_pair_table, local_distances, motion_windows, within_family_variance  # noqa: E402
from check_sh64_math import basis_index, rotate_coefficients  # noqa: E402
from eval_fourier_proposed import contrast, family_scores  # noqa: E402
from pilot_second_order import preservation_point, ratio_upper, structure_report, window_vector  # noqa: E402
from smoothie.data.abo import ROI_AZIMUTHS  # noqa: E402
from smoothie.metrics.retrieval import retrieval_scores_tie_aware  # noqa: E402
from smoothie.metrics.trajectory import log_speed_jerk, window_scores  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "sh64_fit64"
TARGETS = ROOT / "outputs" / "smoothie_analysis" / "target_distill" / "train_targets.npz"
EDGES = json.loads((ROOT / "outputs" / "abo_prep" / "train_tertiles.json").read_text())["edges"]
LOW = float(EDGES["small_max"])
HIGH = float(EDGES["moderate_max"])
NAMES = basis_index()
PAIRS = []
for degree in range(1, 4):
    for order in range(1, degree + 1):
        PAIRS.append((NAMES.index((degree, order)), NAMES.index((degree, -order)), order))
DEGREE_INDEX = {degree: [] for degree in range(4)}
ORDER_INDEX = {order: [] for order in range(4)}
INVARIANT = []
for block in range(48):
    base = block * 16
    for index, (degree, order) in enumerate(NAMES):
        DEGREE_INDEX[degree].append(base + index)
        ORDER_INDEX[abs(order)].append(base + index)
        if degree == 0:
            INVARIANT.append(base + index)
for degree in DEGREE_INDEX:
    DEGREE_INDEX[degree] = np.asarray(DEGREE_INDEX[degree], dtype=np.int64)
    ORDER_INDEX[degree] = np.asarray(ORDER_INDEX[degree], dtype=np.int64)
INVARIANT = np.asarray(INVARIANT, dtype=np.int64)
ROTATING = np.asarray([index for index in range(768) if index not in set(INVARIANT.tolist()) and all(index not in set(ORDER_INDEX[0].tolist()) for _ in [0])], dtype=np.int64)
M0 = ORDER_INDEX[0]
M_POS = np.asarray([index for index in range(768) if index not in set(M0.tolist())], dtype=np.int64)


def load_cohort():
    cohort = json.loads((OUT / "cohort.json").read_text())
    rows = []
    coefficients = []
    even = []
    odd = []
    for row in cohort["families"]:
        data = np.load(OUT / "references" / f"{row['cohort_index']:02d}.npz")
        coefficients.append(data["full"].astype(np.float64))
        even.append(data["even"].astype(np.float64))
        odd.append(data["odd"].astype(np.float64))
        rows.append({"family": row["family"], "spin_id": row["spin_id"], "category": row["category"], "retrieval_defined": row["retrieval_defined"], "cohort_index": row["cohort_index"]})
    return rows, np.stack(coefficients), np.stack(even), np.stack(odd)


def saved_baselines(rows):
    archive = np.load(TARGETS)
    spins = [str(item) for item in archive["spins"].tolist()]
    index = {spin: position for position, spin in enumerate(spins)}
    chosen = [index[row["spin_id"]] for row in rows]
    frozen = np.array(archive["frozen"][chosen], dtype=np.float64, copy=True)
    proposed = np.array(archive["proposed"][chosen], dtype=np.float64, copy=True)
    frozen /= np.linalg.norm(frozen, axis=-1, keepdims=True)
    proposed /= np.linalg.norm(proposed, axis=-1, keepdims=True)
    return frozen, proposed


def table_of(features, rows):
    found = {}
    for row, orbit in zip(rows, features):
        for azimuth in range(72):
            found[(row["spin_id"], azimuth)] = orbit[azimuth]
    return found


def rotate_batch(base: np.ndarray, steps: int = 72) -> np.ndarray:
    angles = -np.deg2rad(5.0 * np.arange(steps))
    orbit = np.repeat(base[:, None, :], steps, axis=1)
    for block in range(48):
        start = block * 16
        for positive, negative, order in PAIRS:
            cosine = np.cos(order * angles)
            sine = np.sin(order * angles)
            left = base[:, start + positive][:, None]
            right = base[:, start + negative][:, None]
            orbit[:, :, start + positive] = cosine * left + sine * right
            orbit[:, :, start + negative] = -sine * left + cosine * right
    orbit /= np.linalg.norm(orbit, axis=-1, keepdims=True)
    return orbit


def plane_energy(coefficients: np.ndarray) -> dict:
    """Per-degree rotating energy and the D5/D90 pieces of one unit vector."""
    found = []
    for vector in coefficients:
        per_degree = []
        for degree in range(4):
            rotating = {}
            for order in range(1, degree + 1):
                positive = []
                negative = []
                for block in range(48):
                    start = block * 16
                    positive.append(vector[start + NAMES.index((degree, order))])
                    negative.append(vector[start + NAMES.index((degree, -order))])
                rotating[order] = float(np.dot(positive, positive) + np.dot(negative, negative))
            invariant = float(np.sum(vector[DEGREE_INDEX[degree]] ** 2) - sum(rotating.values()))
            per_degree.append({"invariant": invariant, "rotating": rotating, "energy": invariant + sum(rotating.values())})
        found.append(per_degree)
    return found


def contribution(records: list) -> dict:
    summary = []
    for record in records:
        degrees = []
        for degree, item in enumerate(record):
            d5 = 0.0
            d90 = 0.0
            rotating = 0.0
            for order, energy in item["rotating"].items():
                rotating += energy
                d5 += energy * (1.0 - np.cos(np.deg2rad(5.0 * order)))
                d90 += energy * (1.0 - np.cos(np.deg2rad(90.0 * order)))
            degrees.append({"degree": degree, "energy": item["energy"], "invariant": item["invariant"], "rotating": rotating, "d5": d5, "d90": d90, "within": rotating})
        summary.append(degrees)
    means = []
    for degree in range(4):
        means.append({key: float(np.mean([family[degree][key] for family in summary])) for key in ("energy", "invariant", "rotating", "d5", "d90", "within")})
    return {"per_family": summary, "mean": means}


def scale_degree(base: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    scaled = base.copy()
    for degree in range(4):
        scaled[:, DEGREE_INDEX[degree]] *= np.sqrt(gamma[degree])
    scaled /= np.linalg.norm(scaled, axis=-1, keepdims=True)
    return scaled


def scale_rotation(base: np.ndarray, alpha: float) -> np.ndarray:
    scaled = base.copy()
    scaled[:, M_POS] *= alpha
    scaled /= np.linalg.norm(scaled, axis=-1, keepdims=True)
    return scaled


def family_metrics(orbits: np.ndarray, rows, pairs) -> dict:
    current = table_of(orbits, rows)
    distances = local_distances(current, rows, pairs, LOW, HIGH)
    within = within_family_variance(current, rows)
    d90 = {family: values["d90"] for family, values in distances.items() if values["d90"] is not None}
    shared = sorted(set(d90) & set(within))
    return {
        "d90": float(np.mean([d90[family] for family in shared])),
        "within": float(np.mean([within[family] for family in shared])),
        "families": len(shared),
        "d90_by_family": d90,
        "within_by_family": within,
    }


def linear_system(records, frozen_d90: dict, proposed_within: dict, rows) -> dict:
    usable = []
    for row, record in zip(rows, records):
        family = row["family"]
        if family not in frozen_d90 or family not in proposed_within:
            continue
        if frozen_d90[family] is None:
            continue
        energy = np.array([item["energy"] for item in record], dtype=np.float64)
        d90 = np.array([sum(item["rotating"][order] * (1.0 - np.cos(np.deg2rad(90.0 * order))) for order in item["rotating"]) for item in record])
        rotating = np.array([sum(item["rotating"].values()) for item in record])
        usable.append((family, energy, d90, rotating, float(frozen_d90[family]), float(proposed_within[family])))
    columns = []
    bounds_upper = []
    for family, energy, d90, rotating, frozen_value, proposed_value in usable:
        high = 1.10 * frozen_value
        low = 0.90 * frozen_value
        floor = 0.90 * proposed_value
        columns.append(d90 - high * energy)
        bounds_upper.append(0.0)
        columns.append(low * energy - d90)
        bounds_upper.append(0.0)
        columns.append(floor * energy - rotating)
        bounds_upper.append(0.0)
    matrix = np.stack(columns)
    result = linprog(
        np.zeros(4),
        A_ub=matrix,
        b_ub=np.asarray(bounds_upper),
        A_eq=np.ones((1, 4)),
        b_eq=np.ones(1),
        bounds=[(0.0, None)] * 4,
        method="highs",
    )
    return {
        "families": len(usable),
        "inequalities": int(matrix.shape[0]),
        "feasible": bool(result.success),
        "gamma": None if result.x is None else [float(value) for value in result.x],
        "status": int(result.status),
        "message": result.message,
    }


def aggregate_linear(records, band_high: float, band_low: float, within_floor: float) -> dict:
    """Linear form of the family-mean D90 band and within floor.

    Each family is renormalized, so this is the ratio of mean degree
    contributions. The existing scorer averages the ratios instead. Both are
    recorded; the semantic replacement runs only when this system has a solution.
    """
    query = np.zeros(4)
    energy = np.zeros(4)
    rotating = np.zeros(4)
    for record in records:
        for degree, item in enumerate(record):
            energy[degree] += item["energy"]
            rotating[degree] += sum(item["rotating"].values())
            query[degree] += sum(item["rotating"][order] * (1.0 - np.cos(np.deg2rad(90.0 * order))) for order in item["rotating"])
    query /= len(records)
    energy /= len(records)
    rotating /= len(records)
    matrix = np.stack([query - band_high * energy, band_low * energy - query, within_floor * energy - rotating])
    result = linprog(
        np.zeros(4),
        A_ub=matrix,
        b_ub=np.zeros(3),
        A_eq=np.ones((1, 4)),
        b_eq=np.ones(1),
        bounds=[(0.0, None)] * 4,
        method="highs",
    )
    return {"feasible": bool(result.success), "gamma": None if result.x is None else [float(value) for value in result.x], "message": result.message}


def semantic_matrix() -> np.ndarray:
    """Fixed 768-to-48 map: average each block of 16 coordinates. No fitted weight."""
    weight = np.zeros((48, 768), dtype=np.float64)
    for slot in range(48):
        weight[slot, slot * 16 : (slot + 1) * 16] = 1.0 / 16.0
    return weight


def semantic_code(features: np.ndarray, weight: np.ndarray) -> np.ndarray:
    pooled = features.mean(axis=1)
    coded = pooled @ weight.T
    coded /= np.linalg.norm(coded, axis=-1, keepdims=True)
    return coded


def replace_invariant(sh_vectors: np.ndarray, semantic: np.ndarray) -> np.ndarray:
    mixed = sh_vectors.copy()
    mixed[:, INVARIANT] = semantic
    mixed /= np.linalg.norm(mixed, axis=-1, keepdims=True)
    return mixed


def equivariance_error(mixed: np.ndarray) -> float:
    rotated = rotate_batch(mixed, 2)[:, 1]
    direct = np.stack([rotate_coefficients(vector, np.deg2rad(5.0)) for vector in mixed])
    direct /= np.linalg.norm(direct, axis=-1, keepdims=True)
    return float(np.max(np.linalg.norm(rotated - direct, axis=-1)))


def regularity(orbits: np.ndarray, rows, windows) -> dict:
    current = table_of(orbits, rows)
    excess = []
    jerk = []
    undefined = 0
    for window in windows:
        scores = window_scores(window_vector(current, window))
        speed = log_speed_jerk(window_vector(current, window))
        if scores is None or speed is None:
            undefined += 1
            continue
        excess.append(scores["excess"])
        jerk.append(speed)
    return {"windows": len(windows), "undefined": undefined, "excess_mean": float(np.mean(excess)), "jerk_mean": float(np.mean(jerk)), "excess_max": float(np.max(excess)), "jerk_max": float(np.max(jerk))}


def retrieval(rows, mixed_even_base, mixed_odd_base, proposed, frozen) -> dict:
    cameras = [camera for camera in range(72) if camera % 2 == 1 and min(camera, 72 - camera) * 5 >= 90]
    by_category = {}
    for position, row in enumerate(rows):
        if not row["retrieval_defined"]:
            continue
        by_category.setdefault(row["category"], []).append(position)
    even_orbit = {position: rotate_batch(mixed_even_base[position : position + 1])[0] for groups in by_category.values() for position in groups}
    odd_orbit = {position: rotate_batch(mixed_odd_base[position : position + 1])[0] for groups in by_category.values() for position in groups}
    scores = {name: {} for name in ("target", "proposed", "frozen")}
    for members in by_category.values():
        gallery_ids = [rows[position]["family"] for position in members]
        galleries = {
            "target": np.stack([even_orbit[position][0] for position in members]),
            "proposed": np.stack([proposed[position, 0] for position in members]),
            "frozen": np.stack([frozen[position, 0] for position in members]),
        }
        for position in members:
            per_camera = {name: [] for name in galleries}
            for camera in cameras:
                queries = {
                    "target": odd_orbit[position][camera],
                    "proposed": proposed[position, camera],
                    "frozen": frozen[position, camera],
                }
                for name, query in queries.items():
                    result = retrieval_scores_tie_aware(query[None, :], [rows[position]["family"]], galleries[name], gallery_ids)
                    per_camera[name].append(result)
            for name in galleries:
                scores[name][rows[position]["family"]] = {
                    "mAP": float(np.mean([item["mAP"] for item in per_camera[name]])),
                    "recall_at_1": float(np.mean([item["recall_at_1"] for item in per_camera[name]])),
                }
    from cache_anchor_motion import paired_interval

    contrast_rows = {
        metric: paired_interval(
            {family: value[metric] for family, value in scores["proposed"].items()},
            {family: value[metric] for family, value in scores["target"].items()},
        )
        for metric in ("mAP", "recall_at_1")
    }
    means = {name: {metric: float(np.mean([row[metric] for row in values.values()])) for metric in ("mAP", "recall_at_1")} for name, values in scores.items()}
    passed = bool(
        contrast_rows["mAP"]["lower95_one_sided"] > -0.002
        and contrast_rows["recall_at_1"]["lower95_one_sided"] > -0.005
        and means["target"]["recall_at_1"] >= means["frozen"]["recall_at_1"] - 0.03
    )
    return {"queries": cameras, "means": means, "contrast": contrast_rows, "passed": passed}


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
    rows, coefficients, even, odd = load_cohort()
    coefficients /= np.linalg.norm(coefficients, axis=-1, keepdims=True)
    frozen, proposed = saved_baselines(rows)
    pairs = load_pair_table({row["spin_id"] for row in rows})
    records = plane_energy(coefficients)
    parts = contribution(records)
    original = rotate_batch(coefficients)
    original_metrics = family_metrics(original, rows, pairs)
    analytic_d90 = float(np.mean([sum(item["d90"] for item in family) for family in parts["per_family"]]))
    analytic_within = float(np.mean([sum(item["within"] for item in family) for family in parts["per_family"]]))
    frozen_metrics = family_metrics(frozen, rows, pairs)
    proposed_metrics = family_metrics(proposed, rows, pairs)
    band_low = 0.90 * frozen_metrics["d90"]
    band_high = 1.10 * frozen_metrics["d90"]
    within_floor = 0.90 * proposed_metrics["within"]
    alphas = np.round(np.arange(0.0, 2.0001, 0.05), 2)
    uniform = []
    any_uniform = False
    for alpha in alphas:
        scaled = scale_rotation(coefficients, float(alpha))
        orbits = rotate_batch(scaled)
        metrics = family_metrics(orbits, rows, pairs)
        fits = bool(band_low <= metrics["d90"] <= band_high and metrics["within"] >= within_floor)
        any_uniform = any_uniform or fits
        if abs(alpha * 20 - round(alpha * 20)) < 1e-8 or fits:
            uniform.append({"alpha": float(alpha), "d90": metrics["d90"], "within": metrics["within"], "fits": fits})
    system = linear_system(records, frozen_metrics["d90_by_family"], proposed_metrics["within_by_family"], rows)
    aggregate = aggregate_linear(records, band_high, band_low, within_floor)
    report = {
        "frozen_source": "target_distill/train_targets.npz frozen and proposed, aligned by spin",
        "degree_mean": parts["mean"],
        "scorer_match": {"analytic_d90": analytic_d90, "scorer_d90": original_metrics["d90"], "analytic_within": analytic_within, "scorer_within": original_metrics["within"]},
        "targets": {"d90_low": band_low, "d90_high": band_high, "within_floor": within_floor, "frozen_d90": frozen_metrics["d90"], "proposed_within": proposed_metrics["within"]},
        "uniform_shrinkage_fits": any_uniform,
        "uniform_samples": uniform,
        "per_family_linear_system": system,
        "mean_linear_system": aggregate,
    }
    if not aggregate["feasible"]:
        report["decision"] = "stop"
        report["reason"] = "no common degree scale meets the family-mean D90 band and within floor"
        (OUT / "preservation_review.json").write_text(json.dumps(jsonable(report), indent=2) + "\n")
        print(json.dumps(jsonable({key: report[key] for key in ("uniform_shrinkage_fits", "per_family_linear_system", "mean_linear_system", "decision")}), indent=2))
        return
    weight = semantic_matrix()
    semantic = semantic_code(frozen, weight)
    mixed = replace_invariant(coefficients, semantic)
    mixed_orbit = rotate_batch(mixed)
    windows = []
    for row in rows:
        windows.extend(motion_windows(row, pairs[row["spin_id"]], LOW, HIGH))
    current = table_of(mixed_orbit, rows)
    proposed_table = table_of(proposed, rows)
    frozen_table = table_of(frozen, rows)
    structure = structure_report(current, rows, pairs, LOW, HIGH)
    proposed_structure = structure_report(proposed_table, rows, pairs, LOW, HIGH)
    frozen_structure = structure_report(frozen_table, rows, pairs, LOW, HIGH)
    preservation = preservation_point(structure, proposed_structure, frozen_structure)
    scored = family_scores(proposed_table, current, windows, lambda window: True)
    baseline = family_scores(proposed_table, proposed_table, windows, lambda window: True)
    direction = {name: contrast({family: values[name] for family, values in baseline.items()}, {family: values[name] for family, values in scored.items()}) for name in ("excess", "paired", "jerk")}
    from pilot_second_order import column

    d5 = ratio_upper(column(proposed_structure["distances"], "d5"), column(structure["distances"], "d5"))
    p95 = ratio_upper(column(proposed_structure["distances"], "p95"), column(structure["distances"], "p95"))
    geometry_pass = bool(
        d5["upper95_one_sided"] <= 1.02
        and p95["upper95_one_sided"] <= 1.02
        and structure["distances"]
        and float(np.mean(list(column(structure["distances"], "d5").values()))) <= 0.95 * float(np.mean(list(column(frozen_structure["distances"], "d5").values())))
        and all(item["passes_10"] for item in direction.values())
        and preservation["passed"]
        and sum(item["n"] for item in scored.values()) == len(windows)
    )
    report.update({
        "semantic_ran": True,
        "equivariance_max_l2": equivariance_error(mixed),
        "regularity": regularity(mixed_orbit, rows, windows),
        "d5": d5,
        "p95": p95,
        "direction": direction,
        "preservation": preservation,
        "geometry_pass": geometry_pass,
        "windows": len(windows),
    })
    if not geometry_pass:
        report["decision"] = "stop"
        report["retrieval_ran"] = False
        (OUT / "preservation_review.json").write_text(json.dumps(jsonable(report), indent=2) + "\n")
        print(json.dumps(jsonable(report), indent=2)[:4000])
        return
    even_semantic = semantic_code(frozen[:, 0::2], weight)
    odd_semantic = semantic_code(frozen[:, 1::2], weight)
    found = retrieval(rows, replace_invariant(even, even_semantic), replace_invariant(odd, odd_semantic), proposed, frozen)
    report["retrieval_ran"] = True
    report["retrieval"] = found
    report["decision"] = "pass" if found["passed"] else "stop"
    (OUT / "preservation_review.json").write_text(json.dumps(jsonable(report), indent=2) + "\n")
    print(json.dumps(jsonable({"decision": report["decision"], "retrieval": found["means"], "passed": found["passed"]}), indent=2))


if __name__ == "__main__":
    main()
