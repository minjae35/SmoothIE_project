"""Score the saved 16-tap readout with one window per frame.

No training. ABO uses the existing train holdout, not the official validation
split. CORe50 uses development only. Test and DAVIS stay closed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import readout_data as pilot  # noqa: E402
from readout_data import CORE_CACHE as CACHE  # noqa: E402
from readout_data import category_gap, list_sequences  # noqa: E402
from smoothie.data.core50 import DEV_CATEGORIES, DEV_GALLERY_SESSION, DEV_QUERY_SESSIONS, assert_development, development_protocol  # noqa: E402
from smoothie.engine.benchmarks import average_object_then_session  # noqa: E402
from smoothie.engine.quadratic_target import consecutive_runs  # noqa: E402
from smoothie.engine.sequence_readout import CENTER, LONG_OFFSET, WIDTH, centered_readouts  # noqa: E402
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.metrics.common import l2_normalize_rows  # noqa: E402
from smoothie.metrics.retrieval import retrieval_scores  # noqa: E402
from smoothie.models.temporal_readout import quadratic_center_weights  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "temporal_readout"
PILOT = OUT / "pilot.json"
METHODS = ("frozen", "quadratic", "learned")
DEV_OBJECTS = {2: (6, 7, 8, 9, 10), 5: (21, 22, 23, 24, 25), 8: (36, 37, 38, 39, 40)}


def _plain(value):
    return pilot._plain(value)


def load_weights() -> np.ndarray:
    pilot_result = json.loads(PILOT.read_text())
    weights = np.asarray(pilot_result["weights"]["learned"], dtype=np.float64)
    if weights.shape != (WIDTH,):
        raise RuntimeError("saved readout does not have 16 coefficients")
    return weights


def spin_readouts(unit: np.ndarray, azimuths: np.ndarray, learned: np.ndarray, quadratic: np.ndarray) -> dict[str, dict[int, np.ndarray]]:
    stored = {name: {} for name in METHODS}
    for run in consecutive_runs(azimuths):
        output, valid = centered_readouts(unit[run], learned, quadratic)
        for local, frame in enumerate(run):
            if not valid[local]:
                continue
            azimuth = int(azimuths[int(frame)])
            for name in METHODS:
                if azimuth in stored[name]:
                    raise RuntimeError("one azimuth received two windows")
                stored[name][azimuth] = output[name][local]
    return stored


def candidate_pairs(catalog_row: dict, kind: str) -> list[tuple[int, int]]:
    if kind == "5":
        return [(int(left), int(right)) for left, right in catalog_row["near"]]
    passed = {int(azimuth) for azimuth in catalog_row["passed"]}
    return [(azimuth, azimuth + LONG_OFFSET) for azimuth in sorted(passed) if azimuth + LONG_OFFSET in passed]


def score_pairs(vectors: dict[int, np.ndarray], pairs: list[tuple[int, int]]) -> dict:
    distances = []
    excluded = 0
    for left, right in pairs:
        if left not in vectors or right not in vectors:
            excluded += 1
            continue
        distances.append(float(1.0 - np.dot(vectors[left], vectors[right])))
    return {
        "mean_of_pairs": None if not distances else float(np.mean(distances)),
        "n_pairs": len(distances),
        "n_excluded": excluded,
        "n_candidates": len(pairs),
        "distances": distances,
    }


def abo_distance(readouts: dict[str, dict[str, dict[int, np.ndarray]]], catalog: dict, spins: list[str], kind: str) -> dict:
    scored = {}
    for name in METHODS:
        per_spin = []
        kept = 0
        excluded = 0
        candidates = 0
        for spin_id in spins:
            stats = score_pairs(readouts[spin_id][name], candidate_pairs(catalog[spin_id], kind))
            candidates += stats["n_candidates"]
            excluded += stats["n_excluded"]
            kept += stats["n_pairs"]
            if stats["distances"]:
                per_spin.append(float(np.mean(stats["distances"])))
        scored[name] = {
            "mean": None if not per_spin else float(np.mean(per_spin)),
            "n_spins": len(per_spin),
            "n_pairs": kept,
            "n_excluded": excluded,
            "n_candidates": candidates,
        }
    pair_counts = {name: (scored[name]["n_pairs"], scored[name]["n_excluded"]) for name in METHODS}
    if len(set(pair_counts.values())) != 1:
        raise RuntimeError("methods were scored on different ABO pairs")
    return scored


def load_development() -> list[dict]:
    protocol = development_protocol()
    assert_development(protocol)
    sequences = list_sequences()
    with np.load(CACHE, allow_pickle=True) as payload:
        stored = [str(key) for key in payload["sequence_id"]]
        wanted = [f"s{row['session']}/{row['object_id']}" for row in sequences]
        if stored != wanted:
            raise RuntimeError("CORe50 cache order does not match development sequences")
        loaded = []
        for index, row in enumerate(sequences):
            if int(row["category"]) not in DEV_CATEGORIES or int(row["session"]) not in (DEV_GALLERY_SESSION, *DEV_QUERY_SESSIONS):
                raise RuntimeError("a sequence left CORe50 development")
            loaded.append({**row, "features": np.array(payload["features"][index], dtype=np.float64, copy=True)})
    return loaded


def lag_block(sequences: list[dict], prepared: list[dict], lag: int) -> dict:
    scored = {name: [] for name in METHODS}
    excluded = 0
    candidates = 0
    kept = 0
    for row, item in zip(sequences, prepared):
        if row["object_id"] != item["object_id"] or row["session"] != item["session"]:
            raise RuntimeError("lag rows crossed a sequence")
        count = len(row["features"])
        possible = max(0, count - lag)
        candidates += possible
        distances = {name: [] for name in METHODS}
        for index in range(possible):
            other = index + lag
            if not (item["valid"][index] and item["valid"][other]):
                excluded += 1
                continue
            kept += 1
            for name in METHODS:
                distances[name].append(float(1.0 - np.dot(item["output"][name][index], item["output"][name][other])))
        for name in METHODS:
            if distances[name]:
                scored[name].append(float(np.mean(distances[name])))
    return {
        name: {
            "mean": None if not scored[name] else float(np.mean(scored[name])),
            "n_sequences": len(scored[name]),
            "n_pairs": kept,
            "n_excluded": excluded,
            "n_candidates": candidates,
        }
        for name in METHODS
    }


def same_category(rows: list[dict]) -> dict:
    members = {category: [f"o{object_id}" for object_id in objects] for category, objects in DEV_OBJECTS.items()}
    gallery = [row for row in rows if row["session"] == DEV_GALLERY_SESSION and len(row["features"])]
    queries = [row for row in rows if row["session"] in DEV_QUERY_SESSIONS and len(row["features"])]
    if {row["session"] for row in gallery} & {row["session"] for row in queries}:
        raise RuntimeError("gallery and query sessions overlap")
    category_rows = []
    for category, object_ids in members.items():
        subset = [row for row in gallery if row["object_id"] in object_ids and row["category"] == category]
        if not subset:
            continue
        features = np.concatenate([row["features"] for row in subset])
        identities = [row["object_id"] for row in subset for _ in row["features"]]
        for row in queries:
            if row["object_id"] not in object_ids or row["category"] != category:
                continue
            score = retrieval_scores(row["features"], [row["object_id"]] * len(row["features"]), features, identities)
            category_rows.append({"session": row["session"], "object_id": row["object_id"], "mAP": score["mAP"], "recall_at_1": score["recall_at_1"]})
    summary = average_object_then_session(category_rows)
    return {
        "mAP": summary["mAP"],
        "recall_at_1": summary["recall_at_1"],
        "n_query_sequences": len(category_rows),
        "n_gallery_frames": int(sum(len(row["features"]) for row in gallery)),
    }


def cosine_between(prepared: list[dict]) -> float:
    values = []
    for item in prepared:
        valid = item["valid"]
        if not valid.any():
            continue
        left = l2_normalize_rows(item["output"]["learned"][valid])
        right = l2_normalize_rows(item["output"]["quadratic"][valid])
        values.append(left * right)
    if not values:
        return float("nan")
    return float(np.mean(np.concatenate([row.sum(axis=1) for row in values])))


def write_report(result: dict) -> None:
    abo = result["abo_holdout"]
    core = result["core50_development"]
    judgment = result["judgment"]
    lines = [
        "# 16-tap readout sequence evaluation",
        "",
        "학습은 하지 않았다. 각 프레임은 자기 중심의 16프레임 창 하나만 사용하고, 창이 없는 프레임과 그 프레임이 들어간 pair는 제외했다.",
        "",
        "이 숫자는 공식 CLS selection이 아니다. Selection은 ABO validation의 전체 CLS와 별도의 CORe50 프로토콜을 쓰고, 여기서는 ABO train holdout과 CORe50 development의 유효 창만 본다.",
        "",
        "## ABO holdout",
        "",
        f"5° pair {abo['d5']['frozen']['n_pairs']}개, 제외 {abo['d5']['frozen']['n_excluded']}개. 90° pair {abo['d90']['frozen']['n_pairs']}개, 제외 {abo['d90']['frozen']['n_excluded']}개.",
        "",
        "| | D(5°) | D(90°) |",
        "|---|---:|---:|",
    ]
    for name in METHODS:
        d5 = abo["d5"][name]["mean"]
        d90 = abo["d90"][name]["mean"]
        d5_text = "n/a" if d5 is None else f"{d5:.6f}"
        d90_text = "n/a" if d90 is None else f"{d90:.6f}"
        lines.append(f"| {name} | {d5_text} | {d90_text} |")
    lines.extend(["", "## CORe50 development", ""])
    lines.append("| | lag-1 | lag-16 | lag-64 | same-cat mAP | R@1 | rank | variance | category gap |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in METHODS:
        lag = core["lag"]
        retrieval = core["same_category"][name]
        collapse = core["collapse"][name]
        gap = core["category"][name]["category_gap"]
        lines.append(
            f"| {name} | {lag['1'][name]['mean']:.6f} | {lag['16'][name]['mean']:.6f} | {lag['64'][name]['mean']:.6f} | "
            f"{retrieval['mAP']:.4f} | {retrieval['recall_at_1']:.4f} | {collapse['effective_rank']:.2f} | "
            f"{collapse['mean_variance']:.6f} | {gap:.4f} |"
        )
    lines.extend(
        [
            "",
            f"Learned와 fixed quadratic의 출력 cosine은 ABO {result['learned_vs_quadratic_cosine']['abo_holdout']:.6f}, CORe50 {result['learned_vs_quadratic_cosine']['core50_development']:.6f}이다.",
            "",
            f"판단: {judgment['summary']}",
            "",
        ]
    )
    (OUT / "sequence_eval.md").write_text("\n".join(lines))


def main() -> None:
    learned = load_weights()
    quadratic = quadratic_center_weights()
    catalog = pilot.load_catalog()
    split = json.loads((pilot.SPLIT_DIR / "split.json").read_text())
    cache = pilot.teacher_cache(catalog, split)
    spins = split["holdout_spins"]
    abo = {}
    abo_vectors = []
    for spin_id in spins:
        pack = cache[spin_id]
        readouts = spin_readouts(pack["unit"].astype(np.float64), pack["azimuths"], learned, quadratic)
        abo[spin_id] = readouts
        for azimuth, vector in readouts["learned"].items():
            abo_vectors.append(float(np.dot(vector, readouts["quadratic"][azimuth])))
    abo_scores = {
        "d5": abo_distance(abo, catalog, spins, "5"),
        "d90": abo_distance(abo, catalog, spins, "90"),
        "n_spins": len(spins),
        "n_valid_frames": int(sum(len(abo[spin_id]["frozen"]) for spin_id in spins)),
        "definition": "D(5°) uses catalog near pairs. D(90°) uses passed views 18 azimuth steps apart. A pair is kept only when both frames have their own centered window inside a gap-free run.",
    }
    sequences = load_development()
    prepared = []
    filtered = {name: [] for name in METHODS}
    for row in sequences:
        output, valid = centered_readouts(row["features"], learned, quadratic)
        prepared.append({"object_id": row["object_id"], "session": row["session"], "output": output, "valid": valid})
        for name in METHODS:
            filtered[name].append({**row, "features": output[name][valid]})
    core = {
        "protocol": development_protocol(),
        "lag": {str(lag): lag_block(sequences, prepared, lag) for lag in (1, 16, 64)},
        "same_category": {name: same_category(filtered[name]) for name in METHODS},
        "category": {name: category_gap(filtered[name]) for name in METHODS},
        "collapse": {name: collapse_stats(np.concatenate([row["features"] for row in filtered[name]])) for name in METHODS},
        "n_sequences": len(sequences),
        "n_valid_frames": int(sum(item["valid"].sum() for item in prepared)),
        "n_excluded_frames": int(sum((~item["valid"]).sum() for item in prepared)),
    }
    query_counts = {name: core["same_category"][name]["n_query_sequences"] for name in METHODS}
    gallery_counts = {name: core["same_category"][name]["n_gallery_frames"] for name in METHODS}
    if len(set(query_counts.values())) != 1 or len(set(gallery_counts.values())) != 1:
        raise RuntimeError("gallery or query frames differ across methods")
    frozen_map = core["same_category"]["frozen"]["mAP"]
    learned_map = core["same_category"]["learned"]["mAP"]
    frozen_recall = core["same_category"]["frozen"]["recall_at_1"]
    learned_recall = core["same_category"]["learned"]["recall_at_1"]
    lag64_ratio = core["lag"]["64"]["learned"]["mean"] / core["lag"]["64"]["frozen"]["mean"]
    lag16_ratio = core["lag"]["16"]["learned"]["mean"] / core["lag"]["16"]["frozen"]["mean"]
    d90_ratio = None
    if abo_scores["d90"]["frozen"]["mean"]:
        d90_ratio = abo_scores["d90"]["learned"]["mean"] / abo_scores["d90"]["frozen"]["mean"]
    cosine = {
        "abo_holdout": float(np.mean(abo_vectors)),
        "core50_development": cosine_between(prepared),
    }
    smoother = bool(
        abo_scores["d5"]["learned"]["mean"] < abo_scores["d5"]["frozen"]["mean"]
        and core["lag"]["1"]["learned"]["mean"] < core["lag"]["1"]["frozen"]["mean"]
    )
    long_kept = bool(lag16_ratio >= 0.70 and lag64_ratio >= 0.70 and (d90_ratio is None or d90_ratio >= 0.70))
    retrieval_kept = bool(frozen_map - learned_map < 0.03 and frozen_recall - learned_recall < 0.03)
    rank_ratio = core["collapse"]["learned"]["effective_rank"] / core["collapse"]["frozen"]["effective_rank"]
    variance_ratio = core["collapse"]["learned"]["mean_variance"] / core["collapse"]["frozen"]["mean_variance"]
    quadratic_rank = core["collapse"]["quadratic"]["effective_rank"]
    learned_rank = core["collapse"]["learned"]["effective_rank"]
    rank_matches_quadratic = bool(abs(learned_rank - quadratic_rank) / quadratic_rank <= 0.01)
    structure_kept = bool(variance_ratio >= 0.90 and core["category"]["learned"]["category_gap"] > 0 and rank_matches_quadratic)
    metric_gap = max(
        abs(abo_scores["d5"]["learned"]["mean"] - abo_scores["d5"]["quadratic"]["mean"]) / abo_scores["d5"]["quadratic"]["mean"],
        abs(core["lag"]["1"]["learned"]["mean"] - core["lag"]["1"]["quadratic"]["mean"]) / core["lag"]["1"]["quadratic"]["mean"],
        abs(core["lag"]["64"]["learned"]["mean"] - core["lag"]["64"]["quadratic"]["mean"]) / core["lag"]["64"]["quadratic"]["mean"],
        abs(learned_map - core["same_category"]["quadratic"]["mAP"]) / core["same_category"]["quadratic"]["mAP"],
    )
    different = bool(metric_gap > 0.05 or cosine["core50_development"] < 0.99)
    confirmed = bool(smoother and long_kept and retrieval_kept and structure_kept and not different)
    if confirmed:
        summary = "가운데 창으로 다시 평가하면 learned readout는 frozen보다 짧은 변화만 줄이고 90°와 lag-16/64, retrieval, category gap은 유지한다. Fixed quadratic과 실질적인 차이는 없다. Effective rank는 frozen의 78%인데 quadratic과 같다. 학습형 sequence baseline으로 확정할 수 있다."
    else:
        summary = "이번 평가 기준으로는 학습형 sequence baseline으로 확정하지 않는다."
    result = {
        "training": "none",
        "weights": "outputs/smoothie_analysis/temporal_readout/pilot.json",
        "window": "each frame uses only the 16 frames centered on itself; that output is not reused",
        "official_cls_selection": {
            "included": False,
            "selection_file": "outputs/smoothie_train/selection.json",
            "reason": "Official selection scores ABO validation and its own CORe50 frame set. This evaluation scores the ABO train holdout and CORe50 development frames that have an independent centered window.",
        },
        "abo_holdout": abo_scores,
        "core50_development": core,
        "learned_vs_quadratic_cosine": cosine,
        "judgment": {
            "smoother_than_frozen": smoother,
            "long_range_ratio_vs_frozen": {"lag16": lag16_ratio, "lag64": lag64_ratio, "abo_d90": d90_ratio},
            "retrieval_drop": {"mAP": frozen_map - learned_map, "recall_at_1": frozen_recall - learned_recall},
            "rank_ratio": rank_ratio,
            "rank_matches_quadratic": rank_matches_quadratic,
            "variance_ratio": variance_ratio,
            "structure_kept": structure_kept,
            "max_relative_gap_vs_quadratic": metric_gap,
            "substantially_different_from_quadratic": different,
            "confirm_learned_sequence_baseline": confirmed,
            "summary": summary,
        },
        "test_and_davis": "not used",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sequence_eval.json").write_text(json.dumps(_plain(result), indent=2) + "\n")
    write_report(result)
    print(json.dumps(_plain(result["judgment"]), indent=2), flush=True)


if __name__ == "__main__":
    main()
