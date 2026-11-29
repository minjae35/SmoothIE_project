"""Describe same-object and other-object distances on the saved four-arm caches.

No training. Labels are used only to name the retrieval pairs that were already scored.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import (  # noqa: E402
    choose_families,
    family_rows,
    load_pair_table,
    local_distances,
    retrieval_by_object,
)
from eval_instance_aware_multiview import product_types  # noqa: E402
from readout_data import list_sequences  # noqa: E402
from smoothie.data.core50 import DEV_GALLERY_SESSION, DEV_QUERY_SESSIONS, assert_development, development_protocol  # noqa: E402
from smoothie.metrics.retrieval import TIE_TOLERANCE, average_precision  # noqa: E402
from train_instance_aware import motion_thresholds  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "overlapping_patch"
ARMS = ("frozen", "highres", "five_crop", "overlap")
CANDIDATES = ("highres", "five_crop", "overlap")


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if len(left) < 3 or np.std(left) == 0 or np.std(right) == 0:
        return None
    rank_left = np.argsort(np.argsort(left)).astype(np.float64)
    rank_right = np.argsort(np.argsort(right)).astype(np.float64)
    rank_left -= rank_left.mean()
    rank_right -= rank_right.mean()
    return float(rank_left @ rank_right / np.sqrt((rank_left @ rank_left) * (rank_right @ rank_right)))


def paired_delta(reference: np.ndarray, candidate: np.ndarray, draw: np.ndarray) -> dict:
    delta = np.asarray(candidate, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    sampled = delta[draw].mean(axis=1)
    return {
        "n": int(len(delta)),
        "point": float(delta.mean()),
        "ci95": [float(np.quantile(sampled, 0.025)), float(np.quantile(sampled, 0.975))],
        "n_up": int(np.sum(delta > 0)),
        "n_down": int(np.sum(delta < 0)),
    }


def core_rows() -> list[dict]:
    assert_development(development_protocol())
    rows = []
    for sequence in list_sequences():
        for path in sequence["paths"]:
            rows.append({
                "frame": f"s{sequence['session']}/{sequence['object_id']}/{path.stem}",
                "object_id": sequence["object_id"],
                "session": int(sequence["session"]),
                "category": int(sequence["category"]),
                "index": int(path.stem.split("_")[-1]),
            })
    return rows


def query_records(features: np.ndarray, rows: list[dict]) -> dict[str, np.ndarray]:
    by_key = defaultdict(list)
    for index, row in enumerate(rows):
        by_key[(row["category"], row["object_id"], row["session"])].append(index)
    records = {
        "object": [],
        "session": [],
        "positive": [],
        "hard_negative": [],
        "own_distance": [],
        "other_distance": [],
        "margin": [],
        "hit": [],
        "ap": [],
        "neighbor_distance": [],
    }
    for category in sorted({row["category"] for row in rows}):
        gallery_index = [
            index for index, row in enumerate(rows)
            if row["category"] == category and row["session"] == DEV_GALLERY_SESSION
        ]
        gallery = features[gallery_index]
        gallery_ids = np.asarray([rows[index]["object_id"] for index in gallery_index])
        objects = sorted(set(gallery_ids.tolist()))
        for object_id in objects:
            own = gallery_ids == object_id
            if int(own.sum()) == 0 or int((~own).sum()) == 0:
                continue
            for session in DEV_QUERY_SESSIONS:
                chosen = by_key[(category, object_id, session)]
                if not chosen:
                    continue
                order = sorted(chosen, key=lambda index: rows[index]["index"])
                query = features[order]
                similarity = query @ gallery.T
                positive = similarity[:, own].max(axis=1)
                hard_negative = similarity[:, ~own].max(axis=1)
                own_distance = (1.0 - similarity[:, own]).mean(axis=1)
                other_distance = (1.0 - similarity[:, ~own]).mean(axis=1)
                buckets = np.round(similarity / TIE_TOLERANCE) * TIE_TOLERANCE
                hits = []
                aps = []
                for row_index in range(len(order)):
                    scores = similarity[row_index]
                    relevant = own
                    rank = np.lexsort((relevant.astype(np.int8), -buckets[row_index]))
                    aps.append(average_precision(relevant[rank]))
                    top = float(scores.max())
                    hits.append(float(np.all(gallery_ids[scores >= top - TIE_TOLERANCE] == object_id)))
                neighbor = np.empty(len(order), dtype=np.float64)
                for position in range(len(order)):
                    other = position - 1 if position else 1
                    neighbor[position] = 1.0 - float(np.dot(query[position], query[other]))
                count = len(order)
                records["object"].extend([object_id] * count)
                records["session"].extend([session] * count)
                records["positive"].extend(positive.tolist())
                records["hard_negative"].extend(hard_negative.tolist())
                records["own_distance"].extend(own_distance.tolist())
                records["other_distance"].extend(other_distance.tolist())
                records["margin"].extend((positive - hard_negative).tolist())
                records["hit"].extend(hits)
                records["ap"].extend(aps)
                records["neighbor_distance"].extend(neighbor.tolist())
    return {key: np.asarray(value) for key, value in records.items()}


def object_mean(records: dict[str, np.ndarray], key: str, objects: list[str]) -> np.ndarray:
    values = []
    for object_id in objects:
        chosen = records["object"] == object_id
        values.append(float(records[key][chosen].mean()))
    return np.asarray(values, dtype=np.float64)


def adjacent_by_object(features: np.ndarray, rows: list[dict], objects: list[str]) -> np.ndarray:
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[(row["object_id"], row["session"])].append(index)
    per_object = {object_id: [] for object_id in objects}
    for (object_id, _session), indexes in grouped.items():
        order = sorted(indexes, key=lambda index: rows[index]["index"])
        if len(order) < 2:
            continue
        stacked = features[order]
        distance = 1.0 - np.sum(stacked[:-1] * stacked[1:], axis=1)
        per_object[object_id].append(float(distance.mean()))
    return np.asarray([float(np.mean(per_object[object_id])) for object_id in objects], dtype=np.float64)


def flip_summary(reference: dict[str, np.ndarray], candidate: dict[str, np.ndarray]) -> dict:
    fixed = (reference["hit"] < 0.5) & (candidate["hit"] > 0.5)
    broken = (reference["hit"] > 0.5) & (candidate["hit"] < 0.5)
    kept_hit = (reference["hit"] > 0.5) & (candidate["hit"] > 0.5)
    kept_miss = (reference["hit"] < 0.5) & (candidate["hit"] < 0.5)

    def pack(mask: np.ndarray) -> dict:
        if int(mask.sum()) == 0:
            return {"queries": 0}
        pos = candidate["positive"][mask] - reference["positive"][mask]
        neg = candidate["hard_negative"][mask] - reference["hard_negative"][mask]
        return {
            "queries": int(mask.sum()),
            "objects": int(len(set(candidate["object"][mask].tolist()))),
            "delta_positive_similarity": float(pos.mean()),
            "delta_hard_negative_similarity": float(neg.mean()),
            "positive_up_negative_down": float(np.mean((pos > 0) & (neg < 0))),
            "positive_up_negative_up": float(np.mean((pos > 0) & (neg > 0))),
            "positive_down_negative_down": float(np.mean((pos < 0) & (neg < 0))),
            "positive_down_negative_up": float(np.mean((pos < 0) & (neg > 0))),
            "delta_ap": float((candidate["ap"][mask] - reference["ap"][mask]).mean()),
        }

    return {
        "fixed": pack(fixed),
        "broken": pack(broken),
        "kept_hit": pack(kept_hit),
        "kept_miss": pack(kept_miss),
        "query_hit_rate": {
            "reference": float(reference["hit"].mean()),
            "candidate": float(candidate["hit"].mean()),
        },
    }


def within_object_spearman(records: dict[str, np.ndarray], objects: list[str]) -> dict:
    rhos = []
    for object_id in objects:
        chosen = records["object"] == object_id
        rho = spearman(records["neighbor_distance"][chosen], records["ap"][chosen])
        if rho is not None:
            rhos.append(rho)
    if not rhos:
        return {"objects": 0}
    values = np.asarray(rhos, dtype=np.float64)
    return {
        "objects": int(len(values)),
        "mean_rho": float(values.mean()),
        "median_rho": float(np.median(values)),
        "n_negative": int(np.sum(values < 0)),
        "n_positive": int(np.sum(values > 0)),
    }


def abo_separation() -> dict:
    names = choose_families()["internal_dev"]
    rows = family_rows(names)
    pairs = load_pair_table({row["spin_id"] for row in rows})
    low, high = motion_thresholds()
    types = product_types()
    banks = {arm: np.load(OUT / f"{arm}_geometry.npy").reshape(len(rows), 72, 768) for arm in ARMS}
    distances = {}
    for arm, bank in banks.items():
        table = {(row["spin_id"], azimuth): bank[index, azimuth] for index, row in enumerate(rows) for azimuth in range(72)}
        scored = local_distances(table, rows, pairs, low, high)
        distances[arm] = {
            "d5": float(np.mean([row["d5"] for row in scored.values()])),
            "d90": float(np.mean([row["d90"] for row in scored.values() if row["d90"] is not None])),
            "families": len(scored),
        }
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        kind = types.get(row["spin_id"])
        if kind:
            grouped[kind].append(index)
    usable = {kind: indexes for kind, indexes in grouped.items() if len(indexes) >= 2}
    cross = {}
    for arm, bank in banks.items():
        pair_means = []
        for indexes in usable.values():
            for left in range(len(indexes)):
                for right in range(left + 1, len(indexes)):
                    pair_means.append(float((1.0 - np.sum(bank[indexes[left]] * bank[indexes[right]], axis=1)).mean()))
        cross[arm] = {
            "same_category_matched_view_distance": float(np.mean(pair_means)) if pair_means else None,
            "pairs": len(pair_means),
            "categories": len(usable),
        }
    return {"viewpoint": distances, "identity_at_matched_view": cross}


def main() -> None:
    rows = core_rows()
    objects = sorted({row["object_id"] for row in rows})
    if len(objects) != 15:
        raise RuntimeError(f"expected 15 development objects, found {len(objects)}")
    features = {}
    records = {}
    maps = {}
    adjacent = {}
    for arm in ARMS:
        encoded = np.load(OUT / f"{arm}_core50.npy")
        if len(encoded) != len(rows):
            raise RuntimeError(f"{arm} cache does not match the development rows")
        features[arm] = encoded
        records[arm] = query_records(encoded, rows)
        bank = {row["frame"]: encoded[index] for index, row in enumerate(rows)}
        scored = retrieval_by_object(bank, rows)
        maps[arm] = np.asarray([scored[object_id]["mAP"] for object_id in objects], dtype=np.float64)
        recall = np.asarray([scored[object_id]["recall_at_1"] for object_id in objects], dtype=np.float64)
        if abs(float(maps[arm].mean()) - json.loads((OUT / "results.json").read_text())["core50"][arm]["mAP"]) > 1e-8:
            raise RuntimeError(f"{arm} mAP does not match the locked readout")
        adjacent[arm] = adjacent_by_object(encoded, rows, objects)
        records[arm]["object_recall"] = recall
    generator = np.random.default_rng(0)
    draw = generator.integers(0, len(objects), size=(10000, len(objects)))
    metric_names = ("positive", "hard_negative", "own_distance", "other_distance", "margin", "hit", "ap")
    levels = {
        arm: {name: object_mean(records[arm], name, objects) for name in metric_names}
        for arm in ARMS
    }
    levels_session = {}
    for arm in ARMS:
        levels_session[arm] = {}
        for session in DEV_QUERY_SESSIONS:
            mask_rows = records[arm]["session"] == session
            levels_session[arm][str(session)] = {}
            for name in metric_names:
                values = []
                for object_id in objects:
                    chosen = mask_rows & (records[arm]["object"] == object_id)
                    values.append(float(records[arm][name][chosen].mean()))
                levels_session[arm][str(session)][name] = np.asarray(values, dtype=np.float64)
    summary = {}
    for arm in ARMS:
        summary[arm] = {
            "mAP": float(maps[arm].mean()),
            "recall_at_1": float(records[arm]["object_recall"].mean()),
            "positive_similarity": float(levels[arm]["positive"].mean()),
            "hard_negative_similarity": float(levels[arm]["hard_negative"].mean()),
            "margin": float(levels[arm]["margin"].mean()),
            "own_gallery_distance": float(levels[arm]["own_distance"].mean()),
            "other_gallery_distance": float(levels[arm]["other_distance"].mean()),
            "adjacent_distance": float(adjacent[arm].mean()),
            "query_hit_rate": float(records[arm]["hit"].mean()),
        }
    contrasts = {}
    for arm in CANDIDATES:
        contrasts[arm] = {
            "mAP": paired_delta(maps["frozen"], maps[arm], draw),
            "positive_similarity": paired_delta(levels["frozen"]["positive"], levels[arm]["positive"], draw),
            "hard_negative_similarity": paired_delta(levels["frozen"]["hard_negative"], levels[arm]["hard_negative"], draw),
            "margin": paired_delta(levels["frozen"]["margin"], levels[arm]["margin"], draw),
            "own_gallery_distance": paired_delta(levels["frozen"]["own_distance"], levels[arm]["own_distance"], draw),
            "other_gallery_distance": paired_delta(levels["frozen"]["other_distance"], levels[arm]["other_distance"], draw),
            "adjacent_distance": paired_delta(adjacent["frozen"], adjacent[arm], draw),
            "hit": paired_delta(levels["frozen"]["hit"], levels[arm]["hit"], draw),
        }
    associations = {}
    for arm in ARMS:
        associations[arm] = {
            "across_objects_adjacent_vs_mAP": spearman(adjacent[arm], maps[arm]),
            "across_objects_own_distance_vs_mAP": spearman(levels[arm]["own_distance"], maps[arm]),
            "across_objects_hard_negative_vs_mAP": spearman(levels[arm]["hard_negative"], maps[arm]),
            "across_objects_margin_vs_mAP": spearman(levels[arm]["margin"], maps[arm]),
            "within_object_neighbor_distance_vs_ap": within_object_spearman(records[arm], objects),
        }
    delta_associations = {}
    for arm in CANDIDATES:
        delta_associations[arm] = {
            "delta_adjacent_vs_delta_mAP": spearman(adjacent[arm] - adjacent["frozen"], maps[arm] - maps["frozen"]),
            "delta_own_distance_vs_delta_mAP": spearman(levels[arm]["own_distance"] - levels["frozen"]["own_distance"], maps[arm] - maps["frozen"]),
            "delta_hard_negative_vs_delta_mAP": spearman(levels[arm]["hard_negative"] - levels["frozen"]["hard_negative"], maps[arm] - maps["frozen"]),
            "delta_positive_vs_delta_mAP": spearman(levels[arm]["positive"] - levels["frozen"]["positive"], maps[arm] - maps["frozen"]),
            "delta_margin_vs_delta_mAP": spearman(levels[arm]["margin"] - levels["frozen"]["margin"], maps[arm] - maps["frozen"]),
        }
    flips = {arm: flip_summary(records["frozen"], records[arm]) for arm in CANDIDATES}
    sessions = {}
    for arm in ARMS:
        sessions[arm] = {}
        for session, table in levels_session[arm].items():
            sessions[arm][session] = {name: float(values.mean()) for name, values in table.items()}
    payload = {
        "unit": "CORe50 development, categories 2/5/8, gallery session 2, query sessions 4 and 6, same-category gallery. Object means are unweighted. Query flips count frames.",
        "distance": "cosine distance, 1 minus the dot product of unit CLS features",
        "positive": "max cosine from a query frame to its own gallery frames",
        "hard_negative": "max cosine from a query frame to gallery frames of other objects in the same category",
        "association_is_not_causation": True,
        "summary": summary,
        "contrasts_versus_frozen": contrasts,
        "sessions": sessions,
        "associations": associations,
        "delta_associations_versus_frozen": delta_associations,
        "flips_versus_frozen": flips,
        "abo": abo_separation(),
        "objects": {
            arm: {
                object_id: {
                    "mAP": float(maps[arm][index]),
                    "positive_similarity": float(levels[arm]["positive"][index]),
                    "hard_negative_similarity": float(levels[arm]["hard_negative"][index]),
                    "margin": float(levels[arm]["margin"][index]),
                    "own_gallery_distance": float(levels[arm]["own_distance"][index]),
                    "adjacent_distance": float(adjacent[arm][index]),
                }
                for index, object_id in enumerate(objects)
            }
            for arm in ARMS
        },
    }
    write_json(OUT / "mechanism.json", payload)
    print(json.dumps({"summary": summary, "contrasts": contrasts, "associations": associations, "delta_associations": delta_associations, "flips": flips, "abo_viewpoint": payload["abo"]["viewpoint"], "abo_identity": payload["abo"]["identity_at_matched_view"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
