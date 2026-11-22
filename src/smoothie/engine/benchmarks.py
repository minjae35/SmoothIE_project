"""Evaluation entry points for ABO, CORe50 and DAVIS.

These functions score features that the caller already computed. They do not
load an encoder. ABO test, CORe50 test and official DAVIS stay sealed.
"""

from __future__ import annotations

import numpy as np

from smoothie.data.core50 import assert_development
from smoothie.data.davis import adjacent_shot_pairs, assert_davis_open, motion_bin, motion_tertiles, normalized_flow
from smoothie.metrics.common import l2_normalize_rows
from smoothie.metrics.identity import same_category_auroc
from smoothie.metrics.retrieval import retrieval_scores
from smoothie.metrics.smoothness import group_equal_smoothness, turning_angle

ROI_DEGREES = frozenset({45, 135, 225, 315})


def _unit(vector: np.ndarray) -> np.ndarray:
    return l2_normalize_rows(np.asarray(vector, dtype=np.float64).reshape(1, -1))[0]


def abo_pair_index(protocol: dict) -> list[tuple]:
    if protocol.get("split") != "val":
        raise RuntimeError("ABO test is sealed; this pipeline scores validation only")
    index = []
    for group in protocol["groups"]:
        for spin in group["spins"]:
            for pair in spin["pairs"]:
                if pair["a"] in ROI_DEGREES or pair["b"] in ROI_DEGREES:
                    raise ValueError("calibration views are reserved from pair endpoints")
                index.append(
                    (
                        group["group_id"],
                        spin["spin_id"],
                        int(pair["a"]),
                        int(pair["b"]),
                        int(pair["offset"]),
                        pair["bin"],
                        pair["key_a"],
                        pair["key_b"],
                    )
                )
    return index


def _distance(features: dict, key_a: str, key_b: str) -> float:
    left = _unit(features[key_a])
    right = _unit(features[key_b])
    return float(1.0 - np.dot(left, right))


def evaluate_abo(protocol: dict, features: dict, pair_index: list[tuple] | None = None) -> dict:
    index = abo_pair_index(protocol) if pair_index is None else pair_index
    grouped: dict[str, dict] = {}
    for group in protocol["groups"]:
        grouped[group["group_id"]] = {"spins": {spin["spin_id"]: {"pairs": [], "triplets": []} for spin in group["spins"]}}
        for spin in group["spins"]:
            for triplet in spin.get("triplets", []):
                views = [_unit(features[key]) for key in triplet["keys"]]
                steps = (views[1] - views[0], views[2] - views[1])
                grouped[group["group_id"]]["spins"][spin["spin_id"]]["triplets"].append({"steps": steps})
    for item in index:
        group_id, spin_id, _a, _b, offset, name, key_a, key_b = item
        grouped[group_id]["spins"][spin_id]["pairs"].append(
            {"offset": offset, "bin": name, "distance": _distance(features, key_a, key_b)}
        )
    payload = []
    for group_id, group in grouped.items():
        payload.append({"group_id": group_id, "spins": list(group["spins"].values())})
    report = group_equal_smoothness(payload)
    report["pair_index"] = index
    return report


def compare_abo(protocol: dict, feature_maps: dict[str, dict]) -> dict:
    """Score every encoder on one shared pair list."""
    index = abo_pair_index(protocol)
    return {
        "pair_index": index,
        "encoders": {name: evaluate_abo(protocol, features, index) for name, features in feature_maps.items()},
    }


def average_object_then_session(rows: list[dict]) -> dict[str, float]:
    """Mean of per-object means, then the mean of those session means."""
    sessions: dict = {}
    for row in rows:
        sessions.setdefault(row["session"], {}).setdefault(row["object_id"], []).append(row)
    session_map = []
    session_recall = []
    for _session, objects in sessions.items():
        object_map = []
        object_recall = []
        for _object_id, queries in objects.items():
            object_map.append(float(np.mean([query["mAP"] for query in queries])))
            object_recall.append(float(np.mean([query["recall_at_1"] for query in queries])))
        session_map.append(float(np.mean(object_map)))
        session_recall.append(float(np.mean(object_recall)))
    return {"mAP": float(np.mean(session_map)), "recall_at_1": float(np.mean(session_recall))}


def evaluate_core50(protocol: dict, features: dict) -> dict:
    assert_development(protocol)
    gallery = list(protocol["gallery"])
    gallery_features = np.stack([_unit(features[item["frame"]]) for item in gallery])
    gallery_ids = [item["object_id"] for item in gallery]
    rows = []
    for session in protocol["query_sessions"]:
        for object_id, frame_ids in protocol["queries"][session].items():
            queries = np.stack([_unit(features[frame]) for frame in frame_ids])
            score = retrieval_scores(queries, [object_id] * len(frame_ids), gallery_features, gallery_ids)
            rows.append({"session": session, "object_id": object_id, "mAP": score["mAP"], "recall_at_1": score["recall_at_1"]})
    category_rows = []
    for session in protocol["query_sessions"]:
        for members in protocol["by_category"].values():
            if len(members) < 2:
                continue
            subset = [item for item in gallery if item["object_id"] in members]
            subset_features = np.stack([_unit(features[item["frame"]]) for item in subset])
            subset_ids = [item["object_id"] for item in subset]
            for object_id in members:
                frame_ids = protocol["queries"][session][object_id]
                queries = np.stack([_unit(features[frame]) for frame in frame_ids])
                score = retrieval_scores(queries, [object_id] * len(frame_ids), subset_features, subset_ids)
                category_rows.append(
                    {"session": session, "object_id": object_id, "mAP": score["mAP"], "recall_at_1": score["recall_at_1"]}
                )
    enrollment = protocol["enrollment"]
    auroc = same_category_auroc(
        np.stack([_unit(features[item["frame"]]) for item in enrollment]),
        [item["object_id"] for item in enrollment],
        [item["session"] for item in enrollment],
        [item["category"] for item in enrollment],
    )
    return {
        "split": "development",
        "full_gallery": average_object_then_session(rows),
        "same_category": average_object_then_session(category_rows),
        "identity": auroc,
    }


def evaluate_davis(protocol: dict, features: dict) -> dict:
    assert_davis_open(protocol)
    pairs = adjacent_shot_pairs(protocol["shots"])
    motions = [normalized_flow(right["flow"], protocol["height"], protocol["width"]) for _left, right in pairs]
    low, high = motion_tertiles(motions)
    bins: dict[str, list[float]] = {"low": [], "moderate": [], "high": []}
    angles = []
    omitted = 0
    frames = [frame for shot in protocol["shots"] for frame in shot]
    units = {frame["key"]: _unit(features[frame["key"]]) for frame in frames}
    for left, right in pairs:
        distance = float(1.0 - np.dot(units[left["key"]], units[right["key"]]))
        bins[motion_bin(normalized_flow(right["flow"], protocol["height"], protocol["width"]), low, high)].append(distance)
    for shot in protocol["shots"]:
        if len(shot) < 3:
            continue
        for index in range(len(shot) - 2):
            step_a = units[shot[index + 1]["key"]] - units[shot[index]["key"]]
            step_b = units[shot[index + 2]["key"]] - units[shot[index + 1]["key"]]
            angle = turning_angle(step_a, step_b)
            if angle is None:
                omitted += 1
            else:
                angles.append(angle)
    return {
        "unit": "frame_lag",
        "rotation_angle": None,
        "identity": None,
        "tertiles": {"low_max": low, "moderate_max": high},
        "bins": {name: {"mean": None if not values else float(np.mean(values)), "n": len(values)} for name, values in bins.items()},
        "turning_angle": None if not angles else float(np.mean(angles)),
        "turning_omitted": omitted,
        "n_pairs": len(pairs),
    }
