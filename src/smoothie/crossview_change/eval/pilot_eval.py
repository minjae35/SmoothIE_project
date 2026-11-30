"""Stage-1 evaluation. The gate thresholds are not refit after seeing the numbers.

Each dataset writes its own stage file before the next one starts. A later run
loads those files and does not retrain W or re-encode a feature cache that is
already complete.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from smoothie.crossview_change.decisions.pilot import decide
from smoothie.crossview_change.eval.dex_metrics import (
    PROBE_CAMERAS,
    collect_embeddings,
    compare_smoothness,
    fit_hand_probe,
    hand_errors,
    load_arm_kernel,
    object_accuracy,
    relative_mpjpe,
    sequence_mpjpe,
    target_mse,
    _pair_mean,
)
from smoothie.crossview_change.eval.readout import effective_rank, mean_variance
from smoothie.crossview_change.eval.retrieval import load_sop_features, sop_retrieval
from smoothie.crossview_change.eval.stage_store import read_stage, write_stage
from smoothie.crossview_change.eval.statistics import paired_bootstrap
from smoothie.crossview_change.eval.video_probe import evaluate_video, prepare_video
from smoothie.crossview_change.io_utils import jsonable, read_json, write_json
from smoothie.crossview_change.paths import DECISION_DIR, EVAL_DIR, MANIFEST, PILOT_DIR
from smoothie.crossview_change.spec import HELDOUT_CAMERAS, TRAIN_CAMERAS


ARMS = ("single_view", "level_mcca", "crossview_change")
READOUTS = ("concat", "cls", "patch")
DOWNSTREAM = ARMS + READOUTS


def _weight(arm: str) -> tuple[np.ndarray, int]:
    path = PILOT_DIR / arm / "seed17" / "final.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return checkpoint["weight"].numpy().astype(np.float32), int(checkpoint["step"])


def _task_interval(proposed: np.ndarray, baseline: np.ndarray, clusters: np.ndarray) -> dict:
    return paired_bootstrap(proposed - baseline, clusters)


def _choose_frozen(scores: dict[str, dict[str, float]]) -> str:
    names = READOUTS
    tie = {"concat": 0, "cls": 1, "patch": 2}
    rank_sum = {name: 0 for name in names}
    for task in ("retrieval", "object", "video"):
        ordered = sorted(names, key=lambda name: (-scores[name][task], tie[name]))
        for rank, name in enumerate(ordered, start=1):
            rank_sum[name] += rank
    return sorted(names, key=lambda name: (rank_sum[name], tie[name]))[0]


def _by_name(result: dict) -> dict[str, float]:
    return {name: float(value) for name, value in zip(result["sequence"], result["correct"])}


def _cached(name: str, build) -> dict:
    saved = read_stage(name)
    if saved is not None:
        print(f"reuse {name}", flush=True)
        return saved
    print(f"run {name}", flush=True)
    started = time.perf_counter()
    payload, arrays = build()
    payload["seconds"] = time.perf_counter() - started
    write_stage(name, payload, arrays)
    loaded = read_stage(name)
    if loaded is None:
        raise RuntimeError(f"stage {name} did not save")
    return loaded


def _map_and_readout(name: str, weights: dict[str, np.ndarray], identity: np.ndarray) -> tuple[np.ndarray, str]:
    if name in READOUTS:
        return identity, name
    return weights[name], "concat"


def _pair_from_stage(stage: dict) -> dict:
    arrays = stage["_arrays"]
    return {
        "sequence": list(stage["sequence"]),
        "view": np.asarray(arrays["view"], dtype=np.float64),
        "time": np.asarray(arrays["time"], dtype=np.float64),
        "ratio": np.asarray(arrays["ratio"], dtype=np.float64),
    }


def _mpjpe_from_stage(stage: dict) -> dict:
    return {
        "sequence": list(stage["sequence"]),
        "mpjpe": np.asarray(stage["_arrays"]["mpjpe"], dtype=np.float64),
    }


def _run_target_mse(val, fit, weights, identity, device) -> dict:
    def build():
        kernel, alpha = load_arm_kernel("crossview_change")
        return {
            "alpha": alpha,
            "val_target_mse": target_mse(val, weights["crossview_change"], alpha, kernel, device),
            "identity_val_target_mse": target_mse(val, identity, alpha, kernel, device),
            "fit_target_mse": target_mse(fit, weights["crossview_change"], alpha, kernel, device),
            "identity_fit_target_mse": target_mse(fit, identity, alpha, kernel, device),
        }, None

    return _cached("target_mse", build)


def _run_geometry(name: str, sequences, weight, cameras: tuple[int, ...]) -> dict:
    def build():
        embedded = collect_embeddings(sequences, weight, cameras)
        pair = _pair_mean(embedded["concat"]["values"], embedded["concat"]["keys"], cameras)
        if len(pair["view"]) == 0:
            raise RuntimeError(f"{name} produced no smoothness pairs")
        values = embedded["concat"]["values"]
        return {
            "sequence": pair["sequence"],
            "variance": mean_variance(values),
            "rank": effective_rank(values),
        }, {"view": pair["view"], "time": pair["time"], "ratio": pair["ratio"]}

    return _cached(f"geometry/{name}", build)


def _run_heldout(name: str, sequences, weight) -> dict:
    def build():
        embedded = collect_embeddings(sequences, weight, HELDOUT_CAMERAS)
        pair = _pair_mean(embedded["concat"]["values"], embedded["concat"]["keys"], HELDOUT_CAMERAS)
        ratio = pair["ratio"]
        return {"ratio_mean": float(ratio.mean()) if len(ratio) else None, "count": int(len(ratio))}, None

    return _cached(f"heldout/{name}", build)


def _run_hand(train, val, weights, identity) -> None:
    arm_names = ("crossview_change", "single_view", "level_mcca", "identity")
    missing_arms = [name for name in arm_names if read_stage(f"hand/{name}") is None]
    missing_frozen = [readout for readout in READOUTS if read_stage(f"hand/frozen_{readout}") is None]
    if not missing_arms and not missing_frozen:
        print("reuse hand", flush=True)
        return
    identity_rows = None

    def identity_pair():
        nonlocal identity_rows
        if identity_rows is None:
            identity_rows = (
                hand_errors(train, identity, TRAIN_CAMERAS)["rows"],
                hand_errors(val, identity, TRAIN_CAMERAS)["rows"],
            )
        return identity_rows

    for name in missing_arms:
        print(f"run hand/{name}", flush=True)
        started = time.perf_counter()
        if name == "identity":
            train_rows, val_rows = identity_pair()
        else:
            train_rows = hand_errors(train, weights[name], TRAIN_CAMERAS)["rows"]
            val_rows = hand_errors(val, weights[name], TRAIN_CAMERAS)["rows"]
        model = fit_hand_probe(train_rows, "concat", lam=0.01)
        scores = sequence_mpjpe(val_rows, "concat", model)
        write_stage(
            f"hand/{name}",
            {"sequence": scores["sequence"], "seconds": time.perf_counter() - started},
            {"mpjpe": scores["mpjpe"]},
        )
    for readout in missing_frozen:
        print(f"run hand/frozen_{readout}", flush=True)
        started = time.perf_counter()
        train_rows, val_rows = identity_pair()
        model = fit_hand_probe(train_rows, readout, lam=0.01)
        scores = sequence_mpjpe(val_rows, readout, model)
        write_stage(
            f"hand/frozen_{readout}",
            {"sequence": scores["sequence"], "seconds": time.perf_counter() - started},
            {"mpjpe": scores["mpjpe"]},
        )


def _run_object(fit, val, weights, identity) -> None:
    missing = [name for name in DOWNSTREAM if read_stage(f"object/{name}") is None]
    if not missing:
        print("reuse object", flush=True)
        return
    for name in missing:
        print(f"run object/{name}", flush=True)
        started = time.perf_counter()
        weight, readout = _map_and_readout(name, weights, identity)
        result = object_accuracy(fit, val, weight, readout)
        write_stage(
            f"object/{name}",
            {
                "accuracy": result["accuracy"],
                "sequence": result["sequence"],
                "classes": result["classes"],
                "fit_classes": result["fit_classes"],
                "converged": result["converged"],
                "grad_norm": result["grad_norm"],
                "seconds": time.perf_counter() - started,
            },
            {"correct": result["correct"]},
        )


def _run_sop(weights, identity, device) -> None:
    missing = [name for name in DOWNSTREAM if read_stage(f"sop/{name}") is None]
    if not missing:
        print("reuse sop", flush=True)
        return
    cls, patch, instances = load_sop_features(device)
    for name in missing:
        print(f"run sop/{name}", flush=True)
        started = time.perf_counter()
        weight, readout = _map_and_readout(name, weights, identity)
        result = sop_retrieval(cls, patch, instances, weight, readout, device)
        write_stage(
            f"sop/{name}",
            {
                "recall_at_1": result["recall_at_1"],
                "image_weighted_recall_at_1": result["image_weighted_recall_at_1"],
                "map": result["map"],
                "seconds": time.perf_counter() - started,
            },
            {"correct": result["correct"], "instance": result["instance"]},
        )


def _run_video(weights, identity, device) -> None:
    missing = [name for name in DOWNSTREAM if read_stage(f"video/{name}") is None]
    if not missing:
        print("reuse video", flush=True)
        return
    prepared = prepare_video(device)
    for name in missing:
        print(f"run video/{name}", flush=True)
        started = time.perf_counter()
        weight, readout = _map_and_readout(name, weights, identity)
        result = evaluate_video(prepared, weight, readout, device)
        write_stage(
            f"video/{name}",
            {"top1": result["top1"], "short_classes": result["short_classes"], "seconds": time.perf_counter() - started},
            {"correct": result["correct"]},
        )


def _object_result(stage: dict) -> dict:
    return {
        "accuracy": float(stage["accuracy"]),
        "sequence": list(stage["sequence"]),
        "correct": np.asarray(stage["_arrays"]["correct"], dtype=np.float64),
    }


def _sop_result(stage: dict) -> dict:
    return {
        "recall_at_1": float(stage["recall_at_1"]),
        "correct": np.asarray(stage["_arrays"]["correct"], dtype=np.float64),
        "instance": np.asarray(stage["_arrays"]["instance"]),
    }


def _video_result(stage: dict) -> dict:
    return {
        "top1": float(stage["top1"]),
        "correct": np.asarray(stage["_arrays"]["correct"], dtype=np.float64),
    }


def _sum_seconds() -> float:
    names = ["target_mse"]
    names += [f"geometry/{name}" for name in ("identity",) + ARMS]
    names += [f"heldout/{name}" for name in ARMS]
    names += [f"hand/{name}" for name in ("crossview_change", "single_view", "level_mcca", "identity")]
    names += [f"hand/frozen_{name}" for name in READOUTS]
    names += [f"{kind}/{name}" for kind in ("object", "sop", "video") for name in DOWNSTREAM]
    total = 0.0
    for name in names:
        stage = read_stage(name)
        if stage is not None:
            total += float(stage.get("seconds", 0.0))
    return total


def _need(name: str) -> dict:
    stage = read_stage(name)
    if stage is None:
        raise RuntimeError(f"missing evaluation stage {name}")
    return stage


def _finalize(steps: dict) -> dict:
    mse = _need("target_mse")
    geometry = {name: _pair_from_stage(_need(f"geometry/{name}")) for name in ("identity",) + ARMS}
    stats = {name: _need(f"geometry/{name}") for name in geometry}
    heldout = {name: _need(f"heldout/{name}") for name in ARMS}
    hand = {name: _mpjpe_from_stage(_need(f"hand/{name}")) for name in ("crossview_change", "single_view", "level_mcca", "identity")}
    frozen_hand = {name: _mpjpe_from_stage(_need(f"hand/frozen_{name}")) for name in READOUTS}
    objects = {name: _object_result(_need(f"object/{name}")) for name in DOWNSTREAM}
    retrieval = {name: _sop_result(_need(f"sop/{name}")) for name in DOWNSTREAM}
    video = {name: _video_result(_need(f"video/{name}")) for name in DOWNSTREAM}

    frozen_variance = float(stats["identity"]["variance"])
    frozen_rank = float(stats["identity"]["rank"])
    smoothness = compare_smoothness(geometry["crossview_change"], geometry["single_view"])
    preserved = {
        "variance_ratio": float(stats["crossview_change"]["variance"]) / frozen_variance,
        "rank_ratio": float(stats["crossview_change"]["rank"]) / frozen_rank,
        "variance": float(stats["crossview_change"]["variance"]),
        "rank": float(stats["crossview_change"]["rank"]),
        "frozen_variance": frozen_variance,
        "frozen_rank": frozen_rank,
    }

    def retrieval_interval(baseline: str) -> dict:
        return _task_interval(retrieval["crossview_change"]["correct"], retrieval[baseline]["correct"], retrieval["crossview_change"]["instance"])

    def object_interval(baseline: str) -> dict:
        left = _by_name(objects["crossview_change"])
        right = _by_name(objects[baseline])
        shared = [name for name in left if name in right]
        difference = np.asarray([left[name] - right[name] for name in shared])
        return paired_bootstrap(difference, np.arange(len(shared)))

    def video_interval(baseline: str) -> dict:
        return _task_interval(
            video["crossview_change"]["correct"],
            video[baseline]["correct"],
            np.arange(len(video["crossview_change"]["correct"])),
        )

    frozen_points = {
        readout: {
            "retrieval": retrieval[readout]["recall_at_1"],
            "object": objects[readout]["accuracy"],
            "video": video[readout]["top1"],
        }
        for readout in READOUTS
    }
    strong = _choose_frozen(frozen_points)
    hand_relative = relative_mpjpe(hand["crossview_change"], frozen_hand[strong])
    tasks = {
        "retrieval": {
            "proposed": retrieval["crossview_change"]["recall_at_1"],
            "frozen": retrieval[strong]["recall_at_1"],
            "single_view": retrieval["single_view"]["recall_at_1"],
            "level_mcca": retrieval["level_mcca"]["recall_at_1"],
            "vs_single": retrieval_interval("single_view"),
            "vs_level": retrieval_interval("level_mcca"),
            "vs_frozen": retrieval_interval(strong),
        },
        "object": {
            "proposed": objects["crossview_change"]["accuracy"],
            "frozen": objects[strong]["accuracy"],
            "single_view": objects["single_view"]["accuracy"],
            "level_mcca": objects["level_mcca"]["accuracy"],
            "vs_single": object_interval("single_view"),
            "vs_level": object_interval("level_mcca"),
            "vs_frozen": object_interval(strong),
        },
        "video": {
            "proposed": video["crossview_change"]["top1"],
            "frozen": video[strong]["top1"],
            "single_view": video["single_view"]["top1"],
            "level_mcca": video["level_mcca"]["top1"],
            "vs_single": video_interval("single_view"),
            "vs_level": video_interval("level_mcca"),
            "vs_frozen": video_interval(strong),
        },
    }
    identity_mse = mse["identity_val_target_mse"]
    val_mse = mse["val_target_mse"]
    card = {
        "target_mse_drop": (identity_mse["mse"] - val_mse["mse"]) / identity_mse["mse"],
        "camera_distance_vs_single": smoothness["camera_distance_vs_single"],
        "rview_vs_single": smoothness["rview_vs_single"],
        "variance_ratio": preserved["variance_ratio"],
        "rank_ratio": preserved["rank_ratio"],
        "mpjpe_relative_vs_frozen": hand_relative,
        "tasks": tasks,
    }
    decision = decide(card)
    arms = {}
    for name in ARMS:
        pair = geometry[name]
        arms[name] = {
            "smoothness": {
                "camera_distance": float(pair["view"].mean()),
                "state_distance": float(pair["time"].mean()),
                "rview": float(pair["ratio"].mean()),
            },
            "preservation": {
                "variance": float(stats[name]["variance"]),
                "rank": float(stats[name]["rank"]),
                "variance_ratio": float(stats[name]["variance"]) / frozen_variance,
                "rank_ratio": float(stats[name]["rank"]) / frozen_rank,
            },
            "hand_mpjpe": float(hand[name]["mpjpe"].mean()),
            "hand_mpjpe_relative_vs_strong_frozen": relative_mpjpe(hand[name], frozen_hand[strong]),
            "retrieval_recall_at_1": retrieval[name]["recall_at_1"],
            "object_accuracy": objects[name]["accuracy"],
            "video_top1": video[name]["top1"],
        }
    decision.update(
        {
            "stage": "pilot",
            "strong_frozen_readout": strong,
            "frozen_development_scores": frozen_points,
            "checkpoint_steps": steps,
            "alpha": mse["alpha"],
            "val_target_mse": val_mse,
            "identity_val_target_mse": identity_mse,
            "fit_target_mse": mse["fit_target_mse"],
            "identity_fit_target_mse": mse["identity_fit_target_mse"],
            "smoothness": {key: value for key, value in smoothness.items() if key not in {"camera_distance_vs_single", "rview_vs_single"}},
            "heldout_camera_ratio": {name: heldout[name]["ratio_mean"] for name in ARMS},
            "preservation": preserved,
            "hand_mpjpe": {name: float(hand[name]["mpjpe"].mean()) for name in hand},
            "arms": arms,
            "probe_cameras": list(PROBE_CAMERAS),
            "eval_seconds": _sum_seconds(),
            "reused_checkpoints": "pilot/*/seed17/final.pt",
            "reused_feature_caches": True,
        }
    )
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    write_json(EVAL_DIR / "pilot_metrics.json", jsonable(decision))
    write_json(DECISION_DIR / "pilot.json", {"stage": "pilot", "status": decision["status"], "strong_frozen_readout": strong})
    print(decision["status"], decision["A_learnable"], decision["B_stable"], decision["C_utility"], flush=True)
    return decision


def main() -> None:
    manifest = read_json(MANIFEST)
    sequences = manifest["sequences"]
    val = [item for item in sequences if item["role"] == "val"]
    fit = [item for item in sequences if item["role"] == "fit"]
    train = [item for item in sequences if item["role"] in {"fit", "calibration"}]
    identity = np.eye(768, dtype=np.float32)
    weights = {"identity": identity}
    steps = {}
    for arm in ARMS:
        weights[arm], steps[arm] = _weight(arm)
    device = torch.device("cuda:0")
    _run_target_mse(val, fit, weights, identity, device)
    for name in ("identity",) + ARMS:
        _run_geometry(name, val, weights[name], TRAIN_CAMERAS)
    for name in ARMS:
        _run_heldout(name, val, weights[name])
    _run_hand(train, val, weights, identity)
    _run_object(fit, val, weights, identity)
    _run_sop(weights, identity, device)
    _run_video(weights, identity, device)
    _finalize(steps)


if __name__ == "__main__":
    main()
