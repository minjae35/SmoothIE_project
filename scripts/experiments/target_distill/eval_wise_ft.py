"""Parameter interpolation between Proposed and the saved 250-step student.

No training. Ratios are fixed at 0.1, 0.25, and 0.5. CORe50 runs only if a
mix passes the locked A, B, and preservation bars on ABO internal-dev.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_core50_trajectory import load_frame  # noqa: E402
from cache_anchor_motion import FROZEN_CORE, choose_families, encode_list, family_rows, load_pair_table, paired_interval, retrieval_by_object  # noqa: E402
from pilot_second_order import (  # noqa: E402
    DISTILL,
    LOCK,
    OUT,
    PROPOSED_SHA,
    SELECTION,
    TERTILES,
    cache_views,
    column,
    encode_tables,
    family_direction,
    load_student,
    preservation_point,
    ratio_upper,
    relative_gain,
    sha256,
    structure_report,
    window_vector,
    write_json,
)
from pilot_smooth_distill import BlockStudent  # noqa: E402
from readout_data import list_sequences  # noqa: E402
from smoothie.data.core50 import DEV_CATEGORIES, DEV_GALLERY_SESSION, DEV_QUERY_SESSIONS  # noqa: E402
from pilot_second_order import collect_windows  # noqa: E402
from smoothie.data.core50 import assert_development, development_protocol  # noqa: E402
from smoothie.metrics.trajectory import summarize_windows, window_scores  # noqa: E402

ALPHAS = (0.1, 0.25, 0.5)
B_KEYS = ("conservative_excess", "conservative_paired", "conservative_speed", "common_excess", "common_paired", "common_speed")
SPEED_KEYS = ("conservative_speed", "common_speed")


def mix_state(source: dict, tuned: dict, alpha: float) -> dict:
    if set(source) != set(tuned):
        raise RuntimeError("the checkpoints do not share trainable parameters")
    return {name: (1.0 - alpha) * source[name] + alpha * tuned[name] for name in source}


def pooled(reference: dict, candidate: dict, windows: list[dict], tau_fine: float, tau_coarse: float) -> dict:
    records = []
    for window in windows:
        try:
            records.append({"proposed": window_scores(window_vector(reference, window)), "candidate": window_scores(window_vector(candidate, window))})
        except KeyError:
            continue
    return summarize_windows(records, tau_fine, tau_coarse)


def main() -> None:
    started = time.perf_counter()
    selection_before = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    digest = sha256(DISTILL / "proposed.pt")
    if digest != PROPOSED_SHA or digest != json.loads(LOCK.read_text())["models"]["proposed"]["sha256"]:
        raise RuntimeError("Proposed checkpoint does not match the locked hash")
    assert_development(development_protocol())
    saved = json.loads((OUT / "pilot_report.json").read_text())
    tuned_path = OUT / "candidate_step250.pt"
    tuned = torch.load(tuned_path, map_location="cpu", weights_only=True)
    final = torch.load(OUT / "candidate.pt", map_location="cpu", weights_only=True)
    if tuned.get("step") != 250 or final.get("step") != 250:
        raise RuntimeError("the saved student is not the 250-step checkpoint")
    max_diff = max((tuned["trainable"][key] - final["trainable"][key]).abs().max().item() for key in tuned["trainable"])
    if max_diff != 0:
        raise RuntimeError("candidate.pt differs from the 250-step checkpoint")
    proposed_state = torch.load(DISTILL / "proposed.pt", map_location="cpu", weights_only=True)["trainable"]
    partitions = choose_families()
    dev_rows = family_rows(partitions["internal_dev"])
    edges = json.loads(TERTILES.read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    pairs = load_pair_table({row["spin_id"] for row in dev_rows})
    windows = collect_windows(dev_rows, pairs, low, high)
    if len(windows) != saved["dev_windows"]:
        raise RuntimeError("the internal-dev window count changed")
    device = torch.device("cuda:0")
    model = load_student(device).eval()
    crops, proposed_features = cache_views(dev_rows, model, device)
    frozen = BlockStudent().to(device).eval()
    frozen_features = encode_tables(frozen, dev_rows, crops, device)
    proposed_structure = structure_report(proposed_features, dev_rows, pairs, low, high)
    frozen_structure = structure_report(frozen_features, dev_rows, pairs, low, high)
    proposed_direction = family_direction(proposed_features, proposed_features, windows, saved["tau_fine"], saved["tau_coarse"])
    proposed_pool = pooled(proposed_features, proposed_features, windows, saved["tau_fine"], saved["tau_coarse"])
    frozen_d5 = float(np.mean([row["d5"] for row in frozen_structure["distances"].values()]))
    results = {}
    any_pass = False
    for alpha in ALPHAS:
        model.load_trainable(mix_state(proposed_state, tuned["trainable"], alpha))
        model.eval()
        table = encode_tables(model, dev_rows, crops, device)
        structure = structure_report(table, dev_rows, pairs, low, high)
        direction = family_direction(proposed_features, table, windows, saved["tau_fine"], saved["tau_coarse"])
        pool = pooled(proposed_features, table, windows, saved["tau_fine"], saved["tau_coarse"])
        gains = {key: relative_gain(column(proposed_direction, key), column(direction, key)) for key in B_KEYS}
        distances = {key: float(np.mean([row[key] for row in structure["distances"].values()])) for key in ("d5", "p95", "d90")}
        d5 = ratio_upper(column(proposed_structure["distances"], "d5"), column(structure["distances"], "d5"))
        p95 = ratio_upper(column(proposed_structure["distances"], "p95"), column(structure["distances"], "p95"))
        preserved = preservation_point(structure, proposed_structure, frozen_structure)
        coarse_mean = pool["coarse_mean"] - pool["proposed_coarse_mean"]
        coarse_p90 = pool["coarse_p90"] - pool["proposed_coarse_p90"]
        coverage_ok = pool["new_miss_rate"] is not None and pool["new_miss_rate"] <= 0.02 and coarse_mean <= 2.0 and coarse_p90 <= 2.0
        b_ok = all(gains[key]["passed"] for key in B_KEYS)
        speed_ok = all(gains[key]["passed"] for key in SPEED_KEYS)
        a_ok = d5["upper95_one_sided"] <= 1.02 and p95["upper95_one_sided"] <= 1.02 and distances["d5"] <= 0.95 * frozen_d5
        passed = bool(b_ok and speed_ok and a_ok and preserved["passed"] and coverage_ok)
        any_pass = any_pass or passed
        results[str(alpha)] = {
            "alpha": alpha,
            "distances": distances,
            "d5_ratio": d5,
            "p95_ratio": p95,
            "gains": gains,
            "preservation": preserved,
            "rank": structure["rank"],
            "coverage": {"new_miss_rate": pool["new_miss_rate"], "coarse_mean_delta": coarse_mean, "coarse_p90_delta": coarse_p90, "passed": coverage_ok},
            "gates": {"a": a_ok, "b": b_ok, "speed": speed_ok, "preservation": preserved["passed"], "coverage": coverage_ok, "passed": passed},
        }
        print(json.dumps({"alpha": alpha, "passed": passed, "d5": distances["d5"], "gates": results[str(alpha)]["gates"]}), flush=True)
    retrieval = None
    if any_pass:
        sequences = list_sequences()
        core_rows = []
        core_images = []
        for sequence in sequences:
            if int(sequence["category"]) not in DEV_CATEGORIES or int(sequence["session"]) not in (DEV_GALLERY_SESSION, *DEV_QUERY_SESSIONS):
                raise RuntimeError("a CORe50 sequence left development")
            for path in sequence["paths"]:
                core_rows.append({"frame": f"s{sequence['session']}/{sequence['object_id']}/{path.stem}", "object_id": sequence["object_id"], "session": int(sequence["session"]), "category": int(sequence["category"])})
                core_images.append(load_frame(path))
        model.load_trainable(proposed_state)
        model.eval()
        proposed_core = encode_list(model, device, core_images)
        core_features = {"proposed": {row["frame"]: proposed_core[index] for index, row in enumerate(core_rows)}}
        retrieval = {}
        for alpha, row in results.items():
            if not row["gates"]["passed"]:
                continue
            model.load_trainable(mix_state(proposed_state, tuned["trainable"], row["alpha"]))
            model.eval()
            encoded = encode_list(model, device, core_images)
            features = {item["frame"]: encoded[index] for index, item in enumerate(core_rows)}
            proposed_scores = retrieval_by_object(core_features["proposed"], core_rows)
            mixed_scores = retrieval_by_object(features, core_rows)
            retrieval[alpha] = {
                "mAP": paired_interval({key: value["mAP"] for key, value in proposed_scores.items()}, {key: value["mAP"] for key, value in mixed_scores.items()}),
                "recall_at_1": paired_interval({key: value["recall_at_1"] for key, value in proposed_scores.items()}, {key: value["recall_at_1"] for key, value in mixed_scores.items()}),
            }
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection_before:
        raise RuntimeError("selection.json changed")
    report = {
        "method": "parameter interpolation",
        "alphas": list(ALPHAS),
        "trained": False,
        "core50_evaluated": False,
        "checkpoint": "candidate_step250.pt",
        "candidate_pt_is_step250": True,
        "earlier_checkpoints_saved": False,
        "tau_fine": saved["tau_fine"],
        "tau_coarse": saved["tau_coarse"],
        "dev_windows": len(windows),
        "proposed_distances": {key: float(np.mean([row[key] for row in proposed_structure["distances"].values()])) for key in ("d5", "p95", "d90")},
        "frozen_d5": frozen_d5,
        "frozen_rank": frozen_structure["rank"],
        "proposed_pool": {"new_miss_rate": proposed_pool["new_miss_rate"], "coarse_mean": proposed_pool["coarse_mean"], "coarse_p90": proposed_pool["proposed_coarse_p90"]},
        "results": results,
        "retrieval": retrieval,
        "any_passed": any_pass,
        "seconds": time.perf_counter() - started,
    }
    write_json(OUT / "wise_ft.json", report)
    print(json.dumps({"stage": "done", "any_passed": any_pass}), flush=True)


if __name__ == "__main__":
    main()
