"""Learn a 16-tap readout from the frozen CLS sequence.

The teacher is the existing centered quadratic representation. No backbone
update, no sweep, and no validation, CORe50, test, or DAVIS evaluation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import readout_data as pilot  # noqa: E402
from smoothie.engine.quadratic_target import WIDTH, consecutive_runs, quadratic_sequence  # noqa: E402
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.metrics.common import l2_normalize_rows  # noqa: E402
from smoothie.models.temporal_readout import CENTER, TemporalReadout, quadratic_center_weights  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "temporal_readout"
RECORDS = ROOT / "outputs" / "abo_prep" / "spin_records.jsonl"
GROUPS = ROOT / "outputs" / "abo_prep" / "split.json"
STEPS = 100
LR = 1e-2
METHODS = ("frozen", "moving_average", "quadratic", "learned")


def _plain(value):
    return pilot._plain(value)


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        return np.zeros_like(vector)
    return vector / norm


def product_types() -> dict[str, str]:
    found = {}
    with RECORDS.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("split") == "train" and record.get("status") == "ok" and record.get("product_type"):
                found[record["spin_id"]] = record["product_type"]
    return found


def object_split(split: dict) -> dict:
    groups = json.loads(GROUPS.read_text())["groups"]
    catalog = set(split["fit_spins"]) | set(split["holdout_spins"])
    listing_owners: dict[str, set[str]] = {}
    shared_group = 0
    sizes: dict[int, int] = {}
    for group in groups:
        spins = set(group["spin_ids"])
        hit = spins & catalog
        if not hit:
            continue
        sizes[len(group["spin_ids"])] = sizes.get(len(group["spin_ids"]), 0) + 1
        if spins & set(split["fit_spins"]) and spins & set(split["holdout_spins"]):
            shared_group += 1
        for listing in group.get("listing_ids") or []:
            listing_owners.setdefault(listing, set()).update(hit)
    shared_listing = sum(
        1 for spins in listing_owners.values() if spins & set(split["fit_spins"]) and spins & set(split["holdout_spins"])
    )
    return {
        "group_sizes": sizes,
        "spin_disjoint": len(set(split["fit_spins"]) & set(split["holdout_spins"])) == 0,
        "shared_groups": shared_group,
        "shared_listings": shared_listing,
        "object_disjoint": shared_group == 0 and shared_listing == 0,
    }


def frame_windows(unit: np.ndarray, azimuths: np.ndarray) -> dict[int, dict]:
    """16-frame window assigned to each frame by the quadratic rule."""
    assigned = {}
    for run in consecutive_runs(azimuths):
        if len(run) < WIDTH:
            continue
        local_unit = unit[run]
        local_quadratic = quadratic_sequence(local_unit)
        for local, index in enumerate(run):
            start = min(max(0, local - CENTER), len(run) - WIDTH)
            window = local_unit[start : start + WIDTH]
            assigned[int(index)] = {
                "window": window,
                "centered": start == local - CENTER,
                "frozen": local_unit[local],
                "moving_average": _unit(window.mean(axis=0)),
                "quadratic": _unit(local_quadratic[local]),
            }
    return assigned


def collect(cache: dict, spins: list[str]) -> dict[str, dict[int, dict]]:
    packed = {}
    for spin_id in spins:
        pack = cache[spin_id]
        packed[spin_id] = frame_windows(pack["unit"].astype(np.float64), pack["azimuths"])
    return packed


def centered_batch(packed: dict[str, dict[int, dict]]) -> tuple[np.ndarray, np.ndarray]:
    windows = []
    targets = []
    for frames in packed.values():
        for frame in frames.values():
            if not frame["centered"]:
                continue
            windows.append(frame["window"])
            targets.append(frame["quadratic"])
    if not windows:
        raise RuntimeError("no centered 16-frame windows")
    return np.stack(windows).astype(np.float32), np.stack(targets).astype(np.float32)


def apply_learned(frame: dict, weights: np.ndarray) -> np.ndarray:
    return _unit(weights @ frame["window"])


def representations(packed: dict[str, dict[int, dict]], weights: np.ndarray, centered_only: bool) -> dict[str, dict[str, np.ndarray]]:
    output = {spin_id: {} for spin_id in packed}
    for spin_id, frames in packed.items():
        for index, frame in frames.items():
            if centered_only and not frame["centered"]:
                continue
            output[spin_id][index] = {
                "frozen": frame["frozen"],
                "moving_average": frame["moving_average"],
                "quadratic": frame["quadratic"],
                "learned": apply_learned(frame, weights),
            }
    return output


def teacher_cosine(packed: dict[str, dict[int, dict]], weights: np.ndarray) -> dict:
    values = []
    for frames in packed.values():
        for frame in frames.values():
            if not frame["centered"]:
                continue
            values.append(float(np.dot(apply_learned(frame, weights), frame["quadratic"])))
    return {"mean_cosine": float(np.mean(values)), "n_frames": len(values)}


def pair_distance(reps: dict[str, dict], catalog: dict, spins: list[str]) -> dict:
    means = []
    count = 0
    for spin_id in spins:
        local = reps[spin_id]
        distances = []
        azimuth_index = {int(azimuth): index for index, azimuth in enumerate(catalog[spin_id]["azimuths"])}
        for left, right in catalog[spin_id]["near"]:
            left_index = azimuth_index.get(int(left))
            right_index = azimuth_index.get(int(right))
            if left_index is None or right_index is None:
                continue
            if left_index not in local or right_index not in local:
                continue
            distances.append(float(1.0 - np.dot(local[left_index], local[right_index])))
        if not distances:
            continue
        means.append(float(np.mean(distances)))
        count += len(distances)
    return {"mean": None if not means else float(np.mean(means)), "n_spins": len(means), "n_pairs": count}


def endpoint_distance(cache: dict, reps: dict[str, dict], spins: list[str]) -> dict:
    values = []
    for spin_id in spins:
        azimuths = cache[spin_id]["azimuths"]
        local = reps[spin_id]
        for run in consecutive_runs(azimuths):
            if len(run) < WIDTH:
                continue
            for start in range(0, len(run) - WIDTH + 1):
                left = int(run[start])
                right = int(run[start + WIDTH - 1])
                if left not in local or right not in local:
                    continue
                values.append(float(1.0 - np.dot(local[left], local[right])))
    return {"mean": None if not values else float(np.mean(values)), "n_windows": len(values)}


def category_gap(reps: dict[str, dict], cache: dict, spins: list[str], types: dict[str, str]) -> dict:
    vectors = []
    labels = []
    for spin_id in spins:
        frames = sorted(reps[spin_id])
        if not frames or spin_id not in types:
            continue
        vectors.append(reps[spin_id][frames[len(frames) // 2]])
        labels.append(types[spin_id])
    within = []
    between = []
    for left in range(len(labels)):
        for right in range(left + 1, len(labels)):
            value = float(np.dot(vectors[left], vectors[right]))
            if labels[left] == labels[right]:
                within.append(value)
            else:
                between.append(value)
    return {
        "gap": None if not within or not between else float(np.mean(within) - np.mean(between)),
        "within_cosine": None if not within else float(np.mean(within)),
        "between_cosine": None if not between else float(np.mean(between)),
        "n_within": len(within),
        "n_between": len(between),
        "n_spins": len(labels),
    }


def stack_method(reps: dict[str, dict], spins: list[str], method: str) -> np.ndarray:
    rows = [reps[spin_id][index][method] for spin_id in spins for index in sorted(reps[spin_id])]
    return np.stack(rows)


def score_method(name: str, reps: dict, cache: dict, catalog: dict, spins: list[str], types: dict[str, str]) -> dict:
    method_reps = {spin_id: {index: vectors[name] for index, vectors in frames.items()} for spin_id, frames in reps.items()}
    stacked = stack_method(reps, spins, name)
    collapse = collapse_stats(stacked)
    return {
        "d5": pair_distance(method_reps, catalog, spins),
        "endpoint": endpoint_distance(cache, method_reps, spins),
        "effective_rank": collapse["effective_rank"],
        "mean_variance": collapse["mean_variance"],
        "category": category_gap(method_reps, cache, spins, types),
        "n_frames": int(len(stacked)),
    }


def train(windows: np.ndarray, targets: np.ndarray) -> dict:
    torch.manual_seed(pilot.SEED)
    model = TemporalReadout()
    optimizer = torch.optim.Adam([model.weight], lr=LR)
    inputs = torch.tensor(windows)
    target = torch.tensor(targets)
    analytical = quadratic_center_weights()
    history = []
    for step in range(1, STEPS + 1):
        predicted = model(inputs)
        cosine = (predicted * target).sum(dim=-1).mean()
        loss = 1.0 - cosine
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 10 == 0 or step == STEPS:
            weights = model.weight.detach().numpy().astype(np.float64)
            weight_cosine = float(np.dot(weights, analytical) / (np.linalg.norm(weights) * np.linalg.norm(analytical)))
            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach()),
                    "train_cosine": float(cosine.detach()),
                    "weight_cosine_to_quadratic_filter": weight_cosine,
                    "n_negative_taps": int(np.sum(weights < 0)),
                }
            )
            print(
                f"step {step} loss {float(loss.detach()):.6f} cosine {float(cosine.detach()):.6f} "
                f"weight {weight_cosine:.4f}",
                flush=True,
            )
    return {"history": history, "weights": model.weight.detach().numpy().astype(np.float64)}


def catalog_view(catalog: dict, cache: dict, spins: list[str]) -> dict:
    view = {}
    for spin_id in spins:
        view[spin_id] = {
            "near": catalog[spin_id]["near"],
            "azimuths": cache[spin_id]["azimuths"],
        }
    return view


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    catalog = pilot.load_catalog()
    split = json.loads((pilot.SPLIT_DIR / "split.json").read_text())
    cache = pilot.teacher_cache(catalog, split)
    types = product_types()
    fit = collect(cache, split["fit_spins"])
    holdout = collect(cache, split["holdout_spins"])
    windows, targets = centered_batch(fit)
    print(f"fit centered windows {len(windows)}", flush=True)
    trained = train(windows, targets)
    weights = trained["weights"]
    init = np.zeros(WIDTH, dtype=np.float64)
    init[CENTER] = 1.0
    hold_catalog = catalog_view(catalog, cache, split["holdout_spins"])
    centered = representations(holdout, weights, centered_only=True)
    any_window = representations(holdout, weights, centered_only=False)
    init_cosine = teacher_cosine(holdout, init)
    learned_cosine = teacher_cosine(holdout, weights)
    centered_scores = {name: score_method(name, centered, cache, hold_catalog, split["holdout_spins"], types) for name in METHODS}
    endpoint_scores = {name: score_method(name, any_window, cache, hold_catalog, split["holdout_spins"], types)["endpoint"] for name in METHODS}
    reproduced = bool(learned_cosine["mean_cosine"] >= 0.99)
    frozen = centered_scores["frozen"]
    learned = centered_scores["learned"]
    quadratic = centered_scores["quadratic"]
    rank_ratio = None if not frozen["effective_rank"] else learned["effective_rank"] / frozen["effective_rank"]
    variance_ratio = None if not frozen["mean_variance"] else learned["mean_variance"] / frozen["mean_variance"]

    def _rel(left: float | None, right: float | None) -> float | None:
        if left is None or right is None or right == 0:
            return None
        return abs(left - right) / abs(right)

    quadratic_gap = {
        "d5": _rel(learned["d5"]["mean"], quadratic["d5"]["mean"]),
        "rank": _rel(learned["effective_rank"], quadratic["effective_rank"]),
        "variance": _rel(learned["mean_variance"], quadratic["mean_variance"]),
        "category_gap": _rel(learned["category"]["gap"], quadratic["category"]["gap"]),
    }
    matches_quadratic = bool(quadratic_gap["d5"] is not None and max(quadratic_gap.values()) <= 0.05)
    category_kept = bool(learned["category"]["gap"] is not None and learned["category"]["gap"] > 0)
    centered_utility = bool(
        matches_quadratic
        and rank_ratio is not None
        and rank_ratio >= 0.90
        and variance_ratio is not None
        and variance_ratio >= 0.90
        and category_kept
    )
    learned_endpoint = endpoint_scores["learned"]["mean"]
    quadratic_endpoint = endpoint_scores["quadratic"]["mean"]
    endpoint_ratio = None if not quadratic_endpoint else learned_endpoint / quadratic_endpoint
    endpoint_kept = bool(endpoint_ratio is not None and endpoint_ratio >= 0.90)
    result = {
        "method": "16-tap temporal readout on frozen DINOv2 CLS",
        "purpose": "check whether self-supervision can learn a useful smooth sequence readout, not whether it beats quadratic",
        "training": {
            "steps": STEPS,
            "lr": LR,
            "optimizer": "Adam",
            "weight_decay": 0.0,
            "loss": "mean cosine distance to the centered quadratic representation",
            "initialization": "identity at the current frame",
            "parameters": WIDTH,
            "n_fit_windows": int(len(windows)),
            "backbone_updated": False,
        },
        "split": object_split(split),
        "history": trained["history"],
        "weights": {
            "identity": init.tolist(),
            "learned": weights.tolist(),
            "quadratic_filter": quadratic_center_weights().tolist(),
        },
        "teacher": {
            "init_holdout_cosine": init_cosine,
            "learned_holdout_cosine": learned_cosine,
            "reproduced": reproduced,
            "threshold": 0.99,
        },
        "holdout_centered": centered_scores,
        "endpoint_any_16_frame_window": endpoint_scores,
        "endpoint_definition": "cosine distance between the first and last frame of each contiguous 16-frame block. Centered D(5°), rank, variance, and category use only frames whose window is centered, so every method sees the same sixteen inputs and the learned taps stay on the current frame.",
        "utility_vs_frozen": {
            "rank_ratio": rank_ratio,
            "variance_ratio": variance_ratio,
            "category_gap_positive": category_kept,
            "relative_gap_vs_quadratic": quadratic_gap,
            "centered_utility_maintained": centered_utility,
            "endpoint_ratio_vs_quadratic": endpoint_ratio,
            "endpoint_maintained": endpoint_kept,
        },
        "use_as_sequence_baseline": bool(reproduced and centered_utility),
        "baseline_scope": "centered 16-frame readout. A single filter does not keep the 16-frame endpoint distance, because both ends of a short run are assigned the same window and one filter has one output.",
        "next_step": "CORe50 development on the centered readout only" if reproduced and centered_utility else None,
        "core50_development_run": False,
        "official_checkpoints_modified": False,
    }
    (OUT / "pilot.json").write_text(json.dumps(_plain(result), indent=2) + "\n")
    print(
        json.dumps(
            _plain(
                {
                    "reproduced": reproduced,
                    "cosine": learned_cosine["mean_cosine"],
                    "centered_utility": centered_utility,
                    "endpoint_kept": endpoint_kept,
                    "baseline": result["use_as_sequence_baseline"],
                    "d5": {name: centered_scores[name]["d5"]["mean"] for name in METHODS},
                }
            ),
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
