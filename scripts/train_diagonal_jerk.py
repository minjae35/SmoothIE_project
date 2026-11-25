"""Positive per-dimension weights on cached Frozen+5-shift features.

The encoder stays frozen. One Adam run uses the existing feature-optimization
settings. The objective is jerk. The other locked bars are hinges. Optimized
targets are not used.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import bin_of, family_rows, load_pair_table  # noqa: E402
from distill_target_features import score_candidate  # noqa: E402
from eval_fourier_proposed import contrast, family_scores  # noqa: E402
from eval_temporal_cache import load_proposed  # noqa: E402
from optimize_target_features import GATE_WEIGHT, LR, angle, rank_and_variance  # noqa: E402
from pilot_second_order import TERTILES, collect_windows, column, ratio_upper, structure_report  # noqa: E402
from pilot_smooth_distill import train_views  # noqa: E402
from pilot_whole_partial import load_manifest  # noqa: E402
from smoothie.data.abo import ROI_AZIMUTHS  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "diagonal_jerk"
TEACHER = ROOT / "outputs" / "smoothie_analysis" / "smooth_distill" / "teacher_features.npz"
TARGETS = ROOT / "outputs" / "smoothie_analysis" / "target_distill" / "train_targets.npz"
SHIFTS = ROOT / "outputs" / "smoothie_analysis" / "frozen_5shift" / "shift_features.npz"
SHIFT_REPORT = ROOT / "outputs" / "smoothie_analysis" / "frozen_5shift" / "report.json"
PROTOCOL = ROOT / "outputs" / "smoothie_analysis" / "metric_validity" / "protocol.json"
SELECTION = ROOT / "outputs" / "smoothie_train" / "selection.json"
README = ROOT / "README.md"
VJEPA = ROOT / "outputs" / "smoothie_analysis" / "vjepa_b" / "features.npz"
LO = 0.8
HI = 1.25
STEPS = 100
CLIP = 1.0
BUDGET_SECONDS = 20 * 60


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def plain(value):
        if isinstance(value, dict):
            return {str(key): plain(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        return value

    path.write_text(json.dumps(plain(payload), indent=2) + "\n")


def weights_of(raw: torch.Tensor) -> torch.Tensor:
    return LO + (HI - LO) * torch.sigmoid(raw)


def apply_weight(features: np.ndarray, weight: np.ndarray) -> np.ndarray:
    scaled = features * weight.reshape(*([1] * (features.ndim - 1)), -1)
    return scaled / np.maximum(np.linalg.norm(scaled, axis=-1, keepdims=True), 1e-12)


def five_average(raw: np.ndarray) -> np.ndarray:
    unit = raw / np.maximum(np.linalg.norm(raw, axis=-1, keepdims=True), 1e-12)
    mean = unit.mean(axis=2)
    return mean / np.maximum(np.linalg.norm(mean, axis=-1, keepdims=True), 1e-12)


def preservation(candidate: dict, proposed: dict, frozen: dict) -> dict:
    rank = candidate["rank"]["normalized_effective_rank"] / frozen["rank"]["normalized_effective_rank"]
    variance = candidate["rank"]["mean_variance"] / frozen["rank"]["mean_variance"]
    keys = [key for key, row in candidate["distances"].items() if row["d90"] is not None and frozen["distances"].get(key, {}).get("d90") is not None]
    d90 = float(np.mean([candidate["distances"][key]["d90"] for key in keys])) / float(np.mean([frozen["distances"][key]["d90"] for key in keys]))
    within = float(np.mean(list(candidate["within_family_variance"].values()))) / float(np.mean(list(proposed["within_family_variance"].values())))
    passed = bool(rank >= 0.90 and variance >= 0.90 and 0.90 <= d90 <= 1.10 and within >= 0.90)
    return {"rank_ratio": rank, "variance_ratio": variance, "d90_ratio": d90, "d90_families": len(keys), "within_ratio": within, "passed": passed}


def official_score(candidate: dict, proposed: dict, frozen: dict, rows, pairs, low: float, high: float, windows) -> dict:
    print(json.dumps({"stage": "score_structure"}), flush=True)
    proposed_structure = structure_report(proposed, rows, pairs, low, high)
    structure = structure_report(candidate, rows, pairs, low, high)
    frozen_structure = structure_report(frozen, rows, pairs, low, high)
    current = family_scores(proposed, candidate, windows, lambda _window: True)
    baseline = family_scores(proposed, proposed, windows, lambda _window: True)

    def col(scored, key):
        return {family: values[key] for family, values in scored.items()}

    direction = {
        "excess": contrast(col(baseline, "excess"), col(current, "excess")),
        "paired": contrast(col(baseline, "paired"), col(current, "paired")),
        "jerk": contrast(col(baseline, "jerk"), col(current, "jerk")),
    }
    kept = preservation(structure, proposed_structure, frozen_structure)
    d5 = ratio_upper(column(proposed_structure["distances"], "d5"), column(structure["distances"], "d5"))
    p95 = ratio_upper(column(proposed_structure["distances"], "p95"), column(structure["distances"], "p95"))
    windows_scored = int(sum(row["n"] for row in current.values()))
    passed = bool(
        d5["upper95_one_sided"] <= 1.02
        and p95["upper95_one_sided"] <= 1.02
        and direction["excess"]["passes_10"]
        and direction["paired"]["passes_10"]
        and direction["jerk"]["passes_10"]
        and kept["passed"]
        and windows_scored == len(windows)
        and kept["d90_families"] == sum(row["d90"] is not None for row in frozen_structure["distances"].values())
    )
    return {
        "windows_scored": windows_scored,
        "d5": d5,
        "p95": p95,
        "direction": direction,
        "preservation": kept,
        "jerk_mean": float(np.mean([row["jerk"] for row in current.values()])),
        "passed": passed,
    }


def compact(score: dict) -> dict:
    return {
        "passed": score["passed"],
        "windows": score["windows_scored"],
        "d5_upper": score["d5"]["upper95_one_sided"],
        "p95_upper": score["p95"]["upper95_one_sided"],
        "excess": score["direction"]["excess"]["relative"],
        "excess_hi": score["direction"]["excess"]["ci95"][1],
        "fixed_excess": score["direction"]["paired"]["relative"],
        "fixed_excess_hi": score["direction"]["paired"]["ci95"][1],
        "jerk": score["direction"]["jerk"]["relative"],
        "jerk_hi": score["direction"]["jerk"]["ci95"][1],
        "jerk_mean": score["jerk_mean"],
        "rank_ratio": score["preservation"]["rank_ratio"],
        "variance_ratio": score["preservation"]["variance_ratio"],
        "d90_ratio": score["preservation"]["d90_ratio"],
        "d90_families": score["preservation"]["d90_families"],
        "within_ratio": score["preservation"]["within_ratio"],
    }


def core50_retrieval(weight: np.ndarray, device: torch.device) -> dict:
    from analyze_core50_trajectory import load_frame
    from cache_anchor_motion import paired_interval, retrieval_by_object
    from pilot_second_order import load_student
    from pilot_smooth_distill import BlockStudent, encode_units
    from readout_data import list_sequences
    from smoothie.data.core50 import DEV_CATEGORIES, DEV_GALLERY_SESSION, DEV_QUERY_SESSIONS, assert_development, development_protocol

    assert_development(development_protocol())
    rows = []
    images = []
    allowed = {DEV_GALLERY_SESSION, *DEV_QUERY_SESSIONS}
    for sequence in list_sequences():
        if int(sequence["category"]) not in DEV_CATEGORIES or int(sequence["session"]) not in allowed:
            raise RuntimeError("a CORe50 sequence left development")
        for path in sequence["paths"]:
            rows.append({"frame": f"s{sequence['session']}/{sequence['object_id']}/{path.stem}", "object_id": sequence["object_id"], "session": int(sequence["session"]), "category": int(sequence["category"])})
            images.append(load_frame(path))
    frozen = BlockStudent().to(device).eval()
    proposed = load_student(device).eval()
    five = []
    proposed_rows = []
    for start in range(0, len(images), 64):
        chunk = images[start : start + 64]
        five.append(encode_units(frozen, device, chunk, True))
        proposed_rows.append(encode_units(proposed, device, chunk, False))
    del frozen, proposed
    torch.cuda.empty_cache()
    encoded = {"proposed": np.concatenate(proposed_rows), "weighted": apply_weight(np.concatenate(five), weight)}
    features = {name: {row["frame"]: encoded[name][index] for index, row in enumerate(rows)} for name in encoded}
    scored = {name: retrieval_by_object(features[name], rows) for name in features}

    def column_of(name: str, metric: str) -> dict[str, float]:
        return {key: value[metric] for key, value in scored[name].items()}

    contrast_rows = {metric: paired_interval(column_of("proposed", metric), column_of("weighted", metric)) for metric in ("mAP", "recall_at_1")}
    means = {name: {metric: float(np.mean([row[metric] for row in values.values()])) for metric in ("mAP", "recall_at_1")} for name, values in scored.items()}
    passed = bool(contrast_rows["mAP"]["lower95_one_sided"] > -0.002 and contrast_rows["recall_at_1"]["lower95_one_sided"] > -0.005)
    return {"means": means, "weighted_minus_proposed": contrast_rows, "passed": passed, "frames": len(images), "split": "development"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"stage": "start"}), flush=True)
    started = time.perf_counter()
    selection_before = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    readme_before = (README.stat().st_mtime, README.stat().st_size)
    if LR != 1e-4 or GATE_WEIGHT != 1000.0:
        raise RuntimeError("the fixed feature-optimization settings changed")
    manifest = load_manifest()
    confirmation = set(json.loads(PROTOCOL.read_text())["protocol"]["confirmation_split"]["families"])
    views = train_views(manifest)
    if {view["family"] for view in views} & confirmation or {view["family"] for view in views} & set(manifest["internal_holdout_families"]):
        raise RuntimeError("train views overlap internal-dev or the confirmation split")
    teacher = np.load(TEACHER)
    if teacher["teacher"].shape != (len(views), 768):
        raise RuntimeError("the 5-shift cache does not match the train views")
    targets = np.load(TARGETS)
    rows = family_rows(list(manifest["families"]))
    if [str(item) for item in targets["spins"]] != [row["spin_id"] for row in rows]:
        raise RuntimeError("optimized-target spins are not the train view order")
    spin_row = {row["spin_id"]: index for index, row in enumerate(rows)}
    view_index = {(view["spin_id"], int(view["azimuth"])): index for index, view in enumerate(views)}
    edges = json.loads(Path(TERTILES).read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    pairs = load_pair_table(set(spin_row))
    covered = [window for window in collect_windows(rows, pairs, low, high) if all((window["spin_id"], int(slot) % 72) in view_index for slot in window["slots"][:5])]
    print(json.dumps({"stage": "indexed", "views": len(views), "windows": len(covered)}), flush=True)
    if len(covered) < 2:
        raise RuntimeError("the 5-shift cache does not cover train windows")
    proposed_bank = np.array(targets["proposed"], dtype=np.float32, copy=True)
    frozen_bank = np.array(targets["frozen"], dtype=np.float32, copy=True)
    five = np.array(teacher["teacher"], dtype=np.float32, copy=True)
    five /= np.maximum(np.linalg.norm(five, axis=1, keepdims=True), 1e-12)
    proposed_flat = np.stack([proposed_bank[spin_row[view["spin_id"]], int(view["azimuth"])] for view in views])
    frozen_flat = np.stack([frozen_bank[spin_row[view["spin_id"]], int(view["azimuth"])] for view in views])
    proposed_table = {(view["spin_id"], int(view["azimuth"])): proposed_flat[index] for index, view in enumerate(views)}
    frozen_table = {(view["spin_id"], int(view["azimuth"])): frozen_flat[index] for index, view in enumerate(views)}

    def table_of(array: np.ndarray) -> dict:
        return {(view["spin_id"], int(view["azimuth"])): array[index] for index, view in enumerate(views)}

    print(json.dumps({"stage": "tables", "five": list(five.shape), "proposed": list(proposed_flat.shape)}), flush=True)
    baseline = official_score(table_of(five), proposed_table, frozen_table, rows, pairs, low, high, covered)
    print(json.dumps({"stage": "baseline", **compact(baseline)}), flush=True)
    device = torch.device("cuda:0")
    features = torch.tensor(five, device=device)
    proposed_features = torch.tensor(proposed_flat, device=device)
    window_index = torch.tensor([[view_index[(window["spin_id"], int(slot) % 72)] for slot in window["slots"][:5]] for window in covered], device=device)
    present = sorted({window["family"] for window in covered})
    family_of = {name: index for index, name in enumerate(present)}
    family_index = torch.tensor([family_of[window["family"]] for window in covered], device=device)
    family_weight = (1.0 / torch.bincount(family_index).float()[family_index]) / len(present)
    small_pairs = []
    long_pairs = []
    for row in rows:
        spin = row["spin_id"]
        for (left, right), pair in pairs[spin].items():
            if left in ROI_AZIMUTHS or right in ROI_AZIMUTHS or bin_of(pair, low, high) != "small":
                continue
            if (spin, left) not in view_index or (spin, right) not in view_index:
                continue
            small_pairs.append((view_index[(spin, left)], view_index[(spin, right)], row["family"]))
        for azimuth in range(72):
            other = (azimuth + 18) % 72
            if azimuth in ROI_AZIMUTHS or other in ROI_AZIMUTHS:
                continue
            if (spin, azimuth) not in view_index or (spin, other) not in view_index:
                continue
            long_pairs.append((view_index[(spin, azimuth)], view_index[(spin, other)], row["family"]))
    small_families = sorted({item[2] for item in small_pairs})
    small_pos = {name: index for index, name in enumerate(small_families)}
    small_index = torch.tensor([[small_pos[item[2]], item[0], item[1]] for item in small_pairs], device=device)
    long_families = sorted({item[2] for item in long_pairs})
    long_pos = {name: index for index, name in enumerate(long_families)}
    long_index = torch.tensor([[long_pos[item[2]], item[0], item[1]] for item in long_pairs], device=device)
    with torch.no_grad():
        proposed_points = F.normalize(proposed_features[window_index], dim=-1)
        proposed_coarse = angle(proposed_points[:, 2] - proposed_points[:, 0], proposed_points[:, 4] - proposed_points[:, 2])
        proposed_lengths = (proposed_points[:, 1:] - proposed_points[:, :-1]).norm(dim=-1).clamp_min(1e-6)
        proposed_fine = angle(proposed_points[:, 2] - proposed_points[:, 1], proposed_points[:, 3] - proposed_points[:, 2])
        proposed_excess = ((torch.relu(proposed_fine - 0.5 * proposed_coarse) * family_weight).sum()).detach()
        proposed_paired = proposed_excess
        frozen_rank, frozen_variance = rank_and_variance(F.normalize(torch.tensor(frozen_flat, device=device), dim=-1))
        frozen_d90_values = []
        for name in long_families:
            mask = [item[2] == name for item in long_pairs]
            choose = [index for index, flag in enumerate(mask) if flag]
            left = frozen_flat[np.array([long_pairs[index][0] for index in choose])]
            right = frozen_flat[np.array([long_pairs[index][1] for index in choose])]
            frozen_d90_values.append(float(np.mean(1.0 - np.sum(left * right, axis=1))))
        frozen_d90 = torch.tensor(float(np.mean(frozen_d90_values)), device=device)
    within_groups = []
    for name in sorted({view["family"] for view in views}):
        within_groups.append(torch.tensor([index for index, view in enumerate(views) if view["family"] == name], device=device))
    with torch.no_grad():
        proposed_within_mean = torch.stack([(proposed_features[group] - proposed_features[group].mean(dim=0)).square().sum(dim=-1).mean() for group in within_groups]).mean()
        proposed_d5 = []
        proposed_p95 = []
        proposed_small = 1.0 - (F.normalize(proposed_features[small_index[:, 1]], dim=-1) * F.normalize(proposed_features[small_index[:, 2]], dim=-1)).sum(dim=-1)
        for family_id in range(len(small_families)):
            values = proposed_small[small_index[:, 0] == family_id]
            proposed_d5.append(values.mean())
            proposed_p95.append(torch.quantile(values, 0.95))
        proposed_d5 = torch.stack(proposed_d5)
        proposed_p95 = torch.stack(proposed_p95)
    fraction = (1.0 - LO) / (HI - LO)
    raw = torch.nn.Parameter(torch.full((768,), float(torch.logit(torch.tensor(fraction))), device=device))
    with torch.no_grad():
        if float((weights_of(raw) - 1).abs().max()) > 1e-5:
            raise RuntimeError("weights do not start at one")
    optimizer = torch.optim.Adam([raw], lr=LR)

    def objective() -> torch.Tensor:
        unit = F.normalize(features * weights_of(raw), dim=-1)
        points = unit[window_index]
        chords = points[:, 1:] - points[:, :-1]
        lengths = chords.norm(dim=-1).clamp_min(1e-6)
        fine = angle(chords[:, 1], chords[:, 2])
        coarse = angle(points[:, 2] - points[:, 0], points[:, 4] - points[:, 2])
        excess = (torch.relu(fine - 0.5 * coarse) * family_weight).sum()
        paired = (torch.relu(fine - 0.5 * proposed_coarse) * family_weight).sum()
        jerk = ((lengths.log()[:, 2:] - 2 * lengths.log()[:, 1:-1] + lengths.log()[:, :-2]).abs().mean(dim=-1) * family_weight).sum()
        small_distance = 1.0 - (unit[small_index[:, 1]] * unit[small_index[:, 2]]).sum(dim=-1)
        d5_ratio = torch.stack([small_distance[small_index[:, 0] == family_id].mean() for family_id in range(len(small_families))]) / proposed_d5
        p95_ratio = torch.stack([torch.quantile(small_distance[small_index[:, 0] == family_id], 0.95) for family_id in range(len(small_families))]) / proposed_p95
        long_distance = 1.0 - (unit[long_index[:, 1]] * unit[long_index[:, 2]]).sum(dim=-1)
        d90_ratio = torch.stack([long_distance[long_index[:, 0] == family_id].mean() for family_id in range(len(long_families))]).mean() / frozen_d90
        current_rank, current_variance = rank_and_variance(unit)
        within_ratio = torch.stack([(unit[group] - unit[group].mean(dim=0)).square().sum(dim=-1).mean() for group in within_groups]).mean() / proposed_within_mean
        penalties = torch.stack([
            torch.relu(d5_ratio - 1.02).mean(),
            torch.relu(p95_ratio - 1.02).mean(),
            torch.relu(excess / proposed_excess - 0.90),
            torch.relu(paired / proposed_paired - 0.90),
            torch.relu(0.90 * frozen_rank - current_rank),
            torch.relu(0.90 * frozen_variance - current_variance),
            torch.relu(0.90 - d90_ratio) + torch.relu(d90_ratio - 1.10),
            torch.relu(0.90 - within_ratio),
        ])
        return jerk / baseline["jerk_mean"] + GATE_WEIGHT * penalties.square().sum()

    for step in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([raw], CLIP)
        optimizer.step()
        if step + 1 in {1, STEPS} or not torch.isfinite(loss):
            print(json.dumps({"stage": "step", "step": step + 1, "loss": float(loss.detach())}), flush=True)
        if not torch.isfinite(loss):
            raise RuntimeError("the jerk objective is not finite")
    with torch.no_grad():
        weight = weights_of(raw).detach().cpu().numpy().astype(np.float64)
    weighted = apply_weight(five, weight)
    trained = official_score(table_of(weighted), proposed_table, frozen_table, rows, pairs, low, high, covered)
    jerk_drop = (baseline["jerk_mean"] - trained["jerk_mean"]) / baseline["jerk_mean"]
    train_succeeded = bool(trained["passed"] and jerk_drop >= 0.10)
    print(json.dumps({"stage": "train", "succeeded": train_succeeded, "jerk_drop": jerk_drop, **compact(trained)}), flush=True)
    internal = None
    retrieval = None
    if train_succeeded and time.perf_counter() - started < BUDGET_SECONDS:
        shift = np.load(SHIFTS, allow_pickle=True)
        from cache_anchor_motion import choose_families

        dev_names = choose_families()["internal_dev"]
        dev_rows = family_rows(dev_names)
        dev_spins = [row["spin_id"] for row in dev_rows]
        if [str(item) for item in shift["spins"]] != dev_spins:
            raise RuntimeError("internal-dev 5-shift cache order changed")
        dev_edges = edges
        dev_pairs = load_pair_table(set(dev_spins))
        dev_windows = collect_windows(dev_rows, dev_pairs, low, high)
        if len(dev_windows) != 1199:
            raise RuntimeError("the internal-dev window count changed")
        proposed = load_proposed()
        cache = np.load(VJEPA, allow_pickle=True)
        frozen_cls = {(str(spin), int(azimuth)): np.asarray(vector, dtype=np.float64) for spin, azimuth, vector in zip(cache["spins"], cache["azimuths"], cache["frozen_cls"]) if str(spin) in set(dev_spins)}
        proposed_dev = {(row["spin_id"], azimuth): proposed[(row["spin_id"], azimuth)] for row in dev_rows for azimuth in range(72)}
        base = five_average(np.asarray(shift["raw"])).astype(np.float32)
        base_score = score_candidate(proposed_dev, base, frozen_cls, dev_rows, dev_pairs, low, high, dev_windows, dev_spins)
        prior = json.loads(SHIFT_REPORT.read_text())["score"]["d5"]["point"]
        if abs(base_score["d5"]["point"] - prior) > 1e-4:
            raise RuntimeError("reconstructed internal-dev 5-shift does not match the saved score")
        weighted_dev = apply_weight(base, weight).astype(np.float32)
        dev_score = score_candidate(proposed_dev, weighted_dev, frozen_cls, dev_rows, dev_pairs, low, high, dev_windows, dev_spins)
        proposed_score = score_candidate(proposed_dev, np.stack([proposed_dev[(spin, azimuth)] for spin in dev_spins for azimuth in range(72)]).reshape(len(dev_spins), 72, 768).astype(np.float32), frozen_cls, dev_rows, dev_pairs, low, high, dev_windows, dev_spins)
        internal = {"frozen_5shift": compact_dev(base_score), "weighted": compact_dev(dev_score), "proposed": compact_dev(proposed_score)}
        if dev_score["passed"] and time.perf_counter() - started < BUDGET_SECONDS:
            retrieval = core50_retrieval(weight, device)
    report = {
        "method": "positive per-dimension weights on Frozen+5-shift",
        "different_from_anchor_motion": "Anchor+Motion fits a 768x768 residual map to anchor distance and the feature's own three-step velocity. This learns 768 positive scales in [0.8, 1.25], initialized at 1, and minimizes jerk.",
        "encoder_updated": False,
        "target_distillation": False,
        "optimizer": {"name": "Adam", "lr": LR, "clip": CLIP, "gate_weight": GATE_WEIGHT, "steps": STEPS},
        "weight_bounds": [LO, HI],
        "train_windows_in_cache": len(covered),
        "train_windows_on_disk": 3049,
        "baseline": compact(baseline),
        "trained": compact(trained),
        "jerk_drop_versus_5shift": jerk_drop,
        "weight": {"min": float(weight.min()), "max": float(weight.max()), "mean": float(weight.mean())},
        "train_succeeded": train_succeeded,
        "internal_dev": internal,
        "retrieval": retrieval,
        "succeeded": bool(internal and internal["weighted"]["passed"] and retrieval and retrieval["passed"]),
        "seconds": time.perf_counter() - started,
    }
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection_before or (README.stat().st_mtime, README.stat().st_size) != readme_before:
        raise RuntimeError("selection.json or README.md changed")
    np.save(OUT / "weights.npy", weight)
    write_json(OUT / "report.json", report)
    print(json.dumps({"train_succeeded": train_succeeded, "seconds": round(report["seconds"], 1)}), flush=True)


def compact_dev(score: dict) -> dict:
    return {
        "passed": score["passed"],
        "windows": score["windows_scored"],
        "d5_upper": score["d5"]["upper95_one_sided"],
        "p95_upper": score["p95"]["upper95_one_sided"],
        "excess": score["direction"]["excess"]["relative"],
        "excess_hi": score["direction"]["excess"]["ci95"][1],
        "fixed_excess": score["direction"]["paired"]["relative"],
        "fixed_excess_hi": score["direction"]["paired"]["ci95"][1],
        "jerk": score["direction"]["jerk"]["relative"],
        "jerk_hi": score["direction"]["jerk"]["ci95"][1],
        "rank_ratio": score["preservation"]["rank_ratio"],
        "variance_ratio": score["preservation"]["variance_ratio"],
        "d90_ratio": score["preservation"]["d90_ratio"],
        "within_ratio": score["preservation"]["within_ratio"],
    }


if __name__ == "__main__":
    main()
