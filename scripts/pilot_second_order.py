"""500-step second-order pilot from the locked Proposed checkpoint.

The candidate keeps Proposed with an anchor, penalizes fine turns that exceed
half the coarse turn, and penalizes only the log ratio of neighboring steps.
The anchor-only control uses the same images, initialization, and budget.
No test split, DAVIS, or selection.json update.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import (  # noqa: E402
    PROPOSED_SHA,
    SEED,
    choose_families,
    encode_list,
    family_rows,
    load_pair_table,
    local_distances,
    motion_windows,
    paired_interval,
    retrieval_by_object,
    sha256,
    within_family_variance,
)
from pilot_smooth_distill import CLIP, LR, WEIGHT_DECAY, BlockStudent  # noqa: E402
from pilot_whole_partial import SELECTION, frame_path, official_crop  # noqa: E402
from readout_data import list_sequences  # noqa: E402
from analyze_core50_trajectory import load_frame  # noqa: E402
from smoothie.data.abo import ROI_AZIMUTHS  # noqa: E402
from smoothie.data.core50 import DEV_CATEGORIES, DEV_GALLERY_SESSION, DEV_QUERY_SESSIONS, assert_development, development_protocol  # noqa: E402
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.metrics.trajectory import chord_floor, failure_speed, window_scores  # noqa: E402
from smoothie.models.second_order import combine_terms, second_order_terms  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "second_order"
DISTILL = ROOT / "outputs" / "smoothie_analysis" / "smooth_distill"
TERTILES = ROOT / "outputs" / "abo_prep" / "train_tertiles.json"
LOCK = ROOT / "configs" / "task3_final.json"
FROZEN_CORE = ROOT / "outputs" / "smoothie_analysis" / "core50_consecutive_cls.npz"
STEPS = 500
BATCH = 16
PROBE_BATCHES = 8
PRESERVATION_STEP = 250


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_plain(payload), indent=2) + "\n")


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def progress(stage: str, **extra) -> None:
    payload = {"stage": stage, **extra}
    write_json(OUT / "progress.json", payload)
    print(json.dumps(payload), flush=True)


def load_student(device: torch.device) -> BlockStudent:
    model = BlockStudent().to(device)
    state = torch.load(DISTILL / "proposed.pt", map_location="cpu", weights_only=True)
    model.load_trainable(state["trainable"])
    model.train()
    return model


def cache_views(rows: list[dict], model, device: torch.device) -> tuple[dict, dict]:
    crops = {}
    features = {}
    for row in rows:
        azimuths = [azimuth for azimuth in range(72) if frame_path(row["spin_id"], azimuth).exists()]
        images = [official_crop(row["spin_id"], azimuth, row["square"]) for azimuth in azimuths]
        vectors = encode_list(model, device, images)
        if vectors.shape != (len(azimuths), 768):
            raise RuntimeError("a cached spin is not 768-d")
        for azimuth, image, vector in zip(azimuths, images, vectors):
            crops[(row["spin_id"], azimuth)] = image
            features[(row["spin_id"], azimuth)] = vector.astype(np.float32)
        progress("cached_spin", spin=row["spin_id"], views=len(azimuths))
    return crops, features


def collect_windows(rows: list[dict], pairs: dict, low: float, high: float) -> list[dict]:
    windows = []
    for row in rows:
        windows.extend(motion_windows(row, pairs[row["spin_id"]], low, high))
    return windows


def schedule(count: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    cursor = 0
    pool = rng.permutation(count)
    picks = []
    for _step in range(STEPS):
        if cursor + BATCH > count:
            pool = rng.permutation(count)
            cursor = 0
        picks.append(pool[cursor : cursor + BATCH])
        cursor += BATCH
    return np.stack(picks)


def pack_batch(windows: list[dict], crops: dict, features: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    images = []
    targets = []
    valid = []
    for window in windows:
        slots = list(window["slots"][:5])
        far = (int(window["center"]) + 18) % 72
        far_ok = far not in ROI_AZIMUTHS and int(window["center"]) not in ROI_AZIMUTHS and (window["spin_id"], far) in crops
        if not far_ok:
            far = slots[0]
        for azimuth in slots + [slots[2], far]:
            images.append(crops[(window["spin_id"], azimuth)])
            targets.append(features[(window["spin_id"], azimuth)])
        valid.append(far_ok)
    return np.stack(images), np.stack(targets).astype(np.float32), np.asarray(valid, dtype=bool)


def terms_from_batch(model, device, images: np.ndarray, targets: np.ndarray, valid: np.ndarray) -> dict[str, torch.Tensor]:
    tensor = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).contiguous()
    encoded = model.encode_cls(normalize_uint8(tensor, device)).view(len(valid), 7, 768)
    reference = torch.tensor(targets, device=device).view(len(valid), 7, 768)
    return second_order_terms(encoded[:, :5], reference[:, :5], encoded[:, 5:], reference[:, 5:], torch.tensor(valid, device=device))


def flat_grad(model) -> torch.Tensor:
    pieces = [parameter.grad.detach().reshape(-1) for parameter in model.parameters() if parameter.requires_grad and parameter.grad is not None]
    if not pieces:
        raise RuntimeError("the probe produced no gradient")
    return torch.cat(pieces)


def grad_norm(model, loss: torch.Tensor) -> torch.Tensor:
    model.zero_grad(set_to_none=True)
    loss.backward(retain_graph=True)
    grad = flat_grad(model)
    model.zero_grad(set_to_none=True)
    return grad


def probe_weights(model, device, crops, features, windows, picks: np.ndarray) -> dict:
    norms = defaultdict(list)
    cosines = []
    for index in range(PROBE_BATCHES):
        batch = [windows[int(item)] for item in picks[index]]
        images, targets, valid = pack_batch(batch, crops, features)
        terms = terms_from_batch(model, device, images, targets, valid)
        named = {}
        for name in ("anchor", "direction", "speed", "keep", "far"):
            named[name] = grad_norm(model, terms[name])
            norms[name].append(float(named[name].norm()))
        denom = named["direction"].norm() * named["speed"].norm()
        cosines.append(float(torch.dot(named["direction"], named["speed"]) / denom) if float(denom) > 0 else None)
    mean_norm = {name: float(np.mean(values)) for name, values in norms.items()}
    if not np.isfinite(mean_norm["direction"]) or mean_norm["direction"] < 1e-8:
        return {"ok": False, "reason": "direction_gradient_missing", "grad_norm": mean_norm, "cosine": cosines}
    weights = {
        "anchor": 1.0,
        "direction": 1.0,
        "speed": mean_norm["direction"] / mean_norm["speed"] if mean_norm["speed"] > 1e-8 else 0.0,
        "keep": 1.0,
        "far": 1.0,
    }
    batch = [windows[int(item)] for item in picks[0]]
    images, targets, valid = pack_batch(batch, crops, features)
    before = terms_from_batch(model, device, images, targets, valid)
    before_values = {name: float(before[name].detach()) for name in ("direction", "speed", "anchor")}
    backup = model.trainable_state()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)
    loss = combine_terms(before, weights)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(trainable, CLIP)
    optimizer.step()
    after = terms_from_batch(model, device, images, targets, valid)
    after_values = {name: float(after[name].detach()) for name in ("direction", "speed", "anchor")}
    model.load_trainable(backup)
    direction_rose = after_values["direction"] > before_values["direction"] * 1.01 + 1e-6
    speed_rose = weights["speed"] > 0 and after_values["speed"] > before_values["speed"] * 1.01 + 1e-6
    return {
        "ok": not direction_rose and not speed_rose,
        "reason": "joint_step_increased_b" if direction_rose or speed_rose else "passed",
        "grad_norm": mean_norm,
        "direction_speed_cosine": [value for value in cosines if value is not None],
        "weights": weights,
        "same_batch_before": before_values,
        "same_batch_after": after_values,
    }


def window_vector(table: dict, window: dict) -> np.ndarray:
    return np.stack([np.asarray(table[(window["spin_id"], azimuth)], dtype=np.float64) for azimuth in window["slots"][:5]])


def reference_floors(features: dict, windows: list[dict]) -> tuple[float, float]:
    fine = []
    coarse = []
    for window in windows:
        score = window_scores(window_vector(features, window))
        if score is None:
            continue
        fine.extend((score["fine_left_norm"], score["fine_right_norm"]))
        coarse.extend((score["coarse_left_norm"], score["coarse_right_norm"]))
    return chord_floor(np.asarray(fine)), chord_floor(np.asarray(coarse))


def family_direction(reference: dict, candidate: dict, windows: list[dict], tau_fine: float, tau_coarse: float) -> dict[str, dict[str, float]]:
    grouped = defaultdict(list)
    for window in windows:
        try:
            proposed = window_scores(window_vector(reference, window))
            current = window_scores(window_vector(candidate, window))
        except KeyError:
            continue
        grouped[window["family"]].append((proposed, current))
    fail_v = failure_speed(tau_fine)
    scored = {}
    for family, pairs in grouped.items():
        conservative = []
        common = []
        for proposed, current in pairs:
            proposed_ok = proposed is not None and min(proposed["fine_left_norm"], proposed["fine_right_norm"]) >= tau_fine and min(proposed["coarse_left_norm"], proposed["coarse_right_norm"]) >= tau_coarse
            current_ok = current is not None and min(current["fine_left_norm"], current["fine_right_norm"]) >= tau_fine and min(current["coarse_left_norm"], current["coarse_right_norm"]) >= tau_coarse
            if not proposed_ok:
                continue
            if current_ok:
                paired = max(0.0, current["alpha_h"] - proposed["alpha_coarse"] / 2.0)
                common.append((current["excess"], paired, current["speed_ratio"], current["alpha_coarse"]))
                conservative.append(common[-1])
            else:
                conservative.append((180.0, 180.0, fail_v, None))
        if not conservative:
            continue
        scored[family] = {
            "conservative_excess": float(np.mean([item[0] for item in conservative])),
            "conservative_paired": float(np.mean([item[1] for item in conservative])),
            "conservative_speed": float(np.mean([item[2] for item in conservative])),
            "common_excess": float(np.mean([item[0] for item in common])) if common else None,
            "common_paired": float(np.mean([item[1] for item in common])) if common else None,
            "common_speed": float(np.mean([item[2] for item in common])) if common else None,
            "coarse": float(np.mean([item[3] for item in common if item[3] is not None])) if any(item[3] is not None for item in common) else None,
            "miss_rate": float(sum(item[3] is None for item in conservative) / len(conservative)),
        }
    return scored


def column(scored: dict[str, dict[str, float]], key: str) -> dict[str, float]:
    return {family: values[key] for family, values in scored.items() if values.get(key) is not None}


def ratio_upper(reference: dict[str, float], candidate: dict[str, float]) -> dict:
    keys = sorted(set(reference) & set(candidate))
    left = np.array([reference[key] for key in keys], dtype=float)
    right = np.array([candidate[key] for key in keys], dtype=float)
    draw = np.random.default_rng(SEED).integers(0, len(keys), size=(10000, len(keys)))
    ratios = right[draw].mean(axis=1) / left[draw].mean(axis=1)
    return {"units": len(keys), "point": float(right.mean() / left.mean()), "upper95_one_sided": float(np.quantile(ratios, 0.95))}


def encode_tables(model, rows, crops, device) -> dict:
    table = {}
    for row in rows:
        azimuths = [azimuth for azimuth in range(72) if (row["spin_id"], azimuth) in crops]
        images = [crops[(row["spin_id"], azimuth)] for azimuth in azimuths]
        vectors = encode_list(model, device, images)
        for azimuth, vector in zip(azimuths, vectors):
            table[(row["spin_id"], azimuth)] = vector.astype(np.float32)
    return table


def structure_report(table: dict, rows, pairs, low: float, high: float) -> dict:
    distances = local_distances(table, rows, pairs, low, high)
    variance = within_family_variance(table, rows)
    stacked = np.stack([vector for row in rows for azimuth in range(72) if (row["spin_id"], azimuth) in table for vector in (table[(row["spin_id"], azimuth)],)])
    return {"distances": distances, "within_family_variance": variance, "rank": collapse_stats(stacked)}


def preservation_point(candidate: dict, proposed: dict, frozen: dict) -> dict:
    rank = candidate["rank"]["normalized_effective_rank"] / frozen["rank"]["normalized_effective_rank"]
    variance = candidate["rank"]["mean_variance"] / frozen["rank"]["mean_variance"]
    d90 = float(np.mean([row["d90"] for row in candidate["distances"].values()])) / float(np.mean([row["d90"] for row in frozen["distances"].values()]))
    within = float(np.mean(list(candidate["within_family_variance"].values()))) / float(np.mean(list(proposed["within_family_variance"].values())))
    passed = rank >= 0.90 and variance >= 0.90 and 0.90 <= d90 <= 1.10 and within >= 0.90
    return {"rank_ratio": rank, "variance_ratio": variance, "d90_ratio": d90, "within_ratio": within, "passed": bool(passed)}


def train_role(name: str, weights: dict, device, crops, features, windows, picks, dev_rows, dev_crops, dev_windows, proposed_dev, frozen_dev, pairs, low, high, tau) -> dict:
    model = load_student(device)
    frozen_probe = model.backbone.blocks[0].norm1.weight.detach().cpu().clone()
    initial = model.trainable_state()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)
    history = []
    stopped = None
    checks = {}
    for step in range(STEPS):
        batch = [windows[int(item)] for item in picks[step]]
        images, targets, valid = pack_batch(batch, crops, features)
        terms = terms_from_batch(model, device, images, targets, valid)
        loss = combine_terms(terms, weights)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(trainable, CLIP))
        optimizer.step()
        row = {"step": step + 1, "loss": float(loss.detach()), "grad_norm": grad}
        row.update({key: float(terms[key].detach()) for key in ("anchor", "direction", "speed", "keep", "far")})
        history.append(row)
        if not np.isfinite(row["loss"]):
            raise RuntimeError(f"{name} loss is not finite at step {step + 1}")
        if step + 1 in {1, 50, PRESERVATION_STEP, STEPS}:
            progress("train", model=name, step=step + 1, loss=row["loss"], direction=row["direction"], speed=row["speed"])
        if step + 1 == PRESERVATION_STEP:
            model.eval()
            table = encode_tables(model, dev_rows, dev_crops, device)
            current = structure_report(table, dev_rows, pairs, low, high)
            checks["step_250"] = preservation_point(current, proposed_dev, frozen_dev)
            torch.save({"trainable": model.trainable_state(), "step": PRESERVATION_STEP, "role": name}, OUT / f"{name}_step250.pt")
            model.train()
            if not checks["step_250"]["passed"]:
                stopped = "preservation_floor"
                break
    if not torch.equal(model.backbone.blocks[0].norm1.weight.detach().cpu(), frozen_probe):
        raise RuntimeError(f"{name} changed a frozen block")
    final_step = history[-1]["step"]
    torch.save({"trainable": model.trainable_state(), "step": final_step, "role": name, "weights": weights}, OUT / f"{name}.pt")
    movement = float(np.mean([torch.linalg.vector_norm(model.trainable_state()[key] - initial[key]).item() for key in initial]))
    with (OUT / f"{name}_history.jsonl").open("w") as handle:
        for row in history:
            handle.write(json.dumps(row) + "\n")
    model.eval()
    table = encode_tables(model, dev_rows, dev_crops, device)
    return {
        "stopped": stopped,
        "steps": final_step,
        "movement": movement,
        "final_loss": history[-1],
        "preservation": checks,
        "table": table,
        "model": model,
    }


def relative_gain(reference: dict[str, float], candidate: dict[str, float]) -> dict:
    contrast = paired_interval(reference, candidate)
    keys = sorted(set(reference) & set(candidate))
    baseline = float(np.mean([reference[key] for key in keys]))
    if baseline <= 1e-6:
        return {"detectable": False, "relative": None, "passed": False, "contrast": contrast}
    relative = -contrast["point"] / baseline
    return {"detectable": True, "relative": relative, "absolute": contrast["point"], "passed": bool(relative >= 0.10 and contrast["ci95"][1] < 0), "contrast": contrast}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    selection_before = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    digest = sha256(DISTILL / "proposed.pt")
    if digest != PROPOSED_SHA or digest != json.loads(LOCK.read_text())["models"]["proposed"]["sha256"]:
        raise RuntimeError("Proposed checkpoint does not match the locked hash")
    assert_development(development_protocol())
    partitions = choose_families()
    fit_rows = family_rows(partitions["pilot_fit"])
    dev_rows = family_rows(partitions["internal_dev"])
    if set(partitions["pilot_fit"]) & set(partitions["internal_dev"]):
        raise RuntimeError("training families overlap the internal dev split")
    edges = json.loads(TERTILES.read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    pairs = load_pair_table({row["spin_id"] for row in fit_rows + dev_rows})
    fit_windows = collect_windows(fit_rows, pairs, low, high)
    dev_windows = collect_windows(dev_rows, pairs, low, high)
    if len(fit_windows) < BATCH:
        raise RuntimeError("the fit split does not have a full batch of windows")
    device = torch.device("cuda:0")
    torch.manual_seed(SEED)
    proposed = load_student(device).eval()
    progress("cache_fit", windows=len(fit_windows), families=len(fit_rows))
    crops, features = cache_views(fit_rows, proposed, device)
    progress("cache_dev", windows=len(dev_windows), families=len(dev_rows))
    dev_crops, proposed_features = cache_views(dev_rows, proposed, device)
    tau_fine, tau_coarse = reference_floors(features, fit_windows)
    frozen = BlockStudent().to(device).eval()
    frozen_features = encode_tables(frozen, dev_rows, dev_crops, device)
    proposed_dev = structure_report(proposed_features, dev_rows, pairs, low, high)
    frozen_dev = structure_report(frozen_features, dev_rows, pairs, low, high)
    picks = schedule(len(fit_windows))
    probe = probe_weights(load_student(device), device, crops, features, fit_windows, picks)
    write_json(OUT / "probe.json", probe)
    if not probe["ok"]:
        write_json(OUT / "pilot_report.json", {"trained": False, "probe": probe, "achieved": False, "reason": probe["reason"]})
        progress("stopped_before_training", reason=probe["reason"])
        return
    weights = probe["weights"]
    progress("train_candidate")
    candidate = train_role("candidate", weights, device, crops, features, fit_windows, picks, dev_rows, dev_crops, dev_windows, proposed_dev, frozen_dev, pairs, low, high, (tau_fine, tau_coarse))
    progress("train_anchor")
    anchor_weights = {"anchor": 1.0, "direction": 0.0, "speed": 0.0, "keep": 0.0, "far": 0.0}
    anchor = train_role("anchor", anchor_weights, device, crops, features, fit_windows, picks, dev_rows, dev_crops, dev_windows, proposed_dev, frozen_dev, pairs, low, high, (tau_fine, tau_coarse))
    reports = {}
    tables = {"proposed": proposed_features, "frozen": frozen_features, "candidate": candidate["table"], "anchor": anchor["table"]}
    direction = {name: family_direction(proposed_features, table, dev_windows, tau_fine, tau_coarse) for name, table in tables.items() if name != "frozen"}
    for name in ("candidate", "anchor"):
        run = candidate if name == "candidate" else anchor
        structure = structure_report(run["table"], dev_rows, pairs, low, high)
        reports[name] = {
            "steps": run["steps"],
            "stopped": run["stopped"],
            "movement": run["movement"],
            "final_loss": {key: value for key, value in run["final_loss"].items()},
            "preservation_250": run["preservation"].get("step_250"),
            "structure": preservation_point(structure, proposed_dev, frozen_dev),
            "distances": {key: float(np.mean([row[key] for row in structure["distances"].values()])) for key in ("d5", "p95", "d90")},
            "rank": structure["rank"],
        }
        del run["table"]
    proposed_direction = direction["proposed"]
    contrasts = {}
    gains = {}
    for name in ("candidate", "anchor"):
        contrasts[name] = {}
        gains[name] = {}
        for key in ("conservative_excess", "conservative_paired", "conservative_speed", "common_excess", "common_paired", "common_speed"):
            reference = column(proposed_direction, key)
            current = column(direction[name], key)
            gains[name][key] = relative_gain(reference, current)
            contrasts[name][key] = gains[name][key]["contrast"]
    versus_anchor = {
        key: paired_interval(column(direction["anchor"], key), column(direction["candidate"], key))
        for key in ("common_paired", "common_speed", "conservative_paired", "conservative_speed")
    }
    d5 = {
        name: ratio_upper(column(proposed_dev["distances"], "d5"), column(structure_report(tables[name], dev_rows, pairs, low, high)["distances"], "d5"))
        for name in ("candidate", "anchor")
    }
    progress("encode_core50")
    sequences = list_sequences()
    with np.load(FROZEN_CORE, allow_pickle=True) as payload:
        stored = [str(key) for key in payload["sequence_id"]]
        wanted = [f"s{row['session']}/{row['object_id']}" for row in sequences]
        if stored != wanted:
            raise RuntimeError("the frozen CORe50 cache does not match development")
        frozen_bank = [np.array(payload["features"][index], dtype=np.float32, copy=True) for index in range(len(sequences))]
    core_rows = []
    core_images = []
    for sequence in sequences:
        if int(sequence["category"]) not in DEV_CATEGORIES or int(sequence["session"]) not in (DEV_GALLERY_SESSION, *DEV_QUERY_SESSIONS):
            raise RuntimeError("a CORe50 sequence left development")
        for path in sequence["paths"]:
            core_rows.append({"frame": f"s{sequence['session']}/{sequence['object_id']}/{path.stem}", "object_id": sequence["object_id"], "session": int(sequence["session"]), "category": int(sequence["category"])})
            core_images.append(load_frame(path))
    banks = {"proposed": encode_list(proposed, device, core_images), "frozen_check": encode_list(frozen, device, [core_images[0]])}
    reference_frame = frozen_bank[0][0]
    cosine = float(np.dot(banks["frozen_check"][0], reference_frame) / (np.linalg.norm(banks["frozen_check"][0]) * np.linalg.norm(reference_frame)))
    if cosine < 0.999:
        raise RuntimeError(f"frozen CORe50 cache mismatch, cosine {cosine}")
    flat_frozen = []
    for sequence, bank in zip(sequences, frozen_bank):
        if len(bank) != len(sequence["paths"]):
            raise RuntimeError("frozen CORe50 cache length does not match the frames")
        flat_frozen.append(bank)
    core_features = {
        "proposed": {row["frame"]: banks["proposed"][index] for index, row in enumerate(core_rows)},
        "frozen": {row["frame"]: vector for row, vector in zip(core_rows, np.concatenate(flat_frozen))},
    }
    for name, run in (("candidate", candidate), ("anchor", anchor)):
        core_features[name] = {row["frame"]: vector for row, vector in zip(core_rows, encode_list(run["model"], device, core_images))}
    retrieval = {name: retrieval_by_object(feature_map, core_rows) for name, feature_map in core_features.items() if name != "frozen"}
    retrieval_contrast = {
        name: {
            metric: paired_interval({key: value[metric] for key, value in retrieval["proposed"].items()}, {key: value[metric] for key, value in retrieval[name].items()})
            for metric in ("mAP", "recall_at_1")
        }
        for name in ("candidate", "anchor")
    }
    b_keys = ("conservative_excess", "conservative_paired", "conservative_speed", "common_excess", "common_paired", "common_speed")
    b_passed = all(gains["candidate"][key]["passed"] for key in b_keys)
    anchor_passed = all(versus_anchor[key]["ci95"][1] < 0 and versus_anchor[key]["point"] < 0 for key in ("common_paired", "common_speed", "conservative_paired", "conservative_speed"))
    frozen_d5 = float(np.mean([row["d5"] for row in frozen_dev["distances"].values()]))
    a_passed = d5["candidate"]["upper95_one_sided"] <= 1.02 and reports["candidate"]["distances"]["d5"] <= 0.95 * frozen_d5
    p95 = ratio_upper(column(proposed_dev["distances"], "p95"), column(structure_report(tables["candidate"], dev_rows, pairs, low, high)["distances"], "p95"))
    a_passed = a_passed and p95["upper95_one_sided"] <= 1.02
    structure_passed = reports["candidate"]["structure"]["passed"] and candidate["stopped"] is None
    retrieval_means = {name: {metric: float(np.mean([row[metric] for row in rows.values()])) for metric in ("mAP", "recall_at_1")} for name, rows in retrieval.items()}
    retrieval_passed = (
        retrieval_contrast["candidate"]["mAP"]["lower95_one_sided"] > -0.002
        and retrieval_contrast["candidate"]["recall_at_1"]["lower95_one_sided"] > -0.005
        and retrieval_means["candidate"]["mAP"] >= retrieval_means["frozen"]["mAP"] - 0.03
        and retrieval_means["candidate"]["recall_at_1"] >= retrieval_means["frozen"]["recall_at_1"] - 0.03
    )
    achieved = bool(b_passed and anchor_passed and a_passed and structure_passed and retrieval_passed)
    report = {
        "trained": True,
        "achieved": achieved,
        "method": "anchor + excess over half the coarse turn + neighboring log speed ratio + chord floors",
        "not_the_same_as": ["turning angle minimization", "constrained 5-degree hinge", "temporal VICReg invariance"],
        "weights": weights,
        "tau_fine": tau_fine,
        "tau_coarse": tau_coarse,
        "fit_windows": len(fit_windows),
        "dev_windows": len(dev_windows),
        "augmentation": "none",
        "steps": STEPS,
        "probe": probe,
        "runs": reports,
        "gains_versus_proposed": gains,
        "contrasts_versus_proposed": contrasts,
        "candidate_minus_anchor": versus_anchor,
        "d5_ratio_versus_proposed": d5,
        "p95_ratio_versus_proposed": p95,
        "retrieval": retrieval_means,
        "retrieval_contrast_versus_proposed": retrieval_contrast,
        "gates": {"b": b_passed, "better_than_anchor": anchor_passed, "a": a_passed, "structure": structure_passed, "retrieval": retrieval_passed},
        "core50_repeated_use": True,
        "core50_external_replication": False,
        "frozen_cache_cosine": cosine,
        "seconds": time.perf_counter() - started,
        "pilot_started": True,
    }
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection_before:
        raise RuntimeError("selection.json changed")
    write_json(OUT / "pilot_report.json", report)
    progress("done", achieved=achieved)


if __name__ == "__main__":
    main()
