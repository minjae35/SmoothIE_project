"""Constrained optimization pilot: preserve Proposed while improving E and V.

Method: post-update feasibility backtracking. Soft hinge / weight sweeps /
new architectures / Wise-FT / CORe50 labels are out of scope. Official test
and DAVIS stay closed. selection.json is not modified.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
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
from pilot_second_order import (  # noqa: E402
    CLIP,
    DISTILL,
    LOCK,
    LR,
    SELECTION,
    TERTILES,
    WEIGHT_DECAY,
    BlockStudent,
    cache_views,
    column,
    encode_tables,
    family_direction,
    load_student,
    pack_batch,
    preservation_point,
    ratio_upper,
    reference_floors,
    relative_gain,
    structure_report,
    terms_from_batch,
    window_vector,
    write_json,
)
from analyze_core50_trajectory import load_frame  # noqa: E402
from readout_data import list_sequences  # noqa: E402
from smoothie.data.core50 import (  # noqa: E402
    DEV_CATEGORIES,
    DEV_GALLERY_SESSION,
    DEV_QUERY_SESSIONS,
    assert_development,
    development_protocol,
)
from smoothie.engine.constrained_update import (  # noqa: E402
    ALPHAS,
    anchor_drift,
    chord_scale_ratio,
    constrained_step,
    cross_family_cosine,
    dual_batch_ok,
    evaluate_constraints,
    family_means,
    relative_pair_progress,
)
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.metrics.trajectory import failure_speed, summarize_windows, window_scores  # noqa: E402
from smoothie.models.second_order import combine_terms  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "constrained_opt"
FROZEN_CORE = ROOT / "outputs" / "smoothie_analysis" / "core50_consecutive_cls.npz"
PILOT_STEPS = 100
EXTEND_STEPS = 250
BATCH = 16
PROBE_BATCHES = 8
PRESERVE_FAMILIES = 8
TRAIN_FAMILIES = 120
CHECKPOINT_STEPS = (5, 10, 25, 50, 100)
REJECT_STOP = 8
V_STALL_STEPS = 25
ONE_SIDED_LIMIT = 0.75


def progress(stage: str, **extra) -> None:
    payload = {"stage": stage, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **extra}
    write_json(OUT / "progress.json", payload)
    with (OUT / "run.log").open("a") as handle:
        handle.write(json.dumps(payload) + "\n")
    print(json.dumps(payload), flush=True)


def collect_windows(rows: list[dict], pairs: dict, low: float, high: float) -> list[dict]:
    windows = []
    for row in rows:
        windows.extend(motion_windows(row, pairs[row["spin_id"]], low, high))
    return windows


def schedule(count: int, steps: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    cursor = 0
    pool = rng.permutation(count)
    picks = []
    for _ in range(steps):
        if cursor + BATCH > count:
            pool = rng.permutation(count)
            cursor = 0
        picks.append(pool[cursor : cursor + BATCH])
        cursor += BATCH
    return np.stack(picks)


def flat_grad(model) -> torch.Tensor:
    pieces = [parameter.grad.detach().reshape(-1) for parameter in model.parameters() if parameter.requires_grad and parameter.grad is not None]
    if not pieces:
        raise RuntimeError("probe produced no gradient")
    return torch.cat(pieces)


def probe_speed_weight(model, device, crops, features, windows, picks: np.ndarray) -> dict:
    norms = defaultdict(list)
    for index in range(PROBE_BATCHES):
        batch = [windows[int(item)] for item in picks[index]]
        images, targets, valid = pack_batch(batch, crops, features)
        terms = terms_from_batch(model, device, images, targets, valid)
        for name in ("direction", "speed"):
            model.zero_grad(set_to_none=True)
            terms[name].backward(retain_graph=True)
            norms[name].append(float(flat_grad(model).norm()))
            model.zero_grad(set_to_none=True)
    mean_norm = {name: float(np.mean(values)) for name, values in norms.items()}
    weight = mean_norm["direction"] / mean_norm["speed"] if mean_norm["speed"] > 1e-8 else 0.0
    return {
        "grad_norm": mean_norm,
        "weights": {"anchor": 0.0, "direction": 1.0, "speed": weight, "keep": 0.0, "far": 0.0},
        "note": "anchor/keep/far are hard constraints, not soft loss terms",
    }


def preserve_keys(rows: list[dict], features: dict) -> list[tuple[str, int]]:
    keys = []
    for row in rows:
        for azimuth in range(0, 72, 3):
            key = (row["spin_id"], azimuth)
            if key in features:
                keys.append(key)
    return keys


def window_score_list(table: dict, windows: list[dict]) -> list[dict]:
    scores = []
    for window in windows:
        try:
            score = window_scores(window_vector(table, window))
        except KeyError:
            continue
        if score is not None:
            scores.append(score)
    return scores


def miss_rate(reference: dict, candidate: dict, windows: list[dict], tau_fine: float, tau_coarse: float) -> float:
    total = 0
    miss = 0
    for window in windows:
        try:
            proposed = window_scores(window_vector(reference, window))
            current = window_scores(window_vector(candidate, window))
        except KeyError:
            continue
        proposed_ok = proposed is not None and min(proposed["fine_left_norm"], proposed["fine_right_norm"]) >= tau_fine and min(proposed["coarse_left_norm"], proposed["coarse_right_norm"]) >= tau_coarse
        if not proposed_ok:
            continue
        total += 1
        current_ok = current is not None and min(current["fine_left_norm"], current["fine_right_norm"]) >= tau_fine and min(current["coarse_left_norm"], current["coarse_right_norm"]) >= tau_coarse
        if not current_ok:
            miss += 1
    return 0.0 if total == 0 else miss / total


def constraint_from_tables(
    candidate: dict,
    proposed: dict,
    frozen: dict,
    rows: list[dict],
    pairs: dict,
    low: float,
    high: float,
    windows: list[dict],
    proposed_structure: dict,
    frozen_structure: dict,
    tau_fine: float,
    tau_coarse: float,
    keys: list[tuple[str, int]],
    proposed_cross: float,
) -> object:
    current = structure_report(candidate, rows, pairs, low, high)
    d5_ref = float(np.mean([row["d5"] for row in proposed_structure["distances"].values()]))
    p95_ref = float(np.mean([row["p95"] for row in proposed_structure["distances"].values()]))
    d5 = float(np.mean([row["d5"] for row in current["distances"].values()]))
    p95 = float(np.mean([row["p95"] for row in current["distances"].values()]))
    rank = current["rank"]["normalized_effective_rank"] / frozen_structure["rank"]["normalized_effective_rank"]
    variance = current["rank"]["mean_variance"] / frozen_structure["rank"]["mean_variance"]
    d90 = float(np.mean([row["d90"] for row in current["distances"].values()])) / float(np.mean([row["d90"] for row in frozen_structure["distances"].values()]))
    within = float(np.mean(list(current["within_family_variance"].values()))) / float(np.mean(list(proposed_structure["within_family_variance"].values())))
    cross = cross_family_cosine(family_means(candidate, rows)) - proposed_cross
    chord = chord_scale_ratio(window_score_list(candidate, windows), window_score_list(proposed, windows))
    miss = miss_rate(proposed, candidate, windows, tau_fine, tau_coarse)
    return evaluate_constraints(
        d5_ratio=d5 / max(d5_ref, 1e-12),
        p95_ratio=p95 / max(p95_ref, 1e-12),
        rank_ratio=rank,
        variance_ratio=variance,
        d90_ratio=d90,
        within_ratio=within,
        anchor_mean=anchor_drift(candidate, proposed, keys),
        cross_delta=cross,
        chord_ratio=chord,
        miss_increase=miss,
    )


def eval_snapshot(
    model,
    device,
    rows,
    crops,
    windows,
    proposed_features,
    frozen_features,
    proposed_structure,
    frozen_structure,
    pairs,
    low,
    high,
    tau_fine,
    tau_coarse,
) -> dict:
    table = encode_tables(model, rows, crops, device)
    structure = structure_report(table, rows, pairs, low, high)
    direction = family_direction(proposed_features, table, windows, tau_fine, tau_coarse)
    proposed_direction = family_direction(proposed_features, proposed_features, windows, tau_fine, tau_coarse)
    gains = {}
    for key in ("conservative_excess", "conservative_paired", "conservative_speed", "common_excess", "common_paired", "common_speed"):
        gains[key] = relative_gain(column(proposed_direction, key), column(direction, key))
    d5 = ratio_upper(column(proposed_structure["distances"], "d5"), column(structure["distances"], "d5"))
    p95 = ratio_upper(column(proposed_structure["distances"], "p95"), column(structure["distances"], "p95"))
    distances = {key: float(np.mean([row[key] for row in structure["distances"].values()])) for key in ("d5", "p95", "d90")}
    frozen_d5 = float(np.mean([row["d5"] for row in frozen_structure["distances"].values()]))
    preservation = preservation_point(structure, proposed_structure, frozen_structure)
    b_keys = ("conservative_excess", "conservative_paired", "conservative_speed", "common_excess", "common_paired", "common_speed")
    return {
        "distances": distances,
        "d5_ratio": d5,
        "p95_ratio": p95,
        "preservation": preservation,
        "gains": gains,
        "rank": structure["rank"],
        "a_point_ok": bool(d5["upper95_one_sided"] <= 1.02 and p95["upper95_one_sided"] <= 1.02 and distances["d5"] <= 0.95 * frozen_d5),
        "b_point_improving": {
            "e": bool(gains["conservative_excess"]["relative"] is not None and gains["conservative_excess"]["relative"] > 0 and gains["conservative_paired"]["relative"] > 0),
            "v": bool(gains["conservative_speed"]["relative"] is not None and gains["conservative_speed"]["relative"] > 0),
        },
        "b_passed_strict": all(gains[key]["passed"] for key in b_keys),
        "table": table,
    }


def append_history(path: Path, row: dict) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(row) + "\n")


def train_constrained(
    *,
    role: str,
    weights: dict,
    device,
    train_crops,
    train_features,
    train_windows,
    picks,
    preserve_rows,
    preserve_crops,
    preserve_windows,
    preserve_proposed,
    preserve_frozen,
    preserve_structure_proposed,
    preserve_structure_frozen,
    preserve_keys_list,
    preserve_cross,
    pairs,
    low,
    high,
    tau_fine,
    tau_coarse,
    max_steps: int,
    checkpoint_steps: tuple[int, ...],
    eval_ctx: dict,
    require_objective: bool,
) -> dict:
    model = load_student(device)
    frozen_probe = model.backbone.blocks[0].norm1.weight.detach().cpu().clone()
    initial = model.trainable_state()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)
    history_path = OUT / f"{role}_history.jsonl"
    if history_path.exists():
        history_path.unlink()
    accepted = 0
    rejected_streak = 0
    v_best = None
    v_stall = 0
    stop_reason = None
    checkpoints = {}
    for step in range(max_steps):
        batch = [train_windows[int(item)] for item in picks[step]]
        images, targets, valid = pack_batch(batch, train_crops, train_features)
        terms = terms_from_batch(model, device, images, targets, valid)
        before = {name: float(terms[name].detach()) for name in ("direction", "speed", "anchor")}
        loss = combine_terms(terms, weights)

        def evaluate_alpha(alpha: float):
            after_terms_t = terms_from_batch(model, device, images, targets, valid)
            after = {name: float(after_terms_t[name].detach()) for name in ("direction", "speed", "anchor")}
            dual = dual_batch_ok(before, after) if require_objective else True
            progress_row = relative_pair_progress(before, after)
            if require_objective and progress_row["one_sided"] > ONE_SIDED_LIMIT and progress_row["balanced"] < 0.0:
                dual = False
            if not dual:
                # Skip expensive preserve encode when the batch already fails joint descent.
                empty = evaluate_constraints(
                    d5_ratio=2.0,
                    p95_ratio=2.0,
                    rank_ratio=0.0,
                    variance_ratio=0.0,
                    d90_ratio=0.0,
                    within_ratio=0.0,
                    anchor_mean=1.0,
                    cross_delta=1.0,
                    chord_ratio=0.0,
                    miss_increase=1.0,
                )
                empty.reasons = ["dual_batch"]
                empty.passed = False
                return {"dual_ok": False, "constraint": empty, "after_terms": after, "progress": progress_row}
            table = encode_tables(model, preserve_rows, preserve_crops, device)
            constraint = constraint_from_tables(
                table,
                preserve_proposed,
                preserve_frozen,
                preserve_rows,
                pairs,
                low,
                high,
                preserve_windows,
                preserve_structure_proposed,
                preserve_structure_frozen,
                tau_fine,
                tau_coarse,
                preserve_keys_list,
                preserve_cross,
            )
            return {"dual_ok": dual, "constraint": constraint, "after_terms": after, "progress": progress_row}

        if require_objective:
            result = constrained_step(
                model=model,
                optimizer=optimizer,
                parameters=trainable,
                loss=loss,
                clip=CLIP,
                before_terms=before,
                evaluate_alpha=evaluate_alpha,
            )
        else:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = float(torch.nn.utils.clip_grad_norm_(trainable, CLIP))
            optimizer.step()
            after_terms_t = terms_from_batch(model, device, images, targets, valid)
            after = {name: float(after_terms_t[name].detach()) for name in ("direction", "speed", "anchor")}
            result = {
                "accepted": True,
                "alpha": 1.0,
                "before_terms": before,
                "after_terms": after,
                "progress": relative_pair_progress(before, after),
                "constraint": None,
                "trials": [],
                "grad_norm": grad,
            }

        row = {
            "step": step + 1,
            "accepted": bool(result["accepted"]),
            "alpha": result["alpha"],
            "before": result["before_terms"],
            "after": result["after_terms"],
            "progress": result.get("progress"),
            "constraint": result.get("constraint"),
            "loss": float(loss.detach()),
        }
        append_history(history_path, row)
        if result["accepted"]:
            accepted += 1
            rejected_streak = 0
            speed_now = result["after_terms"]["speed"]
            if v_best is None or speed_now < v_best - 1e-6:
                v_best = speed_now
                v_stall = 0
            else:
                v_stall += 1
        else:
            rejected_streak += 1
            v_stall += 1
        progress(
            "train",
            role=role,
            step=step + 1,
            accepted=accepted,
            rejected_streak=rejected_streak,
            alpha=result["alpha"],
            direction=result["after_terms"]["direction"],
            speed=result["after_terms"]["speed"],
        )
        if step + 1 in checkpoint_steps:
            model.eval()
            snap = eval_snapshot(
                model,
                device,
                eval_ctx["rows"],
                eval_ctx["crops"],
                eval_ctx["windows"],
                eval_ctx["proposed_features"],
                eval_ctx["frozen_features"],
                eval_ctx["proposed_structure"],
                eval_ctx["frozen_structure"],
                pairs,
                low,
                high,
                tau_fine,
                tau_coarse,
            )
            table = snap.pop("table")
            checkpoints[str(step + 1)] = snap
            torch.save({"trainable": model.trainable_state(), "step": step + 1, "role": role, "weights": weights}, OUT / f"{role}_step{step + 1:03d}.pt")
            write_json(OUT / f"{role}_eval_step{step + 1:03d}.json", snap)
            model.train()
            del table
        if require_objective and rejected_streak >= REJECT_STOP:
            stop_reason = "no_valid_updates"
            break
        if require_objective and v_stall >= V_STALL_STEPS:
            stop_reason = "v_not_improving"
            break
        if not np.isfinite(row["loss"]):
            stop_reason = "non_finite_loss"
            break
    if not torch.equal(model.backbone.blocks[0].norm1.weight.detach().cpu(), frozen_probe):
        raise RuntimeError(f"{role} changed a frozen block")
    final_step = checkpoints and max(int(key) for key in checkpoints) or (step + 1)
    torch.save({"trainable": model.trainable_state(), "step": step + 1, "role": role, "weights": weights, "stop_reason": stop_reason}, OUT / f"{role}.pt")
    movement = float(np.mean([torch.linalg.vector_norm(model.trainable_state()[key] - initial[key]).item() for key in initial]))
    return {
        "steps": step + 1,
        "accepted": accepted,
        "stop_reason": stop_reason,
        "movement": movement,
        "checkpoints": checkpoints,
        "model": model,
        "final_step": final_step,
    }


def evidence_to_extend(checkpoints: dict) -> dict:
    if not checkpoints:
        return {"extend": False, "reason": "no_checkpoints"}
    best = None
    for step, snap in checkpoints.items():
        e_ok = snap["b_point_improving"]["e"]
        v_ok = snap["b_point_improving"]["v"]
        preserve = snap["preservation"]["passed"] and snap["a_point_ok"]
        if e_ok and v_ok and preserve:
            score = float(snap["gains"]["conservative_paired"]["relative"] or 0) + float(snap["gains"]["conservative_speed"]["relative"] or 0)
            if best is None or score > best["score"]:
                best = {"step": int(step), "score": score, "snap": snap}
    if best is None:
        return {"extend": False, "reason": "no_joint_e_v_with_preservation"}
    return {"extend": True, "reason": "joint_improvement_under_constraints", "best_step": best["step"], "score": best["score"]}


def maybe_core50(model, proposed_model, frozen_model, device) -> dict | None:
    assert_development(development_protocol())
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
    banks = {
        "proposed": encode_list(proposed_model, device, core_images),
        "candidate": encode_list(model, device, core_images),
        "frozen_check": encode_list(frozen_model, device, [core_images[0]]),
    }
    reference_frame = frozen_bank[0][0]
    cosine = float(np.dot(banks["frozen_check"][0], reference_frame) / (np.linalg.norm(banks["frozen_check"][0]) * np.linalg.norm(reference_frame)))
    if cosine < 0.999:
        raise RuntimeError(f"frozen CORe50 cache mismatch, cosine {cosine}")
    flat_frozen = []
    for sequence, bank in zip(sequences, frozen_bank):
        if len(bank) != len(sequence["paths"]):
            raise RuntimeError("frozen CORe50 cache length does not match the frames")
        flat_frozen.append(bank)
    features = {
        "proposed": {row["frame"]: banks["proposed"][index] for index, row in enumerate(core_rows)},
        "candidate": {row["frame"]: banks["candidate"][index] for index, row in enumerate(core_rows)},
        "frozen": {row["frame"]: vector for row, vector in zip(core_rows, np.concatenate(flat_frozen))},
    }
    retrieval = {name: retrieval_by_object(feature_map, core_rows) for name, feature_map in features.items()}
    means = {name: {metric: float(np.mean([row[metric] for row in rows.values()])) for metric in ("mAP", "recall_at_1")} for name, rows in retrieval.items()}
    contrast = {
        metric: paired_interval({key: value[metric] for key, value in retrieval["proposed"].items()}, {key: value[metric] for key, value in retrieval["candidate"].items()})
        for metric in ("mAP", "recall_at_1")
    }
    passed = (
        contrast["mAP"]["lower95_one_sided"] > -0.002
        and contrast["recall_at_1"]["lower95_one_sided"] > -0.005
        and means["candidate"]["mAP"] >= means["frozen"]["mAP"] - 0.03
        and means["candidate"]["recall_at_1"] >= means["frozen"]["recall_at_1"] - 0.03
    )
    return {"means": means, "contrast_versus_proposed": contrast, "passed": bool(passed), "frozen_cache_cosine": cosine}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "run.log").exists():
        (OUT / "run.log").unlink()
    started = time.perf_counter()
    selection_before = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    digest = sha256(DISTILL / "proposed.pt")
    if digest != PROPOSED_SHA or digest != json.loads(LOCK.read_text())["models"]["proposed"]["sha256"]:
        raise RuntimeError("Proposed checkpoint does not match the locked hash")
    assert_development(development_protocol())

    design = {
        "method": "post_update_feasibility_backtracking",
        "differs_from_constrained_whole": [
            "hard post-update constraints instead of soft hinge weights",
            "restore weights and optimizer state on violation",
            "objective is B only; A and information are constraints",
        ],
        "gem_and_nondiff": "GEM-style memory constraints + Cotter-style black-box feasibility; no projection-as-guarantee",
        "alphas": list(ALPHAS),
        "pilot_steps": PILOT_STEPS,
        "extend_steps": EXTEND_STEPS,
        "checkpoint_steps": list(CHECKPOINT_STEPS),
    }
    write_json(OUT / "design.json", design)
    progress("start", **design)

    partitions = choose_families()
    fit_rows = family_rows(partitions["pilot_fit"])
    if len(fit_rows) < TRAIN_FAMILIES + PRESERVE_FAMILIES:
        raise RuntimeError("pilot_fit is too small for train/preserve split")
    train_rows = fit_rows[:TRAIN_FAMILIES]
    preserve_rows = fit_rows[TRAIN_FAMILIES : TRAIN_FAMILIES + PRESERVE_FAMILIES]
    if set(row["family"] for row in train_rows) & set(row["family"] for row in preserve_rows):
        raise RuntimeError("train and preserve families overlap")
    dev_rows = family_rows(partitions["internal_dev"])
    if set(partitions["pilot_fit"]) & set(partitions["internal_dev"]):
        raise RuntimeError("training families overlap the internal dev split")

    edges = json.loads(TERTILES.read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    pairs = load_pair_table({row["spin_id"] for row in train_rows + preserve_rows + dev_rows})
    train_windows = collect_windows(train_rows, pairs, low, high)
    preserve_windows = collect_windows(preserve_rows, pairs, low, high)
    dev_windows = collect_windows(dev_rows, pairs, low, high)
    write_json(
        OUT / "splits.json",
        {
            "train_families": [row["family"] for row in train_rows],
            "preserve_families": [row["family"] for row in preserve_rows],
            "internal_dev": partitions["internal_dev"],
            "train_windows": len(train_windows),
            "preserve_windows": len(preserve_windows),
            "dev_windows": len(dev_windows),
        },
    )
    if len(train_windows) < BATCH:
        raise RuntimeError("not enough train windows")

    device = torch.device("cuda:0")
    torch.manual_seed(SEED)
    proposed = load_student(device).eval()
    progress("cache_train", families=len(train_rows), windows=len(train_windows))
    train_crops, train_features = cache_views(train_rows, proposed, device)
    progress("cache_preserve", families=len(preserve_rows), windows=len(preserve_windows))
    preserve_crops, preserve_features = cache_views(preserve_rows, proposed, device)
    progress("cache_dev", families=len(dev_rows), windows=len(dev_windows))
    dev_crops, proposed_dev_features = cache_views(dev_rows, proposed, device)

    tau_fine, tau_coarse = reference_floors(train_features, train_windows)
    frozen = BlockStudent().to(device).eval()
    preserve_frozen = encode_tables(frozen, preserve_rows, preserve_crops, device)
    frozen_dev = encode_tables(frozen, dev_rows, dev_crops, device)
    preserve_structure_proposed = structure_report(preserve_features, preserve_rows, pairs, low, high)
    preserve_structure_frozen = structure_report(preserve_frozen, preserve_rows, pairs, low, high)
    proposed_dev_structure = structure_report(proposed_dev_features, dev_rows, pairs, low, high)
    frozen_dev_structure = structure_report(frozen_dev, dev_rows, pairs, low, high)
    keys = preserve_keys(preserve_rows, preserve_features)
    proposed_cross = cross_family_cosine(family_means(preserve_features, preserve_rows))
    write_json(OUT / "floors.json", {"tau_fine": tau_fine, "tau_coarse": tau_coarse, "preserve_cross": proposed_cross, "preserve_keys": len(keys)})

    picks = schedule(len(train_windows), EXTEND_STEPS)
    probe_model = load_student(device)
    probe = probe_speed_weight(probe_model, device, train_crops, train_features, train_windows, picks)
    write_json(OUT / "probe.json", probe)
    weights = probe["weights"]
    progress("probe_done", weights=weights)

    # Feasibility smoke: one constrained step must be evaluable.
    smoke = load_student(device)
    trainable = [parameter for parameter in smoke.parameters() if parameter.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)
    batch = [train_windows[int(item)] for item in picks[0]]
    images, targets, valid = pack_batch(batch, train_crops, train_features)
    terms = terms_from_batch(smoke, device, images, targets, valid)
    before = {name: float(terms[name].detach()) for name in ("direction", "speed", "anchor")}
    loss = combine_terms(terms, weights)

    def smoke_eval(alpha: float):
        after_t = terms_from_batch(smoke, device, images, targets, valid)
        after = {name: float(after_t[name].detach()) for name in ("direction", "speed", "anchor")}
        table = encode_tables(smoke, preserve_rows, preserve_crops, device)
        constraint = constraint_from_tables(
            table,
            preserve_features,
            preserve_frozen,
            preserve_rows,
            pairs,
            low,
            high,
            preserve_windows,
            preserve_structure_proposed,
            preserve_structure_frozen,
            tau_fine,
            tau_coarse,
            keys,
            proposed_cross,
        )
        return {"dual_ok": dual_batch_ok(before, after), "constraint": constraint, "after_terms": after, "progress": relative_pair_progress(before, after)}

    smoke_result = constrained_step(model=smoke, optimizer=opt, parameters=trainable, loss=loss, clip=CLIP, before_terms=before, evaluate_alpha=smoke_eval)
    write_json(OUT / "smoke_step.json", smoke_result)
    progress("smoke_done", accepted=smoke_result["accepted"], alpha=smoke_result["alpha"], trials=len(smoke_result["trials"]))
    if not smoke_result["accepted"]:
        report = {
            "trained": False,
            "achieved": False,
            "reason": "no_feasible_update_on_smoke_step",
            "smoke": smoke_result,
            "method": design["method"],
            "feasible_direction_exists": False,
            "joint_ab_improvement": False,
            "seconds": time.perf_counter() - started,
        }
        write_json(OUT / "pilot_report.json", report)
        progress("stopped_before_pilot", reason=report["reason"])
        return

    eval_ctx = {
        "rows": dev_rows,
        "crops": dev_crops,
        "windows": dev_windows,
        "proposed_features": proposed_dev_features,
        "frozen_features": frozen_dev,
        "proposed_structure": proposed_dev_structure,
        "frozen_structure": frozen_dev_structure,
    }
    progress("pilot_100")
    candidate = train_constrained(
        role="candidate",
        weights=weights,
        device=device,
        train_crops=train_crops,
        train_features=train_features,
        train_windows=train_windows,
        picks=picks,
        preserve_rows=preserve_rows,
        preserve_crops=preserve_crops,
        preserve_windows=preserve_windows,
        preserve_proposed=preserve_features,
        preserve_frozen=preserve_frozen,
        preserve_structure_proposed=preserve_structure_proposed,
        preserve_structure_frozen=preserve_structure_frozen,
        preserve_keys_list=keys,
        preserve_cross=proposed_cross,
        pairs=pairs,
        low=low,
        high=high,
        tau_fine=tau_fine,
        tau_coarse=tau_coarse,
        max_steps=PILOT_STEPS,
        checkpoint_steps=CHECKPOINT_STEPS,
        eval_ctx=eval_ctx,
        require_objective=True,
    )
    extension = evidence_to_extend(candidate["checkpoints"])
    write_json(OUT / "extension_gate.json", extension)
    progress("extension_gate", **{key: value for key, value in extension.items() if key != "snap"})

    if extension["extend"] and candidate["stop_reason"] is None:
        progress("extend_to_250")
        # Continue from current candidate weights already in memory by reloading last state.
        # Simpler: run remaining steps from the saved candidate.pt by a second call with offset picks.
        # For clarity and isolation, resume manually.
        model = candidate["model"]
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)
        # Fresh optimizer on resume is conservative; state from Accepted Adam would be better,
        # but we only extend when evidence exists and keep the same LR.
        rejected_streak = 0
        v_best = None
        v_stall = 0
        stop_reason = None
        for step in range(PILOT_STEPS, EXTEND_STEPS):
            batch = [train_windows[int(item)] for item in picks[step]]
            images, targets, valid = pack_batch(batch, train_crops, train_features)
            terms = terms_from_batch(model, device, images, targets, valid)
            before = {name: float(terms[name].detach()) for name in ("direction", "speed", "anchor")}
            loss = combine_terms(terms, weights)

            def evaluate_alpha(alpha: float, _images=images, _targets=targets, _valid=valid, _before=before):
                after_t = terms_from_batch(model, device, _images, _targets, _valid)
                after = {name: float(after_t[name].detach()) for name in ("direction", "speed", "anchor")}
                dual = dual_batch_ok(_before, after)
                progress_row = relative_pair_progress(_before, after)
                if progress_row["one_sided"] > ONE_SIDED_LIMIT and progress_row["balanced"] < 0.0:
                    dual = False
                if not dual:
                    empty = evaluate_constraints(
                        d5_ratio=2.0,
                        p95_ratio=2.0,
                        rank_ratio=0.0,
                        variance_ratio=0.0,
                        d90_ratio=0.0,
                        within_ratio=0.0,
                        anchor_mean=1.0,
                        cross_delta=1.0,
                        chord_ratio=0.0,
                        miss_increase=1.0,
                    )
                    empty.reasons = ["dual_batch"]
                    empty.passed = False
                    return {"dual_ok": False, "constraint": empty, "after_terms": after, "progress": progress_row}
                table = encode_tables(model, preserve_rows, preserve_crops, device)
                constraint = constraint_from_tables(
                    table,
                    preserve_features,
                    preserve_frozen,
                    preserve_rows,
                    pairs,
                    low,
                    high,
                    preserve_windows,
                    preserve_structure_proposed,
                    preserve_structure_frozen,
                    tau_fine,
                    tau_coarse,
                    keys,
                    proposed_cross,
                )
                return {"dual_ok": dual, "constraint": constraint, "after_terms": after, "progress": progress_row}

            result = constrained_step(model=model, optimizer=optimizer, parameters=trainable, loss=loss, clip=CLIP, before_terms=before, evaluate_alpha=evaluate_alpha)
            append_history(OUT / "candidate_history.jsonl", {"step": step + 1, "accepted": result["accepted"], "alpha": result["alpha"], "before": result["before_terms"], "after": result["after_terms"], "progress": result.get("progress"), "constraint": result.get("constraint")})
            if result["accepted"]:
                rejected_streak = 0
                speed_now = result["after_terms"]["speed"]
                if v_best is None or speed_now < v_best - 1e-6:
                    v_best = speed_now
                    v_stall = 0
                else:
                    v_stall += 1
                candidate["accepted"] += 1
            else:
                rejected_streak += 1
                v_stall += 1
            progress("train", role="candidate", step=step + 1, accepted=candidate["accepted"], rejected_streak=rejected_streak, alpha=result["alpha"])
            if step + 1 in (150, 200, 250):
                model.eval()
                snap = eval_snapshot(model, device, dev_rows, dev_crops, dev_windows, proposed_dev_features, frozen_dev, proposed_dev_structure, frozen_dev_structure, pairs, low, high, tau_fine, tau_coarse)
                snap.pop("table", None)
                candidate["checkpoints"][str(step + 1)] = snap
                torch.save({"trainable": model.trainable_state(), "step": step + 1, "role": "candidate", "weights": weights}, OUT / f"candidate_step{step + 1:03d}.pt")
                write_json(OUT / f"candidate_eval_step{step + 1:03d}.json", snap)
                model.train()
            if rejected_streak >= REJECT_STOP:
                stop_reason = "no_valid_updates"
                break
            if v_stall >= V_STALL_STEPS:
                stop_reason = "v_not_improving"
                break
        candidate["steps"] = step + 1
        candidate["stop_reason"] = stop_reason
        torch.save({"trainable": model.trainable_state(), "step": candidate["steps"], "role": "candidate", "weights": weights, "stop_reason": stop_reason}, OUT / "candidate.pt")

    # Choose best constrained checkpoint for final gates.
    best_step = None
    best_score = -1e9
    for step, snap in candidate["checkpoints"].items():
        if not (snap["preservation"]["passed"] and snap["a_point_ok"]):
            continue
        if not (snap["b_point_improving"]["e"] and snap["b_point_improving"]["v"]):
            continue
        score = float(snap["gains"]["conservative_paired"]["relative"] or 0) + float(snap["gains"]["conservative_speed"]["relative"] or 0)
        if score > best_score:
            best_score = score
            best_step = int(step)
    final_eval = None
    if best_step is not None:
        state = torch.load(OUT / f"candidate_step{best_step:03d}.pt", map_location="cpu", weights_only=True)
        final_model = load_student(device)
        final_model.load_trainable(state["trainable"])
        final_model.eval()
        final_eval = eval_snapshot(final_model, device, dev_rows, dev_crops, dev_windows, proposed_dev_features, frozen_dev, proposed_dev_structure, frozen_dev_structure, pairs, low, high, tau_fine, tau_coarse)
        final_table = final_eval.pop("table")
    else:
        final_model = candidate["model"].eval()
        final_eval = candidate["checkpoints"].get(str(candidate["steps"])) or next(iter(reversed(candidate["checkpoints"].values())), None)
        final_table = None

    abo_internal_pass = bool(
        final_eval
        and final_eval.get("preservation", {}).get("passed")
        and final_eval.get("a_point_ok")
        and final_eval.get("b_passed_strict")
    )

    anchor_report = None
    if abo_internal_pass or (final_eval and final_eval.get("b_point_improving", {}).get("e") and final_eval.get("b_point_improving", {}).get("v")):
        progress("anchor_control", budget=candidate["steps"])
        anchor_weights = {"anchor": 1.0, "direction": 0.0, "speed": 0.0, "keep": 0.0, "far": 0.0}
        anchor = train_constrained(
            role="anchor",
            weights=anchor_weights,
            device=device,
            train_crops=train_crops,
            train_features=train_features,
            train_windows=train_windows,
            picks=picks,
            preserve_rows=preserve_rows,
            preserve_crops=preserve_crops,
            preserve_windows=preserve_windows,
            preserve_proposed=preserve_features,
            preserve_frozen=preserve_frozen,
            preserve_structure_proposed=preserve_structure_proposed,
            preserve_structure_frozen=preserve_structure_frozen,
            preserve_keys_list=keys,
            preserve_cross=proposed_cross,
            pairs=pairs,
            low=low,
            high=high,
            tau_fine=tau_fine,
            tau_coarse=tau_coarse,
            max_steps=min(candidate["steps"], PILOT_STEPS if not extension.get("extend") else candidate["steps"]),
            checkpoint_steps=tuple(step for step in CHECKPOINT_STEPS if step <= candidate["steps"]),
            eval_ctx=eval_ctx,
            require_objective=False,
        )
        anchor_report = {key: value for key, value in anchor.items() if key != "model"}
        if final_table is not None:
            anchor_snap = eval_snapshot(anchor["model"], device, dev_rows, dev_crops, dev_windows, proposed_dev_features, frozen_dev, proposed_dev_structure, frozen_dev_structure, pairs, low, high, tau_fine, tau_coarse)
            anchor_table = anchor_snap.pop("table")
            cand_dir = family_direction(proposed_dev_features, final_table, dev_windows, tau_fine, tau_coarse)
            anc_dir = family_direction(proposed_dev_features, anchor_table, dev_windows, tau_fine, tau_coarse)
            versus_anchor = {
                key: paired_interval(column(anc_dir, key), column(cand_dir, key))
                for key in ("common_paired", "common_speed", "conservative_paired", "conservative_speed")
            }
            anchor_report["versus_candidate"] = versus_anchor
            anchor_report["final_eval"] = anchor_snap

    core50 = None
    if abo_internal_pass and final_model is not None:
        progress("core50_dev")
        core50 = maybe_core50(final_model, proposed, frozen, device)

    achieved = bool(
        abo_internal_pass
        and core50 is not None
        and core50["passed"]
        and anchor_report is not None
        and all(anchor_report.get("versus_candidate", {}).get(key, {}).get("ci95", [1, 1])[1] < 0 for key in ("common_paired", "common_speed", "conservative_paired", "conservative_speed"))
    )
    report = {
        "trained": True,
        "achieved": achieved,
        "method": design["method"],
        "differs_from_previous_constrained_learning": design["differs_from_constrained_whole"],
        "weights": weights,
        "tau_fine": tau_fine,
        "tau_coarse": tau_coarse,
        "smoke": smoke_result,
        "candidate": {
            "steps": candidate["steps"],
            "accepted": candidate["accepted"],
            "stop_reason": candidate["stop_reason"],
            "movement": candidate["movement"],
            "checkpoints": candidate["checkpoints"],
            "best_step": best_step,
            "final_eval": final_eval,
        },
        "extension": extension,
        "anchor_control": anchor_report,
        "abo_internal_pass": abo_internal_pass,
        "core50": core50,
        "feasible_direction_exists": bool(candidate["accepted"] > 0),
        "joint_ab_improvement": bool(final_eval and final_eval.get("b_point_improving", {}).get("e") and final_eval.get("b_point_improving", {}).get("v") and final_eval.get("a_point_ok")),
        "seconds": time.perf_counter() - started,
        "selection_unchanged": (SELECTION.stat().st_mtime, SELECTION.stat().st_size) == selection_before,
    }
    if not report["selection_unchanged"]:
        raise RuntimeError("selection.json changed")
    write_json(OUT / "pilot_report.json", report)
    progress("done", achieved=achieved, accepted=candidate["accepted"], stop_reason=candidate["stop_reason"])


if __name__ == "__main__":
    main()
