"""Distill Stage-1 target features into a single-image student.

Targets are optimized on the 162 ABO train families used by the successful
distillation. Those families are disjoint from internal-dev and from the
confirmation 32. The student and the control start from Proposed, see one RGB
image, and match a 768-d target with the existing cosine loss. Internal-dev is
scored only after training. CORe50 development runs only if every geometric
gate passes.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import (  # noqa: E402
    choose_families,
    encode_list,
    family_rows,
    load_pair_table,
    paired_interval,
    retrieval_by_object,
)
from eval_fourier_proposed import contrast, family_scores  # noqa: E402
from eval_temporal_cache import load_proposed  # noqa: E402
from optimize_target_features import GATE_WEIGHT, LR as FEATURE_LR, angle, rank_and_variance  # noqa: E402
from pilot_second_order import (  # noqa: E402
    TERTILES,
    collect_windows,
    column,
    preservation_point,
    ratio_upper,
    structure_report,
)
from pilot_smooth_distill import (  # noqa: E402
    BATCH,
    CLIP,
    LR,
    SEED,
    SHIFTS,
    STEPS,
    WEIGHT_DECAY,
    BlockStudent,
    cosine_distill,
    make_schedule,
)
from pilot_whole_partial import SELECTION, official_crop, shift_white  # noqa: E402
from smoothie.data.abo import NEAR_STATIC, ROI_AZIMUTHS  # noqa: E402
from smoothie.engine.constrained_update import cross_family_cosine, family_means  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "target_distill"
PROTOCOL = ROOT / "outputs" / "smoothie_analysis" / "metric_validity" / "protocol.json"
MANIFEST = ROOT / "outputs" / "smoothie_analysis" / "whole_partial" / "manifest.json"
PROPOSED_WEIGHTS = ROOT / "outputs" / "smoothie_analysis" / "smooth_distill" / "proposed.pt"
FEATURE_CACHE = ROOT / "outputs" / "smoothie_analysis" / "vjepa_b" / "features.npz"
STAGE1_TARGET = ROOT / "outputs" / "smoothie_analysis" / "target_features" / "target.pt"
BUDGET_SECONDS = 25 * 60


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


def progress(stage: str, **extra) -> None:
    payload = {"stage": stage, **extra}
    write_json(OUT / "progress.json", payload)
    print(json.dumps(payload), flush=True)


def load_student(device: torch.device, proposed: bool) -> BlockStudent:
    model = BlockStudent().to(device).eval()
    if proposed:
        state = torch.load(PROPOSED_WEIGHTS, map_location="cpu", weights_only=True)
        model.load_trainable(state["trainable"])
        model.eval()
    return model


def load_spins(rows: list[dict]) -> np.ndarray:
    def one(row: dict) -> np.ndarray:
        return np.stack([official_crop(row["spin_id"], azimuth, row["square"]) for azimuth in range(72)])

    with ThreadPoolExecutor(max_workers=16) as pool:
        return np.stack(list(pool.map(one, rows)))


def encode_bank(model, device: torch.device, images: np.ndarray) -> np.ndarray:
    flat = images.reshape(-1, *images.shape[-3:])
    rows = []
    for start in range(0, len(flat), 256):
        rows.append(encode_list(model, device, [flat[index] for index in range(start, min(start + 256, len(flat)))]))
    encoded = np.concatenate(rows, axis=0)
    return encoded.reshape(images.shape[0], images.shape[1], 768).astype(np.float32)


def score_candidate(proposed_table: dict, candidate: np.ndarray, frozen_table: dict, rows: list[dict], pairs: dict, low: float, high: float, windows: list[dict], spins: list[str]) -> dict:
    table = {(spin, azimuth): candidate[index, azimuth] for index, spin in enumerate(spins) for azimuth in range(72)}
    proposed_structure = structure_report(proposed_table, rows, pairs, low, high)
    structure = structure_report(table, rows, pairs, low, high)
    frozen_structure = structure_report(frozen_table, rows, pairs, low, high)
    current = family_scores(proposed_table, table, windows, lambda _window: True)
    baseline = family_scores(proposed_table, proposed_table, windows, lambda _window: True)

    def col(scored, key):
        return {family: values[key] for family, values in scored.items()}

    direction = {
        "excess": contrast(col(baseline, "excess"), col(current, "excess")),
        "paired": contrast(col(baseline, "paired"), col(current, "paired")),
        "jerk": contrast(col(baseline, "jerk"), col(current, "jerk")),
    }
    d5 = ratio_upper(column(proposed_structure["distances"], "d5"), column(structure["distances"], "d5"))
    p95 = ratio_upper(column(proposed_structure["distances"], "p95"), column(structure["distances"], "p95"))
    preservation = preservation_point(structure, proposed_structure, frozen_structure)
    cross_delta = cross_family_cosine(family_means(table, rows)) - cross_family_cosine(family_means(proposed_table, rows))
    windows_scored = int(sum(row["n"] for row in current.values()))
    passed = bool(
        d5["upper95_one_sided"] <= 1.02
        and p95["upper95_one_sided"] <= 1.02
        and direction["excess"]["passes_10"]
        and direction["paired"]["passes_10"]
        and direction["jerk"]["passes_10"]
        and preservation["passed"]
        and windows_scored == len(windows)
    )
    return {
        "windows_locked": len(windows),
        "windows_scored": windows_scored,
        "d5": d5,
        "p95": p95,
        "direction": direction,
        "preservation": preservation,
        "cross_delta": cross_delta,
        "below_tau": float(np.mean([row["below_tau"] for row in current.values()])),
        "passed": passed,
    }


def compact(score: dict, step: int) -> dict:
    return {
        "step": step,
        "passed": score["passed"],
        "windows": score["windows_scored"],
        "d5": round(score["d5"]["point"], 4),
        "d5_upper": round(score["d5"]["upper95_one_sided"], 4),
        "p95_upper": round(score["p95"]["upper95_one_sided"], 4),
        "excess": round(score["direction"]["excess"]["relative"], 4),
        "excess_hi": round(score["direction"]["excess"]["ci95"][1], 4),
        "paired": round(score["direction"]["paired"]["relative"], 4),
        "paired_hi": round(score["direction"]["paired"]["ci95"][1], 4),
        "jerk": round(score["direction"]["jerk"]["relative"], 4),
        "jerk_hi": round(score["direction"]["jerk"]["ci95"][1], 4),
        "rank": round(score["preservation"]["rank_ratio"], 4),
        "variance": round(score["preservation"]["variance_ratio"], 4),
        "d90": round(score["preservation"]["d90_ratio"], 4),
        "within": round(score["preservation"]["within_ratio"], 4),
        "cross_delta": round(score["cross_delta"], 5),
    }


def optimize_features(base: np.ndarray, frozen: np.ndarray, rows: list[dict], pairs: dict, low: float, high: float, windows: list[dict], device: torch.device) -> tuple[np.ndarray, dict]:
    spins = [row["spin_id"] for row in rows]
    spin_index = {spin: index for index, spin in enumerate(spins)}
    reference = torch.tensor(base, device=device)
    raw = torch.nn.Parameter(reference.clone())
    window_index = torch.tensor(
        [[spin_index[window["spin_id"]] * 72 + int(slot) for slot in window["slots"][:5]] for window in windows],
        device=device,
        dtype=torch.long,
    )
    small_pairs = []
    long_pairs = []
    for row in rows:
        spin = row["spin_id"]
        for (left, right), pair in pairs[spin].items():
            if left in ROI_AZIMUTHS or right in ROI_AZIMUTHS:
                continue
            change = float(pair["change"])
            if not (NEAR_STATIC < change <= low):
                continue
            small_pairs.append((spin_index[spin], spin_index[spin] * 72 + left, spin_index[spin] * 72 + right))
        for azimuth in range(72):
            other = (azimuth + 18) % 72
            if azimuth in ROI_AZIMUTHS or other in ROI_AZIMUTHS:
                continue
            long_pairs.append((spin_index[spin] * 72 + azimuth, spin_index[spin] * 72 + other))
    small_index = torch.tensor(small_pairs, device=device, dtype=torch.long)
    long_index = torch.tensor(long_pairs, device=device, dtype=torch.long)
    family_names = [row["family"] for row in rows]
    proposed_table = {(spin, azimuth): base[spin_index[spin], azimuth] for spin in spins for azimuth in range(72)}
    frozen_table = {(spin, azimuth): frozen[spin_index[spin], azimuth] for spin in spins for azimuth in range(72)}
    proposed_structure = structure_report(proposed_table, rows, pairs, low, high)
    frozen_structure = structure_report(frozen_table, rows, pairs, low, high)
    frozen_rank = frozen_structure["rank"]["normalized_effective_rank"]
    frozen_variance = frozen_structure["rank"]["mean_variance"]
    frozen_d90 = float(np.mean([row["d90"] for row in frozen_structure["distances"].values()]))
    row_family = {row["family"]: index for index, row in enumerate(rows)}
    family_index = torch.tensor([row_family[window["family"]] for window in windows], device=device, dtype=torch.long)
    family_weight = (1.0 / torch.bincount(family_index).float()[family_index]) / len(row_family)
    with torch.no_grad():
        proposed_points = F.normalize(reference, dim=-1).reshape(-1, 768)[window_index]
        proposed_coarse = angle(proposed_points[:, 2] - proposed_points[:, 0], proposed_points[:, 4] - proposed_points[:, 2])
    proposed_d5 = torch.tensor([proposed_structure["distances"][family]["d5"] for family in family_names], device=device)
    proposed_p95 = torch.tensor([proposed_structure["distances"][family]["p95"] for family in family_names], device=device)

    def family_mean(values: torch.Tensor) -> torch.Tensor:
        return (values * family_weight).sum()

    def b_terms(unit: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        points = unit.reshape(-1, 768)[window_index]
        chords = points[:, 1:] - points[:, :-1]
        fine = angle(chords[:, 1], chords[:, 2])
        coarse = angle(points[:, 2] - points[:, 0], points[:, 4] - points[:, 2])
        excess = family_mean(torch.relu(fine - 0.5 * coarse))
        paired = family_mean(torch.relu(fine - 0.5 * proposed_coarse))
        lengths = chords.norm(dim=-1).clamp_min(1e-6)
        jerk = family_mean((lengths.log()[:, 2:] - 2 * lengths.log()[:, 1:-1] + lengths.log()[:, :-2]).abs().mean(dim=-1))
        floor = torch.relu(1e-4 - lengths).mean()
        return excess, paired, jerk, floor

    with torch.no_grad():
        start_excess, start_paired, start_jerk, _floor = b_terms(F.normalize(raw, dim=-1))
    optimizer = torch.optim.Adam([raw], lr=FEATURE_LR)
    upper_index = torch.triu_indices(len(spins), len(spins), offset=1, device=device)
    with torch.no_grad():
        proposed_means = F.normalize(F.normalize(reference, dim=-1).mean(dim=1), dim=-1)
        proposed_cross = (proposed_means @ proposed_means.T)[upper_index[0], upper_index[1]].mean()
        proposed_within = (reference - reference.mean(dim=1, keepdim=True)).square().sum(dim=-1).mean()

    def objective() -> torch.Tensor:
        unit = F.normalize(raw, dim=-1)
        excess, paired, jerk, floor = b_terms(unit)
        flat = unit.reshape(-1, 768)
        small_distance = 1.0 - (flat[small_index[:, 1]] * flat[small_index[:, 2]]).sum(dim=-1)
        spin_of = small_index[:, 0]
        sums = torch.zeros(len(spins), device=device).scatter_add(0, spin_of, small_distance)
        counts = torch.zeros(len(spins), device=device).scatter_add(0, spin_of, torch.ones_like(small_distance))
        d5_ratio = (sums / counts.clamp_min(1.0)) / proposed_d5
        p95_ratio = torch.stack([torch.quantile(small_distance[spin_of == spin_id], 0.95) for spin_id in range(len(spins))]) / proposed_p95
        long_distance = 1.0 - (flat[long_index[:, 0]] * flat[long_index[:, 1]]).sum(dim=-1)
        long_spin = long_index[:, 0] // 72
        long_sums = torch.zeros(len(spins), device=device).scatter_add(0, long_spin, long_distance)
        long_counts = torch.zeros(len(spins), device=device).scatter_add(0, long_spin, torch.ones_like(long_distance))
        d90_ratio = (long_sums / long_counts.clamp_min(1.0)).mean() / frozen_d90
        within_ratio = (unit - unit.mean(dim=1, keepdim=True)).square().sum(dim=-1).mean() / proposed_within
        means = F.normalize(unit.mean(dim=1), dim=-1)
        cross = (means @ means.T)[upper_index[0], upper_index[1]].mean()
        current_rank, current_variance = rank_and_variance(unit)
        penalties = [
            torch.relu(d5_ratio - 1.02).mean(),
            torch.relu(p95_ratio - 1.02).mean(),
            torch.relu(0.90 * frozen_rank - current_rank),
            torch.relu(0.90 * frozen_variance - current_variance),
            torch.relu(0.90 - d90_ratio) + torch.relu(d90_ratio - 1.10),
            torch.relu(0.90 - within_ratio),
            torch.relu((cross - proposed_cross).abs() - 0.02),
            floor,
        ]
        smoothness = excess / start_excess + paired / start_paired + jerk / start_jerk
        return smoothness + GATE_WEIGHT * torch.stack(penalties).square().sum()

    started = time.perf_counter()
    history = []
    secured = None
    step = 0

    def record(step_id: int, loss_value: float | None) -> dict:
        array = F.normalize(raw.detach(), dim=-1).cpu().numpy()
        score = score_candidate(proposed_table, array, frozen_table, rows, pairs, low, high, windows, spins)
        history.append(compact(score, step_id))
        print(json.dumps(history[-1] | {"loss": loss_value}), flush=True)
        return score

    record(0, None)
    while time.perf_counter() - started < BUDGET_SECONDS and step < 4000:
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([raw], 1.0)
        optimizer.step()
        step += 1
        if step % 100 == 0:
            score = record(step, float(loss.detach()))
            if score["passed"]:
                secured = score
                break
    optimized = F.normalize(raw.detach(), dim=-1).cpu().numpy().astype(np.float32)
    return optimized, {
        "steps": step,
        "seconds": time.perf_counter() - started,
        "target_secured": bool(secured and secured["passed"]),
        "secured_point": secured,
        "history": history,
        "feature_lr": FEATURE_LR,
        "gate_weight": GATE_WEIGHT,
    }


def train_role(name: str, model: BlockStudent, device: torch.device, images: np.ndarray, targets: np.ndarray, picks: np.ndarray, shifts: np.ndarray, errors: list) -> None:
    try:
        torch.cuda.set_device(device)
        model.train()
        frozen_probe = model.backbone.blocks[0].norm1.weight.detach().cpu().clone()
        initial = model.trainable_state()
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)
        history = []
        for step in range(STEPS):
            batch_images = [shift_white(images[int(index)], *SHIFTS[int(shift)]) for index, shift in zip(picks[step], shifts[step])]
            tensor = torch.stack([torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).contiguous() for image in batch_images])
            target = torch.from_numpy(targets[picks[step]]).to(device)
            student = model.encode_cls(normalize_uint8(tensor, device))
            loss = cosine_distill(student, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, CLIP))
            optimizer.step()
            with torch.no_grad():
                cosine = float((F.normalize(student, dim=-1) * F.normalize(target, dim=-1)).sum(dim=-1).mean())
            history.append({"step": step + 1, "loss": float(loss.detach()), "cosine": cosine, "grad_norm": grad_norm})
            if step + 1 in {1, 50, 250, 500}:
                print(json.dumps({"model": name, "step": step + 1, "loss": history[-1]["loss"], "cosine": cosine, "grad_norm": grad_norm}), flush=True)
            if not np.isfinite(history[-1]["loss"]):
                raise RuntimeError(f"{name} loss is not finite")
        if not torch.equal(model.backbone.blocks[0].norm1.weight.detach().cpu(), frozen_probe):
            raise RuntimeError(f"{name} changed a frozen block")
        changed = model.trainable_state()
        movement = float(np.mean([torch.linalg.vector_norm(changed[key] - initial[key]).item() for key in initial]))
        torch.save({"trainable": changed, "step": STEPS, "role": name}, OUT / f"{name}.pt")
        write_json(OUT / f"{name}_train.json", {"movement_l2_mean": movement, "loss_start": history[0]["loss"], "loss_end": history[-1]["loss"], "cosine_start": history[0]["cosine"], "cosine_end": history[-1]["cosine"]})
        del model
        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        errors.append(exc)
        raise


def residual_fit(source: np.ndarray, edited: np.ndarray, prediction: np.ndarray) -> dict:
    delta = edited - source
    moved = prediction - source
    scale = np.sum(delta * delta, axis=-1)
    captured = np.sum(moved * delta, axis=-1) / np.maximum(scale, 1e-12)
    cosine_source = np.sum(source * edited, axis=-1)
    cosine_prediction = np.sum(prediction * edited, axis=-1)
    return {
        "source_to_target_cosine": float(cosine_source.mean()),
        "prediction_to_target_cosine": float(cosine_prediction.mean()),
        "prediction_to_source_cosine": float(np.sum(prediction * source, axis=-1).mean()),
        "residual_capture": float(captured.mean()),
        "feature_l2": float(np.linalg.norm(delta, axis=-1).mean()),
    }


def core50_retrieval(student: BlockStudent, proposed: BlockStudent, device: torch.device) -> dict:
    from analyze_core50_trajectory import load_frame
    from readout_data import list_sequences
    from smoothie.data.core50 import DEV_CATEGORIES, DEV_GALLERY_SESSION, DEV_QUERY_SESSIONS, assert_development, development_protocol

    assert_development(development_protocol())
    sequences = list_sequences()
    rows = []
    images = []
    allowed_sessions = {DEV_GALLERY_SESSION, *DEV_QUERY_SESSIONS}
    for sequence in sequences:
        if int(sequence["category"]) not in DEV_CATEGORIES or int(sequence["session"]) not in allowed_sessions:
            raise RuntimeError("a CORe50 sequence left development")
        for path in sequence["paths"]:
            rows.append({"frame": f"s{sequence['session']}/{sequence['object_id']}/{path.stem}", "object_id": sequence["object_id"], "session": int(sequence["session"]), "category": int(sequence["category"])})
            images.append(load_frame(path))
    progress("core50_encode", frames=len(images))

    def encode_flat(model, rows_images: list[np.ndarray]) -> np.ndarray:
        encoded_rows = []
        for start in range(0, len(rows_images), 256):
            encoded_rows.append(encode_list(model, device, rows_images[start : start + 256]))
        return np.concatenate(encoded_rows, axis=0)

    encoded = {"proposed": encode_flat(proposed, images), "student": encode_flat(student, images)}
    features = {name: {row["frame"]: encoded[name][index] for index, row in enumerate(rows)} for name in encoded}
    scored = {name: retrieval_by_object(features[name], rows) for name in features}

    def column_of(name: str, metric: str) -> dict[str, float]:
        return {key: value[metric] for key, value in scored[name].items()}

    contrast_rows = {
        metric: paired_interval(column_of("proposed", metric), column_of("student", metric))
        for metric in ("mAP", "recall_at_1")
    }
    means = {name: {metric: float(np.mean([row[metric] for row in values.values()])) for metric in ("mAP", "recall_at_1")} for name, values in scored.items()}
    passed = bool(contrast_rows["mAP"]["lower95_one_sided"] > -0.002 and contrast_rows["recall_at_1"]["lower95_one_sided"] > -0.005)
    return {"means": means, "student_minus_proposed": contrast_rows, "passed": passed, "frames": len(images), "split": "development"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    selection_before = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    proposed_before = (PROPOSED_WEIGHTS.stat().st_mtime, PROPOSED_WEIGHTS.stat().st_size)
    if SHIFTS != ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)):
        raise RuntimeError("the distillation shifts changed")
    manifest = json.loads(MANIFEST.read_text())
    confirmation = set(json.loads(PROTOCOL.read_text())["protocol"]["confirmation_split"]["families"])
    train_names = list(manifest["families"])
    holdout = set(manifest["internal_holdout_families"])
    if set(train_names) & holdout or set(train_names) & confirmation or holdout & confirmation:
        raise RuntimeError("train families overlap internal-dev or the confirmation split")
    if set(choose_families()["internal_dev"]) != holdout:
        raise RuntimeError("the manifest holdout is not the locked internal-dev split")
    rows = family_rows(train_names)
    if {row["family"] for row in rows} & (holdout | confirmation):
        raise RuntimeError("a selected spin family is reserved")
    edges = json.loads(Path(TERTILES).read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    pairs = load_pair_table({row["spin_id"] for row in rows})
    windows = collect_windows(rows, pairs, low, high)
    progress("load_train_images", families=len(rows), windows=len(windows))
    images = load_spins(rows)
    device0 = torch.device("cuda:0")
    device1 = torch.device("cuda:1")
    progress("encode_train_features")
    proposed_model = load_student(device0, True)
    proposed = encode_bank(proposed_model, device0, images)
    del proposed_model
    frozen_model = load_student(device0, False)
    frozen = encode_bank(frozen_model, device0, images)
    del frozen_model
    torch.cuda.empty_cache()
    progress("optimize_targets")
    optimized, optimization = optimize_features(proposed, frozen, rows, pairs, low, high, windows, device0)
    np.savez_compressed(
        OUT / "train_targets.npz",
        families=np.array([row["family"] for row in rows]),
        spins=np.array([row["spin_id"] for row in rows]),
        proposed=proposed,
        optimized=optimized,
        frozen=frozen,
    )
    optimization["feature_cosine_to_proposed"] = float(np.sum(proposed * optimized, axis=-1).mean())
    write_json(OUT / "target_optimization.json", optimization)
    if not optimization["target_secured"]:
        report = {"target_secured": False, "student_trained": False, "optimization": optimization, "confirmation_families_used": False, "internal_dev_used_for_training": False}
        if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection_before or (PROPOSED_WEIGHTS.stat().st_mtime, PROPOSED_WEIGHTS.stat().st_size) != proposed_before:
            raise RuntimeError("a protected file changed")
        write_json(OUT / "report.json", report)
        progress("stopped", reason="train targets missed the locked gates")
        return
    progress("train", steps=STEPS, batch=BATCH, lr=LR)
    flat_images = images.reshape(-1, 224, 224, 3)
    picks, shifts = make_schedule(len(flat_images))
    errors: list[BaseException] = []
    student = load_student(device0, True)
    control = load_student(device1, True)
    threads = [
        threading.Thread(target=train_role, args=("student", student, device0, flat_images, optimized.reshape(-1, 768), picks, shifts, errors)),
        threading.Thread(target=train_role, args=("control", control, device1, flat_images, proposed.reshape(-1, 768), picks, shifts, errors)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    del student, control, frozen
    torch.cuda.empty_cache()
    progress("encode_trained_train")
    trained = {}
    for name, device in (("student", device0), ("control", device1)):
        model = load_student(device, True)
        model.load_trainable(torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=True)["trainable"])
        trained[name] = encode_bank(model, device, images)
        del model
    train_fit = {
        "student": residual_fit(proposed, optimized, trained["student"]),
        "control": residual_fit(proposed, optimized, trained["control"]),
    }
    del images, trained
    torch.cuda.empty_cache()
    progress("encode_internal_dev")
    dev_rows = family_rows(choose_families()["internal_dev"])
    if {row["family"] for row in dev_rows} & set(train_names):
        raise RuntimeError("internal-dev leaked into training")
    dev_images = load_spins(dev_rows)
    dev_spins = [row["spin_id"] for row in dev_rows]
    cached_proposed = load_proposed()
    payload = np.load(FEATURE_CACHE, allow_pickle=True)
    cached_frozen = {(str(spin), int(azimuth)): np.asarray(vector, dtype=np.float64) for spin, azimuth, vector in zip(payload["spins"], payload["azimuths"], payload["frozen_cls"])}
    check_model = load_student(device0, True)
    fresh = encode_bank(check_model, device0, dev_images[:2])
    cached = np.stack([[cached_proposed[(dev_spins[index], azimuth)] for azimuth in range(72)] for index in range(2)])
    agreement = float(np.sum(fresh * cached, axis=-1).mean())
    if agreement < 0.999:
        raise RuntimeError(f"fresh Proposed features do not match the internal-dev cache, cosine {agreement}")
    del check_model
    dev_encoded = {}
    for name, device in (("student", device0), ("control", device1)):
        model = load_student(device, False)
        model.load_trainable(torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=True)["trainable"])
        dev_encoded[name] = encode_bank(model, device, dev_images)
        del model
    stage1 = torch.load(STAGE1_TARGET, map_location="cpu", weights_only=True).numpy()
    if tuple(stage1.shape) != (len(dev_rows), 72, 768):
        raise RuntimeError("the Stage 1 target is not aligned with internal-dev")
    proposed_dev = np.stack([[cached_proposed[(spin, azimuth)] for azimuth in range(72)] for spin in dev_spins]).astype(np.float32)
    frozen_dev = np.stack([[cached_frozen[(spin, azimuth)] for azimuth in range(72)] for spin in dev_spins]).astype(np.float32)
    dev_pairs = load_pair_table(set(dev_spins))
    dev_windows = collect_windows(dev_rows, dev_pairs, low, high)
    if len(dev_windows) != 1199:
        raise RuntimeError(f"internal-dev window count changed: {len(dev_windows)}")
    proposed_table = {(spin, azimuth): proposed_dev[index, azimuth] for index, spin in enumerate(dev_spins) for azimuth in range(72)}
    frozen_table = {(spin, azimuth): frozen_dev[index, azimuth] for index, spin in enumerate(dev_spins) for azimuth in range(72)}
    representations = {
        "proposed": proposed_dev,
        "optimized_target": stage1.astype(np.float32),
        "student": dev_encoded["student"],
        "control": dev_encoded["control"],
    }
    dev_scores = {}
    for name, array in representations.items():
        if name == "proposed":
            continue
        dev_scores[name] = score_candidate(proposed_table, array, frozen_table, dev_rows, dev_pairs, low, high, dev_windows, dev_spins)
        progress("scored", split="internal_dev", model=name, passed=dev_scores[name]["passed"])
    transfer = {
        "student": residual_fit(proposed_dev, stage1.astype(np.float32), dev_encoded["student"]),
        "control": residual_fit(proposed_dev, stage1.astype(np.float32), dev_encoded["control"]),
    }
    geometry_passed = bool(dev_scores["student"]["passed"])
    retrieval = None
    if geometry_passed:
        progress("core50")
        retrieval_model = load_student(device0, False)
        retrieval_model.load_trainable(torch.load(OUT / "student.pt", map_location="cpu", weights_only=True)["trainable"])
        proposed_model = load_student(device0, True)
        retrieval = core50_retrieval(retrieval_model, proposed_model, device0)
    report = {
        "student_trained": True,
        "train_families": len(rows),
        "train_windows": len(windows),
        "internal_dev_used_for_training": False,
        "confirmation_families_used": False,
        "official_test": False,
        "davis": False,
        "initialization": "proposed.pt",
        "loss": "mean 1 - cosine",
        "steps": STEPS,
        "batch": BATCH,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "target_optimization": {key: optimization[key] for key in ("steps", "seconds", "target_secured", "feature_cosine_to_proposed", "history")},
        "train_residual": train_fit,
        "internal_dev_agreement_with_cache": agreement,
        "internal_dev": {name: compact(score, 0) | {"passed": score["passed"], "direction_ci": {key: score["direction"][key]["ci95"] for key in ("excess", "paired", "jerk")}} for name, score in dev_scores.items()},
        "internal_dev_residual_to_stage1_target": transfer,
        "geometry_passed": geometry_passed,
        "retrieval": retrieval,
        "succeeded": bool(geometry_passed and (retrieval is None or retrieval["passed"])),
    }
    if geometry_passed and retrieval is not None:
        report["succeeded"] = bool(retrieval["passed"])
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection_before or (PROPOSED_WEIGHTS.stat().st_mtime, PROPOSED_WEIGHTS.stat().st_size) != proposed_before:
        raise RuntimeError("a protected file changed")
    write_json(OUT / "report.json", report)
    progress("done", geometry=geometry_passed, succeeded=report["succeeded"])


if __name__ == "__main__":
    main()
