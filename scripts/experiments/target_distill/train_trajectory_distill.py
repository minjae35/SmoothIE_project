"""Trajectory-aware distillation of the saved optimized targets.

The feature term is the existing cosine loss. The added term matches the
student's adjacent change vector to the optimized target's change vector.
Both are divided by constants measured before the first update. Inference is
one RGB image. Internal-dev runs only if the training trajectory and B both
improve by the pre-set tenth.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import choose_families, family_rows, load_pair_table  # noqa: E402
from distill_target_features import (  # noqa: E402
    FEATURE_CACHE,
    MANIFEST,
    PROPOSED_WEIGHTS,
    STAGE1_TARGET,
    core50_retrieval,
    encode_bank,
    load_spins,
    load_student,
    score_candidate,
)
from eval_temporal_cache import load_proposed  # noqa: E402
from pilot_second_order import TERTILES, collect_windows  # noqa: E402
from pilot_smooth_distill import BATCH, CLIP, LR, SEED, STEPS, WEIGHT_DECAY, cosine_distill  # noqa: E402
from pilot_whole_partial import SELECTION  # noqa: E402
from smoothie.data.abo import ROI_AZIMUTHS  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "trajectory_distill"
TRAIN_TARGETS = ROOT / "outputs" / "smoothie_analysis" / "target_distill" / "train_targets.npz"
BUDGET_SECONDS = 30 * 60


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


def adjacent_pairs(rows: list[dict]) -> list[tuple[int, int, int]]:
    found = []
    for index, row in enumerate(rows):
        last = 72 if row["closed"] else 71
        for left in range(last):
            right = (left + 1) % 72
            if left in ROI_AZIMUTHS or right in ROI_AZIMUTHS:
                continue
            found.append((index, left, right))
    return found


def pair_schedule(count: int, steps: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    cursor = 0
    order = rng.permutation(count)
    picks = []
    for _step in range(steps):
        if cursor + BATCH > count:
            order = rng.permutation(count)
            cursor = 0
        picks.append(order[cursor : cursor + BATCH])
        cursor += BATCH
    return np.stack(picks)


def feature_mse(prediction: np.ndarray, target: np.ndarray) -> float:
    left = prediction / np.linalg.norm(prediction, axis=-1, keepdims=True)
    right = target / np.linalg.norm(target, axis=-1, keepdims=True)
    return float(np.mean(np.sum((left - right) ** 2, axis=-1)))


def feature_cosine_loss(prediction: np.ndarray, target: np.ndarray) -> float:
    left = prediction / np.linalg.norm(prediction, axis=-1, keepdims=True)
    right = target / np.linalg.norm(target, axis=-1, keepdims=True)
    return float(np.mean(1.0 - np.sum(left * right, axis=-1)))


def change_mse(prediction: np.ndarray, target: np.ndarray, pairs: list[tuple[int, int, int]]) -> float:
    left = prediction / np.linalg.norm(prediction, axis=-1, keepdims=True)
    right = target / np.linalg.norm(target, axis=-1, keepdims=True)
    error = []
    for index, start, end in pairs:
        delta = (left[index, end] - left[index, start]) - (right[index, end] - right[index, start])
        error.append(float(np.sum(delta ** 2)))
    return float(np.mean(error))


def brief(score: dict) -> dict:
    return {
        "windows": score["windows_scored"],
        "d5_upper": score["d5"]["upper95_one_sided"],
        "p95_upper": score["p95"]["upper95_one_sided"],
        "excess": score["direction"]["excess"]["relative"],
        "excess_hi": score["direction"]["excess"]["ci95"][1],
        "paired": score["direction"]["paired"]["relative"],
        "paired_hi": score["direction"]["paired"]["ci95"][1],
        "jerk": score["direction"]["jerk"]["relative"],
        "jerk_hi": score["direction"]["jerk"]["ci95"][1],
        "rank": score["preservation"]["rank_ratio"],
        "variance": score["preservation"]["variance_ratio"],
        "d90": score["preservation"]["d90_ratio"],
        "within": score["preservation"]["within_ratio"],
        "a_pass": bool(score["d5"]["upper95_one_sided"] <= 1.02 and score["p95"]["upper95_one_sided"] <= 1.02),
        "b_pass": bool(score["direction"]["excess"]["passes_10"] and score["direction"]["paired"]["passes_10"] and score["direction"]["jerk"]["passes_10"]),
        "preservation_pass": bool(score["preservation"]["passed"]),
        "passed": bool(score["passed"]),
    }


def trajectory_improved(initial_change: float, row: dict) -> bool:
    """Pre-set gate. Both the change vector and locked B must move.

    The change error must close a tenth of its initial value and beat the
    feature-only control. B uses the existing 10% rule on E, fixed E, and J.
    """
    student = row["student"]
    control = row["control"]
    closed = (initial_change - student["change_mse"]) / initial_change
    return bool(closed >= 0.10 and student["change_mse"] < control["change_mse"] and student["geometry"]["b_pass"])


def batch_loss(model, device, images: np.ndarray, targets: np.ndarray, chosen: np.ndarray, pairs: list[tuple[int, int, int]], feat_scale: float, motion_scale: float, trajectory: bool) -> tuple[torch.Tensor, float, float]:
    flat_images = images.reshape(-1, 224, 224, 3)
    selected = [pairs[int(index)] for index in chosen]
    batch = []
    for index, left, right in selected:
        batch.append(flat_images[index * 72 + left])
        batch.append(flat_images[index * 72 + right])
    tensor = torch.stack([torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).contiguous() for image in batch])
    encoded = model.encode_cls(normalize_uint8(tensor, device)).view(len(selected), 2, 768)
    target = torch.stack(
        [
            torch.from_numpy(np.stack([targets[index, left], targets[index, right]]).astype(np.float32))
            for index, left, right in selected
        ]
    ).to(device)
    student_unit = F.normalize(encoded, dim=-1)
    target_unit = F.normalize(target, dim=-1)
    feature = (1.0 - (student_unit * target_unit).sum(dim=-1)).mean()
    motion = (student_unit[:, 1] - student_unit[:, 0] - (target_unit[:, 1] - target_unit[:, 0])).square().sum(dim=-1).mean()
    loss = feature / feat_scale
    if trajectory:
        loss = loss + motion / motion_scale
    return loss, float(feature.detach()), float(motion.detach())


def train_steps(model, optimizer, device, images, targets, picks, pairs, feat_scale, motion_scale, trajectory, start: int, count: int) -> list[dict]:
    model.train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    history = []
    for step in range(count):
        loss, feature, motion = batch_loss(model, device, images, targets, picks[start + step], pairs, feat_scale, motion_scale, trajectory)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, CLIP))
        optimizer.step()
        history.append({"step": start + step + 1, "loss": float(loss.detach()), "feature": feature, "change_mse": motion, "grad_norm": grad_norm})
        if not np.isfinite(history[-1]["loss"]):
            raise RuntimeError("trajectory distillation loss is not finite")
    return history


def evaluate(model, device, images, proposed, optimized, frozen_table, proposed_table, rows, pairs_table, low, high, windows, spins, pairs) -> dict:
    encoded = encode_bank(model, device, images).astype(np.float64)
    geometry = score_candidate(proposed_table, encoded.astype(np.float32), frozen_table, rows, pairs_table, low, high, windows, spins)
    return {
        "feature_cosine_loss": feature_cosine_loss(encoded, optimized),
        "feature_mse": feature_mse(encoded, optimized),
        "change_mse": change_mse(encoded, optimized, pairs),
        "geometry": brief(geometry),
    }


def main() -> None:
    if STEPS != 500 or BATCH != 32 or LR != 1e-5 or WEIGHT_DECAY != 0.05 or SEED != 0 or CLIP != 1.0:
        raise RuntimeError("the existing distillation settings changed")
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    selection_before = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    proposed_before = (PROPOSED_WEIGHTS.stat().st_mtime, PROPOSED_WEIGHTS.stat().st_size)
    stored = np.load(TRAIN_TARGETS)
    manifest = json.loads(MANIFEST.read_text())
    rows = family_rows(list(manifest["families"]))
    spins = [row["spin_id"] for row in rows]
    if [str(item) for item in stored["spins"]] != spins:
        raise RuntimeError("the saved target cache is not the 162-family manifest order")
    confirmation = set(json.loads((ROOT / "outputs" / "smoothie_analysis" / "metric_validity" / "protocol.json").read_text())["protocol"]["confirmation_split"]["families"])
    dev_names = choose_families()["internal_dev"]
    if {row["family"] for row in rows} & (confirmation | set(dev_names)):
        raise RuntimeError("training families overlap a held-out split")
    proposed = stored["proposed"].astype(np.float32)
    optimized = stored["optimized"].astype(np.float32)
    frozen = stored["frozen"].astype(np.float32)
    edges = json.loads(Path(TERTILES).read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    pair_table = load_pair_table(set(spins))
    windows = collect_windows(rows, pair_table, low, high)
    if len(windows) != 3049:
        raise RuntimeError(f"train window count changed: {len(windows)}")
    pairs = adjacent_pairs(rows)
    if len(pairs) < BATCH:
        raise RuntimeError("not enough adjacent views")
    progress("load_images", families=len(rows), pairs=len(pairs), windows=len(windows))
    images = load_spins(rows)
    device = torch.device("cuda:0")
    reference = load_student(device, True)
    initial = encode_bank(reference, device, images).astype(np.float64)
    feat_scale = feature_cosine_loss(initial, optimized)
    motion_scale = change_mse(initial, optimized, pairs)
    if feat_scale <= 0 or motion_scale <= 0:
        raise RuntimeError("a fixed training scale is not positive")
    del reference
    torch.cuda.empty_cache()
    proposed_table = {(spin, azimuth): proposed[index, azimuth] for index, spin in enumerate(spins) for azimuth in range(72)}
    frozen_table = {(spin, azimuth): frozen[index, azimuth] for index, spin in enumerate(spins) for azimuth in range(72)}
    picks = pair_schedule(len(pairs), 200)
    runs = {}
    models = {}
    optimizers = {}
    for name, trajectory in (("control", False), ("student", True)):
        model = load_student(device, True)
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizers[name] = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)
        models[name] = model
        runs[name] = {"trajectory_loss": trajectory, "history": [], "checkpoints": {}}
    progress("scales", feature=feat_scale, change_mse=motion_scale)
    cursor = 0
    confirmed = False
    for checkpoint in (50, 100, 200):
        if checkpoint == 200 and not confirmed:
            break
        if time.perf_counter() - started > BUDGET_SECONDS:
            progress("budget_stop", step=cursor)
            break
        count = checkpoint - cursor
        for name, trajectory in (("control", False), ("student", True)):
            runs[name]["history"].extend(
                train_steps(models[name], optimizers[name], device, images, optimized, picks, pairs, feat_scale, motion_scale, trajectory, cursor, count)
            )
            runs[name]["checkpoints"][str(checkpoint)] = evaluate(
                models[name], device, images, proposed, optimized, frozen_table, proposed_table, rows, pair_table, low, high, windows, spins, pairs
            )
            progress("checkpoint", model=name, step=checkpoint, feature=runs[name]["checkpoints"][str(checkpoint)]["feature_cosine_loss"], change=runs[name]["checkpoints"][str(checkpoint)]["change_mse"], b=runs[name]["checkpoints"][str(checkpoint)]["geometry"]["b_pass"])
        cursor = checkpoint
        if checkpoint == 100:
            confirmed = trajectory_improved(motion_scale, {"student": runs["student"]["checkpoints"]["100"], "control": runs["control"]["checkpoints"]["100"]})
            progress("stop_check", confirmed=confirmed)
            if not confirmed:
                break
    internal = None
    retrieval = None
    if confirmed and "200" in runs["student"]["checkpoints"]:
        dev_rows = family_rows(dev_names)
        if {row["family"] for row in dev_rows} & confirmation:
            raise RuntimeError("internal-dev overlaps confirmation")
        dev_spins = [row["spin_id"] for row in dev_rows]
        dev_images = load_spins(dev_rows)
        encoded = encode_bank(models["student"], device, dev_images).astype(np.float32)
        cached = load_proposed()
        payload = np.load(FEATURE_CACHE, allow_pickle=True)
        frozen_dev = {(str(spin), int(azimuth)): np.asarray(vector, dtype=np.float64) for spin, azimuth, vector in zip(payload["spins"], payload["azimuths"], payload["frozen_cls"])}
        dev_proposed = {(spin, azimuth): cached[(spin, azimuth)] for spin in dev_spins for azimuth in range(72)}
        dev_frozen = {(spin, azimuth): frozen_dev[(spin, azimuth)] for spin in dev_spins for azimuth in range(72)}
        dev_pairs = load_pair_table(set(dev_spins))
        dev_windows = collect_windows(dev_rows, dev_pairs, low, high)
        if len(dev_windows) != 1199:
            raise RuntimeError(f"internal-dev window count changed: {len(dev_windows)}")
        dev_score = score_candidate(dev_proposed, encoded, dev_frozen, dev_rows, dev_pairs, low, high, dev_windows, dev_spins)
        internal = brief(dev_score)
        if dev_score["passed"]:
            proposed_model = load_student(device, True)
            retrieval = core50_retrieval(models["student"], proposed_model, device)
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection_before or (PROPOSED_WEIGHTS.stat().st_mtime, PROPOSED_WEIGHTS.stat().st_size) != proposed_before:
        raise RuntimeError("a protected file changed")
    report = {
        "new_signal": {
            "target_distillation": "per-view cosine only",
            "anchor_motion": "a shared linear map matched cached features to their own three-step velocity, not this optimized adjacent change",
            "second_order": "excess angle and log speed ratio against Proposed, not the optimized change vector",
            "this_run": "cosine to the optimized feature plus squared error of the adjacent unit change vector",
        },
        "scales_fixed_before_training": {"feature_cosine_loss": feat_scale, "change_mse": motion_scale},
        "optimizer": {"lr": LR, "weight_decay": WEIGHT_DECAY, "clip": CLIP, "pairs_per_step": BATCH, "seed": SEED, "shifts": False},
        "stop_rule": "at step 100 the change MSE must close 10% of its initial value, beat the control, and train B must pass the locked 10% rule",
        "confirmed_on_train": confirmed,
        "runs": {name: {"trajectory_loss": payload["trajectory_loss"], "checkpoints": payload["checkpoints"]} for name, payload in runs.items()},
        "internal_dev": internal,
        "retrieval": retrieval,
        "succeeded": bool(internal and internal["passed"] and retrieval and retrieval.get("passed")),
        "seconds": time.perf_counter() - started,
    }
    write_json(OUT / "report.json", report)
    print(json.dumps({"confirmed": confirmed, "seconds": round(report["seconds"], 1)}), flush=True)


if __name__ == "__main__":
    main()
