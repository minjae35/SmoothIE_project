"""Clean-input distillation. Same Stage-2 settings, without shifts.

One 100-step run. Internal-dev is scored only if the student has learned
the optimized target on the training families under the existing B bar.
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
from pilot_smooth_distill import BATCH, CLIP, LR, SEED, STEPS, WEIGHT_DECAY, cosine_distill, make_schedule  # noqa: E402
from pilot_whole_partial import SELECTION  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "clean_distill"
TRAIN_TARGETS = ROOT / "outputs" / "smoothie_analysis" / "target_distill" / "train_targets.npz"
CHECK_STEPS = (25, 50, 100)
TRAIN_STEPS = 100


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


def unit_loss(prediction: np.ndarray, target: np.ndarray) -> float:
    left = prediction / np.linalg.norm(prediction, axis=-1, keepdims=True)
    right = target / np.linalg.norm(target, axis=-1, keepdims=True)
    return float(np.mean(1.0 - np.sum(left * right, axis=-1)))


def residual_r2(source: np.ndarray, target: np.ndarray, prediction: np.ndarray) -> float:
    truth = (target - source).reshape(-1, source.shape[-1])
    guessed = (prediction - source).reshape(-1, source.shape[-1])
    total = truth - truth.mean(axis=0, keepdims=True)
    denom = float(np.sum(total ** 2))
    if denom <= 0:
        return 0.0
    return float(1.0 - np.sum((truth - guessed) ** 2) / denom)


def brief(score: dict) -> dict:
    return {
        "windows": score["windows_scored"],
        "d5": score["d5"]["point"],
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


def train_chunk(model, optimizer, device, images: np.ndarray, targets: np.ndarray, picks: np.ndarray, offset: int, count: int) -> list[dict]:
    model.train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    history = []
    flat_targets = targets.reshape(-1, 768)
    flat_images = images.reshape(-1, 224, 224, 3)
    for step in range(count):
        chosen = picks[offset + step]
        batch = [flat_images[int(index)] for index in chosen]
        tensor = torch.stack([torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).contiguous() for image in batch])
        target = torch.from_numpy(flat_targets[chosen]).to(device)
        student = model.encode_cls(normalize_uint8(tensor, device))
        loss = cosine_distill(student, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, CLIP))
        optimizer.step()
        history.append({"step": offset + step + 1, "loss": float(loss.detach()), "grad_norm": grad_norm})
        if not np.isfinite(history[-1]["loss"]):
            raise RuntimeError("clean distillation loss is not finite")
    return history


def learned_target(row: dict, initial_loss: float) -> bool:
    """The target gap must shrink by at least a tenth, ahead of the control.

    A tenth of the initial clean gap is the pre-set sign that the student is
    fitting the optimized feature rather than moving with the control.
    """
    student = row["student"]
    control = row["control"]
    closed = (initial_loss - student["loss_to_optimized"]) / initial_loss
    return bool(
        closed >= 0.10
        and student["loss_to_optimized"] < control["loss_to_optimized"]
        and student["residual_r2"] > 0.0
        and student["residual_r2"] > control["residual_r2"]
    )


def main() -> None:
    if TRAIN_STEPS > 100 or CHECK_STEPS != (25, 50, 100):
        raise RuntimeError("the clean run is no longer the fixed 100-step check")
    if STEPS != 500 or BATCH != 32 or LR != 1e-5 or WEIGHT_DECAY != 0.05 or SEED != 0:
        raise RuntimeError("the Stage 2 optimization settings changed")
    OUT.mkdir(parents=True, exist_ok=True)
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
    pairs = load_pair_table(set(spins))
    windows = collect_windows(rows, pairs, low, high)
    if len(windows) != 3049:
        raise RuntimeError(f"train window count changed: {len(windows)}")
    progress("load_images", families=len(rows), windows=len(windows))
    images = load_spins(rows)
    picks, _shifts = make_schedule(images.shape[0] * 72)
    proposed_table = {(spin, azimuth): proposed[index, azimuth] for index, spin in enumerate(spins) for azimuth in range(72)}
    frozen_table = {(spin, azimuth): frozen[index, azimuth] for index, spin in enumerate(spins) for azimuth in range(72)}
    initial_loss = unit_loss(proposed, optimized)
    device0 = torch.device("cuda:0")
    device1 = torch.device("cuda:1")
    student = load_student(device0, True)
    control = load_student(device1, True)
    student_opt = torch.optim.AdamW([parameter for parameter in student.parameters() if parameter.requires_grad], lr=LR, weight_decay=WEIGHT_DECAY)
    control_opt = torch.optim.AdamW([parameter for parameter in control.parameters() if parameter.requires_grad], lr=LR, weight_decay=WEIGHT_DECAY)
    frozen_probe = student.backbone.blocks[0].norm1.weight.detach().cpu().clone()
    checks = [{
        "step": 0,
        "student": {"loss_to_optimized": initial_loss, "residual_r2": residual_r2(proposed, optimized, proposed), "batch_loss": None},
        "control": {"loss_to_optimized": initial_loss, "loss_to_proposed": 0.0, "residual_r2": residual_r2(proposed, optimized, proposed), "batch_loss": None},
    }]
    histories = {"student": [], "control": []}
    completed = 0
    for checkpoint in CHECK_STEPS:
        progress("train", step=checkpoint)
        histories["student"].extend(train_chunk(student, student_opt, device0, images, optimized, picks, completed, checkpoint - completed))
        histories["control"].extend(train_chunk(control, control_opt, device1, images, proposed, picks, completed, checkpoint - completed))
        completed = checkpoint
        progress("score_train", step=checkpoint)
        student.eval()
        control.eval()
        student_features = encode_bank(student, device0, images)
        control_features = encode_bank(control, device1, images)
        student_score = score_candidate(proposed_table, student_features, frozen_table, rows, pairs, low, high, windows, spins)
        control_score = score_candidate(proposed_table, control_features, frozen_table, rows, pairs, low, high, windows, spins)
        row = {
            "step": checkpoint,
            "student": {
                "loss_to_optimized": unit_loss(student_features, optimized),
                "residual_r2": residual_r2(proposed, optimized, student_features),
                "batch_loss": histories["student"][-1]["loss"],
                "geometry": brief(student_score),
            },
            "control": {
                "loss_to_optimized": unit_loss(control_features, optimized),
                "loss_to_proposed": unit_loss(control_features, proposed),
                "residual_r2": residual_r2(proposed, optimized, control_features),
                "batch_loss": histories["control"][-1]["loss"],
                "geometry": brief(control_score),
            },
        }
        checks.append(row)
        progress("checked", step=checkpoint, student_loss=row["student"]["loss_to_optimized"], student_r2=row["student"]["residual_r2"], student_b=row["student"]["geometry"]["b_pass"], control_r2=row["control"]["residual_r2"])
        del student_features, control_features
        torch.cuda.empty_cache()
    if not torch.equal(student.backbone.blocks[0].norm1.weight.detach().cpu(), frozen_probe):
        raise RuntimeError("a frozen block changed")
    final = checks[-1]
    effect = learned_target(final, initial_loss)
    torch.save({"trainable": student.trainable_state(), "step": TRAIN_STEPS, "role": "student"}, OUT / "student.pt")
    torch.save({"trainable": control.trainable_state(), "step": TRAIN_STEPS, "role": "control"}, OUT / "control.pt")
    internal = None
    retrieval = None
    if effect:
        progress("internal_dev")
        dev_rows = family_rows(dev_names)
        dev_spins = [row["spin_id"] for row in dev_rows]
        dev_images = load_spins(dev_rows)
        student.eval()
        control.eval()
        encoded = {
            "student": encode_bank(student, device0, dev_images),
            "control": encode_bank(control, device1, dev_images),
        }
        cached_proposed = load_proposed()
        payload = np.load(FEATURE_CACHE, allow_pickle=True)
        cached_frozen = {(str(spin), int(azimuth)): np.asarray(vector, dtype=np.float32) for spin, azimuth, vector in zip(payload["spins"], payload["azimuths"], payload["frozen_cls"])}
        proposed_dev = np.stack([[cached_proposed[(spin, azimuth)] for azimuth in range(72)] for spin in dev_spins]).astype(np.float32)
        frozen_dev = np.stack([[cached_frozen[(spin, azimuth)] for azimuth in range(72)] for spin in dev_spins]).astype(np.float32)
        dev_pairs = load_pair_table(set(dev_spins))
        dev_windows = collect_windows(dev_rows, dev_pairs, low, high)
        if len(dev_windows) != 1199:
            raise RuntimeError(f"internal-dev window count changed: {len(dev_windows)}")
        dev_proposed_table = {(spin, azimuth): proposed_dev[index, azimuth] for index, spin in enumerate(dev_spins) for azimuth in range(72)}
        dev_frozen_table = {(spin, azimuth): frozen_dev[index, azimuth] for index, spin in enumerate(dev_spins) for azimuth in range(72)}
        dev_scores = {name: score_candidate(dev_proposed_table, array, dev_frozen_table, dev_rows, dev_pairs, low, high, dev_windows, dev_spins) for name, array in encoded.items()}
        target = torch.load(STAGE1_TARGET, map_location="cpu", weights_only=True).numpy().astype(np.float32)
        internal = {
            "student": brief(dev_scores["student"]),
            "control": brief(dev_scores["control"]),
            "student_loss_to_stage1_target": unit_loss(encoded["student"], target),
            "control_loss_to_stage1_target": unit_loss(encoded["control"], target),
            "proposed_loss_to_stage1_target": unit_loss(proposed_dev, target),
            "student_residual_r2": residual_r2(proposed_dev, target, encoded["student"]),
            "control_residual_r2": residual_r2(proposed_dev, target, encoded["control"]),
        }
        if dev_scores["student"]["passed"]:
            progress("core50")
            proposed_model = load_student(device0, True)
            retrieval = core50_retrieval(student, proposed_model, device0)
    report = {
        "shifts": False,
        "steps": TRAIN_STEPS,
        "initialization": "proposed.pt",
        "loss": "mean 1 - cosine",
        "optimizer": {"name": "AdamW", "lr": LR, "weight_decay": WEIGHT_DECAY, "batch": BATCH, "clip": CLIP, "seed": SEED},
        "train_families": len(rows),
        "train_windows": len(windows),
        "initial_loss_to_optimized": initial_loss,
        "checks": checks,
        "target_learning_confirmed": effect,
        "internal_dev": internal,
        "retrieval": retrieval,
        "succeeded": bool(effect and internal is not None and internal["student"]["passed"] and (retrieval is None or retrieval["passed"])),
        "official_test": False,
        "confirmation_families_used": False,
    }
    if internal is not None and not internal["student"]["passed"]:
        report["succeeded"] = False
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection_before or (PROPOSED_WEIGHTS.stat().st_mtime, PROPOSED_WEIGHTS.stat().st_size) != proposed_before:
        raise RuntimeError("a protected file changed")
    write_json(OUT / "report.json", report)
    progress("done", confirmed=effect, succeeded=report["succeeded"])


if __name__ == "__main__":
    main()
