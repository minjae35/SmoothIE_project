"""Deterministic fit of two locked train families. No new loss or architecture.

The families are the first two rows of the saved 162-family target cache.
A fixed 32-image prefix is used only to test that a gradient step lowers
the loss. The fit itself uses the full two-family gradient and Armijo
backtracking, for at most 50 accepted updates.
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

from cache_anchor_motion import family_rows, load_pair_table  # noqa: E402
from distill_target_features import MANIFEST, PROPOSED_WEIGHTS, load_student, score_candidate  # noqa: E402
from pilot_second_order import TERTILES, collect_windows  # noqa: E402
from pilot_smooth_distill import BATCH, cosine_distill  # noqa: E402
from pilot_whole_partial import SELECTION  # noqa: E402
from train_clean_distill import TRAIN_TARGETS, brief, residual_r2, unit_loss  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "deterministic_fit"
FAMILIES = 2
MAX_ACCEPTED = 50
BUDGET_SECONDS = 20 * 60
ARMIJO_C = 1e-4
SHRINK = 0.5
INITIAL_STEP = 1.0
MIN_STEP = 1e-8
MICRO = 36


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
    print(json.dumps({"stage": stage, **extra}), flush=True)


def prepare_runtime() -> None:
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def silence_randomness(model) -> None:
    model.eval()
    for module in model.modules():
        if hasattr(module, "drop_prob"):
            module.drop_prob = 0.0
        name = module.__class__.__name__
        if name in {"Dropout", "DropPath"} and hasattr(module, "p"):
            module.p = 0.0


def trainable_of(model):
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def snapshot(parameters):
    return [parameter.detach().clone() for parameter in parameters]


def restore(parameters, saved) -> None:
    with torch.no_grad():
        for parameter, value in zip(parameters, saved):
            parameter.copy_(value)


def move(parameters, direction, scale: float) -> None:
    with torch.no_grad():
        for parameter, grad in zip(parameters, direction):
            parameter.add_(grad, alpha=scale)


def grad_norm(grads) -> torch.Tensor:
    return torch.sqrt(sum(grad.square().sum() for grad in grads))


def batch_tensor(images: np.ndarray, start: int, stop: int, device) -> torch.Tensor:
    from smoothie.models.smoothie import normalize_uint8

    rows = [torch.from_numpy(np.array(images[index], copy=True)).permute(2, 0, 1).contiguous() for index in range(start, stop)]
    return normalize_uint8(torch.stack(rows), device)


def forward_fit(model, device, images: np.ndarray, targets: np.ndarray, need_grad: bool):
    parameters = trainable_of(model)
    if need_grad:
        model.zero_grad(set_to_none=True)
    pieces = []
    loss = None
    count = len(images)
    for start in range(0, count, MICRO):
        stop = min(start + MICRO, count)
        weight = (stop - start) / count
        predicted = model.encode_cls(batch_tensor(images, start, stop, device))
        piece = cosine_distill(predicted, torch.from_numpy(targets[start:stop]).to(device)) * weight
        if need_grad:
            piece.backward()
        pieces.append(predicted.detach())
        loss = piece.detach() if loss is None else loss + piece.detach()
    grads = [parameter.grad.detach().clone() for parameter in parameters] if need_grad else None
    features = torch.nn.functional.normalize(torch.cat(pieces), dim=-1).float().cpu().numpy()
    return float(loss), features, grads


def point(score: dict, key: str) -> dict:
    row = score["direction"][key]
    return {"relative": row["relative"], "absolute": row["absolute"], "ci95": row["ci95"], "passes_10": row["passes_10"]}


def metrics(features: np.ndarray, proposed: np.ndarray, optimized: np.ndarray, rows, pairs, low, high, windows, spins, proposed_table, frozen_table) -> dict:
    shaped = np.asarray(features, dtype=np.float64).reshape(len(rows), 72, 768)
    proposed = np.asarray(proposed, dtype=np.float64).reshape(len(rows), 72, 768)
    optimized = np.asarray(optimized, dtype=np.float64).reshape(len(rows), 72, 768)
    score = score_candidate(proposed_table, shaped.astype(np.float32), frozen_table, rows, pairs, low, high, windows, spins)
    return {
        "target_loss": unit_loss(shaped, optimized),
        "residual_r2": residual_r2(proposed, optimized, shaped),
        "excess": point(score, "excess"),
        "paired": point(score, "paired"),
        "jerk": point(score, "jerk"),
        "preservation": score["preservation"],
        "d5_upper": score["d5"]["upper95_one_sided"],
        "p95_upper": score["p95"]["upper95_one_sided"],
        "summary": brief(score),
    }


def main() -> None:
    started = time.perf_counter()
    prepare_runtime()
    OUT.mkdir(parents=True, exist_ok=True)
    selection_before = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    proposed_before = (PROPOSED_WEIGHTS.stat().st_mtime, PROPOSED_WEIGHTS.stat().st_size)
    stored = np.load(TRAIN_TARGETS)
    manifest = json.loads(Path(MANIFEST).read_text())
    rows = family_rows(list(manifest["families"]))[:FAMILIES]
    spins = [row["spin_id"] for row in rows]
    if [str(item) for item in stored["spins"][:FAMILIES]] != spins:
        raise RuntimeError("the first two cached families are not the locked manifest prefix")
    proposed = stored["proposed"][:FAMILIES].astype(np.float32)
    optimized = stored["optimized"][:FAMILIES].astype(np.float32)
    frozen = stored["frozen"][:FAMILIES].astype(np.float32)
    edges = json.loads(Path(TERTILES).read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    pairs = load_pair_table(set(spins))
    windows = collect_windows(rows, pairs, low, high)
    if not windows:
        raise RuntimeError("the locked families have no trajectory windows")
    from distill_target_features import load_spins

    images = load_spins(rows).reshape(-1, 224, 224, 3)
    flat_target = optimized.reshape(-1, 768)
    flat_proposed = proposed.reshape(-1, 768)
    proposed_table = {(spin, azimuth): proposed[index, azimuth] for index, spin in enumerate(spins) for azimuth in range(72)}
    frozen_table = {(spin, azimuth): frozen[index, azimuth] for index, spin in enumerate(spins) for azimuth in range(72)}
    device = torch.device("cuda:0")
    model = load_student(device, True)
    silence_randomness(model)
    parameters = trainable_of(model)
    initial = snapshot(parameters)
    progress("probe", families=[row["family"] for row in rows], images=len(images), windows=len(windows))
    before, before_features, grads = forward_fit(model, device, images[:BATCH], flat_target[:BATCH], True)
    norm = grad_norm(grads)
    unit = [grad / norm for grad in grads]
    step = min(1e-5 / float(norm), 1e-4)
    move(parameters, unit, -step)
    after, after_features, _unused = forward_fit(model, device, images[:BATCH], flat_target[:BATCH], False)
    restore(parameters, initial)
    probe = {
        "batch_images": BATCH,
        "batch_is_prefix": True,
        "loss_before": before,
        "loss_after": after,
        "decreased": bool(after < before),
        "parameter_step": step,
        "gradient_norm": float(norm),
        "same_batch": True,
    }
    progress("probe_result", before=before, after=after, decreased=probe["decreased"])
    history = []
    accepted = 0
    stop = "probe_failed"
    if probe["decreased"] and time.perf_counter() - started < BUDGET_SECONDS:
        stop = "completed"
        loss, features, grads = forward_fit(model, device, images, flat_target, True)
        measured = metrics(features, flat_proposed, flat_target, rows, pairs, low, high, windows, spins, proposed_table, frozen_table)
        history.append({"accepted": 0, "loss": loss, **{key: value for key, value in measured.items() if key != "summary"}, "summary": measured["summary"]})
        eta = INITIAL_STEP
        while accepted < MAX_ACCEPTED and time.perf_counter() - started < BUDGET_SECONDS:
            norm = grad_norm(grads)
            if float(norm) == 0.0 or not torch.isfinite(norm):
                stop = "zero_gradient"
                break
            unit = [grad / norm for grad in grads]
            base_loss = loss
            saved = snapshot(parameters)
            trial = min(max(eta, MIN_STEP), INITIAL_STEP)
            chosen = None
            while trial >= MIN_STEP:
                move(parameters, unit, -trial)
                candidate, candidate_features, _none = forward_fit(model, device, images, flat_target, False)
                if candidate <= base_loss - ARMIJO_C * trial * float(norm):
                    chosen = trial
                    loss = candidate
                    features = candidate_features
                    break
                restore(parameters, saved)
                trial *= SHRINK
            if chosen is None:
                restore(parameters, saved)
                stop = "line_search_failed"
                break
            accepted += 1
            eta = min(INITIAL_STEP, chosen * 2.0)
            loss, features, grads = forward_fit(model, device, images, flat_target, True)
            measured = metrics(features, flat_proposed, flat_target, rows, pairs, low, high, windows, spins, proposed_table, frozen_table)
            history.append({"accepted": accepted, "step": chosen, "loss": loss, "target_loss": measured["target_loss"], "residual_r2": measured["residual_r2"], "excess": measured["excess"], "paired": measured["paired"], "jerk": measured["jerk"], "preservation": measured["preservation"], "summary": measured["summary"]})
            progress("accepted", update=accepted, loss=loss, r2=measured["residual_r2"])
        if time.perf_counter() - started >= BUDGET_SECONDS and accepted < MAX_ACCEPTED and stop == "completed":
            stop = "budget"
    final = history[-1] if history else None
    initial_row = history[0] if history else None
    loss_down = bool(final and initial_row and final["target_loss"] < 0.5 * initial_row["target_loss"])
    b_down = bool(
        final
        and initial_row
        and final["excess"]["absolute"] < 0
        and final["paired"]["absolute"] < 0
        and final["jerk"]["absolute"] < 0
    )
    report = {
        "families": [row["family"] for row in rows],
        "spins": spins,
        "images": int(len(images)),
        "windows": len(windows),
        "weight_decay": 0.0,
        "augmentation": False,
        "stochastic_depth": False,
        "dtype": "fp32",
        "probe": probe,
        "accepted_updates": accepted,
        "stop": stop,
        "history": history,
        "target_loss_halved": loss_down,
        "direction_and_jerk_improved": b_down,
        "encoder_can_fit_target": bool(probe["decreased"] and loss_down and b_down),
        "seconds": time.perf_counter() - started,
        "internal_dev_used": False,
        "official_test": False,
    }
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection_before or (PROPOSED_WEIGHTS.stat().st_mtime, PROPOSED_WEIGHTS.stat().st_size) != proposed_before:
        raise RuntimeError("a protected file changed")
    write_json(OUT / "report.json", report)
    progress("done", probe=probe["decreased"], accepted=accepted, loss_halved=loss_down, b_improved=b_down, stop=stop)


if __name__ == "__main__":
    main()
