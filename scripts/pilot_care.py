"""CARE orthogonal equivariance on the full Proposed CLS.

The equivariance term is the published Gram-matching loss: after one shared
relative azimuth step, pairwise inner products of the evaluation vectors stay
the same. That is the condition the paper proves is orthogonal equivariance.
No identity head, viewpoint head, or hand-built harmonic matrix is used.
The angle only selects the paired frame. Inference is one RGB image.

The control uses the same architecture, initialization, images, shifts, and
InfoNCE term with the equivariance weight set to zero.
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

from cache_anchor_motion import (  # noqa: E402
    PROPOSED_SHA,
    choose_families,
    encode_list,
    family_rows,
    load_pair_table,
    sha256,
)
from eval_fourier_proposed import contrast, family_scores  # noqa: E402
from pilot_second_order import (  # noqa: E402
    collect_windows,
    column,
    load_student,
    preservation_point,
    ratio_upper,
    structure_report,
)
from pilot_smooth_distill import CLIP, LR, WEIGHT_DECAY, BlockStudent  # noqa: E402
from pilot_whole_partial import SELECTION, SHIFTS, frame_path, official_crop, shift_white  # noqa: E402
from smoothie.data.abo import ROI_AZIMUTHS  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "care_equivariance"
DISTILL = ROOT / "outputs" / "smoothie_analysis" / "smooth_distill"
TERTILES = ROOT / "outputs" / "abo_prep" / "train_tertiles.json"
LOCK = ROOT / "configs" / "task3_final.json"
PROTOCOL = ROOT / "outputs" / "smoothie_analysis" / "metric_validity" / "protocol.json"
STEPS = 500
BATCH = 32
SEED = 0
TEMPERATURE = 0.5
EQUIVARIANCE_WEIGHT = 0.01
CHECK_STEPS = (50, 250, 500)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def progress(stage: str, **extra) -> None:
    payload = {"stage": stage, **extra}
    write_json(OUT / "progress.json", payload)
    print(json.dumps(payload), flush=True)


def info_nce(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """CARE's InfoNCE. Positives are two shifts of one frame, not two azimuths."""
    batch = left.shape[0]
    both = torch.cat([left, right], dim=0)
    negative = torch.exp(both @ both.T / TEMPERATURE)
    mask = torch.ones((batch, 2 * batch), dtype=torch.bool, device=left.device)
    index = torch.arange(batch, device=left.device)
    mask[index, index] = False
    mask[index, index + batch] = False
    mask = torch.cat((mask, mask), dim=0)
    negative = negative.masked_select(mask).view(2 * batch, -1).sum(dim=-1)
    positive = torch.exp((left * right).sum(dim=-1) / TEMPERATURE)
    positive = torch.cat((positive, positive), dim=0)
    return (-torch.log(positive / (positive + negative))).mean()


def equivariance_loss(source: torch.Tensor, transformed: torch.Tensor) -> torch.Tensor:
    """Off-diagonal Gram match used by the CARE implementation."""
    batch = source.shape[0]
    mask = ~torch.eye(batch, dtype=torch.bool, device=source.device)
    before = (source @ source.T).masked_select(mask).view(batch, -1)
    after = (transformed @ transformed.T).masked_select(mask).view(batch, -1)
    return 2 * torch.norm(before - after, p="fro", dim=-1).pow(2).mean()


def check_loss_identity() -> None:
    base = F.normalize(torch.randn(16, 32), dim=-1)
    orthogonal, _ = torch.linalg.qr(torch.randn(32, 32))
    rotated = base @ orthogonal
    if float(equivariance_loss(base, rotated)) > 1e-4:
        raise RuntimeError("a shared orthogonal map should zero the CARE loss")
    other = F.normalize(torch.randn(16, 32), dim=-1)
    if float(equivariance_loss(base, other)) < 1e-3:
        raise RuntimeError("unrelated embeddings should not already match")


def unit_cls(model: BlockStudent, images: np.ndarray, device: torch.device) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).contiguous()
    return F.normalize(model.encode_cls(normalize_uint8(tensor, device)), dim=-1)


def cache_crops(rows: list[dict]) -> dict:
    crops = {}
    for row in rows:
        for azimuth in range(72):
            if frame_path(row["spin_id"], azimuth).exists():
                crops[(row["spin_id"], azimuth)] = official_crop(row["spin_id"], azimuth, row["square"])
    return crops


def valid_offsets(rows: list[dict], crops: dict) -> dict[str, list[tuple[int, int]]]:
    offsets = {}
    for row in rows:
        pairs = []
        for azimuth in range(72):
            nxt = (azimuth + 1) % 72
            if azimuth in ROI_AZIMUTHS or nxt in ROI_AZIMUTHS:
                continue
            if (row["spin_id"], azimuth) in crops and (row["spin_id"], nxt) in crops:
                pairs.append((azimuth, nxt))
        if len(pairs) < 8:
            raise RuntimeError(f"{row['spin_id']} does not have enough 5° pairs")
        offsets[row["spin_id"]] = pairs
    return offsets


def build_schedule(spin_ids: list[str], offsets: dict[str, list[tuple[int, int]]]) -> list[dict]:
    rng = np.random.default_rng(SEED)
    schedule = []
    for _step in range(STEPS):
        chosen = rng.choice(len(spin_ids), size=BATCH, replace=False)
        shift_ids = rng.choice(len(SHIFTS), size=2, replace=False)
        spins = [spin_ids[int(index)] for index in chosen]
        pairs = [offsets[spin][int(rng.integers(0, len(offsets[spin])))] for spin in spins]
        schedule.append({"spins": spins, "pairs": pairs, "shifts": (int(shift_ids[0]), int(shift_ids[1]))})
    return schedule


def batch_images(step: dict, crops: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shared, other, transformed = [], [], []
    shared_shift = SHIFTS[step["shifts"][0]]
    other_shift = SHIFTS[step["shifts"][1]]
    for spin, (azimuth, nxt) in zip(step["spins"], step["pairs"]):
        source = crops[(spin, azimuth)]
        target = crops[(spin, nxt)]
        shared.append(shift_white(source, *shared_shift))
        other.append(shift_white(source, *other_shift))
        transformed.append(shift_white(target, *shared_shift))
    return np.stack(shared), np.stack(other), np.stack(transformed)


def encode_table(model, rows, crops, device) -> dict:
    table = {}
    model.eval()
    for row in rows:
        azimuths = [azimuth for azimuth in range(72) if (row["spin_id"], azimuth) in crops]
        vectors = encode_list(model, device, [crops[(row["spin_id"], azimuth)] for azimuth in azimuths])
        for azimuth, vector in zip(azimuths, vectors):
            table[(row["spin_id"], azimuth)] = vector.astype(np.float32)
    return table


def score_table(table: dict, proposed: dict, frozen: dict, rows, pairs, windows, low: float, high: float) -> dict:
    structure = structure_report(table, rows, pairs, low, high)
    proposed_structure = structure_report(proposed, rows, pairs, low, high)
    frozen_structure = structure_report(frozen, rows, pairs, low, high)
    current = family_scores(proposed, table, windows, lambda _window: True)
    baseline = family_scores(proposed, proposed, windows, lambda _window: True)
    scored = sum(row["n"] for row in current.values())

    def col(scored_rows, key):
        return {family: values[key] for family, values in scored_rows.items()}

    direction = {
        "excess": contrast(col(baseline, "excess"), col(current, "excess")),
        "paired": contrast(col(baseline, "paired"), col(current, "paired")),
        "jerk": contrast(col(baseline, "jerk"), col(current, "jerk")),
    }
    d5 = ratio_upper(column(proposed_structure["distances"], "d5"), column(structure["distances"], "d5"))
    p95 = ratio_upper(column(proposed_structure["distances"], "p95"), column(structure["distances"], "p95"))
    preservation = preservation_point(structure, proposed_structure, frozen_structure)
    return {
        "windows_scored": scored,
        "below_tau_fraction": float(np.mean([row["below_tau"] for row in current.values()])),
        "distances": {
            "d5": float(np.mean([row["d5"] for row in structure["distances"].values()])),
            "p95": float(np.mean([row["p95"] for row in structure["distances"].values()])),
            "d90": float(np.mean([row["d90"] for row in structure["distances"].values()])),
        },
        "d5_ratio": d5,
        "p95_ratio": p95,
        "direction": direction,
        "preservation": preservation,
        "a_passes": bool(d5["upper95_one_sided"] <= 1.02 and p95["upper95_one_sided"] <= 1.02),
        "direction_passes": bool(direction["excess"]["passes_10"] and direction["paired"]["passes_10"]),
        "abruptness_passes": bool(direction["jerk"]["passes_10"]),
    }


def train_role(name: str, use_equivariance: bool, device, crops, schedule, dev_rows, dev_crops, dev_windows, proposed_table, frozen_table, pairs, low, high) -> dict:
    model = load_student(device)
    frozen_probe = model.backbone.blocks[0].norm1.weight.detach().cpu().clone()
    initial = model.trainable_state()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)
    history = []
    checks = {}
    stopped = None
    handle = (OUT / f"{name}_history.jsonl").open("w")
    for step, batch in enumerate(schedule):
        shared, other, transformed = batch_images(batch, crops)
        source = unit_cls(model, shared, device)
        augmented = unit_cls(model, other, device)
        rotated = unit_cls(model, transformed, device)
        invariance = info_nce(source, augmented)
        equivariance = equivariance_loss(source, rotated)
        loss = invariance + (EQUIVARIANCE_WEIGHT * equivariance if use_equivariance else source.new_zeros(()))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(trainable, CLIP))
        optimizer.step()
        row = {
            "step": step + 1,
            "loss": float(loss.detach()),
            "invariance": float(invariance.detach()),
            "equivariance": float(equivariance.detach()),
            "grad_norm": grad,
        }
        history.append(row)
        handle.write(json.dumps(row) + "\n")
        handle.flush()
        if not np.isfinite(row["loss"]):
            raise RuntimeError(f"{name} loss is not finite at step {step + 1}")
        if step + 1 in CHECK_STEPS or step + 1 == 1:
            progress("train", model=name, step=step + 1, loss=row["loss"], invariance=row["invariance"], equivariance=row["equivariance"])
        if step + 1 in CHECK_STEPS:
            table = encode_table(model, dev_rows, dev_crops, device)
            checks[f"step_{step + 1}"] = score_table(table, proposed_table, frozen_table, dev_rows, pairs, dev_windows, low, high)
            torch.save({"trainable": model.trainable_state(), "step": step + 1, "role": name}, OUT / f"{name}_step{step + 1}.pt")
            model.train()
            preserved = checks[f"step_{step + 1}"]["preservation"]["passed"]
            progress("check", model=name, step=step + 1, preserved=preserved, a=checks[f"step_{step + 1}"]["a_passes"], direction=checks[f"step_{step + 1}"]["direction_passes"], jerk=checks[f"step_{step + 1}"]["abruptness_passes"])
            if not preserved and step + 1 < STEPS:
                stopped = "preservation_floor"
                break
    handle.close()
    if not torch.equal(model.backbone.blocks[0].norm1.weight.detach().cpu(), frozen_probe):
        raise RuntimeError(f"{name} changed a frozen block")
    movement = float(np.mean([torch.linalg.vector_norm(model.trainable_state()[key] - initial[key]).item() for key in initial]))
    return {"stopped": stopped, "steps": history[-1]["step"], "movement": movement, "final": history[-1], "checks": checks}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    selection_before = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    check_loss_identity()
    digest = sha256(DISTILL / "proposed.pt")
    if digest != PROPOSED_SHA or digest != json.loads(LOCK.read_text())["models"]["proposed"]["sha256"]:
        raise RuntimeError("Proposed checkpoint does not match the locked hash")
    confirmation = set(json.loads(PROTOCOL.read_text())["protocol"]["confirmation_split"]["families"])
    partitions = choose_families()
    if set(partitions["pilot_fit"]) & set(partitions["internal_dev"]) or set(partitions["pilot_fit"]) & confirmation or set(partitions["internal_dev"]) & confirmation:
        raise RuntimeError("training or internal-dev overlaps the confirmation split")
    fit_rows = family_rows(partitions["pilot_fit"])
    dev_rows = family_rows(partitions["internal_dev"])
    edges = json.loads(TERTILES.read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    pairs = load_pair_table({row["spin_id"] for row in fit_rows + dev_rows})
    dev_windows = collect_windows(dev_rows, pairs, low, high)
    if len(dev_windows) != 1199:
        raise RuntimeError(f"locked window count changed: {len(dev_windows)}")
    device = torch.device("cuda:0")
    torch.manual_seed(SEED)
    progress("cache_fit", families=len(fit_rows))
    fit_crops = cache_crops(fit_rows)
    offsets = valid_offsets(fit_rows, fit_crops)
    schedule = build_schedule([row["spin_id"] for row in fit_rows], offsets)
    progress("cache_dev", families=len(dev_rows))
    dev_crops = cache_crops(dev_rows)
    proposed = load_student(device).eval()
    proposed_table = encode_table(proposed, dev_rows, dev_crops, device)
    frozen = BlockStudent().to(device).eval()
    frozen_table = encode_table(frozen, dev_rows, dev_crops, device)
    del proposed, frozen
    torch.cuda.empty_cache()
    progress("train_candidate")
    candidate = train_role("candidate", True, device, fit_crops, schedule, dev_rows, dev_crops, dev_windows, proposed_table, frozen_table, pairs, low, high)
    progress("train_control")
    control = train_role("control", False, device, fit_crops, schedule, dev_rows, dev_crops, dev_windows, proposed_table, frozen_table, pairs, low, high)
    final_key = f"step_{candidate['steps']}"
    final = candidate["checks"][final_key]
    geometry = bool(final["a_passes"] and final["direction_passes"] and final["abruptness_passes"] and final["preservation"]["passed"] and candidate["stopped"] is None)
    report = {
        "trained": True,
        "achieved": geometry,
        "retrieval_measured": False,
        "method": "CARE Gram equivariance on the full unit CLS, plus InfoNCE on two shifts of the same frame",
        "control": "same run with the equivariance weight removed",
        "equivariance_weight": EQUIVARIANCE_WEIGHT,
        "weight_was_not_searched": True,
        "relative_azimuth_enters_the_network": False,
        "inference": "one RGB image",
        "video_training_signal": "not available; the loss needs the same relative rotation on many objects, which an unlabeled video does not provide",
        "different_from_identity_viewpoint_split": "the earlier split trained a separate invariant head and rotated only a four-dimensional viewpoint head with preset harmonics",
        "fit_families": len(fit_rows),
        "dev_windows": len(dev_windows),
        "confirmation_families_scored": False,
        "candidate": {key: candidate[key] for key in ("stopped", "steps", "movement", "final")},
        "control_run": {key: control[key] for key in ("stopped", "steps", "movement", "final")},
        "candidate_checks": candidate["checks"],
        "control_checks": control["checks"],
        "geometry_passes": geometry,
        "seconds": time.perf_counter() - started,
    }
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection_before:
        raise RuntimeError("selection.json changed")
    write_json(OUT / "pilot_report.json", report)
    progress("done", achieved=geometry, candidate_steps=candidate["steps"], control_steps=control["steps"])


if __name__ == "__main__":
    main()
