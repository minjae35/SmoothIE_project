"""Assembly101 seed-0 pair. The quality gate must pass before any update.

Control optimizes preservation plus the triplet loss. The candidate adds the
existing ABO A+B loss and nothing else differs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from smoothie.data.assembly101 import DIAGNOSTIC_RECORDINGS, REVISION, exposure_versus_abo, triplet_loss  # noqa: E402
from smoothie.data.assembly101_state import published_cache_issue  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "assembly101_train"


def _common_gate_reason(report: dict) -> str | None:
    human = report.get("human_review") or {}
    failures = human.get("sync_visibility_failures")
    confirmed = human.get("state_difference_confirmed")
    if report.get("revision") != REVISION:
        return "the revision does not match the locked manifest"
    if not report.get("fit_complete") or report.get("diagnostic_complete") is not True:
        return "fit or diagnostic coverage is incomplete"
    if report.get("diagnostic_missing") != [] or report.get("diagnostic_empty") != []:
        return "a diagnostic recording is missing or empty"
    if report.get("diagnostic_expected") != DIAGNOSTIC_RECORDINGS:
        return "the diagnostic recording count is not 32"
    if failures is None or confirmed is None or failures > 5 or confirmed < 80:
        return "human review of the stable-state triplets has not passed"
    return None


def quality_gate(cache: Path) -> dict:
    path = cache / "quality_report.json"
    if not path.exists():
        return {"training_allowed": False, "reason": "quality_report.json is missing"}
    report = json.loads(path.read_text())
    if report.get("selection") == "stable-state":
        reason = _common_gate_reason(report)
        if reason is None and report.get("meets_existing_timing_rule") is not False:
            reason = "the precise-sync failure record is missing or was overwritten"
        if reason is None and report.get("correspondence_spread_is_sync_error_bound") is not False:
            reason = "the correspondence spread was recorded as a synchronization bound"
        if reason is None:
            reason = published_cache_issue(cache, report)
        if reason:
            return {"training_allowed": False, "reason": reason}
        decision = dict(report)
        decision["training_allowed"] = True
        return decision
    human = report.get("human_review") or {}
    failures = human.get("sync_visibility_failures")
    confirmed = human.get("state_difference_confirmed")
    allowed = bool(
        report.get("revision") == REVISION
        and report.get("fit_complete")
        and report.get("diagnostic_complete") is True
        and report.get("diagnostic_missing") == []
        and report.get("diagnostic_empty") == []
        and report.get("diagnostic_expected") == DIAGNOSTIC_RECORDINGS
        and report.get("timecode_mask_verified")
        and failures is not None
        and confirmed is not None
        and failures <= 5
        and confirmed >= 80
    )
    if not allowed:
        return {"training_allowed": False, "reason": "fit, diagnostic, timecode, or human review has not passed"}
    decision = dict(report)
    decision["training_allowed"] = True
    return decision


def diagnostic_preference(model, frames: np.ndarray, rows: list[dict], device) -> dict:
    from train_intermediate_preservation import run_mid
    import torch

    preferences = []
    active = []
    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            chunk = rows[start : start + 32]
            images = np.stack([frames[slot] for row in chunk for slot in row["frames"]])
            encoded, _mids = run_mid(model, images, device, False)
            triplet = torch.nn.functional.normalize(encoded.float().view(-1, 3, 768), dim=-1)
            positive = 1.0 - (triplet[:, 0] * triplet[:, 1]).sum(dim=-1)
            negative = 1.0 - (triplet[:, 0] * triplet[:, 2]).sum(dim=-1)
            preferences.extend((positive < negative).float().add((positive == negative).float() * 0.5).cpu().tolist())
            active.extend((0.10 + positive - negative > 0).float().cpu().tolist())
    return {"triplets": len(rows), "simultaneous_preference": float(np.mean(preferences)), "active_margin_rate": float(np.mean(active))}


def assembly_batch(frames: np.ndarray, rows: list[dict], order: np.ndarray, step: int) -> np.ndarray:
    picks = order[(step - 1) * 8 : step * 8]
    chosen = [rows[int(index)] for index in picks]
    return np.stack([frames[slot] for row in chosen for slot in row["frames"]])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Assembly101 seed-0 pair after the quality gate.")
    parser.add_argument("--role", choices=("control", "candidate"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    gate = quality_gate(args.cache)
    if not gate.get("training_allowed"):
        print(json.dumps({"started": False, "role": args.role, "reason": gate["reason"], "exposure": exposure_versus_abo()}, indent=2))
        raise SystemExit(2)
    import torch

    from cache_anchor_motion import PROPOSED_SHA, choose_families, family_rows, load_pair_table, sha256, write_json
    from pilot_second_order import collect_windows
    import train_instance_aware

    train_instance_aware.progress = lambda *args, **kwargs: None
    from train_abo_only_2000 import DIAGNOSTIC, STEPS, extended_schedule
    from train_instance_aware import (
        BATCH,
        DISTILL,
        HIGH,
        LOW,
        FourBlockStudent,
        adam_deltas,
        apply_update,
        batch_terms,
        build_pool,
        cache_references,
        clipped_grads,
        evaluate,
        flat_grad,
        load_images,
        preservation_loss,
        project_update,
        smoothness,
        stack_views,
        weighted_mean,
        window_batch,
    )
    from train_intermediate_preservation import ldifs, run_mid, views_for

    if sha256(DISTILL / "proposed.pt") != PROPOSED_SHA:
        raise RuntimeError("Proposed checkpoint hash changed")
    lam = float(json.loads((ROOT / "outputs/smoothie_analysis/intermediate_preservation/coefficient.json").read_text())["lambda"])
    index = json.loads((args.cache / "frame_index.json").read_text())
    fit_rows = [row for row in index if row["split"] == "fit"]
    if len(fit_rows) != 16000:
        raise RuntimeError("the cache does not contain the locked 16000 fit triplets")
    frames = np.load(args.cache / "frames.npy", mmap_mode="r")
    order = np.random.default_rng(0).permutation(len(fit_rows))
    pool = build_pool()
    schedule = extended_schedule(pool, STEPS)
    dev_rows = family_rows(choose_families()["internal_dev"])
    dev_pairs = load_pair_table({row["spin_id"] for row in dev_rows})
    dev_windows = collect_windows(dev_rows, dev_pairs, LOW, HIGH)
    images = load_images(views_for(schedule, dev_rows))
    device = torch.device(args.device)
    proposed_model = FourBlockStudent().to(device).eval()
    proposed_model.load_proposed(torch.load(DISTILL / "proposed.pt", map_location="cpu", weights_only=True)["trainable"])
    frozen_model = FourBlockStudent().to(device).eval()
    for parameter in frozen_model.parameters():
        parameter.requires_grad_(False)
    proposed = cache_references(proposed_model, images, device)
    frozen = cache_references(frozen_model, images, device)
    caps = json.loads((ROOT / "outputs/smoothie_analysis/instance_aware/reference_caps.json").read_text())
    dev_keys = [(row["spin_id"], azimuth) for row in dev_rows for azimuth in range(72)]
    dev_bundle = (dev_rows, dev_pairs, dev_windows, {key: proposed[key] for key in dev_keys}, {key: frozen[key] for key in dev_keys})
    del proposed_model, frozen_model
    model = FourBlockStudent().to(device)
    model.load_proposed(torch.load(DISTILL / "proposed.pt", map_location="cpu", weights_only=True)["trainable"])
    teacher = FourBlockStudent().to(device).eval()
    teacher.load_proposed(torch.load(DISTILL / "proposed.pt", map_location="cpu", weights_only=True)["trainable"])
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    model.train()
    parameters = model.trainable()
    moments = {}
    frozen_probe = model.backbone.blocks[0].norm1.weight.detach().clone()
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "exposure.json", exposure_versus_abo())
    history_path = OUT / f"{args.role}_history.jsonl"
    started = time.perf_counter()
    for step, (windows, bundle) in enumerate(zip(schedule["batches"], schedule["preserve"]), start=1):
        batch_images, proposed_points = window_batch(images, windows, proposed)
        preserve_keys = [(item["spin_id"], item["azimuth"]) for item in bundle]
        assembly = assembly_batch(frames, fit_rows, order, step)
        packed = np.concatenate([batch_images, stack_views(images, preserve_keys), assembly], axis=0)
        encoded, mids = run_mid(model, packed, device, True)
        terms = batch_terms(encoded[: len(batch_images)], proposed_points, windows)
        preserve_end = len(batch_images) + len(preserve_keys)
        student_preserve = encoded[len(batch_images) : preserve_end]
        student_mids = [mid[len(batch_images) : preserve_end] for mid in mids]
        triplet = encoded[preserve_end:].view(8, 3, 768)
        loss_t = triplet_loss(triplet[:, 0], triplet[:, 1], triplet[:, 2])
        with torch.no_grad():
            _teacher_cls, teacher_mids = run_mid(teacher, stack_views(images, preserve_keys), device, False)
        weights = torch.tensor([window["weight"] for window in windows], device=device, dtype=torch.float32)
        frozen_unit = torch.tensor(np.stack([frozen[key] for key in preserve_keys]), device=device)
        proposed_unit = torch.tensor(np.stack([proposed[key] for key in preserve_keys]), device=device)
        with torch.no_grad():
            frozen_points = torch.tensor(np.stack([frozen[(window["spin_id"], azimuth)] for window in windows for azimuth in window["slots"][:5]]), device=device).view(BATCH, 5, 768)
            frozen_far = torch.tensor(np.stack([frozen[(window["spin_id"], window["far"])] for window in windows]), device=device)
            proposed_var = torch.tensor(np.stack([proposed[(window["spin_id"], azimuth)] for window in windows for azimuth in window["variance"]]), device=device).view(BATCH, 2, 768)
            frozen_d90 = (weights * (1.0 - (frozen_points[:, 2] * frozen_far).sum(dim=-1))).sum() / weights.sum()
            proposed_w = (weights * (0.5 * (proposed_var[:, 0] - proposed_var[:, 1]).square().sum(dim=-1))).sum() / weights.sum()
        _ignored, hinge, parts = preservation_loss(student_preserve, frozen_unit, proposed_unit, weighted_mean(terms["d90"], weights), weighted_mean(terms["within"], weights), frozen_d90, proposed_w)
        mid = ldifs(student_mids, teacher_mids)
        loss_p = hinge + lam * mid
        loss_s, _parts = smoothness(terms, windows, caps["caps"], caps["proposed"])
        loss = loss_p + loss_t + (loss_s if args.role == "candidate" else 0.0)
        if not torch.isfinite(loss):
            raise RuntimeError(f"{args.role} loss is not finite at step {step}")
        model.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        clipped, grad_norm = clipped_grads(parameters)
        model.zero_grad(set_to_none=True)
        hinge.backward()
        constraint = flat_grad(parameters)
        model.zero_grad(set_to_none=True)
        deltas = adam_deltas(parameters, clipped, moments, step)
        projected, info = project_update(deltas, [constraint])
        apply_update(parameters, projected)
        with history_path.open("a") as handle:
            handle.write(json.dumps({"step": step, "P": float(loss_p.detach()), "T": float(loss_t.detach()), "S": float(loss_s.detach()), "applied_S": args.role == "candidate", "grad_norm": grad_norm, "projection": info, "H": parts["H"]}) + "\n")
        if step in {DIAGNOSTIC, STEPS}:
            label = f"step{step:04d}"
            torch.save({"trainable": {name: parameter.detach().cpu() for name, parameter in model.named_parameters() if parameter.requires_grad}, "step": step, "role": args.role, "lambda": lam, "assembly": True}, OUT / f"{args.role}_{label}.pt")
            evaluation = evaluate(model, images, *dev_bundle, device)
            if step == DIAGNOSTIC:
                diagnostic_rows = [row for row in index if row["split"] == "diagnostic"]
                evaluation["assembly_diagnostic"] = diagnostic_preference(model, frames, diagnostic_rows, device)
            write_json(OUT / f"{args.role}_eval_{label}.json", evaluation)
            model.train()
        if step == 20:
            elapsed = time.perf_counter() - started
            gpu_hours = elapsed / 20 * STEPS * 2 / 3600
            print(json.dumps({"role": args.role, "step": step, "seconds_per_step": elapsed / 20, "projected_pair_gpu_hours": gpu_hours}), flush=True)
            if gpu_hours > 72:
                raise RuntimeError("projected GPU time exceeds the 72-hour budget")
        if step == 1 or step % 25 == 0:
            print(json.dumps({"role": args.role, "step": step, "T": float(loss_t.detach()), "S": float(loss_s.detach())}), flush=True)
    if not torch.equal(model.backbone.blocks[0].norm1.weight.detach(), frozen_probe):
        raise RuntimeError(f"{args.role} changed a frozen block")
    write_json(OUT / f"{args.role}_train.json", {"steps": STEPS, "seconds": time.perf_counter() - started, "exposure": exposure_versus_abo()})
    print(json.dumps({"role": args.role, "done": True}), flush=True)


if __name__ == "__main__":
    main()
