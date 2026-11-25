"""Replace covariance with LDIFS on blocks 9-11. One 100-step pair.

The coefficient is fixed before training from the recorded covariance
gradient and one measurement of the new loss. Final CLS is not matched.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import PROPOSED_SHA, choose_families, family_rows, load_pair_table, sha256, write_json  # noqa: E402
from eval_instance_aware_retrieval import geometry_gate, load_student  # noqa: E402
from pilot_second_order import collect_windows  # noqa: E402
from pilot_whole_partial import SELECTION, frame_path, official_crop  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402
from train_instance_aware import (  # noqa: E402
    BATCH,
    CLIP,
    DISTILL,
    HIGH,
    LOW,
    PRESERVE,
    README,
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
    lock_schedule,
    preservation_loss,
    project_update,
    smoothness,
    stack_views,
    weighted_mean,
    window_batch,
)

OLD = ROOT / "outputs" / "smoothie_analysis" / "instance_aware"
OUT = ROOT / "outputs" / "smoothie_analysis" / "intermediate_preservation"
STEPS = 100
BLOCKS = (8, 9, 10)


def forward_mid(model: FourBlockStudent, images: torch.Tensor):
    tokens = model.backbone.prepare_tokens_with_masks(images)
    with torch.no_grad():
        for block in model.backbone.blocks[:8]:
            tokens = block(tokens)
    tokens = tokens.detach()
    mids = []
    for index, block in enumerate(model.backbone.blocks[8:]):
        tokens = torch.utils.checkpoint.checkpoint(block, tokens, use_reentrant=False)
        if index < 3:
            mids.append(tokens)
    cls = torch.nn.functional.normalize(model.backbone.norm(tokens)[:, 0].float(), dim=-1)
    return cls, mids


def run_mid(model, images: np.ndarray, device: torch.device, grad: bool):
    cls_rows = []
    mid_rows = [[], [], []]
    context = torch.enable_grad() if grad else torch.inference_mode()
    with context:
        for start in range(0, len(images), 32):
            batch = torch.from_numpy(np.ascontiguousarray(images[start : start + 32])).permute(0, 3, 1, 2)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                cls, mids = forward_mid(model, normalize_uint8(batch, device))
            cls_rows.append(cls)
            for index, mid in enumerate(mids):
                mid_rows[index].append(mid)
    return torch.cat(cls_rows, dim=0), [torch.cat(rows, dim=0) for rows in mid_rows]


def regular(value: torch.Tensor) -> torch.Tensor:
    out = torch.empty(value.shape, device=value.device, dtype=torch.float32)
    out.copy_(value.detach().float())
    return out


def ldifs(student_mids, teacher_mids) -> torch.Tensor:
    if [mid.shape[1:] for mid in student_mids] != [(257, 768), (257, 768), (257, 768)]:
        raise RuntimeError("intermediate tokens are not CLS plus patches from blocks 9-11")
    pieces_s, pieces_t = [], []
    for student, teacher in zip(student_mids, teacher_mids):
        flat_s = student.float().reshape(student.shape[0], -1)
        flat_t = regular(teacher).reshape(teacher.shape[0], -1)
        pieces_s.append(flat_s / flat_s.norm(dim=-1, keepdim=True).clamp_min(1e-12))
        pieces_t.append(flat_t / flat_t.norm(dim=-1, keepdim=True).clamp_min(1e-12))
    return (torch.cat(pieces_s, dim=-1) - torch.cat(pieces_t, dim=-1)).square().sum(dim=-1).mean()


def recorded_covariance_grad() -> float:
    values = []
    for line in (OLD / "candidate_history.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["preservation"]["H"] == 0.0 and row["gradients"] and row["gradients"]["norm_p"] is not None:
            values.append(row["gradients"]["norm_p"])
    if len(values) < 2:
        raise RuntimeError("the recorded covariance gradient is not available")
    return float(np.median(values))


def views_for(schedule, dev_rows) -> dict:
    views = {}
    for batch in schedule["batches"]:
        for window in batch:
            for azimuth in list(window["slots"]) + [window["far"], *window["variance"]]:
                views[(window["spin_id"], int(azimuth))] = window["square"]
    for bundle in schedule["preserve"]:
        for item in bundle:
            views[(item["spin_id"], int(item["azimuth"]))] = item["square"]
    for row in dev_rows:
        for azimuth in range(72):
            if frame_path(row["spin_id"], azimuth).exists():
                views[(row["spin_id"], azimuth)] = row["square"]
    return views


def measure_lambda(images, schedule, device) -> dict:
    target = recorded_covariance_grad()
    bundle = schedule["preserve"][0]
    preserve = stack_views(images, [(item["spin_id"], item["azimuth"]) for item in bundle])
    teacher = FourBlockStudent().to(device).eval()
    teacher.load_proposed(torch.load(DISTILL / "proposed.pt", map_location="cpu", weights_only=True)["trainable"])
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    init = FourBlockStudent().to(device)
    init.load_proposed(torch.load(DISTILL / "proposed.pt", map_location="cpu", weights_only=True)["trainable"])
    init_norm = grad_norm(init, teacher, preserve, device)
    del init
    measured = []
    for role in ("control", "candidate"):
        model = load_student(OLD / f"{role}_step100.pt", device, True)
        for block in model.backbone.blocks[8:]:
            for parameter in block.parameters():
                parameter.requires_grad_(True)
        for parameter in model.backbone.norm.parameters():
            parameter.requires_grad_(True)
        model.train()
        measured.append(grad_norm(model, teacher, preserve, device))
        del model
    del teacher
    torch.cuda.empty_cache()
    scale = float(np.mean(measured))
    if scale <= 1e-12:
        raise RuntimeError("the intermediate loss has no gradient scale")
    lam = target / scale
    return {"recorded_median_covariance_grad": target, "init_grad": init_norm, "checkpoint_grads": measured, "lambda": lam}


def grad_norm(model, teacher, images, device) -> float:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    model.zero_grad(set_to_none=True)
    _cls, student_mids = run_mid(model, images, device, True)
    with torch.no_grad():
        _teacher_cls, teacher_mids = run_mid(teacher, images, device, False)
    loss = ldifs(student_mids, teacher_mids)
    grads = torch.autograd.grad(loss, parameters, allow_unused=True)
    flat = [torch.zeros(parameter.numel(), device=device) if grad is None else grad.reshape(-1) for parameter, grad in zip(parameters, grads)]
    return float(torch.cat(flat).norm())


def train_role(role: str, images, schedule, references, frozen_preserve, caps, device, lam: float, dev_bundle) -> dict:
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
    history = []
    started = time.perf_counter()
    for step, (windows, bundle) in enumerate(zip(schedule["batches"], schedule["preserve"]), start=1):
        batch_images, proposed_points = window_batch(images, windows, references)
        preserve_keys = [(item["spin_id"], item["azimuth"]) for item in bundle]
        packed = np.concatenate([batch_images, stack_views(images, preserve_keys)], axis=0)
        encoded, mids = run_mid(model, packed, device, True)
        terms = batch_terms(encoded[: len(batch_images)], proposed_points, windows)
        student_preserve = encoded[len(batch_images) :]
        student_mids = [mid[len(batch_images) :] for mid in mids]
        with torch.no_grad():
            _teacher_cls, teacher_mids = run_mid(teacher, stack_views(images, preserve_keys), device, False)
        frozen_unit = torch.tensor(np.stack([frozen_preserve[key] for key in preserve_keys]), device=device)
        proposed_unit = torch.tensor(np.stack([references[key] for key in preserve_keys]), device=device)
        weights = torch.tensor([window["weight"] for window in windows], device=device, dtype=torch.float32)
        with torch.no_grad():
            frozen_points = torch.tensor(np.stack([frozen_preserve[(window["spin_id"], azimuth)] for window in windows for azimuth in window["slots"][:5]]), device=device).view(BATCH, 5, 768)
            frozen_far = torch.tensor(np.stack([frozen_preserve[(window["spin_id"], window["far"])] for window in windows]), device=device)
            proposed_var = torch.tensor(np.stack([references[(window["spin_id"], azimuth)] for window in windows for azimuth in window["variance"]]), device=device).view(BATCH, 2, 768)
            frozen_d90 = (weights * (1.0 - (frozen_points[:, 2] * frozen_far).sum(dim=-1))).sum() / weights.sum()
            proposed_w = (weights * (0.5 * (proposed_var[:, 0] - proposed_var[:, 1]).square().sum(dim=-1))).sum() / weights.sum()
        _ignored, hinge, parts = preservation_loss(student_preserve, frozen_unit, proposed_unit, weighted_mean(terms["d90"], weights), weighted_mean(terms["within"], weights), frozen_d90, proposed_w)
        mid = ldifs(student_mids, teacher_mids)
        loss_p = hinge + lam * mid
        loss_s = None
        smooth_parts = None
        if role == "candidate":
            loss_s, smooth_parts = smoothness(terms, windows, caps["caps"], caps["proposed"])
            loss = loss_p + loss_s
        else:
            loss = loss_p
        if not torch.isfinite(loss):
            raise RuntimeError(f"{role} loss is not finite at step {step}")
        gradient_pair = None
        if loss_s is not None:
            grad_p = torch.autograd.grad(loss_p, parameters, retain_graph=True)
            grad_s = torch.autograd.grad(loss_s, parameters, retain_graph=True)
            flat_p = torch.cat([grad.reshape(-1) for grad in grad_p])
            flat_s = torch.cat([grad.reshape(-1) for grad in grad_s])
            denom = flat_p.norm() * flat_s.norm()
            gradient_pair = {"cosine": None if float(denom) == 0 else float(torch.dot(flat_p, flat_s) / denom), "norm_p": float(flat_p.norm()), "norm_s": float(flat_s.norm())}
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
        history.append({"step": step, "loss": float(loss.detach()), "P": float(loss_p.detach()), "mid": float(mid.detach()), "S": None if loss_s is None else float(loss_s.detach()), "grad_norm": grad_norm, "projection": info, "gradients": gradient_pair, "preservation": parts})
        if step == 1 or step % 25 == 0:
            print(json.dumps({"role": role, "step": step, "loss": history[-1]["loss"], "mid": history[-1]["mid"], "H": parts["H"]}), flush=True)
        if step == STEPS:
            torch.save({"trainable": {name: parameter.detach().cpu() for name, parameter in model.named_parameters() if parameter.requires_grad}, "step": step, "role": role, "lambda": lam}, OUT / f"{role}_step100.pt")
            checked = evaluate(model, images, *dev_bundle, device)
            write_json(OUT / f"{role}_eval_step100.json", checked)
    if not torch.equal(model.backbone.blocks[0].norm1.weight.detach(), frozen_probe):
        raise RuntimeError(f"{role} changed a frozen block")
    with (OUT / f"{role}_history.jsonl").open("w") as handle:
        for row in history:
            handle.write(json.dumps(row) + "\n")
    del teacher
    torch.cuda.empty_cache()
    return {"steps": len(history), "seconds": time.perf_counter() - started}


def main() -> None:
    progress_path = OLD / "progress.json"
    saved_progress = progress_path.read_bytes()
    selection = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    readme = (README.stat().st_mtime, README.stat().st_size, sha256(README))
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        if sha256(DISTILL / "proposed.pt") != PROPOSED_SHA:
            raise RuntimeError("Proposed checkpoint hash changed")
        if (OUT / "report.json").exists():
            print(json.dumps({"skipped": True}), flush=True)
            return
        pool = build_pool()
        if len(pool["families"]) != 1093:
            raise RuntimeError(f"the fit cohort is {len(pool['families'])}, not 1093")
        full = lock_schedule(pool)
        schedule = {"batches": full["batches"][:STEPS], "preserve": full["preserve"][:STEPS]}
        dev_rows = family_rows(choose_families()["internal_dev"])
        dev_pairs = load_pair_table({row["spin_id"] for row in dev_rows})
        dev_windows = collect_windows(dev_rows, dev_pairs, LOW, HIGH)
        if len(dev_windows) != 1199:
            raise RuntimeError("internal-dev windows changed")
        views = views_for(schedule, dev_rows)
        print(json.dumps({"views": len(views), "families": len(pool["families"])}), flush=True)
        images = load_images(views)
        device = torch.device("cuda:0")
        coefficient = measure_lambda(images, schedule, device)
        print(json.dumps({"lambda": coefficient}), flush=True)
        write_json(OUT / "coefficient.json", coefficient)
        proposed_model = FourBlockStudent().to(device).eval()
        proposed_model.load_proposed(torch.load(DISTILL / "proposed.pt", map_location="cpu", weights_only=True)["trainable"])
        frozen_model = FourBlockStudent().to(device).eval()
        for parameter in frozen_model.parameters():
            parameter.requires_grad_(False)
        proposed = cache_references(proposed_model, images, device)
        frozen = cache_references(frozen_model, images, device)
        caps = json.loads((OLD / "reference_caps.json").read_text())
        dev_keys = [(row["spin_id"], azimuth) for row in dev_rows for azimuth in range(72)]
        dev_bundle = (dev_rows, dev_pairs, dev_windows, {key: proposed[key] for key in dev_keys}, {key: frozen[key] for key in dev_keys})
        del proposed_model, frozen_model
        torch.cuda.empty_cache()
        lam = coefficient["lambda"]
        control = train_role("control", images, schedule, proposed, frozen, caps, device, lam, dev_bundle)
        candidate = train_role("candidate", images, schedule, proposed, frozen, caps, device, lam, dev_bundle)
        control_eval = json.loads((OUT / "control_eval_step100.json").read_text())
        candidate_eval = json.loads((OUT / "candidate_eval_step100.json").read_text())
        gate = geometry_gate(candidate_eval, control_eval)
        report = {
            "exploratory": True,
            "official_winner": False,
            "new_backbone": False,
            "downstream_labels_used_for_encoder": False,
            "families": 1093,
            "steps": STEPS,
            "teacher": "frozen Proposed",
            "matched_blocks_1_based": [9, 10, 11],
            "final_cls_matched": False,
            "coefficient": coefficient,
            "control_seconds": control["seconds"],
            "candidate_seconds": candidate["seconds"],
            "geometry_gate": gate,
            "preservation": {"candidate": candidate_eval["preservation"], "control": control_eval["preservation"]},
            "downstream": None,
        }
        write_json(OUT / "report.json", report)
        print(json.dumps({"geometry_passed": gate["passed"], "checks": gate["checks"]}), flush=True)
    finally:
        progress_path.write_bytes(saved_progress)
        if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection or (README.stat().st_mtime, README.stat().st_size, sha256(README)) != readme:
            raise RuntimeError("README.md or selection.json changed")


if __name__ == "__main__":
    main()
