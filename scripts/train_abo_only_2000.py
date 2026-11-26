"""ABO-only 2000-step Control and Candidate.

This is the Assembly101 training batch with the Assembly triplet and its loss
removed. Preservation stays H + the recorded LDIFS term. The candidate adds
the existing A+B hinge. Checkpoints go to a new directory.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import PROPOSED_SHA, choose_families, family_rows, load_pair_table, sha256, write_json  # noqa: E402
from eval_instance_aware_retrieval import geometry_gate  # noqa: E402
from pilot_second_order import collect_windows  # noqa: E402
from pilot_whole_partial import SELECTION  # noqa: E402
from train_instance_aware import (  # noqa: E402
    BATCH,
    DISTILL,
    HIGH,
    LOW,
    PRESERVE,
    README,
    SEED,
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
from train_intermediate_preservation import ldifs, run_mid, views_for  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "abo_only_2000"
OLD_LDIFS = ROOT / "outputs" / "smoothie_analysis" / "intermediate_preservation"
STEPS = 2000
DIAGNOSTIC = 250
PREFIX = 250


def bundle_key(bundle: list[dict]) -> list:
    return [(item["family"], item["spin_id"], int(item["azimuth"])) for item in bundle]


def batch_key(batch: list[dict]) -> list:
    return [window["id"] for window in batch]


def extended_schedule(pool: dict, steps: int) -> dict:
    """Continue the original seed-0 schedule past its 250 prepared steps."""
    windows = pool["windows"]
    rng = np.random.default_rng(SEED)
    for window in windows:
        window["far"] = int(window["options"][int(rng.integers(0, len(window["options"])))])
        window["variance"] = [int(window["variance_pool"][int(rng.integers(0, len(window["variance_pool"])))]) for _ in range(2)]
        window["id"] = f"{window['family']}|{window['spin_id']}|{window['center']:02d}"
    order = rng.permutation(len(windows))
    counts = defaultdict(int)
    for window in windows:
        counts[window["family"]] += 1
    for window in windows:
        window["weight"] = 1.0 / counts[window["family"]]
    families = sorted({window["family"] for window in windows})
    family_rng = np.random.default_rng(SEED)
    family_order = [families[int(index)] for index in family_rng.permutation(len(families))]
    spins = defaultdict(list)
    for window in windows:
        spins[window["family"]].append(window)
    preserve = []
    cursor = 0

    def one_bundle() -> list[dict]:
        nonlocal cursor
        picks = []
        for _seat in range(PRESERVE):
            picks.append(family_order[cursor % len(family_order)])
            cursor += 1
        if len(set(picks)) != PRESERVE:
            raise RuntimeError("a preservation bundle repeated a family")
        bundle = []
        for family in picks:
            choice = spins[family][int(rng.integers(0, len(spins[family])))]
            azimuth = int(choice["variance_pool"][int(rng.integers(0, len(choice["variance_pool"])))])
            bundle.append({"family": family, "spin_id": choice["spin_id"], "square": choice["square"], "azimuth": azimuth})
        return bundle

    for _step in range(steps):
        preserve.append(one_bundle())
    span = len(windows) // BATCH
    batches = []
    cursor_b = 0
    for _step in range(span):
        batches.append([windows[int(order[cursor_b + offset])] for offset in range(BATCH)])
        cursor_b += BATCH
    while len(batches) < steps:
        order = rng.permutation(len(windows))
        cursor_b = 0
        for _step in range(span):
            if len(batches) >= steps:
                break
            batches.append([windows[int(order[cursor_b + offset])] for offset in range(BATCH)])
            cursor_b += BATCH
    if len(batches) != steps or len(preserve) != steps:
        raise RuntimeError("the extended schedule does not have 2000 steps")
    return {"batches": batches, "preserve": preserve}


def assert_prefix(pool: dict, extended: dict) -> None:
    original = lock_schedule(copy.deepcopy(pool))
    for index in range(PREFIX):
        if batch_key(extended["batches"][index]) != batch_key(original["batches"][index]):
            raise RuntimeError(f"ABO batch {index + 1} does not match the original schedule")
        if bundle_key(extended["preserve"][index]) != bundle_key(original["preserve"][index]):
            raise RuntimeError(f"preservation bundle {index + 1} does not match the original schedule")


def train_role(role: str, images, schedule, references, frozen_preserve, caps, device, lam: float, dev_bundle) -> dict:
    final_path = OUT / f"{role}_step2000.pt"
    if final_path.exists():
        print(json.dumps({"role": role, "skipped": True}), flush=True)
        return {"steps": STEPS, "seconds": 0.0, "skipped": True}
    history_path = OUT / f"{role}_history.jsonl"
    if history_path.exists():
        history_path.unlink()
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
        if role == "candidate":
            loss_s, _smooth_parts = smoothness(terms, windows, caps["caps"], caps["proposed"])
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
        row = {"step": step, "loss": float(loss.detach()), "P": float(loss_p.detach()), "mid": float(mid.detach()), "S": None if loss_s is None else float(loss_s.detach()), "grad_norm": grad_norm, "projection": info, "gradients": gradient_pair, "preservation": parts}
        with history_path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        if step == 20:
            elapsed = time.perf_counter() - started
            gpu_hours = elapsed / 20 * STEPS * 2 / 3600
            print(json.dumps({"role": role, "step": step, "seconds_per_step": elapsed / 20, "projected_pair_gpu_hours": gpu_hours}), flush=True)
            if gpu_hours > 72:
                raise RuntimeError("projected GPU time exceeds the 72-hour budget")
        if step == 1 or step % 25 == 0:
            print(json.dumps({"role": role, "step": step, "loss": row["loss"], "mid": row["mid"], "H": parts["H"], "S": row["S"]}), flush=True)
        if step in {DIAGNOSTIC, STEPS}:
            label = f"step{step:04d}"
            torch.save({"trainable": {name: parameter.detach().cpu() for name, parameter in model.named_parameters() if parameter.requires_grad}, "step": step, "role": role, "lambda": lam, "assembly": False}, OUT / f"{role}_{label}.pt")
            write_json(OUT / f"{role}_eval_{label}.json", evaluate(model, images, *dev_bundle, device))
            model.train()
    if not torch.equal(model.backbone.blocks[0].norm1.weight.detach(), frozen_probe):
        raise RuntimeError(f"{role} changed a frozen block")
    del teacher
    torch.cuda.empty_cache()
    return {"steps": STEPS, "seconds": time.perf_counter() - started, "skipped": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=("control", "candidate", "verify"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    import train_instance_aware

    train_instance_aware.progress = lambda *args, **kwargs: None
    if sha256(DISTILL / "proposed.pt") != PROPOSED_SHA:
        raise RuntimeError("Proposed checkpoint hash changed")
    coefficient = json.loads((OLD_LDIFS / "coefficient.json").read_text())
    lam = float(coefficient["lambda"])
    if abs(lam - 0.02423326355002415) > 1e-18:
        raise RuntimeError("the recorded LDIFS coefficient changed")
    pool = build_pool()
    if len(pool["families"]) != 1093 or len(pool["windows"]) != 22584:
        raise RuntimeError("the ABO fit cohort changed")
    schedule = extended_schedule(copy.deepcopy(pool), STEPS)
    assert_prefix(pool, schedule)
    write_json(OUT / "schedule_check.json", {"prefix_matched_steps": PREFIX, "steps": STEPS, "lambda": lam, "assembly": False})
    if args.role == "verify":
        print(json.dumps({"verified": True, "steps": STEPS}), flush=True)
        return
    selection = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    readme = (README.stat().st_mtime, README.stat().st_size, sha256(README))
    OUT.mkdir(parents=True, exist_ok=True)
    dev_rows = family_rows(choose_families()["internal_dev"])
    dev_pairs = load_pair_table({row["spin_id"] for row in dev_rows})
    dev_windows = collect_windows(dev_rows, dev_pairs, LOW, HIGH)
    if len(dev_windows) != 1199:
        raise RuntimeError("internal-dev windows changed")
    views = views_for(schedule, dev_rows)
    print(json.dumps({"role": args.role, "views": len(views)}), flush=True)
    images = load_images(views)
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
    torch.cuda.empty_cache()
    result = train_role(args.role, images, schedule, proposed, frozen, caps, device, lam, dev_bundle)
    write_json(OUT / f"{args.role}_train.json", result)
    if (OUT / "control_eval_step2000.json").exists() and (OUT / "candidate_eval_step2000.json").exists() and not (OUT / "geometry_step2000.json").exists():
        gate = geometry_gate(json.loads((OUT / "candidate_eval_step2000.json").read_text()), json.loads((OUT / "control_eval_step2000.json").read_text()))
        write_json(OUT / "geometry_step2000.json", gate)
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection or (README.stat().st_mtime, README.stat().st_size, sha256(README)) != readme:
        raise RuntimeError("README.md or selection.json changed")
    print(json.dumps({"role": args.role, "done": True, "seconds": result["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
