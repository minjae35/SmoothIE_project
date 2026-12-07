"""Pre-training check for replacing covariance with relational preservation.

No optimizer update. Existing checkpoints and reports are read only.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import PROPOSED_SHA, choose_families, sha256  # noqa: E402
from eval_instance_aware_retrieval import load_student  # noqa: E402
from pilot_whole_partial import SELECTION  # noqa: E402
from train_instance_aware import (  # noqa: E402
    BATCH,
    DISTILL,
    OUT,
    PRESERVE,
    SEED,
    batch_terms,
    build_pool,
    cache_references,
    encode_chunks,
    load_images,
    lock_schedule,
    preservation_loss,
    smoothness,
    stack_views,
    window_batch,
    write_json,
)

README = ROOT / "README.md"
REPORT = OUT / "relational_precheck.json"
CAPS = json.loads((OUT / "reference_caps.json").read_text())
LAMBDA_COV = 0.01


def family_hash(family: str) -> str:
    return hashlib.sha256(f"{SEED}|{family}".encode()).hexdigest()


def flat(grads: tuple) -> torch.Tensor:
    return torch.cat([grad.reshape(-1) for grad in grads if grad is not None])


def cosine(left: torch.Tensor, right: torch.Tensor) -> float | None:
    denom = left.norm() * right.norm()
    if float(denom) == 0:
        return None
    return float(torch.dot(left, right) / denom)


def upper(values: torch.Tensor) -> torch.Tensor:
    index = torch.triu_indices(values.shape[0], values.shape[0], offset=1, device=values.device)
    return values[index[0], index[1]]


def mse_off(left: np.ndarray, right: np.ndarray) -> float:
    gap = left @ left.T - right @ right.T
    index = np.triu_indices(len(left), 1)
    return float(np.mean(np.square(gap[index])))


def representatives(encoded: torch.Tensor, episodes: list[dict]) -> torch.Tensor:
    vectors = []
    for episode in episodes:
        pair = encoded[episode["slice"]]
        total = pair.sum(dim=0)
        norm = total.norm()
        if float(norm) <= 1e-8 or not torch.isfinite(norm):
            raise RuntimeError(f"representative norm is not usable for {episode['family']}")
        vectors.append(total / norm)
    return torch.stack(vectors)


def relational_loss(student: torch.Tensor, teacher: torch.Tensor, sigma2: float) -> torch.Tensor:
    if student.shape[0] < 2:
        raise RuntimeError("a relational batch has fewer than two families")
    gap = upper(student @ student.T) - upper(teacher @ teacher.T).detach()
    return gap.square().mean() / sigma2


def episodes_from(windows: list[dict]) -> list[dict]:
    seen = set()
    found = []
    for index, window in enumerate(windows):
        if window["family"] in seen:
            continue
        azimuths = [int(item) for item in window["variance"]]
        if azimuths[0] == azimuths[1]:
            continue
        seen.add(window["family"])
        found.append({"family": window["family"], "index": index, "slice": [2 * index, 2 * index + 1]})
    return found


def cpu_fixture() -> dict:
    generator = torch.Generator().manual_seed(0)
    views = torch.randn(4, 2, 8, generator=generator)
    teacher = torch.nn.functional.normalize(views.sum(dim=1), dim=-1)
    student = teacher.clone().requires_grad_(True)
    sigma2 = 0.2
    same = relational_loss(student, teacher, sigma2)
    orthogonal, _ = torch.linalg.qr(torch.randn(8, 8, generator=generator))
    rotated = torch.nn.functional.normalize((views @ orthogonal.T).sum(dim=1), dim=-1)
    invariant = relational_loss(rotated, teacher @ orthogonal.T, sigma2)
    swapped = student.detach().clone()
    swapped[0], swapped[1] = swapped[1].clone(), swapped[0].clone()
    increased = relational_loss(swapped, teacher, sigma2)
    flipped = torch.nn.functional.normalize(views.flip(1).sum(dim=1), dim=-1)
    return {
        "same_model_abs": float(same.detach()),
        "orthogonal_gap": float((invariant - same).abs().detach()),
        "swap_increases": bool(float(increased.detach()) > float(same.detach()) + 1e-6),
        "view_order_gap": float((flipped - teacher).abs().max()),
    }


def choose_probe(pool: dict) -> list[dict]:
    spins = defaultdict(dict)
    for window in pool["windows"]:
        spins[window["family"]][window["spin_id"]] = {
            "spin_id": window["spin_id"],
            "square": window["square"],
            "views": tuple(sorted(int(item) for item in window["variance_pool"])),
        }
    eligible = []
    for family in pool["families"]:
        good = [row for row in spins[family].values() if len(set(row["views"])) >= 4]
        if good:
            eligible.append((family, good))
    eligible.sort(key=lambda item: family_hash(item[0]))
    if len(eligible) < 128:
        raise RuntimeError(f"only {len(eligible)} families have four distinct views")
    generator = np.random.default_rng(SEED)
    chosen = []
    for family, good in eligible[:128]:
        good = sorted(good, key=lambda row: row["spin_id"])
        spin = good[int(generator.integers(0, len(good)))]
        views = list(dict.fromkeys(spin["views"]))
        order = generator.permutation(len(views))
        picked = [views[int(index)] for index in order[:4]]
        chosen.append({
            "family": family,
            "spin_id": spin["spin_id"],
            "square": spin["square"],
            "A": picked[:2],
            "B": picked[2:],
        })
    return chosen


def unit_pair(table: dict, row: dict, key: str) -> np.ndarray:
    views = [table[(row["spin_id"], azimuth)] for azimuth in row[key]]
    total = np.sum(np.stack(views), axis=0)
    return total / np.linalg.norm(total)


def jackknife(student_a: np.ndarray, student_b: np.ndarray, teacher_a: np.ndarray, teacher_b: np.ndarray) -> dict:
    full_d = 0.5 * (mse_off(student_a, teacher_a) + mse_off(student_b, teacher_b))
    full_n = mse_off(teacher_a, teacher_b)
    full = full_d - full_n
    removed = []
    for index in range(len(student_a)):
        mask = np.ones(len(student_a), dtype=bool)
        mask[index] = False
        value = 0.5 * (mse_off(student_a[mask], teacher_a[mask]) + mse_off(student_b[mask], teacher_b[mask]))
        removed.append(value - mse_off(teacher_a[mask], teacher_b[mask]))
    samples = np.asarray(removed, dtype=np.float64)
    count = len(samples)
    se = float(np.sqrt((count - 1) / count * np.sum(np.square(samples - samples.mean()))))
    return {
        "d": full_d,
        "n": full_n,
        "d_minus_n": full,
        "jackknife_se": se,
        "ci95": [full - 1.96 * se, full + 1.96 * se],
        "families": count,
        "pairs": count * (count - 1) // 2,
    }


def history_signal() -> dict:
    rows = []
    for line in (OUT / "candidate_history.jsonl").read_text().splitlines()[:100]:
        item = json.loads(line)
        grad = item.get("gradients") or {}
        rows.append(grad.get("norm_s"))
    values = np.asarray([value for value in rows if value is not None], dtype=np.float64)
    return {"steps": int(len(values)), "mean_norm_s": float(values.mean()), "median_norm_s": float(np.median(values)), "min_norm_s": float(values.min()), "max_norm_s": float(values.max())}


def enable_trainable(model) -> list[torch.nn.Parameter]:
    for name, parameter in model.named_parameters():
        trainable = name.startswith("backbone.blocks.8.") or name.startswith("backbone.blocks.9.") or name.startswith("backbone.blocks.10.") or name.startswith("backbone.blocks.11.") or name.startswith("backbone.norm.")
        parameter.requires_grad_(trainable)
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def signal(model, images, windows, bundle, references, frozen, sigma2, device) -> dict:
    parameters = enable_trainable(model)
    model.zero_grad(set_to_none=True)
    batch_images, proposed_points = window_batch(images, windows, references)
    preserve_keys = [(item["spin_id"], item["azimuth"]) for item in bundle]
    packed = np.concatenate([batch_images, stack_views(images, preserve_keys)], axis=0)
    encoded = encode_chunks(model, packed, device, True)
    terms = batch_terms(encoded[: len(batch_images)], proposed_points, windows)
    loss_s, smooth_parts = smoothness(terms, windows, CAPS["caps"], CAPS["proposed"])
    student_preserve = encoded[len(batch_images) :]
    frozen_unit = torch.tensor(np.stack([frozen[key] for key in preserve_keys]), device=device)
    proposed_unit = torch.tensor(np.stack([references[key] for key in preserve_keys]), device=device)
    weights = torch.tensor([window["weight"] for window in windows], device=device, dtype=torch.float32)
    from train_instance_aware import weighted_mean

    d90_student = weighted_mean(terms["d90"], weights)
    within_student = weighted_mean(terms["within"], weights)
    with torch.no_grad():
        frozen_points = torch.tensor(np.stack([frozen[(window["spin_id"], azimuth)] for window in windows for azimuth in window["slots"][:5]]), device=device).view(BATCH, 5, -1)
        frozen_far = torch.tensor(np.stack([frozen[(window["spin_id"], window["far"])] for window in windows]), device=device)
        proposed_var = torch.tensor(np.stack([references[(window["spin_id"], azimuth)] for window in windows for azimuth in window["variance"]]), device=device).view(BATCH, 2, -1)
        frozen_d90 = weighted_mean(1.0 - (frozen_points[:, 2] * frozen_far).sum(dim=-1), weights)
        proposed_w = weighted_mean(0.5 * (proposed_var[:, 0] - proposed_var[:, 1]).square().sum(dim=-1), weights)
    loss_p, hinge, parts = preservation_loss(student_preserve, frozen_unit, proposed_unit, d90_student, within_student, frozen_d90, proposed_w)
    variance = encoded[BATCH * 6 : BATCH * 8]
    selected = episodes_from(windows)
    student_u = representatives(variance, selected)
    teacher_u = []
    for episode in selected:
        window = windows[episode["index"]]
        pair = np.stack([references[(window["spin_id"], int(azimuth))] for azimuth in window["variance"]])
        total = pair.sum(axis=0)
        teacher_u.append(total / np.linalg.norm(total))
    teacher = torch.tensor(np.stack(teacher_u), device=device, dtype=student_u.dtype)
    loss_rel = relational_loss(student_u, teacher, sigma2)
    grad_s = flat(torch.autograd.grad(loss_s, parameters, retain_graph=True, allow_unused=True))
    grad_rel = flat(torch.autograd.grad(LAMBDA_COV * loss_rel, parameters, retain_graph=True, allow_unused=True))
    grad_h = flat(torch.autograd.grad(hinge, parameters, retain_graph=False, allow_unused=True))
    model.zero_grad(set_to_none=True)
    return {
        "P": float(loss_p.detach()),
        "H": parts["H"],
        "S": float(loss_s.detach()),
        "smoothness": smooth_parts,
        "Lrel": float(loss_rel.detach()),
        "families_in_relational_batch": len(selected),
        "norm_s": float(grad_s.norm()),
        "norm_h": float(grad_h.norm()),
        "norm_lambda_lrel": float(grad_rel.norm()),
        "lambda_lrel_over_s": None if float(grad_s.norm()) == 0 else float(grad_rel.norm() / grad_s.norm()),
        "cosine_lrel_s": cosine(grad_rel, grad_s),
        "cosine_lrel_h": cosine(grad_rel, grad_h),
    }


def sigma_reference(model, images, batches, device) -> dict:
    views = {}
    for batch in batches:
        for window in batch:
            for azimuth in window["variance"]:
                views[(window["spin_id"], int(azimuth))] = window["square"]
    encoded = cache_references(model, {key: images[key] for key in views}, device)
    weighted = []
    skipped = []
    for batch_index, batch in enumerate(batches):
        selected = []
        seen = set()
        for window in batch:
            if window["family"] in seen:
                continue
            azimuths = [int(item) for item in window["variance"]]
            if azimuths[0] == azimuths[1]:
                continue
            seen.add(window["family"])
            pair = np.stack([encoded[(window["spin_id"], azimuth)] for azimuth in azimuths])
            total = pair.sum(axis=0)
            norm = float(np.linalg.norm(total))
            if norm <= 1e-8:
                raise RuntimeError(f"Proposed representative vanished in batch {batch_index}")
            selected.append(total / norm)
        if len(selected) < 2:
            skipped.append(batch_index)
            continue
        gram = np.stack(selected) @ np.stack(selected).T
        index = np.triu_indices(len(selected), 1)
        weighted.append(np.asarray(gram[index], dtype=np.float64))
    if skipped:
        raise RuntimeError(f"relational reference is undefined for batches {skipped[:5]}")
    mean = float(np.mean([item.mean() for item in weighted]))
    second = float(np.mean([np.mean(np.square(item)) for item in weighted]))
    sigma2 = second - mean ** 2
    return {"batches": len(weighted), "pairs_per_batch_mean": float(np.mean([len(item) for item in weighted])), "sigma2": sigma2, "mean_cosine": mean}


def _main() -> None:
    selection = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    readme = (README.stat().st_mtime, README.stat().st_size, sha256(README))
    if sha256(DISTILL / "proposed.pt") != PROPOSED_SHA:
        raise RuntimeError("Proposed checkpoint hash changed")
    fixture = cpu_fixture()
    if fixture["same_model_abs"] > 1e-6 or fixture["orthogonal_gap"] > 1e-5 or not fixture["swap_increases"] or fixture["view_order_gap"] > 1e-6:
        raise RuntimeError(f"relational fixture failed: {fixture}")
    pool = build_pool()
    schedule = lock_schedule(pool)
    internal = set(choose_families()["internal_dev"])
    if len(pool["families"]) != 1093 or set(pool["families"]) & internal:
        raise RuntimeError("the 1093-family manifest is not the disjoint fit pool")
    probe = choose_probe(pool)
    if set(row["family"] for row in probe) & internal:
        raise RuntimeError("the relational probe overlaps evaluation families")
    views = {}
    for row in probe:
        for azimuth in row["A"] + row["B"]:
            views[(row["spin_id"], azimuth)] = row["square"]
    for batch in schedule["batches"][:100]:
        for window in batch:
            for azimuth in list(window["slots"][:5]) + [window["far"], *window["variance"]]:
                views[(window["spin_id"], int(azimuth))] = window["square"]
    for item in schedule["preserve"][0]:
        views[(item["spin_id"], int(item["azimuth"]))] = item["square"]
    print(json.dumps({"families": 1093, "probe": len(probe), "views": len(views), "fixture": fixture}), flush=True)
    images = load_images(views)
    device = torch.device("cuda:0")
    from train_instance_aware import FourBlockStudent

    proposed = FourBlockStudent().to(device).eval()
    state = torch.load(DISTILL / "proposed.pt", map_location="cpu", weights_only=True)
    proposed.load_proposed(state["trainable"])
    frozen = FourBlockStudent().to(device).eval()
    banks = {
        "proposed": cache_references(proposed, images, device),
        "frozen": cache_references(frozen, images, device),
        "control": cache_references(load_student(OUT / "control_step100.pt", device, True), images, device),
        "candidate": cache_references(load_student(OUT / "candidate_step100.pt", device, True), images, device),
    }
    del proposed, frozen
    torch.cuda.empty_cache()

    def matrix(name: str, key: str) -> np.ndarray:
        return np.stack([unit_pair(banks[name], row, key) for row in probe])

    teacher_a, teacher_b = matrix("proposed", "A"), matrix("proposed", "B")
    candidate = jackknife(matrix("candidate", "A"), matrix("candidate", "B"), teacher_a, teacher_b)
    control = jackknife(matrix("control", "A"), matrix("control", "B"), teacher_a, teacher_b)
    proposed_model = FourBlockStudent().to(device).eval()
    proposed_model.load_proposed(state["trainable"])
    scale = sigma_reference(proposed_model, images, schedule["batches"][:100], device)
    if scale["sigma2"] <= 1e-8:
        raise RuntimeError("Proposed relational variance is not identifiable")
    first = schedule["batches"][0]
    bundle = schedule["preserve"][0]
    if len(bundle) != PRESERVE:
        raise RuntimeError("the first preservation bundle is not 128")
    signals = {}
    for name, loader in (
        ("proposed", lambda: proposed_model),
        ("control", lambda: load_student(OUT / "control_step100.pt", device, True)),
        ("candidate", lambda: load_student(OUT / "candidate_step100.pt", device, True)),
    ):
        model = loader()
        signals[name] = signal(model, images, first, bundle, banks["proposed"], banks["frozen"], scale["sigma2"], device)
        del model
        torch.cuda.empty_cache()
    recorded = json.loads((OUT / "candidate_history.jsonl").read_text().splitlines()[0])
    replay_gap = {
        "P": abs(signals["proposed"]["P"] - recorded["P"]),
        "S": abs(signals["proposed"]["S"] - recorded["S"]),
        "norm_s": abs(signals["proposed"]["norm_s"] - recorded["gradients"]["norm_s"]),
    }
    schedule_recovered = replay_gap["P"] < 1e-3 and replay_gap["S"] < 1e-3 and replay_gap["norm_s"] < 5e-2
    gate = bool(candidate["ci95"][0] > 0 and schedule_recovered and fixture["swap_increases"])
    recorded_signal = history_signal()
    ratios = {
        name: None if recorded_signal["median_norm_s"] == 0 else signals[name]["norm_lambda_lrel"] / recorded_signal["median_norm_s"]
        for name in signals
    }
    active = signals["candidate"]
    opposes = active["cosine_lrel_s"] is not None and active["cosine_lrel_s"] < -0.5 and active["lambda_lrel_over_s"] is not None and active["lambda_lrel_over_s"] > 0.5
    meaningful = active["norm_lambda_lrel"] > 0.05 * recorded_signal["median_norm_s"]
    retrain = bool(gate and meaningful and not opposes)
    report = {
        "precheck_only": True,
        "optimizer_updates": 0,
        "retrain_justified": retrain,
        "spec_gate_d_minus_n": bool(candidate["ci95"][0] > 0),
        "schedule_recovered": schedule_recovered,
        "meaningful_regularizer": meaningful,
        "opposes_ab": opposes,
        "reason": None,
        "manifest": {
            "families": len(pool["families"]),
            "spins": len(pool["spins"]),
            "windows": len(pool["windows"]),
            "eval_overlap": len(set(pool["families"]) & internal),
            "seed": SEED,
            "lambda_cov": LAMBDA_COV,
            "probe_families": len(probe),
            "probe_rule": "sha256 of 0|family, then seed-0 spin and four-view permutation",
        },
        "checkpoints": {
            "proposed": sha256(DISTILL / "proposed.pt"),
            "control_step100": sha256(OUT / "control_step100.pt"),
            "candidate_step100": sha256(OUT / "candidate_step100.pt"),
        },
        "fixture": fixture,
        "sigma2": scale,
        "candidate_relation": candidate,
        "control_relation": control,
        "replay_gap": replay_gap,
        "recorded_ab_signal_first_100": recorded_signal,
        "signals": signals,
        "lambda_lrel_over_recorded_median_s": ratios,
    }
    if not schedule_recovered:
        report["reason"] = "HOLD: the first-batch A+B loss does not match the saved schedule"
    elif candidate["ci95"][0] <= 0:
        report["reason"] = "No-Go: candidate relational change does not exceed same-model view noise"
    elif not meaningful:
        report["reason"] = "No-Go: 0.01 Lrel is small next to the recorded A+B gradient"
    elif opposes:
        report["reason"] = "No-Go: 0.01 Lrel is large and opposed to the A+B gradient"
    else:
        report["reason"] = "the written d-n gate and the gradient check both allow a later 100-step run"
    write_json(REPORT, report)
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection or (README.stat().st_mtime, README.stat().st_size, sha256(README)) != readme:
        raise RuntimeError("selection.json or README.md changed")
    print(json.dumps({key: report[key] for key in ("retrain_justified", "spec_gate_d_minus_n", "schedule_recovered", "meaningful_regularizer", "opposes_ab", "reason")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    progress_path = OUT / "progress.json"
    saved_progress = progress_path.read_bytes() if progress_path.exists() else None
    try:
        _main()
    finally:
        if saved_progress is not None:
            progress_path.write_bytes(saved_progress)
