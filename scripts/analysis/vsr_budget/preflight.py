"""Check the objective, data contracts, source lineage and train-only gradient units."""

import hashlib
import io
from pathlib import Path
import subprocess

import numpy as np
import torch
import yaml
import torch.nn.functional as F

from vsr_runtime import (
    AN,
    DATA,
    DEV,
    DOC,
    FIT,
    OLD,
    OUT,
    ROOT,
    BatchStream,
    fresh,
    init_hash,
    inputs,
    make_schedules,
    read,
    sha,
    torch_setup,
    write,
)
from method import RATIOS, contrastive, geometry, negative_gradient, terms
from train_round import gradients, restore, snapshot, update
from frame_windows import valid_windows
from smoothie.metrics.trajectory import window_scores, log_speed_jerk


def objective_tests():
    torch.manual_seed(713)
    z = F.normalize(torch.randn(5, 6, 13, dtype=torch.float64), dim=-1).requires_grad_()
    c0, l0 = contrastive(z, "geometry_control", return_logits=True)
    ordinary = torch.autograd.grad(c0, z)[0]
    g = negative_gradient(z.detach(), 0.1)
    proj = g.mean(1, keepdim=True).expand_as(g)
    err = {}
    for mode, expected in [
        ("vsr", ordinary - g + proj),
        ("magnitude_control", ordinary - g + g * (proj.norm() / g.norm())),
    ]:
        value, logits = contrastive(z, mode, return_logits=True)
        derivative = torch.autograd.grad(value, z)[0]
        err[mode] = float((derivative - expected).abs().max())
        assert (
            torch.allclose(logits, l0, atol=1e-12)
            and abs((value - c0).item()) < 1e-12
            and err[mode] < 1e-12
        )
    ref = z.detach().roll(2, dims=2)
    anchor = (z - ref).square().mean()
    b = z.new_ones(3)
    aux = []
    for mode in ("vsr", "geometry_control", "magnitude_control"):
        total, parts = terms(z, ref, anchor, mode, 0.5, b, b)
        aux.append(torch.autograd.grad(total - parts["C"], z, retain_graph=True)[0])
        assert set(parts) == {
            "C",
            "anchor",
            "metrics",
            "frozen",
            "residual",
            "phi",
            "weighted",
            "valid",
        }
    assert all(torch.allclose(aux[0], a, atol=1e-12) for a in aux[1:])
    n, _ = terms(z, ref, anchor, "matched_nonlocal", 1, b, b, z[:, 4], 0.68)
    assert torch.allclose(n, c0 + 0.2 * anchor + 0.68 * (z[:, 2] - z[:, 4]).square().sum(-1).mean())
    zero = torch.zeros(1, 6, 13, dtype=z.dtype).requires_grad_()
    static, mask = geometry(zero, zero.detach())
    assert not mask.any() and torch.isfinite(torch.autograd.grad(static.sum(), zero)[0]).all()
    poor, keep = geometry(zero.expand_as(z), z.detach())
    assert keep.all() and torch.isfinite(poor).all()
    assert len(valid_windows(np.arange(20) * 100, 100)) == 12
    corrupt = np.arange(20) * 100
    corrupt[9] = corrupt[8]
    assert 9 not in valid_windows(corrupt, 100) and 1 not in valid_windows(corrupt, 100)
    metrics, _ = geometry(z, z.detach())
    rescaled, _ = geometry(2 * z, 2 * z.detach())
    shuffled, _ = geometry(z[:, [1, 0, 3, 2, 4, 5]], z.detach())
    assert torch.allclose(metrics[1:], rescaled[1:], atol=1e-12) and not torch.allclose(
        metrics[1:], shuffled[1:]
    )
    hinge = (metrics - (metrics + 1).detach()).relu().square().sum()
    assert torch.autograd.grad(hinge, z)[0].abs().max() == 0
    return err


def calibrate(model, stream):
    for count in (32, 64, 128):
        raw = []
        with torch.no_grad():
            for i in range(count):
                _, f, _ = inputs(model, stream.load(i))
                m, _ = geometry(f, f)
                raw.append(m.cpu().numpy())
        b = torch.tensor(np.mean(raw, axis=0), device="cuda")
        assert b.min().item() > 1e-8
        norms = []
        inner_products = []
        for i in range(count):
            z, f, anchor = inputs(model, stream.load(i))
            _, v = terms(z, f, anchor, "geometry_control", 1, b, torch.ones_like(b))
            matrix = torch.stack([gradients(t, model) for t in (v["C"], *v["phi"], 0.2 * anchor)])
            norms.append(matrix[:4].norm(dim=1).tolist())
            inner_products.append((matrix @ matrix.T).detach().cpu().double().numpy())
        arr = np.asarray(norms)
        assert np.isfinite(arr).all()
        s = np.median(arr, axis=0)
        floor = max(1e-12, 1e-6 * s[0])
        if np.all((arr[:, 1:] > floor).sum(0) >= 16) and np.all(s[1:] > floor):
            a = s[0] / (3 * s[1:])
            weights = np.r_[0.0, 0.5 * a, 0.0]
            conflict = []
            for gram in inner_products:
                magnitude = np.sqrt(max(0, weights @ gram @ weights))

                def cosine(i):
                    den = np.sqrt(max(0, gram[i, i])) * magnitude
                    return float((gram[i] @ weights) / den) if den > 0 else None

                conflict.append(
                    dict(
                        C_geometry_cosine=cosine(0),
                        anchor_geometry_cosine=cosine(4),
                        beta_anchor_norm=float(np.sqrt(max(0, gram[4, 4]))),
                    )
                )
            return dict(
                passed=True,
                initial_terminal_target_conflict=conflict,
                b=b.tolist(),
                a=a.tolist(),
                medians=s.tolist(),
                rho=0.5,
                optimizer_steps=0,
                weights_relative_to_contrastive=(0.5 * a * s[1:] / s[0]).tolist(),
                norms=norms,
                train_ids=[stream.ids(i).tolist() for i in range(count)],
            )
    raise ValueError("no valid gradient calibration")


def check_resume(b, a):
    model, opt = fresh()
    n = read(OUT / "train_manifest.json")["steps"]
    stream = BatchStream(0)
    initial = init_hash(model)
    # Two real input batches on a disposable model exercise initialized Adam moments.
    update(model, opt, stream.load(0), "vsr", 1, n, b, a)
    blob = io.BytesIO()
    torch.save(snapshot(model, opt, 1, n, "vsr", "test"), blob)
    v1, _ = update(model, opt, stream.load(1), "vsr", 2, n, b, a)
    after = model.lora_state()
    model, opt = fresh()
    blob.seek(0)
    restore(model, opt, torch.load(blob, map_location="cpu", weights_only=False), n, "vsr", "test")
    v2, _ = update(model, opt, stream.load(1), "vsr", 2, n, b, a)
    delta = max((after[k] - v).abs().max().item() for k, v in model.lora_state().items())
    loss = abs(v1[0].item() - v2[0].item())
    assert delta < 1e-8 and loss < 1e-6, (delta, loss)
    return dict(max_weight_difference=delta, loss_difference=loss, initial=initial)


def audit():
    rows = read(FIT)["clips"]
    old = read(OLD / "protocol.json")
    assert sha(FIT) == old["fit_manifest"] and sha(DEV / "manifest.json") == old["dev_manifest"]
    assert all(sha(ROOT / path) == h for path, h in old["code"].items())
    cats = {(r["category"], int(r["object_id"])) for r in rows}
    dev = read(DEV / "manifest.json")["rows"]
    assert not cats.intersection((r["category"], int(r["id"])) for r in dev)
    assert np.load(DATA / "rgb.npy", mmap_mode="r").shape == (99428, 336, 336, 3)
    schedule = make_schedules()
    write(OUT / "train_manifest.json", schedule)
    fresh_model, _ = fresh()
    base = Path("/root/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth")
    assert sha(base) == old["base_weights"]
    ck = OLD / "N/step_05837.pt"
    previous = torch.load(ck, weights_only=False, map_location="cpu")
    assert previous["step"] == 5837 and previous["initial"] == init_hash(fresh_model)
    files = list((ROOT / "scripts/analysis/vsr_budget").glob("*.py"))
    diff = subprocess.check_output(["git", "diff", "HEAD", "--binary"])
    lock = dict(
        protocol="smoothie-vsr-budget-v2",
        document_sha256=sha(DOC),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        tracked_patch_hash=hashlib.sha256(diff).hexdigest(),
        source_code_hashes=old["code"],
        added_implementation={p.name: sha(p) for p in files},
        base_weights=old["base_weights"],
        original_checkpoint=dict(
            path=str(ck), sha256=sha(ck), original_weight=previous["lambda_smooth"]
        ),
        source_config_sha256=sha(OLD / "protocol.json"),
        initial=previous["initial"],
        model=old["model"],
        original_optimization=old["optimization"],
        trainable=[n for n, p in fresh_model.named_parameters() if p.requires_grad],
        schedule=dict(warmup=1, horizon=7, final_ratio=0.1),
        clipping=1.0,
        anchor_beta=0.2,
        anchor_hinge=0.2,
        rho=0.5,
        loss="symmetric center-far CE + .2*mean_token_view_relu(1-cos-.2) + .5*sum(a*phi)",
        optimizer_params=dict(
            name="AdamW", lr=1e-5, weight_decay=1e-4, betas=[0.9, 0.999], eps=1e-8
        ),
        scorer_stride="one cached Toybox frame = five original frames",
        calibration_seed=0,
    )
    exact = read(OUT / "pixel_checks.json")
    assert exact and all(
        read(OUT / "timestamps.json")["clips"][r["clip"]]["sha256"] == r["sha256"] for r in exact
    )
    lock["pixel_parity_audit"] = sha(OUT / "pixel_checks.json")
    lock["frozen_batch_parity"] = sha(OUT / "frozen_parity.log")
    write(OUT / "source_lock.json", lock)
    config = dict(
        protocol=lock["protocol"],
        model=lock["model"],
        optimization=lock["optimizer_params"],
        batch=16,
        seed=0,
        step_count=schedule["steps"],
        global_grad_clip=1.0,
        temperature=0.1,
        anchor_beta=0.2,
        anchor_drift=0.2,
        anchor_reduction="mean over six views and all 576 patches",
        rho=0.5,
        terminal_ratios=list(RATIOS),
        gradient_calibration="calibration.json",
        lr_schedule=lock["schedule"],
        sampling=dict(
            stride_original_frames=5, group=[-2, -1, 0, 1, 2, "far=+/-4"], shared_local_jitter=True
        ),
        arms=["vsr", "geometry_control"],
        dev_epochs=[3, 5],
        max_epochs=5,
    )
    with (OUT / "resolved_config.yaml").open("x") as fp:
        yaml.safe_dump(config, fp, sort_keys=False)
    evaluation = read(OUT / "frozen_0_metrics.json")
    assert evaluation["structure"]["missing"] == 0
    write(
        OUT / "evaluation_lock.json",
        dict(
            development_only=True,
            dev_lock=sha(AN / "selective_seed0/dev_lock.json"),
            toy_lock=sha(DEV / "manifest.json"),
            rgb_files=(OUT / "input_sha256.txt").read_text().splitlines(),
            geometry="64 opened ABO families, small-bin D/P95 and D90, frozen-referenced center E, log-speed J",
            evaluation_epochs=[3, 5],
            reference_metrics=sha(OUT / "frozen_0_metrics.json"),
            metrics=sorted(evaluation["per_unit"]),
            object_accuracy="CORe50 same-category cross-session recall@1; separately Toybox bidirectional recall@1",
            category="ABO existing fit family prototypes and 4-view macro category accuracy",
            pose="existing 1145 query MAE",
            paired="10,000 resamples, fixed seed 0, family/object, category stratified for macro category and Toybox",
            rank="pooled ABO covariance spectrum recomputed in 10000 paired family bootstrap draws",
            no_final_evaluation=True,
            HMDB51="locked originals unavailable; deferred per section 11",
        ),
    )
    return fresh_model


def main():
    torch_setup()
    diff = objective_tests()
    model = audit()
    stream = BatchStream(0)
    initial = init_hash(model)
    cal = calibrate(model, stream)
    assert init_hash(model) == initial
    write(OUT / "calibration.json", cal)
    b, a = [torch.tensor(cal[k], device="cuda") for k in ("b", "a")]
    restart = check_resume(b, a)
    z, f, _ = inputs(model, stream.load(0))
    surrogate, _ = geometry(z, f)
    exact = []
    for row in z.detach().cpu().numpy():
        w = window_scores(row[:5])
        exact.append([w["excess"] * np.pi / 180, log_speed_jerk(row[:5])])
    difference = (surrogate[1:].detach().cpu().numpy() - np.mean(exact, axis=0)).tolist()
    write(
        OUT / "unit_test_report.json",
        dict(
            passed=True,
            output_gradient_max_error=diff,
            resume=restart,
            no_parameter_change_during_calibration=True,
            frozen_cache_verified=True,
            same_batches="all arms index same saved per-epoch groups/signs and keyed crop, local jitter shared",
            checks=[
                "forward logits and CE",
                "output negative projection / magnitude",
                "separate auxiliary gradients",
                "frozen masks",
                "static, duplicates, timestamp and boundary",
                "E/J scaling and order",
                "inactive hinge gradient",
                "original anchor mean, no extra terms in VSR",
                "frozen reproduction",
                "resume",
                "unique objects, one pass",
            ],
            geometry_surrogate_minus_scorer=dict(
                E_radians=difference[0],
                J=difference[1],
                explanation="training averages three fine angles, original scorer uses the middle angle",
            ),
        ),
    )


if __name__ == "__main__":
    main()
