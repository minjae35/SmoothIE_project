"""Verify continuation identity with a disposable student and optimizer."""

import sys, tempfile
from pathlib import Path
import torch
from stage_train import StageStream, base, restore, snapshot, update, weights, ARMS
from prepare import ROOT, OUT, PRE, V, read, write, digest
from locks import DOC
from method_v3 import objective as geometry_penalty


def run(policy):
    assert policy in ("parent", "initial")
    folder = Path(__file__).parent
    if (OUT / "unit_test_report.json").exists():
        assert read(OUT / "calibration.json")["policy"] == policy
        return
    pre = read(PRE / "audit_parent.json")
    a = (
        pre["parent_calibration_if_reregistered"]
        if policy == "parent"
        else read(PRE / "coefficients.json")["a"]
    )
    cal = dict(
        policy=policy,
        a=a,
        b=read(PRE / "base.json")["b"],
        norms_at_parent=read(PRE / "decision_inputs.json")[
            "counterfactual_reweighting"
        ],
        targets=[0.95, 0.90, 0.90],
        rho=0.5,
        anchor=0.2,
        dense_reference="plain",
        calibration_batch_manifest=digest(PRE / "schedule.npz"),
        history_strata=["stride1_jpeg", "stride1_raw", "stride3_jpeg", "stride3_raw"],
        history_strata_sum_columns=[
            "windows",
            "D",
            "E_rad",
            "J",
            "frozen_D",
            "frozen_E_rad",
            "frozen_J",
            "active_D",
            "active_E",
            "active_J",
            "eligible_D",
            "eligible_E",
            "eligible_J",
            "candidate_floor_windows",
            "edge0_D_above_target",
            "edge1_D_above_target",
            "edge2_D_above_target",
            "edge3_D_above_target",
        ],
        diagnostic_parameter_gradient_order=[
            "C",
            "weighted_anchor",
            "weighted_D",
            "weighted_E",
            "weighted_J",
        ],
        epochs=5,
        arms=list(ARMS),
    )
    write(OUT / "calibration.json", cal)
    write(
        OUT / "parent_lock.json",
        dict(
            sha256=digest(V / "geometry_control/seed_0/step_029185.pt"),
            training_step=29185,
            lr=3.25e-6,
            optimizer="restore AdamW moments",
        ),
    )
    sources = {str(p.relative_to(ROOT)): digest(p) for p in sorted(folder.glob("*.py"))}
    for path in [
        DOC,
        OUT / "protocol_amendment_KO.md",
        OUT / "renderer_manifest.json",
        OUT / "input_manifest.json",
        OUT / "evaluation_lock.json",
        OUT / "calibration.json",
        OUT / "parent_lock.json",
        PRE / "schedule.npz",
        V / "source_lock.json",
    ]:
        sources[str(path.relative_to(ROOT))] = digest(path)
    write(
        OUT / "source_lock.json",
        dict(
            files=sources,
            git=__import__("subprocess")
            .check_output(["git", "rev-parse", "HEAD"], text=True)
            .strip(),
        ),
    )
    verify_shared()
    report = read(OUT / "shared_contracts.json")
    write(
        OUT / "unit_test_report.json",
        dict(
            **report,
            chosen_policy=policy,
            calibration_sha=digest(OUT / "calibration.json"),
        ),
    )


def verify_shared():
    import fcntl

    with (OUT / "shared_check.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        _verify_shared()


def _verify_shared():
    if (OUT / "shared_contracts.json").exists():
        return
    lock = "disposable-v3-checkpoint-contract"
    torch.set_num_threads(1)
    stream = StageStream(0)
    b, a = [
        torch.tensor(x, device="cuda", dtype=torch.float32)
        for x in [
            read(PRE / "base.json")["b"],
            read(PRE / "audit_parent.json")["parent_calibration_if_reregistered"],
        ]
    ]
    model, opt = base()
    sys.path.append(str(ROOT / "scripts/analysis/local/vsr_v3_preflight"))
    from probe import Stream as SparseStream

    sp = SparseStream()
    for i in [0, 15, 31]:
        assert torch.equal(sp.mixed(i), stream.item(i)[0])
    update(model, opt, stream.item(0), "vsr", b, a, 1)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "resume.pt"
        torch.save(snapshot(model, opt, 1, "vsr", lock), tmp)
        va, _ = update(model, opt, stream.item(1), "vsr", b, a, 2)
        m2, o2 = base()
        restore(
            m2, o2, torch.load(tmp, map_location="cpu", weights_only=False), "vsr", lock
        )
        vb, _ = update(m2, o2, stream.item(1), "vsr", b, a, 2)
        err = max(
            (p - q).abs().max().item()
            for p, q in zip(model.trainable_parameters(), m2.trainable_parameters())
        )
        print("resume parity", err, va.tolist(), vb.tolist(), flush=True)
        assert err < 1e-7 and torch.allclose(va, vb, atol=1e-6)
    torch.manual_seed(7)
    f = torch.nn.functional.normalize(torch.randn(4, 6, 768, device="cuda"), dim=-1)
    z = f.clone()
    z[0, :5] = f[0, 0]
    z.requires_grad_()
    sc = torch.tensor([1, 1, 3, 3], device="cuda")
    phi, _, _ = geometry_penalty(z, f, sc, b)
    grad = torch.autograd.grad(phi[0], z)[0]
    assert grad[0].norm() == 0 and grad[1].norm() > 0 and grad[2:].norm() == 0
    write(
        OUT / "shared_contracts.json",
        dict(
            passed=True,
            resume_max_parameter_error=err,
            loss_error=float((va[0] - vb[0]).abs()),
            sparse_augmentation_parity=[0, 15, 31],
            renderer_exact=read(OUT / "renderer_manifest.json")["sparse_parity"],
            per_window_hinge=True,
            coarse_D_gradient_zero=True,
            contracts=read(PRE / "contracts.json"),
            scorer_parity=read(PRE / "base.json")["official_E_rad_J_max_error"],
            disposable_model_only=True,
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "shared":
        verify_shared()
    else:
        run(sys.argv[1])
