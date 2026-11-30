"""Run one phase-one arm through its next authorized common endpoint."""

import argparse
import math
import os
import random
import time

import numpy as np
import torch

from vsr_runtime import (
    OUT,
    BatchStream,
    append,
    fresh,
    inputs,
    lr_for,
    read,
    sha,
    torch_setup,
    write,
)
from method import negative_gradient, terms


def coefficients():
    cal = read(OUT / "calibration.json")
    return tuple(torch.tensor(cal[key], device="cuda") for key in ("b", "a"))


def gradients(loss, model):
    return torch.cat(
        [
            p.reshape(-1)
            for p in torch.autograd.grad(loss, model.trainable_parameters(), retain_graph=True)
        ]
    )


def diagnose(model, arm, epoch, b, a):
    stream = BatchStream(0)
    out = []
    for i in [0, 8, 16, 24]:
        z, ref, anchor = inputs(model, stream.load(i))
        _, v = terms(z, ref, anchor, arm, epoch, b, a)
        gs = [gradients(t, model) for t in (v["C"], 0.2 * anchor, *v["weighted"])]
        geom = sum(gs[2:])

        def cosine(x, y):
            den = x.norm() * y.norm()
            return (x @ y / den).item() if den.item() > 0 else None

        g = negative_gradient(z.detach(), 0.1)
        proj = g.mean(1, keepdim=True).expand_as(g)
        routed = proj if arm == "vsr" else g
        out.append(
            dict(
                batch=i,
                norms=[x.norm().item() for x in gs],
                C_geom=cosine(gs[0], geom),
                anchor_geom=cosine(gs[1], geom),
                residual=v["residual"].detach().tolist(),
                active=(v["residual"] > 0).tolist(),
                neg_before=g.norm().item(),
                neg_after=routed.norm().item(),
                within_before=(g - proj).norm().item(),
                within_after=(routed - routed.mean(1, keepdim=True)).norm().item(),
            )
        )
    return out


def update(model, opt, rgb, arm, step, n, b, a):
    opt.zero_grad(set_to_none=True)
    z, ref, anchor = inputs(model, rgb)
    loss, v = terms(z, ref, anchor, arm, step / n, b, a)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(
        model.trainable_parameters(), 1.0, error_if_nonfinite=True
    )
    lr = lr_for(step, n)
    for group in opt.param_groups:
        group["lr"] = lr
    opt.step()
    values = torch.cat(
        [
            loss.detach()[None],
            v["C"].detach()[None],
            (0.2 * anchor.detach())[None],
            v["weighted"].detach(),
            v["metrics"].detach(),
            v["frozen"].detach(),
            v["residual"].detach(),
            v["phi"].detach(),
            grad.detach()[None],
            v["valid"][None],
        ]
    )
    return values, lr


KEYS = [
    "loss",
    "C",
    "beta_anchor",
    "weighted_D",
    "weighted_E",
    "weighted_J",
    "D",
    "E",
    "J",
    "frozen_D",
    "frozen_E",
    "frozen_J",
    "residual_D",
    "residual_E",
    "residual_J",
    "phi_D",
    "phi_E",
    "phi_J",
    "gradient_norm",
    "valid_fraction",
]


def snapshot(model, opt, step, n, arm, lock):
    return dict(
        model=model.lora_state(),
        optimizer=opt.state_dict(),
        step=step,
        arm=arm,
        seed=0,
        scheduler=dict(horizon=7, warmup=1, cursor=step, lr=lr_for(step, n)),
        amp="bf16",
        scaler=None,
        sampler=divmod(step, n),
        source_config_hash=lock,
        np_rng=np.random.get_state(),
        python_rng=random.getstate(),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(),
    )


def restore(model, opt, state, n, arm, lock):
    assert state["source_config_hash"] == lock and state["arm"] == arm
    assert (
        tuple(state["sampler"]) == divmod(state["step"], n)
        and state["scheduler"]["cursor"] == state["step"]
    )
    model.load_lora_state(state["model"])
    opt.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["np_rng"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])


def save(folder, state):
    path = folder / f"step_{state['step']:06}.pt"
    tmp = folder / "checkpoint.tmp"
    torch.save(state, tmp)
    os.link(tmp, path)
    os.replace(tmp, folder / "last.pt")


def train(arm, end):
    torch_setup()
    assert read(OUT / "unit_test_report.json")["passed"]
    cal = read(OUT / "calibration.json")
    assert cal["passed"]
    setup = read(OUT / "budget_lock.json")
    assert end in (3, 4, 5) and end <= setup["max_epochs"]
    if end > 3:
        assert read(OUT / "epoch3_decision.json")["continue_phase1"]
    n = read(OUT / "train_manifest.json")["steps"]
    lock = (
        sha(OUT / "source_lock.json")
        + sha(OUT / "calibration.json")
        + sha(OUT / "evaluation_lock.json")
        + sha(OUT / "train_manifest.json")
    )
    b, a = coefficients()
    folder = OUT / arm / "seed_0"
    folder.mkdir(parents=True, exist_ok=True)
    model, opt = fresh()
    step = 0
    if (folder / "last.pt").exists():
        state = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
        restore(model, opt, state, n, arm, lock)
        step = state["step"]
    if step == 0:
        write(folder / "diag_0.json", diagnose(model, arm, 0, b, a))
    start = time.time()
    window = []
    tick = time.monotonic()
    for k in range(step, end * n):
        epoch, ix = divmod(k, n)
        if ix == 0 or k == step:
            stream = BatchStream(epoch)
        stats, lr = update(model, opt, stream.load(ix), arm, k + 1, n, b, a)
        window.append(stats)
        s = k + 1
        if s % 100 == 0 or s % n == 0:
            vals = torch.stack(window).mean(0).tolist()
            mean = dict(zip(KEYS, vals, strict=True))
            assert all(math.isfinite(v) for v in vals)
            dt = time.monotonic() - tick
            append(
                folder / "history.jsonl",
                dict(
                    step=s,
                    epoch=s / n,
                    window=len(window),
                    lr=lr,
                    utc_unix=time.time(),
                    seconds_per_update=dt / len(window),
                    **mean,
                ),
            )
            tick = time.monotonic()
            window.clear()
            if time.time() > setup["deadline"] - 75:
                save(folder, snapshot(model, opt, s, n, arm, lock))
                raise TimeoutError("phase 1 budget guard")
        if s % n == 0 or s % 1000 == 0:
            save(folder, snapshot(model, opt, s, n, arm, lock))
        if s % n == 0 and s // n in (3, 5):
            write(folder / f"diag_{s // n}.json", diagnose(model, arm, s // n, b, a))
    append(
        folder / "segments.jsonl",
        dict(start=start, end=time.time(), start_step=step, end_step=end * n),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["vsr", "geometry_control"])
    p.add_argument("end", type=int)
    args = p.parse_args()
    train(args.arm, args.end)
