"""One fixed adaptation arm, with atomic resumable checkpoints."""

import argparse, math, os, random, time, sys
from data_v3 import StageStream
from prepare import OUT, V, read, write, digest
from vsr_runtime import inputs, fresh, append
from method_v3 import dense, metrics, flags
import numpy as np
import torch
from tqdm import tqdm

N = 5837
TOTAL = 5 * N
ARMS = ("vsr", "geometry_control")


def mode(arm):
    return "vsr" if arm == "vsr" else "plain"


def weights():
    obj = read(OUT / "calibration.json")
    return [
        torch.tensor(obj[k], dtype=torch.float32, device="cuda") for k in ("b", "a")
    ]


def base():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    m, opt = fresh()
    p = V / "geometry_control/seed_0/step_029185.pt"
    assert (
        digest(p) == "6e2a41ef26c9d9230b377722d0009723873c65f5b53836b8b3246f8ddf11e982"
    )
    ck = torch.load(p, map_location="cpu", weights_only=False)
    m.load_lora_state(ck["model"])
    opt.load_state_dict(ck["optimizer"])
    assert all(int(s["step"]) == 29185 for s in opt.state.values())
    return m, opt


def snapshot(m, opt, s, arm, lock):
    return dict(
        model=m.lora_state(),
        optimizer=opt.state_dict(),
        stage_step=s,
        global_step=29185 + s,
        arm=arm,
        lock=lock,
        sampler=divmod(s, N),
        scheduler=dict(start=3.25e-6, end=3.25e-7, total=TOTAL, cursor=s),
        cpu_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(),
        py_rng=random.getstate(),
        np_rng=np.random.get_state(),
    )


def restore(m, opt, state, arm, lock):
    s = state["stage_step"]
    assert (
        state["lock"] == lock
        and state["arm"] == arm
        and tuple(state["sampler"]) == divmod(s, N)
        and state["scheduler"]["cursor"] == s
    )
    m.load_lora_state(state["model"])
    opt.load_state_dict(state["optimizer"])
    assert all(int(a["step"]) == 29185 + s for a in opt.state.values())
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    random.setstate(state["py_rng"])
    np.random.set_state(state["np_rng"])
    return s


def checkpoint(m, opt, s, arm, lock, folder):
    p = folder / f"step_{s:06}.pt"
    tmp = folder / "checkpoint.tmp"
    torch.save(snapshot(m, opt, s, arm, lock), tmp)
    if not p.exists():
        os.link(tmp, p)
    os.replace(tmp, folder / "last.pt")
    if s == TOTAL and not (folder / "checkpoint.pt").exists():
        os.link(p, folder / "checkpoint.pt")


def lr(s):
    return 3.25e-7 + (3.25e-6 - 3.25e-7) * 0.5 * (
        1 + math.cos(math.pi * (s - 1) / (TOTAL - 1))
    )


def objective(m, item, arm, b, a):
    rgb, sc, raw = item
    z, f, anchor = inputs(m, rgb)
    c = dense(z, mode(arm))
    met, _ = metrics(z, f)
    ref, valid = flags(f, sc)
    residual = (met - ref * z.new_tensor([0.95, 0.90, 0.90])).relu()
    phi = ((residual / b[(sc == 3).long()]).square() * valid).sum(0) / valid.sum(
        0
    ).clamp_min(1)
    weighted = 0.5 * a * phi
    pieces = [c, 0.2 * anchor, *weighted]
    return sum(pieces), pieces, (z, f, met, ref, valid, residual, phi, sc, raw)


def update(m, opt, item, arm, b, a, s):
    opt.zero_grad(set_to_none=True)
    total, parts, aux = objective(m, item, arm, b, a)
    total.backward()
    gn = torch.nn.utils.clip_grad_norm_(
        m.trainable_parameters(), 1.0, error_if_nonfinite=True
    )
    for group in opt.param_groups:
        group["lr"] = lr(s)
    opt.step()
    z, f, met, ref, valid, res, phi, sc, raw = aux
    with torch.no_grad():
        scalar = torch.stack([total, *parts, gn, *phi])
        d = 1 - (z[:, 1:5] * z[:, :4]).sum(-1)
        d0 = 1 - (f[:, 1:5] * f[:, :4]).sum(-1)
        floor = ((z[:, 1:5] - z[:, :4]).norm(dim=-1) < 1e-6).any(1)
        columns = torch.cat(
            [
                torch.ones_like(sc[:, None]),
                met,
                ref,
                valid & (res > 0),
                valid,
                floor[:, None],
                d > 0.95 * d0,
            ],
            1,
        ).float()
        bins = torch.stack(
            [
                ((sc == scale) & (raw == flag)).float()
                for scale in [1, 3]
                for flag in [False, True]
            ]
        )
        return scalar.detach(), bins @ columns


def diag(m, arm, b, a):
    fixed = StageStream(0)
    rv = []
    for i in [0, 8, 16, 24]:
        total, parts, (z, f, met, _, _, _, _, sc, _) = objective(
            m, fixed.item(i), arm, b, a
        )

        def grad(v):
            return torch.cat(
                [
                    x.flatten()
                    for x in torch.autograd.grad(
                        v, m.trainable_parameters(), retain_graph=True
                    )
                ]
            )

        g = torch.stack([grad(v) for v in parts])
        targets = torch.stack([grad(v) for v in met[sc == 1].mean(0)])

        def cos(x, y):
            return (
                torch.nn.functional.normalize(x, dim=1)
                @ torch.nn.functional.normalize(y, dim=1).T
            )

        cz = torch.autograd.grad(parts[0], z, retain_graph=True)[0]
        l = z[:, :5].detach().transpose(0, 1)
        r = z[:, 5].detach()
        logits = l @ r.T / 0.1
        w = (logits.softmax(1) + logits.softmax(2)).masked_fill(
            torch.eye(len(z), device=z.device, dtype=torch.bool), 0
        ) / (10 * len(z))
        ng = w @ r / 0.1
        rg = (w.transpose(1, 2) @ l).sum(0) / 0.1
        if arm == "vsr":
            ng = ng.mean(0, keepdim=True).expand_as(ng)
        neg = torch.cat([ng.transpose(0, 1), rg[:, None]], 1)
        energies = {}
        for name, val in [("positive", cz - neg), ("negative", neg), ("total", cz)]:
            v = val - z.detach() * (val * z.detach()).sum(-1, keepdim=True)
            energies[name] = v.square().sum((0, 2)).tolist()
        rv.append(
            dict(
                batch=i,
                norm=g.norm(dim=1).tolist(),
                cosine_to_short_DEJ=cos(g, targets).tolist(),
                role_energy=energies,
            )
        )
    return rv


def main(arm, end_epoch):
    torch.set_num_threads(1)
    folder = OUT / arm / "seed_0"
    folder.mkdir(parents=True, exist_ok=True)
    assert read(OUT / "unit_test_report.json")["passed"]
    lock = digest(OUT / "source_lock.json")
    b, a = weights()
    m, opt = base()
    step = 0
    saved = sorted(folder.glob("step_*.pt"))
    if saved:
        step = restore(
            m,
            opt,
            torch.load(saved[-1], map_location="cpu", weights_only=False),
            arm,
            lock,
        )
    if step and step % N == 0 and not (folder / f"diag_{step // N}.json").exists():
        write(folder / f"diag_{step // N}.json", diag(m, arm, b, a))
    target = end_epoch * N
    if step >= target:
        return
    if not (folder / "diag_0.json").exists():
        write(folder / "diag_0.json", diag(m, arm, b, a))
    began = time.time()
    append(folder / "events.jsonl", dict(start=began, from_step=step, target=target))
    start = time.monotonic()
    group = []
    bins = []
    with tqdm(
        total=TOTAL,
        initial=step,
        desc=arm,
        unit="step",
        mininterval=2,
        dynamic_ncols=True,
    ) as bar:
        for i in range(step, target):
            e, k = divmod(i, N)
            s = i + 1
            if i == step or k == 0:
                stream = StageStream(e)
            val, acc = update(m, opt, stream.item(k), arm, b, a, s)
            group.append(val)
            bins.append(acc)
            if s % 10 == 0 or s % N == 0:
                bar.set_postfix_str(
                    f"epoch={e + 1}/5 step={s} loss={float(val[0]):.4f}", refresh=False
                )
                bar.update(s - bar.n)
            if s % 100 == 0 or s % N == 0 or s == 1:
                duration = time.monotonic() - start
                values = torch.stack(group).mean(0).tolist()
                rec = dict(
                    step=s,
                    epoch=s / N,
                    window=len(group),
                    lr=lr(s),
                    time=time.time(),
                    seconds_per_step=duration / len(group),
                    strata_sums=torch.stack(bins).sum(0).tolist(),
                )
                rec.update(
                    zip(
                        [
                            "loss",
                            "C",
                            "anchor_weighted",
                            "D_weighted",
                            "E_weighted",
                            "J_weighted",
                            "gradient_norm",
                            "D_phi",
                            "E_phi",
                            "J_phi",
                        ],
                        values,
                    )
                )
                append(folder / "history.jsonl", rec)
                write(folder / "progress.json", rec)
                group.clear()
                bins.clear()
                start = time.monotonic()
            if s % 500 == 0 or s % N == 0:
                checkpoint(m, opt, s, arm, lock, folder)
            if s % N == 0:
                write(folder / f"diag_{e + 1}.json", diag(m, arm, b, a))
    append(
        folder / "events.jsonl",
        dict(
            end=time.time(), from_step=step, reached=target, seconds=time.time() - began
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=ARMS)
    p.add_argument("end_epoch", type=int, choices=[3, 5])
    args = p.parse_args()
    main(args.arm, args.end_epoch)
