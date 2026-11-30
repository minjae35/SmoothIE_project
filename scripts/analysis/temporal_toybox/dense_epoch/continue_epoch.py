"""Explicit, manual continuation for a later authorized epoch using the retained AdamW moments."""

import argparse
import json
import time
from pathlib import Path
import torch

from data import Batches, OUT, STEPS, digest
from run import (
    POINTS,
    Development,
    cstate,
    components,
    fresh,
    gradnorm,
    init_hash,
    monitor,
    restore,
    write_json,
)


def continue_one(arm, source, folder):
    state = torch.load(source, map_location="cpu", weights_only=False)
    assert state["arm"] == arm and state["protocol_sha256"] == digest(
        OUT / "protocol.json"
    )
    step = state["step"]
    # Same entry point can resume any partial checkpoint produced by this continuation.
    epoch, cursor = divmod(step, STEPS)
    if epoch < 1:
        raise ValueError("finish the authorized first epoch with run.py")
    folder.mkdir(exist_ok=True, parents=True)
    expected = OUT / arm
    if expected.resolve() == folder.resolve():
        raise ValueError("use a fresh continuation directory")
    if (
        any(folder.glob("*.pt"))
        and sorted(folder.glob("*.pt"))[-1].resolve() != source.resolve()
    ):
        raise ValueError(
            "resume the newest checkpoint in destination or use a new directory"
        )
    model, opt = fresh()
    assert init_hash(model) == state["initial"]
    restore(model, opt, state)
    batches = Batches(epoch)
    dev = Development(model)
    w = state["lambda_smooth"]
    if w != json.loads((OUT / "calibration.json").read_text())["weights"][arm]:
        raise ValueError("calibration mismatch")
    start = time.monotonic()
    log = []
    for i in range(cursor, STEPS):
        step = epoch * STEPS + i + 1
        opt.zero_grad(set_to_none=True)
        terms = components(model, batches.load(i))
        reg = terms["N" if arm == "N" else "L"]
        loss = terms["rank"] + 0.2 * terms["keep"] + w * reg
        row = {"step": step}
        if step % 512 == 0:
            row.update(
                rank_grad=gradnorm(terms["rank"], model.trainable_parameters()),
                weighted_smooth_grad=w * gradnorm(reg, model.trainable_parameters()),
            )
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(
            model.trainable_parameters(), 1.0, error_if_nonfinite=True
        )
        lr = 1e-5 if epoch < 12 else 3e-6
        for group in opt.param_groups:
            group["lr"] = lr
        opt.step()
        log.append(
            dict(
                row,
                **{k: v.item() for k, v in terms.items()},
                total=loss.item(),
                lr=lr,
                grad=gradient.item(),
            )
        )
        if step % 256 == 0 or i + 1 in POINTS:
            path = folder / f"step_{step:08d}.pt"
            if path.exists():
                raise FileExistsError(path)
            tmp = path.with_suffix(".partial")
            next_state = cstate(
                model,
                opt,
                step,
                arm,
                state["initial"],
                w,
                state["elapsed"] + time.monotonic() - start,
                state["protocol_sha256"],
                batches,
            )
            torch.save(next_state, tmp)
            journal = folder / f"loss_{step:08d}.json"
            if journal.exists():
                assert json.loads(journal.read_text()) == log
            else:
                write_json(journal, log)
            tmp.rename(path)
            log = []
        if i + 1 in POINTS:
            values = dev.score(model)
            # Preserve the epoch-zero fixed panel for comparisons across epochs.
            values.update(step=step, monitor=monitor(model, Batches(0), arm, w))
            write_json(folder / f"dev_{step:08d}.json", values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("C", "L", "N"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    continue_one(args.arm, args.source, args.destination)
