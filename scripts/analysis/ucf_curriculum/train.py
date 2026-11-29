"""Seed-0 SimCLR with the existing temporal L2 in an early or late window."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import BATCH, UPDATES, Encoder, augment_many, coefficient, learning_rate, nt_xent, temporal_l2, ROOT_OUT

OUT = Path(ROOT_OUT)


def load_pairs():
    meta = json.loads((OUT / "pairs.json").read_text())
    frames = []
    eligible = []
    for row in meta:
        pair = []
        for suffix in ("a", "b"):
            image = Image.open(OUT / "pairs" / f"{row['index']:05d}_{suffix}.jpg").convert("RGB")
            pair.append(torch.from_numpy(np.array(image)).permute(2, 0, 1))
        frames.append(torch.stack(pair))
        eligible.append(bool(row["eligible"]))
    return torch.stack(frames), torch.tensor(eligible)


def order(count: int) -> np.ndarray:
    path = OUT / "order.npy"
    if path.exists():
        return np.load(path)
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.permutation(count) for _ in range((UPDATES * BATCH + count - 1) // count)])
    values = values[: UPDATES * BATCH]
    np.save(path, values.astype(np.int32))
    return values


def batch_images(frames, indexes, step):
    picked = frames[indexes].cuda(non_blocking=True)
    return [augment_many(picked[:, 0], step, view) if view < 2 else augment_many(picked[:, 1], step, 2) for view in range(3)]


def run(arm: str, steps: int, device: str) -> None:
    torch.manual_seed(0)
    torch.cuda.set_device(int(device))
    frames, eligible = load_pairs()
    sequence = order(len(frames))
    model = Encoder().cuda()
    initial = OUT / "init.pt"
    if initial.exists():
        model.load_state_dict(torch.load(initial, map_location="cpu", weights_only=True))
    else:
        torch.save(model.state_dict(), initial)
    summary = json.loads((OUT / "pair_summary.json").read_text())
    if summary["pass_rate"] < 0.5:
        raise SystemExit("scene-cut gate failed")
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate(1), momentum=0.9, weight_decay=1e-6)
    folder = OUT / arm
    folder.mkdir(parents=True, exist_ok=True)
    log = (folder / ("timing.jsonl" if steps < UPDATES else "train.jsonl")).open("w")
    started = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        optimizer.param_groups[0]["lr"] = learning_rate(step)
        optimizer.zero_grad(set_to_none=True)
        picked = sequence[(step - 1) * BATCH: step * BATCH]
        view_a, view_b, nxt = batch_images(frames, picked, step)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden_a, project_a = model(view_a)
            _, project_b = model(view_b)
            hidden_n, _ = model(nxt)
            base = nt_xent(project_a, project_b)
            smooth = temporal_l2(hidden_a, hidden_n, eligible[picked].cuda())
            loss = base + coefficient(step, arm) * smooth
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == steps or step % 50 == 0:
            log.write(json.dumps({
                "step": step,
                "seconds": round(time.perf_counter() - started, 3),
                "base": float(base.detach()),
                "smooth": float(smooth.detach()),
                "coefficient": coefficient(step, arm),
            }) + "\n")
            log.flush()
    elapsed = time.perf_counter() - started
    if steps == UPDATES:
        torch.save({"arm": arm, "step": steps, "seed": 0, "model": model.state_dict()}, folder / "checkpoint.pt")
    (folder / ("timing_summary.json" if steps < UPDATES else "summary.json")).write_text(json.dumps({
        "arm": arm, "steps": steps, "seconds": elapsed, "seconds_per_update": elapsed / steps,
        "projected_full_seconds": elapsed / steps * UPDATES,
    }, indent=2) + "\n")
    print(json.dumps({"arm": arm, "steps": steps, "seconds": elapsed, "per_update": elapsed / steps}), flush=True)


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3])
