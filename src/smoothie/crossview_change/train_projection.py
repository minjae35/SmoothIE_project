"""Train the shared linear map from cached features. The 20k schedule is fixed."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from smoothie.crossview_change.features.bank import SequenceCache
from smoothie.crossview_change.io_utils import read_json, write_json
from smoothie.crossview_change.models.linear_representation import identity_weight
from smoothie.crossview_change.objectives.relational import batch_layout, loss_from_cached, upper_group_masks
from smoothie.crossview_change.paths import DECISION_DIR, MANIFEST, PILOT_DIR, TARGET_DIR
from smoothie.crossview_change.spec import LAGS, TRAIN_CAMERAS, load_config


def learning_rate(step: int, total: int = 20000, warmup: int = 1000, max_lr: float = 1e-4, min_lr: float = 1e-5) -> float:
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = min(max((step - warmup) / (total - warmup), 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine


def quartet_frames(slot: dict) -> list[int]:
    anchor, sign = int(slot["t"]), int(slot["sign"])
    return [anchor + sign * lag for lag in (0, *LAGS)]


def build_batches(sequences: list[dict], seed: int, steps: int) -> dict:
    generator = np.random.default_rng(seed)
    usable = [item for item in sequences if item["excluded"] is None and item["role"] in {"fit", "calibration"}]
    sequence_index = np.empty((steps, 8), dtype=np.int32)
    quartet_index = np.empty((steps, 8), dtype=np.int32)
    camera_a = np.empty((steps, 8), dtype=np.int32)
    camera_b = np.empty((steps, 8), dtype=np.int32)
    shifts = np.empty((steps, 64), dtype=np.int32)
    lookup = np.arange(len(usable))
    for step in range(steps):
        chosen = generator.choice(lookup, size=8, replace=False)
        sequence_index[step] = chosen
        for column, sequence_id in enumerate(chosen):
            sampled = usable[int(sequence_id)]["sampled"]
            quartet_index[step, column] = int(generator.integers(0, len(sampled)))
            cameras = generator.choice(np.asarray(TRAIN_CAMERAS), size=2, replace=False)
            camera_a[step, column] = int(cameras[0])
            camera_b[step, column] = int(cameras[1])
        shifts[step] = generator.integers(0, 5, size=64)
    return {
        "sequence_index": sequence_index,
        "quartet_index": quartet_index,
        "camera_a": camera_a,
        "camera_b": camera_b,
        "shifts": shifts,
        "relatives": np.asarray([item["relative"] for item in usable]),
    }


def load_kernel(arm: str) -> tuple[dict, float]:
    meta = read_json(TARGET_DIR / "kernel_meta.json")
    stored = np.load(TARGET_DIR / "shared_kernel.npz")
    prefix = "h_" if arm == "crossview_change" else "h_level_"
    tables = {}
    for index, key in enumerate(meta["keys"]):
        frames = stored[f"frames_{index}"]
        values = stored[f"h_{index}"] if arm == "crossview_change" else stored[f"h_level_{index}"]
        tables[str(key)] = {int(frame): values[row] for row, frame in enumerate(frames)}
    if arm == "single_view":
        return tables, 0.0
    return tables, float(meta["alpha"])


def _materialize(step, batches, caches, kernel):
    relatives = batches["relatives"]
    manifest_slots = batches["slots"]
    cls_rows, patch_rows, teacher_rows = [], [], []
    shared = []
    image_index = 0
    for column in range(8):
        relative = str(relatives[int(batches["sequence_index"][step, column])])
        slot = manifest_slots[relative][int(batches["quartet_index"][step, column])]
        frames = quartet_frames(slot)
        cameras = [int(batches["camera_a"][step, column]), int(batches["camera_b"][step, column])]
        cache = caches[relative]
        for time_index, frame in enumerate(frames):
            shared.append(kernel[relative][frame])
            for camera in cameras:
                shift = int(batches["shifts"][step, image_index])
                image_index += 1
                cls, patch = cache.shift(camera, frame, shift)
                cls_rows.append(cls)
                patch_rows.append(patch)
                teacher_rows.append(cache.q(camera, frame))
    if len(cls_rows) != 64 or len(shared) != 32:
        raise RuntimeError(f"batch layout broke: images={len(cls_rows)} states={len(shared)}")
    return (
        np.stack(cls_rows),
        np.stack(patch_rows),
        np.stack(teacher_rows),
        np.stack(shared),
    )


def save_checkpoint(path: Path, weight, optimizer, step: int, seconds: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"weight": weight.detach().cpu(), "optimizer": optimizer.state_dict(), "step": step, "seconds": seconds},
        path,
    )


def train(arm: str, seed: int, steps: int, device: torch.device, output: Path) -> None:
    manifest = read_json(MANIFEST)
    batch_path = output / "batch_manifest.npz"
    usable = [item for item in manifest["sequences"] if item["excluded"] is None and item["role"] in {"fit", "calibration"}]
    if batch_path.is_file():
        stored = np.load(batch_path, allow_pickle=True)
        batches = {key: stored[key] for key in stored.files}
    else:
        batches = build_batches(manifest["sequences"], seed, 20000)
        batches["slots"] = {item["relative"]: item["sampled"] for item in usable}
        np.savez(batch_path, **{key: value for key, value in batches.items() if key != "slots"})
        write_json(output / "slots.json", batches["slots"])
    if "slots" not in batches:
        batches["slots"] = read_json(output / "slots.json")
    kernel, alpha = load_kernel(arm)
    relatives = [str(item) for item in batches["relatives"]]
    caches = {relative: SequenceCache(relative) for relative in relatives}
    layout = batch_layout()
    masks = [torch.as_tensor(mask, device=device) for mask in upper_group_masks(layout)]
    state_index = torch.as_tensor(layout["state"], device=device, dtype=torch.long)
    weight = identity_weight(768, device=device)
    optimizer = torch.optim.AdamW([weight], lr=1e-4, betas=(0.9, 0.999), weight_decay=0.0)
    start = 0
    elapsed = 0.0
    resume = output / "final.pt"
    if resume.is_file():
        checkpoint = torch.load(resume, map_location=device, weights_only=False)
        if int(checkpoint["step"]) >= steps:
            print(f"already complete at step {checkpoint['step']}")
            return
        weight.data.copy_(checkpoint["weight"].to(device))
        optimizer.load_state_dict(checkpoint["optimizer"])
        start = int(checkpoint["step"])
        elapsed = float(checkpoint.get("seconds", 0.0))
    log_path = output / "metrics.jsonl"
    step_times = []
    limit = steps
    config = load_config()
    for step in range(start, int(config["full_steps"])):
        if step >= limit:
            break
        rate = learning_rate(step)
        for group in optimizer.param_groups:
            group["lr"] = rate
        began = time.perf_counter()
        cls, patch, teacher, shared = _materialize(step, batches, caches, kernel)
        cls_t = torch.as_tensor(cls, device=device)
        patch_t = torch.as_tensor(patch, device=device)
        teacher_t = torch.as_tensor(teacher, device=device)
        shared_t = torch.as_tensor(shared, device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_from_cached(cls_t, patch_t, weight, teacher_t, shared_t, state_index, alpha, masks)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(weight, 1.0)
        optimizer.step()
        duration = time.perf_counter() - began
        elapsed += duration
        step_times.append(duration)
        if step % 50 == 0 or step + 1 == steps:
            with log_path.open("a") as handle:
                handle.write(
                    f'{{"step": {step + 1}, "loss": {float(loss):.6f}, "lr": {rate:.8f}, '
                    f'"grad_norm": {float(grad_norm):.4f}, "seconds": {elapsed:.3f}}}\n'
                )
        if (step + 1) % 500 == 0 or step + 1 == steps:
            save_checkpoint(output / "final.pt", weight, optimizer, step + 1, elapsed)
            if step + 1 in {2000, 5000, 10000, 20000}:
                save_checkpoint(output / f"step_{step + 1}.pt", weight, optimizer, step + 1, elapsed)
        if step + 1 == 300:
            measured = np.asarray(step_times[100:300], dtype=np.float64)
            own = float(np.percentile(measured, 95))
            write_json(output / "throughput.json", {"p95_step_seconds": own, "median_step_seconds": float(np.median(measured))})
            deadline = time.perf_counter() + 15
            while time.perf_counter() < deadline and len(list(PILOT_DIR.glob("*/seed17/throughput.json"))) < 2:
                time.sleep(0.5)
            observed = [own]
            for path in PILOT_DIR.glob("*/seed17/throughput.json"):
                observed.append(float(read_json(path)["p95_step_seconds"]))
            slowest = max(observed)
            predicted = 2 * int(config["pilot_steps"]) * slowest + 300.0
            prefix = int(config["pilot_steps"])
            if predicted > float(config["pilot_training_wall_seconds"]):
                prefix = min(prefix, 250 * int(np.floor(3000.0 / (2 * slowest * 250))))
            record = {"p95_step_seconds": slowest, "predicted_wall_seconds": predicted, "prefix": prefix}
            write_json(output / "throughput.json", record)
            if prefix < int(config["pilot_min_steps"]):
                write_json(DECISION_DIR / "pilot.json", {"stage": "pilot", "status": "timing_blocked", **record})
                raise SystemExit("timing_blocked")
            limit = min(limit, prefix)
    save_checkpoint(output / "final.pt", weight, optimizer, limit, elapsed)
    print(f"{arm} seed {seed} steps {limit} seconds {elapsed:.1f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=["single_view", "level_mcca", "crossview_change"])
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    output = PILOT_DIR / args.arm / f"seed{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    train(args.arm, args.seed, args.steps, torch.device(f"cuda:{args.gpu}"), output)


if __name__ == "__main__":
    main()
