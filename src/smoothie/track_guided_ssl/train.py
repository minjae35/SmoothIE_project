"""One optimizer step: accumulation, then a single EMA and center update."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from smoothie.track_guided_ssl.data import RUN, ClipSampler, checkpoint_path, head_selection, load_config, load_manifest
from smoothie.track_guided_ssl.masks import apply_masks, build_masks
from smoothie.track_guided_ssl.model import adamw_groups, build_pair
from smoothie.track_guided_ssl.objective import total_loss


def learning_rate(step: int, cfg: dict) -> float:
    warmup = cfg["warmup_updates"]
    total = cfg["max_updates"]
    base = cfg["learning_rate"]
    floor = cfg["min_learning_rate"]
    if step < warmup:
        return base * step / warmup
    progress = min(max((step - warmup) / (total - warmup), 0.0), 1.0)
    return floor + 0.5 * (base - floor) * (1 + math.cos(math.pi * progress))


def ema_momentum(step: int, cfg: dict) -> float:
    start = cfg["ema_start"]
    total = cfg["max_updates"]
    cosine = (math.cos(math.pi * min(step, total) / total) + 1) / 2
    return 1 - (1 - start) * cosine


@torch.no_grad()
def ema_update(teacher: torch.nn.Module, student: torch.nn.Module, momentum: float) -> None:
    for destination, source in zip(teacher.parameters(), student.parameters()):
        destination.mul_(momentum).add_(source, alpha=1 - momentum)


def _flatten_views(images: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
    # (B, V, T, C, H, W) -> (B, T, V, C, H, W) then flat, with T as the slow view axis.
    batch, views, time = images.shape[:3]
    ordered = images.permute(0, 2, 1, 3, 4, 5).contiguous()
    flat = ordered.reshape(batch * time * views, *images.shape[-3:])
    return flat, (batch, time, views)


def _run_encoder(model, images: torch.Tensor, tracks: bool, precision: str, chunk: int):
    outputs = []
    for start in range(0, images.shape[0], chunk):
        piece = images[start : start + chunk]
        context = torch.autocast("cuda", dtype=torch.bfloat16) if precision == "bf16" and piece.is_cuda else torch.autocast("cpu", enabled=False)
        with context:
            outputs.append(model(piece, tracks=tracks))
    if not tracks:
        logits = torch.cat([item[0].float() for item in outputs])
        return logits
    logits = torch.cat([item[0].float() for item in outputs])
    cls = torch.cat([item[1].float() for item in outputs])
    patches = torch.cat([item[2].float() for item in outputs])
    attn = torch.cat([item[3].float() for item in outputs])
    query = torch.cat([item[4].float() for item in outputs])
    key = torch.cat([item[5].float() for item in outputs])
    return logits, cls, patches, attn, query, key


def forward_loss(student, teacher, batch: dict, center: torch.Tensor, arm: str, heads: torch.Tensor, cfg: dict, precision: str):
    device = center.device
    global_views = batch["global"].to(device, non_blocking=True)
    local_views = batch["local"].to(device, non_blocking=True)
    flat, (batch_size, time, views) = _flatten_views(global_views)
    with torch.no_grad():
        logits, _, patches, attn, query, key = _run_encoder(teacher, flat, True, precision, cfg.get("teacher_chunk", 32))
        logits = logits.reshape(batch_size, time, views, -1)
        tokens = patches.shape[-2]
        attn = attn.reshape(batch_size, time, views, *attn.shape[1:])
        query = query.reshape(batch_size, time, views, *query.shape[1:])
        key = key.reshape(batch_size, time, views, *key.shape[1:])
        patches = patches.reshape(batch_size, time, views, tokens, -1)
        masks = []
        for view in range(views):
            masks.append(build_masks(attn[:, :, view], query[:, :, view], key[:, :, view], patches[:, :, view], heads, arm))
        # build_masks returns (B, T, K, H, W). Stack views -> (B, T, V, K, H, W).
        mask = torch.stack(masks, dim=2)
        ordered = global_views.permute(0, 2, 1, 3, 4, 5)
        masked = apply_masks(ordered, mask)
    region_in = masked.reshape(-1, *masked.shape[-3:])
    region_logits = _run_encoder(student, region_in, False, precision, cfg.get("student_chunk", 16))
    region_logits = region_logits.reshape(batch_size, time, views, cfg["regions"], -1)
    local_ordered = local_views.permute(0, 2, 1, 3, 4, 5).contiguous()
    local_logits = _run_encoder(student, local_ordered.reshape(-1, *local_ordered.shape[-3:]), False, precision, cfg.get("student_chunk", 16))
    local_logits = local_logits.reshape(batch_size, time, cfg["local_crops"], -1)
    loss, region, local = total_loss(
        logits, region_logits, local_logits, center, arm,
        cfg["teacher_temperature"], cfg["student_temperature"],
    )
    return loss, region, local, logits, mask


def one_update(student, teacher, optimizer, center, microbatches, arm, heads, step, cfg, precision="bf16"):
    student.train()
    teacher.eval()
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(step, cfg)
    optimizer.zero_grad(set_to_none=True)
    total_logits = torch.zeros_like(center)
    counted = 0
    losses = []
    accum = len(microbatches)
    for batch in microbatches:
        loss, region, local, logits, _ = forward_loss(student, teacher, batch, center, arm, heads, cfg, precision)
        (loss / accum).backward()
        total_logits = total_logits + logits.detach().sum(dim=(0, 1, 2))
        counted += logits.shape[0] * logits.shape[1] * logits.shape[2]
        losses.append((float(loss.detach()), float(region.detach()), float(local.detach())))
    torch.nn.utils.clip_grad_norm_(student.parameters(), cfg["grad_clip"])
    optimizer.step()
    momentum = ema_momentum(step, cfg)
    ema_update(teacher, student, momentum)
    mean_logits = total_logits / counted
    center = cfg["center_momentum"] * center + (1 - cfg["center_momentum"]) * mean_logits
    return center, losses, momentum


def save_checkpoint(path: Path, student, teacher, optimizer, center, step, sampler=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "student": student.state_dict(),
        "teacher": teacher.state_dict(),
        "optimizer": optimizer.state_dict(),
        "center": center.detach().cpu(),
        "step": step,
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "sampler": None if sampler is None else sampler.state(),
    }
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path: Path, student, teacher, optimizer, sampler=None, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    student.load_state_dict(payload["student"])
    teacher.load_state_dict(payload["teacher"])
    optimizer.load_state_dict(payload["optimizer"])
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)
    torch.set_rng_state(payload["cpu_rng"])
    if payload["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["cuda_rng"])
    if sampler is not None and payload["sampler"] is not None:
        sampler.load_state(payload["sampler"])
    return payload["center"].to(device), int(payload["step"])


def make_optimizer(student, cfg):
    return torch.optim.AdamW(adamw_groups(student, cfg["weight_decay"]), lr=0.0, betas=(0.9, 0.999), eps=1e-8)


def run_updates(student, teacher, optimizer, center, batches, arm, heads, start, count, cfg, precision, log_path: Path | None = None, on_step=None):
    """batches is a callable returning the next list of microbatches."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    times = []
    step = start
    for _ in range(count):
        began = time.perf_counter()
        micro = batches()
        center, losses, momentum = one_update(student, teacher, optimizer, center, micro, arm, heads, step, cfg, precision)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - began
        times.append(elapsed)
        row = {
            "step": step,
            "loss": sum(item[0] for item in losses) / len(losses),
            "region": sum(item[1] for item in losses) / len(losses),
            "local": sum(item[2] for item in losses) / len(losses),
            "lr": learning_rate(step, cfg),
            "ema": momentum,
            "seconds": elapsed,
            "peak_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
        }
        if log_path is not None:
            with open(log_path, "a") as handle:
                handle.write(json.dumps(row) + "\n")
        step += 1
        if on_step is not None and step % 100 == 0:
            on_step(step, center)
    return center, step, times


def arm_directory(arm: str, seed: int) -> Path:
    return RUN / "runs" / f"seed{seed}" / arm


def init_center(seed: int = 17) -> torch.Tensor:
    from smoothie.track_guided_ssl.data import limit_threads
    limit_threads()
    cfg = load_config()
    destination = RUN / "runs" / f"seed{seed}" / "center_init.pt"
    if destination.is_file():
        return torch.load(destination, map_location="cpu", weights_only=False)["center"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, teacher = build_pair(str(checkpoint_path()), 0.0)
    teacher.to(device).eval()
    manifest = load_manifest()
    sampler = ClipSampler(manifest["clips"], seed, role="train")
    ids = []
    total = torch.zeros(65536)
    vectors = 0
    count = cfg["center_init_clips"]
    while len(ids) < count:
        batch = sampler.batch(1, cfg)
        ids.append({"video_id": batch["clips"][0]["video_id"], "pts": batch["clips"][0]["pts"]})
        images = batch["global"].to(device)
        flat, _ = _flatten_views(images)
        with torch.no_grad():
            logits = _run_encoder(teacher, flat, False, "fp32", cfg.get("teacher_chunk", 32))
        total += logits.float().sum(dim=0).cpu()
        vectors += int(logits.shape[0])
    center = total / vectors
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"center": center, "clips": ids, "logit_vectors": vectors, "gradient_step": False}, destination)
    return center


def train_arm(arm: str, updates: int, seed: int, precision: str = "bf16") -> None:
    from smoothie.track_guided_ssl.data import limit_threads
    limit_threads()
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    directory = arm_directory(arm, seed)
    directory.mkdir(parents=True, exist_ok=True)
    student, teacher = build_pair(str(checkpoint_path()), cfg["drop_path"])
    student.to(device)
    teacher.to(device)
    optimizer = make_optimizer(student, cfg)
    manifest = load_manifest()
    sampler = ClipSampler(manifest["clips"], seed, role="train")
    heads = torch.tensor(head_selection(seed, cfg["regions"]), device=device)
    center_file = RUN / "runs" / f"seed{seed}" / "center_init.pt"
    center = torch.load(center_file, map_location=device, weights_only=False)["center"].to(device)
    last = directory / "last.pt"
    start = 0
    if last.is_file():
        center, start = load_checkpoint(last, student, teacher, optimizer, sampler, device=device)
        center = center.to(device)
    log_path = directory / "train.jsonl"
    remaining = updates - start
    if remaining <= 0:
        print(json.dumps({"arm": arm, "step": start, "status": "already_complete"}))
        return

    def next_micro():
        return [sampler.batch(cfg["microbatch_clips"], cfg) for _ in range(cfg["accumulation_steps"])]

    def checkpoint(step, current_center):
        save_checkpoint(directory / "last.pt", student, teacher, optimizer, current_center, step, sampler)
        save_checkpoint(directory / f"step{step}.pt", student, teacher, optimizer, current_center, step, sampler)

    center, step, times = run_updates(
        student, teacher, optimizer, center, next_micro, arm, heads, start, remaining, cfg, precision, log_path, checkpoint,
    )
    save_checkpoint(directory / "last.pt", student, teacher, optimizer, center, step, sampler)
    save_checkpoint(directory / f"step{step}.pt", student, teacher, optimizer, center, step, sampler)
    ordered = sorted(times)
    summary = {
        "arm": arm,
        "seed": seed,
        "completed_step": step,
        "updates_this_run": remaining,
        "seconds_median": ordered[len(ordered) // 2],
        "seconds_p90": ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))],
        "seconds_total": sum(times),
        "peak_gib": (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0,
    }
    (directory / "timing.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--precision", default="bf16")
    args = parser.parse_args()
    train_arm(args.arm, args.updates, args.seed, args.precision)


if __name__ == "__main__":
    main()
