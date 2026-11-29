"""SmoothIE fine-tuning loop.

`--stage train` is the full eligible-train run and is not invoked by the smoke
test. Check, probe, and smoke stay on train JPEGs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smoothie.data.pairs import load_catalog, restrict_catalog  # noqa: E402
from smoothie.data.train_pairs import PairBatch, plan_epoch  # noqa: E402
from smoothie.models.frozen import normalization_for  # noqa: E402
from smoothie.models.smoothie import SmoothIE  # noqa: E402
from smoothie.models.vicreg import gather_embeddings, temporal_vicreg  # noqa: E402
from smoothie.storage import ensure_free_bytes, epoch_weight_epochs  # noqa: E402

CATALOG = ROOT / "outputs" / "smoothie_train" / "pair_catalog.json"
CONFIG = ROOT / "configs" / "smoothie_train.yaml"
OUT = ROOT / "outputs" / "smoothie_train"


def read_config() -> dict:
    with CONFIG.open() as handle:
        return yaml.safe_load(handle)


def write_config(config: dict) -> None:
    with CONFIG.open("w") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def catalog() -> dict:
    if CATALOG.exists() and not json.loads(CATALOG.read_text()).get("views_filtered"):
        restrict_catalog(CATALOG)
    return load_catalog(CATALOG)


def setup(distributed: bool) -> tuple[int, int, torch.device]:
    if distributed:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        return rank, dist.get_world_size(), torch.device(f"cuda:{local}")
    return 0, 1, torch.device("cuda:0")


def normalize(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    stats = normalization_for("dinov2_vitb14")
    mean = torch.tensor(stats["mean"], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(stats["std"], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    return (images.to(device, non_blocking=True) - mean) / std


def parameter_report(model: SmoothIE) -> dict:
    frozen = []
    trainable = []
    raw = model.module if isinstance(model, DDP) else model
    for name, parameter in raw.named_parameters():
        bucket = trainable if parameter.requires_grad else frozen
        bucket.append(name)
    return {
        "frozen": len(frozen),
        "trainable": len(trainable),
        "frozen_blocks": [name for name in frozen if name.startswith("backbone.blocks.")],
        "trainable_names": trainable,
    }


def assert_freeze(model: SmoothIE) -> dict:
    report = parameter_report(model)
    raw = model.module if isinstance(model, DDP) else model
    for index, block in enumerate(raw.backbone.blocks):
        grads = [parameter.requires_grad for parameter in block.parameters()]
        if index < 10 and any(grads):
            raise RuntimeError(f"block {index} is trainable")
        if index >= 10 and not all(grads):
            raise RuntimeError(f"block {index} is frozen")
    if any(parameter.requires_grad for parameter in raw.backbone.patch_embed.parameters()):
        raise RuntimeError("patch embedding is trainable")
    if raw.backbone.cls_token.requires_grad or raw.backbone.pos_embed.requires_grad:
        raise RuntimeError("token embeddings are trainable")
    if not all(parameter.requires_grad for parameter in raw.backbone.norm.parameters()):
        raise RuntimeError("final LayerNorm is frozen")
    if not all(parameter.requires_grad for parameter in raw.projector.parameters()):
        raise RuntimeError("projector is frozen")
    return report


def build_optimizer(model: SmoothIE, config: dict) -> torch.optim.Optimizer:
    raw = model.module if isinstance(model, DDP) else model
    return torch.optim.AdamW(
        raw.trainable_parameter_groups(config["encoder_lr"], config["projector_lr"], config["weight_decay"])
    )


def build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, floor: float) -> torch.optim.lr_scheduler.LRScheduler:
    def factor(index: int) -> float:
        progress = min(index, total_steps) / max(total_steps, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return floor + (1.0 - floor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def step_pair(model, left, right, device) -> dict:
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        _cls_left, z_left = model(normalize(left, device))
        _cls_right, z_right = model(normalize(right, device))
    return temporal_vicreg(gather_embeddings(z_left.float()), gather_embeddings(z_right.float()))


def capture_rng() -> dict:
    return {
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(),
    }


def restore_rng(state: dict) -> None:
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu() if torch.is_tensor(state["torch"]) else state["torch"])
    cuda_state = state["cuda"].cpu() if torch.is_tensor(state["cuda"]) else state["cuda"]
    torch.cuda.set_rng_state(cuda_state)


def plan_digest(draws: list[dict]) -> str:
    lines = [
        (
            f"{draw['spin_id']}:{draw['azimuths'][0]}:{draw['azimuths'][1]}:{draw['kind']}:"
            f"{draw['jitter']['brightness']:.8f}:{draw['jitter']['contrast']:.8f}:"
            f"{draw['jitter']['saturation']:.8f}:{draw['jitter']['hue']:.8f}"
        )
        for draw in draws
    ]
    return hashlib.sha1("\n".join(lines).encode()).hexdigest()


def save_checkpoint(
    path: Path,
    model,
    optimizer,
    scheduler,
    epoch: int,
    step: int,
    config: dict,
    run: str,
    next_plan: str,
) -> None:
    """Rank 0 writes the file. Every rank must call this so both RNG states are stored."""
    local_rng = capture_rng()
    if dist.is_initialized():
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, local_rng)
        rank = dist.get_rank()
    else:
        gathered = [local_rng]
        rank = 0
    if rank != 0:
        return
    raw = model.module if isinstance(model, DDP) else model
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "run": run,
            "epoch": epoch,
            "step": step,
            "model": raw.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "config": config,
            "rng_by_rank": gathered,
            "world_size": len(gathered),
            "sampler": {
                "seed": config["seed"],
                "completed_epoch": epoch,
                "next_epoch": epoch + 1,
                "global_batch": config["global_batch"],
                "near_probability": config["near_probability"],
                "next_plan": next_plan,
            },
        },
        path,
    )


def load_checkpoint(path: Path, model, optimizer, scheduler, device: torch.device, expected_run: str) -> tuple[int, int, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("run") != expected_run:
        raise RuntimeError(f"{path.name} belongs to {payload.get('run')}, not {expected_run}")
    smoke = (path.resolve().parent.name == "smoke")
    if expected_run == "train" and smoke:
        raise RuntimeError("refusing to resume training from the smoke checkpoint")
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    if int(payload["world_size"]) != world:
        raise RuntimeError(f"checkpoint has {payload['world_size']} ranks and this run has {world}")
    sampler = payload["sampler"]
    saved = payload["config"]
    if int(sampler["seed"]) != int(saved["seed"]) or int(sampler["global_batch"]) != int(saved["global_batch"]):
        raise RuntimeError("checkpoint sampler does not match its own config")
    if expected_run == "train":
        current = read_config()
        for key in ("seed", "global_batch", "near_probability", "epochs", "encoder_lr", "projector_lr"):
            if current[key] != saved[key]:
                raise RuntimeError(f"training config {key} changed after the checkpoint was written")
    raw = model.module if isinstance(model, DDP) else model
    raw.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
        for group, lr in zip(optimizer.param_groups, scheduler.get_last_lr()):
            group["lr"] = float(lr)
    restore_rng(payload["rng_by_rank"][rank])
    return int(payload["epoch"]), int(payload["step"]), payload


def make_loader(draws: list[dict], local_batch: int, workers: int) -> DataLoader:
    return DataLoader(PairBatch(draws), batch_size=local_batch, shuffle=False, num_workers=workers, pin_memory=True)


def verify_gather(device: torch.device) -> None:
    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.manual_seed(0)
    layer = nn.Linear(4, 4, bias=False).to(device)
    dist.broadcast(layer.weight.data, src=0)
    generator = torch.Generator(device=device)
    generator.manual_seed(100 + rank)
    local = torch.randn(4, 4, device=device, generator=generator)
    pieces = [torch.empty_like(local) for _ in range(world)]
    dist.all_gather(pieces, local)
    reference = nn.Linear(4, 4, bias=False).to(device)
    reference.weight.data.copy_(layer.weight.data)
    reference(torch.cat(pieces, dim=0)).pow(2).mean().backward()
    wrapped = DDP(layer, device_ids=[device.index])
    loss = gather_embeddings(wrapped(local)).pow(2).mean()
    loss.backward()
    if not torch.allclose(wrapped.module.weight.grad, reference.weight.grad, rtol=1e-4, atol=1e-4):
        raise RuntimeError("gathered VICReg gradient does not match the full-batch gradient")
    if rank == 0:
        print("gather gradient matches the single-process batch", flush=True)


def run_check(device: torch.device) -> None:
    config = read_config()
    model = SmoothIE().to(device)
    report = assert_freeze(model)
    payload = catalog()
    plan = plan_epoch(payload["spins"][:8], 0, config["seed"], 2, config["near_probability"], config["jitter"])
    loader = make_loader(plan["draws"], 2, 0)
    batch = next(iter(loader))
    optimizer = build_optimizer(model, config)
    optimizer.zero_grad(set_to_none=True)
    parts = step_pair(model, batch["left"], batch["right"], device)
    parts["loss"].backward()
    raw = model
    frozen_grad = [name for name, parameter in raw.named_parameters() if not parameter.requires_grad and parameter.grad is not None]
    if frozen_grad:
        raise RuntimeError(f"frozen parameter received a gradient: {frozen_grad[:3]}")
    block = next(raw.backbone.blocks[10].parameters())
    projector = raw.projector[0].weight
    if block.grad is None or projector.grad is None:
        raise RuntimeError("trainable parameter is missing a gradient")
    if not torch.isfinite(block.grad).all() or not torch.isfinite(projector.grad).all():
        raise RuntimeError("trainable gradient is not finite")
    if float(block.grad.abs().sum()) == 0 or float(projector.grad.abs().sum()) == 0:
        raise RuntimeError("trainable gradient is zero")
    print(
        json.dumps(
            {
                "frozen_parameters": report["frozen"],
                "trainable_parameters": report["trainable"],
                "loss": float(parts["loss"].detach()),
                "invariance": float(parts["invariance"]),
                "variance": float(parts["variance"]),
                "covariance": float(parts["covariance"]),
                "near_fraction": plan["near_fraction"],
            }
        ),
        flush=True,
    )


def run_probe() -> None:
    device = torch.device("cuda:0")
    config = read_config()
    payload = catalog()
    model = SmoothIE().to(device)
    model.train()
    optimizer = build_optimizer(model, config)
    rows = []
    chosen = None
    for local in (8, 16, 24, 32, 48, 64):
        plan = plan_epoch(payload["spins"], 0, config["seed"], local, config["near_probability"], config["jitter"])
        loader = make_loader(plan["draws"][: local * 2], local, 0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            start = time.perf_counter()
            steps = 0
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                parts = step_pair(model, batch["left"], batch["right"], device)
                parts["loss"].backward()
                optimizer.step()
                steps += 1
                if steps == 2:
                    break
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated() / (1024**2)
            row = {
                "local_batch": local,
                "global_batch_on_two_gpus": local * 2,
                "peak_mib": peak,
                "seconds_per_step": elapsed / steps,
                "pairs_per_second": local / (elapsed / steps),
                "oom": False,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
            if peak < 22 * 1024:
                chosen = local
            else:
                break
        except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
            if "out of memory" not in str(error).lower():
                raise
            rows.append({"local_batch": local, "oom": True})
            print(json.dumps(rows[-1]), flush=True)
            torch.cuda.empty_cache()
            break
    if chosen is None:
        raise RuntimeError("no probed batch fits under 22 GiB")
    config["global_batch"] = chosen * 2
    config["probe"] = rows
    write_config(config)
    (OUT / "batch_probe.json").write_text(json.dumps({"chosen_local_batch": chosen, "global_batch": chosen * 2, "rows": rows}, indent=2) + "\n")
    print(f"global batch {chosen * 2}", flush=True)


def run_smoke() -> None:
    rank, world, device = setup(True)
    verify_gather(device)
    config = read_config()
    config = {**config, "encoder_lr": config["encoder_lr"], "global_batch": 4}
    payload = catalog()
    model = SmoothIE().to(device)
    assert_freeze(model)
    model = DDP(model, device_ids=[device.index])
    plan = plan_epoch(payload["spins"][:16], 0, config["seed"], 4, config["near_probability"], config["jitter"])
    local = plan["draws"][rank::world]
    loader = make_loader(local, 2, 0)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, 4, config["schedule_floor"])
    losses = []
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        parts = step_pair(model, batch["left"], batch["right"], device)
        if not math.isfinite(float(parts["loss"].detach())):
            raise RuntimeError("smoke loss is not finite")
        parts["loss"].backward()
        optimizer.step()
        scheduler.step()
        losses.append(float(parts["loss"]))
    destination = OUT / "smoke" / "last.pt"
    save_checkpoint(destination, model, optimizer, scheduler, 0, len(losses), config, "smoke", "")
    dist.barrier()
    load_checkpoint(destination, model, optimizer, scheduler, device, "smoke")
    batch = next(iter(loader))
    optimizer.zero_grad(set_to_none=True)
    resumed = step_pair(model, batch["left"], batch["right"], device)
    resumed["loss"].backward()
    if not math.isfinite(float(resumed["loss"].detach())):
        raise RuntimeError("resumed smoke loss is not finite")
    if rank == 0:
        kinds = [draw["kind"] for draw in plan["draws"]]
        summary = {
            "steps": len(losses),
            "losses": losses,
            "resumed_loss": float(resumed["loss"]),
            "near": kinds.count("near"),
            "moderate": kinds.count("mid"),
            "checkpoint": str(destination),
        }
        (OUT / "smoke" / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
    dist.barrier()
    dist.destroy_process_group()


def progress_postfix(step: int, parts: dict, optimizer, rate: float, mem_mib: float) -> dict:
    return {
        "step": step,
        "loss": f"{float(parts['loss'].detach()):.4f}",
        "inv": f"{float(parts['invariance']):.4f}",
        "var": f"{float(parts['variance']):.4f}",
        "cov": f"{float(parts['covariance']):.4f}",
        "lr": f"{optimizer.param_groups[0]['lr']:.3e}",
        "pair_s": f"{rate:.1f}",
        "mem": f"{mem_mib:.0f}MiB",
    }


def gpu_memory(device: torch.device) -> list[list[float]]:
    sample = torch.tensor(
        [torch.cuda.memory_allocated(device) / 1024**2, torch.cuda.max_memory_allocated(device) / 1024**2],
        device=device,
    )
    if not dist.is_initialized():
        return [sample.tolist()]
    gathered = [torch.zeros_like(sample) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, sample)
    return [row.tolist() for row in gathered]


def next_plan_digest(spins: list[dict], epoch: int, config: dict) -> str:
    if epoch + 1 >= int(config["epochs"]):
        return ""
    plan = plan_epoch(spins, epoch + 1, config["seed"], config["global_batch"], config["near_probability"], config["jitter"])
    return plan_digest(plan["draws"])


def confirm_same_plan(draws: list[dict]) -> None:
    if not dist.is_initialized():
        return
    digest = plan_digest(draws)
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, digest)
    if any(item != digest for item in gathered):
        raise RuntimeError("the two GPUs built different pair plans")


def train() -> None:
    rank, world, device = setup(True)
    ensure_free_bytes(2_000_000_000, "SmoothIE training")
    config = read_config()
    torch.manual_seed(int(config["seed"]))
    torch.cuda.manual_seed_all(int(config["seed"]))
    np.random.seed(int(config["seed"]))
    if not config.get("global_batch"):
        raise RuntimeError("global batch is not set; run the probe first")
    if world != 2:
        raise RuntimeError("this training run expects both GPUs")
    if (OUT / "smoke" / "last.pt").resolve() == (OUT / "last.pt").resolve():
        raise RuntimeError("smoke and training checkpoints resolve to the same file")
    payload = catalog()
    model = SmoothIE().to(device)
    assert_freeze(model)
    model = DDP(model, device_ids=[device.index])
    optimizer = build_optimizer(model, config)
    spins = payload["spins"]
    steps_per_epoch = len([row for row in spins if row["near"] or row["mid"]]) // config["global_batch"]
    total_steps = steps_per_epoch * config["epochs"]
    scheduler = build_scheduler(optimizer, total_steps, config["schedule_floor"])
    start_epoch = 0
    step = 0
    last = OUT / "last.pt"
    if last.exists():
        start_epoch, step, saved = load_checkpoint(last, model, optimizer, scheduler, device, "train")
        start_epoch += 1
        if start_epoch < config["epochs"] and saved["sampler"]["next_plan"]:
            upcoming = plan_epoch(spins, start_epoch, config["seed"], config["global_batch"], config["near_probability"], config["jitter"])
            if plan_digest(upcoming["draws"]) != saved["sampler"]["next_plan"]:
                raise RuntimeError("resumed sampler plan does not match the checkpoint")
    log_path = OUT / "train.log"
    log = log_path.open("a") if rank == 0 else None
    if rank == 0:
        print(f"log {log_path}", flush=True)
        print("checkpoint outputs/smoothie_train/last.pt ; smoke stays in outputs/smoothie_train/smoke/", flush=True)
    for epoch in range(start_epoch, config["epochs"]):
        plan = plan_epoch(spins, epoch, config["seed"], config["global_batch"], config["near_probability"], config["jitter"])
        confirm_same_plan(plan["draws"])
        local_batch = config["global_batch"] // world
        loader = make_loader(plan["draws"][rank::world], local_batch, 4)
        progress = tqdm(
            loader,
            disable=rank != 0,
            desc=f"epoch {epoch + 1}/{config['epochs']}",
            mininterval=0.5,
            dynamic_ncols=True,
        )
        torch.cuda.reset_peak_memory_stats()
        totals = {"loss": [], "invariance": [], "variance": [], "covariance": []}
        # The batch is already waiting when the loop body starts, and CUDA
        # kernels return before the GPU finishes. Time the loader wait on the
        # host clock and the compute with a CUDA event, then synchronize.
        epoch_start = time.perf_counter()
        wait_start = epoch_start
        data_times = []
        gpu_times = []
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        for batch in progress:
            data_s = time.perf_counter() - wait_start
            start_event.record()
            optimizer.zero_grad(set_to_none=True)
            parts = step_pair(model, batch["left"], batch["right"], device)
            parts["loss"].backward()
            optimizer.step()
            scheduler.step()
            end_event.record()
            torch.cuda.synchronize()
            gpu_s = start_event.elapsed_time(end_event) / 1000.0
            step += 1
            data_times.append(data_s)
            gpu_times.append(gpu_s)
            for key in totals:
                totals[key].append(float(parts[key].detach() if torch.is_tensor(parts[key]) else parts[key]))
            memory = gpu_memory(device)
            step_s = data_s + gpu_s
            rate = config["global_batch"] / max(step_s, 1e-6)
            mean_step = (sum(data_times) + sum(gpu_times)) / len(gpu_times)
            remaining = (total_steps - step) * mean_step
            if rank == 0:
                progress.set_postfix(progress_postfix(step, parts, optimizer, rate, memory[0][0]))
                record = {
                    "record": "step",
                    "epoch": epoch + 1,
                    "step": step,
                    "loss": totals["loss"][-1],
                    "invariance": totals["invariance"][-1],
                    "variance": totals["variance"][-1],
                    "covariance": totals["covariance"][-1],
                    "lr_encoder": optimizer.param_groups[0]["lr"],
                    "lr_projector": optimizer.param_groups[1]["lr"],
                    "data_seconds": data_s,
                    "gpu_seconds": gpu_s,
                    "seconds": step_s,
                    "pairs_per_second": rate,
                    "eta_seconds": remaining,
                    "gpu_allocated_mib": [row[0] for row in memory],
                    "gpu_peak_mib": [row[1] for row in memory],
                }
                log.write(json.dumps(record) + "\n")
                log.flush()
            wait_start = time.perf_counter()
        epoch_seconds = time.perf_counter() - epoch_start
        digest = next_plan_digest(spins, epoch, config)
        if dist.is_initialized():
            digests = [None] * world
            dist.all_gather_object(digests, digest)
            if any(item != digest for item in digests):
                raise RuntimeError("next epoch plan differs across GPUs")
        save_checkpoint(last, model, optimizer, scheduler, epoch, step, config, "train", digest)
        kept = epoch_weight_epochs(config["checkpoint_epochs"], bool(config.get("retain_intermediate_checkpoints", False)))
        if (epoch + 1) in kept:
            save_checkpoint(OUT / f"epoch_{epoch + 1:04d}.pt", model, optimizer, scheduler, epoch, step, config, "train", digest)
        if rank == 0:
            record = {
                "record": "epoch",
                "epoch": epoch + 1,
                "step": step,
                "loss": float(np.mean(totals["loss"])),
                "invariance": float(np.mean(totals["invariance"])),
                "variance": float(np.mean(totals["variance"])),
                "covariance": float(np.mean(totals["covariance"])),
                "near_fraction": plan["near_fraction"],
                "used_near": plan["used_near"],
                "used_mid": plan["used_mid"],
                "substituted": plan["substituted"],
                "dropped": plan["dropped"],
                "draws": len(plan["draws"]),
                "seconds": epoch_seconds,
                "data_seconds": float(sum(data_times)),
                "gpu_seconds": float(sum(gpu_times)),
                "pairs_per_second": len(plan["draws"]) / max(epoch_seconds, 1e-6),
                "lr_encoder": optimizer.param_groups[0]["lr"],
                "lr_projector": optimizer.param_groups[1]["lr"],
            }
            log.write(json.dumps(record) + "\n")
            log.flush()
        dist.barrier()
    if log is not None:
        log.close()
    dist.destroy_process_group()


def trainable_vector(model) -> torch.Tensor:
    raw = model.module if isinstance(model, DDP) else model
    return torch.cat([parameter.detach().float().cpu().reshape(-1) for parameter in raw.parameters() if parameter.requires_grad])


def run_epoch_steps(model, optimizer, scheduler, loader, device) -> list[float]:
    losses = []
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        parts = step_pair(model, batch["left"], batch["right"], device)
        parts["loss"].backward()
        optimizer.step()
        scheduler.step()
        losses.append(float(parts["loss"].detach()))
    return losses


def rng_probe(device: torch.device) -> dict:
    cpu_state = torch.get_rng_state().clone()
    cuda_state = torch.cuda.get_rng_state(device).clone()
    numpy_state = np.random.get_state()
    sample = {
        "torch": torch.randn(5).tolist(),
        "cuda": torch.randn(5, device=device).tolist(),
        "numpy": float(np.random.random()),
    }
    torch.set_rng_state(cpu_state)
    torch.cuda.set_rng_state(cuda_state, device)
    np.random.set_state(numpy_state)
    return sample


def run_resume_check() -> None:
    rank, world, device = setup(True)
    if world != 2:
        raise RuntimeError("resume check needs both GPUs")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    np.random.seed(0)
    config = read_config()
    config = {**config, "global_batch": 4, "epochs": 2}
    spins = catalog()["spins"][:16]
    out = OUT / "resume_check"
    destination = out / "last.pt"
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    model = SmoothIE().to(device)
    model = DDP(model, device_ids=[device.index])
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, 8, config["schedule_floor"])
    plans = [
        plan_epoch(spins, epoch, config["seed"], config["global_batch"], config["near_probability"], config["jitter"])
        for epoch in range(2)
    ]
    for plan in plans:
        confirm_same_plan(plan["draws"])
        left = {draw["spin_id"] for draw in plan["draws"][0::world]}
        right = {draw["spin_id"] for draw in plan["draws"][1::world]}
        if left & right:
            raise RuntimeError("the two GPUs were given the same spin")
    loaders = [make_loader(plan["draws"][rank::world], 2, 0) for plan in plans]
    run_epoch_steps(model, optimizer, scheduler, loaders[0], device)
    save_checkpoint(destination, model, optimizer, scheduler, 0, 4, config, "resume-check", plan_digest(plans[1]["draws"]))
    dist.barrier()
    probe = rng_probe(device)
    weights_epoch0 = trainable_vector(model)
    learning_rates = [group["lr"] for group in optimizer.param_groups]
    uninterrupted = run_epoch_steps(model, optimizer, scheduler, loaders[1], device)
    weights_epoch1 = trainable_vector(model)
    if torch.allclose(weights_epoch0, weights_epoch1):
        raise RuntimeError("epoch 1 did not update the trainable weights")
    load_checkpoint(destination, model, optimizer, scheduler, device, "resume-check")
    if not torch.allclose(trainable_vector(model), weights_epoch0, rtol=0, atol=0):
        raise RuntimeError("reload did not restore the epoch-0 weights")
    restored_rates = [group["lr"] for group in optimizer.param_groups]
    if any(not math.isclose(left, right, rel_tol=0, abs_tol=1e-12) for left, right in zip(restored_rates, learning_rates)):
        raise RuntimeError("reload did not restore the learning rates")
    repeated = rng_probe(device)
    if repeated != probe:
        raise RuntimeError(f"rank {rank} RNG did not resume")
    stray_loader = make_loader(plans[1]["draws"][rank::world], 2, 0)
    run_epoch_steps(model, optimizer, scheduler, [next(iter(stray_loader))], device)
    if torch.allclose(trainable_vector(model), weights_epoch0, rtol=1e-6, atol=1e-6):
        raise RuntimeError("a partial epoch did not move the weights")
    load_checkpoint(destination, model, optimizer, scheduler, device, "resume-check")
    saved = torch.load(destination, map_location="cpu", weights_only=False)
    upcoming = plan_epoch(spins, 1, config["seed"], config["global_batch"], config["near_probability"], config["jitter"])
    if plan_digest(upcoming["draws"]) != saved["sampler"]["next_plan"]:
        raise RuntimeError("resumed plan does not match the saved sampler")
    if plan_digest(upcoming["draws"]) != plan_digest(plans[1]["draws"]):
        raise RuntimeError("rebuilt epoch plan changed")
    resumed = run_epoch_steps(model, optimizer, scheduler, make_loader(upcoming["draws"][rank::world], 2, 0), device)
    resumed_weights = trainable_vector(model)
    loss_gap = max(abs(a - b) for a, b in zip(uninterrupted, resumed))
    weight_gap = float((weights_epoch1 - resumed_weights).abs().max())
    if loss_gap > 1e-4 or weight_gap > 1e-4:
        raise RuntimeError(f"resume diverged: loss gap {loss_gap}, weight gap {weight_gap}")
    if rank == 0:
        smoke = OUT / "smoke" / "last.pt"
        summary = {
            "pass": True,
            "steps_per_epoch": 4,
            "uninterrupted_loss": uninterrupted,
            "resumed_loss": resumed,
            "loss_gap": loss_gap,
            "weight_gap": weight_gap,
            "learning_rates": learning_rates,
            "rng_ranks": world,
            "checkpoint": str(destination),
            "smoke_checkpoint": str(smoke),
            "same_file_as_smoke": destination.resolve() == smoke.resolve(),
            "training_checkpoint_exists": (OUT / "last.pt").exists(),
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
    dist.barrier()
    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("check", "probe", "smoke", "resume-check", "train"), required=True)
    args = parser.parse_args()
    if args.stage == "check":
        run_check(torch.device("cuda:0"))
    elif args.stage == "probe":
        run_probe()
    elif args.stage == "smoke":
        run_smoke()
    elif args.stage == "resume-check":
        run_resume_check()
    else:
        train()


if __name__ == "__main__":
    main()
