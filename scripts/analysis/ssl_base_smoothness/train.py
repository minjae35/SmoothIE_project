"""Seed-0 2x2 of InfoNCE base x existing A+B smoothness.

The four arms share the ABO schedule, the LoRA initialization, the batch,
and the negative mask. Only the positive pair and the A+B coefficient differ.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pilot_whole_partial import official_crop, shift_white  # noqa: E402
from smoothie.models.lora_student import LoRAStudent  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402
from train_abo_only_2000 import extended_schedule  # noqa: E402
from train_instance_aware import (  # noqa: E402
    BATCH,
    DIM,
    FourBlockStudent,
    batch_terms,
    build_pool,
    encode_chunks,
    smoothness,
)
from cache_anchor_motion import PROPOSED_SHA, sha256  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "ssl_base_smoothness"
CAPS_PATH = ROOT / "outputs" / "smoothie_analysis" / "instance_aware" / "reference_caps.json"
DISTILL = ROOT / "outputs" / "smoothie_analysis" / "smooth_distill" / "proposed.pt"
PROTOCOL = OUT / "protocol.json"
SHIFTS = ((3, 0), (0, 3))
TEMPERATURE = 0.1
LR = 1e-5
WEIGHT_DECAY = 1e-4
CLIP = 1.0
STEPS = 2000
ROLES = {
    "temporal_control": ("temporal", 0.0),
    "temporal_smoothness": ("temporal", 1.0),
    "image_control": ("image", 0.0),
    "image_smoothness": ("image", 1.0),
}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_schedule() -> list[list[dict]]:
    payload = json.loads((OUT / "schedule.json").read_text())
    if payload["batches_count"] != STEPS or payload["batch_size"] != BATCH or len(payload["batches"]) != STEPS:
        raise RuntimeError("the locked schedule does not match the protocol")
    return payload["batches"]


def prepare() -> None:
    if not PROTOCOL.exists():
        raise RuntimeError("protocol.json must exist before preparation")
    protocol_hash = sha256(PROTOCOL)
    if sha256(DISTILL) != PROPOSED_SHA:
        raise RuntimeError("Proposed checkpoint hash changed")
    pool = build_pool()
    batches = extended_schedule(pool, STEPS)["batches"][:STEPS]
    if len(batches) != STEPS or any(len(batch) != BATCH for batch in batches):
        raise RuntimeError("schedule shape changed")
    collisions = 0
    keys = {}
    for batch in batches:
        families = [window["family"] for window in batch]
        if len(families) != len(set(families)):
            collisions += 1
        for window in batch:
            for azimuth in window["slots"][:5]:
                keys[(window["spin_id"], int(azimuth))] = window["square"]
    order = sorted(keys)
    crops = np.lib.format.open_memmap(OUT / "crops.npy", mode="w+", dtype=np.uint8, shape=(len(order), 224, 224, 3))
    for index, key in enumerate(order):
        crops[index] = official_crop(key[0], key[1], keys[key])
        if index % 2000 == 0:
            print(json.dumps({"prepare": "crops", "done": index, "total": len(order)}), flush=True)
    crops.flush()
    index_of = {f"{spin}|{azimuth}": index for index, (spin, azimuth) in enumerate(order)}
    slim = []
    for batch in batches:
        rows = []
        for window in batch:
            rows.append({
                "family": window["family"],
                "spin_id": window["spin_id"],
                "id": window["id"],
                "weight": window["weight"],
                "slots": [int(item) for item in window["slots"][:5]],
                "far": int(window["far"]),
                "variance": [int(item) for item in window["variance"]],
                "center": int(window["center"]),
            })
        slim.append(rows)
    device = torch.device("cuda:0")
    proposed = FourBlockStudent().to(device).eval()
    state = torch.load(DISTILL, map_location="cpu", weights_only=True)
    proposed.load_proposed(state["trainable"])
    vectors = encode_chunks(proposed, crops, device, False).float().cpu().numpy()
    np.save(OUT / "proposed_cls.npy", vectors)
    torch.manual_seed(0)
    initial = LoRAStudent(adapted_blocks=4, rank=4, alpha=4)
    torch.save(initial.lora_state(), OUT / "init_lora.pt")
    del proposed, initial
    torch.cuda.empty_cache()
    write_json(OUT / "schedule.json", {"batches": slim, "batch_size": BATCH, "batches_count": STEPS, "colliding_batches": collisions, "views": len(order)})
    write_json(OUT / "view_index.json", index_of)
    write_json(OUT / "prepare.json", {"protocol_sha256": protocol_hash, "views": len(order), "colliding_batches": collisions, "families": len(pool["families"]), "windows": len(pool["windows"])})
    print(json.dumps({"prepared": True, "views": len(order), "colliding_batches": collisions}), flush=True)


def info_nce(left: torch.Tensor, right: torch.Tensor, families: list[str]) -> torch.Tensor:
    codes = {name: index for index, name in enumerate(sorted(set(families)))}
    identity = torch.tensor([codes[name] for name in families], device=left.device)
    logits = left @ right.transpose(0, 1) / TEMPERATURE
    banned = identity[:, None].eq(identity[None, :])
    banned.fill_diagonal_(False)
    if bool((~banned).sum(dim=1).eq(1).any()):
        raise RuntimeError("a batch row has no different-object negative")
    filled = logits.masked_fill(banned, torch.finfo(logits.dtype).min)
    target = torch.arange(left.shape[0], device=left.device)
    return 0.5 * (F.cross_entropy(filled, target) + F.cross_entropy(filled.transpose(0, 1), target))


def encode(model, images: torch.Tensor, device: torch.device) -> torch.Tensor:
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        raw = model.encode_cls(normalize_uint8(images, device))
    return F.normalize(raw.float(), dim=-1)


def load_model(device: torch.device) -> LoRAStudent:
    model = LoRAStudent(adapted_blocks=4, rank=4, alpha=4).to(device)
    model.load_lora_state(torch.load(OUT / "init_lora.pt", map_location="cpu", weights_only=True))
    model.train()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--role", choices=sorted(ROLES))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.prepare:
        prepare()
        return
    if args.role is None:
        raise RuntimeError("a role is required")
    if sha256(PROTOCOL) != json.loads((OUT / "prepare.json").read_text())["protocol_sha256"]:
        raise RuntimeError("protocol changed after preparation")
    positive, coefficient = ROLES[args.role]
    batches = load_schedule()[: args.steps]
    crops = np.load(OUT / "crops.npy", mmap_mode="r")
    proposed = np.load(OUT / "proposed_cls.npy", mmap_mode="r")
    index_of = json.loads((OUT / "view_index.json").read_text())
    caps = json.loads(CAPS_PATH.read_text())
    device = torch.device(args.device)
    model = load_model(device)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=LR, betas=(0.9, 0.999), weight_decay=WEIGHT_DECAY)
    history = []
    started = time.perf_counter()
    for step, batch in enumerate(batches, start=1):
        families = [window["family"] for window in batch]
        slot_index = [[index_of[f"{window['spin_id']}|{azimuth}"] for azimuth in window["slots"]] for window in batch]
        clean = np.stack([crops[item] for row in slot_index for item in row])
        center = np.stack([crops[row[2]] for row in slot_index])
        shifted = np.stack([shift_white(image, dx, dy) for image in center for dx, dy in SHIFTS])
        clean_tensor = torch.from_numpy(np.ascontiguousarray(clean)).permute(0, 3, 1, 2).contiguous()
        shift_tensor = torch.from_numpy(np.ascontiguousarray(shifted)).permute(0, 3, 1, 2).contiguous()
        slots = encode(model, clean_tensor, device).view(BATCH, 5, DIM)
        shifts = encode(model, shift_tensor, device).view(BATCH, 2, DIM)
        if positive == "temporal":
            contrast = info_nce(slots[:, 0], slots[:, 4], families)
        else:
            contrast = info_nce(shifts[:, 0], shifts[:, 1], families)
        loss = contrast
        smooth_value = 0.0
        if coefficient > 0:
            far = slots.new_zeros(BATCH, DIM)
            variance = slots.new_zeros(BATCH * 2, DIM)
            encoded = torch.cat([slots.reshape(BATCH * 5, DIM), far, variance], dim=0)
            points = np.stack([proposed[row] for row in slot_index]).astype(np.float32, copy=False)
            terms = batch_terms(encoded, points, batch)
            penalty, pieces = smoothness(terms, batch, caps["caps"], caps["proposed"])
            loss = contrast + coefficient * penalty
            smooth_value = float(penalty.detach())
        else:
            pieces = {}
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), CLIP))
        optimizer.step()
        row = {"step": step, "loss": float(loss.detach()), "contrast": float(contrast.detach()), "smooth": smooth_value, "grad_norm": grad}
        row.update(pieces)
        history.append(row)
        if not np.isfinite(row["loss"]):
            raise RuntimeError(f"{args.role} loss is not finite at step {step}")
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(json.dumps({"role": args.role, **row, "seconds": round(time.perf_counter() - started, 1)}), flush=True)
    elapsed = time.perf_counter() - started
    name = args.role if not args.tag else f"{args.role}_{args.tag}"
    torch.save({"role": args.role, "step": args.steps, "lora": model.lora_state(), "seconds": elapsed}, OUT / f"{name}.pt")
    write_json(OUT / f"{name}_train.json", {"role": args.role, "steps": args.steps, "seconds": elapsed, "final": history[-1], "history_tail": history[-5:]})
    print(json.dumps({"saved": name, "seconds": elapsed}), flush=True)


if __name__ == "__main__":
    main()
