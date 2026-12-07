"""One spatial-readout pilot. The architecture and ranking loss stay as designed.

The new holdout is drawn from clean ABO train families and excludes the
holdout used by earlier pilots. Attention entropy is recorded, not gated.
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pilot_catalog_adapter import SELECTION  # noqa: E402
from pilot_catalog_ma5_train import (  # noqa: E402
    ABO,
    CACHE,
    family_key,
    load_items,
    screen_spin,
)
from smoothie.data.abo import CANVAS, ROI_AZIMUTHS, fit_white_canvas  # noqa: E402
from smoothie.data.spatial_split import split_families  # noqa: E402
from smoothie.engine.catalog_rank import angle_pairs  # noqa: E402
from smoothie.engine.spatial_objective import (  # noqa: E402
    BATCH,
    D5_RELATIVE_REDUCTION,
    EPOCHS,
    LEARNING_RATE,
    MAP_GAIN,
    SEED,
    SMOKE_STEPS,
    STRUCTURE_FRACTION,
    WEIGHT_DECAY,
    adjacent_views,
    family_mean_delta,
    pair_ranking_loss,
    update_steps,
)
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.models.frozen import FrozenEncoder  # noqa: E402
from smoothie.models.spatial_readout import SpatialReadout, normalized_attention_entropy  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "spatial_readout"
RECORDS = ROOT / "outputs" / "abo_prep" / "spin_records.jsonl"
VIEWS = 72
ADAPTER_CHECKPOINT = ROOT / "outputs" / "smoothie_analysis" / "catalog_adapter" / "checkpoint_00500.pt"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def closed_flags(spins: set[str]) -> dict[str, bool]:
    found = {}
    with RECORDS.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["spin_id"] in spins:
                found[row["spin_id"]] = bool(row.get("closed_index"))
    if set(found) != spins:
        raise RuntimeError("a spin has no closed flag")
    return found


def frame_path(spin_id: str, azimuth: int) -> Path:
    return ABO / "eligible/train" / spin_id[:2] / spin_id / f"{spin_id}_{azimuth:02d}.jpg"


def build_protocol():
    items = load_items()
    split = json.loads((ROOT / "outputs/abo_prep/split.json").read_text())
    spin_group = {spin_id: group for group in split["groups"] for spin_id in group["spin_ids"]}
    manifest = json.loads((ROOT / "outputs/smoothie_analysis/masked_center/manifest.json").read_text())
    old_hold_families = set(manifest["holdout_families"])
    old_hold_spins = set(manifest["holdout_spins"])
    fit_spins = set(manifest["fit_spins"])
    paths = {}
    with gzip.open(ABO / "catalog_meta/images.csv.gz", "rt") as handle:
        for row in csv.DictReader(handle):
            paths[row["image_id"]] = row["path"]
    train_spins = sorted(path.name for path in (ABO / "eligible/train").glob("*/*") if path.is_dir())
    if len(train_spins) != 1972:
        raise RuntimeError(f"expected 1972 eligible train spins, found {len(train_spins)}")
    owners = defaultdict(set)
    for spin_id in train_spins:
        item_id = spin_group[spin_id]["listing_ids"][0]
        for image_id in items[item_id]["images"]:
            owners[image_id].add(item_id)
    exclusive = {image_id for image_id, item_ids in owners.items() if len(item_ids) == 1}
    shared = {image_id for image_id, item_ids in owners.items() if len(item_ids) > 1}
    if len(shared) != 767:
        raise RuntimeError(f"expected 767 shared catalog images, found {len(shared)}")
    spin_family = {
        spin_id: family_key(items[spin_group[spin_id]["listing_ids"][0]], spin_id) for spin_id in train_spins
    }
    for spin_id in fit_spins | old_hold_spins:
        expected = manifest["fit_families"] if spin_id in fit_spins else manifest["holdout_families"]
        if spin_family[spin_id] not in expected:
            raise RuntimeError(f"family key mismatch {spin_id}")
    official = {"val": set(), "test": set()}
    for group in split["groups"]:
        if group["split"] not in official:
            continue
        for spin_id in group["spin_ids"]:
            official[group["split"]].add(family_key(items[group["listing_ids"][0]], spin_id))
    collided = {
        family
        for family in set(spin_family.values())
        if not str(family).startswith("singleton:") and (family in official["val"] or family in official["test"])
    }
    jobs = []
    for spin_id in train_spins:
        records = []
        item_id = spin_group[spin_id]["listing_ids"][0]
        info = items[item_id]
        for image_id in info["images"]:
            if image_id == info["main"] or image_id not in exclusive:
                continue
            relative = paths.get(image_id)
            path = ABO / "catalog_small" / relative if relative else None
            if path is None or not path.exists() or path.stat().st_size == 0:
                continue
            records.append(
                {
                    "family": spin_family[spin_id],
                    "spin_id": spin_id,
                    "item_id": item_id,
                    "image_id": image_id,
                    "path": str(path),
                }
            )
        frames = [(azimuth, str(frame_path(spin_id, azimuth))) for azimuth in range(VIEWS) if frame_path(spin_id, azimuth).exists()]
        jobs.append((spin_id, records, frames))
    kept = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for _spin, rows, _failed, _dropped in tqdm(pool.map(screen_spin, jobs), total=len(jobs), desc="near-copy", unit="spin"):
            kept.extend(rows)
    pilot = [json.loads(line) for line in (CACHE / "pilot_manifest.jsonl").open()]
    pilot_fit = {row["image_id"] for row in pilot if row["split"] == "fit"}
    pilot_hold = {row["image_id"] for row in pilot if row["split"] == "holdout"}
    if {row["image_id"] for row in kept if row["spin_id"] in fit_spins} != pilot_fit:
        raise RuntimeError("fit catalog images no longer match the saved filter")
    if {row["image_id"] for row in kept if row["spin_id"] in old_hold_spins} != pilot_hold:
        raise RuntimeError("the old holdout images no longer match the saved filter")
    usable_families = {row["family"] for row in kept if row["family"] not in collided}
    new_pool = sorted(usable_families - old_hold_families)
    assigned = split_families(new_pool)
    train_families = set(assigned["train_families"]) | (old_hold_families - collided)
    hold_families = set(assigned["holdout_families"])
    train_rows = [row for row in kept if row["family"] in train_families]
    hold_rows = [row for row in kept if row["family"] in hold_families]
    train_spin_ids = {row["spin_id"] for row in train_rows}
    hold_spin_ids = {spin_id for spin_id, family in spin_family.items() if family in hold_families}
    problems = []
    if hold_families & old_hold_families:
        problems.append("an old holdout family entered the new holdout")
    if hold_families & train_families or hold_spin_ids & train_spin_ids:
        problems.append("train and holdout overlap")
    if {row["image_id"] for row in train_rows} & {row["image_id"] for row in hold_rows}:
        problems.append("an image is in both splits")
    if hold_families & collided or train_families & collided:
        problems.append("official val or test family leaked into the run")
    if hold_spin_ids & old_hold_spins:
        problems.append("an old holdout spin entered the new holdout")
    if len(hold_rows) < 50 or len(train_rows) < BATCH:
        problems.append("the split is too small")
    protocol = {
        "method": "cls_patch_spatial_readout",
        "status": "split_locked_before_training",
        "old_holdout_families_kept_out_of_new_holdout": len(old_hold_families),
        "official_collision_families_removed": len(collided),
        "new_pool_families": len(new_pool),
        "train_families": len(train_families),
        "holdout_families": len(hold_families),
        "train_images": len(train_rows),
        "holdout_images": len(hold_rows),
        "train_spins_with_query": len(train_spin_ids),
        "holdout_spins": len(hold_spin_ids),
        "problems": problems,
        "ok_to_train": not problems,
        "attention_entropy_is_diagnostic_only": True,
        "go": {
            "d5_relative_reduction": D5_RELATIVE_REDUCTION,
            "structure_fraction_of_frozen": STRUCTURE_FRACTION,
            "map_gain": MAP_GAIN,
            "family_ci": "mAP and R@1 intervals entirely positive",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "protocol.json", protocol)
    print(json.dumps({key: protocol[key] for key in ("ok_to_train", "problems", "train_families", "holdout_families", "train_images", "holdout_images")}, indent=2))
    if problems:
        return None
    payload = {
        "train_rows": train_rows,
        "hold_rows": hold_rows,
        "hold_spins": sorted(hold_spin_ids),
        "spin_family": {spin_id: spin_family[spin_id] for spin_id in train_spin_ids | hold_spin_ids},
    }
    (OUT / "split_manifest.json").write_text(json.dumps(payload))
    return payload


def canvas_tensor(path: str) -> torch.Tensor:
    with Image.open(path) as image:
        canvas = fit_white_canvas(image.convert("RGB"), CANVAS)
    array = np.asarray(canvas.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8)
    return torch.from_numpy(np.array(array, copy=True)).permute(2, 0, 1).contiguous()


def encode_paths(encoder: FrozenEncoder, paths: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    if not paths:
        raise RuntimeError("no images to encode")
    with ThreadPoolExecutor(max_workers=8) as pool:
        images = torch.stack(list(pool.map(canvas_tensor, paths)))
    return encoder.encode_cls_and_patches(images, batch_size=32)


def spin_pairs(spin_id: str, closed: bool) -> list[tuple[int, int]]:
    azimuths = [azimuth for azimuth in range(VIEWS) if frame_path(spin_id, azimuth).exists()]
    return adjacent_views(azimuths, closed)


def batch_loss(model, cls, patches, query_index, pair_index, families, device):
    representation, _weights = model(cls.to(device), patches.to(device))
    query = representation[query_index]
    pair = representation[pair_index]
    flat = pair.reshape(pair.shape[0] * 2, pair.shape[-1])
    allowed = torch.ones(query.shape[0], flat.shape[0], dtype=torch.bool, device=device)
    for left, left_family in enumerate(families):
        for right, right_family in enumerate(families):
            if left_family == right_family:
                allowed[left, 2 * right : 2 * right + 2] = False
    valid = allowed.any(dim=1)
    if int(valid.sum()) == 0:
        raise RuntimeError("a batch has no negatives")
    loss = pair_ranking_loss(query[valid], pair[valid], flat, allowed[valid])
    return loss


def run_epoch(model, optimizer, encoder, rows, pairs, device, seed, history, desc):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    batches = [order[start : start + BATCH] for start in range(0, len(rows), BATCH)]
    bar = tqdm(batches, desc=desc, unit="batch", dynamic_ncols=True, mininterval=0.5)
    for batch in bar:
        paths = []
        query_at = []
        pair_at = []
        families = []
        for index in batch:
            row = rows[int(index)]
            options = pairs[row["spin_id"]]
            left, right = options[int(rng.integers(len(options)))]
            query_at.append(len(paths))
            paths.append(row["path"])
            pair_at.append([len(paths), len(paths) + 1])
            paths.extend([str(frame_path(row["spin_id"], left)), str(frame_path(row["spin_id"], right))])
            families.append(row["family"])
        cls, patches = encode_paths(encoder, paths)
        loss = batch_loss(
            model,
            cls,
            patches,
            torch.tensor(query_at, device=device),
            torch.tensor(pair_at, device=device),
            families,
            device,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        row = {"step": len(history) + 1, "loss": float(loss.detach())}
        history.append(row)
        bar.set_postfix(loss=f"{row['loss']:.4f}")
        if not torch.isfinite(loss):
            raise RuntimeError("the ranking loss is not finite")


def train(rows, pairs, device):
    steps = update_steps(len(rows))
    smoke = SpatialReadout().to(device)
    before = smoke.up.weight.detach().clone()
    smoke_rows = rows[: max(BATCH, min(len(rows), BATCH * SMOKE_STEPS))]
    run_epoch(smoke, torch.optim.AdamW(smoke.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY), FrozenEncoder("dinov2_vitb14", str(device)), smoke_rows, pairs, device, SEED + 1, [], "smoke")
    if torch.equal(before, smoke.up.weight.detach()):
        raise RuntimeError("smoke did not open the output projection")
    del smoke
    torch.cuda.empty_cache()
    model = SpatialReadout().to(device)
    encoder = FrozenEncoder("dinov2_vitb14", str(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    history = []
    for epoch in range(EPOCHS):
        run_epoch(model, optimizer, encoder, rows, pairs, device, SEED + epoch, history, f"epoch {epoch + 1}/{EPOCHS}")
    if len(history) != steps:
        raise RuntimeError(f"expected {steps} updates, ran {len(history)}")
    with (OUT / "history.jsonl").open("w") as handle:
        for row in history:
            handle.write(json.dumps(row) + "\n")
    torch.save({"readout": model.state_dict(), "steps": steps, "epochs": EPOCHS}, OUT / "checkpoint.pt")
    return model, encoder


def pair_summary(by_spin, closed, steps: int) -> dict:
    values = []
    for spin_id, frames in by_spin.items():
        for left, right in angle_pairs(frames, closed[spin_id], steps):
            values.append(1.0 - float(np.dot(frames[left], frames[right])))
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise RuntimeError(f"no pairs at step {steps}")
    return {"n": int(array.size), "mean": float(array.mean()), "p95": float(np.quantile(array, 0.95))}


def retrieval_curves(query, gallery, query_spin, gallery_spin, query_family, gallery_family):
    groups = defaultdict(list)
    for index, spin_id in enumerate(gallery_spin):
        groups[spin_id].append(index)
    banks = {spin_id: gallery[indexes] for spin_id, indexes in groups.items()}
    average_precision = []
    hits = []
    for index, spin_id in enumerate(query_spin):
        family_name = query_family[index]
        vector = query[index]
        own = float((banks[spin_id] @ vector).max())
        ranked = [own]
        for other, bank in banks.items():
            if other == spin_id or gallery_family[groups[other][0]] == family_name:
                continue
            ranked.append(float((bank @ vector).max()))
        ahead = sum(score > own for score in ranked)
        average_precision.append(1.0 / (ahead + 1))
        hits.append(float(ahead == 0))
    return np.asarray(average_precision), np.asarray(hits)


def save_attention(path: str, weights: np.ndarray, destination: Path) -> None:
    with Image.open(path) as image:
        canvas = fit_white_canvas(image.convert("RGB"), CANVAS).resize((224, 224), Image.Resampling.BICUBIC)
    photo = np.asarray(canvas, dtype=np.float32)
    heat = np.asarray(
        Image.fromarray((weights.reshape(16, 16) * 255).astype(np.uint8)).resize((224, 224), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    red = np.zeros_like(photo)
    red[:, :, 0] = heat
    blended = np.clip(0.6 * photo + 0.4 * red, 0, 255).astype(np.uint8)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(blended).save(destination)


def represent_spin(model, encoder, spin_id, device):
    azimuths = [azimuth for azimuth in range(VIEWS) if azimuth not in ROI_AZIMUTHS and frame_path(spin_id, azimuth).exists()]
    cls, patches = encode_paths(encoder, [str(frame_path(spin_id, azimuth)) for azimuth in azimuths])
    with torch.no_grad():
        learned, weights = model(cls.to(device), patches.to(device))
    frozen = F.normalize(cls, dim=-1)
    return azimuths, frozen.cpu(), learned.cpu(), weights.cpu(), normalized_attention_entropy(weights).cpu()


def evaluate(model, encoder, built, closed, device):
    model.eval()
    hold_rows = built["hold_rows"]
    family_of = built["spin_family"]
    learned_spin = {}
    frozen_spin = {}
    spin_entropy = []
    map_candidates = []
    for spin_id in tqdm(built["hold_spins"], desc="holdout spins", unit="spin"):
        azimuths, frozen, learned, weights, entropy = represent_spin(model, encoder, spin_id, device)
        frozen_spin[spin_id] = {azimuth: frozen[index].numpy() for index, azimuth in enumerate(azimuths)}
        learned_spin[spin_id] = {azimuth: learned[index].numpy() for index, azimuth in enumerate(azimuths)}
        spin_entropy.extend(float(value) for value in entropy)
        if azimuths:
            choice = len(azimuths) // 2
            map_candidates.append((float(entropy[choice]), str(frame_path(spin_id, azimuths[choice])), weights[choice].numpy(), f"spin_{spin_id}_{azimuths[choice]:02d}"))
    query_paths = [row["path"] for row in hold_rows]
    query_cls, query_patches = encode_paths(encoder, query_paths)
    with torch.no_grad():
        query_learned, query_weights = model(query_cls.to(device), query_patches.to(device))
    query_frozen = F.normalize(query_cls, dim=-1).numpy()
    query_learned = query_learned.cpu().numpy()
    query_entropy = normalized_attention_entropy(query_weights).cpu().numpy()
    query_weights = query_weights.cpu().numpy()
    gallery_spin = []
    gallery_family = []
    frozen_rows = []
    learned_rows = []
    for spin_id, frames in frozen_spin.items():
        for azimuth in sorted(frames):
            gallery_spin.append(spin_id)
            gallery_family.append(family_of[spin_id])
            frozen_rows.append(frames[azimuth])
            learned_rows.append(learned_spin[spin_id][azimuth])
    frozen_gallery = np.stack(frozen_rows)
    learned_gallery = np.stack(learned_rows)
    query_spins = [row["spin_id"] for row in hold_rows]
    query_family = [row["family"] for row in hold_rows]
    frozen_ap, frozen_hit = retrieval_curves(query_frozen, frozen_gallery, query_spins, gallery_spin, query_family, gallery_family)
    learned_ap, learned_hit = retrieval_curves(query_learned, learned_gallery, query_spins, gallery_spin, query_family, gallery_family)
    rng = np.random.default_rng(SEED)
    map_interval = family_mean_delta(frozen_ap, learned_ap, query_family, rng)
    recall_interval = family_mean_delta(frozen_hit, learned_hit, query_family, np.random.default_rng(SEED))
    frozen_stats = {
        "d5": pair_summary(frozen_spin, closed, 1),
        "d20": pair_summary(frozen_spin, closed, 4),
        "d90": pair_summary(frozen_spin, closed, 18),
    }
    learned_stats = {
        "d5": pair_summary(learned_spin, closed, 1),
        "d20": pair_summary(learned_spin, closed, 4),
        "d90": pair_summary(learned_spin, closed, 18),
    }
    frozen_collapse = collapse_stats(frozen_gallery.astype(np.float64))
    learned_collapse = collapse_stats(learned_gallery.astype(np.float64))
    d5_gain = (frozen_stats["d5"]["mean"] - learned_stats["d5"]["mean"]) / frozen_stats["d5"]["mean"]
    d5_ok = bool(d5_gain >= D5_RELATIVE_REDUCTION)
    structure_ok = bool(
        learned_collapse["normalized_effective_rank"] >= STRUCTURE_FRACTION * frozen_collapse["normalized_effective_rank"]
        and learned_collapse["mean_variance"] >= STRUCTURE_FRACTION * frozen_collapse["mean_variance"]
    )
    map_ok = bool(map_interval["point"] >= MAP_GAIN and map_interval["entirely_positive"] and recall_interval["entirely_positive"])
    verdict = "go" if d5_ok and structure_ok and map_ok else "no_go"
    catalog_maps = [
        (float(query_entropy[index]), query_paths[index], query_weights[index], f"catalog_{index:04d}")
        for index in range(len(hold_rows))
    ]
    chosen = []
    for pool, label in ((catalog_maps, "catalog"), (map_candidates, "spin")):
        ordered = sorted(pool, key=lambda item: item[0])
        picks = [ordered[0], ordered[len(ordered) // 2], ordered[-1]]
        names = ("low", "median", "high")
        for name, item in zip(names, picks):
            destination = OUT / "attention" / f"{label}_{name}.jpg"
            save_attention(item[1], item[2], destination)
            chosen.append({"name": destination.name, "entropy": item[0], "source": item[1]})
    comparison = {
        "verdict": verdict,
        "d5_ok": d5_ok,
        "structure_ok": structure_ok,
        "map_ok": map_ok,
        "d5_relative_reduction": d5_gain,
        "frozen": {**frozen_stats, "rank": frozen_collapse["normalized_effective_rank"], "variance": frozen_collapse["mean_variance"]},
        "learned": {**learned_stats, "rank": learned_collapse["normalized_effective_rank"], "variance": learned_collapse["mean_variance"]},
        "rank_fraction_of_frozen": learned_collapse["normalized_effective_rank"] / frozen_collapse["normalized_effective_rank"],
        "variance_fraction_of_frozen": learned_collapse["mean_variance"] / frozen_collapse["mean_variance"],
        "retrieval": {"map": map_interval, "recall_at_1": recall_interval},
        "attention_entropy": {
            "catalog_mean": float(np.mean(query_entropy)),
            "spin_mean": float(np.mean(spin_entropy)),
            "maps": chosen,
        },
        "holdout_queries": len(hold_rows),
        "holdout_views": len(gallery_spin),
    }
    write_json(OUT / "comparison.json", comparison)
    print(json.dumps({"verdict": verdict, "d5_relative_reduction": d5_gain, "rank_fraction_of_frozen": comparison["rank_fraction_of_frozen"], "variance_fraction_of_frozen": comparison["variance_fraction_of_frozen"], "map": map_interval, "recall_at_1": recall_interval}, indent=2))


def usable_rows(rows, pairs):
    return [row for row in rows if pairs.get(row["spin_id"])]


def main():
    if (OUT / "comparison.json").exists():
        raise RuntimeError("the spatial pilot already finished")
    selection_mtime = SELECTION.stat().st_mtime
    adapter_mtime = ADAPTER_CHECKPOINT.stat().st_mtime
    built = json.loads((OUT / "split_manifest.json").read_text()) if (OUT / "split_manifest.json").exists() else build_protocol()
    if built is None:
        return
    protocol = json.loads((OUT / "protocol.json").read_text())
    if not protocol.get("ok_to_train"):
        raise RuntimeError("the split is not safe to train")
    device = torch.device("cuda:0")
    spins = set(built["spin_family"])
    closed = closed_flags(spins)
    pairs = {spin_id: spin_pairs(spin_id, closed[spin_id]) for spin_id in {row["spin_id"] for row in built["train_rows"]}}
    rows = usable_rows(built["train_rows"], pairs)
    if len(rows) < BATCH:
        raise RuntimeError("not enough queries with a 5° pair")
    checkpoint = OUT / "checkpoint.pt"
    if checkpoint.exists():
        model = SpatialReadout().to(device)
        model.load_state_dict(torch.load(checkpoint, map_location=device)["readout"])
        encoder = FrozenEncoder("dinov2_vitb14", str(device))
    else:
        model, encoder = train(rows, pairs, device)
    evaluate(model, encoder, built, closed, device)
    if SELECTION.stat().st_mtime != selection_mtime or ADAPTER_CHECKPOINT.stat().st_mtime != adapter_mtime:
        raise RuntimeError("an existing checkpoint or selection.json changed")


if __name__ == "__main__":
    main()
