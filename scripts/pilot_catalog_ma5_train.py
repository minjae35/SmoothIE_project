"""Train the existing catalog adapter with MA-5 on the spin gallery.

The training queries are product-exclusive, non-duplicate catalog images from
ABO train spins outside the saved family-disjoint holdout and outside families
that also appear in official val or test. Holdout is scored once after the
run. The optimizer settings are the existing adapter settings.
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pilot_catalog_adapter import SELECTION, apply_adapter, families_for, geometry, retrieval, unit_rows  # noqa: E402
from smoothie.data.abo import CANVAS, ROI_AZIMUTHS, fit_white_canvas  # noqa: E402
from smoothie.engine.catalog_rank import masked_max_cosine  # noqa: E402
from smoothie.engine.feature_scale import TEMPERATURE  # noqa: E402
from smoothie.engine.masked_center import MOVING_AVERAGE, apply_five, window_neighbors  # noqa: E402
from smoothie.models.frozen import FrozenEncoder  # noqa: E402
from smoothie.models.residual_adapter import MAX_DELTA, RANK, ResidualAdapter  # noqa: E402

ABO = Path("/workspace/datasets/ABO")
META = Path("/tmp/abo_meta")
OUT = ROOT / "outputs" / "smoothie_analysis" / "catalog_ma5_train"
CACHE = ROOT / "outputs" / "smoothie_analysis" / "catalog_spin"
ADAPTER_CHECKPOINT = ROOT / "outputs" / "smoothie_analysis" / "catalog_adapter" / "checkpoint_00500.pt"
RECORDS = ROOT / "outputs" / "abo_prep" / "spin_records.jsonl"
NEAR_PIXEL = 0.98
VIEWS = 72
STEPS = 500
SMOKE_STEPS = 5
BATCH = 64
SEED = 0
LR = 1e-3
WEIGHT_DECAY = 0.01
RETAINED = 0.90
STRUCTURE = 0.90
MAP_GAIN = 0.005
BOOTSTRAP = 2000


def values(row, key):
    found = []
    for entry in row.get(key) or []:
        if isinstance(entry, dict) and entry.get("value"):
            found.append(str(entry["value"]))
    return sorted(set(found))


def family_key(info, spin_id):
    if len(info["brands"]) == 1 and len(info["numbers"]) == 1 and len(info["types"]) == 1:
        return f"{info['brands'][0]}|{info['numbers'][0]}|{info['types'][0]}"
    return f"singleton:{spin_id}"


def pixel_vector(path: str):
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB").resize((64, 64), Image.Resampling.BICUBIC), dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(array))
    if norm == 0:
        return None
    return array / norm


def screen_spin(payload):
    spin_id, records, frame_paths = payload
    frames = []
    azimuths = []
    for azimuth, path in frame_paths:
        vector = pixel_vector(path)
        if vector is not None:
            frames.append(vector)
            azimuths.append(azimuth)
    if not frames:
        return spin_id, [], len(records), 0
    bank = np.stack(frames)
    kept = []
    dropped = 0
    failed = 0
    for record in records:
        try:
            vector = pixel_vector(record["path"])
        except Exception:
            failed += 1
            continue
        if vector is None:
            failed += 1
            continue
        scores = bank @ vector
        best = int(np.argmax(scores))
        row = dict(record)
        row["max_pixel_cosine"] = float(scores[best])
        row["best_frame_azimuth"] = int(azimuths[best])
        row["frames_compared"] = int(len(azimuths))
        if row["max_pixel_cosine"] >= NEAR_PIXEL:
            dropped += 1
            continue
        kept.append(row)
    return spin_id, kept, failed, dropped


def load_items():
    items = {}
    for path in sorted((META / "listings/metadata").glob("*.json.gz")):
        with gzip.open(path, "rt") as handle:
            for line in handle:
                row = json.loads(line)
                images = []
                if row.get("main_image_id"):
                    images.append(row["main_image_id"])
                for image_id in row.get("other_image_id") or []:
                    if image_id and image_id not in images:
                        images.append(image_id)
                items[row["item_id"]] = {
                    "main": row.get("main_image_id"),
                    "images": images,
                    "brands": [value.strip().lower() for value in values(row, "brand")],
                    "numbers": [value.strip() for value in values(row, "model_number")],
                    "types": values(row, "product_type"),
                }
    return items


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def build_protocol():
    items = load_items()
    split = json.loads((ROOT / "outputs/abo_prep/split.json").read_text())
    spin_group = {spin_id: group for group in split["groups"] for spin_id in group["spin_ids"]}
    manifest = json.loads((ROOT / "outputs/smoothie_analysis/masked_center/manifest.json").read_text())
    fit_spins = set(manifest["fit_spins"])
    hold_spins = set(manifest["holdout_spins"])
    hold_families = set(manifest["holdout_families"])
    paths = {}
    with gzip.open(ABO / "catalog_meta/images.csv.gz", "rt") as handle:
        for row in csv.DictReader(handle):
            paths[row["image_id"]] = row["path"]
    train = sorted(path.name for path in (ABO / "eligible/train").glob("*/*") if path.is_dir())
    if len(train) != 1972:
        raise RuntimeError(f"expected 1972 eligible train spins, found {len(train)}")
    if not hold_spins <= set(train) or not fit_spins <= set(train):
        raise RuntimeError("the saved split is not inside the eligible train spins")
    owners = defaultdict(set)
    for spin_id in train:
        item_id = spin_group[spin_id]["listing_ids"][0]
        for image_id in items[item_id]["images"]:
            owners[image_id].add(item_id)
    exclusive = {image_id for image_id, item_ids in owners.items() if len(item_ids) == 1}
    shared = {image_id for image_id, item_ids in owners.items() if len(item_ids) > 1}
    if len(shared) != 767:
        raise RuntimeError(f"expected 767 shared catalog images, found {len(shared)}")

    def key_for(spin_id):
        return family_key(items[spin_group[spin_id]["listing_ids"][0]], spin_id)

    spin_family = {spin_id: key_for(spin_id) for spin_id in train}
    for spin_id in fit_spins | hold_spins:
        expected = manifest["fit_families"] if spin_id in fit_spins else manifest["holdout_families"]
        if spin_family[spin_id] not in expected:
            raise RuntimeError(f"family key mismatch {spin_id} {spin_family[spin_id]}")
    official = {"val": set(), "test": set()}
    for group in split["groups"]:
        if group["split"] not in official:
            continue
        for spin_id in group["spin_ids"]:
            official[group["split"]].add(family_key(items[group["listing_ids"][0]], spin_id))
    collided = {
        family
        for family in set(spin_family.values())
        if not family.startswith("singleton:") and (family in official["val"] or family in official["test"])
    }
    leaked = collided - hold_families

    jobs = []
    funnel = {"other_slots": 0, "shared_other": 0, "missing_file": 0, "exclusive_other": 0}
    for spin_id in train:
        records = []
        item_id = spin_group[spin_id]["listing_ids"][0]
        info = items[item_id]
        for image_id in info["images"]:
            if image_id == info["main"]:
                continue
            funnel["other_slots"] += 1
            if image_id not in exclusive:
                funnel["shared_other"] += 1
                continue
            relative = paths.get(image_id)
            path = ABO / "catalog_small" / relative if relative else None
            if path is None or not path.exists() or path.stat().st_size == 0:
                funnel["missing_file"] += 1
                continue
            funnel["exclusive_other"] += 1
            records.append(
                {
                    "family": spin_family[spin_id],
                    "spin_id": spin_id,
                    "item_id": item_id,
                    "image_id": image_id,
                    "path": str(path),
                }
            )
        frames = []
        for azimuth in range(VIEWS):
            path = ABO / "eligible/train" / spin_id[:2] / spin_id / f"{spin_id}_{azimuth:02d}.jpg"
            if path.exists():
                frames.append((azimuth, str(path)))
        jobs.append((spin_id, records, frames))

    kept = []
    failed = 0
    dropped = 0
    with ProcessPoolExecutor(max_workers=8) as pool:
        for _spin, rows, n_failed, n_dropped in tqdm(pool.map(screen_spin, jobs), total=len(jobs), desc="near-copy", unit="spin"):
            kept.extend(rows)
            failed += n_failed
            dropped += n_dropped
    funnel["decode_failed"] = failed
    funnel["near_copy_dropped"] = dropped
    funnel["kept"] = len(kept)
    pilot = [json.loads(line) for line in (CACHE / "pilot_manifest.jsonl").open()]
    pilot_fit = {row["image_id"] for row in pilot if row["split"] == "fit"}
    pilot_hold = {row["image_id"] for row in pilot if row["split"] == "holdout"}
    got_fit = {row["image_id"] for row in kept if row["spin_id"] in fit_spins}
    got_hold = {row["image_id"] for row in kept if row["spin_id"] in hold_spins}
    if got_fit != pilot_fit or got_hold != pilot_hold:
        raise RuntimeError(
            f"saved pilot images changed: fit {len(got_fit & pilot_fit)}/{len(pilot_fit)}, "
            f"holdout {len(got_hold & pilot_hold)}/{len(pilot_hold)}"
        )
    train_rows = [
        row
        for row in kept
        if row["spin_id"] not in hold_spins and row["family"] not in hold_families and row["family"] not in leaked
    ]
    train_families = {row["family"] for row in train_rows}
    train_spins = {row["spin_id"] for row in train_rows}
    gallery_spins = {
        spin_id
        for spin_id in train
        if spin_id not in hold_spins and spin_family[spin_id] not in hold_families and spin_family[spin_id] not in leaked
    }
    problems = []
    if train_families & hold_families:
        problems.append("holdout family entered training")
    if train_spins & hold_spins:
        problems.append("holdout spin entered training")
    if {row["image_id"] for row in train_rows} & (pilot_fit | pilot_hold) & pilot_hold:
        problems.append("holdout image entered training")
    if len(train_rows) < 735:
        problems.append("training images did not grow past the existing fit set")
    if len(train_families) < 100:
        problems.append("too few training families")
    protocol = {
        "method": "existing_catalog_adapter_with_ma5_gallery",
        "status": "counts_locked_before_training",
        "eligible_train_spins": 1972,
        "shared_catalog_images_excluded": 767,
        "holdout_families_preserved": len(hold_families),
        "holdout_spins_preserved": len(hold_spins),
        "holdout_images_preserved": len(pilot_hold),
        "families_removed_for_official_split_collision": len(leaked),
        "funnel": funnel,
        "trainable_families": len(train_families),
        "trainable_spins_with_query": len(train_spins),
        "trainable_gallery_spins": len(gallery_spins),
        "trainable_images": len(train_rows),
        "problems": problems,
        "ok_to_train": not problems,
        "settings": {
            "adapter": "existing ResidualAdapter 768->8->768, zero up projection, L2 cap 0.1",
            "backbone": "frozen DINOv2 CLS",
            "gallery": "adapter CLS, then fixed uniform MA-5, train and eval",
            "query": "adapter on the single catalog CLS, no MA-5",
            "loss": "existing catalog ranking loss, temperature 0.1",
            "optimizer": {"name": "AdamW", "lr": LR, "weight_decay": WEIGHT_DECAY, "steps": STEPS, "batch": BATCH, "seed": SEED},
            "official_eval": False,
        },
        "go": {
            "smoothness": "holdout D(5°) keeps at least 90% of MA-5's reduction from Frozen",
            "structure": "holdout rank and variance stay at least 90% of MA-5",
            "retrieval": "mAP and R@1 strictly above the existing adapter+MA-5 hybrid, mAP gain at least 0.005, and both 95% intervals entirely above 0",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "protocol.json", protocol)
    if problems:
        print(json.dumps({"ok_to_train": False, "problems": problems, "trainable_images": len(train_rows)}, indent=2))
        return None
    payload = {
        "train_rows": train_rows,
        "gallery_spins": sorted(gallery_spins),
        "spin_family": {spin_id: spin_family[spin_id] for spin_id in gallery_spins},
    }
    (OUT / "train_manifest.json").write_text(json.dumps(payload))
    print(
        json.dumps(
            {
                "ok_to_train": True,
                "trainable_families": len(train_families),
                "trainable_images": len(train_rows),
                "gallery_spins": len(gallery_spins),
                "leaked_families": len(leaked),
            },
            indent=2,
        )
    )
    return payload


def canvas_tensor(path: Path):
    with Image.open(path) as image:
        canvas = fit_white_canvas(image.convert("RGB"), CANVAS)
    array = np.asarray(canvas.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8)
    return torch.from_numpy(np.array(array, copy=True)).permute(2, 0, 1).contiguous()


def encode_paths(encoder, paths):
    vectors = np.zeros((len(paths), 768), dtype=np.float32)
    batch = []
    slots = []
    for index, path in enumerate(tqdm(paths, desc="encode", unit="img")):
        batch.append(canvas_tensor(path))
        slots.append(index)
        if len(batch) == 128:
            vectors[slots] = encoder.encode(torch.stack(batch), batch_size=128).detach().cpu().numpy()
            batch, slots = [], []
    if batch:
        vectors[slots] = encoder.encode(torch.stack(batch), batch_size=128).detach().cpu().numpy()
    return vectors


def frame_table(spins):
    meta = []
    paths = []
    for spin_id in spins:
        for azimuth in range(VIEWS):
            if azimuth in ROI_AZIMUTHS:
                continue
            path = ABO / "eligible/train" / spin_id[:2] / spin_id / f"{spin_id}_{azimuth:02d}.jpg"
            if path.exists():
                meta.append((spin_id, azimuth))
                paths.append(path)
    return meta, paths


def closed_flags(spins):
    wanted = set(spins)
    found = {}
    with RECORDS.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["spin_id"] in wanted:
                found[row["spin_id"]] = bool(row.get("closed_index"))
    if set(found) != wanted:
        raise RuntimeError("a gallery spin has no closed flag")
    return found


def window_index(meta, closed):
    available = defaultdict(set)
    position = {}
    for index, (spin_id, azimuth) in enumerate(meta):
        available[spin_id].add(int(azimuth))
        position[(spin_id, int(azimuth))] = index
    centers = []
    slots = []
    for index, (spin_id, azimuth) in enumerate(meta):
        neighbors = window_neighbors(int(azimuth), closed[spin_id], available[spin_id])
        if neighbors is None:
            continue
        order = (neighbors[0], neighbors[1], int(azimuth), neighbors[2], neighbors[3])
        centers.append(index)
        slots.append([position[(spin_id, item)] for item in order])
    if not centers:
        raise RuntimeError("no MA-5 window")
    return np.asarray(centers, dtype=np.int64), np.asarray(slots, dtype=np.int64)


def ranking_loss(query, own, gallery, allowed, own_mask):
    positive = (query.unsqueeze(1) * own).sum(dim=-1).masked_fill(~own_mask, -2.0).max(dim=1).values
    negative = masked_max_cosine(query, gallery, allowed)
    loss = F.softplus(-(positive - negative) / TEMPERATURE).mean()
    return loss, positive, negative


def train_and_eval(built):
    if (OUT / "comparison.json").exists():
        raise RuntimeError("a training comparison already exists")
    protocol_mtime = (OUT / "protocol.json").stat().st_mtime
    selection_mtime = SELECTION.stat().st_mtime
    adapter_mtime = ADAPTER_CHECKPOINT.stat().st_mtime
    feature_path = OUT / "train_features.npz"
    rows = built["train_rows"]
    spins = built["gallery_spins"]
    if feature_path.exists():
        payload = np.load(feature_path, allow_pickle=False)
        query = payload["query"]
        gallery = payload["gallery"]
        gallery_spin = [str(item) for item in payload["gallery_spin"].tolist()]
        gallery_azimuth = [int(item) for item in payload["gallery_azimuth"].tolist()]
        payload.close()
    else:
        encoder = FrozenEncoder("dinov2_vitb14", "cuda:0")
        query = encode_paths(encoder, [Path(row["path"]) for row in rows])
        meta, paths = frame_table(spins)
        gallery = encode_paths(encoder, paths)
        gallery_spin = [item[0] for item in meta]
        gallery_azimuth = [item[1] for item in meta]
        np.savez(
            feature_path,
            query=query,
            gallery=gallery,
            gallery_spin=np.asarray(gallery_spin),
            gallery_azimuth=np.asarray(gallery_azimuth, dtype=np.int16),
        )
        del encoder
        torch.cuda.empty_cache()
    closed = closed_flags(set(gallery_spin) | set(json.loads((ROOT / "outputs/smoothie_analysis/masked_center/manifest.json").read_text())["holdout_spins"]))
    meta = list(zip(gallery_spin, gallery_azimuth))
    centers, slots = window_index(meta, closed)
    device = torch.device("cuda:0")
    query_t = torch.from_numpy(query).to(device)
    gallery_t = torch.from_numpy(gallery).to(device)
    center_t = torch.from_numpy(centers).to(device)
    slot_t = torch.from_numpy(slots).to(device)
    family = built["spin_family"]
    query_family_name = [row["family"] for row in rows]
    query_spin = [row["spin_id"] for row in rows]
    codes = {name: index for index, name in enumerate(sorted(set(family.values()) | set(query_family_name)))}
    query_family = torch.tensor([codes[name] for name in query_family_name], device=device)
    center_family = torch.tensor([codes[family[gallery_spin[index]]] for index in centers], device=device)
    groups = defaultdict(list)
    for row_index, source in enumerate(centers):
        groups[gallery_spin[int(source)]].append(row_index)
    width = max(len(indexes) for indexes in groups.values())
    own_index = torch.zeros(len(rows), width, dtype=torch.long, device=device)
    own_mask = torch.zeros(len(rows), width, dtype=torch.bool, device=device)
    usable = []
    for row_index, spin_id in enumerate(query_spin):
        found = groups.get(spin_id, [])
        if not found:
            continue
        usable.append(row_index)
        own_index[row_index, : len(found)] = torch.tensor(found, device=device)
        own_mask[row_index, : len(found)] = True
    if len(usable) < len(rows):
        usable_t = torch.tensor(usable, device=device)
        query_t = query_t[usable_t]
        query_family = query_family[usable_t]
        own_index = own_index[usable_t]
        own_mask = own_mask[usable_t]
    allowed = center_family.unsqueeze(0) != query_family.unsqueeze(1)

    checkpoint_path = OUT / "checkpoint_00500.pt"
    if checkpoint_path.exists():
        model = ResidualAdapter().to(device)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device)["adapter"])
        evaluate(model, device, closed)
        return

    def run(model, steps, seed, desc, history):
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        rng = np.random.default_rng(seed)
        model.train()
        bar = tqdm(range(steps), desc=desc, unit="step", dynamic_ncols=True, mininterval=0.5)
        for step in bar:
            choice = rng.choice(query_t.shape[0], size=BATCH, replace=False)
            chosen = torch.as_tensor(choice, device=device)
            adapted = model(gallery_t)
            smooth = F.normalize(adapted[slot_t].mean(dim=1), dim=-1)
            loss, positive, negative = ranking_loss(
                model(query_t[chosen]), smooth[own_index[chosen]], smooth, allowed[chosen], own_mask[chosen]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            row = {"step": step + 1, "loss": float(loss.detach()), "margin": float((positive - negative).detach().mean())}
            if history is not None:
                history.append(row)
            bar.set_postfix(loss=f"{row['loss']:.4f}", margin=f"{row['margin']:.4f}")
        optimizer.zero_grad(set_to_none=True)

    smoke = ResidualAdapter().to(device)
    before = smoke.up.weight.detach().clone()
    run(smoke, SMOKE_STEPS, SEED + 1, "smoke", None)
    if torch.equal(before, smoke.up.weight.detach()) or not torch.isfinite(smoke.up.weight).all():
        raise RuntimeError("smoke did not update the adapter")
    del smoke
    torch.cuda.empty_cache()
    model = ResidualAdapter().to(device)
    history = []
    run(model, STEPS, SEED, "catalog-ma5", history)
    with (OUT / "history.jsonl").open("w") as handle:
        for row in history:
            handle.write(json.dumps(row) + "\n")
    torch.save({"adapter": model.state_dict(), "steps": STEPS, "rank": RANK, "max_delta": MAX_DELTA}, checkpoint_path)
    evaluate(model, device, closed)
    if SELECTION.stat().st_mtime != selection_mtime or ADAPTER_CHECKPOINT.stat().st_mtime != adapter_mtime:
        raise RuntimeError("an existing checkpoint or selection.json changed")
    if (OUT / "protocol.json").stat().st_mtime != protocol_mtime:
        raise RuntimeError("protocol.json changed during training")


def evaluate(model, device, closed):
    hold_manifest = [json.loads(line) for line in (CACHE / "pilot_manifest.jsonl").open() if '"split": "holdout"' in line]
    payload = np.load(CACHE / "pilot_features.npz", allow_pickle=False)
    query_split = [str(item) for item in payload["query_split"].tolist()]
    query_index = [index for index, name in enumerate(query_split) if name == "holdout"]
    gallery_split = [str(item) for item in payload["gallery_split"].tolist()]
    gallery_index = [index for index, name in enumerate(gallery_split) if name == "holdout"]
    query = unit_rows(payload["query_cls"][query_index]).astype(np.float32)
    gallery = unit_rows(payload["gallery_cls"][gallery_index]).astype(np.float32)
    spins = [str(payload["gallery_spin_id"][index]) for index in gallery_index]
    azimuths = [int(payload["gallery_azimuth"][index]) for index in gallery_index]
    query_spins = [str(payload["query_spin_id"][index]) for index in query_index]
    families = {row["spin_id"]: row["family"] for row in hold_manifest}
    missing = set(spins) - set(families)
    if missing:
        families.update(families_for(missing))
    payload.close()
    if query_spins != [row["spin_id"] for row in hold_manifest]:
        raise RuntimeError("holdout cache order changed")
    meta = list(zip(spins, azimuths))
    _centers, slots = window_index(meta, closed)
    slot_t = torch.from_numpy(slots)
    source = torch.from_numpy(gallery)

    def smooth_of(features):
        tensor = torch.from_numpy(np.asarray(features, dtype=np.float32))
        mixed = tensor[slot_t].mean(dim=1)
        mixed = mixed / mixed.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return mixed.numpy(), [spins[index] for index in slots[:, 2]], [azimuths[index] for index in slots[:, 2]]

    frozen_gallery, center_spins, center_azimuths = smooth_of(gallery)
    # smooth_of on raw gallery is MA-5. Frozen centers are the middle slot.
    frozen_centers = gallery[slots[:, 2]]
    ma5_centers = frozen_gallery
    old = ResidualAdapter().to(device)
    old.load_state_dict(torch.load(ADAPTER_CHECKPOINT, map_location=device)["adapter"])
    old.eval()
    old_all = apply_adapter(old, gallery, device)
    old_query = apply_adapter(old, query, device)
    old_gallery, _, _ = smooth_of(old_all)
    new_all = apply_adapter(model, gallery, device)
    new_query = apply_adapter(model, query, device)
    new_gallery, _, _ = smooth_of(new_all)
    query_family = [families[spin_id] for spin_id in query_spins]
    gallery_family = [families[spin_id] for spin_id in center_spins]
    methods = {
        "frozen": (query, frozen_centers),
        "ma5": (query, ma5_centers),
        "hybrid": (old_query, old_gallery),
        "trained": (new_query, new_gallery),
    }
    retrievals = {}
    curves = {}
    geometries = {}
    for name, (method_query, method_gallery) in methods.items():
        summary = retrieval(method_query, method_gallery, query_spins, center_spins, query_family, gallery_family)
        retrievals[name] = summary
        curves[name] = per_query(method_query, method_gallery, query_spins, center_spins, query_family, gallery_family)
        geometries[name] = geometry(method_gallery, center_spins, center_azimuths, gallery_family, closed)
    frozen_d5 = geometries["frozen"]["d5"]["mean"]
    ma5_d5 = geometries["ma5"]["d5"]["mean"]
    new_d5 = geometries["trained"]["d5"]["mean"]
    if not ma5_d5 < frozen_d5:
        raise RuntimeError("MA-5 did not reduce holdout D(5°)")
    retained = (frozen_d5 - new_d5) / (frozen_d5 - ma5_d5)
    smooth_ok = bool(retained >= RETAINED and new_d5 < frozen_d5)
    structure_ok = (
        geometries["trained"]["normalized_effective_rank"] >= STRUCTURE * geometries["ma5"]["normalized_effective_rank"]
        and geometries["trained"]["mean_variance"] >= STRUCTURE * geometries["ma5"]["mean_variance"]
    )
    point_ok = (
        retrievals["trained"]["mAP"] > retrievals["hybrid"]["mAP"]
        and retrievals["trained"]["recall_at_1"] > retrievals["hybrid"]["recall_at_1"]
    )
    rng = np.random.default_rng(SEED)
    uncertainty = {
        "map_versus_hybrid": interval(curves["hybrid"][0], curves["trained"][0], rng),
        "recall_versus_hybrid": interval(curves["hybrid"][1], curves["trained"][1], rng),
    }
    gain_ok = uncertainty["map_versus_hybrid"]["point"] >= MAP_GAIN and uncertainty["map_versus_hybrid"]["entirely_positive"]
    recall_ok = uncertainty["recall_versus_hybrid"]["entirely_positive"]
    verdict = "go" if smooth_ok and structure_ok and point_ok and gain_ok and recall_ok else "no_go"
    comparison = {
        "holdout_queries": len(query_spins),
        "holdout_views": len(center_spins),
        "retrieval": retrievals,
        "geometry": geometries,
        "retained_ma5_d5_fraction": retained,
        "smooth_ok": smooth_ok,
        "structure_ok": structure_ok,
        "retrieval_point_ok": point_ok,
        "map_gain_ok": gain_ok,
        "recall_ci_ok": recall_ok,
        "uncertainty": uncertainty,
        "final_loss": history_last(),
        "verdict": verdict,
    }
    write_json(OUT / "comparison.json", comparison)
    print(json.dumps({"verdict": verdict, "retained_ma5_d5_fraction": retained, "map_versus_hybrid": uncertainty["map_versus_hybrid"], "recall_versus_hybrid": uncertainty["recall_versus_hybrid"]}, indent=2))


def history_last():
    lines = (OUT / "history.jsonl").read_text().splitlines()
    return json.loads(lines[-1])["loss"]


def per_query(query, gallery, query_spin, gallery_spin, query_family, gallery_family):
    query = unit_rows(query)
    gallery = unit_rows(gallery)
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


def interval(left, right, rng):
    draw = rng.integers(0, len(left), size=(BOOTSTRAP, len(left)))
    delta = right[draw].mean(axis=1) - left[draw].mean(axis=1)
    low, high = np.quantile(delta, [0.025, 0.975])
    return {"point": float(right.mean() - left.mean()), "ci95": [float(low), float(high)], "entirely_positive": bool(low > 0.0)}


def main():
    if (OUT / "comparison.json").exists():
        raise RuntimeError("training already finished")
    built = None
    if (OUT / "train_manifest.json").exists() and (OUT / "protocol.json").exists():
        protocol = json.loads((OUT / "protocol.json").read_text())
        if not protocol.get("ok_to_train"):
            raise RuntimeError("protocol says not to train")
        built = json.loads((OUT / "train_manifest.json").read_text())
    else:
        built = build_protocol()
    if built is None:
        return
    train_and_eval(built)


if __name__ == "__main__":
    main()
