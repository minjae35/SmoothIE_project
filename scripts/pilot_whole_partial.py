"""One Whole+Partial pilot and its Whole+Whole control. No sweep and no official eval.

Both runs use the 162 fit families that passed the pre-training crop check.
The loss is cross-entropy on a temporary spin classifier. Evaluation discards
that classifier and keeps the normalized CLS.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pilot_catalog_ma5_train import family_key, load_items  # noqa: E402
from smoothie.data.abo import (  # noqa: E402
    ROI_AZIMUTHS,
    crop_square,
    fit_white_canvas,
    foreground_mask,
    mask_bbox,
    occupancy,
    view_is_truncated,
)
from smoothie.engine.catalog_rank import angle_pairs, circular_separation  # noqa: E402
from smoothie.engine.spatial_objective import family_mean_delta  # noqa: E402
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.models.frozen import FrozenEncoder  # noqa: E402
from smoothie.models.lora_student import LoRAStudent  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

ABO = Path("/workspace/datasets/ABO")
OUT = ROOT / "outputs" / "smoothie_analysis" / "whole_partial"
RECORDS = ROOT / "outputs" / "abo_prep" / "spin_records.jsonl"
SPATIAL = ROOT / "outputs" / "smoothie_analysis" / "spatial_readout" / "split_manifest.json"
OLD = ROOT / "outputs" / "smoothie_analysis" / "masked_center" / "manifest.json"
SPLIT = ROOT / "outputs" / "abo_prep" / "split.json"
PAIRS = ROOT / "outputs" / "smoothie_train" / "pair_catalog.json"
SELECTION = ROOT / "outputs" / "smoothie_train" / "selection.json"
GUARDED = (
    SELECTION,
    ROOT / "outputs" / "smoothie_analysis" / "catalog_adapter" / "checkpoint_00500.pt",
    ROOT / "outputs" / "smoothie_analysis" / "spatial_readout" / "checkpoint.pt",
)
OFFSETS = ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1))
SHIFTS = ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3))
NEAR = 0.15
RANK = 4
ALPHA = 4.0
ADAPTED_BLOCKS = 1
STEPS = 500
BATCH = 32
LORA_LR = 1e-4
CLASSIFIER_LR = 1e-3
WEIGHT_DECAY = 0.01
CLIP = 1.0
TEMPERATURE = 0.1
SEED = 0
DEVICE = "cuda:0"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def guard_mtimes() -> dict[str, float]:
    return {str(path): path.stat().st_mtime for path in GUARDED}


def assert_guards(before: dict[str, float]) -> None:
    if guard_mtimes() != before:
        raise RuntimeError("selection.json or an existing checkpoint changed")


def frame_path(spin_id: str, azimuth: int) -> Path:
    return ABO / "eligible/train" / spin_id[:2] / spin_id / f"{spin_id}_{azimuth:02d}.jpg"


def content_box(width: int, height: int, side: int = 384) -> tuple[int, int, int, int]:
    scale = side / max(width, height)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    left = (side - new_w) // 2
    top = (side - new_h) // 2
    return left, top, left + new_w, top + new_h


def fixed_crop(path: Path, square: list[float]) -> tuple[Image.Image, np.ndarray, dict]:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        width, height = rgb.size
        canvas = fit_white_canvas(rgb)
    origin_x, origin_y, side = (float(value) for value in square)
    whole = crop_square(canvas, origin_x, origin_y, side, 224)
    mask = foreground_mask(np.asarray(whole))
    canvas_mask = foreground_mask(np.asarray(canvas))
    box = mask_bbox(canvas_mask)
    info = {
        "canvas_failed": box is None or not canvas_mask.any() or view_is_truncated(canvas_mask, content_box(width, height)),
        "crop_occupancy": occupancy(mask),
        "crop_empty": not mask.any(),
    }
    return whole, mask, info


def valid_partials(whole: Image.Image, mask: np.ndarray) -> list[dict]:
    box = mask_bbox(mask)
    total = int(mask.sum())
    if box is None or total == 0:
        return []
    x0, y0, x1, y1 = box
    long_side = max(x1 - x0, y1 - y0)
    side = 0.5 * long_side
    if side < 8:
        return []
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    shift = NEAR * side
    found = []
    for ox, oy in OFFSETS:
        left = cx - side / 2.0 + ox * shift
        top = cy - side / 2.0 + oy * shift
        ix0, iy0 = int(np.floor(left)), int(np.floor(top))
        ix1, iy1 = int(np.ceil(left + side)), int(np.ceil(top + side))
        region = np.zeros(mask.shape, dtype=bool)
        rx0, ry0 = max(ix0, 0), max(iy0, 0)
        rx1, ry1 = min(ix1, mask.shape[1]), min(iy1, mask.shape[0])
        if rx1 > rx0 and ry1 > ry0:
            region[ry0:ry1, rx0:rx1] = True
        inside = int(np.logical_and(mask, region).sum())
        area = max((ix1 - ix0) * (iy1 - iy0), 1)
        foreground_fraction = inside / area
        coverage = inside / total
        if foreground_fraction < 0.60 or not 0.15 <= coverage <= 0.60:
            continue
        found.append(
            {
                "image": crop_square(whole, left, top, side, 224),
                "foreground_fraction": foreground_fraction,
                "coverage": coverage,
                "offset": [int(ox), int(oy)],
            }
        )
    return found


def spin_logits(weight: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Normalized classifier rows dotted with normalized CLS, divided by 0.1."""
    if z.ndim != 2 or weight.ndim != 2 or z.shape[-1] != weight.shape[-1]:
        raise ValueError("the classifier rows and CLS must share the feature width")
    rows = F.normalize(weight, dim=-1)
    return (z @ rows.transpose(0, 1)) / TEMPERATURE


def pair_cross_entropy(logits_left: torch.Tensor, logits_right: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Equal weight on the whole view and the second view."""
    return 0.5 * (F.cross_entropy(logits_left, target) + F.cross_entropy(logits_right, target))


def shift_white(image: np.ndarray, dx: int, dy: int) -> np.ndarray:
    out = np.full_like(image, 255)
    height, width = image.shape[:2]
    source_x = slice(max(0, -dx), min(width, width - dx))
    source_y = slice(max(0, -dy), min(height, height - dy))
    dest_x = slice(max(0, dx), min(width, width + dx))
    dest_y = slice(max(0, dy), min(height, height + dy))
    out[dest_y, dest_x] = image[source_y, source_x]
    return out


def to_tensor(image: Image.Image | np.ndarray) -> torch.Tensor:
    array = np.asarray(image, dtype=np.uint8)
    return torch.from_numpy(np.array(array, copy=True)).permute(2, 0, 1).contiguous()


def load_records() -> dict[str, dict]:
    records = {}
    with RECORDS.open() as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("split") == "train" and row.get("square"):
                records[row["spin_id"]] = row
    return records


def assign_split(records: dict[str, dict]) -> dict:
    spatial = json.loads(SPATIAL.read_text())
    old = json.loads(OLD.read_text())
    old_hold = set(old["holdout_families"])
    old_fit = set(old["fit_families"])
    hold_292 = {row["family"] for row in spatial["hold_rows"]}
    eligible = sorted({row["family"] for row in spatial["train_rows"]} - old_hold - hold_292)
    if len(eligible) != 1171:
        raise RuntimeError(f"expected 1171 eligible families, found {len(eligible)}")
    order = [eligible[int(index)] for index in np.random.default_rng(SEED).permutation(len(eligible))]
    internal_hold = order[:64]
    fit_families = order[64:256]
    spins_for = defaultdict(list)
    for spin_id, family in spatial["spin_family"].items():
        if family in set(fit_families) | set(internal_hold):
            spins_for[family].append(spin_id)
    chosen = {}
    for family in fit_families:
        spins = [spin_id for spin_id in sorted(spins_for[family]) if spin_id in records]
        if spins:
            chosen[family] = spins[0]
    if len(chosen) != 192:
        raise RuntimeError(f"expected 192 fit spins, found {len(chosen)}")
    split = json.loads(SPLIT.read_text())
    listing_of = {spin_id: group["listing_ids"][0] for group in split["groups"] for spin_id in group["spin_ids"]}
    items = load_items()
    checked = {family_key(items[listing_of[spin_id]], spin_id) for spin_id in chosen.values()}
    if checked != set(chosen):
        raise RuntimeError("a selected spin does not have the family key assigned to it")
    official = set()
    for group in split["groups"]:
        if group["split"] not in {"val", "test"}:
            continue
        for spin_id in group["spin_ids"]:
            official.add(family_key(items[group["listing_ids"][0]], spin_id))
    if set(chosen) & official or set(chosen) & old_hold or set(chosen) & hold_292 or set(internal_hold) & official:
        raise RuntimeError("the new split overlaps an excluded evaluation family")
    hold_spins = []
    for family in internal_hold:
        for spin_id in sorted(spins_for[family]):
            if spin_id in records:
                hold_spins.append({"family": family, "spin_id": spin_id, "square": records[spin_id]["square"], "closed": bool(records[spin_id].get("closed_index"))})
    catalog = [row for row in spatial["train_rows"] if row["family"] in set(internal_hold)]
    return {
        "eligible_families": len(eligible),
        "fit_families": fit_families,
        "internal_holdout": internal_hold,
        "chosen": chosen,
        "records": records,
        "old_fit_overlap": sorted(set(fit_families) & old_fit),
        "hold_spins": hold_spins,
        "catalog": catalog,
        "spatial": spatial,
    }


def scan_spin(spin_id: str, record: dict) -> dict:
    square = record["square"]
    closed = bool(record.get("closed_index"))
    digests = []
    views = {}
    occupancies = []
    for azimuth in range(72):
        path = frame_path(spin_id, azimuth)
        if not path.exists():
            continue
        whole, mask, info = fixed_crop(path, square)
        occupancies.append(info["crop_occupancy"])
        if azimuth in ROI_AZIMUTHS or info["canvas_failed"] or info["crop_empty"]:
            continue
        digest = hashlib.md5(np.asarray(whole).tobytes()).hexdigest()
        if digest in digests:
            continue
        digests.append(digest)
        partials = valid_partials(whole, mask)
        views[azimuth] = {"partials": partials, "occupancy": info["crop_occupancy"], "whole": whole, "mask": mask}
    query = next((azimuth for azimuth in sorted(views) if views[azimuth]["partials"]), None)
    donors = []
    if query is not None:
        for azimuth in sorted(views):
            if circular_separation(query, azimuth, closed) < 6 or not views[azimuth]["partials"]:
                continue
            donors.append(azimuth)
            if len(donors) == 4:
                break
    return {"views": views, "valid": query is not None and len(donors) == 4, "occupancies": occupancies}


def usable_pairs(pairs: list, views: dict) -> list[dict]:
    found = []
    for left, right in pairs:
        left, right = int(left), int(right)
        if left not in views or right not in views:
            continue
        sides = []
        if views[left]["partials"]:
            sides.append(0)
        if views[right]["partials"]:
            sides.append(1)
        if sides:
            found.append({"views": [left, right], "partial_sides": sides})
    return found


def prepare() -> None:
    before = guard_mtimes()
    records = load_records()
    assigned = assign_split(records)
    catalog = {row["spin_id"]: row for row in json.loads(PAIRS.read_text())["spins"]}
    valid = {}
    missing_pair = []
    examples = []
    both_sides = 0
    one_side = 0
    for family, spin_id in tqdm(assigned["chosen"].items(), desc="fit spins", total=len(assigned["chosen"])):
        scanned = scan_spin(spin_id, records[spin_id])
        for azimuth, view in scanned["views"].items():
            examples.append((view["occupancy"], spin_id, azimuth, bool(view["partials"])))
        if not scanned["valid"]:
            continue
        row = catalog[spin_id]
        near = usable_pairs(row["near"], scanned["views"])
        mid = usable_pairs(row["mid"], scanned["views"])
        if not near and not mid:
            missing_pair.append(family)
            continue
        both_sides += sum(len(pair["partial_sides"]) == 2 for pair in near + mid)
        one_side += sum(len(pair["partial_sides"]) == 1 for pair in near + mid)
        cache = {}
        for pair in near + mid:
            for azimuth in pair["views"]:
                view = scanned["views"][azimuth]
                cache[f"w{azimuth}"] = np.asarray(view["whole"], dtype=np.uint8)
                if view["partials"]:
                    cache[f"p{azimuth}"] = np.asarray(view["partials"][0]["image"], dtype=np.uint8)
        cache_path = OUT / "cache" / f"{spin_id}.npz"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, **cache)
        valid[family] = {"spin_id": spin_id, "near": near, "mid": mid}
        del scanned
    if len(valid) != 162:
        raise RuntimeError(f"expected the diagnosed 162 families, found {len(valid)}")
    if missing_pair:
        raise RuntimeError(f"{len(missing_pair)} of the 162 families have no usable view pair")
    examples.sort()
    overlay_dir = OUT / "examples"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for name, index in (("lowest", 0), ("median", len(examples) // 2), ("highest", len(examples) - 1)):
        occ, spin_id, azimuth, has_partial = examples[index]
        whole, mask, _info = fixed_crop(frame_path(spin_id, azimuth), records[spin_id]["square"])
        rgb = np.asarray(whole).copy()
        rgb[mask, 0] = np.minimum(255, rgb[mask, 0].astype(np.int16) + 90).astype(np.uint8)
        destination = overlay_dir / f"{name}_mask.jpg"
        Image.fromarray(rgb).save(destination)
        partial = valid_partials(whole, mask)
        if partial:
            partial[0]["image"].save(overlay_dir / f"{name}_partial.jpg")
            whole.save(overlay_dir / f"{name}_whole.jpg")
        saved.append({"name": name, "occupancy": occ, "spin_id": spin_id, "azimuth": azimuth, "has_valid_partial": has_partial or bool(partial), "path": str(destination)})
    manifest = {
        "training_families": len(valid),
        "fit_assigned": 192,
        "internal_holdout_families": assigned["internal_holdout"],
        "fit_overlap_with_previous_masked_center_fit": len(assigned["old_fit_overlap"]),
        "independent_final_validation": False,
        "pairs_with_both_sides_partial": both_sides,
        "pairs_with_one_side_partial": one_side,
        "families": valid,
        "hold_spins": assigned["hold_spins"],
        "catalog": [{key: row[key] for key in ("family", "spin_id", "image_id", "path")} for row in assigned["catalog"]],
        "examples": saved,
        "class_names": sorted(valid),
    }
    write_json(OUT / "manifest.json", manifest)
    assert_guards(before)
    print(json.dumps({"training_families": len(valid), "holdout_families": len(assigned["internal_holdout"]), "holdout_spins": len(assigned["hold_spins"]), "catalog_queries": len(assigned["catalog"]), "both_sides": both_sides, "one_side": one_side, "examples": saved}, indent=2))


def load_manifest() -> dict:
    return json.loads((OUT / "manifest.json").read_text())


def make_batches(manifest: dict) -> list[dict]:
    names = manifest["class_names"]
    families = manifest["families"]
    rng = np.random.default_rng(SEED)
    batches = []
    small = 0
    moderate = 0
    partial_on_left = 0
    for _step in range(STEPS):
        picks = rng.choice(len(names), size=BATCH, replace=False)
        rows = []
        for index in picks:
            family = names[int(index)]
            row = families[family]
            use_small = bool(row["near"]) and (not row["mid"] or float(rng.random()) < 0.8)
            pool = row["near"] if use_small else row["mid"]
            pair = pool[int(rng.integers(len(pool)))]
            side = int(pair["partial_sides"][int(rng.integers(len(pair["partial_sides"])))])
            rows.append({"family": family, "class_index": int(index), "spin_id": row["spin_id"], "views": pair["views"], "partial_side": side, "small": use_small})
            small += int(use_small)
            moderate += int(not use_small)
            partial_on_left += int(side == 0)
        batches.append(rows)
    write_json(OUT / "batches.json", {"steps": STEPS, "batch": BATCH, "small": small, "moderate": moderate, "partial_on_first_view": partial_on_left, "batches": batches})
    return batches


class ViewCache:
    def __init__(self):
        self.loaded = {}

    def get(self, spin_id: str, azimuth: int, kind: str) -> torch.Tensor:
        if spin_id not in self.loaded:
            if len(self.loaded) > 48:
                self.loaded.pop(next(iter(self.loaded)))
            self.loaded[spin_id] = np.load(OUT / "cache" / f"{spin_id}.npz")
        array = self.loaded[spin_id][f"{kind[0]}{azimuth}"]
        return to_tensor(array)


def build_models(n_classes: int, device: torch.device):
    torch.manual_seed(SEED)
    model = LoRAStudent(rank=RANK, alpha=ALPHA, adapted_blocks=ADAPTED_BLOCKS).to(device)
    classifier = nn.Parameter(torch.empty(n_classes, 768, device=device))
    nn.init.normal_(classifier, std=0.02)
    return model, classifier


def run_role(role: str, batches: list[dict], manifest: dict, device: torch.device, init_lora: dict | None) -> dict:
    model, classifier = build_models(len(manifest["class_names"]), device)
    if init_lora is None:
        torch.save(model.lora_state(), OUT / "init_lora.pt")
    else:
        current = model.lora_state()
        for name, value in init_lora.items():
            if not torch.equal(current[name], value):
                raise RuntimeError("the two runs do not share the initial LoRA weights")
    cache = ViewCache()
    lora_params = model.trainable_parameters()
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": LORA_LR, "weight_decay": WEIGHT_DECAY},
            {"params": [classifier], "lr": CLASSIFIER_LR, "weight_decay": WEIGHT_DECAY},
        ]
    )
    model.train()
    history = []
    first = batches[0][0]
    probe = cache.get(first["spin_id"], first["views"][0], "w").unsqueeze(0)
    with torch.no_grad():
        student = F.normalize(model.encode_cls(normalize_uint8(probe, device)), dim=-1)
        frozen = F.normalize(FrozenEncoder("dinov2_vitb14", str(device)).encode(probe), dim=-1).to(device)
    if float((student * frozen).sum()) < 0.999:
        raise RuntimeError("LoRA does not match frozen DINOv2 at initialization")
    del frozen

    def loss_of(batch, update: bool) -> float:
        left = []
        right = []
        target = []
        for row in batch:
            kinds = ["w", "w"]
            if role == "whole_partial":
                kinds[row["partial_side"]] = "p"
            left.append(cache.get(row["spin_id"], row["views"][0], kinds[0]))
            right.append(cache.get(row["spin_id"], row["views"][1], kinds[1]))
            target.append(row["class_index"])
        images = torch.stack(left + right)
        labels = torch.tensor(target, device=device)
        z = F.normalize(model.encode_cls(normalize_uint8(images, device)), dim=-1)
        logits = spin_logits(classifier, z)
        loss = pair_cross_entropy(logits[:BATCH], logits[BATCH:], labels)
        if update:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params + [classifier], CLIP)
            optimizer.step()
        return float(loss.detach())

    with torch.no_grad():
        history.append({"step": 0, "loss": loss_of(batches[0], False)})
    for step, batch in enumerate(tqdm(batches, desc=role, unit="update"), start=1):
        value = loss_of(batch, True)
        history.append({"step": step, "loss": value})
        if not np.isfinite(value):
            raise RuntimeError(f"{role} loss is not finite at step {step}")
        if step in {250, 500}:
            torch.save({"lora": model.lora_state(), "step": step, "role": role, "rank": RANK, "alpha": ALPHA, "adapted_blocks": ADAPTED_BLOCKS}, OUT / f"{role}_step{step}.pt")
    if len(history) != STEPS + 1:
        raise RuntimeError("the update count is not 500")
    with (OUT / f"{role}_history.jsonl").open("w") as handle:
        for row in history:
            handle.write(json.dumps(row) + "\n")
    del model, classifier
    torch.cuda.empty_cache()
    return {str(step): next(row["loss"] for row in history if row["step"] == step) for step in (0, 50, 250, 500)}


def train() -> None:
    before = guard_mtimes()
    manifest = load_manifest()
    if len(manifest["class_names"]) != 162:
        raise RuntimeError("training must use the 162 diagnosed families")
    batches = make_batches(manifest)
    device = torch.device(DEVICE)
    partial_loss = run_role("whole_partial", batches, manifest, device, None)
    init_lora = torch.load(OUT / "init_lora.pt", map_location="cpu", weights_only=True)
    whole_loss = run_role("whole_whole", batches, manifest, device, init_lora)
    summary = json.loads((OUT / "batches.json").read_text())
    write_json(OUT / "train.json", {"whole_partial": partial_loss, "whole_whole": whole_loss, "small_pairs": summary["small"], "moderate_pairs": summary["moderate"], "partial_on_first_view": summary["partial_on_first_view"], "updates_per_model": STEPS})
    assert_guards(before)
    print(json.dumps({"whole_partial": partial_loss, "whole_whole": whole_loss, "small": summary["small"], "moderate": summary["moderate"]}, indent=2))


def official_crop(spin_id: str, azimuth: int, square: list[float]) -> np.ndarray:
    whole, _mask, _info = fixed_crop(frame_path(spin_id, azimuth), square)
    return np.asarray(whole, dtype=np.uint8)


def catalog_canvas(path: str) -> np.ndarray:
    with Image.open(path) as image:
        canvas = fit_white_canvas(image.convert("RGB"))
    return np.asarray(canvas.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8)


def encode_numpy(encode, images: list[np.ndarray]) -> np.ndarray:
    tensor = torch.stack([to_tensor(image) for image in images])
    rows = []
    for start in range(0, len(tensor), 64):
        rows.append(encode(tensor[start : start + 64]).float().cpu())
    return F.normalize(torch.cat(rows), dim=-1).numpy()


def uniform_average(encode, images: list[np.ndarray]) -> np.ndarray:
    shifted = []
    for image in images:
        for dx, dy in SHIFTS:
            shifted.append(shift_white(image, dx, dy))
    encoded = encode_numpy(encode, shifted).reshape(len(images), len(SHIFTS), 768)
    mean = encoded.mean(axis=1)
    return mean / np.linalg.norm(mean, axis=1, keepdims=True)


def retrieval(query: np.ndarray, gallery: np.ndarray, query_spin, gallery_spin, query_family, gallery_family):
    groups = defaultdict(list)
    for index, spin_id in enumerate(gallery_spin):
        groups[spin_id].append(index)
    banks = {spin_id: gallery[indexes] for spin_id, indexes in groups.items()}
    family_of = {spin_id: gallery_family[indexes[0]] for spin_id, indexes in groups.items()}
    average_precision = []
    hits = []
    margins = []
    for index, spin_id in enumerate(query_spin):
        vector = query[index]
        own = float((banks[spin_id] @ vector).max())
        negative = max(float((bank @ vector).max()) for other, bank in banks.items() if family_of[other] != query_family[index])
        ranked_ahead = sum(float((bank @ vector).max()) > own for other, bank in banks.items() if family_of[other] != query_family[index])
        average_precision.append(1.0 / (ranked_ahead + 1))
        hits.append(float(ranked_ahead == 0))
        margins.append(own - negative)
    return np.asarray(average_precision), np.asarray(hits), np.asarray(margins)


def geometry(vectors_by_spin: dict, frame_meta: dict, closed: dict) -> dict:
    flat = np.concatenate([np.stack([vectors_by_spin[spin_id][azimuth] for azimuth in sorted(frame_meta[spin_id])]) for spin_id in frame_meta])
    stats = collapse_stats(flat)
    distances = {}
    labels = {}
    for steps, name in ((1, "d5"), (18, "d90")):
        values, pair_labels = [], []
        for spin_id, by_az in frame_meta.items():
            azimuths = sorted(by_az)
            for left, right in angle_pairs(azimuths, closed[spin_id], steps):
                values.append(1.0 - float(np.dot(vectors_by_spin[spin_id][left], vectors_by_spin[spin_id][right])))
                pair_labels.append(by_az[azimuths[0]]["family"])
        array = np.asarray(values, dtype=np.float64)
        distances[name] = {"n": int(array.size), "mean": float(array.mean()), "p95": float(np.quantile(array, 0.95)) if name == "d5" else None, "values": array, "labels": pair_labels}
    return {
        "d5": distances["d5"]["mean"],
        "d5_p95": distances["d5"]["p95"],
        "d5_n": distances["d5"]["n"],
        "d90": distances["d90"]["mean"],
        "d90_n": distances["d90"]["n"],
        "rank": stats["normalized_effective_rank"],
        "variance": stats["mean_variance"],
        "_d5_values": distances["d5"]["values"],
        "_d5_labels": distances["d5"]["labels"],
        "_d90_values": distances["d90"]["values"],
        "_d90_labels": distances["d90"]["labels"],
    }


def pack_vectors(matrix: np.ndarray, order: list[tuple[str, int]], meta: dict) -> dict:
    packed = defaultdict(dict)
    for vector, (spin_id, azimuth) in zip(matrix, order):
        packed[spin_id][azimuth] = vector
    if set(packed) != set(meta):
        raise RuntimeError("an evaluation spin is missing")
    return packed


def score_method(name: str, matrix: np.ndarray, query: np.ndarray, order, meta, closed, query_spins, query_families, gallery_spins, gallery_families, frozen_geometry, frozen_retrieval) -> dict:
    packed = pack_vectors(matrix, order, meta)
    geo = geometry(packed, meta, closed)
    ap, hit, margin = retrieval(query, matrix, query_spins, gallery_spins, query_families, gallery_families)
    rng = np.random.default_rng(SEED)
    compared = {
        "d5": geo["d5"],
        "d5_p95": geo["d5_p95"],
        "d5_n": geo["d5_n"],
        "d90": geo["d90"],
        "d90_n": geo["d90_n"],
        "rank": geo["rank"],
        "variance": geo["variance"],
        "map": float(ap.mean()),
        "recall_at_1": float(hit.mean()),
        "margin": float(margin.mean()),
        "forwards_per_image": 5 if name == "uniform_5view" else 1,
    }
    if frozen_geometry is not None:
        compared["d5_relative_reduction"] = (frozen_geometry["d5"] - geo["d5"]) / frozen_geometry["d5"]
        compared["d90_ratio"] = geo["d90"] / frozen_geometry["d90"]
        compared["d90_relative_reduction"] = (frozen_geometry["d90"] - geo["d90"]) / frozen_geometry["d90"]
        compared["rank_fraction_of_frozen"] = geo["rank"] / frozen_geometry["rank"]
        compared["variance_fraction_of_frozen"] = geo["variance"] / frozen_geometry["variance"]
        compared["d5_family_delta"] = family_mean_delta(frozen_geometry["_d5_values"], geo["_d5_values"], geo["_d5_labels"], rng)
        compared["d90_family_delta"] = family_mean_delta(frozen_geometry["_d90_values"], geo["_d90_values"], geo["_d90_labels"], np.random.default_rng(SEED))
        compared["map_delta_vs_frozen"] = family_mean_delta(frozen_retrieval[0], ap, query_families, np.random.default_rng(SEED))
        compared["recall_delta_vs_frozen"] = family_mean_delta(frozen_retrieval[1], hit, query_families, np.random.default_rng(SEED))
        compared["margin_delta_vs_frozen"] = family_mean_delta(frozen_retrieval[2], margin, query_families, np.random.default_rng(SEED))
        frozen_hit = frozen_retrieval[1]
        compared["rank1_corrected"] = int(np.sum((hit == 1) & (frozen_hit == 0)))
        compared["rank1_worsened"] = int(np.sum((hit == 0) & (frozen_hit == 1)))
    return compared, (ap, hit, margin), geo


def evaluate() -> None:
    before = guard_mtimes()
    manifest = load_manifest()
    meta = defaultdict(dict)
    closed = {}
    images = []
    order = []
    for row in manifest["hold_spins"]:
        closed[row["spin_id"]] = bool(row["closed"])
        for azimuth in range(72):
            if azimuth in ROI_AZIMUTHS or not frame_path(row["spin_id"], azimuth).exists():
                continue
            images.append(official_crop(row["spin_id"], azimuth, row["square"]))
            order.append((row["spin_id"], azimuth))
            meta[row["spin_id"]][azimuth] = {"family": row["family"]}
    queries = []
    query_spins = []
    query_families = []
    for row in manifest["catalog"]:
        if row["spin_id"] not in meta or not Path(row["path"]).exists():
            continue
        queries.append(catalog_canvas(row["path"]))
        query_spins.append(row["spin_id"])
        query_families.append(row["family"])
    gallery_spins = [spin_id for spin_id, _azimuth in order]
    gallery_families = [meta[spin_id][azimuth]["family"] for spin_id, azimuth in order]
    device = torch.device(DEVICE)
    frozen_encoder = FrozenEncoder("dinov2_vitb14", str(device))

    def encode_frozen(batch):
        return frozen_encoder.encode(batch, batch_size=64)

    frozen_matrix = encode_numpy(encode_frozen, images)
    uniform_matrix = uniform_average(encode_frozen, images)
    frozen_query = encode_numpy(encode_frozen, queries)
    uniform_query = uniform_average(encode_frozen, queries)
    del frozen_encoder
    torch.cuda.empty_cache()
    frozen_score, frozen_retrieval, frozen_geometry = score_method("frozen", frozen_matrix, frozen_query, order, meta, closed, query_spins, query_families, gallery_spins, gallery_families, None, None)
    uniform_score, uniform_retrieval, _uniform_geometry = score_method("uniform_5view", uniform_matrix, uniform_query, order, meta, closed, query_spins, query_families, gallery_spins, gallery_families, frozen_geometry, frozen_retrieval)
    learned = {}
    learned_retrieval = {}
    for role in ("whole_partial", "whole_whole"):
        model, _classifier = build_models(len(manifest["class_names"]), device)
        for step in (250, 500):
            state = torch.load(OUT / f"{role}_step{step}.pt", map_location="cpu", weights_only=False)
            model.load_lora_state(state["lora"])
            model.eval()

            def encode_learned(batch, model=model):
                return model.encode_cls(normalize_uint8(batch, device))

            with torch.no_grad():
                matrix = encode_numpy(encode_learned, images)
                query = encode_numpy(encode_learned, queries)
            scored, retrieved, _geo = score_method(role, matrix, query, order, meta, closed, query_spins, query_families, gallery_spins, gallery_families, frozen_geometry, frozen_retrieval)
            if step == 500:
                learned_retrieval[role] = retrieved
            learned[f"{role}_step{step}"] = {key: value for key, value in scored.items() if not key.startswith("_")}
        del model
        torch.cuda.empty_cache()
    partial = learned["whole_partial_step500"]
    whole = learned["whole_whole_step500"]
    partial_vs_whole = {
        "map": family_mean_delta(learned_retrieval["whole_whole"][0], learned_retrieval["whole_partial"][0], query_families, np.random.default_rng(SEED)),
        "recall_at_1": family_mean_delta(learned_retrieval["whole_whole"][1], learned_retrieval["whole_partial"][1], query_families, np.random.default_rng(SEED)),
        "margin": family_mean_delta(learned_retrieval["whole_whole"][2], learned_retrieval["whole_partial"][2], query_families, np.random.default_rng(SEED)),
    }
    geometry_ok = (
        partial["d5_relative_reduction"] >= 0.05
        and 0.90 <= partial["d90_ratio"] <= 1.10
        and partial["d5_relative_reduction"] > partial["d90_relative_reduction"]
        and partial["rank_fraction_of_frozen"] >= 0.90
        and partial["variance_fraction_of_frozen"] >= 0.90
    )
    retrieval_worsened = partial["map_delta_vs_frozen"]["entirely_negative"] or partial["recall_delta_vs_frozen"]["entirely_negative"]
    added_value = partial_vs_whole["map"]["entirely_positive"]
    report = {
        "training": True,
        "official_eval": False,
        "checkpoint": "step 500",
        "holdout_families": len(manifest["internal_holdout_families"]),
        "holdout_spins": len(manifest["hold_spins"]),
        "holdout_frames": len(images),
        "catalog_queries": len(queries),
        "fit_overlap_with_previous_fit": manifest["fit_overlap_with_previous_masked_center_fit"],
        "independent_final_validation": False,
        "frozen": {key: value for key, value in frozen_score.items() if not key.startswith("_")},
        "uniform_5view": {key: value for key, value in uniform_score.items() if not key.startswith("_")},
        "learned": learned,
        "whole_partial_minus_whole_whole": partial_vs_whole,
        "inference_forwards": {"frozen": 1, "whole_whole": 1, "whole_partial": 1, "uniform_5view": 5},
        "geometry_gate": geometry_ok,
        "retrieval_worsened_vs_frozen": retrieval_worsened,
        "partial_adds_retrieval_value": added_value,
        "open_official_eval": bool(geometry_ok and not retrieval_worsened and added_value),
    }
    write_json(OUT / "comparison.json", report)
    assert_guards(before)
    print(json.dumps({"open_official_eval": report["open_official_eval"], "partial_d5": partial["d5_relative_reduction"], "partial_map": partial["map_delta_vs_frozen"], "added": partial_vs_whole["map"]}, indent=2))


def main() -> None:
    command = sys.argv[1]
    if command == "prepare":
        prepare()
    elif command == "train":
        train()
    elif command == "eval":
        evaluate()
    else:
        raise RuntimeError("use prepare, train, or eval")


if __name__ == "__main__":
    main()
