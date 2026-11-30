"""Follow-up checks on the existing uCO3D pilot clips.

Compares the Stage 1 sequence ROI with a valid-mask ROI and a stable
object-centered crop, reruns the same pair rules at several time intervals,
and compares frozen DINOv2 features of object crops and background crops.

Does not change eligibility thresholds, does not read the test split, and
does not train.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uco3d_feasibility_pilot as base

OUT = base.OUT
FIG = OUT / "figures_followup"
CACHE = base.CACHE
DELTAS = (0.1, 0.2, 0.4, 0.8)
TOL_S = 0.04
AREA_LO = 0.5
AREA_HI = 2.0
SHOW = (
    "106-8669-4888",
    "79-79754-39110",
    "63250-32237-12950",
    "112-11595-85291",
    "33-85516-58980",
    "1-43472-29312",
)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_samples(rgb_path: Path, mask_path: Path):
    capture = cv2.VideoCapture(str(rgb_path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    n_rgb = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    capture.release()
    duration = n_rgb / fps if fps else 0.0
    indices = []
    for stamp in np.arange(0, max(duration - 1 / fps, 0), 0.1):
        index = int(np.clip(np.rint(stamp * fps), 0, max(n_rgb - 1, 0)))
        if not indices or index != indices[-1]:
            indices.append(index)
    rgb_frames, _, _ = base.read_selected(rgb_path, set(indices), masks=False)
    mask_frames, _, _ = base.read_selected(mask_path, set(indices), masks=True)
    times, grays, masks, boxes, areas = [], [], [], [], []
    for index in indices:
        if index not in rgb_frames or index not in mask_frames:
            continue
        mask = mask_frames[index]
        box = base.mask_box(mask)
        times.append(index / fps)
        grays.append(cv2.cvtColor(rgb_frames[index], cv2.COLOR_RGB2GRAY))
        masks.append(mask)
        boxes.append(box)
        areas.append(int((mask > 127).sum()) if box is not None else 0)
    return {
        "fps": fps,
        "n_rgb": n_rgb,
        "duration": duration,
        "indices": indices,
        "times": np.array(times, dtype=np.float64),
        "grays": grays,
        "masks": masks,
        "boxes": boxes,
        "areas": np.array(areas, dtype=np.float64),
        "rgb_paths": (rgb_path, mask_path),
    }


def screen_masks(boxes, areas):
    nonempty = areas > 0
    if nonempty.sum() < 5:
        return np.zeros(len(areas), dtype=bool), {"area_outlier": 0, "isolated_jump": 0, "empty": int((~nonempty).sum())}
    median_area = float(np.median(areas[nonempty]))
    area_ok = nonempty & (areas >= AREA_LO * median_area) & (areas <= AREA_HI * median_area)
    isolated = np.zeros(len(boxes), dtype=bool)
    for i, box in enumerate(boxes):
        if box is None:
            continue
        neighbors = []
        for j in (i - 1, i + 1):
            if 0 <= j < len(boxes) and boxes[j] is not None:
                neighbors.append(base._iou(box, boxes[j]))
        if len(neighbors) >= 2 and max(neighbors) < 0.1:
            isolated[i] = True
    valid = area_ok & ~isolated
    return valid, {
        "area_outlier": int((nonempty & ~area_ok).sum()),
        "isolated_jump": int(isolated.sum()),
        "empty": int((~nonempty).sum()),
        "median_area": median_area,
    }


def square_from_boxes(boxes):
    return base.square_roi(boxes, expand=0.10)


def centered_roi(boxes):
    longs = [max(box[2] - box[0], box[3] - box[1]) for box in boxes]
    centers = np.array([[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2] for box in boxes], dtype=np.float64)
    side = max(float(np.median(longs)) * 1.2, 2.0)
    center = np.median(centers, axis=0)
    return float(center[0] - side / 2), float(center[1] - side / 2), side


def outside_fraction(left, top, side, width, height):
    overlap_w = max(0.0, min(left + side, width) - max(left, 0.0))
    overlap_h = max(0.0, min(top + side, height) - max(top, 0.0))
    return float(1.0 - (overlap_w * overlap_h) / (side * side))


def crop_stats(sample, valid, roi):
    left, top, side = roi
    height, width = sample["masks"][0].shape[:2]
    occupancies, truncations, shorts, centers = [], [], [], []
    for mask, box, keep in zip(sample["masks"], sample["boxes"], valid):
        if not keep or box is None:
            occupancies.append(0.0)
            truncations.append(1.0)
            continue
        cropped = base.crop_replicate(mask, left, top, side)
        mask_224 = cv2.resize(cropped, (224, 224), interpolation=cv2.INTER_NEAREST)
        occupancies.append(float((mask_224 > 127).mean()))
        ys, xs = np.where(mask > 127)
        inside = (xs >= left) & (xs < left + side) & (ys >= top) & (ys < top + side)
        truncations.append(float(1.0 - inside.mean()) if len(xs) else 1.0)
        shorts.append(min(box[2] - box[0], box[3] - box[1]) * 224.0 / side)
        centers.append((((box[0] + box[2]) / 2 - left) / side * 224, ((box[1] + box[3]) / 2 - top) / side * 224))
    occ = np.array(occupancies)
    trunc = np.array(truncations)
    center_std = None
    if len(centers) >= 2:
        arr = np.array(centers)
        center_std = float(np.mean(arr.std(axis=0)))
    kept = valid & np.array([box is not None for box in sample["boxes"]])
    return {
        "median_occupancy": float(np.median(occ[kept])) if kept.any() else 0.0,
        "frac_occupancy_ge_5": float((occ[kept] >= base.MIN_OCCUPANCY).mean()) if kept.any() else 0.0,
        "median_bg_ratio": float(1.0 - np.median(occ[kept])) if kept.any() else 1.0,
        "median_truncation": float(np.median(trunc[kept])) if kept.any() else 1.0,
        "frac_truncation_gt_10": float((trunc[kept] > 0.10).mean()) if kept.any() else 1.0,
        "median_short_px_224": float(np.median(shorts)) if shorts else 0.0,
        "object_center_std_224": center_std,
        "roi_outside_fraction": outside_fraction(left, top, side, width, height),
        "window_jitter_px": 0.0,
        "n_valid_frames": int(kept.sum()),
        "occupancy": occ,
    }


def match_offset(times, i, delta):
    target = times[i] + delta
    j = int(np.searchsorted(times, target))
    best, best_gap = None, TOL_S
    for cand in (j - 1, j):
        if cand <= i or cand >= len(times):
            continue
        gap = abs(float(times[cand] - target))
        if gap <= best_gap:
            best, best_gap = cand, gap
    return best


def flow_status(sample, i, j, cache):
    key = (i, j)
    if key in cache:
        return cache[key]
    box_a, box_b = sample["boxes"][i], sample["boxes"][j]
    if box_a is None or box_b is None:
        cache[key] = ("nobox", None)
        return cache[key]
    if base._iou(box_a, box_b) < 0.15:
        cache[key] = ("low_iou", None)
        return cache[key]
    value, _, _ = base.flow_pair(sample["grays"][i], sample["grays"][j], sample["masks"][i], sample["masks"][j], box_a)
    cache[key] = ("ok", value) if value is not None else ("flow_fail", None)
    return cache[key]


def score_crop(sample, valid, occupancy, delta, cache):
    times = sample["times"]
    counts = {name: 0 for name in ("time_miss_skipped", "mask", "low_iou", "flow_fail", "low_occ", "near_static", "small", "moderate", "high")}
    pairs = []
    for i in range(len(times)):
        j = match_offset(times, i, delta)
        if j is None:
            continue
        pairs.append((i, j))
        if not (valid[i] and valid[j] and sample["boxes"][i] is not None and sample["boxes"][j] is not None):
            counts["mask"] += 1
            continue
        status, value = flow_status(sample, i, j, cache)
        if status != "ok":
            counts[status if status != "nobox" else "mask"] += 1
            continue
        if occupancy[i] < base.MIN_OCCUPANCY or occupancy[j] < base.MIN_OCCUPANCY:
            counts["low_occ"] += 1
            continue
        counts[base.bin_name(value)] += 1
    triplets = 0
    for i, j in pairs:
        k = match_offset(times, j, delta)
        if k is None:
            continue
        if not (valid[i] and valid[j] and valid[k]):
            continue
        if occupancy[i] < base.MIN_OCCUPANCY or occupancy[j] < base.MIN_OCCUPANCY or occupancy[k] < base.MIN_OCCUPANCY:
            continue
        left, right = flow_status(sample, i, j, cache), flow_status(sample, j, k, cache)
        if left[0] == "ok" and right[0] == "ok":
            triplets += 1
    eligible = counts["small"] >= 40 and triplets >= 10
    reason = "pass" if eligible else dominant_failure(counts, triplets)
    return {
        "delta_s": delta,
        "matched_pairs": len(pairs),
        "counts": counts,
        "triplets": triplets,
        "eligible": eligible,
        "failure": reason,
    }


def dominant_failure(counts, triplets):
    if counts["small"] >= 40 and triplets < 10:
        return "too_few_triplets"
    ordered = ("low_occ", "near_static", "mask", "low_iou", "flow_fail", "high", "moderate")
    return max(ordered, key=lambda name: counts[name])


def decompose(sample, valid):
    boxes = [box for box, keep in zip(sample["boxes"], valid) if keep and box is not None]
    if len(boxes) < 5:
        return None
    areas = []
    fills, longs, shorts, centers = [], [], [], []
    for box, mask, keep in zip(sample["boxes"], sample["masks"], valid):
        if not keep or box is None:
            continue
        area = float((mask > 127).sum())
        box_area = max((box[2] - box[0]) * (box[3] - box[1]), 1.0)
        areas.append(area)
        fills.append(area / box_area)
        longs.append(max(box[2] - box[0], box[3] - box[1]))
        shorts.append(min(box[2] - box[0], box[3] - box[1]))
        centers.append(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
    union = square_from_boxes(boxes)
    center = centered_roi(boxes)
    center_arr = np.array(centers)
    median_center = np.median(center_arr, axis=0)
    radius = np.hypot(center_arr[:, 0] - median_center[0], center_arr[:, 1] - median_center[1])
    raw_centers = np.array([[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2] for box in boxes])
    return {
        "median_fill": float(np.median(fills)),
        "median_short_px": float(np.median(shorts)),
        "median_long_px": float(np.median(longs)),
        "union_side_px": float(union[2]),
        "centered_side_px": float(center[2]),
        "union_over_centered": float(union[2] / center[2]),
        "median_center_radius_over_centered_side": float(np.median(radius) / center[2]),
        "p90_center_radius_over_centered_side": float(np.percentile(radius, 90) / center[2]),
        "per_frame_center_std_px": float(np.mean(raw_centers.std(axis=0))),
        "union_roi": union,
        "centered_roi": center,
    }


def largest_background_square(box, width, height):
    x0, y0, x1, y1 = box
    longer = max(x1 - x0, y1 - y0, 1.0)
    pad = 0.1 * longer
    x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    slabs = []
    if x0 >= 96:
        side = min(x0, height)
        slabs.append((0.0, max(0.0, (height - side) / 2), side))
    if width - x1 >= 96:
        side = min(width - x1, height)
        slabs.append((width - side, max(0.0, (height - side) / 2), side))
    if y0 >= 96:
        side = min(y0, width)
        slabs.append((max(0.0, (width - side) / 2), 0.0, side))
    if height - y1 >= 96:
        side = min(height - y1, width)
        slabs.append((max(0.0, (width - side) / 2), height - side, side))
    if not slabs:
        return None
    return max(slabs, key=lambda item: item[2])


def resize_224(image):
    return np.asarray(Image.fromarray(image).resize((224, 224), Image.Resampling.BICUBIC))


def read_rgb_index(path, index):
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def fit_tile(image, box=224):
    pic = Image.fromarray(image.astype(np.uint8))
    pic.thumbnail((box, box))
    canvas = Image.new("RGB", (box, box), (0, 0, 0))
    canvas.paste(pic, ((box - pic.width) // 2, (box - pic.height) // 2))
    return canvas


def render_sheet(record, sample, rois, path: Path):
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    picks = np.linspace(0, len(sample["times"]) - 1, 4).astype(int)
    rgb_path = sample["rgb_paths"][0]
    frames = []
    for pick in picks:
        image = read_rgb_index(rgb_path, sample["indices"][pick])
        frames.append(image)
    rows = []
    originals = []
    for image, pick in zip(frames, picks):
        if image is None:
            originals.append(np.zeros((224, 224, 3), dtype=np.uint8))
            continue
        drawn = image.copy()
        left, top, side = rois["protocol"]
        cv2.rectangle(drawn, (int(left), int(top)), (int(left + side), int(top + side)), (80, 220, 120), 6)
        left, top, side = rois["centered"]
        cv2.rectangle(drawn, (int(left), int(top)), (int(left + side), int(top + side)), (240, 170, 60), 6)
        originals.append(np.asarray(fit_tile(drawn)))
    rows.append(("original + ROI", originals))
    for label, key in (("protocol ROI", "protocol"), ("valid-mask ROI", "valid_mask"), ("object-centered", "centered")):
        tiles = []
        left, top, side = rois[key]
        for image in frames:
            if image is None:
                tiles.append(np.zeros((224, 224, 3), dtype=np.uint8))
            else:
                tiles.append(resize_224(base.crop_replicate(image, left, top, side)))
        rows.append((label, tiles))
    bg_tiles = []
    height, width = sample["masks"][0].shape[:2]
    for image, pick in zip(frames, picks):
        box = sample["boxes"][pick]
        if image is None or box is None:
            bg_tiles.append(np.zeros((224, 224, 3), dtype=np.uint8))
            continue
        square = largest_background_square(box, width, height)
        if square is None:
            bg_tiles.append(np.full((224, 224, 3), 40, dtype=np.uint8))
        else:
            left, top, side = square
            bg_tiles.append(resize_224(base.crop_replicate(image, left, top, side)))
    rows.append(("background only", bg_tiles))
    width_px = 980
    bands = []
    title = Image.new("RGB", (width_px, 34), (24, 24, 24))
    draw = ImageDraw.Draw(title)
    draw.text((10, 8), f"{record['category']}  {record['sequence']}", font=font, fill=(235, 235, 235))
    bands.append(title)
    for label, tiles in rows:
        band = Image.new("RGB", (width_px, 228), (24, 24, 24))
        draw = ImageDraw.Draw(band)
        draw.text((8, 4), label, font=font, fill=(190, 190, 190))
        x = 8
        for tile in tiles:
            band.paste(Image.fromarray(tile), (x, 26))
            x += 232
        bands.append(band)
    sheet = Image.new("RGB", (width_px, sum(band.height for band in bands)), (24, 24, 24))
    y = 0
    for band in bands:
        sheet.paste(band, (0, y))
        y += band.height
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def embed_images(model, images):
    tensors = []
    for image in images:
        array = image.astype(np.float32) / 255.0
        array = (array - MEAN) / STD
        tensors.append(torch.from_numpy(array).permute(2, 0, 1))
    outputs = []
    with torch.no_grad():
        for start in range(0, len(tensors), 32):
            batch = torch.stack(tensors[start : start + 32]).cuda()
            feat = model(batch)
            feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            outputs.append(feat.cpu().numpy())
    return np.concatenate(outputs, axis=0)


def rank_retrieval(features):
    """features: [n, 2, d] gallery frame 0, query frame 1."""
    gallery = features[:, 0, :]
    query = features[:, 1, :]
    scores = query @ gallery.T
    hits, margins = 0, []
    for i in range(len(features)):
        order = np.argsort(-scores[i])
        hits += int(order[0] == i)
        others = np.delete(scores[i], i)
        margins.append(float(scores[i, i] - others.max()))
    return {"n": int(len(features)), "rank1": int(hits), "median_margin": float(np.median(margins)), "median_same": float(np.median(np.diag(scores))), "median_cross": float(np.median(scores[~np.eye(len(features), dtype=bool)]))}


def chart(path, categories, labels, matrix, title):
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    cell_w, cell_h = 150, 36
    image = Image.new("RGB", (cell_w * (len(labels) + 1), cell_h * (len(categories) + 2)), (250, 250, 250))
    draw = ImageDraw.Draw(image)
    draw.text((8, 8), title, font=font, fill=(20, 20, 20))
    for col, label in enumerate(labels):
        draw.text((cell_w * (col + 1) + 8, cell_h), label, font=font, fill=(40, 40, 40))
    for row, category in enumerate(categories):
        draw.text((8, cell_h * (row + 2) + 8), category, font=font, fill=(20, 20, 20))
        for col, value in enumerate(matrix[row]):
            shade = int(255 - max(0.0, min(1.0, value)) * 160)
            x0 = cell_w * (col + 1)
            y0 = cell_h * (row + 2)
            draw.rectangle((x0 + 4, y0 + 4, x0 + cell_w - 4, y0 + cell_h - 4), fill=(shade, shade, 255))
            draw.text((x0 + 12, y0 + 8), f"{value:.2f}", font=font, fill=(10, 10, 10))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def public_crop(stats):
    return {key: value for key, value in stats.items() if key != "occupancy"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[1:])
    stats = json.loads((OUT / "stats.json").read_text())
    by_seq = {item["sequence"]: item for item in stats["pilot_results"]}
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
    model.eval().cuda()
    records = []
    dino_pack = []
    for seq in stats["pilot_sequences"]:
        if only and seq not in only:
            continue
        meta = by_seq[seq]
        print("load", seq, flush=True)
        sample = load_samples(CACHE / "clips" / seq / "rgb.mp4", CACHE / "clips" / seq / "mask.mkv")
        valid, screen = screen_masks(sample["boxes"], sample["areas"])
        raw_valid = np.array([box is not None for box in sample["boxes"]])
        parts = decompose(sample, raw_valid)
        screened_parts = decompose(sample, valid)
        if parts is None:
            records.append({"sequence": seq, "category": meta["category"], "error": "too few masks"})
            continue
        rois = {
            "protocol": parts["union_roi"],
            "valid_mask": screened_parts["union_roi"] if screened_parts else parts["union_roi"],
            "centered": screened_parts["centered_roi"] if screened_parts else parts["centered_roi"],
        }
        crop_valid = {"protocol": raw_valid, "valid_mask": valid, "centered": valid}
        crop_numbers = {}
        cache = {}
        temporal = {}
        for name in ("protocol", "valid_mask", "centered"):
            numbers = crop_stats(sample, crop_valid[name], rois[name])
            temporal[name] = {}
            for delta in DELTAS:
                temporal[name][str(delta)] = score_crop(sample, crop_valid[name], numbers["occupancy"], delta, cache)
            crop_numbers[name] = public_crop(numbers)
        if seq in SHOW or not only:
            if seq in SHOW:
                render_sheet({"category": meta["category"], "sequence": seq}, sample, rois, FIG / f"{meta['category']}_{seq}.png")
        picks = np.linspace(0, len(sample["times"]) - 1, 4).astype(int)
        height, width = sample["masks"][0].shape[:2]
        frame_images = {"protocol": [], "centered": [], "background": [], "ok": []}
        for pick in picks:
            image = read_rgb_index(sample["rgb_paths"][0], sample["indices"][pick])
            box = sample["boxes"][pick]
            if image is None or box is None:
                frame_images["ok"].append(False)
                continue
            frame_images["ok"].append(True)
            for name in ("protocol", "centered"):
                left, top, side = rois[name]
                frame_images[name].append(resize_224(base.crop_replicate(image, left, top, side)))
            square = largest_background_square(box, width, height)
            if square is None:
                frame_images["background"].append(None)
            else:
                left, top, side = square
                frame_images["background"].append(resize_224(base.crop_replicate(image, left, top, side)))
        dino_pack.append({"sequence": seq, "category": meta["category"], "frames": frame_images})
        nonempty = sample["areas"] > 0
        fills = []
        for box, area in zip(sample["boxes"], sample["areas"]):
            if box is None:
                continue
            fills.append(area / max((box[2] - box[0]) * (box[3] - box[1]), 1.0))
        record = {
            "sequence": seq,
            "category": meta["category"],
            "n_samples": len(sample["times"]),
            "duration_s": sample["duration"],
            "mask_screen": screen,
            "valid_mask_fraction": float(valid.mean()),
            "decomposition": {key: value for key, value in parts.items() if not key.endswith("roi")},
            "crops": crop_numbers,
            "temporal": temporal,
            "per_frame_center_std_px": parts["per_frame_center_std_px"],
            "median_fill": float(np.median(fills)) if fills else None,
        }
        records.append(record)
        print(
            seq,
            "union/centered",
            round(parts["union_over_centered"], 2),
            "occ",
            round(crop_numbers["protocol"]["median_occupancy"], 3),
            round(crop_numbers["valid_mask"]["median_occupancy"], 3),
            round(crop_numbers["centered"]["median_occupancy"], 3),
            "pass0.1",
            temporal["protocol"]["0.1"]["eligible"],
            temporal["valid_mask"]["0.1"]["eligible"],
            temporal["centered"]["0.1"]["eligible"],
            flush=True,
        )
        del sample

    print("dino", len(dino_pack), flush=True)
    background = dino_report(model, dino_pack)
    summary = {
        "rules": {
            "occupancy_min": base.MIN_OCCUPANCY,
            "bins": {"near_static_lt": base.BIN_STATIC, "small_lt": base.BIN_SMALL, "moderate_lt": base.BIN_MODERATE},
            "min_small_pairs": 40,
            "min_triplets": 10,
            "time_tolerance_s": TOL_S,
            "box_iou_min_for_flow": 0.15,
            "mask_area_keep_relative_to_median": [AREA_LO, AREA_HI],
            "note": "Thresholds are the first pilot's proposed rules. They were not relaxed. Delta and bin edges are not frozen.",
        },
        "sequences": records,
        "background_dinov2": background,
    }
    (OUT / "followup_stats.json").write_text(json.dumps(summary, indent=2))
    write_charts(records)
    print("wrote", OUT / "followup_stats.json")


def dino_report(model, pack):
    images, index = [], []
    for item_i, item in enumerate(pack):
        n = len(item["frames"]["ok"])
        for frame_i in range(n):
            if not item["frames"]["ok"][frame_i]:
                continue
            for kind in ("protocol", "centered", "background"):
                image = item["frames"][kind][frame_i]
                if image is None:
                    continue
                index.append((item_i, frame_i, kind))
                images.append(image)
    if len(images) < 4:
        return {"error": "too few images"}
    feats = embed_images(model, images)
    lookup = {key: feats[i] for i, key in enumerate(index)}
    per_seq = []
    obj_pairs, bg_pairs = [], []
    for item_i, item in enumerate(pack):
        ok = [i for i, flag in enumerate(item["frames"]["ok"]) if flag and (item_i, i, "protocol") in lookup]
        if len(ok) < 2:
            continue
        a, b = ok[0], ok[min(2, len(ok) - 1)]
        bg_frames = [i for i in ok if (item_i, i, "background") in lookup]
        obj_a, obj_b = lookup[(item_i, a, "protocol")], lookup[(item_i, b, "protocol")]
        cen_a = lookup.get((item_i, a, "centered"))
        same = float(obj_a @ obj_b)
        bg_same = None
        obj_bg = None
        if len(bg_frames) >= 2:
            ba, bb = bg_frames[0], bg_frames[min(2, len(bg_frames) - 1)]
            bg_a, bg_b = lookup[(item_i, ba, "background")], lookup[(item_i, bb, "background")]
            bg_same = float(bg_a @ bg_b)
            if (item_i, ba, "protocol") in lookup:
                obj_bg = float(lookup[(item_i, ba, "protocol")] @ bg_a)
            bg_pairs.append((item["sequence"], bg_a, bg_b))
        obj_pairs.append((item["sequence"], item["category"], obj_a, obj_b, cen_a))
        per_seq.append({
            "sequence": item["sequence"],
            "category": item["category"],
            "protocol_temporal_cosine": same,
            "background_temporal_cosine": bg_same,
            "same_frame_object_vs_background": obj_bg,
            "background_crop_available": bg_same is not None,
            "n_background_frames": len(bg_frames),
        })
    obj = np.stack([np.stack([a, b]) for _, _, a, b, _ in obj_pairs])
    retrieval = {"protocol_object": rank_retrieval(obj)}
    bg_usable = [item for item in bg_pairs if item[0] in {row[0] for row in obj_pairs}]
    if len(bg_usable) >= 3:
        order = [row[0] for row in obj_pairs]
        bg_map = {seq: (a, b) for seq, a, b in bg_usable}
        kept = [i for i, seq in enumerate(order) if seq in bg_map]
        bg = np.stack([np.stack(bg_map[order[i]]) for i in kept])
        retrieval["background_only"] = rank_retrieval(bg)
        # Object query against background gallery, same recordings.
        scores = obj[kept, 1] @ bg[:, 0].T
        hits, margins = 0, []
        for i in range(len(kept)):
            order_i = np.argsort(-scores[i])
            hits += int(order_i[0] == i)
            others = np.delete(scores[i], i)
            margins.append(float(scores[i, i] - others.max()))
        retrieval["object_query_background_gallery"] = {
            "n": len(kept),
            "rank1": hits,
            "median_margin": float(np.median(margins)),
        }
    return {"per_sequence": per_seq, "retrieval": retrieval, "model": "frozen DINOv2 ViT-B/14", "frames_per_sequence": 4, "note": "18-way diagnostic on pilot train clips. Not a study retrieval score."}


def write_charts(records):
    categories = ["camera", "binoculars", "tripod"]
    conditions = [
        ("protocol 0.1s", "protocol", "0.1"),
        ("valid-mask 0.1s", "valid_mask", "0.1"),
        ("centered 0.1s", "centered", "0.1"),
        ("protocol 0.2s", "protocol", "0.2"),
        ("protocol 0.4s", "protocol", "0.4"),
    ]
    matrix = []
    for category in categories:
        row = []
        for _, crop, delta in conditions:
            group = [item for item in records if item["category"] == category and "temporal" in item]
            passed = sum(1 for item in group if item["temporal"][crop][delta]["eligible"])
            row.append(passed / len(group) if group else 0.0)
        matrix.append(row)
    chart(FIG / "pass_rates.png", categories, [item[0] for item in conditions], matrix, "Illustrative pass rate, same 5% / 40 / 10 rules")
    occ = []
    for category in categories:
        group = [item for item in records if item["category"] == category and "crops" in item]
        occ.append([
            float(np.median([item["crops"][name]["median_occupancy"] for item in group])) if group else 0
            for name in ("protocol", "valid_mask", "centered")
        ])
    chart(FIG / "occupancy.png", categories, ["protocol", "valid-mask", "centered"], occ, "Median 224 occupancy")


if __name__ == "__main__":
    main()
