"""Small uCO3D feasibility pilot for camera, binoculars, and tripod.

Reads official metadata, samples training sequences only, and writes
outputs/dataset_pilot. It does not train a model or score the test split.
"""

from __future__ import annotations

import json
import sqlite3
import struct
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/workspace/SmoothIE_project")
OUT = ROOT / "outputs" / "dataset_pilot"
CACHE = Path("/tmp/uco3d_pilot")
META = CACHE / "metadata.sqlite"
ENTRIES = CACHE / "photo_entries.json"
BASE = "https://huggingface.co/datasets/facebook/uco3d/resolve/main/"
CATEGORIES = ("camera", "binoculars", "tripod")
SEED = 0
DELTA_S = 0.1
TIME_TOLERANCE_S = 0.04
SAMPLES_PER_CATEGORY = 6
FLOW_MAX_SIDE = 640
# Illustrative only. The study freezes bin edges on validation later.
BIN_STATIC = 0.01
BIN_SMALL = 0.04
BIN_MODERATE = 0.12
MIN_OCCUPANCY = 0.05
MIN_VALID_FLOW_PIXELS = 40


def unpack_size(blob):
    if not blob or len(blob) < 8:
        return None
    return struct.unpack("<2i", blob[:8])


def unpack_box(blob):
    if not blob or len(blob) < 16:
        return None
    return struct.unpack("<4f", blob[:16])


def unpack_R(blob):
    if not blob or len(blob) != 36:
        return None
    return np.array(struct.unpack("<9f", blob), dtype=np.float64).reshape(3, 3)


def unpack_T(blob):
    if not blob or len(blob) != 12:
        return None
    return np.array(struct.unpack("<3f", blob), dtype=np.float64)


def load_cohort():
    con = sqlite3.connect(META)
    seqs = con.execute(
        """
        SELECT sequence_name, category, _video_length, _short_caption_text, _caption_text,
               _reconstruction_quality_viewpoint, _reconstruction_quality_sfm_n_registered_cameras,
               _video_path
        FROM sequence_annots
        WHERE super_category='photography_equipment'
          AND category IN ('camera','binoculars','tripod')
        """
    ).fetchall()
    con.execute("CREATE TEMP TABLE pilot_seq(sequence_name TEXT PRIMARY KEY)")
    con.executemany("INSERT INTO pilot_seq VALUES (?)", [(row[0],) for row in seqs])
    frames = defaultdict(list)
    query = con.execute(
        """
        SELECT f.sequence_name, f.frame_number, f.frame_timestamp, f._image_size,
               f._mask_mass, f._mask_bounding_box_xywh, f._viewpoint_R, f._viewpoint_T
        FROM frame_annots f JOIN pilot_seq p ON p.sequence_name=f.sequence_name
        """
    )
    for row in query:
        frames[row[0]].append(row)
    records = []
    for seq, cat, vlen, short_c, cap, qview, nreg, vpath in seqs:
        rows = frames.get(seq, [])
        sizes = [unpack_size(row[3]) for row in rows]
        sizes = [item for item in sizes if item]
        width, height = sizes[0] if sizes else (None, None)
        shorts, fracs = [], []
        times, centers = [], []
        for row in rows:
            if row[2] is not None:
                times.append(float(row[2]))
            box = unpack_box(row[5])
            if box and width:
                shorts.append(min(abs(box[2]), abs(box[3])))
                if row[4] is not None:
                    fracs.append(float(row[4]) / (width * height))
            rotation, translation = unpack_R(row[6]), unpack_T(row[7])
            if rotation is not None and translation is not None and row[2] is not None:
                center = -translation @ rotation.T
                centers.append((float(row[2]), center))
        times = np.array(times, dtype=np.float64)
        duration = float(times.max() - times.min()) if len(times) else None
        pose = pose_coverage(centers)
        records.append(
            {
                "sequence": seq,
                "category": cat,
                "video_path": vpath,
                "n_pose_frames": len(rows),
                "duration_s": duration,
                "video_length_meta": vlen,
                "width": width,
                "height": height,
                "median_short_px": float(np.median(shorts)) if shorts else None,
                "median_fg_frac": float(np.median(fracs)) if fracs else None,
                "pose_frames": len(centers),
                "pose_span_deg": pose["span_deg"],
                "pose_max_gap_deg": pose["max_gap_deg"],
                "pose_pairs_90_1s": pose["pairs_90_1s"],
                "viewpoint_quality": qview,
                "n_registered": nreg,
                "short_caption": short_c or "",
                "caption": (cap or "")[:240],
            }
        )
    return records


def pose_coverage(samples):
    empty = {"span_deg": None, "max_gap_deg": None, "pairs_90_1s": 0}
    if len(samples) < 8:
        return empty
    times = np.array([item[0] for item in samples])
    centers = np.stack([item[1] for item in samples])
    centered = centers - centers.mean(axis=0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    plane = centered @ axes[:2].T
    angles = np.arctan2(plane[:, 1], plane[:, 0])
    order = np.argsort(angles)
    ordered = angles[order]
    gaps = np.diff(np.concatenate([ordered, ordered[:1] + 2 * np.pi]))
    span = float(np.degrees(2 * np.pi - gaps.max()))
    # Pairs separated by at least 90 degrees and one second.
    count = 0
    for i in range(len(samples)):
        delta = np.abs((angles - angles[i] + np.pi) % (2 * np.pi) - np.pi)
        ok = (delta >= np.deg2rad(90)) & (np.abs(times - times[i]) >= 1.0)
        count += int(ok.sum() > 0)
    return {"span_deg": span, "max_gap_deg": float(np.degrees(gaps.max())), "pairs_90_1s": count}


def assign_split(records):
    rng = np.random.default_rng(SEED)
    split = {}
    for category in CATEGORIES:
        names = sorted(record["sequence"] for record in records if record["category"] == category)
        rng.shuffle(names)
        n_test = int(round(0.15 * len(names)))
        n_val = int(round(0.15 * len(names)))
        for name in names[: len(names) - n_val - n_test]:
            split[name] = "train"
        for name in names[len(names) - n_val - n_test : len(names) - n_test]:
            split[name] = "val"
        for name in names[len(names) - n_test :]:
            split[name] = "test"
    return split


def choose_pilot(records, split, entries):
    size = {}
    for entry in entries:
        if entry["name"].endswith("/rgb_video.mp4"):
            seq = entry["name"].split("/")[2]
            size[seq] = entry["uncomp"]
    chosen = []
    rng = np.random.default_rng(SEED + 1)
    for category in CATEGORIES:
        pool = [
            record
            for record in records
            if record["category"] == category and split[record["sequence"]] == "train"
        ]
        shorts = np.array([record["median_short_px"] for record in pool])
        edges = np.quantile(shorts, [0, 1 / 3, 2 / 3, 1])
        for low, high in zip(edges[:-1], edges[1:]):
            band = [record for record in pool if low <= record["median_short_px"] <= high]
            band = sorted(band, key=lambda record: abs(record["median_short_px"] - np.median([item["median_short_px"] for item in band])))
            pick = None
            for record in band:
                megabytes = size.get(record["sequence"], 10**12) / 1e6
                if 5 <= megabytes <= 80:
                    pick = record
                    break
            if pick is None and band:
                pick = band[0]
            if pick and pick["sequence"] not in {item["sequence"] for item in chosen}:
                chosen.append(pick)
        # Top up if a band collided.
        have = sum(1 for item in chosen if item["category"] == category)
        if have < SAMPLES_PER_CATEGORY:
            rest = [record for record in pool if record["sequence"] not in {item["sequence"] for item in chosen}]
            rng.shuffle(rest)
            for record in rest:
                megabytes = size.get(record["sequence"], 10**12) / 1e6
                if 5 <= megabytes <= 80:
                    chosen.append(record)
                    have += 1
                if have == SAMPLES_PER_CATEGORY:
                    break
    return chosen


def fetch_range(url, start, end):
    request = urllib.request.Request(
        url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "smoothie-pilot"}
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


def extract_member(entry, dest: Path):
    if dest.exists() and dest.stat().st_size == entry["uncomp"]:
        return
    url = BASE + entry["zip"]
    head = fetch_range(url, entry["local_off"], entry["local_off"] + 511)
    if head[:4] != b"PK\x03\x04":
        raise RuntimeError(f"bad local header for {entry['name']}")
    name_len, extra_len = struct.unpack_from("<HH", head, 26)
    data_off = entry["local_off"] + 30 + name_len + extra_len
    blob = fetch_range(url, data_off, data_off + entry["comp"] - 1)
    if entry["method"] == 8:
        import zlib

        raw = zlib.decompress(blob, -15)
    elif entry["method"] == 0:
        raw = blob
    else:
        raise RuntimeError(f"unsupported zip method {entry['method']}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)


def read_selected(path: Path, indices: set[int], masks: bool):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {path}")
    frames = {}
    index = 0
    ok = True
    while ok:
        ok, frame = capture.read()
        if not ok:
            break
        if index in indices:
            if masks:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
                frames[index] = gray
            else:
                frames[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        index += 1
    fps = capture.get(cv2.CAP_PROP_FPS) or 0
    capture.release()
    return frames, index, fps


def square_roi(boxes, expand=0.10):
    x0 = min(box[0] for box in boxes)
    y0 = min(box[1] for box in boxes)
    x1 = max(box[2] for box in boxes)
    y1 = max(box[3] for box in boxes)
    longer = max(x1 - x0, y1 - y0)
    side = max(longer * (1 + 2 * expand), 2.0)
    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2
    return cx - side / 2, cy - side / 2, side


def crop_replicate(image, left, top, side):
    side_i = max(2, int(round(side)))
    height, width = image.shape[:2]
    ys = np.clip(np.rint(top + (np.arange(side_i) + 0.5) * side / side_i - 0.5).astype(int), 0, height - 1)
    xs = np.clip(np.rint(left + (np.arange(side_i) + 0.5) * side / side_i - 0.5).astype(int), 0, width - 1)
    return image[ys][:, xs]


def resize_flow(gray):
    height, width = gray.shape[:2]
    scale = min(1.0, FLOW_MAX_SIDE / max(height, width))
    if scale == 1:
        return gray, 1.0
    resized = cv2.resize(gray, (max(1, int(round(width * scale))), max(1, int(round(height * scale)))), interpolation=cv2.INTER_AREA)
    return resized, scale


def flow_pair(prev_gray, next_gray, prev_mask, next_mask, prev_box):
    small_prev, scale = resize_flow(prev_gray)
    small_next, _ = resize_flow(next_gray)
    small_pm = cv2.resize(prev_mask, (small_prev.shape[1], small_prev.shape[0]), interpolation=cv2.INTER_NEAREST)
    small_nm = cv2.resize(next_mask, (small_next.shape[1], small_next.shape[0]), interpolation=cv2.INTER_NEAREST)
    started = time.perf_counter()
    forward = cv2.calcOpticalFlowFarneback(small_prev, small_next, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    backward = cv2.calcOpticalFlowFarneback(small_next, small_prev, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    elapsed = time.perf_counter() - started
    height, width = forward.shape[:2]
    grid_y, grid_x = np.mgrid[0:height, 0:width]
    landed_x = grid_x + forward[..., 0]
    landed_y = grid_y + forward[..., 1]
    sample_x = np.clip(np.rint(landed_x).astype(int), 0, width - 1)
    sample_y = np.clip(np.rint(landed_y).astype(int), 0, height - 1)
    back = backward[sample_y, sample_x]
    cycle = np.hypot(forward[..., 0] + back[..., 0], forward[..., 1] + back[..., 1])
    inside = (landed_x >= 0) & (landed_y >= 0) & (landed_x < width - 1) & (landed_y < height - 1)
    valid = (small_pm > 127) & (small_nm[sample_y, sample_x] > 127) & inside & (cycle < 1.5)
    magnitude = np.hypot(forward[..., 0], forward[..., 1]) / scale
    diagonal = max(np.hypot(prev_box[2] - prev_box[0], prev_box[3] - prev_box[1]), 1.0)
    if int(valid.sum()) < MIN_VALID_FLOW_PIXELS:
        return None, int(valid.sum()), elapsed
    return float(np.median(magnitude[valid]) / diagonal), int(valid.sum()), elapsed


def mask_box(mask):
    ys, xs = np.where(mask > 127)
    if len(xs) == 0:
        return None
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def bin_name(value):
    if value < BIN_STATIC:
        return "near_static"
    if value < BIN_SMALL:
        return "small"
    if value < BIN_MODERATE:
        return "moderate"
    return "high"


def analyze_sequence(rgb_path, mask_path, meta):
    rgb_cap = cv2.VideoCapture(str(rgb_path))
    fps = rgb_cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_rgb = int(rgb_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    rgb_cap.release()
    mask_cap = cv2.VideoCapture(str(mask_path))
    n_mask = int(mask_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    mask_cap.release()
    duration = n_rgb / fps if fps else 0
    times = np.arange(0, max(duration - 1 / fps, 0), DELTA_S)
    indices = []
    for stamp in times:
        index = int(np.clip(np.rint(stamp * fps), 0, max(n_rgb - 1, 0)))
        if not indices or index != indices[-1]:
            indices.append(index)
    wanted = set(indices)
    decode_started = time.perf_counter()
    rgb_frames, rgb_read, fps_rgb = read_selected(rgb_path, wanted, masks=False)
    mask_frames, mask_read, _ = read_selected(mask_path, wanted, masks=True)
    decode_s = time.perf_counter() - decode_started
    boxes, grays, masks, stored_times, rgbs = [], [], [], [], []
    for index in indices:
        if index not in rgb_frames or index not in mask_frames:
            continue
        mask = mask_frames[index]
        box = mask_box(mask)
        if box is None:
            boxes.append(None)
        else:
            boxes.append(box)
        gray = cv2.cvtColor(rgb_frames[index], cv2.COLOR_RGB2GRAY)
        grays.append(gray)
        masks.append(mask)
        stored_times.append(index / fps)
        rgbs.append(rgb_frames[index])
    valid_boxes = [box for box in boxes if box is not None]
    if len(valid_boxes) < 5:
        return {"sequence": meta["sequence"], "error": "too few foreground masks", "decode_s": decode_s}
    left, top, side = square_roi(valid_boxes)
    height, width = masks[0].shape[:2]
    outside = 0.0
    # Fraction of the square that falls outside the original frame.
    x0, x1 = left, left + side
    y0, y1 = top, top + side
    overlap_w = max(0.0, min(x1, width) - max(x0, 0))
    overlap_h = max(0.0, min(y1, height) - max(y0, 0))
    outside = 1.0 - (overlap_w * overlap_h) / (side * side)

    occupancies = []
    border_touch = 0
    crops = []
    for rgb, mask, box in zip(rgbs, masks, boxes):
        crop = crop_replicate(rgb, left, top, side)
        crop_mask = crop_replicate(mask, left, top, side)
        crop_224 = np.asarray(Image.fromarray(crop).resize((224, 224), Image.Resampling.BICUBIC))
        mask_224 = cv2.resize(crop_mask, (224, 224), interpolation=cv2.INTER_NEAREST)
        occupancy = float((mask_224 > 127).mean())
        occupancies.append(occupancy)
        crops.append(crop_224)
        if box is not None and (box[0] <= 1 or box[1] <= 1 or box[2] >= width - 2 or box[3] >= height - 2):
            border_touch += 1

    flows = []
    flow_time = 0.0
    pair_dt = []
    ious = []
    for i in range(len(grays) - 1):
        dt = stored_times[i + 1] - stored_times[i]
        pair_dt.append(dt)
        if boxes[i] is None or boxes[i + 1] is None or dt > 1.5 * DELTA_S:
            flows.append(None)
            ious.append(0.0)
            continue
        inter = _iou(boxes[i], boxes[i + 1])
        ious.append(inter)
        if inter < 0.15:
            flows.append(None)
            continue
        value, _, elapsed = flow_pair(grays[i], grays[i + 1], masks[i], masks[i + 1], boxes[i])
        flow_time += elapsed
        flows.append(value)

    retained = [occ >= MIN_OCCUPANCY and box is not None for occ, box in zip(occupancies, boxes)]
    bins = {"near_static": 0, "small": 0, "moderate": 0, "high": 0, "invalid": 0}
    values = []
    for i, value in enumerate(flows):
        if not (retained[i] and retained[i + 1]) or value is None:
            bins["invalid"] += 1
            continue
        values.append(value)
        bins[bin_name(value)] += 1
    triplets = 0
    for i in range(len(flows) - 1):
        if flows[i] is None or flows[i + 1] is None:
            continue
        if not (retained[i] and retained[i + 1] and retained[i + 2]):
            continue
        if pair_dt[i] > 1.5 * DELTA_S or pair_dt[i + 1] > 1.5 * DELTA_S:
            continue
        triplets += 1
    small_triplets = 0
    for i in range(len(flows) - 1):
        if flows[i] is None or flows[i + 1] is None:
            continue
        if bin_name(flows[i]) == "small" and bin_name(flows[i + 1]) == "small" and retained[i] and retained[i + 1] and retained[i + 2]:
            small_triplets += 1

    blur = []
    for gray, mask, box in zip(grays, masks, boxes):
        if box is None:
            continue
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        fg = mask > 127
        if fg.sum() < 30:
            continue
        blur.append(float(lap[fg].var()))

    # Background color cue: one early and one late retained frame.
    kept = [i for i, flag in enumerate(retained) if flag]
    background = None
    if len(kept) >= 2:
        background = {
            "early": _background_hist(rgbs[kept[1]], masks[kept[1]]),
            "late": _background_hist(rgbs[kept[len(kept) // 2]], masks[kept[len(kept) // 2]]),
        }
    return {
        "sequence": meta["sequence"],
        "category": meta["category"],
        "fps": fps,
        "n_rgb": rgb_read,
        "n_mask": mask_read,
        "reported_rgb": n_rgb,
        "reported_mask": n_mask,
        "duration_s": duration,
        "decoded_samples": len(rgbs),
        "decode_s": decode_s,
        "flow_s": flow_time,
        "width": width,
        "height": height,
        "median_short_px": float(np.median([min(box[2] - box[0], box[3] - box[1]) for box in valid_boxes])),
        "median_occupancy_224": float(np.median(occupancies)),
        "p10_occupancy_224": float(np.percentile(occupancies, 10)),
        "frames_occupancy_ge_5": int(sum(retained)),
        "roi_outside_fraction": float(outside),
        "frames_touch_border": border_touch,
        "median_pair_dt": float(np.median(pair_dt)) if pair_dt else None,
        "median_box_iou": float(np.median(ious)) if ious else None,
        "flow_values": values,
        "bins": bins,
        "triplets": triplets,
        "small_triplets": small_triplets,
        "blur_median": float(np.median(blur)) if blur else None,
        "blur_p10": float(np.percentile(blur, 10)) if blur else None,
        "pose_span_deg": meta["pose_span_deg"],
        "pose_pairs_90_1s": meta["pose_pairs_90_1s"],
        "pose_frames": meta["pose_frames"],
        "timestamp_link_ok": bool(meta["duration_s"] is not None and abs(meta["duration_s"] - duration) < 1.5),
        "background": background,
        "viz": {
            "spread": [crops[i] for i in np.linspace(0, len(crops) - 1, 6).astype(int)],
            "spread_rgb": [rgbs[i] for i in np.linspace(0, len(rgbs) - 1, 6).astype(int)],
            "spread_mask": [masks[i] for i in np.linspace(0, len(masks) - 1, 6).astype(int)],
            "burst_crop": crops[max(0, len(crops) // 3) : max(0, len(crops) // 3) + 8],
            "burst_rgb": rgbs[max(0, len(rgbs) // 3) : max(0, len(rgbs) // 3) + 8],
        },
    }


def _iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def _background_hist(rgb, mask):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    bg = mask <= 127
    if bg.sum() < 100:
        bg = np.ones(mask.shape, dtype=bool)
    sample = hsv[bg]
    hist, _ = np.histogramdd(sample[:, :3].astype(np.float32), bins=(8, 8, 8), range=((0, 180), (0, 256), (0, 256)))
    hist = hist.astype(np.float64).ravel()
    hist /= hist.sum() + 1e-8
    return hist


def background_ranks(results):
    usable = [item for item in results if item.get("background")]
    if len(usable) < 3:
        return {"n": len(usable)}
    gallery = np.stack([item["background"]["late"] for item in usable])
    hits = 0
    margins = []
    for index, item in enumerate(usable):
        query = item["background"]["early"]
        scores = gallery @ query
        order = np.argsort(-scores)
        rank = int(np.where(order == index)[0][0]) + 1
        hits += int(rank == 1)
        other = [scores[j] for j in range(len(usable)) if j != index]
        margins.append(float(scores[index] - max(other)))
    return {
        "n": len(usable),
        "same_recording_rank1": hits,
        "median_margin": float(np.median(margins)),
    }


def save_sheet(result, path: Path):
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    viz = result["viz"]

    def fit(image, box_w, box_h):
        if image.ndim == 2:
            image = np.stack([image, image, image], axis=-1)
        pic = Image.fromarray(image.astype(np.uint8))
        pic.thumbnail((box_w, box_h))
        canvas = Image.new("RGB", (box_w, box_h), (0, 0, 0))
        canvas.paste(pic, ((box_w - pic.width) // 2, (box_h - pic.height) // 2))
        return canvas

    rows = [
        ("original", viz["spread_rgb"], 150, 210),
        ("mask", viz["spread_mask"], 150, 210),
        ("stable 224 crop", viz["spread"], 140, 140),
        ("consecutive original", viz["burst_rgb"], 120, 170),
        ("consecutive crop", viz["burst_crop"], 120, 120),
    ]
    width = 1100
    bands = []
    title = Image.new("RGB", (width, 36), (24, 24, 24))
    draw = ImageDraw.Draw(title)
    draw.text((12, 8), f"{result['category']}  {result['sequence']}", font=font, fill=(240, 240, 240))
    bands.append(title)
    for label, images, box_w, box_h in rows:
        band = Image.new("RGB", (width, box_h + 28), (24, 24, 24))
        draw = ImageDraw.Draw(band)
        draw.text((8, 4), label, font=font, fill=(200, 200, 200))
        x = 8
        for image in images:
            band.paste(fit(image, box_w, box_h), (x, 24))
            x += box_w + 8
            if x > width - box_w:
                break
        bands.append(band)
    sheet = Image.new("RGB", (width, sum(band.height for band in bands)), (24, 24, 24))
    y = 0
    for band in bands:
        sheet.paste(band, (0, y))
        y += band.height
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def public_result(result):
    kept = {key: value for key, value in result.items() if key not in {"viz", "background", "flow_values"}}
    values = result.get("flow_values") or []
    if values:
        kept["flow_p10"] = float(np.percentile(values, 10))
        kept["flow_p50"] = float(np.percentile(values, 50))
        kept["flow_p90"] = float(np.percentile(values, 90))
    kept["illustrative_geometry_eligible"] = bool(
        result.get("bins", {}).get("small", 0) >= 40 and result.get("triplets", 0) >= 10
    )
    return kept


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = load_cohort()
    entries = json.loads(ENTRIES.read_text())
    archive_ids = {entry["name"].split("/")[2] for entry in entries if entry["name"].endswith("/rgb_video.mp4") and entry["name"].split("/")[1] in CATEGORIES}
    indexed = {record["sequence"] for record in records}
    missing_meta = sorted(archive_ids - indexed)
    split = assign_split(records)
    for record in records:
        record["split"] = split[record["sequence"]]
    pilot = choose_pilot(records, split, entries)
    by_name = {entry["name"]: entry for entry in entries}
    full_results = []
    download_bytes = 0
    for record in pilot:
        print(f"download {record['category']} {record['sequence']}", flush=True)
        rgb_entry = by_name[f"photography_equipment/{record['category']}/{record['sequence']}/rgb_video.mp4"]
        mask_entry = by_name[f"photography_equipment/{record['category']}/{record['sequence']}/mask_video.mkv"]
        rgb_path = CACHE / "clips" / record["sequence"] / "rgb.mp4"
        mask_path = CACHE / "clips" / record["sequence"] / "mask.mkv"
        extract_member(rgb_entry, rgb_path)
        extract_member(mask_entry, mask_path)
        download_bytes += rgb_entry["uncomp"] + mask_entry["uncomp"]
        print(f"analyze {record['sequence']}", flush=True)
        result = analyze_sequence(rgb_path, mask_path, record)
        if "viz" in result:
            save_sheet(result, OUT / "figures" / f"{record['category']}_{record['sequence']}.png")
        full_results.append(result)
        print(
            record["sequence"],
            "occ",
            round(result.get("median_occupancy_224", -1), 3),
            "small",
            result.get("bins", {}).get("small"),
            "eligible",
            result.get("bins", {}).get("small", 0) >= 40 and result.get("triplets", 0) >= 10,
            flush=True,
        )
    ranks = background_ranks(full_results)
    results = [public_result(result) for result in full_results]
    summary = {
        "archive_candidates": {category: sum(1 for name in archive_ids if any(entry["name"].startswith(f"photography_equipment/{category}/{name}/") for entry in [])) for category in CATEGORIES},
        "indexed_sequences": {category: sum(1 for record in records if record["category"] == category) for category in CATEGORIES},
        "archive_without_metadata": missing_meta,
        "split_counts": {
            category: {
                part: sum(1 for record in records if record["category"] == category and record["split"] == part)
                for part in ("train", "val", "test")
            }
            for category in CATEGORIES
        },
        "pilot_sequences": [record["sequence"] for record in pilot],
        "pilot_results": results,
        "download_uncompressed_bytes": download_bytes,
        "background_histogram_retrieval": ranks,
        "illustrative_bins": {"static_lt": BIN_STATIC, "small_lt": BIN_SMALL, "moderate_lt": BIN_MODERATE, "note": "Not frozen. Study thresholds are set later on validation."},
        "delta_s": DELTA_S,
    }
    # Fix archive counts properly.
    summary["archive_candidates"] = {
        category: sum(1 for entry in entries if entry["name"].endswith("/rgb_video.mp4") and f"/{category}/" in entry["name"])
        for category in CATEGORIES
    }
    (OUT / "stats.json").write_text(json.dumps(summary, indent=2, default=float))
    (OUT / "inspected_sequences.json").write_text(
        json.dumps(
            {
                "exclude_from_final_test": [record["sequence"] for record in pilot],
                "reason": "Inspected during the feasibility pilot. Stage 1 excludes previously inspected pilot sequences from test.",
                "split_seed": SEED,
            },
            indent=2,
        )
    )
    print("wrote", OUT)


if __name__ == "__main__":
    main()
