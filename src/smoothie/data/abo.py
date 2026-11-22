"""ABO spin preparation.

Images stay on the white 384 canvas described in the stage notes. The four
ROI angles are read from the spin's own azimuth index. They define one crop
and are then left out of pairs, triplets, and retrieval.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from PIL import Image

AZIMUTH_COUNT = 72
DEGREE_STEP = 5
ROI_DEGREES = (45, 135, 225, 315)
ROI_AZIMUTHS = frozenset(degree // DEGREE_STEP for degree in ROI_DEGREES)
CANVAS = 384
OUTPUT = 224
ROI_EXPAND = 1.20
WHITE_MIN = 250
CHROMA_MAX = 8
OCCUPANCY_MIN = 0.05
EROSION_PX = 2
MIN_INTERIOR = 64
MIN_IOU = 0.50
NEAR_STATIC = 1.0 / 255.0
MIN_SMALL_PAIRS = 12
MIN_TRIPLETS = 10
SPLIT_SEED = 0
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def degree_of(azimuth: int) -> int:
    return int(azimuth) * DEGREE_STEP


def index_is_closed(azimuths) -> bool:
    return set(int(a) for a in azimuths) == set(range(AZIMUTH_COUNT))


def roi_azimuths_from_index(azimuths) -> tuple[int, ...] | None:
    """Return the four ROI azimuths only when the index is a closed 5° spin."""
    if not index_is_closed(azimuths):
        return None
    expected = {degree_of(a): a for a in range(AZIMUTH_COUNT)}
    if any(expected[d] not in set(int(a) for a in azimuths) for d in ROI_DEGREES):
        return None
    return tuple(expected[d] for d in ROI_DEGREES)


def adjacent_azimuths(azimuths) -> list[tuple[int, int]]:
    """5° steps. The 355° to 0° step is included only for a closed index."""
    ordered = sorted(set(int(a) for a in azimuths))
    if not ordered:
        return []
    pairs = [(ordered[i], ordered[i + 1]) for i in range(len(ordered) - 1) if ordered[i + 1] - ordered[i] == 1]
    if index_is_closed(ordered):
        pairs.append((ordered[-1], ordered[0]))
    return pairs


def endpoint_pairs(pairs) -> list[tuple[int, int]]:
    blocked = ROI_AZIMUTHS
    return [(a, b) for a, b in pairs if a not in blocked and b not in blocked]


def endpoint_triplets(azimuths) -> list[tuple[int, int, int]]:
    """Three consecutive 5° views, none of them an ROI angle."""
    ordered = sorted(set(int(a) for a in azimuths))
    if index_is_closed(ordered):
        ring = ordered + ordered[:2]
    else:
        ring = ordered
    found = []
    for i in range(len(ring) - 2):
        a, b, c = ring[i], ring[i + 1], ring[i + 2]
        step_ab = (b - a) % AZIMUTH_COUNT
        step_bc = (c - b) % AZIMUTH_COUNT
        if step_ab == 1 and step_bc == 1 and ROI_AZIMUTHS.isdisjoint((a, b, c)):
            found.append((a, b, c))
    return found


def fit_white_canvas(image: Image.Image, side: int = CANVAS) -> Image.Image:
    if image.mode != "RGB":
        image = image.convert("RGB")
    width, height = image.size
    scale = side / max(width, height)
    resized = image.resize((max(1, int(round(width * scale))), max(1, int(round(height * scale)))), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    canvas.paste(resized, ((side - resized.size[0]) // 2, (side - resized.size[1]) // 2))
    return canvas


def foreground_mask(rgb: np.ndarray, white_min: int = WHITE_MIN, chroma_max: int = CHROMA_MAX) -> np.ndarray:
    low = rgb.min(axis=2)
    high = rgb.max(axis=2)
    background = (low >= white_min) & ((high - low) <= chroma_max)
    return ~background


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def union_box(boxes: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int] | None:
    if not boxes:
        return None
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    return x0, y0, x1, y1


def square_from_union(box: tuple[int, int, int, int], expand: float = ROI_EXPAND) -> tuple[float, float, float]:
    x0, y0, x1, y1 = box
    longer = max(x1 - x0, y1 - y0)
    side = longer * expand
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    return cx - side / 2.0, cy - side / 2.0, side


def crop_square(canvas: Image.Image, origin_x: float, origin_y: float, side: float, output: int = OUTPUT) -> Image.Image:
    patch = Image.new("RGB", (output, output), (255, 255, 255))
    if side <= 1:
        return patch
    left = int(np.floor(origin_x))
    top = int(np.floor(origin_y))
    right = int(np.ceil(origin_x + side))
    bottom = int(np.ceil(origin_y + side))
    src_w, src_h = canvas.size
    crop_left = max(left, 0)
    crop_top = max(top, 0)
    crop_right = min(right, src_w)
    crop_bottom = min(bottom, src_h)
    if crop_right <= crop_left or crop_bottom <= crop_top:
        return patch
    cropped = canvas.crop((crop_left, crop_top, crop_right, crop_bottom))
    dest = Image.new("RGB", (right - left, bottom - top), (255, 255, 255))
    dest.paste(cropped, (crop_left - left, crop_top - top))
    return dest.resize((output, output), Image.Resampling.BICUBIC)


def occupancy(mask: np.ndarray) -> float:
    return float(mask.mean()) if mask.size else 0.0


TRUNCATION_RIM_PX = 8


def content_rim_foreground(mask: np.ndarray, content: tuple[int, int, int, int]) -> int:
    """Foreground pixels on the one-pixel rim of the fitted photograph."""
    left, top, right, bottom = content
    if right <= left or bottom <= top:
        return 0
    rim = np.zeros(mask.shape, dtype=bool)
    rim[top:bottom, left : left + 1] = True
    rim[top:bottom, max(right - 1, left) : right] = True
    rim[top : top + 1, left:right] = True
    rim[max(bottom - 1, top) : bottom, left:right] = True
    return int(np.logical_and(mask, rim).sum())


def view_is_truncated(mask: np.ndarray, content: tuple[int, int, int, int], minimum: int = TRUNCATION_RIM_PX) -> bool:
    return content_rim_foreground(mask, content) >= minimum


def erode_mask(mask: np.ndarray, radius: int = EROSION_PX) -> np.ndarray:
    if radius <= 0:
        return mask
    h, w = mask.shape
    padded = np.pad(mask, radius, constant_values=False)
    out = np.ones_like(mask)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out &= padded[dy : dy + h, dx : dx + w]
    return out


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(inter / union)


def appearance_change(rgb_a: np.ndarray, mask_a: np.ndarray, rgb_b: np.ndarray, mask_b: np.ndarray) -> dict:
    iou = mask_iou(mask_a, mask_b)
    interior = np.logical_and(erode_mask(mask_a), erode_mask(mask_b))
    count = int(interior.sum())
    valid = iou >= MIN_IOU and count >= MIN_INTERIOR
    change = None
    if valid:
        diff = np.abs(rgb_a.astype(np.float32) - rgb_b.astype(np.float32)) / 255.0
        change = float(diff[interior].mean())
    return {"valid": valid, "iou": iou, "interior": count, "change": change, "near_static": valid and change is not None and change <= NEAR_STATIC}


def weighted_tertiles(values_by_spin: list[list[float]]) -> tuple[float, float] | None:
    samples = []
    weights = []
    for values in values_by_spin:
        if not values:
            continue
        weight = 1.0 / len(values)
        samples.extend(values)
        weights.extend([weight] * len(values))
    if len(samples) < 3:
        return None
    samples = np.asarray(samples, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    order = np.argsort(samples, kind="mergesort")
    samples = samples[order]
    cdf = np.cumsum(weights[order])
    cdf /= cdf[-1]
    low = float(samples[int(np.searchsorted(cdf, 1.0 / 3.0, side="left"))])
    high = float(samples[min(int(np.searchsorted(cdf, 2.0 / 3.0, side="left")), len(samples) - 1)])
    return low, high


def change_bin(change: float, low: float, high: float) -> str:
    if change <= NEAR_STATIC:
        return "near_static"
    if change <= low:
        return "small"
    if change <= high:
        return "moderate"
    return "high"


class _UnionFind:
    def __init__(self):
        self.parent = {}

    def add(self, item):
        self.parent.setdefault(item, item)

    def find(self, item):
        self.add(item)
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def link_groups(spin_listings: dict[str, list[dict]], shared_spin_ids: list[tuple[str, str]]) -> dict[str, dict]:
    """Link listings that share a spin id, and spins that share an image id.

    A product type is kept when one type covers at least two thirds of the
    listings. Otherwise the component is quarantined.
    """
    uf = _UnionFind()
    for spin_id in spin_listings:
        uf.add(spin_id)
    for left, right in shared_spin_ids:
        uf.add(left)
        uf.add(right)
        uf.union(left, right)
    components = defaultdict(list)
    for spin_id in spin_listings:
        components[uf.find(spin_id)].append(spin_id)
    groups = {}
    for root, members in components.items():
        spin_ids = sorted(members)
        listings = [item for spin_id in spin_ids for item in spin_listings.get(spin_id, [])]
        types = [item["product_type"] for item in listings if item.get("product_type")]
        counts = defaultdict(int)
        for name in types:
            counts[name] += 1
        product_type = None
        reason = None
        if counts:
            best, best_n = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
            if best_n / len(types) >= 2.0 / 3.0:
                product_type = best
            else:
                reason = "product_type_conflict"
        else:
            reason = "missing_product_type"
        groups[spin_ids[0]] = {
            "group_id": spin_ids[0],
            "spin_ids": spin_ids,
            "listing_ids": sorted({item["item_id"] for item in listings if item.get("item_id")}),
            "product_type": product_type,
            "product_type_counts": dict(counts),
            "quarantine": reason,
        }
    return groups


def exclude_pilot_groups(groups: dict[str, dict], pilot_spin_ids: set[str]) -> tuple[dict, list[dict]]:
    kept = {}
    excluded = []
    for group_id, group in groups.items():
        hit = sorted(set(group["spin_ids"]) & pilot_spin_ids)
        if hit:
            excluded.append({**group, "pilot_spin_ids": hit, "reason": "pilot_spin_or_linked_variant"})
        else:
            kept[group_id] = group
    return kept, excluded


def assign_splits(groups: dict[str, dict], seed: int = SPLIT_SEED) -> tuple[dict[str, dict], list[dict]]:
    ready = {}
    quarantined = []
    for group_id, group in groups.items():
        if group.get("quarantine"):
            quarantined.append(group)
        else:
            ready[group_id] = group
    by_type = defaultdict(list)
    for group in ready.values():
        by_type[group["product_type"]].append(group["group_id"])
    rng = np.random.default_rng(seed)
    assigned = {}
    for product_type, group_ids in sorted(by_type.items()):
        order = sorted(group_ids)
        rng.shuffle(order)
        n = len(order)
        n_test = int(round(n * SPLIT_FRACTIONS["test"]))
        n_val = int(round(n * SPLIT_FRACTIONS["val"]))
        if n_test + n_val >= n:
            n_test = n // 7
            n_val = n // 7
        labels = ["test"] * n_test + ["val"] * n_val + ["train"] * (n - n_test - n_val)
        for group_id, split in zip(order, labels):
            assigned[group_id] = {**ready[group_id], "split": split}
    return assigned, quarantined


def framing_rank1(records: list[dict]) -> dict:
    """Within each product type, match 90° box geometry to the 0° gallery.

    One record per group. This uses boxes only, not an encoder.
    """
    by_type = defaultdict(list)
    for record in records:
        if record.get("log_aspect_0") is None or record.get("log_aspect_90") is None:
            continue
        by_type[record["product_type"]].append(record)
    summary = {}
    for product_type, rows in sorted(by_type.items()):
        if len(rows) < 2:
            summary[product_type] = {"n": len(rows), "rank1": None, "chance": None}
            continue
        gallery = np.asarray([[row["log_aspect_0"], row["box_w_0"], row["box_h_0"]] for row in rows], dtype=np.float64)
        query = np.asarray([[row["log_aspect_90"], row["box_w_90"], row["box_h_90"]] for row in rows], dtype=np.float64)
        scale = gallery.std(axis=0)
        scale[scale < 1e-8] = 1.0
        gallery = gallery / scale
        query = query / scale
        hits = 0
        for i in range(len(rows)):
            dist = np.linalg.norm(gallery - query[i], axis=1)
            dist[i] = np.inf
            nearest = int(np.argmin(dist))
            same = np.linalg.norm(gallery[i] - query[i])
            if same < dist[nearest]:
                hits += 1
        summary[product_type] = {"n": len(rows), "rank1": hits, "chance": 1.0 / len(rows)}
    return summary
