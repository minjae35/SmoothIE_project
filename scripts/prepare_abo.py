"""Prepare ABO spins for the dataset-validation build.

The full abo-spins.tar is not downloaded. Metadata comes from the public
spin table and listings archive. Train and validation JPEGs are fetched one
spin at a time and discarded after the measurements. Test JPEGs are not read.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import http.client
import json
import shutil
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smoothie.data.abo import (  # noqa: E402
    CANVAS,
    MIN_SMALL_PAIRS,
    MIN_TRIPLETS,
    NEAR_STATIC,
    assign_splits,
    change_bin,
    crop_square,
    degree_of,
    endpoint_pairs,
    endpoint_triplets,
    exclude_pilot_groups,
    fit_white_canvas,
    foreground_mask,
    framing_rank1,
    index_is_closed,
    link_groups,
    mask_bbox,
    occupancy,
    appearance_change,
    roi_azimuths_from_index,
    square_from_union,
    view_is_truncated,
    weighted_tertiles,
)

IMAGE_ROOT = "https://amazon-berkeley-objects.s3.amazonaws.com/spins/original/"
_S3_CONN: http.client.HTTPSConnection | None = None


def disk_bytes() -> dict:
    usage = shutil.disk_usage("/")
    return {"total": usage.total, "used": usage.used, "free": usage.free}


def load_spins(path: Path) -> dict[str, list[dict]]:
    spins = defaultdict(list)
    with gzip.open(path, "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            spins[row["spin_id"]].append(
                {
                    "azimuth": int(row["azimuth"]),
                    "image_id": row["image_id"],
                    "height": int(row["height"]),
                    "width": int(row["width"]),
                    "path": row["path"],
                }
            )
    return spins


def load_listings(directory: Path) -> dict[str, list[dict]]:
    by_spin = defaultdict(list)
    for path in sorted(directory.glob("*.json.gz")):
        with gzip.open(path, "rt") as handle:
            for line in handle:
                record = json.loads(line)
                spin_id = record.get("spin_id")
                if not spin_id:
                    continue
                product_type = None
                raw_type = record.get("product_type") or []
                if raw_type:
                    product_type = raw_type[0].get("value")
                by_spin[spin_id].append({"item_id": record.get("item_id"), "product_type": product_type})
    return by_spin


def shared_spin_pairs(spins: dict[str, list[dict]]) -> list[tuple[str, str]]:
    owners = defaultdict(set)
    for spin_id, views in spins.items():
        for view in views:
            owners[view["image_id"]].add(spin_id)
    pairs = []
    for image_id, spin_ids in owners.items():
        if len(spin_ids) < 2:
            continue
        ordered = sorted(spin_ids)
        for other in ordered[1:]:
            pairs.append((ordered[0], other))
    return pairs


def content_box(width: int, height: int, side: int = CANVAS) -> tuple[int, int, int, int]:
    scale = side / max(width, height)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    left = (side - new_w) // 2
    top = (side - new_h) // 2
    return left, top, left + new_w, top + new_h


def _s3_connection() -> http.client.HTTPSConnection:
    global _S3_CONN
    if _S3_CONN is None:
        parsed = urlparse(IMAGE_ROOT)
        _S3_CONN = http.client.HTTPSConnection(parsed.netloc, timeout=60)
    return _S3_CONN


def _reset_s3_connection() -> None:
    global _S3_CONN
    if _S3_CONN is not None:
        _S3_CONN.close()
    _S3_CONN = None


def fetch_image(path: str, retries: int = 3):
    """Open a stored JPEG when it is already on disk. Otherwise download one view."""
    from io import BytesIO
    from PIL import Image

    from smoothie.data.store import abo_image_path, dataset_config

    try:
        stored = abo_image_path(path, dataset_config())
        if stored.is_file():
            return Image.open(stored).convert("RGB")
    except Exception:
        pass

    request_path = urlparse(IMAGE_ROOT).path + quote(path, safe="/")
    last = None
    for attempt in range(retries):
        try:
            conn = _s3_connection()
            conn.request("GET", request_path)
            response = conn.getresponse()
            payload = response.read()
            if response.status in (301, 302, 303, 307, 308):
                raise RuntimeError(f"redirect {response.status} for {path}")
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status} for {path}")
            return Image.open(BytesIO(payload)).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            last = exc
            _reset_s3_connection()
            time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(str(last))


def process_spin(task: dict) -> dict:
    import numpy as np

    spin_id = task["spin_id"]
    views = sorted(task["views"], key=lambda item: item["azimuth"])
    azimuths = [view["azimuth"] for view in views]
    result = {
        "spin_id": spin_id,
        "group_id": task["group_id"],
        "split": task["split"],
        "product_type": task["product_type"],
        "n_views": len(views),
        "closed_index": index_is_closed(azimuths),
        "status": "ok",
    }
    roi = roi_azimuths_from_index(azimuths)
    if roi is None:
        result["status"] = "index_failed"
        return result
    canvases = {}
    boxes = {}
    truncated = {}
    native = {view["azimuth"]: view for view in views}

    def ingest(view) -> None:
        image = fetch_image(view["path"])
        canvas = fit_white_canvas(image)
        rgb = np.asarray(canvas)
        mask = foreground_mask(rgb)
        box = mask_bbox(mask)
        content = content_box(view["width"], view["height"])
        canvases[view["azimuth"]] = canvas
        boxes[view["azimuth"]] = box
        truncated[view["azimuth"]] = box is None or not mask.any() or view_is_truncated(mask, content)

    # The four ROI views decide roi_failed. Load them before the other 68.
    ordered = [native[azimuth] for azimuth in roi if azimuth in native]
    ordered.extend(view for view in views if view["azimuth"] not in {item["azimuth"] for item in ordered})
    try:
        for view in ordered:
            ingest(view)
            if view["azimuth"] in roi and (boxes.get(view["azimuth"]) is None or truncated.get(view["azimuth"])):
                result["status"] = "roi_failed"
                return result
    except Exception as exc:  # noqa: BLE001
        result["status"] = "download_failed"
        result["error"] = str(exc)
        return result
    roi_boxes = []
    for azimuth in roi:
        if boxes.get(azimuth) is None or truncated.get(azimuth):
            result["status"] = "roi_failed"
            return result
        roi_boxes.append(boxes[azimuth])
    origin_x, origin_y, side = square_from_union(tuple(union_box(roi_boxes)))
    prepared = {}
    for azimuth, canvas in canvases.items():
        patch = crop_square(canvas, origin_x, origin_y, side)
        rgb = np.asarray(patch)
        mask = foreground_mask(rgb)
        prepared[azimuth] = {
            "rgb": rgb,
            "mask": mask,
            "occupancy": occupancy(mask),
            "passed": occupancy(mask) >= 0.05 and mask.any() and not truncated[azimuth],
            "box": boxes[azimuth],
        }
    pairs = []
    for left, right in endpoint_pairs(endpoint_pairs_of(azimuths)):
        a = prepared[left]
        b = prepared[right]
        if not a["passed"] or not b["passed"]:
            pairs.append({"a0": left, "a1": right, "valid": False, "reason": "view_rejected"})
            continue
        measured = appearance_change(a["rgb"], a["mask"], b["rgb"], b["mask"])
        pairs.append({"a0": left, "a1": right, "reason": "measured", **{k: measured[k] for k in ("valid", "iou", "interior", "change", "near_static")}})
    valid_views = {azimuth for azimuth, item in prepared.items() if item["passed"]}
    triplets = 0
    for a, b, c in endpoint_triplets(azimuths):
        if {a, b, c} <= valid_views:
            left = next(item for item in pairs if item["a0"] == a and item["a1"] == b)
            right = next(item for item in pairs if item["a0"] == b and item["a1"] == c)
            if left["valid"] and right["valid"]:
                triplets += 1
    result["pairs"] = pairs
    result["triplets"] = triplets
    result["passed_views"] = len(valid_views)
    result["roi_azimuths"] = list(roi)
    result["square"] = [origin_x, origin_y, side]
    for label, azimuth in (("0", 0), ("90", 18)):
        box = boxes.get(azimuth)
        view = native[azimuth]
        if box is None:
            result[f"log_aspect_{label}"] = None
            result[f"box_w_{label}"] = None
            result[f"box_h_{label}"] = None
        else:
            result[f"log_aspect_{label}"] = float(np.log(max(view["width"], 1) / max(view["height"], 1)))
            result[f"box_w_{label}"] = (box[2] - box[0]) / CANVAS
            result[f"box_h_{label}"] = (box[3] - box[1]) / CANVAS
    return result


def endpoint_pairs_of(azimuths):
    from smoothie.data.abo import adjacent_azimuths

    return adjacent_azimuths(azimuths)


def union_box(boxes):
    from smoothie.data.abo import union_box as _union

    return _union(boxes)


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spins", type=Path, default=Path("/tmp/abo_meta/spins.csv.gz"))
    parser.add_argument("--listings", type=Path, default=Path("/tmp/abo_meta/listings/metadata"))
    parser.add_argument("--pilot", type=Path, default=Path("/root/.cursor/projects/workspace-SmoothIE-project/uploads/1d864401-8024-43e6-aa34-a0bc2992b3ac/abo_inspected_spin_ids.csv"))
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "abo_prep")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log = [{"stage": "start", **disk_bytes()}]
    pilot_rows = list(csv.DictReader(args.pilot.open()))
    pilot_ids = {row["spin_id"] for row in pilot_rows}
    shutil.copyfile(args.pilot, args.out / "abo_inspected_spin_ids.csv")
    print(f"pilot {len(pilot_ids)}", flush=True)
    spins = load_spins(args.spins)
    listings = load_listings(args.listings)
    print(f"spins {len(spins)} listings_with_spin {len(listings)}", flush=True)
    complete = {spin_id: views for spin_id, views in spins.items() if index_is_closed(view["azimuth"] for view in views)}
    incomplete = sorted(set(spins) - set(complete))
    spin_listings = {spin_id: listings.get(spin_id, []) for spin_id in complete}
    groups = link_groups(spin_listings, shared_spin_pairs(spins))
    kept, excluded = exclude_pilot_groups(groups, pilot_ids)
    assigned, quarantined = assign_splits(kept, seed=0)
    counts = defaultdict(int)
    for group in assigned.values():
        counts[group["split"]] += 1
    print("groups", dict(counts), "excluded", len(excluded), "quarantine", len(quarantined), "incomplete", len(incomplete), flush=True)
    write_json(args.out / "excluded_spins.json", {"pilot_spin_ids": sorted(pilot_ids), "groups": excluded})
    write_json(args.out / "quarantine.json", {"groups": quarantined, "incomplete_spin_ids": incomplete})
    write_json(
        args.out / "split.json",
        {
            "seed": 0,
            "fractions": {"train": 0.70, "val": 0.15, "test": 0.15},
            "unit": "group",
            "counts": dict(counts),
            "groups": [assigned[key] for key in sorted(assigned)],
        },
    )
    write_json(
        args.out / "roi_mask_rule.json",
        {
            "canvas": 384,
            "output": 224,
            "pad": "white",
            "white_min": 250,
            "chroma_max": 8,
            "white_rule": "A pixel is background when its minimum channel is at least 250 and its channel range is at most 8. This was checked on non-test spin corners, which were (255, 255, 255). It is not revised from test images.",
            "roi_degrees": [45, 135, 225, 315],
            "roi_note": "These are the four index angles used to build one square crop. They are not an official calibration label. A spin whose azimuths are not 0..71 at 5° steps fails and gets no ROI.",
            "expand": 1.20,
            "occupancy_min": 0.05,
            "truncation": "A view is truncated when at least 8 foreground pixels lie on the one-pixel rim of the fitted photograph. One or two rim pixels are not treated as a cut. This cutoff is the gap observed on train spins and is not revised from test images.",
            "pair_invalid": "IoU below 0.50 before a 2px erosion, or fewer than 64 interior pixels after erosion.",
            "excluded_from_pairs_triplets_retrieval": [45, 135, 225, 315],
            "test_images": "not opened",
        },
    )
    log.append({"stage": "metadata", **disk_bytes()})
    tasks = []
    for group in assigned.values():
        if group["split"] == "test":
            continue
        spin_id = group["spin_ids"][0]
        tasks.append(
            {
                "spin_id": spin_id,
                "group_id": group["group_id"],
                "split": group["split"],
                "product_type": group["product_type"],
                "views": complete[spin_id],
            }
        )
    if args.limit:
        tasks = tasks[: args.limit]
    record_path = args.out / "spin_records.jsonl"
    done_ids = set()
    if args.resume and record_path.exists():
        with record_path.open() as handle:
            for line in handle:
                if line.strip():
                    done_ids.add(json.loads(line)["spin_id"])
        tasks = [task for task in tasks if task["spin_id"] not in done_ids]
    elif record_path.exists():
        record_path.unlink()
    print(f"image tasks {len(tasks)} resumed {len(done_ids)}", flush=True)
    started = time.time()
    ok = 0
    fail = 0
    with record_path.open("a") as handle:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(process_spin, task) for task in tasks]
            for done, future in enumerate(as_completed(futures), start=1):
                record = future.result()
                handle.write(json.dumps(record) + "\n")
                if done % 10 == 0:
                    handle.flush()
                if record["status"] == "ok":
                    ok += 1
                else:
                    fail += 1
                if done % 25 == 0 or done == len(futures):
                    free = disk_bytes()["free"]
                    elapsed = time.time() - started
                    print(
                        f"processed {done}/{len(futures)} ok {ok} fail {fail} free {free} elapsed {elapsed:.0f}s",
                        flush=True,
                    )
                    write_json(
                        args.out / "progress.json",
                        {
                            "done": done + len(done_ids),
                            "total": len(futures) + len(done_ids),
                            "ok": ok,
                            "fail": fail,
                            "elapsed_s": elapsed,
                            "spins_per_s": done / elapsed if elapsed else None,
                            "free_bytes": free,
                        },
                    )
                    if free < 20 * 1024**3:
                        raise SystemExit("free disk fell below 20GB; stopped before keeping more files")
        handle.flush()
    records = []
    failures = []
    with record_path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record["status"] == "ok":
                records.append(record)
            else:
                failures.append(record)
    log.append({"stage": "images", **disk_bytes()})
    by_spin = defaultdict(list)
    for record in records:
        if record["split"] != "train":
            continue
        values = [pair["change"] for pair in record["pairs"] if pair.get("valid") and pair.get("change") is not None and pair["change"] > NEAR_STATIC]
        if values:
            by_spin[record["spin_id"]].append(values)
    tertiles = weighted_tertiles([values[0] for values in by_spin.values()])
    write_json(
        args.out / "train_tertiles.json",
        {
            "source": "train valid nonstatic 5-degree pairs, spins weighted equally",
            "near_static_max": NEAR_STATIC,
            "edges": None if tertiles is None else {"small_max": tertiles[0], "moderate_max": tertiles[1]},
            "spins_used": len(by_spin),
        },
    )
    coverage = summarize(records, failures, tertiles, assigned)
    write_json(args.out / "coverage.json", coverage)
    framing_rows = []
    for record in records:
        if record["status"] != "ok":
            continue
        framing_rows.append(record)
    framing = {"unit": "one spin per group", "note": "0 degree gallery versus 90 degree query, box geometry only", "by_split": {}}
    for split_name in ("train", "val"):
        summary = framing_rank1([row for row in framing_rows if row["split"] == split_name])
        ranked = [item for item in summary.values() if item["rank1"] is not None]
        framing["by_split"][split_name] = {
            "types": len(summary),
            "rank1": sum(item["rank1"] for item in ranked),
            "n": sum(item["n"] for item in ranked),
            "expected_at_chance": len(ranked),
            "by_type": summary,
        }
    write_json(args.out / "framing_geometry.json", framing)
    slim = []
    for record in records:
        item = {key: record[key] for key in ("spin_id", "group_id", "split", "product_type", "status", "triplets", "passed_views") if key in record}
        item["valid_pairs"] = sum(1 for pair in record.get("pairs", []) if pair.get("valid"))
        slim.append(item)
    write_json(args.out / "spin_measurements.json", {"failures": failures, "spins": slim})
    log.append({"stage": "done", **disk_bytes()})
    write_json(args.out / "disk_log.json", {"checks": log, "tar_kept": False, "test_images_opened": False})
    print(json.dumps(coverage["floors"], indent=2), flush=True)


def summarize(records, failures, tertiles, assigned) -> dict:
    low = high = None
    if tertiles is not None:
        low, high = tertiles
    per_split = defaultdict(lambda: {"spins": 0, "eligible": 0, "small_pairs": 0, "triplets": 0, "by_type": defaultdict(lambda: {"spins": 0, "eligible": 0})})
    for record in records:
        bucket = per_split[record["split"]]
        bucket["spins"] += 1
        small = 0
        if low is not None:
            for pair in record["pairs"]:
                if pair.get("valid") and pair.get("change") is not None and change_bin(pair["change"], low, high) == "small":
                    small += 1
        eligible = small >= MIN_SMALL_PAIRS and record["triplets"] >= MIN_TRIPLETS
        bucket["eligible"] += int(eligible)
        bucket["small_pairs"] += small
        bucket["triplets"] += record["triplets"]
        type_bucket = bucket["by_type"][record["product_type"]]
        type_bucket["spins"] += 1
        type_bucket["eligible"] += int(eligible)
        type_bucket["type_claim_allowed"] = type_bucket["eligible"] >= 5
    group_counts = defaultdict(int)
    for group in assigned.values():
        group_counts[group["split"]] += 1
    floors = {
        "group_minimum": {"train": 100, "val": 30, "test": 30},
        "group_assigned": dict(group_counts),
        "group_floor_met": {name: group_counts[name] >= need for name, need in {"train": 100, "val": 30, "test": 30}.items()},
        "geometry_minimum": {"small_5deg_pairs": MIN_SMALL_PAIRS, "triplets": MIN_TRIPLETS},
        "thresholds_relaxed": False,
        "test_image_filter": "not run; test images were not opened",
        "eligible_after_image_rules": {split: stats["eligible"] for split, stats in per_split.items()},
        "eligible_floor_met": {
            "train": per_split["train"]["eligible"] >= 100 if "train" in per_split else False,
            "val": per_split["val"]["eligible"] >= 30 if "val" in per_split else False,
            "test": None,
        },
    }
    return {
        "floors": floors,
        "image_failures": len(failures),
        "measurements": {split: {**stats, "by_type": dict(stats["by_type"])} for split, stats in per_split.items()},
    }


if __name__ == "__main__":
    main()
