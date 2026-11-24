"""ABO 5° spin correspondence check. No training.

Optical flow on the official 224 crop, then forward-backward consistency and
the existing white-background mask. The gates below are fixed before the
sample is measured. A 10° pass is recorded only as context. The training
decision uses the 5° gates.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pilot_whole_partial import (  # noqa: E402
    SELECTION,
    assign_split,
    frame_path,
    load_records,
    official_crop,
    shift_white,
)
from smoothie.data.abo import ROI_AZIMUTHS, adjacent_azimuths, endpoint_pairs, foreground_mask, mask_bbox  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "real_correspondence"
N_FAMILIES = 40
FB_PX = 1.0
MIN_FLOW = 0.4
MAX_FLOW = 28.0
MIN_CROSS = 12
MIN_ROWS = 3
MIN_COLS = 4
MIN_XSPAN = 0.25
MIN_INTERIOR = 0.20
MIN_PAIR_FRACTION = 0.70
MIN_FAMILY_FRACTION = 0.80
MIN_CROSS_MEDIAN = 12.0
PHOTON_BETTER = 0.5
PHOTON_INFORMATIVE = 3.0
MIN_WARP_BETTER = 0.60
MIN_INFORMATIVE_PAIRS = 0.50
MAX_FG_FB_FAIL = 0.40
MAX_BG_FLOW = 0.75
MIN_FG_FLOW = 1.0
MIN_HORIZONTAL = 0.65
PATCH = 14
GRID = 16


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def progress(stage: str, **extra) -> None:
    payload = {"stage": stage, **extra}
    write_json(OUT / "progress.json", payload)
    print(json.dumps(payload), flush=True)


def quantile(values: list[float]) -> dict | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "median": float(np.median(array)),
        "mean": float(array.mean()),
        "p25": float(np.quantile(array, 0.25)),
        "p75": float(np.quantile(array, 0.75)),
    }


def make_flow():
    return cv2.DISOpticalFlow_create(cv2.DISOpticalFlow_PRESET_MEDIUM)


def flow_pair(dis, left: np.ndarray, right: np.ndarray):
    gray_left = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
    gray_right = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)
    forward = dis.calc(gray_left, gray_right, None)
    backward = dis.calc(gray_right, gray_left, None)
    height, width = gray_left.shape
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    map_x = grid_x + forward[..., 0]
    map_y = grid_y + forward[..., 1]
    back_x = cv2.remap(backward[..., 0], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    back_y = cv2.remap(backward[..., 1], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    residual = np.sqrt((forward[..., 0] + back_x) ** 2 + (forward[..., 1] + back_y) ** 2)
    inside = (map_x >= 0) & (map_x <= width - 1) & (map_y >= 0) & (map_y <= height - 1)
    return forward, residual, inside, map_x, map_y


def patch_fraction(mask: np.ndarray) -> np.ndarray:
    return mask.reshape(GRID, PATCH, GRID, PATCH).mean(axis=(1, 3))


def offset_pairs(azimuths: list[int], step: int) -> list[tuple[int, int]]:
    ordered = sorted(set(azimuths))
    present = set(ordered)
    closed = present == set(range(72))
    found = []
    for azimuth in ordered:
        other = (azimuth + step) % 72 if closed else azimuth + step
        if other not in present:
            continue
        if not closed and other != azimuth + step:
            continue
        if azimuth in ROI_AZIMUTHS or other in ROI_AZIMUTHS:
            continue
        found.append((azimuth, other))
    return found


def check_shift(dis) -> dict:
    rng = np.random.default_rng(0)
    image = np.full((224, 224, 3), 255, np.uint8)
    image[40:180, 40:180] = rng.integers(0, 180, size=(140, 140, 3), dtype=np.uint8)
    shifted = shift_white(image, 3, 0)
    forward, residual, inside, _map_x, _map_y = flow_pair(dis, image, shifted)
    mask = np.zeros((224, 224), dtype=bool)
    mask[50:170, 50:170] = True
    dx = forward[..., 0][mask]
    dy = forward[..., 1][mask]
    fb = residual[mask]
    ok = bool(abs(float(np.median(dx)) - 3.0) <= 0.6 and abs(float(np.median(dy))) <= 0.4 and float(np.median(fb)) <= 0.75 and float(inside[mask].mean()) >= 0.95)
    return {"median_dx": float(np.median(dx)), "median_dy": float(np.median(dy)), "median_fb": float(np.median(fb)), "passed": ok}


def measure_pair(dis, left: np.ndarray, right: np.ndarray) -> dict:
    forward, residual, inside, map_x, map_y = flow_pair(dis, left, right)
    mask_left = foreground_mask(left)
    mask_right = foreground_mask(right)
    fraction_left = patch_fraction(mask_left)
    fraction_right = patch_fraction(mask_right)
    magnitude = np.sqrt(forward[..., 0] ** 2 + forward[..., 1] ** 2)
    background = ~mask_left
    foreground = mask_left
    moving = foreground & (magnitude > MIN_FLOW)
    fail = moving & (~inside | (residual > FB_PX))
    box = mask_bbox(mask_left)
    kept_rows, kept_cols = [], []
    interior = 0
    fb_kept = []
    dx_kept, dy_kept = [], []
    warp_better = 0
    zero_errors = []
    same_patch = 0
    if box is not None:
        x0, y0, x1, y1 = box
        width = max(1, x1 - x0)
        height = max(1, y1 - y0)
        inner = (x0 + 0.2 * width, y0 + 0.2 * height, x1 - 0.2 * width, y1 - 0.2 * height)
    else:
        width = 1
        inner = (0, 0, 0, 0)
    warped = cv2.remap(right, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    for row in range(GRID):
        for col in range(GRID):
            if fraction_left[row, col] < 0.5:
                continue
            y = row * PATCH + PATCH // 2
            x = col * PATCH + PATCH // 2
            if not inside[y, x] or residual[y, x] > FB_PX:
                continue
            dist = float(magnitude[y, x])
            if dist < MIN_FLOW or dist > MAX_FLOW:
                continue
            dest_col = int(np.clip(np.floor(map_x[y, x] / PATCH), 0, GRID - 1))
            dest_row = int(np.clip(np.floor(map_y[y, x] / PATCH), 0, GRID - 1))
            if fraction_right[dest_row, dest_col] < 0.5:
                continue
            if dest_row == row and dest_col == col:
                same_patch += 1
                continue
            kept_rows.append(row)
            kept_cols.append(col)
            fb_kept.append(float(residual[y, x]))
            dx_kept.append(float(forward[y, x, 0]))
            dy_kept.append(float(forward[y, x, 1]))
            source = left[y, x].astype(np.float32)
            zero_error = float(np.abs(source - right[y, x].astype(np.float32)).mean())
            warp_error = float(np.abs(source - warped[y, x].astype(np.float32)).mean())
            zero_errors.append(zero_error)
            warp_better += int(warp_error + PHOTON_BETTER < zero_error)
            if inner[0] <= x < inner[2] and inner[1] <= y < inner[3]:
                interior += 1
    count = len(kept_rows)
    columns = len(set(kept_cols))
    rows = len(set(kept_rows))
    if count:
        span = (max(col * PATCH + PATCH // 2 for col in kept_cols) - min(col * PATCH + PATCH // 2 for col in kept_cols)) / width
        horizontal = float(np.median(np.abs(dx_kept) / (np.abs(dx_kept) + np.abs(dy_kept) + 1e-6)))
        warp_fraction = warp_better / count
        informative = float(np.median(zero_errors)) > PHOTON_INFORMATIVE
    else:
        span = 0.0
        horizontal = 0.0
        warp_fraction = 0.0
        informative = False
    usable = bool(count >= MIN_CROSS and columns >= MIN_COLS and rows >= MIN_ROWS and span >= MIN_XSPAN and (interior / count if count else 0.0) >= MIN_INTERIOR)
    return {
        "cross_patch": count,
        "same_patch": same_patch,
        "columns": columns,
        "rows": rows,
        "xspan": float(span),
        "interior_fraction": (interior / count) if count else 0.0,
        "fb_median": float(np.median(fb_kept)) if fb_kept else None,
        "horizontal": horizontal,
        "warp_better_fraction": warp_fraction,
        "zero_error_median": float(np.median(zero_errors)) if zero_errors else None,
        "informative": informative,
        "usable": usable,
        "bg_flow": float(np.median(magnitude[background])) if background.any() else None,
        "fg_flow": float(np.median(magnitude[foreground])) if foreground.any() else None,
        "fg_fb_fail": float(fail.mean() / moving.mean()) if moving.any() else None,
        "foreground_fraction": float(mask_left.mean()),
    }


def family_summary(pairs: list[dict]) -> dict:
    def values(key):
        return [row[key] for row in pairs if row.get(key) is not None]

    usable = [row for row in pairs if row["usable"]]
    informative = [row for row in pairs if row["informative"]]
    matched = [row for row in pairs if row["cross_patch"] > 0]
    return {
        "pairs": len(pairs),
        "usable_pairs": len(usable),
        "usable_fraction": (len(usable) / len(pairs)) if pairs else 0.0,
        "cross_patch_median": float(np.median([row["cross_patch"] for row in pairs])) if pairs else 0.0,
        "same_patch_median": float(np.median([row["same_patch"] for row in pairs])) if pairs else 0.0,
        "informative_fraction": (len(informative) / len(pairs)) if pairs else 0.0,
        "warp_better_median": float(np.median([row["warp_better_fraction"] for row in informative])) if informative else None,
        "bg_flow": quantile(values("bg_flow")),
        "fg_flow": quantile(values("fg_flow")),
        "fg_fb_fail": quantile(values("fg_fb_fail")),
        "horizontal": quantile([row["horizontal"] for row in matched]),
        "xspan": quantile([row["xspan"] for row in matched]),
        "interior": quantile([row["interior_fraction"] for row in matched]),
        "columns": quantile([row["columns"] for row in matched]),
        "rows": quantile([row["rows"] for row in matched]),
        "family_usable": bool(len(pairs) >= 12 and (len(usable) / len(pairs) if pairs else 0.0) >= MIN_PAIR_FRACTION),
    }


def decide(offset: str, families: list[dict], shift_ok: bool) -> dict:
    usable = [row[offset]["family_usable"] for row in families]
    cross = [row[offset]["cross_patch_median"] for row in families]
    informative = [row[offset]["informative_fraction"] for row in families]
    warp = [row[offset]["warp_better_median"] for row in families if row[offset]["warp_better_median"] is not None]
    bg = [row[offset]["bg_flow"]["median"] for row in families if row[offset]["bg_flow"]]
    fg = [row[offset]["fg_flow"]["median"] for row in families if row[offset]["fg_flow"]]
    fail = [row[offset]["fg_fb_fail"]["median"] for row in families if row[offset]["fg_fb_fail"]]
    horizontal = [row[offset]["horizontal"]["median"] for row in families if row[offset]["horizontal"]]
    xspan = [row[offset]["xspan"]["median"] for row in families if row[offset]["xspan"]]
    interior = [row[offset]["interior"]["median"] for row in families if row[offset]["interior"]]
    columns = [row[offset]["columns"]["median"] for row in families if row[offset]["columns"]]
    rows = [row[offset]["rows"]["median"] for row in families if row[offset]["rows"]]
    checks = {
        "shift_pipeline": shift_ok,
        "family_coverage": float(np.mean(usable)) >= MIN_FAMILY_FRACTION,
        "cross_patch_count": float(np.median(cross)) >= MIN_CROSS_MEDIAN,
        "background_flow_quiet": float(np.median(bg)) <= MAX_BG_FLOW if bg else False,
        "foreground_has_motion": float(np.median(fg)) >= MIN_FG_FLOW if fg else False,
        "flow_is_horizontal": float(np.median(horizontal)) >= MIN_HORIZONTAL if horizontal else False,
        "photometry_informative": float(np.median(informative)) >= MIN_INFORMATIVE_PAIRS,
        "warp_beats_zero_flow": float(np.median(warp)) >= MIN_WARP_BETTER if warp else False,
        "occlusion_not_majority": float(np.median(fail)) <= MAX_FG_FB_FAIL if fail else False,
        "spread_columns": float(np.median(columns)) >= MIN_COLS if columns else False,
        "spread_rows": float(np.median(rows)) >= MIN_ROWS if rows else False,
        "spread_x": float(np.median(xspan)) >= MIN_XSPAN if xspan else False,
        "not_only_silhouette": float(np.median(interior)) >= MIN_INTERIOR if interior else False,
    }
    return {"checks": checks, "passed": all(checks.values()), "family_usable_fraction": float(np.mean(usable)), "cross_patch_median": float(np.median(cross))}


def main() -> None:
    if (OUT / "validation.json").exists():
        raise RuntimeError("the correspondence validation already exists")
    OUT.mkdir(parents=True, exist_ok=True)
    selection = SELECTION.stat()
    dis = make_flow()
    shift = check_shift(dis)
    progress("shift_check", **shift)
    if not shift["passed"]:
        raise RuntimeError(f"the flow pipeline failed the 3px shift check: {shift}")
    assigned = assign_split(load_records())
    chosen = assigned["fit_families"][:N_FAMILIES]
    if len(chosen) != N_FAMILIES:
        raise RuntimeError("the fit list does not have 40 families")
    holdout = set(assigned["internal_holdout"])
    if set(chosen) & holdout:
        raise RuntimeError("the probe overlaps the reserved holdout")
    progress("sample", families=N_FAMILIES)
    families = []
    started = time.perf_counter()
    for index, family in enumerate(chosen, start=1):
        spin_id = assigned["chosen"][family]
        record = assigned["records"][spin_id]
        square = record["square"]
        azimuths = [azimuth for azimuth in range(72) if frame_path(spin_id, azimuth).exists()]
        images = {azimuth: official_crop(spin_id, azimuth, square) for azimuth in azimuths}
        family_started = time.perf_counter()
        measured = {}
        for step, name in ((1, "deg5"), (2, "deg10")):
            rows = []
            for left, right in offset_pairs(azimuths, step):
                rows.append(measure_pair(dis, images[left], images[right]))
            measured[name] = family_summary(rows)
        families.append({"family": family, "spin_id": spin_id, "frames": len(azimuths), "seconds": time.perf_counter() - family_started, **measured})
        if index in {1, 10, 20, 40}:
            progress("family", index=index, seconds=families[-1]["seconds"], usable5=measured["deg5"]["usable_fraction"], cross5=measured["deg5"]["cross_patch_median"])
    elapsed = time.perf_counter() - started
    decision5 = decide("deg5", families, shift["passed"])
    decision10 = decide("deg10", families, shift["passed"])
    report = {
        "training": False,
        "official_eval": False,
        "test_or_davis": False,
        "sample": "first 40 families of the existing seed-0 fit list, after the reserved 64-family holdout",
        "families": N_FAMILIES,
        "holdout_overlap": 0,
        "flow": "DIS medium",
        "fb_px": FB_PX,
        "foreground": "existing white-background mask, patch kept only when both ends are at least half foreground",
        "cross_patch_means": "destination patch index differs from the source patch",
        "gates": {
            "family_usable_fraction_min": MIN_FAMILY_FRACTION,
            "pair_usable_fraction_min": MIN_PAIR_FRACTION,
            "cross_patch_median_min": MIN_CROSS_MEDIAN,
            "rows_min": MIN_ROWS,
            "columns_min": MIN_COLS,
            "xspan_min": MIN_XSPAN,
            "interior_fraction_min": MIN_INTERIOR,
            "bg_flow_max": MAX_BG_FLOW,
            "fg_flow_min": MIN_FG_FLOW,
            "horizontal_min": MIN_HORIZONTAL,
            "informative_pair_fraction_min": MIN_INFORMATIVE_PAIRS,
            "warp_better_fraction_min": MIN_WARP_BETTER,
            "fg_fb_fail_max": MAX_FG_FB_FAIL,
        },
        "co3d_reference": {
            "usable_sequences": 27,
            "train_sequences": 68,
            "small_visible": 46,
            "small_confident": 12,
            "coverage_ok": False,
            "signal_ok": False,
            "reason": "most sequences had no point cloud, and the sequences that did had only a few confident patches",
        },
        "shift_check": shift,
        "seconds": elapsed,
        "seconds_per_family": elapsed / N_FAMILIES,
        "deg5": decision5,
        "deg10_context_only": decision10,
        "training_go": bool(decision5["passed"]),
        "families_detail": [
            {
                "family": row["family"],
                "spin_id": row["spin_id"],
                "frames": row["frames"],
                "deg5_usable_fraction": row["deg5"]["usable_fraction"],
                "deg5_cross_median": row["deg5"]["cross_patch_median"],
                "deg5_same_median": row["deg5"]["same_patch_median"],
                "deg5_informative": row["deg5"]["informative_fraction"],
                "deg10_usable_fraction": row["deg10"]["usable_fraction"],
                "deg10_cross_median": row["deg10"]["cross_patch_median"],
            }
            for row in families
        ],
        "pooled": {
            "deg5": {
                "usable_fraction": quantile([row["deg5"]["usable_fraction"] for row in families]),
                "cross_patch": quantile([row["deg5"]["cross_patch_median"] for row in families]),
                "same_patch": quantile([row["deg5"]["same_patch_median"] for row in families]),
                "informative": quantile([row["deg5"]["informative_fraction"] for row in families]),
                "warp_better": quantile([row["deg5"]["warp_better_median"] for row in families if row["deg5"]["warp_better_median"] is not None]),
                "bg_flow": quantile([row["deg5"]["bg_flow"]["median"] for row in families if row["deg5"]["bg_flow"]]),
                "fg_flow": quantile([row["deg5"]["fg_flow"]["median"] for row in families if row["deg5"]["fg_flow"]]),
                "fg_fb_fail": quantile([row["deg5"]["fg_fb_fail"]["median"] for row in families if row["deg5"]["fg_fb_fail"]]),
                "horizontal": quantile([row["deg5"]["horizontal"]["median"] for row in families if row["deg5"]["horizontal"]]),
                "xspan": quantile([row["deg5"]["xspan"]["median"] for row in families if row["deg5"]["xspan"]]),
                "interior": quantile([row["deg5"]["interior"]["median"] for row in families if row["deg5"]["interior"]]),
            },
            "deg10": {
                "usable_fraction": quantile([row["deg10"]["usable_fraction"] for row in families]),
                "cross_patch": quantile([row["deg10"]["cross_patch_median"] for row in families]),
                "same_patch": quantile([row["deg10"]["same_patch_median"] for row in families]),
            },
        },
    }
    if SELECTION.stat().st_mtime != selection.st_mtime or SELECTION.stat().st_size != selection.st_size:
        raise RuntimeError("selection.json changed")
    write_json(OUT / "validation.json", report)
    progress("done", training_go=report["training_go"], family_usable=decision5["family_usable_fraction"], cross=decision5["cross_patch_median"])


if __name__ == "__main__":
    main()
