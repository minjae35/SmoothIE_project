"""Read-only check of continuous DINOv2 sampling on the existing 40 families.

No training. Patch-index matching is not used. A source feature is compared
with the feature bilinearly sampled at the flowed coordinate, at the same
coordinate, at a same-length perpendicular coordinate, and at a shuffled one.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pilot_whole_partial import SELECTION, frame_path, load_records, official_crop  # noqa: E402
from smoothie.data.abo import foreground_mask  # noqa: E402
from smoothie.engine.spatial_objective import family_mean_delta  # noqa: E402
from smoothie.models.frozen import FrozenEncoder  # noqa: E402
from validate_real_correspondence import flow_pair, make_flow, offset_pairs  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "real_correspondence"
PREVIOUS = OUT / "validation.json"
EXAMPLES = OUT / "examples"
MIN_FLOW = 0.4
MAX_FLOW = 28.0
FB_PX = 1.0
STRIDE = 4
MIN_GAP = 0.02
MIN_SHUFFLE_GAP = 0.05
MIN_FAMILY_RATE = 0.80
MIN_TRUE_COSINE = 0.80
MIN_KEPT = 30
MIN_PAIR_COVERAGE = 0.50
MIN_OCCLUSION_FAMILIES = 20
SEED = 0


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def progress(stage: str, **extra) -> None:
    payload = {"stage": stage, **extra}
    write_json(OUT / "continuous_progress.json", payload)
    print(json.dumps(payload), flush=True)


def bilinear(feature: torch.Tensor, xs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
    grid_x = (xs + 0.5) / 112.0 - 1.0
    grid_y = (ys + 0.5) / 112.0 - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1).view(1, 1, -1, 2)
    sampled = F.grid_sample(feature, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return F.normalize(sampled.view(feature.shape[1], -1).T, dim=-1)


def assert_patch_centers(feature: torch.Tensor) -> float:
    columns = torch.arange(16, device=feature.device, dtype=torch.float32) * 14 + 6.5
    rows = torch.arange(16, device=feature.device, dtype=torch.float32) * 14 + 6.5
    yy, xx = torch.meshgrid(rows, columns, indexing="ij")
    sampled = bilinear(feature, xx.reshape(-1), yy.reshape(-1)).reshape(16, 16, 768)
    reference = F.normalize(feature[0].permute(1, 2, 0), dim=-1)
    gap = float((sampled - reference).abs().max())
    if gap > 1e-4:
        raise RuntimeError(f"bilinear patch-center sampling does not recover the token, max abs {gap}")
    return gap


def encode_frames(encoder: FrozenEncoder, images: list[np.ndarray]) -> torch.Tensor:
    rows = []
    for start in range(0, len(images), 16):
        batch = torch.stack([torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1) for image in images[start : start + 16]])
        with torch.inference_mode():
            tokens = encoder.model.forward_features(encoder._prepare_batch(batch))["x_norm_patchtokens"]
        rows.append(tokens.reshape(-1, 16, 16, 768).float().cpu())
    return torch.cat(rows, dim=0)


def cosine_at(feature: torch.Tensor, source: torch.Tensor, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    if len(xs) == 0:
        return np.zeros(0, dtype=np.float64)
    sampled = bilinear(feature, torch.as_tensor(xs, device=feature.device, dtype=torch.float32), torch.as_tensor(ys, device=feature.device, dtype=torch.float32))
    return (source * sampled).sum(dim=-1).float().cpu().numpy()


def collect(mask: np.ndarray, dest_mask: np.ndarray, forward: np.ndarray, residual: np.ndarray, inside: np.ndarray, kind: str) -> dict:
    ys, xs = np.mgrid[0:224:STRIDE, 0:224:STRIDE]
    flat_y = ys.reshape(-1)
    flat_x = xs.reshape(-1)
    chosen = []
    for y, x in zip(flat_y, flat_x):
        foreground = bool(mask[y, x])
        if kind == "background" and foreground:
            continue
        if kind != "background" and not foreground:
            continue
        dx = float(forward[y, x, 0])
        dy = float(forward[y, x, 1])
        dist = float(np.hypot(dx, dy))
        if dist < MIN_FLOW or dist > MAX_FLOW:
            continue
        dest_x = x + dx
        dest_y = y + dy
        if not (0 <= dest_x <= 223 and 0 <= dest_y <= 223):
            continue
        if kind != "background" and not dest_mask[int(np.clip(round(dest_y), 0, 223)), int(np.clip(round(dest_x), 0, 223))]:
            continue
        consistent = bool(inside[y, x] and residual[y, x] <= FB_PX)
        if kind == "kept" and not consistent:
            continue
        if kind == "occluded" and consistent:
            continue
        side_x = x - dy
        side_y = y + dx
        if kind == "kept" and not (0 <= side_x <= 223 and 0 <= side_y <= 223):
            continue
        chosen.append((x, y, dest_x, dest_y, side_x, side_y, dist, float(residual[y, x])))
    if not chosen:
        empty = np.zeros(0, dtype=np.float32)
        return {"x": empty, "y": empty, "dx": empty, "dy": empty, "sx": empty, "sy": empty, "dist": empty, "fb": empty}
    array = np.asarray(chosen, dtype=np.float32)
    return {"x": array[:, 0], "y": array[:, 1], "dx": array[:, 2], "dy": array[:, 3], "sx": array[:, 4], "sy": array[:, 5], "dist": array[:, 6], "fb": array[:, 7]}


def pair_scores(left_feat: torch.Tensor, right_feat: torch.Tensor, left: np.ndarray, right: np.ndarray, dis) -> dict:
    forward, residual, inside, _map_x, _map_y = flow_pair(dis, left, right)
    mask = foreground_mask(left)
    dest_mask = foreground_mask(right)
    device = left_feat.device
    left_map = left_feat.permute(0, 3, 1, 2)
    right_map = right_feat.permute(0, 3, 1, 2)
    kept = collect(mask, dest_mask, forward, residual, inside, "kept")
    occluded = collect(mask, dest_mask, forward, residual, inside, "occluded")
    background = collect(mask, dest_mask, forward, residual, inside, "background")

    def source_of(points, feature_map):
        return bilinear(feature_map, torch.as_tensor(points["x"], device=device), torch.as_tensor(points["y"], device=device))

    result = {"kept": int(len(kept["x"])), "occluded": int(len(occluded["x"])), "background": int(len(background["x"]))}
    if len(kept["x"]):
        source = source_of(kept, left_map)
        true = cosine_at(right_map, source, kept["dx"], kept["dy"])
        zero = cosine_at(right_map, source, kept["x"], kept["y"])
        side = cosine_at(right_map, source, kept["sx"], kept["sy"])
        shift = max(1, len(kept["x"]) // 2)
        perm = (np.arange(len(kept["x"])) + shift) % len(kept["x"])
        shuffled = cosine_at(right_map, source, kept["dx"][perm], kept["dy"][perm])
        result.update({"true": true, "zero": zero, "side": side, "shuffled": shuffled, "points": kept})
    if len(occluded["x"]):
        source = source_of(occluded, left_map)
        result["occluded_true"] = cosine_at(right_map, source, occluded["dx"], occluded["dy"])
    if len(background["x"]):
        source = source_of(background, left_map)
        result["background_true"] = cosine_at(right_map, source, background["dx"], background["dy"])
        result["background_zero"] = cosine_at(right_map, source, background["x"], background["y"])
    return result


def mean_or_none(values: np.ndarray) -> float | None:
    if values is None or len(values) == 0:
        return None
    return float(np.mean(values))


def save_example(path: Path, left: np.ndarray, right: np.ndarray, points: dict) -> None:
    canvas = np.concatenate([left, right], axis=1).copy()
    step = max(1, len(points["x"]) // 60)
    for x, y, dx, dy in zip(points["x"][::step], points["y"][::step], points["dx"][::step], points["dy"][::step]):
        start = (int(round(x)), int(round(y)))
        end = (int(round(dx)) + 224, int(round(dy)))
        cv2.arrowedLine(canvas, start, end, (40, 180, 60), 1, tipLength=0.25)
        cv2.circle(canvas, end, 1, (220, 40, 40), -1)
    cv2.imwrite(str(path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def delta(left_rows: list[float], right_rows: list[float], labels: list[str]) -> dict:
    return family_mean_delta(np.asarray(left_rows, dtype=np.float64), np.asarray(right_rows, dtype=np.float64), labels, np.random.default_rng(SEED))


def main() -> None:
    if (OUT / "continuous_validation.json").exists():
        raise RuntimeError("the continuous validation already exists")
    if not PREVIOUS.exists():
        raise RuntimeError("the 40-family validation is missing")
    selection = SELECTION.stat()
    OUT.mkdir(parents=True, exist_ok=True)
    EXAMPLES.mkdir(parents=True, exist_ok=True)
    previous = json.loads(PREVIOUS.read_text())
    sample = [(row["family"], row["spin_id"]) for row in previous["families_detail"]]
    if len(sample) != 40:
        raise RuntimeError("the previous sample is not the 40 families")
    records = load_records()
    dis = make_flow()
    encoder = FrozenEncoder("dinov2_vitb14", "cuda:0")
    device = torch.device("cuda:0")
    probe = torch.zeros(1, 768, 16, 16, device=device)
    probe[0, :, 3, 5] = 1
    center_gap = assert_patch_centers(probe)
    progress("ready", families=40, center_gap=center_gap)
    pair_rows = []
    family_rows = []
    examples = []
    started = time.perf_counter()
    for index, (family, spin_id) in enumerate(sample):
        square = records[spin_id]["square"]
        azimuths = [azimuth for azimuth in range(72) if frame_path(spin_id, azimuth).exists()]
        images = [official_crop(spin_id, azimuth, square) for azimuth in azimuths]
        by_azimuth = dict(zip(azimuths, images))
        features = encode_frames(encoder, images)
        feature_of = {azimuth: features[position] for position, azimuth in enumerate(azimuths)}
        kept_counts = []
        gaps = []
        family_started = time.perf_counter()
        for pair_index, (left_az, right_az) in enumerate(offset_pairs(azimuths, 1)):
            scored = pair_scores(feature_of[left_az].unsqueeze(0).to(device), feature_of[right_az].unsqueeze(0).to(device), by_azimuth[left_az], by_azimuth[right_az], dis)
            kept_counts.append(scored["kept"])
            if "true" not in scored:
                continue
            row = {
                "family": family,
                "true": mean_or_none(scored["true"]),
                "zero": mean_or_none(scored["zero"]),
                "side": mean_or_none(scored["side"]),
                "shuffled": mean_or_none(scored["shuffled"]),
                "occluded": mean_or_none(scored.get("occluded_true")),
                "background_true": mean_or_none(scored.get("background_true")),
                "background_zero": mean_or_none(scored.get("background_zero")),
                "kept": scored["kept"],
            }
            pair_rows.append(row)
            gaps.append(row["true"] - row["zero"])
            if index in {0, 9, 19, 29, 39} and not any(item["family"] == family for item in examples) and scored["kept"] >= 20:
                path = EXAMPLES / f"{index:02d}_{spin_id}_{left_az:02d}_{right_az:02d}.png"
                save_example(path, by_azimuth[left_az], by_azimuth[right_az], scored["points"])
                examples.append({"family": family, "spin_id": spin_id, "pair": [left_az, right_az], "kept": scored["kept"], "path": str(path)})
        covered = [count for count in kept_counts if count >= MIN_KEPT]
        family_rows.append({
            "family": family,
            "spin_id": spin_id,
            "pairs": len(kept_counts),
            "pairs_with_30": len(covered),
            "pair_coverage": (len(covered) / len(kept_counts)) if kept_counts else 0.0,
            "kept_median": float(np.median(kept_counts)) if kept_counts else 0.0,
            "true_minus_zero": float(np.mean(gaps)) if gaps else None,
        })
        if index + 1 in {1, 10, 20, 40}:
            progress("family", index=index + 1, seconds=time.perf_counter() - family_started, kept_median=family_rows[-1]["kept_median"], gap=family_rows[-1]["true_minus_zero"])
    if len({row["family"] for row in pair_rows}) < 2:
        raise RuntimeError("fewer than two families produced a continuous correspondence")
    labels = [row["family"] for row in pair_rows]
    true_zero = delta([row["zero"] for row in pair_rows], [row["true"] for row in pair_rows], labels)
    true_side = delta([row["side"] for row in pair_rows], [row["true"] for row in pair_rows], labels)
    true_shuffle = delta([row["shuffled"] for row in pair_rows], [row["true"] for row in pair_rows], labels)
    true_level = delta([0.0 for _ in pair_rows], [row["true"] for row in pair_rows], labels)
    bg_rows = [row for row in pair_rows if row["background_true"] is not None and row["background_zero"] is not None]
    occ_rows = [row for row in pair_rows if row["occluded"] is not None]
    background = delta([row["background_zero"] for row in bg_rows], [row["background_true"] for row in bg_rows], [row["family"] for row in bg_rows]) if len({row["family"] for row in bg_rows}) >= 2 else None
    occlusion = delta([row["occluded"] for row in occ_rows], [row["true"] for row in occ_rows], [row["family"] for row in occ_rows]) if len({row["family"] for row in occ_rows}) >= 2 else None
    positive = [row for row in family_rows if row["true_minus_zero"] is not None and row["true_minus_zero"] > MIN_GAP]
    coverage_values = [row["pair_coverage"] for row in family_rows]
    kept_values = [row["kept_median"] for row in family_rows]
    checks = {
        "pair_coverage": float(np.median(coverage_values)) >= MIN_PAIR_COVERAGE,
        "kept_points": float(np.median(kept_values)) >= MIN_KEPT,
        "true_cosine_at_least_0.80": true_level["point"] >= MIN_TRUE_COSINE,
        "true_beats_zero_by_0.02": true_zero["ci95"][0] > MIN_GAP,
        "at_least_80_percent_of_families": len(positive) / len(family_rows) >= MIN_FAMILY_RATE,
        "true_beats_perpendicular_by_0.02": true_side["ci95"][0] > MIN_GAP,
        "true_beats_shuffled_by_0.05": true_shuffle["ci95"][0] > MIN_SHUFFLE_GAP,
        "background_gap_not_a_signal": background is not None and background["ci95"][0] <= MIN_GAP and background["point"] < 0.5 * true_zero["point"],
        "occlusion_matches_are_worse": occlusion is not None and len({row["family"] for row in occ_rows}) >= MIN_OCCLUSION_FAMILIES and occlusion["ci95"][0] > 0.0,
    }
    report = {
        "training": False,
        "official_eval": False,
        "test_or_davis": False,
        "sample": "the same 40 families as real_correspondence/validation.json",
        "sampling": "bilinear on the 16x16 normalized DINOv2 patch tokens, align_corners false, token centered in its 14px cell",
        "controls": {"zero": "same pixel in the other view", "perpendicular": "flow rotated 90 degrees, same length", "shuffled": "destinations shifted by half the point list"},
        "gates": {"min_gap": MIN_GAP, "min_shuffle_gap": MIN_SHUFFLE_GAP, "min_family_rate": MIN_FAMILY_RATE, "min_true_cosine": MIN_TRUE_COSINE, "min_kept": MIN_KEPT, "min_pair_coverage": MIN_PAIR_COVERAGE},
        "center_alignment_max_abs": center_gap,
        "seconds": time.perf_counter() - started,
        "true_minus_zero": true_zero,
        "true_minus_perpendicular": true_side,
        "true_minus_shuffled": true_shuffle,
        "true_cosine": true_level,
        "background_true_minus_zero": background,
        "consistent_minus_occluded": occlusion,
        "families_with_gap_above_0.02": len(positive),
        "families": len(family_rows),
        "checks": checks,
        "go": all(checks.values()),
        "family_results": family_rows,
        "examples": examples,
        "selection_json_updated": False,
    }
    if SELECTION.stat().st_mtime != selection.st_mtime or SELECTION.stat().st_size != selection.st_size:
        raise RuntimeError("selection.json changed")
    write_json(OUT / "continuous_validation.json", report)
    progress("done", go=report["go"], gap=true_zero["point"], ci=true_zero["ci95"])


if __name__ == "__main__":
    main()
