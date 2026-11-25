"""Frozen-encoder cross-view probe. Decoder only, 100 AdamW steps.

The Proposed encoder is not loaded. Unit CLS comes from the saved train and
internal-dev caches. This does not update the encoder, search hyperparameters,
or score A+B.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import (  # noqa: E402
    WHOLE,
    family_rows,
    load_pair_table,
    paired_interval,
    choose_families,
)
from pilot_second_order import collect_windows  # noqa: E402
from pilot_whole_partial import SELECTION, fixed_crop, frame_path  # noqa: E402
from smoothie.data.abo import foreground_mask  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "cross_view_probe"
TRAIN_FEATURES = ROOT / "outputs" / "smoothie_analysis" / "target_distill" / "train_targets.npz"
DEV_FEATURES = ROOT / "outputs" / "smoothie_analysis" / "vjepa_b" / "features.npz"
PROTOCOL = ROOT / "outputs" / "smoothie_analysis" / "metric_validity" / "protocol.json"
TERTILES = ROOT / "outputs" / "abo_prep" / "train_tertiles.json"
README = ROOT / "README.md"
PROPOSED = ROOT / "outputs" / "smoothie_analysis" / "smooth_distill" / "proposed.pt"
STEPS = 100
FAMILIES_PER_STEP = 8
SOURCES = 5
LR = 1e-3
SEED = 0
OFFSET = 6


def stamp(path: Path) -> tuple[int, float]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime


def category_of(family: str) -> str:
    return family.rsplit("|", 1)[-1]


def resize64(image: Image.Image) -> np.ndarray:
    return np.asarray(image.resize((64, 64), Image.Resampling.BICUBIC), dtype=np.uint8)


def load_spin(row: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    images = np.zeros((72, 64, 64, 3), dtype=np.uint8)
    masks = np.zeros((72, 64, 64), dtype=bool)
    failed = np.ones(72, dtype=bool)
    for azimuth in range(72):
        path = frame_path(row["spin_id"], azimuth)
        if not path.exists():
            continue
        whole, _mask, info = fixed_crop(path, row["square"])
        small = resize64(whole)
        mask = foreground_mask(small)
        images[azimuth] = small
        masks[azimuth] = mask
        failed[azimuth] = bool(info["canvas_failed"] or info["crop_empty"] or not mask.any() or mask.all())
    return images, masks, failed


def load_split(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with ThreadPoolExecutor(max_workers=16) as pool:
        loaded = list(pool.map(load_spin, rows))
    images = np.stack([item[0] for item in loaded])
    masks = np.stack([item[1] for item in loaded])
    failed = np.stack([item[2] for item in loaded])
    return images, masks, failed


class CrossViewDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(769, 8 * 8 * 32)
        self.convs = nn.ModuleList(
            [
                nn.Conv2d(32, 32, 3, padding=1),
                nn.Conv2d(32, 32, 3, padding=1),
                nn.Conv2d(32, 3, 3, padding=1),
            ]
        )

    def forward(self, features: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
        hidden = self.fc(torch.cat([features, sign], dim=-1)).view(-1, 32, 8, 8)
        for index, conv in enumerate(self.convs):
            hidden = F.interpolate(hidden, scale_factor=2, mode="nearest")
            hidden = conv(hidden)
            if index < len(self.convs) - 1:
                hidden = F.relu(hidden)
        return torch.sigmoid(hidden)


def unique_pairs(windows: list[dict], spin_index: dict[str, int]) -> list[tuple[int, int, float, int]]:
    found = set()
    for window in windows:
        family_index = spin_index[window["spin_id"]]
        for azimuth in window["slots"][:SOURCES]:
            azimuth = int(azimuth)
            for sign, delta in ((1.0, OFFSET), (-1.0, -OFFSET)):
                found.add((family_index, azimuth, sign, (azimuth + delta) % 72))
    return sorted(found)


def pixel_errors(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    difference = (prediction - target).abs().mean(dim=1)
    foreground = mask
    background = ~mask
    foreground_count = foreground.sum(dim=(1, 2)).clamp(min=1)
    background_count = background.sum(dim=(1, 2)).clamp(min=1)
    foreground_error = (difference * foreground).sum(dim=(1, 2)) / foreground_count
    background_error = (difference * background).sum(dim=(1, 2)) / background_count
    weighted = 0.5 * foreground_error + 0.5 * background_error
    full = difference.mean(dim=(1, 2))
    return foreground_error, weighted, full


def as_float(image: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(0, 3, 1, 2).float() / 255.0
    return tensor


def masked_mean(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor | None:
    if int(valid.sum()) == 0:
        return None
    return values[valid].mean()


def family_means(pairs: list[tuple[int, int, float, int]], values: np.ndarray, valid: np.ndarray, names: list[str]) -> dict[str, float]:
    totals: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for pair, value, ok in zip(pairs, values, valid):
        if not ok:
            continue
        name = names[pair[0]]
        totals[name] += float(value)
        counts[name] += 1
    return {name: totals[name] / counts[name] for name in totals}


def contrast(reference: dict[str, float], candidate: dict[str, float]) -> dict | None:
    if len(set(reference) & set(candidate)) < 2:
        return None
    return paired_interval(reference, candidate)


def excludes_zero(row: dict | None, lower: bool) -> bool:
    if row is None:
        return False
    if lower:
        return bool(row["point"] > 0 and row["ci95"][0] > 0)
    return bool(row["point"] < 0 and row["ci95"][1] < 0)


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    guarded = {str(path): stamp(path) for path in (SELECTION, README, PROPOSED, PROTOCOL)}
    manifest = json.loads(WHOLE.read_text())
    confirmation = set(json.loads(PROTOCOL.read_text())["protocol"]["confirmation_split"]["families"])
    train_names = list(manifest["families"])
    dev_names = choose_families()["internal_dev"]
    if len(train_names) != 162 or len(dev_names) != 64:
        raise RuntimeError("the saved train or internal-dev roster changed size")
    if set(train_names) & set(dev_names) or set(train_names) & confirmation or set(dev_names) & confirmation:
        raise RuntimeError("train, internal-dev, or the reserved 32 overlap")
    edges = json.loads(TERTILES.read_text())["edges"]
    small_max = float(edges["small_max"])
    low, high = small_max, float(edges["moderate_max"])
    train_rows = family_rows(train_names)
    dev_rows = family_rows(dev_names)
    if any(not row["closed"] for row in train_rows + dev_rows):
        raise RuntimeError("a selected family is not a closed 72-view spin")
    train_pairs = load_pair_table({row["spin_id"] for row in train_rows})
    dev_pair_table = load_pair_table({row["spin_id"] for row in dev_rows})
    train_windows = collect_windows(train_rows, train_pairs, low, high)
    dev_windows = collect_windows(dev_rows, dev_pair_table, low, high)
    if len(train_windows) != 3049 or len(dev_windows) != 1199:
        raise RuntimeError("the locked smoothness window counts changed")
    train_window_families = {window["family"] for window in train_windows}
    dev_window_families = {window["family"] for window in dev_windows}
    if train_window_families != set(train_names) or dev_window_families != set(dev_names):
        raise RuntimeError("smoothness windows do not cover every selected family")

    train_bank = np.load(TRAIN_FEATURES)
    if list(train_bank["families"]) != train_names or list(train_bank["spins"]) != [row["spin_id"] for row in train_rows]:
        raise RuntimeError("the train feature cache is not in manifest order")
    train_features = np.array(train_bank["proposed"], dtype=np.float32, copy=True)
    dev_bank = np.load(DEV_FEATURES)
    expected = [(row["spin_id"], azimuth) for row in dev_rows for azimuth in range(72)]
    got = list(zip([str(item) for item in dev_bank["spins"]], [int(item) for item in dev_bank["azimuths"]]))
    if got != expected or dev_bank["proposed_cls"].shape != (64 * 72, 768):
        raise RuntimeError("the internal-dev feature cache is not the full 72-view grid")
    dev_features = np.array(dev_bank["proposed_cls"], dtype=np.float32, copy=True).reshape(64, 72, 768)
    for name, bank in (("train", train_features), ("dev", dev_features)):
        norms = np.linalg.norm(bank, axis=-1)
        if float(np.max(np.abs(norms - 1.0))) > 1e-3:
            raise RuntimeError(f"the {name} cache is not unit length")
    print(json.dumps({"stage": "cache_ok", "seconds": round(time.perf_counter() - started, 2)}), flush=True)

    train_images, train_masks, train_failed = load_split(train_rows)
    dev_images, dev_masks, dev_failed = load_split(dev_rows)
    print(json.dumps({"stage": "images", "seconds": round(time.perf_counter() - started, 2)}), flush=True)
    if time.perf_counter() - started > 12 * 60:
        raise RuntimeError("image preparation exceeded the remaining budget")

    train_index = {row["spin_id"]: index for index, row in enumerate(train_rows)}
    dev_index = {row["spin_id"]: index for index, row in enumerate(dev_rows)}
    train_pairs_unique = unique_pairs(train_windows, train_index)
    dev_pairs_unique = unique_pairs(dev_windows, dev_index)

    def valid_target(failed: np.ndarray, pair: tuple[int, int, float, int]) -> bool:
        return not bool(failed[pair[0], pair[3]])

    train_valid = np.array([valid_target(train_failed, pair) for pair in train_pairs_unique])
    dev_valid = np.array([valid_target(dev_failed, pair) for pair in dev_pairs_unique])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def copy_errors(images: np.ndarray, masks: np.ndarray, pairs: list[tuple[int, int, float, int]], valid: np.ndarray) -> dict[str, np.ndarray]:
        kept = [pair for pair, ok in zip(pairs, valid) if ok]
        if not kept:
            raise RuntimeError("no target mask survived")
        source = as_float(np.stack([images[pair[0], pair[1]] for pair in kept])).to(device)
        target = as_float(np.stack([images[pair[0], pair[3]] for pair in kept])).to(device)
        mask = torch.from_numpy(np.stack([masks[pair[0], pair[3]] for pair in kept])).to(device)
        foreground, weighted, full = pixel_errors(source, target, mask)
        return {
            "foreground": foreground.detach().cpu().numpy(),
            "weighted": weighted.detach().cpu().numpy(),
            "full": full.detach().cpu().numpy(),
            "kept": kept,
        }

    train_copy = copy_errors(train_images, train_masks, train_pairs_unique, train_valid)
    copy_by_family = family_means(
        [(item[0], item[1], 0.0, item[3]) for item in train_copy["kept"]],
        train_copy["weighted"],
        np.ones(len(train_copy["kept"]), dtype=bool),
        train_names,
    )
    scale = float(np.mean(list(copy_by_family.values())))
    if not np.isfinite(scale) or scale < 1e-6:
        raise RuntimeError("the copy baseline is at the numerical floor")

    windows_by_family: dict[str, list[dict]] = defaultdict(list)
    for window in train_windows:
        windows_by_family[window["family"]].append(window)
    trainable = [name for name in train_names if windows_by_family[name]]
    torch.manual_seed(SEED)
    decoder = CrossViewDecoder().to(device)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=LR, weight_decay=0.01)
    generator = np.random.default_rng(SEED)
    history = []
    skipped = 0
    decoder.train()
    for step in range(STEPS):
        chosen = generator.choice(len(trainable), size=FAMILIES_PER_STEP, replace=False)
        batch_features = []
        batch_signs = []
        batch_targets = []
        batch_masks = []
        for pick in chosen:
            family = trainable[int(pick)]
            family_windows = windows_by_family[family]
            window = family_windows[int(generator.integers(len(family_windows)))]
            family_index = train_index[window["spin_id"]]
            for azimuth in [int(slot) for slot in window["slots"][:SOURCES]]:
                for sign, delta in ((1.0, OFFSET), (-1.0, -OFFSET)):
                    target_azimuth = (azimuth + delta) % 72
                    if train_failed[family_index, target_azimuth]:
                        continue
                    batch_features.append(train_features[family_index, azimuth])
                    batch_signs.append([sign])
                    batch_targets.append(train_images[family_index, target_azimuth])
                    batch_masks.append(train_masks[family_index, target_azimuth])
        if not batch_features:
            skipped += 1
            history.append({"step": step + 1, "loss": None, "predictions": 0})
            continue
        features = torch.tensor(np.stack(batch_features), device=device)
        signs = torch.tensor(np.asarray(batch_signs, dtype=np.float32), device=device)
        targets = as_float(np.stack(batch_targets)).to(device)
        masks = torch.from_numpy(np.stack(batch_masks)).to(device)
        optimizer.zero_grad(set_to_none=True)
        foreground, weighted, _full = pixel_errors(decoder(features, signs), targets, masks)
        loss = weighted.mean() / scale
        loss.backward()
        optimizer.step()
        history.append({"step": step + 1, "loss": float(loss.detach()), "predictions": int(features.shape[0]), "foreground": float(foreground.mean().detach())})
        if (step + 1) in {1, 25, 50, 100}:
            print(json.dumps({"stage": "step", **history[-1]}), flush=True)
    decoder.eval()
    print(json.dumps({"stage": "trained", "seconds": round(time.perf_counter() - started, 2), "scale": scale, "skipped": skipped}), flush=True)

    def predict(features: np.ndarray, signs: np.ndarray) -> torch.Tensor:
        rows = []
        for start in range(0, len(features), 256):
            feature_tensor = torch.tensor(features[start : start + 256], device=device)
            sign_tensor = torch.tensor(signs[start : start + 256], device=device)
            with torch.inference_mode():
                rows.append(decoder(feature_tensor, sign_tensor).cpu())
        return torch.cat(rows)

    kept_dev = [pair for pair, ok in zip(dev_pairs_unique, dev_valid) if ok]
    if len({dev_names[pair[0]] for pair in kept_dev}) < 2:
        raise RuntimeError("internal-dev does not have two families with a usable target mask")
    source_features = np.stack([dev_features[pair[0], pair[1]] for pair in kept_dev]).astype(np.float32)
    signs = np.asarray([[pair[2]] for pair in kept_dev], dtype=np.float32)
    targets = as_float(np.stack([dev_images[pair[0], pair[3]] for pair in kept_dev]))
    masks = torch.from_numpy(np.stack([dev_masks[pair[0], pair[3]] for pair in kept_dev]))
    predicted = predict(source_features, signs)
    flipped = predict(source_features, -signs)
    copied = as_float(np.stack([dev_images[pair[0], pair[1]] for pair in kept_dev]))
    pred_fg, pred_w, pred_full = pixel_errors(predicted, targets, masks)
    flip_fg, flip_w, flip_full = pixel_errors(flipped, targets, masks)
    copy_fg, copy_w, copy_full = pixel_errors(copied, targets, masks)

    by_category: dict[str, list[int]] = defaultdict(list)
    for index, name in enumerate(dev_names):
        by_category[category_of(name)].append(index)
    negatives = {index: [other for other in by_category[category_of(dev_names[index])] if other != index] for index in range(len(dev_names))}
    missing_swap = {dev_names[index]: "no other internal-dev family in the same category" for index, choices in negatives.items() if not choices}
    swap_jobs = []
    for pair_index, pair in enumerate(kept_dev):
        for other in negatives[pair[0]]:
            swap_jobs.append((pair_index, other))
    if swap_jobs:
        swap_features = np.stack([dev_features[other, kept_dev[pair_index][1]] for pair_index, other in swap_jobs]).astype(np.float32)
        swap_signs = np.asarray([[kept_dev[pair_index][2]] for pair_index, _other in swap_jobs], dtype=np.float32)
        swap_prediction = predict(swap_features, swap_signs)
        swap_targets = targets[[pair_index for pair_index, _other in swap_jobs]]
        swap_masks = masks[[pair_index for pair_index, _other in swap_jobs]]
        swap_fg, swap_w, swap_full = pixel_errors(swap_prediction, swap_targets, swap_masks)
        swap_fg_np = swap_fg.numpy()
        swap_w_np = swap_w.numpy()
        swap_full_np = swap_full.numpy()
    else:
        swap_fg_np = np.zeros(0)
        swap_w_np = np.zeros(0)
        swap_full_np = np.zeros(0)

    def pooled_swap(values: np.ndarray) -> dict[str, float]:
        totals: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
        per_pair: dict[int, list[float]] = defaultdict(list)
        for (pair_index, _other), value in zip(swap_jobs, values):
            per_pair[pair_index].append(float(value))
        for pair_index, samples in per_pair.items():
            name = dev_names[kept_dev[pair_index][0]]
            totals[name] += float(np.mean(samples))
            counts[name] += 1
        return {name: totals[name] / counts[name] for name in totals}

    ones = np.ones(len(kept_dev), dtype=bool)
    columns = {
        "prediction": {
            "foreground": family_means(kept_dev, pred_fg.numpy(), ones, dev_names),
            "weighted": family_means(kept_dev, pred_w.numpy(), ones, dev_names),
            "full": family_means(kept_dev, pred_full.numpy(), ones, dev_names),
        },
        "copy": {
            "foreground": family_means(kept_dev, copy_fg.numpy(), ones, dev_names),
            "weighted": family_means(kept_dev, copy_w.numpy(), ones, dev_names),
            "full": family_means(kept_dev, copy_full.numpy(), ones, dev_names),
        },
        "flipped": {
            "foreground": family_means(kept_dev, flip_fg.numpy(), ones, dev_names),
            "weighted": family_means(kept_dev, flip_w.numpy(), ones, dev_names),
            "full": family_means(kept_dev, flip_full.numpy(), ones, dev_names),
        },
        "swapped": {
            "foreground": pooled_swap(swap_fg_np),
            "weighted": pooled_swap(swap_w_np),
            "full": pooled_swap(swap_full_np),
        },
    }
    comparisons = {}
    for metric in ("foreground", "weighted", "full"):
        comparisons[metric] = {
            "prediction_minus_copy": contrast(columns["copy"][metric], columns["prediction"][metric]),
            "swap_minus_prediction": contrast(columns["prediction"][metric], columns["swapped"][metric]),
            "flip_minus_prediction": contrast(columns["prediction"][metric], columns["flipped"][metric]),
        }
    foreground = comparisons["foreground"]
    probe_passed = bool(
        excludes_zero(foreground["prediction_minus_copy"], lower=False)
        and excludes_zero(foreground["swap_minus_prediction"], lower=True)
        and excludes_zero(foreground["flip_minus_prediction"], lower=True)
    )

    directional = {}
    for index, name in enumerate(dev_names):
        azimuths = sorted({pair[1] for pair in kept_dev if pair[0] == index})
        values = []
        for azimuth in azimuths:
            plus = dev_images[index, (azimuth + OFFSET) % 72].astype(np.float32)
            minus = dev_images[index, (azimuth - OFFSET) % 72].astype(np.float32)
            union = np.logical_or(dev_masks[index, (azimuth + OFFSET) % 72], dev_masks[index, (azimuth - OFFSET) % 72])
            if not union.any():
                continue
            values.append(float(np.abs(plus - minus).mean(axis=2)[union].mean() / 255.0))
        if values:
            directional[name] = float(np.mean(values))
    low_difference = {name for name, value in directional.items() if value <= small_max}
    high_names = set(directional) - low_difference

    def subset_contrast(names: set[str]) -> dict | None:
        left = {name: columns["prediction"]["foreground"][name] for name in names if name in columns["prediction"]["foreground"]}
        right = {name: columns["flipped"]["foreground"][name] for name in names if name in columns["flipped"]["foreground"]}
        return contrast(left, right)

    report = {
        "design": "Section 3 encoder-frozen cross-view probe only",
        "encoder_updated": False,
        "feature_cache": {
            "train": str(TRAIN_FEATURES),
            "internal_dev": str(DEV_FEATURES),
            "reencoded": False,
        },
        "splits": {
            "train_families": 162,
            "internal_dev_families": 64,
            "overlap": 0,
            "confirmation_used": False,
            "closed_72": True,
            "train_windows": len(train_windows),
            "dev_windows": len(dev_windows),
            "train_window_families": len(train_window_families),
            "dev_window_families": len(dev_window_families),
            "angle_offset_degrees": 30,
        },
        "pairs": {
            "train_unique_source_direction": len(train_pairs_unique),
            "train_valid_masks": int(train_valid.sum()),
            "train_mask_failures": int((~train_valid).sum()),
            "dev_unique_source_direction": len(dev_pairs_unique),
            "dev_valid_masks": int(dev_valid.sum()),
            "dev_mask_failures": int((~dev_valid).sum()),
            "dev_families_with_valid_mask": len({dev_names[pair[0]] for pair in kept_dev}),
            "train_families_with_copy_baseline": len(copy_by_family),
        },
        "training": {
            "steps": STEPS,
            "optimizer": "AdamW",
            "lr": LR,
            "weight_decay": 0.01,
            "seed": SEED,
            "families_per_step": FAMILIES_PER_STEP,
            "sources_per_family": SOURCES,
            "directions": 2,
            "attempted_predictions": int(sum(row["predictions"] for row in history)),
            "skipped_steps": skipped,
            "copy_scale_c": scale,
            "loss_step_1": history[0]["loss"],
            "loss_step_100": history[-1]["loss"],
            "history": history,
        },
        "swap_missing_families": missing_swap,
        "comparisons": comparisons,
        "family_foreground": {name: columns[name]["foreground"] for name in columns},
        "symmetric_objects": {
            "definition": "family-mean foreground absolute difference between the actual +30 and -30 images is at or below the existing 5-degree small_max",
            "small_max": small_max,
            "families_measured": len(directional),
            "low_directional_difference": len(low_difference),
            "low_directional_families": sorted(low_difference),
            "flip_minus_prediction_excluding_low_difference": subset_contrast(high_names),
            "flip_minus_prediction_low_difference_only": subset_contrast(low_difference),
            "pass_bar_unchanged": True,
        },
        "probe_passed": probe_passed,
        "pass_rule": "internal-dev family-paired foreground CIs: prediction below copy, swap above prediction, and flipped sign above prediction, each excluding 0",
        "joint_ab_tested": False,
        "seconds": round(time.perf_counter() - started, 2),
    }
    if {str(path): stamp(path) for path in (SELECTION, README, PROPOSED, PROTOCOL)} != guarded:
        raise RuntimeError("a protected file changed")
    torch.save({"decoder": decoder.state_dict(), "seed": SEED, "scale": scale}, OUT / "decoder.pt")
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"stage": "done", "probe_passed": probe_passed, "seconds": report["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
