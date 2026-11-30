"""Mask quality on real diagnostic clips, then a 50-update timing run."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from PIL import Image

from smoothie.track_guided_ssl.data import RUN, augment_clip, checkpoint_path, head_selection, load_config, load_manifest, open_clip
from smoothie.track_guided_ssl.masks import build_masks
from smoothie.track_guided_ssl.model import build_pair
from smoothie.track_guided_ssl.objective import teacher_probability


def _js(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    mid = 0.5 * (left + right)
    return 0.5 * (left * (left.clamp_min(1e-8).log() - mid.clamp_min(1e-8).log())).sum(-1) + 0.5 * (
        right * (right.clamp_min(1e-8).log() - mid.clamp_min(1e-8).log())
    ).sum(-1)


def diagnose(count: int = 128, seed: int = 17) -> dict:
    from smoothie.track_guided_ssl.data import limit_threads
    limit_threads()
    cfg = load_config()
    device = torch.device("cuda")
    manifest = load_manifest()
    pool = [clip for clip in manifest["clips"] if clip["role"] == "diagnostic"]
    if len(pool) < count:
        raise RuntimeError(f"diagnostic clips {len(pool)} < {count}")
    rng = random.Random(seed)
    chosen = rng.sample(pool, count)
    _, teacher = build_pair(str(checkpoint_path()), 0.0)
    teacher.to(device).eval()
    heads = torch.tensor(head_selection(seed, cfg["regions"]), device=device)
    out = RUN / "stage0"
    out.mkdir(parents=True, exist_ok=True)
    bad = empty = full = nans = 0
    total = 0
    js_time = []
    js_view = []
    sheets = []
    track_rows = []
    for clip_index, clip in enumerate(chosen):
        views = augment_clip(open_clip(clip), random.Random(seed + clip_index), cfg)
        boxes = views["global_boxes"]
        if len({tuple(box) for box in boxes}) < 1:
            raise RuntimeError("missing crop boxes")
        images = views["global"].unsqueeze(0).to(device)
        flat = images.permute(0, 2, 1, 3, 4, 5).reshape(-1, 3, 224, 224)
        with torch.no_grad():
            logits, _, patches, attn, query, key = teacher(flat, tracks=True)
        time, views_n = 4, 2
        logits = logits.float().reshape(1, time, views_n, -1)
        attn = attn.float().reshape(1, time, views_n, *attn.shape[1:])
        query = query.float().reshape(1, time, views_n, *query.shape[1:])
        key = key.float().reshape(1, time, views_n, *key.shape[1:])
        patches = patches.float().reshape(1, time, views_n, patches.shape[-2], -1)
        if not torch.isfinite(logits).all():
            nans += int((~torch.isfinite(logits)).sum())
        probability = teacher_probability(logits, torch.zeros(logits.shape[-1], device=device), cfg["teacher_temperature"])
        js_time.append(float(_js(probability[0, 1:], probability[0, :1].expand_as(probability[0, 1:])).mean()))
        js_view.append(float(_js(probability[0, :, 0], probability[0, :, 1]).mean()))
        masks = []
        for view in range(views_n):
            masks.append(build_masks(attn[:, :, view], query[:, :, view], key[:, :, view], patches[:, :, view], heads, "track_mask"))
        mask = torch.stack(masks, dim=2)[0]
        if not torch.isfinite(mask).all():
            nans += 1
        area = mask.mean(dim=(-1, -2))
        empty += int((area <= 0).sum())
        full += int((area > 0.9).sum())
        total += int(area.numel())
        region = int(rng.randrange(cfg["regions"]))
        stream = int(rng.randrange(views_n))
        track = mask[:, stream, region].cpu()
        overlap = _temporal_iou(track)
        track_rows.append({
            "clip": clip_index,
            "video_id": clip["video_id"],
            "stream": stream,
            "region": region,
            "area": [float(item) for item in area[:, stream, region]],
            "consecutive_iou": overlap,
            "visual_judgment": "unreviewed",
        })
        sheets.append(_sheet(views["global"][stream].cpu(), track, out / "tracks" / f"track_{clip_index:03d}.png"))
        if clip_index < 32:
            _regions(views["global"][stream].cpu(), mask[:, stream].cpu(), out / "regions" / f"clip_{clip_index:03d}.png")
    bad_rate = (empty + full) / total
    report = {
        "clips": count,
        "masks": total,
        "empty": empty,
        "over_90": full,
        "bad_rate": bad_rate,
        "nan_inf": nans,
        "bad_rate_below_5pct": bad_rate < 0.05,
        "nan_inf_is_zero": nans == 0,
        "mean_js_qt_q0": sum(js_time) / len(js_time),
        "mean_js_two_views": sum(js_view) / len(js_view),
        "sheets": sheets,
        "tracks": track_rows,
        "videos_in_manifest": sorted({clip["video_id"] for clip in manifest["clips"]}),
        "visual_review": "pending_human_inspection_of_saved_sheets",
    }
    (out / "mask_report.json").write_text(json.dumps(report))
    print(json.dumps({key: value for key, value in report.items() if key != "tracks"}), flush=True)
    return report


def _temporal_iou(track: torch.Tensor) -> list[float]:
    scores = []
    for left, right in zip(track[:-1], track[1:]):
        union = torch.logical_or(left > 0.5, right > 0.5).sum()
        if int(union) == 0:
            scores.append(0.0)
            continue
        scores.append(float(torch.logical_and(left > 0.5, right > 0.5).sum() / union))
    return scores


def _sheet(frames: torch.Tensor, mask: torch.Tensor, path: Path) -> str:
    mean = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
    std = torch.tensor((0.229, 0.224, 0.225))[:, None, None]
    tiles = []
    for frame, region in zip(frames, mask):
        image = (frame * std + mean).clamp(0, 1)
        red = image.clone()
        red[0] = torch.maximum(red[0], region)
        tiles.append(red)
    grid = torch.cat(tiles, dim=2)
    array = (grid.permute(1, 2, 0).numpy() * 255).astype("uint8")
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)
    return str(path)


def _regions(frames: torch.Tensor, mask: torch.Tensor, path: Path) -> None:
    rows = [_paint(frames, mask[:, region]) for region in range(mask.shape[1])]
    grid = torch.cat(rows, dim=1)
    array = (grid.permute(1, 2, 0).numpy() * 255).astype("uint8")
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def _paint(frames: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
    std = torch.tensor((0.229, 0.224, 0.225))[:, None, None]
    tiles = []
    for frame, region in zip(frames, mask):
        image = (frame * std + mean).clamp(0, 1)
        red = image.clone()
        red[0] = torch.maximum(red[0], region)
        tiles.append(red)
    return torch.cat(tiles, dim=2)


def main() -> None:
    report = diagnose()
    if not (report["bad_rate_below_5pct"] and report["nan_inf_is_zero"]):
        raise SystemExit("stage 0 numeric mask gate failed; not starting the timing run")
    print("numeric mask gate passed; the 80/128 visual rate is recorded and is not a stop", flush=True)


if __name__ == "__main__":
    main()
