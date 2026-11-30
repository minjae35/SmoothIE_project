"""Cache frozen DINOv2 CLS and patch-mean for every manifest frame and shift."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("XFORMERS_DISABLED", "1")

from smoothie.crossview_change.features.preprocess import five_shifts
from smoothie.crossview_change.io_utils import read_json
from smoothie.crossview_change.paths import DEX_ROOT, DINOV2_REPO, DINOV2_WEIGHTS, FEATURE_DIR, MANIFEST
from smoothie.crossview_change.spec import IMAGENET_MEAN, IMAGENET_STD, SERIALS


def load_backbone(device: torch.device) -> torch.nn.Module:
    sys.path.insert(0, str(DINOV2_REPO))
    from dinov2.models.vision_transformer import vit_base

    model = vit_base(
        patch_size=14,
        img_size=518,
        init_values=1.0,
        ffn_layer="mlp",
        block_chunks=0,
        num_register_tokens=0,
        interpolate_antialias=False,
        interpolate_offset=0.1,
    )
    state = torch.load(DINOV2_WEIGHTS, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def cache_path(relative: str) -> Path:
    return FEATURE_DIR / f"{relative.replace('/', '__')}.npz"


def needed_frames(sequence: dict) -> list[int]:
    frames = set()
    for slot in sequence["sampled"]:
        anchor, sign = int(slot["t"]), int(slot["sign"])
        for lag in (0, 3, 9, 18):
            frames.add(anchor + sign * lag)
    return sorted(frames)


def _encode(model, batch: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    pixels = batch.float().div_(255.0)
    pixels = (pixels - mean) / std
    features = model.forward_features(pixels)
    cls = F.normalize(features["x_norm_clstoken"].float(), dim=-1, eps=1e-8)
    patch = F.normalize(features["x_norm_patchtokens"].float().mean(dim=1), dim=-1, eps=1e-8)
    return cls, patch


def encode_sequence(model, device, sequence: dict, batch_images: int) -> dict | None:
    relative = sequence["relative"]
    destination = cache_path(relative)
    frames = needed_frames(sequence)
    cameras = [int(camera) for camera in sequence["cameras"]]
    if destination.is_file():
        with np.load(destination) as stored:
            same_frames = stored["frames"].tolist() == frames
            same_cameras = stored["cameras"].tolist() == cameras
        if same_frames and same_cameras:
            return None
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    cls_out = np.zeros((len(cameras), len(frames), 5, 768), dtype=np.float16)
    patch_out = np.zeros_like(cls_out)
    failed = []
    sequence_dir = DEX_ROOT / relative
    for camera_index, camera in enumerate(cameras):
        images = []
        keep = []
        for frame_index, frame in enumerate(frames):
            path = sequence_dir / SERIALS[camera] / f"color_{frame:06d}.jpg"
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                failed.append({"camera": camera, "frame": frame})
                continue
            shifted = five_shifts(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            images.append(shifted)
            keep.append(frame_index)
        if not images:
            continue
        stacked = np.stack(images, axis=0)
        count = stacked.shape[0]
        cursor = 0
        cls_rows = []
        patch_rows = []
        while cursor < count:
            piece = stacked[cursor : cursor + batch_images]
            flat = torch.from_numpy(np.ascontiguousarray(piece.reshape(-1, 224, 224, 3))).permute(0, 3, 1, 2)
            flat = flat.to(device, non_blocking=True)
            with torch.inference_mode():
                cls, patch = _encode(model, flat, mean, std)
            cls_rows.append(cls.reshape(piece.shape[0], 5, 768).cpu().numpy())
            patch_rows.append(patch.reshape(piece.shape[0], 5, 768).cpu().numpy())
            cursor += batch_images
        cls_kept = np.concatenate(cls_rows, axis=0).astype(np.float16)
        patch_kept = np.concatenate(patch_rows, axis=0).astype(np.float16)
        for row, frame_index in enumerate(keep):
            cls_out[camera_index, frame_index] = cls_kept[row]
            patch_out[camera_index, frame_index] = patch_kept[row]
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        destination,
        frames=np.asarray(frames, dtype=np.int32),
        cameras=np.asarray(cameras, dtype=np.int32),
        cls=cls_out,
        patch=patch_out,
        failed_camera=np.asarray([item["camera"] for item in failed], dtype=np.int32),
        failed_frame=np.asarray([item["frame"] for item in failed], dtype=np.int32),
    )
    return {"relative": relative, "failed": failed, "frames": len(frames), "cameras": len(cameras)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--batch-images", type=int, default=16)
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    manifest = read_json(MANIFEST)
    sequences = [
        item
        for index, item in enumerate(manifest["sequences"])
        if item["excluded"] is None and index % args.shards == args.shard
    ]
    model = load_backbone(device)
    done = 0
    for sequence in sequences:
        outcome = encode_sequence(model, device, sequence, args.batch_images)
        done += 1
        if outcome is not None and outcome["failed"]:
            print(f"decode_failures {outcome['relative']} {len(outcome['failed'])}", flush=True)
        if done % 10 == 0:
            print(f"gpu {args.gpu} cached {done}/{len(sequences)}", flush=True)
    print(f"gpu {args.gpu} shard {args.shard} complete {done}", flush=True)


if __name__ == "__main__":
    main()
