"""Frozen V-JEPA 2.1 ViT-B/16 versus DINOv2 on the locked internal-dev split.

No training. Every model is a single image. The shared readout is the mean of
the final spatial tokens, L2-normalized. CLS is recorded only for DINOv2 so the
readout change can be separated from the encoder.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import choose_families, family_rows, load_pair_table  # noqa: E402
from pilot_second_order import (  # noqa: E402
    DISTILL,
    LOCK,
    PROPOSED_SHA,
    SELECTION,
    TERTILES,
    column,
    family_direction,
    load_student,
    paired_interval,
    ratio_upper,
    relative_gain,
    sha256,
    structure_report,
    window_vector,
    write_json,
)
from pilot_second_order import collect_windows  # noqa: E402
from pilot_smooth_distill import BlockStudent  # noqa: E402
from smoothie.data.core50 import assert_development, development_protocol  # noqa: E402
from smoothie.metrics.trajectory import summarize_windows, window_scores  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402
from smoothie.storage import published_path  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "vjepa_b"
CKPT = Path("/workspace/vjepa2_1_vitb_dist_vitG_384.pt")
B_KEYS = ("conservative_excess", "conservative_paired", "conservative_speed", "common_excess", "common_paired", "common_speed")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def clean_state(state: dict) -> dict:
    cleaned = {}
    for key, value in state.items():
        name = key.replace("module.", "").replace("backbone.", "")
        cleaned[name] = value
    return cleaned


def load_vjepa(device: torch.device):
    source = published_path(ROOT, "vjepa2")
    sys.path.insert(0, str(source))
    from app.vjepa_2_1.models.vision_transformer import vit_base

    encoder = vit_base(
        img_size=(384, 384),
        patch_size=16,
        num_frames=64,
        tubelet_size=2,
        use_sdpa=True,
        use_silu=False,
        wide_silu=True,
        uniform_power=False,
        use_rope=True,
        img_temporal_dim_size=1,
        interpolate_rope=True,
        n_output_distillation=1,
    )
    payload = torch.load(CKPT, map_location="cpu", weights_only=False)
    if "ema_encoder" not in payload:
        raise RuntimeError(f"checkpoint keys are {sorted(payload)[:12]}")
    missing, unexpected = encoder.load_state_dict(clean_state(payload["ema_encoder"]), strict=False)
    real_missing = [key for key in missing if "pos_embed" not in key]
    real_unexpected = [key for key in unexpected if "pos_embed" not in key]
    if real_missing or real_unexpected:
        raise RuntimeError(f"encoder load mismatch missing={real_missing[:8]} unexpected={real_unexpected[:8]}")
    encoder.to(device).eval()
    return encoder


def resize_uint8(image: np.ndarray, size: int) -> np.ndarray:
    if image.shape[0] == size and image.shape[1] == size:
        return image
    resized = Image.fromarray(image).resize((size, size), Image.Resampling.BICUBIC)
    return np.asarray(resized, dtype=np.uint8)


def imagenet_video(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1, 1)
    frames = images.to(device).float().div(255.0).unsqueeze(2)
    return (frames - mean) / std


def dinov2_readouts(model, images: list[np.ndarray], device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    tensor = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()
    with torch.inference_mode():
        tokens = model.backbone.prepare_tokens_with_masks(normalize_uint8(tensor, device))
        for block in model.backbone.blocks:
            tokens = block(tokens)
        tokens = model.backbone.norm(tokens)
        cls = F.normalize(tokens[:, 0], dim=-1).float().cpu().numpy()
        pooled = F.normalize(tokens[:, 1:].mean(dim=1), dim=-1).float().cpu().numpy()
    return cls, pooled


def vjepa_readout(encoder, images: list[np.ndarray], size: int, device: torch.device) -> np.ndarray:
    resized = [resize_uint8(image, size) for image in images]
    tensor = torch.from_numpy(np.stack(resized)).permute(0, 3, 1, 2).contiguous()
    with torch.inference_mode():
        tokens = encoder(imagenet_video(tensor, device))
        if tokens.ndim != 3 or tokens.shape[-1] != 768:
            raise RuntimeError(f"unexpected V-JEPA tokens {tuple(tokens.shape)}")
        expected = (size // 16) * (size // 16)
        if tokens.shape[1] != expected:
            raise RuntimeError(f"expected {expected} spatial tokens, got {tokens.shape[1]}")
        pooled = F.normalize(tokens.mean(dim=1), dim=-1).float().cpu().numpy()
    return pooled


def encode_rows(rows, crops, encode) -> dict:
    table = {}
    for row in rows:
        azimuths = [azimuth for azimuth in range(72) if (row["spin_id"], azimuth) in crops]
        images = [crops[(row["spin_id"], azimuth)] for azimuth in azimuths]
        vectors = []
        for start in range(0, len(images), 32):
            vectors.append(encode(images[start : start + 32]))
        stacked = np.concatenate(vectors)
        for azimuth, vector in zip(azimuths, stacked):
            table[(row["spin_id"], azimuth)] = vector.astype(np.float32)
    return table


def pooled(reference: dict, candidate: dict, windows, tau_fine: float, tau_coarse: float) -> dict:
    records = []
    for window in windows:
        try:
            records.append({"proposed": window_scores(window_vector(reference, window)), "candidate": window_scores(window_vector(candidate, window))})
        except KeyError:
            continue
    return summarize_windows(records, tau_fine, tau_coarse)


def means(structure: dict) -> dict:
    return {key: float(np.mean([row[key] for row in structure["distances"].values()])) for key in ("d5", "p95", "d90")}


def safe_gain(reference: dict[str, float], candidate: dict[str, float]) -> dict:
    if len(set(reference) & set(candidate)) < 2:
        return {"detectable": False, "relative": None, "passed": False, "units": len(set(reference) & set(candidate))}
    return relative_gain(reference, candidate)


def evaluate(table: dict, proposed: dict, rows, pairs, low, high, windows, tau_fine, tau_coarse, reference_direction) -> dict:
    structure = structure_report(table, rows, pairs, low, high)
    direction = family_direction(proposed, table, windows, tau_fine, tau_coarse)
    pool = pooled(proposed, table, windows, tau_fine, tau_coarse)
    gains = {key: safe_gain(column(reference_direction, key), column(direction, key)) for key in B_KEYS}
    proposed_structure = structure_report(proposed, rows, pairs, low, high)
    chords = []
    for window in windows:
        try:
            score = window_scores(window_vector(table, window))
        except KeyError:
            continue
        if score is not None:
            chords.append(score["fine_left_norm"])
    return {
        "distances": means(structure),
        "d5_ratio": ratio_upper(column(proposed_structure["distances"], "d5"), column(structure["distances"], "d5")),
        "p95_ratio": ratio_upper(column(proposed_structure["distances"], "p95"), column(structure["distances"], "p95")),
        "rank": structure["rank"],
        "within_family_mean": float(np.mean(list(structure["within_family_variance"].values()))),
        "families_scored": len(direction),
        "direction_mean": {
            key: (float(np.mean(values)) if values else None)
            for key in B_KEYS
            for values in ([row[key] for row in direction.values() if row.get(key) is not None],)
        },
        "fine_chord_p50": float(np.median(chords)) if chords else None,
        "gains_versus_proposed_mean": gains,
        "coverage": {
            "new_miss_rate": pool["new_miss_rate"],
            "coarse_mean_delta": None if pool["coarse_mean"] is None else pool["coarse_mean"] - pool["proposed_coarse_mean"],
            "coarse_p90_delta": None if pool["coarse_p90"] is None else pool["coarse_p90"] - pool["proposed_coarse_p90"],
            "proposed_valid": pool["proposed_valid"],
        },
    }


def main() -> None:
    started = time.perf_counter()
    selection_before = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    digest = sha256(DISTILL / "proposed.pt")
    if digest != PROPOSED_SHA or digest != json.loads(LOCK.read_text())["models"]["proposed"]["sha256"]:
        raise RuntimeError("Proposed checkpoint does not match the locked hash")
    assert_development(development_protocol())
    saved = json.loads((ROOT / "outputs" / "smoothie_analysis" / "second_order" / "pilot_report.json").read_text())
    partitions = choose_families()
    rows = family_rows(partitions["internal_dev"])
    edges = json.loads(TERTILES.read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    pairs = load_pair_table({row["spin_id"] for row in rows})
    windows = collect_windows(rows, pairs, low, high)
    if len(windows) != saved["dev_windows"]:
        raise RuntimeError("the internal-dev window count changed")
    device = torch.device("cuda:0")
    from pilot_whole_partial import frame_path, official_crop

    crops = {}
    for row in rows:
        for azimuth in range(72):
            if frame_path(row["spin_id"], azimuth).exists():
                crops[(row["spin_id"], azimuth)] = official_crop(row["spin_id"], azimuth, row["square"])

    def encode_dinov2(model) -> tuple[dict, dict]:
        cls_table, mean_table = {}, {}
        for row in rows:
            azimuths = [azimuth for azimuth in range(72) if (row["spin_id"], azimuth) in crops]
            images = [crops[(row["spin_id"], azimuth)] for azimuth in azimuths]
            cls_rows, mean_rows = [], []
            for start in range(0, len(images), 32):
                cls, pooled = dinov2_readouts(model, images[start : start + 32], device)
                cls_rows.append(cls)
                mean_rows.append(pooled)
            for azimuth, cls, pooled in zip(azimuths, np.concatenate(cls_rows), np.concatenate(mean_rows)):
                cls_table[(row["spin_id"], azimuth)] = cls.astype(np.float32)
                mean_table[(row["spin_id"], azimuth)] = pooled.astype(np.float32)
        return cls_table, mean_table

    proposed_model = load_student(device).eval()
    frozen_model = BlockStudent().to(device).eval()
    proposed_cls, proposed_mean = encode_dinov2(proposed_model)
    frozen_cls, frozen_mean = encode_dinov2(frozen_model)
    del proposed_model, frozen_model
    torch.cuda.empty_cache()
    encoder = load_vjepa(device)
    vjepa_384 = encode_rows(rows, crops, lambda images: vjepa_readout(encoder, images, 384, device))
    vjepa_224 = encode_rows(rows, crops, lambda images: vjepa_readout(encoder, images, 224, device))
    del encoder
    tau_fine, tau_coarse = saved["tau_fine"], saved["tau_coarse"]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / "features.npz",
        spins=np.array([key[0] for key in proposed_mean]),
        azimuths=np.array([key[1] for key in proposed_mean]),
        proposed_mean=np.stack(list(proposed_mean.values())),
        proposed_cls=np.stack([proposed_cls[key] for key in proposed_mean]),
        frozen_mean=np.stack([frozen_mean[key] for key in proposed_mean]),
        frozen_cls=np.stack([frozen_cls[key] for key in proposed_mean]),
        vjepa_384=np.stack([vjepa_384[key] for key in proposed_mean]),
        vjepa_224=np.stack([vjepa_224[key] for key in proposed_mean]),
    )
    reference_direction = family_direction(proposed_mean, proposed_mean, windows, tau_fine, tau_coarse)
    proposed_mean_structure = structure_report(proposed_mean, rows, pairs, low, high)
    report = {
        "model": "V-JEPA 2.1 ViT-B/16 ema_encoder",
        "checkpoint": str(CKPT),
        "trained": False,
        "readout": "mean of final spatial tokens, L2-normalized",
        "image_input": "one frame; V-JEPA image tokenizer with temporal size 1",
        "resolution": "DINOv2 and Proposed stay at the locked 224 crop. V-JEPA native is 384 bicubic from that crop. 224 is the same crop without the extra resize.",
        "tau_source": "Proposed CLS fit chords from the locked second-order pilot",
        "tau_fine": tau_fine,
        "tau_coarse": tau_coarse,
        "dev_windows": len(windows),
        "proposed_mean": evaluate(proposed_mean, proposed_mean, rows, pairs, low, high, windows, tau_fine, tau_coarse, reference_direction),
        "frozen_mean_versus_proposed_mean": evaluate(frozen_mean, proposed_mean, rows, pairs, low, high, windows, tau_fine, tau_coarse, reference_direction),
        "vjepa_384": evaluate(vjepa_384, proposed_mean, rows, pairs, low, high, windows, tau_fine, tau_coarse, reference_direction),
        "vjepa_224": evaluate(vjepa_224, proposed_mean, rows, pairs, low, high, windows, tau_fine, tau_coarse, reference_direction),
        "cls_reference": {
            "proposed": means(structure_report(proposed_cls, rows, pairs, low, high)),
            "frozen": means(structure_report(frozen_cls, rows, pairs, low, high)),
            "proposed_versus_frozen_d5": paired_interval(
                column(structure_report(frozen_cls, rows, pairs, low, high)["distances"], "d5"),
                column(structure_report(proposed_cls, rows, pairs, low, high)["distances"], "d5"),
            ),
        },
        "proposed_mean_rank": proposed_mean_structure["rank"],
        "core50_evaluated": False,
        "seconds": time.perf_counter() - started,
    }
    primary = report["vjepa_384"]["gains_versus_proposed_mean"]
    d5_upper = report["vjepa_384"]["d5_ratio"]["upper95_one_sided"]
    improved = all(item.get("contrast", {}).get("ci95", [0, 0])[1] < 0 and (item.get("relative") or 0) > 0 for item in primary.values()) and d5_upper <= 1.02
    report["ab_improvement_versus_proposed_mean"] = bool(improved)
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection_before:
        raise RuntimeError("selection.json changed")
    write_json(OUT / "report.json", report)
    print(json.dumps({"stage": "done", "ab_improvement": improved, "d5": report["vjepa_384"]["distances"]["d5"]}), flush=True)


if __name__ == "__main__":
    main()
