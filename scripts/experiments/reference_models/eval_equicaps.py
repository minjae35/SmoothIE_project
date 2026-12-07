"""Single-image EquiCaps reference on the locked ABO windows.

The official 3DIEBench rotation checkpoint is loaded unchanged. Inference uses
one RGB crop and the checkpoint's own capsule embedding. No second view, angle,
or sequence enters the forward pass, and the 320-d vector is not padded to 768.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from smoothie.storage import published_path  # noqa: E402

sys.path.insert(0, str(published_path(ROOT, "equicaps")))

from cache_anchor_motion import WHOLE, choose_families, family_rows, load_pair_table  # noqa: E402
from eval_fourier_proposed import contrast, family_scores  # noqa: E402
from pilot_second_order import column, ratio_upper, structure_report  # noqa: E402
from pilot_second_order import collect_windows  # noqa: E402
from pilot_whole_partial import SELECTION, official_crop  # noqa: E402
from src.models import EquiCaps_3x3  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "equicaps"
CKPT = published_path(ROOT, "EquiCaps_3DIEBench.pth")
PROTOCOL = ROOT / "outputs" / "smoothie_analysis" / "metric_validity" / "protocol.json"
README = ROOT / "README.md"
PROPOSED = ROOT / "outputs" / "smoothie_analysis" / "smooth_distill" / "proposed.pt"
TRAIN_FEATURES = ROOT / "outputs" / "smoothie_analysis" / "target_distill" / "train_targets.npz"
DEV_FEATURES = ROOT / "outputs" / "smoothie_analysis" / "vjepa_b" / "features.npz"
TERTILES = ROOT / "outputs" / "abo_prep" / "train_tertiles.json"
MEAN = (0.5016, 0.5037, 0.5060)
STD = (0.1030, 0.0999, 0.0969)


def stamp(path: Path) -> tuple[int, float]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime


def load_model(device: torch.device) -> EquiCaps_3x3:
    args = SimpleNamespace(arch="resnet18", mlp="1111-16-32", resolution=256)
    model = EquiCaps_3x3(args, num_classes=55)
    state = torch.load(CKPT, map_location="cpu", weights_only=False)
    cleaned = {key.replace("module.", "", 1): value for key, value in state.items()}
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    blocked = [key for key in missing if not key.startswith("evaluator.")]
    if blocked or unexpected:
        raise RuntimeError(f"checkpoint mismatch missing={blocked[:8]} unexpected={unexpected[:8]}")
    model.to(device).eval()
    return model


def prepare(image: np.ndarray) -> torch.Tensor:
    resized = Image.fromarray(image).resize((256, 256), Image.Resampling.BICUBIC)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    return (tensor - mean) / std


def encode_rows(model, rows: list[dict], device: torch.device) -> np.ndarray:
    encoded = []
    for row in rows:
        images = [official_crop(row["spin_id"], azimuth, row["square"]) for azimuth in range(72)]
        batch = torch.stack([prepare(image) for image in images]).to(device)
        with torch.inference_mode():
            features = model.backbone(batch)
            if features.ndim != 4 or features.shape[-2:] != (8, 8):
                raise RuntimeError(f"backbone map is {tuple(features.shape)}, not 512x8x8")
            invariant, pose = model.projector(features)
            pose = pose.reshape(pose.shape[0], -1)
            embedding = torch.cat([invariant, pose], dim=-1)
        if embedding.shape != (72, 320):
            raise RuntimeError(f"single-image embedding is {tuple(embedding.shape)}, not 72x320")
        unit = embedding / embedding.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        encoded.append(unit.float().cpu().numpy())
    return np.stack(encoded).astype(np.float32)


def bank_from_parallel(spins, azimuths, vectors, wanted: list[str]) -> np.ndarray:
    table = {(str(spin), int(azimuth)): np.asarray(vector, dtype=np.float32) for spin, azimuth, vector in zip(spins, azimuths, vectors)}
    rows = []
    for spin in wanted:
        rows.append(np.stack([table[(spin, azimuth)] for azimuth in range(72)]))
    return np.stack(rows)


def score_split(features: np.ndarray, proposed: np.ndarray, frozen: np.ndarray, rows, pairs, low, high, windows, expected: int) -> dict:
    if len(windows) != expected:
        raise RuntimeError(f"window count changed: {len(windows)} != {expected}")
    spins = [row["spin_id"] for row in rows]

    def table_of(bank: np.ndarray) -> dict:
        return {(spin, azimuth): bank[index, azimuth] for index, spin in enumerate(spins) for azimuth in range(72)}

    candidate = table_of(features)
    proposed_table = table_of(proposed)
    frozen_table = table_of(frozen)
    current = family_scores(proposed_table, candidate, windows, lambda _window: True)
    baseline = family_scores(proposed_table, proposed_table, windows, lambda _window: True)
    if sum(row["n"] for row in current.values()) != len(windows):
        raise RuntimeError("a locked window could not be scored")

    def col(scored, key):
        return {family: values[key] for family, values in scored.items()}

    direction = {
        "excess": contrast(col(baseline, "excess"), col(current, "excess")),
        "paired": contrast(col(baseline, "paired"), col(current, "paired")),
        "jerk": contrast(col(baseline, "jerk"), col(current, "jerk")),
    }
    candidate_structure = structure_report(candidate, rows, pairs, low, high)
    proposed_structure = structure_report(proposed_table, rows, pairs, low, high)
    frozen_structure = structure_report(frozen_table, rows, pairs, low, high)
    d5 = ratio_upper(column(proposed_structure["distances"], "d5"), column(candidate_structure["distances"], "d5"))
    p95 = ratio_upper(column(proposed_structure["distances"], "p95"), column(candidate_structure["distances"], "p95"))
    rank = candidate_structure["rank"]["normalized_effective_rank"] / frozen_structure["rank"]["normalized_effective_rank"]
    d90 = float(np.mean([row["d90"] for row in candidate_structure["distances"].values()])) / float(np.mean([row["d90"] for row in frozen_structure["distances"].values()]))
    within = float(np.mean(list(candidate_structure["within_family_variance"].values()))) / float(np.mean(list(proposed_structure["within_family_variance"].values())))
    variance_ratio = candidate_structure["rank"]["mean_variance"] / frozen_structure["rank"]["mean_variance"]
    geometry_without_variance = bool(
        d5["upper95_one_sided"] <= 1.02
        and p95["upper95_one_sided"] <= 1.02
        and direction["excess"]["passes_10"]
        and direction["paired"]["passes_10"]
        and direction["jerk"]["passes_10"]
        and rank >= 0.90
        and 0.90 <= d90 <= 1.10
        and within >= 0.90
    )
    return {
        "windows": len(windows),
        "d5": d5,
        "p95": p95,
        "direction": direction,
        "comparable_reference": {
            "rank_ratio": rank,
            "d90_ratio": d90,
            "within_ratio": within,
            "candidate_rank": candidate_structure["rank"],
            "frozen_rank": frozen_structure["rank"],
        },
        "per_coordinate_variance_ratio_not_a_gate": variance_ratio,
        "a_and_b_and_comparable_preservation_pass": geometry_without_variance,
        "protocol_pass_claimed": False,
    }


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    guarded = {str(path): stamp(path) for path in (SELECTION, README, PROPOSED, PROTOCOL)}
    manifest = json.loads(WHOLE.read_text())
    confirmation = set(json.loads(PROTOCOL.read_text())["protocol"]["confirmation_split"]["families"])
    train_names = list(manifest["families"])
    dev_names = choose_families()["internal_dev"]
    if set(train_names) & set(dev_names) or set(train_names) & confirmation or set(dev_names) & confirmation:
        raise RuntimeError("train, internal-dev, or the reserved 32 overlap")
    edges = json.loads(TERTILES.read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    train_rows = family_rows(train_names)
    dev_rows = family_rows(dev_names)
    device = torch.device("cuda:0")
    model = load_model(device)
    print(json.dumps({"stage": "encode_train"}), flush=True)
    train_features = encode_rows(model, train_rows, device)
    print(json.dumps({"stage": "encode_dev"}), flush=True)
    dev_features = encode_rows(model, dev_rows, device)
    train_bank = np.load(TRAIN_FEATURES)
    if list(train_bank["families"]) != train_names:
        raise RuntimeError("train feature cache order changed")
    proposed_train = np.array(train_bank["proposed"], dtype=np.float32, copy=True)
    frozen_train = np.array(train_bank["frozen"], dtype=np.float32, copy=True)
    dev_bank = np.load(DEV_FEATURES)
    dev_spins = [row["spin_id"] for row in dev_rows]
    proposed_dev = bank_from_parallel(dev_bank["spins"], dev_bank["azimuths"], dev_bank["proposed_cls"], dev_spins)
    frozen_dev = bank_from_parallel(dev_bank["spins"], dev_bank["azimuths"], dev_bank["frozen_cls"], dev_spins)
    train_pairs = load_pair_table({row["spin_id"] for row in train_rows})
    dev_pairs = load_pair_table({row["spin_id"] for row in dev_rows})
    train_windows = collect_windows(train_rows, train_pairs, low, high)
    dev_windows = collect_windows(dev_rows, dev_pairs, low, high)
    train_score = score_split(train_features, proposed_train, frozen_train, train_rows, train_pairs, low, high, train_windows, 3049)
    dev_score = score_split(dev_features, proposed_dev, frozen_dev, dev_rows, dev_pairs, low, high, dev_windows, 1199)
    report = {
        "method": "EquiCaps_3x3 official 3DIEBench rotation checkpoint",
        "checkpoint": "https://github.com/AberdeenML/EquiCaps/releases/download/v1.0-ckpts/EquiCaps_3DIEBench.pth",
        "different_from_equivariant_split": True,
        "equivariant_split_difference": "the earlier split trains two heads on frozen DINOv2 CLS with a relative-azimuth loss; EquiCaps is a ResNet-18 capsule model pretrained on 3DIEBench and is not fine-tuned here",
        "trained": False,
        "inference": "one RGB official crop resized to 256; no second view, rotation angle, or sequence",
        "representation": "concat(32 capsule activations, 32 pose matrices of 3x3) = 320, then the existing unit normalization",
        "dimension": 320,
        "protocol_dimension": 768,
        "direct_768_cls_comparison": False,
        "reason": "320-d capsule embedding is not a 768-d CLS. No padding or learned map was applied. A, B, normalized rank, D90, and within-family spread use dimension-free formulas and are a reference. Per-coordinate variance is not a gate because it scales with dimension.",
        "retrieval": None,
        "retrieval_reason": "the locked geometry gate was not claimed, so CORe50 was not run",
        "confirmation_used": False,
        "official_test_used": False,
        "train": train_score,
        "internal_dev": dev_score,
        "reference_geometry_passes_internal_dev": dev_score["a_and_b_and_comparable_preservation_pass"],
        "task2_protocol_passed": False,
        "seconds": round(time.perf_counter() - started, 2),
    }
    if {str(path): stamp(path) for path in (SELECTION, README, PROPOSED, PROTOCOL)} != guarded:
        raise RuntimeError("a protected file changed")
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(OUT / "features_dev.npz", families=np.asarray(dev_names), features=dev_features)
    print(json.dumps({"stage": "done", "dev_pass_reference": dev_score["a_and_b_and_comparable_preservation_pass"], "seconds": report["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
