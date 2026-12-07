"""Oracle check: does removing view inconsistency repair the student.

Inverse-rotate each student view into the object frame, split the target
error, then rotate the per-object mean back. This uses every view and the
true camera angle. It is not a single-image result.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import load_model, motion_windows  # noqa: E402
from check_sh64_math import rotate_coefficients  # noqa: E402
from review_fixed_energy_sh import (  # noqa: E402
    assemble,
    encode_renders,
    even_semantic,
    load_references,
    orbit_of,
    pair_table,
)
from review_sh64_preservation import PAIRS, semantic_matrix  # noqa: E402
from train_rank_aware_encoder import ENERGY, INDEXES, encode_split, geometry, project  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "sh64_fit64"
EDGES = json.loads((ROOT / "outputs" / "abo_prep" / "train_tertiles.json").read_text())["edges"]
LOW = float(EDGES["small_max"])
HIGH = float(EDGES["moderate_max"])


def rotate_many(vectors: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Apply rotate_coefficients to each row. angles use that function's convention."""
    angle = -angles[:, None]
    output = np.array(vectors, dtype=np.float64, copy=True)
    for positive, negative, order in PAIRS:
        cosine = np.cos(order * angle)
        sine = np.sin(order * angle)
        for block in range(48):
            start = block * 16
            pos = start + positive
            neg = start + negative
            left = output[:, pos].copy()
            right = output[:, neg].copy()
            output[:, pos] = cosine[:, 0] * left + sine[:, 0] * right
            output[:, neg] = -sine[:, 0] * left + cosine[:, 0] * right
    return output


def inverse_views(features: np.ndarray) -> np.ndarray:
    count, views, _ = features.shape
    angles = -np.deg2rad(5.0 * np.tile(np.arange(views), count))
    return rotate_many(features.reshape(-1, 768), angles).reshape(count, views, 768)


def decompose(student: np.ndarray, target: np.ndarray) -> dict:
    aligned_student = inverse_views(student)
    aligned_target = inverse_views(target)
    mean_student = aligned_student.mean(axis=1)
    mean_target = aligned_target.mean(axis=1)
    total = np.square(aligned_student - aligned_target).sum(axis=-1).mean(axis=1)
    mean_error = np.square(mean_student - mean_target).sum(axis=-1)
    consistency = np.square(aligned_student - mean_student[:, None, :]).sum(axis=-1).mean(axis=1)
    target_consistency = np.square(aligned_target - mean_target[:, None, :]).sum(axis=-1).mean(axis=1)
    return {
        "total_mse_sum": float(total.mean()),
        "mean_representation_mse": float(mean_error.mean()),
        "view_consistency_mse": float(consistency.mean()),
        "cross_term": float((total - mean_error - consistency).mean()),
        "consistency_fraction": float(consistency.mean() / total.mean()),
        "target_view_consistency_mse": float(target_consistency.mean()),
        "mean_norm": float(np.linalg.norm(mean_student, axis=1).mean()),
        "means": mean_student,
    }


def compact(result: dict) -> dict:
    base = result["base"]
    return {
        "passed": result["passed"],
        "d5_upper": base["d5"]["upper95_one_sided"],
        "p95_upper": base["p95"]["upper95_one_sided"],
        "direction": {name: {"relative": item["relative"], "passes_10": item["passes_10"]} for name, item in base["direction"].items()},
        "preservation": base["preservation"],
        "d5_versus_frozen": result["d5_versus_frozen"],
        "turning": result["turning"],
    }


def main() -> None:
    probe = np.random.default_rng(0).normal(size=768)
    probe /= np.linalg.norm(probe)
    turned = rotate_coefficients(probe, np.deg2rad(35.0))
    back = rotate_coefficients(turned, np.deg2rad(-35.0))
    if float(np.linalg.norm(back - probe)) > 1e-8:
        raise RuntimeError("SH rotation is not inverted by the opposite angle")
    rows, coefficients, _, _, images, masks = load_references()
    split = json.loads((OUT / "encoder_split.json").read_text())
    frozen, proposed = encode_renders(rows, images)
    frozen /= np.linalg.norm(frozen, axis=-1, keepdims=True)
    proposed /= np.linalg.norm(proposed, axis=-1, keepdims=True)
    semantic = even_semantic(frozen, semantic_matrix())
    ideal = np.stack([orbit_of(vector) for vector in assemble(coefficients, semantic, ENERGY)])
    device = torch.device("cuda")
    model = load_model(device, proposed=True)
    state = torch.load(OUT / "encoder_student.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["backbone"])
    linear = nn.Linear(768, 768, bias=False).to(device)
    linear.weight.data.copy_(state["linear"].to(device))
    import train_rank_aware_encoder as trainer
    trainer.INDEXES = [index.to(device) for index in INDEXES]
    student = encode_split(model, linear, np.stack(images), device).astype(np.float64)
    pairs = {row["spin_id"]: pair_table(rgb, mask) for row, rgb, mask in zip(rows, images, masks)}
    report = {"oracle": "multi-view mean in the object frame, rotated back with the true angle; not single-image inference", "splits": {}}
    names = {row["family"]: index for index, row in enumerate(rows)}
    for split_name in ("training", "validation"):
        chosen = [names[family] for family in split[split_name]]
        part = decompose(student[chosen], ideal[chosen])
        means = part.pop("means")
        oracle = np.stack([orbit_of(vector) for vector in means])
        chosen_rows = [rows[index] for index in chosen]
        chosen_pairs = {row["spin_id"]: pairs[row["spin_id"]] for row in chosen_rows}
        windows = []
        for row in chosen_rows:
            windows.extend(motion_windows(row, chosen_pairs[row["spin_id"]], LOW, HIGH))
        scored = geometry("oracle", oracle, chosen_rows, chosen_pairs, windows, proposed[chosen], frozen[chosen])
        ideal_scored = geometry("ideal_target", ideal[chosen], chosen_rows, chosen_pairs, windows, proposed[chosen], frozen[chosen])
        report["splits"][split_name] = {
            "families": len(chosen),
            "error": part,
            "oracle": compact(scored),
            "ideal_target": compact(ideal_scored),
        }
        print(json.dumps({split_name: {"error": part, "oracle_passed": scored["passed"], "ideal_d90": ideal_scored["base"]["preservation"]["d90_ratio"], "oracle_preservation": scored["base"]["preservation"], "oracle_direction": {name: item["passes_10"] for name, item in scored["base"]["direction"].items()}}}, indent=2), flush=True)
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        if isinstance(value, np.bool_):
            return bool(value)
        raise TypeError(type(value))

    (OUT / "rotation_alignment.json").write_text(json.dumps(report, indent=2, default=convert) + "\n")


if __name__ == "__main__":
    main()
