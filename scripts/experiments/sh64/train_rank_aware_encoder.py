"""See whether one RGB encoder can fit the fixed-energy SH target.

The 48/16 split is locked from category counts before any loss is computed.
Energy shares stay at the verified values. One 500-step MSE run, no search.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import load_model, motion_windows, paired_interval  # noqa: E402
from distill_target_features import score_candidate  # noqa: E402
from pilot_second_order import column, structure_report, window_vector  # noqa: E402
from pilot_smooth_distill import BATCH, CLIP, LR, SEED, STEPS, WEIGHT_DECAY  # noqa: E402
from review_fixed_energy_sh import (  # noqa: E402
    assemble,
    encode_renders,
    even_semantic,
    family_rates,
    load_references,
    mean_over,
    orbit_of,
    pair_table,
    query_cameras,
    table_of,
)
from review_sh64_preservation import DEGREE_INDEX, semantic_matrix  # noqa: E402
from select_sh64_families import hamilton  # noqa: E402
from smoothie.metrics.retrieval import retrieval_scores_tie_aware  # noqa: E402
from smoothie.metrics.trajectory import log_speed_jerk, window_scores  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "sh64_fit64"
REVIEW = json.loads((OUT / "rank_aware_review.json").read_text())
ENERGY = np.asarray(REVIEW["weights_repaired"], dtype=np.float64)
EDGES = json.loads((ROOT / "outputs" / "abo_prep" / "train_tertiles.json").read_text())["edges"]
LOW = float(EDGES["small_max"])
HIGH = float(EDGES["moderate_max"])
INDEXES = [torch.tensor(DEGREE_INDEX[degree], dtype=torch.long) for degree in range(4)]


def lock_split(rows: list[dict]) -> dict:
    counts = {}
    for row in rows:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    seats = hamilton(counts, 16)
    validation = []
    training = []
    for category in sorted(counts):
        members = sorted((row for row in rows if row["category"] == category), key=lambda row: row["cohort_index"])
        chosen = seats[category]
        if chosen == 0:
            training.extend(members)
            continue
        if chosen == 1:
            positions = {0}
        else:
            positions = {int(round(offset * (len(members) - 1) / (chosen - 1))) for offset in range(chosen)}
        if len(positions) != chosen:
            raise RuntimeError(f"validation positions collided in {category}")
        for index, row in enumerate(members):
            (validation if index in positions else training).append(row)
    if len(validation) != 16 or len(training) != 48:
        raise RuntimeError("the category split is not 48/16")
    if {row["family"] for row in validation} & {row["family"] for row in training}:
        raise RuntimeError("a family is in both encoder splits")
    return {
        "rule": "Hamilton 16 validation seats by category, evenly spaced by cohort_index, before any encoder loss",
        "seats": seats,
        "training": [row["family"] for row in training],
        "validation": [row["family"] for row in validation],
    }


def project(cls: torch.Tensor, linear: nn.Linear) -> torch.Tensor:
    mixed = linear(cls)
    output = torch.zeros_like(mixed)
    for degree, index in enumerate(INDEXES):
        block = mixed.index_select(1, index)
        output.index_copy_(1, index, F.normalize(block, dim=-1) * float(np.sqrt(ENERGY[degree])))
    return output


def degree_mse(prediction: torch.Tensor, target: torch.Tensor) -> dict:
    error = (prediction - target).square()
    return {
        "total": float(error.mean()),
        "degrees": [float(error.index_select(1, index.to(error.device)).mean()) for index in INDEXES],
    }


def encode_split(model, linear, images: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    linear.eval()
    encoded = np.empty(images.shape[:2] + (768,), dtype=np.float32)
    flat = images.reshape(-1, 224, 224, 3)
    rows = []
    with torch.inference_mode():
        for start in range(0, len(flat), 32):
            tensor = torch.from_numpy(np.ascontiguousarray(flat[start : start + 32])).permute(0, 3, 1, 2)
            tokens = model.backbone.prepare_tokens_with_masks(normalize_uint8(tensor, device))
            for block in model.backbone.blocks:
                tokens = block(tokens)
            cls = model.backbone.norm(tokens)[:, 0]
            rows.append(project(cls, linear).cpu().numpy())
    found = np.concatenate(rows).reshape(images.shape[0], 72, 768)
    np.copyto(encoded, found)
    return encoded


def geometry(name: str, features: np.ndarray, rows, pairs, windows, proposed, frozen) -> dict:
    spins = [row["spin_id"] for row in rows]
    proposed_table = table_of(proposed, rows)
    frozen_table = table_of(frozen, rows)
    candidate_table = table_of(features, rows)
    base = score_candidate(proposed_table, features, frozen_table, rows, pairs, LOW, HIGH, windows, spins)
    frozen_structure = structure_report(frozen_table, rows, pairs, LOW, HIGH)
    candidate_structure = structure_report(candidate_table, rows, pairs, LOW, HIGH)
    target_d5 = float(np.mean(list(column(candidate_structure["distances"], "d5").values())))
    frozen_d5 = float(np.mean(list(column(frozen_structure["distances"], "d5").values())))
    common = 0
    coarse_target = {}
    coarse_proposed = {}
    for window in windows:
        target_score = window_scores(window_vector(candidate_table, window))
        proposed_score = window_scores(window_vector(proposed_table, window))
        frozen_score = window_scores(window_vector(frozen_table, window))
        jerk = log_speed_jerk(window_vector(candidate_table, window))
        if None in (target_score, proposed_score, frozen_score, jerk):
            continue
        common += 1
        coarse_target.setdefault(window["family"], []).append(target_score["alpha_coarse"])
        coarse_proposed.setdefault(window["family"], []).append(proposed_score["alpha_coarse"])
    family_target = [float(np.mean(values)) for values in coarse_target.values()]
    family_proposed = [float(np.mean(values)) for values in coarse_proposed.values()]
    turning = {
        "families": len(family_target),
        "target_mean": float(np.mean(family_target)) if family_target else None,
        "proposed_mean": float(np.mean(family_proposed)) if family_proposed else None,
        "target_p90": float(np.quantile(family_target, 0.9)) if family_target else None,
        "proposed_p90": float(np.quantile(family_proposed, 0.9)) if family_proposed else None,
    }
    turning["passed"] = bool(family_target and turning["target_mean"] <= turning["proposed_mean"] + 2.0 and turning["target_p90"] <= turning["proposed_p90"] + 2.0)
    d5_versus_frozen = {"target": target_d5, "frozen": frozen_d5, "ratio": target_d5 / frozen_d5, "passed": bool(target_d5 <= 0.95 * frozen_d5)}
    passed = bool(base["passed"] and d5_versus_frozen["passed"] and turning["passed"] and common == len(windows) and len(windows) > 0)
    return {"name": name, "base": base, "turning": turning, "d5_versus_frozen": d5_versus_frozen, "windows": len(windows), "windows_common": common, "passed": passed}


def summarize_retrieval(scores: dict, proposed: dict, frozen: dict) -> dict:
    def mean(table, metric):
        return float(np.mean([row[metric] for row in table.values()])) if table else None

    contrast = {}
    if scores and proposed:
        contrast = {
            metric: paired_interval(
                {family: row[metric] for family, row in proposed.items()},
                {family: row[metric] for family, row in scores.items()},
            )
            for metric in ("mAP", "recall_at_1")
        }
    means = {metric: mean(scores, metric) for metric in ("mAP", "recall_at_1")}
    frozen_recall = mean(frozen, "recall_at_1")
    passed = bool(
        contrast
        and contrast["mAP"]["lower95_one_sided"] > -0.002
        and contrast["recall_at_1"]["lower95_one_sided"] > -0.005
        and frozen_recall is not None
        and means["recall_at_1"] >= frozen_recall - 0.03
    )
    return {"families": len(scores), "means": means, "contrast_versus_proposed": contrast, "passed": passed}


def retrieval_split(rows, features: dict, even, odd, frozen) -> dict:
    weight = semantic_matrix()
    ideal_gallery = np.stack([orbit_of(vector) for vector in assemble(even, even_semantic(frozen[:, 0::2], weight), ENERGY)])
    ideal_query = np.stack([orbit_of(vector) for vector in assemble(odd, even_semantic(frozen[:, 1::2], weight), ENERGY)])
    frozen_even = frozen[:, 0::2].mean(axis=1)
    frozen_odd = frozen[:, 1::2].mean(axis=1)
    frozen_even /= np.linalg.norm(frozen_even, axis=1, keepdims=True)
    frozen_odd /= np.linalg.norm(frozen_odd, axis=1, keepdims=True)
    banks = {
        "ideal_target": ideal_gallery[:, 0],
        "student": features["student"][:, 0],
        "proposed": features["proposed"][:, 0],
        "frozen_single": features["frozen"][:, 0],
        "frozen_reference_mean": frozen_even,
    }
    probes = {
        "ideal_target": ideal_query,
        "student": features["student"],
        "proposed": features["proposed"],
        "frozen_single": features["frozen"],
        "frozen_reference_mean": np.repeat(frozen_odd[:, None, :], 72, axis=1),
    }
    by_category = {}
    for position, row in enumerate(rows):
        if row["retrieval_defined"]:
            by_category.setdefault(row["category"], []).append(position)
    usable = {category: members for category, members in by_category.items() if len(members) >= 2}
    scores = {name: {} for name in banks}
    for members in usable.values():
        gallery_ids = [rows[position]["family"] for position in members]
        gallery = {name: np.stack([banks[name][position] for position in members]) for name in banks}
        for position in members:
            per_camera = {name: [] for name in banks}
            for camera in query_cameras():
                for name in banks:
                    query = probes[name][position, camera]
                    per_camera[name].append(retrieval_scores_tie_aware(query[None, :], [rows[position]["family"]], gallery[name], gallery_ids))
            for name in banks:
                scores[name][rows[position]["family"]] = {
                    "mAP": float(np.mean([item["mAP"] for item in per_camera[name]])),
                    "recall_at_1": float(np.mean([item["recall_at_1"] for item in per_camera[name]])),
                }
    return {
        "categories": {category: len(members) for category, members in usable.items()},
        "skipped_singleton_categories": sorted(category for category, members in by_category.items() if len(members) < 2),
        "methods": {name: summarize_retrieval(table, scores["proposed"], scores["frozen_single"]) for name, table in scores.items()},
    }


def subset(rows, names, arrays):
    wanted = set(names)
    chosen = [index for index, row in enumerate(rows) if row["family"] in wanted]
    return [rows[index] for index in chosen], {key: value[chosen] for key, value in arrays.items()}


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def main() -> None:
    if abs(float(ENERGY.sum()) - 1.0) > 1e-9:
        raise RuntimeError("verified energy shares do not sum to 1")
    rows, coefficients, even, odd, images, masks = load_references()
    split = lock_split(rows)
    (OUT / "encoder_split.json").write_text(json.dumps(split, indent=2) + "\n")
    print(json.dumps({"seats": split["seats"], "validation": split["validation"]}, indent=2), flush=True)
    frozen, proposed = encode_renders(rows, images)
    frozen /= np.linalg.norm(frozen, axis=-1, keepdims=True)
    proposed /= np.linalg.norm(proposed, axis=-1, keepdims=True)
    semantic = even_semantic(frozen, semantic_matrix())
    base = assemble(coefficients, semantic, ENERGY)
    ideal = np.stack([orbit_of(vector) for vector in base]).astype(np.float32)
    train_rows, train_arrays = subset(rows, split["training"], {"images": np.stack(images), "ideal": ideal, "coefficients": coefficients, "even": even, "odd": odd, "frozen": frozen, "proposed": proposed})
    device = torch.device("cuda")
    model = load_model(device, proposed=True)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    global INDEXES
    INDEXES = [index.to(device) for index in INDEXES]
    linear = nn.Linear(768, 768, bias=False, device=device)
    nn.init.eye_(linear.weight)
    probe = model.backbone.blocks[0].norm1.weight.detach().clone()
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(linear.parameters()), lr=LR, weight_decay=WEIGHT_DECAY)
    generator = np.random.default_rng(SEED)
    flat_images = train_arrays["images"].reshape(-1, 224, 224, 3)
    flat_targets = torch.tensor(train_arrays["ideal"].reshape(-1, 768), dtype=torch.float32)
    picks = generator.integers(0, len(flat_images), size=(STEPS, BATCH))
    history = []
    model.train()
    linear.train()

    def full_error() -> dict:
        predicted = encode_split(model, linear, train_arrays["images"], device)
        error = degree_mse(torch.tensor(predicted.reshape(-1, 768)), flat_targets)
        model.train()
        linear.train()
        return error

    before = full_error()
    print(json.dumps({"stage": "before", **before}), flush=True)
    for step in range(STEPS):
        batch = flat_images[picks[step]]
        tensor = torch.from_numpy(np.ascontiguousarray(batch)).permute(0, 3, 1, 2)
        target = flat_targets[picks[step]].to(device)
        tokens = model.backbone.prepare_tokens_with_masks(normalize_uint8(tensor, device))
        for block in model.backbone.blocks:
            tokens = block(tokens)
        prediction = project(model.backbone.norm(tokens)[:, 0], linear)
        loss = F.mse_loss(prediction, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(linear.parameters()), CLIP))
        optimizer.step()
        row = {"step": step + 1, "loss": float(loss.detach()), "grad_norm": grad_norm, **{f"degree_{degree}": float((prediction - target).square().index_select(1, INDEXES[degree]).mean()) for degree in range(4)}}
        history.append(row)
        if step + 1 in {1, 50, 100, 250, 500}:
            print(json.dumps(row), flush=True)
        if not np.isfinite(row["loss"]):
            raise RuntimeError("MSE is not finite")
    after = full_error()
    moved = float(torch.linalg.vector_norm(model.backbone.blocks[0].norm1.weight.detach() - probe).item())
    approached = bool(after["total"] < before["total"])
    print(json.dumps({"stage": "after", **after, "approached_on_train": approached, "block0_movement": moved}), flush=True)
    torch.save({"backbone": {name: value.detach().cpu() for name, value in model.state_dict().items()}, "linear": linear.weight.detach().cpu(), "energy": ENERGY, "steps": STEPS}, OUT / "encoder_student.pt")
    student = encode_split(model, linear, np.stack(images), device)
    pairs = {row["spin_id"]: pair_table(rgb, mask) for row, rgb, mask in zip(rows, images, masks)}
    report = {
        "energy": ENERGY.tolist(),
        "settings": {"steps": STEPS, "batch": BATCH, "lr": LR, "weight_decay": WEIGHT_DECAY, "clip": CLIP, "seed": SEED, "loss": "mse"},
        "split": split,
        "train_error": {"before": before, "after": after, "approached_on_train": approached, "block0_movement": moved, "history_checkpoints": [row for row in history if row["step"] in {1, 50, 100, 250, 500}]},
        "splits": {},
    }
    bundle = {"ideal_target": ideal, "frozen": frozen, "proposed": proposed, "student": student, "coefficients": coefficients, "even": even, "odd": odd}
    for name, families in (("training", split["training"]), ("validation", split["validation"])):
        chosen, arrays = subset(rows, families, bundle)
        chosen_pairs = {row["spin_id"]: pairs[row["spin_id"]] for row in chosen}
        windows = []
        for row in chosen:
            windows.extend(motion_windows(row, chosen_pairs[row["spin_id"]], LOW, HIGH))
        geometries = {
            key: geometry(key, arrays[key], chosen, chosen_pairs, windows, arrays["proposed"], arrays["frozen"])
            for key in ("ideal_target", "frozen", "proposed", "student")
        }
        retrieval = retrieval_split(chosen, arrays, arrays["even"], arrays["odd"], arrays["frozen"])
        report["splits"][name] = {"families": len(chosen), "windows": len(windows), "geometry": geometries, "retrieval": retrieval}
        print(json.dumps({"split": name, "student_passed": geometries["student"]["passed"], "ideal_passed": geometries["ideal_target"]["passed"], "student_retrieval": retrieval["methods"]["student"]["passed"], "ideal_retrieval": retrieval["methods"]["ideal_target"]["means"]}, indent=2), flush=True)
    report["decision"] = "stop"
    (OUT / "encoder_report.json").write_text(json.dumps(jsonable(report), indent=2) + "\n")
    print(json.dumps({"approached_on_train": approached, "decision": "stop"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
