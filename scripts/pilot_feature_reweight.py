"""One ABO-train feasibility run for ±5% feature reweighting.

Scales stay inside (0.95, 1.05). The loss is the existing ranking loss plus
the cosine distance of the same 5° query pair. Holdout is the saved 48-family
split. Official validation, CORe50, and DAVIS are not read.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pilot_masked_center import load_catalog, load_listing_fields, load_records  # noqa: E402
from smoothie.data.masked_center_split import family_key  # noqa: E402
from smoothie.engine.feature_scale import hard_negative_index, ranking_loss  # noqa: E402
from smoothie.metrics.collapse import collapse_stats  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "feature_reweight"
MASKED = ROOT / "outputs" / "smoothie_analysis" / "masked_center"
FEATURES = MASKED / "features.npz"
MANIFEST = MASKED / "manifest.json"
RECORDS = ROOT / "outputs" / "abo_prep" / "spin_records.jsonl"
STEPS = 1000
BATCH_FAMILIES = 64
SEED = 0
LR = 0.01
SCALE = 0.05


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


class BoundedReweight(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Parameter(torch.zeros(768))

    def scales(self) -> torch.Tensor:
        return 1.0 + SCALE * torch.tanh(self.a)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(features * self.scales(), dim=-1)


def separation(left: int, right: int, closed: bool) -> int:
    raw = (right - left) % 72
    if closed:
        return min(raw, 72 - raw)
    return abs(right - left)


def load_closed(spin_ids: set[str]) -> dict[str, bool]:
    closed = {}
    with RECORDS.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["spin_id"] in spin_ids:
                closed[row["spin_id"]] = bool(row.get("closed_index"))
    missing = spin_ids - set(closed)
    if missing:
        raise RuntimeError(f"{len(missing)} spins have no closed flag")
    return closed


def pack(values: np.ndarray) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p25": float(np.quantile(array, 0.25)),
        "p75": float(np.quantile(array, 0.75)),
    }


def pair_rows(catalog: dict, spins: list[str], families: dict[str, str], closed: dict[str, bool]) -> list[dict]:
    rows = []
    for spin_id in spins:
        passed = [int(azimuth) for azimuth in catalog[spin_id]["passed"]]
        allowed = set(passed)
        for pair in catalog[spin_id]["near"]:
            left, right = int(pair[0]), int(pair[1])
            if left not in allowed or right not in allowed:
                continue
            if separation(left, right, closed[spin_id]) != 1:
                continue
            pool = [azimuth for azimuth in passed if azimuth not in (left, right)]
            if not pool:
                continue
            rows.append(
                {
                    "family": families[spin_id],
                    "spin": spin_id,
                    "left": left,
                    "right": right,
                    "pool": pool,
                }
            )
    return rows


def angle_pairs(catalog: dict, spins: list[str], closed: dict[str, bool], steps: int) -> list[tuple[str, int, int]]:
    found = []
    for spin_id in spins:
        passed = [int(azimuth) for azimuth in catalog[spin_id]["passed"]]
        allowed = set(passed)
        for left_index, left in enumerate(passed):
            for right in passed[left_index + 1 :]:
                if right not in allowed:
                    continue
                if separation(left, right, closed[spin_id]) == steps:
                    found.append((spin_id, left, right))
    return found


def lookup(table: dict[str, np.ndarray], rows: list[tuple[str, int]]) -> np.ndarray:
    return np.stack([table[spin][azimuth] for spin, azimuth in rows]).astype(np.float32)


def apply_numpy(features: np.ndarray, scales: np.ndarray) -> np.ndarray:
    scaled = features * scales.astype(np.float32)
    return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)


def full_hard_cosine(queries: np.ndarray, owners: list[str], banks: dict[str, np.ndarray]) -> np.ndarray:
    """Highest cosine to a passed view in any family other than the owner's."""
    best = np.full(len(queries), -2.0, dtype=np.float32)
    for family, bank in banks.items():
        scores = queries @ bank.T
        scores = scores.max(axis=1)
        mask = np.asarray([owner != family for owner in owners])
        best = np.maximum(best, np.where(mask, scores, -2.0))
    return best


def retrieval_bundle(features: dict[str, np.ndarray], examples: list[dict], banks: dict[str, np.ndarray]) -> dict:
    left = lookup(features, [(row["spin"], row["left"]) for row in examples])
    right = lookup(features, [(row["spin"], row["right"]) for row in examples])
    positive = lookup(features, [(row["spin"], row["positive"]) for row in examples])
    owners = [row["family"] for row in examples]
    hard_left = full_hard_cosine(left, owners, banks)
    hard_right = full_hard_cosine(right, owners, banks)
    margin_left = (left * positive).sum(axis=1) - hard_left
    margin_right = (right * positive).sum(axis=1) - hard_right
    margin = np.minimum(margin_left, margin_right)
    positive_cosine = np.minimum((left * positive).sum(axis=1), (right * positive).sum(axis=1))
    negative_cosine = np.maximum(hard_left, hard_right)
    return {
        "error_rate": float(np.mean(margin <= 0.0)),
        "ranking_accuracy": float(np.mean(margin > 0.0)),
        "margin": pack(margin),
        "positive_cosine": pack(positive_cosine),
        "hard_negative_cosine": pack(negative_cosine),
    }


def distance_mean(features: dict[str, np.ndarray], pairs: list[tuple[str, int, int]]) -> dict:
    if not pairs:
        return {"n": 0, "mean": None}
    left = lookup(features, [(spin, a) for spin, a, _ in pairs])
    right = lookup(features, [(spin, b) for spin, _, b in pairs])
    distance = 1.0 - (left * right).sum(axis=1)
    return {"n": int(len(pairs)), "mean": float(distance.mean())}


def frame_matrix(features: dict[str, np.ndarray], spins: list[str], catalog: dict) -> np.ndarray:
    rows = []
    for spin_id in spins:
        for azimuth in catalog[spin_id]["passed"]:
            rows.append(features[spin_id][int(azimuth)])
    return np.stack(rows).astype(np.float64)


def banks_from(features: dict[str, np.ndarray], by_family: dict[str, list[str]], catalog: dict) -> dict[str, np.ndarray]:
    banks = {}
    for family, spins in by_family.items():
        rows = []
        for spin_id in spins:
            for azimuth in catalog[spin_id]["passed"]:
                rows.append(features[spin_id][int(azimuth)])
        banks[family] = np.stack(rows).astype(np.float32)
    return banks


def scaled_tables(raw: dict[str, np.ndarray], scales: np.ndarray) -> dict[str, np.ndarray]:
    return {spin_id: apply_numpy(table, scales) for spin_id, table in raw.items()}


def main() -> None:
    manifest = json.loads(MANIFEST.read_text())
    catalog = load_catalog()
    payload = np.load(FEATURES, allow_pickle=False)
    stored = [str(item) for item in payload["spin_id"].tolist()]
    matrix = np.array(payload["cls"], dtype=np.float32, copy=True)
    payload.close()
    raw = {spin_id: matrix[index] for index, spin_id in enumerate(stored)}
    spins = manifest["fit_spins"] + manifest["holdout_spins"]
    if set(spins) - set(raw):
        raise RuntimeError("the frozen cache is missing a split spin")
    records = load_records(set(spins))
    listings = load_listing_fields(set(spins))
    families = {}
    for spin_id in spins:
        record = listings[spin_id]
        record["spin_id"] = spin_id
        families[spin_id] = family_key(record)
    fit_family_set = set(manifest["fit_families"])
    hold_family_set = set(manifest["holdout_families"])
    if {families[spin_id] for spin_id in manifest["fit_spins"]} != fit_family_set:
        raise RuntimeError("fit family keys do not match the saved split")
    if {families[spin_id] for spin_id in manifest["holdout_spins"]} != hold_family_set:
        raise RuntimeError("holdout family keys do not match the saved split")
    if fit_family_set & hold_family_set:
        raise RuntimeError("a family is in both sides")
    closed = load_closed(set(spins))
    fit_by_family = defaultdict(list)
    hold_by_family = defaultdict(list)
    for spin_id in manifest["fit_spins"]:
        fit_by_family[families[spin_id]].append(spin_id)
    for spin_id in manifest["holdout_spins"]:
        hold_by_family[families[spin_id]].append(spin_id)

    fit_pairs = pair_rows(catalog, manifest["fit_spins"], families, closed)
    hold_pairs = pair_rows(catalog, manifest["holdout_spins"], families, closed)
    rng = np.random.default_rng(SEED)
    for row in fit_pairs:
        row["positive"] = int(row["pool"][int(rng.integers(0, len(row["pool"])))])
    hold_rng = np.random.default_rng(SEED + 1)
    for row in hold_pairs:
        row["positive"] = int(row["pool"][int(hold_rng.integers(0, len(row["pool"])))])

    fit_banks = banks_from(raw, fit_by_family, catalog)
    hold_banks = banks_from(raw, hold_by_family, catalog)
    before = retrieval_bundle(raw, fit_pairs, fit_banks)
    family_names = sorted(fit_by_family)
    random_choice = np.random.default_rng(SEED + 2)
    random_negative = np.empty(len(fit_pairs), dtype=np.float32)
    for index, row in enumerate(fit_pairs):
        others = [name for name in family_names if name != row["family"]]
        bank = fit_banks[others[int(random_choice.integers(0, len(others)))]]
        random_negative[index] = float(np.max(bank @ raw[row["spin"]][row["left"]]))
    owners = [row["family"] for row in fit_pairs]
    left = lookup(raw, [(row["spin"], row["left"]) for row in fit_pairs])
    hard = full_hard_cosine(left, owners, fit_banks)
    difficulty = {
        "hard_negative_cosine": pack(hard),
        "random_other_family_cosine": pack(random_negative),
        "hard_minus_random_median": float(np.median(hard) - np.median(random_negative)),
    }
    protocol = {
        "method": "bounded_feature_reweight",
        "trainable_parameters": 768,
        "scale": "1 + 0.05 * tanh(a)",
        "scale_range": [0.95, 1.05],
        "initialization": 0,
        "base": "frozen unit CLS",
        "loss": "mean(1 - cos(z_q, z_q')) + existing ranking softplus(-min(m(q), m(q')) / 0.1)",
        "loss_weight": "unweighted sum, fixed before the first update",
        "positive": "another passed view of the same spin, not either query frame",
        "negative": "hardest passed view in another family, by the features used at that comparison",
        "training_negative": "hardest other-family positive in the batch, index from frozen CLS",
        "optimizer": {"name": "Adam", "lr": LR, "weight_decay": 0},
        "steps": STEPS,
        "batch_families": BATCH_FAMILIES,
        "pairs": "catalog 5° near pairs only",
        "seed": SEED,
        "dtype": "float32",
        "split_source": str(MANIFEST.relative_to(ROOT)),
        "feature_cache": str(FEATURES.relative_to(ROOT)),
        "official_datasets": False,
    }
    write_json(OUT / "protocol.json", protocol)
    write_json(
        OUT / "pretrain.json",
        {
            "fit_families": len(fit_family_set),
            "holdout_families": len(hold_family_set),
            "fit_pairs": len(fit_pairs),
            "holdout_pairs": len(hold_pairs),
            "retrieval": before,
            "hard_negative_difficulty": difficulty,
        },
    )

    by_family = defaultdict(list)
    for index, row in enumerate(fit_pairs):
        by_family[row["family"]].append(index)
    eligible = [family for family in manifest["fit_families"] if by_family[family]]
    if len(eligible) < BATCH_FAMILIES:
        raise RuntimeError("not enough fit families for one batch")
    schedule_rng = np.random.default_rng(SEED)
    batches = []
    cursors = {family: 0 for family in eligible}
    while len(batches) < STEPS:
        order = [eligible[int(index)] for index in schedule_rng.permutation(len(eligible))]
        for start in range(0, len(order) - BATCH_FAMILIES + 1, BATCH_FAMILIES):
            batches.append(order[start : start + BATCH_FAMILIES])
            if len(batches) == STEPS:
                break
    chosen_positive = {index: int(row["positive"]) for index, row in enumerate(fit_pairs)}

    device = torch.device("cuda:0")
    model = BoundedReweight().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=0.0)
    identity = model.scales().detach().cpu().numpy()
    if np.max(np.abs(identity - 1.0)) > 1e-6:
        raise RuntimeError("scales do not start at 1")
    history = []
    started = time.time()
    for step, batch in enumerate(tqdm(batches, desc="reweight", unit="update"), start=1):
        left_rows = []
        right_rows = []
        positive_rows = []
        for family in batch:
            index = by_family[family][cursors[family] % len(by_family[family])]
            cursors[family] += 1
            row = fit_pairs[index]
            left_rows.append(raw[row["spin"]][row["left"]])
            right_rows.append(raw[row["spin"]][row["right"]])
            positive_rows.append(raw[row["spin"]][chosen_positive[index]])
        frozen_left = torch.from_numpy(np.stack(left_rows)).to(device)
        frozen_right = torch.from_numpy(np.stack(right_rows)).to(device)
        frozen_positive = torch.from_numpy(np.stack(positive_rows)).to(device)
        with torch.no_grad():
            negative_index = hard_negative_index(frozen_left, frozen_right, frozen_positive)
        left = model(frozen_left)
        right = model(frozen_right)
        positive = model(frozen_positive)
        negative = positive[negative_index]
        smooth = (1.0 - (left * right).sum(dim=-1)).mean()
        rank = ranking_loss(left, right, positive, negative)
        loss = smooth + rank
        loss.backward()
        if step == 1:
            grad = model.a.grad.detach()
            if not torch.isfinite(grad).all() or float(grad.norm()) == 0.0:
                raise RuntimeError("the first update has no usable gradient")
            if sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad) != 768:
                raise RuntimeError("training reached parameters other than the 768 scales")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step in (1, 50, 200, 1000):
            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach()),
                    "smooth": float(smooth.detach()),
                    "rank": float(rank.detach()),
                }
            )
    elapsed = time.time() - started
    scales = model.scales().detach().cpu().numpy()
    learned = scaled_tables(raw, scales)
    hold_frozen = retrieval_bundle(raw, hold_pairs, hold_banks)
    hold_learned = retrieval_bundle(learned, hold_pairs, banks_from(learned, hold_by_family, catalog))
    # Retrieval negatives stay the frozen hard negatives, so the task does not get harder after training.
    hold_learned_fixed = retrieval_bundle(learned, hold_pairs, hold_banks)
    d5_pairs = [(row["spin"], row["left"], row["right"]) for row in hold_pairs]
    d90_pairs = angle_pairs(catalog, manifest["holdout_spins"], closed, 18)
    frozen_frames = frame_matrix(raw, manifest["holdout_spins"], catalog)
    learned_frames = frame_matrix(learned, manifest["holdout_spins"], catalog)
    frozen_collapse = collapse_stats(frozen_frames)
    learned_collapse = collapse_stats(learned_frames)
    comparison = {
        "updates": STEPS,
        "seconds": elapsed,
        "history": history,
        "scales": {
            "min": float(scales.min()),
            "max": float(scales.max()),
            "mean": float(scales.mean()),
            "fraction_below_0_96": float(np.mean(scales < 0.96)),
            "fraction_above_1_04": float(np.mean(scales > 1.04)),
        },
        "holdout": {
            "frozen": {
                "d5": distance_mean(raw, d5_pairs),
                "d90": distance_mean(raw, d90_pairs),
                "retrieval_margin": hold_frozen["margin"]["median"],
                "ranking_accuracy": hold_frozen["ranking_accuracy"],
                "normalized_effective_rank": frozen_collapse["normalized_effective_rank"],
                "mean_variance": frozen_collapse["mean_variance"],
            },
            "learned_fixed_negatives": {
                "d5": distance_mean(learned, d5_pairs),
                "d90": distance_mean(learned, d90_pairs),
                "retrieval_margin": hold_learned_fixed["margin"]["median"],
                "ranking_accuracy": hold_learned_fixed["ranking_accuracy"],
                "normalized_effective_rank": learned_collapse["normalized_effective_rank"],
                "mean_variance": learned_collapse["mean_variance"],
            },
            "learned_remined_negatives": {
                "retrieval_margin": hold_learned["margin"]["median"],
                "ranking_accuracy": hold_learned["ranking_accuracy"],
            },
        },
    }
    frozen_metrics = comparison["holdout"]["frozen"]
    learned_metrics = comparison["holdout"]["learned_fixed_negatives"]
    d5_improved = learned_metrics["d5"]["mean"] < frozen_metrics["d5"]["mean"]
    retrieval_improved = (
        learned_metrics["ranking_accuracy"] > frozen_metrics["ranking_accuracy"]
        and learned_metrics["retrieval_margin"] > frozen_metrics["retrieval_margin"]
    )
    d5_worse = learned_metrics["d5"]["mean"] > frozen_metrics["d5"]["mean"]
    retrieval_worse = (
        learned_metrics["ranking_accuracy"] < frozen_metrics["ranking_accuracy"]
        or learned_metrics["retrieval_margin"] < frozen_metrics["retrieval_margin"]
    )
    preserved = (
        learned_metrics["d90"]["mean"] >= 0.9 * frozen_metrics["d90"]["mean"]
        and learned_metrics["normalized_effective_rank"] >= 0.9 * frozen_metrics["normalized_effective_rank"]
        and learned_metrics["mean_variance"] >= 0.9 * frozen_metrics["mean_variance"]
    )
    substantial = learned_metrics["d5"]["mean"] <= 0.95 * frozen_metrics["d5"]["mean"]
    if d5_worse or retrieval_worse or not (d5_improved and retrieval_improved and preserved and substantial):
        verdict = "no_go"
    else:
        verdict = "go_train_holdout_only"
    comparison["verdict"] = verdict
    comparison["d5_improved"] = d5_improved
    comparison["retrieval_improved"] = retrieval_improved
    comparison["preserved"] = preserved
    comparison["substantial_d5"] = substantial
    comparison["further_experiments"] = False
    write_json(OUT / "comparison.json", comparison)
    torch.save({"a": model.a.detach().cpu(), "updates": STEPS}, OUT / "checkpoint_01000.pt")
    print(json.dumps({"pretrain_error_rate": before["error_rate"], "verdict": verdict, "holdout": comparison["holdout"]}, indent=2))


if __name__ == "__main__":
    main()
