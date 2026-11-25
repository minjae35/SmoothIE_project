"""Diagnostic readout for the multiview drop. Encoders stay frozen.

The linear probe is not a new success criterion. Its settings are written
before any accuracy is computed. Prototype files are read and left unchanged.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import PROPOSED_SHA, choose_families, family_rows, sha256  # noqa: E402
from eval_instance_aware_multiview import distant_four, encode_map, product_types, unit_mean  # noqa: E402
from eval_instance_aware_retrieval import load_student  # noqa: E402
from pilot_whole_partial import SELECTION, frame_path, official_crop  # noqa: E402
from smoothie.data.abo import ROI_AZIMUTHS  # noqa: E402
from train_instance_aware import DISTILL, OUT, build_pool, write_json  # noqa: E402

README = ROOT / "README.md"
LOCK_PATH = OUT / "multiview_probe_lock.json"
REPORT_PATH = OUT / "multiview_probe_diagnostic.json"
EXPECTED_IMAGES = 68850


def membership(pool: dict) -> dict:
    spatial = json.loads((ROOT / "outputs/smoothie_analysis/spatial_readout/split_manifest.json").read_text())
    old = json.loads((ROOT / "outputs/smoothie_analysis/masked_center/manifest.json").read_text())
    eligible = sorted({row["family"] for row in spatial["train_rows"]} - set(old["holdout_families"]) - {row["family"] for row in spatial["hold_rows"]})
    order = [eligible[int(index)] for index in np.random.default_rng(0).permutation(len(eligible))]
    internal = order[:64]
    after_dev = order[64:]
    trained = set(pool["families"])
    no_window = sorted(set(after_dev) - trained)
    eval_rows = json.loads((OUT / "multiview_lock.json").read_text())["eval"]
    eval_families = {row["family"] for row in eval_rows}
    train_spins = set(pool["spins"])
    eval_spins = {row["spin_id"] for row in eval_rows}
    return {
        "prose_encoder_families": 1078,
        "prose_list_saved": False,
        "eligible_families": len(eligible),
        "internal_dev_families": len(internal),
        "families_after_removing_internal_dev": len(after_dev),
        "encoder_families_executed": len(trained),
        "prototype_families": len(trained),
        "encoder_equals_prototype_set": trained == set(pool["families"]),
        "executed_minus_prose": len(trained) - 1078,
        "after_dev_without_qualifying_window": no_window,
        "eval_families": len(eval_families),
        "eval_intersect_encoder": sorted(eval_families & trained),
        "eval_intersect_internal_dev": len(eval_families & set(internal)),
        "internal_dev_not_in_eval": sorted(set(internal) - eval_families),
        "eval_spin_intersect_encoder_spins": sorted(eval_spins & train_spins),
    }


def prototype_accuracies() -> dict:
    saved = json.loads((OUT / "multiview_exploratory.json").read_text())
    locked = json.loads((OUT / "multiview_lock.json").read_text())["eval"]
    if [row["family"] for row in locked] != saved["families_order"]:
        raise RuntimeError("saved prototype predictions do not follow the locked family order")
    labels = [row["product_type"] for row in locked]
    found = {}
    for name, predictions in saved["predictions"].items():
        flags = [float(pred == label) for pred, label in zip(predictions, labels)]
        buckets = defaultdict(list)
        for label, flag in zip(labels, flags):
            buckets[label].append(flag)
        category = {key: float(np.mean(values)) for key, values in buckets.items()}
        category_balanced = float(np.mean([category[key] for key in sorted(category)]))
        if abs(category_balanced - saved["accuracy"][name]) > 1e-12:
            raise RuntimeError(f"published prototype accuracy moved for {name}")
        found[name] = {
            "category_balanced": category_balanced,
            "object_balanced": float(np.mean(flags)),
            "per_category": category,
        }
    return found


def pair_summary(features: np.ndarray, labels: np.ndarray, reference: np.ndarray) -> dict:
    gram = features @ features.T
    base = reference @ reference.T
    index = np.triu_indices(len(labels), 1)
    same = labels[index[0]] == labels[index[1]]
    current = gram[index]
    previous = base[index]
    delta = current - previous

    def block(mask: np.ndarray) -> dict:
        return {
            "pairs": int(mask.sum()),
            "mean_cosine": float(current[mask].mean()),
            "proposed_mean_cosine": float(previous[mask].mean()),
            "mean_delta_versus_proposed": float(delta[mask].mean()),
        }

    centered = current - current.mean()
    other = previous - previous.mean()
    return {
        "same_category": block(same),
        "different_category": block(~same),
        "gap_same_minus_different": float(current[same].mean() - current[~same].mean()),
        "proposed_gap_same_minus_different": float(previous[same].mean() - previous[~same].mean()),
        "pairwise_cosine_correlation_with_proposed": float((centered * other).sum() / np.linalg.norm(centered) / np.linalg.norm(other)),
    }


def category_gap(features: np.ndarray, labels: np.ndarray) -> dict:
    names = sorted(set(labels))
    same_means = []
    different_means = []
    for name in names:
        own = features[labels == name]
        other = features[labels != name]
        if len(own) < 2:
            continue
        own_gram = own @ own.T
        same_means.append(float(own_gram[np.triu_indices(len(own), 1)].mean()))
        different_means.append(float((own @ other.T).mean()))
    return {
        "categories_with_two_or_more_families": len(same_means),
        "mean_same_cosine": float(np.mean(same_means)),
        "mean_different_cosine": float(np.mean(different_means)),
        "gap": float(np.mean(same_means) - np.mean(different_means)),
    }


def eval_margins(eval_features: np.ndarray, eval_labels: np.ndarray, fit_features: np.ndarray, fit_labels: np.ndarray) -> dict:
    scores = eval_features @ fit_features.T
    same_values = []
    different_values = []
    for row, label in enumerate(eval_labels):
        same = fit_labels == label
        same_values.append(float(scores[row, same].mean()))
        different_values.append(float(scores[row, ~same].mean()))
    same_array = np.asarray(same_values)
    different_array = np.asarray(different_values)
    return {
        "families": int(len(eval_labels)),
        "mean_cosine_to_same_category_fit": float(same_array.mean()),
        "mean_cosine_to_other_category_fit": float(different_array.mean()),
        "mean_margin": float((same_array - different_array).mean()),
    }


def accuracies(predictions: np.ndarray, labels: np.ndarray) -> dict:
    flags = predictions == labels
    buckets = defaultdict(list)
    for label, flag in zip(labels, flags):
        buckets[str(label)].append(float(flag))
    per_category = {key: float(np.mean(values)) for key, values in buckets.items()}
    return {
        "category_balanced": float(np.mean([per_category[key] for key in sorted(per_category)])),
        "object_balanced": float(flags.mean()),
        "per_category": per_category,
        "correct": flags.astype(np.float64),
    }


def intervals(correct: dict[str, np.ndarray], labels: np.ndarray) -> dict:
    names = list(correct)
    generator = np.random.default_rng(0)
    buckets = defaultdict(list)
    for index, label in enumerate(labels):
        buckets[str(label)].append(index)
    active = sorted(buckets)
    category_draw = {name: generator.integers(0, len(buckets[name]), size=(10000, len(buckets[name]))) for name in active}
    object_draw = generator.integers(0, len(labels), size=(10000, len(labels)))
    category_curves = {}
    object_curves = {}
    for name in names:
        category_curves[name] = np.mean([correct[name][np.asarray(buckets[label])[category_draw[label]]].mean(axis=1) for label in active], axis=0)
        object_curves[name] = correct[name][object_draw].mean(axis=1)
    found = {}
    for left, right in (("candidate", "control"), ("candidate", "proposed"), ("candidate", "frozen")):
        for kind, curves in (("category_balanced", category_curves), ("object_balanced", object_curves)):
            delta = curves[left] - curves[right]
            point = float(correct[left].mean() if kind == "object_balanced" else np.mean([correct[left][np.asarray(buckets[label])].mean() for label in active]) - (correct[right].mean() if kind == "object_balanced" else np.mean([correct[right][np.asarray(buckets[label])].mean() for label in active])))
            if kind == "category_balanced":
                point = float(np.mean([correct[left][np.asarray(buckets[label])].mean() for label in active]) - np.mean([correct[right][np.asarray(buckets[label])].mean() for label in active]))
            else:
                point = float(correct[left].mean() - correct[right].mean())
            found[f"{left}_minus_{right}_{kind}"] = {
                "point": point,
                "ci95": [float(np.quantile(delta, 0.025)), float(np.quantile(delta, 0.975))],
            }
    return found


def main() -> None:
    selection = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    readme = (README.stat().st_mtime, README.stat().st_size, sha256(README))
    if sha256(DISTILL / "proposed.pt") != PROPOSED_SHA:
        raise RuntimeError("Proposed checkpoint hash changed")
    probe_lock = {
        "role": "diagnostic linear probe only; it does not replace or rescore the prototype evaluation",
        "encoders": "frozen, no gradient, no optimizer step",
        "labels_used_by": "linear probe only",
        "train_rows": "one vector per prototype family: L2 mean of that family's non-ROI passed views",
        "eval_rows": "one vector per locked eval family: L2 mean of the same four views",
        "shared_views": "multiview_lock.json and the same fit views that built the prototypes",
        "scaling": "none",
        "classifier": {
            "class": "sklearn.linear_model.LogisticRegression",
            "penalty": "l2",
            "C": 1.0,
            "solver": "lbfgs",
            "max_iter": 1000,
            "tol": 0.0001,
            "fit_intercept": True,
            "class_weight": None,
            "random_state": 0,
        },
        "category_balanced": "unweighted mean of per-category top-1 on eval categories",
        "object_balanced": "unweighted mean of family top-1",
        "intervals": "paired bootstrap, 10000 draws, seed 0; category draws stay inside each category; object draws resample families",
        "cosine": "unit family means. Pair-equal and category-equal summaries separate same-category from different-category pairs, each compared with Proposed. Eval means are also compared with same-category and other-category fit families.",
    }
    write_json(LOCK_PATH, probe_lock)
    print(json.dumps({"probe_locked": True}), flush=True)

    pool = build_pool()
    sets = membership(pool)
    published = prototype_accuracies()
    types = product_types()
    catalog = json.loads((ROOT / "outputs/smoothie_train/pair_catalog.json").read_text())
    spatial = json.loads((ROOT / "outputs/smoothie_analysis/spatial_readout/split_manifest.json").read_text())
    fit = set(pool["families"])
    fit_views = defaultdict(list)
    squares = {}
    fit_labels = {}
    for row in catalog["spins"]:
        family = spatial["spin_family"].get(row["spin_id"])
        if family not in fit:
            continue
        product = types.get(row["spin_id"])
        if not product:
            continue
        fit_labels[family] = product
        squares[row["spin_id"]] = row["square"]
        for azimuth in sorted(int(item) for item in row["passed"] if int(item) not in ROI_AZIMUTHS):
            fit_views[family].append((row["spin_id"], azimuth))
    ambiguous = [family for family, rows in defaultdict(list, {family: [] for family in fit}).items() if False]
    del ambiguous
    label_sets = defaultdict(set)
    for family, pairs in fit_views.items():
        label_sets[family].add(fit_labels[family])
    if any(len(values) != 1 for values in label_sets.values()):
        raise RuntimeError("a fit family has more than one product type")
    eval_rows = json.loads((OUT / "multiview_lock.json").read_text())["eval"]
    square_of = {row["spin_id"]: row["square"] for row in catalog["spins"]}
    needed = {}
    owners = defaultdict(list)
    for family, pairs in fit_views.items():
        for spin_id, azimuth in pairs:
            if frame_path(spin_id, azimuth).exists():
                needed[(spin_id, azimuth)] = squares[spin_id]
                owners[family].append((spin_id, azimuth))
    for row in eval_rows:
        for azimuth in row["views"]:
            needed[(row["spin_id"], azimuth)] = square_of[row["spin_id"]]
    if len(needed) != EXPECTED_IMAGES:
        raise RuntimeError(f"view set changed: {len(needed)} != {EXPECTED_IMAGES}")

    def load_one(key):
        spin_id, azimuth = key
        return key, official_crop(spin_id, azimuth, needed[key])

    images = {}
    with ThreadPoolExecutor(max_workers=16) as workers:
        for key, image in workers.map(load_one, list(needed)):
            images[key] = image
    device = torch.device("cuda:0")
    sources = {
        "frozen": (None, False),
        "proposed": (DISTILL / "proposed.pt", False),
        "control": (OUT / "control_step100.pt", True),
        "candidate": (OUT / "candidate_step100.pt", True),
    }
    if set(owners) != fit:
        raise RuntimeError("prototype families and executed encoder families differ")
    sets["encoder_equals_prototype_set"] = True
    sets["prototype_families_with_views"] = len(owners)
    fit_order = sorted(owners)
    fit_label_array = np.asarray([fit_labels[family] for family in fit_order])
    eval_label_array = np.asarray([row["product_type"] for row in eval_rows])
    means = {}
    eval_means = {}
    probe = {}
    correct = {}
    for name, (path, complete) in sources.items():
        if path is None:
            from train_instance_aware import FourBlockStudent
            model = FourBlockStudent().to(device).eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
        else:
            model = load_student(path, device, complete)
        encoded = encode_map(model, images, device)
        del model
        torch.cuda.empty_cache()
        means[name] = np.stack([unit_mean([encoded[key] for key in owners[family]]) for family in fit_order])
        eval_means[name] = np.stack([unit_mean([encoded[(row["spin_id"], azimuth)] for azimuth in row["views"]]) for row in eval_rows])
        del encoded
        classifier = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-4, fit_intercept=True, class_weight=None, random_state=0)
        classifier.fit(means[name], fit_label_array)
        predicted = classifier.predict(eval_means[name])
        scored = accuracies(predicted, eval_label_array)
        correct[name] = scored.pop("correct")
        probe[name] = {**scored, "iterations": int(np.max(classifier.n_iter_))}
        print(json.dumps({"model": name, "encoded": True}), flush=True)
    cosine = {
        name: pair_summary(means[name], fit_label_array, means["proposed"])
        for name in means
        if name != "proposed"
    }
    cosine_by_category = {name: category_gap(means[name], fit_label_array) for name in means}
    margins = {name: eval_margins(eval_means[name], eval_label_array, means[name], fit_label_array) for name in means}
    report = {
        "exploratory": True,
        "official_winner": False,
        "changes_success_criteria": False,
        "prototype_file_unchanged": True,
        "probe_lock": str(LOCK_PATH),
        "membership": sets,
        "prototype_accuracy_from_saved_predictions": published,
        "linear_probe": probe,
        "linear_probe_contrasts": intervals(correct, eval_label_array),
        "fit_pairwise_cosine_versus_proposed": cosine,
        "fit_category_equal_cosine": cosine_by_category,
        "eval_to_fit_cosine": margins,
    }
    write_json(REPORT_PATH, report)
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection or (README.stat().st_mtime, README.stat().st_size, sha256(README)) != readme:
        raise RuntimeError("selection.json or README.md changed")
    print(json.dumps({"probe": {name: {"category": probe[name]["category_balanced"], "object": probe[name]["object_balanced"]} for name in probe}}), flush=True)


if __name__ == "__main__":
    main()
