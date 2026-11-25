"""One task-vector check: Proposed + 1 * (Candidate100 - Control100).

Geometry uses the saved internal-dev rules. Downstream runs only if every
geometry check passes. No optimizer step and no overwrite of prior results.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import PROPOSED_SHA, choose_families, family_rows, load_pair_table, retrieval_by_object, sha256  # noqa: E402
from eval_fourier_proposed import contrast  # noqa: E402
from eval_instance_aware_retrieval import encode_bank, geometry_gate, label_map, load_student, paired  # noqa: E402
from pilot_second_order import collect_windows  # noqa: E402
from pilot_whole_partial import SELECTION, frame_path, official_crop  # noqa: E402
from train_instance_aware import (  # noqa: E402
    DISTILL,
    HIGH,
    LOW,
    OUT,
    FourBlockStudent,
    cache_references,
    evaluate,
    load_images,
    write_json,
)

README = ROOT / "README.md"
TASK_PATH = OUT / "task_vector.pt"
REPORT_PATH = OUT / "task_vector_exploratory.json"
SCALE = 1.0


def trainable_state(model: FourBlockStudent) -> dict[str, torch.Tensor]:
    return {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}


def build_vector() -> dict:
    proposed_file = torch.load(DISTILL / "proposed.pt", map_location="cpu", weights_only=True)["trainable"]
    control_file = torch.load(OUT / "control_step100.pt", map_location="cpu", weights_only=False)["trainable"]
    candidate_file = torch.load(OUT / "candidate_step100.pt", map_location="cpu", weights_only=False)["trainable"]
    fresh = FourBlockStudent()
    dinov2 = trainable_state(fresh)
    fresh.load_proposed(proposed_file)
    proposed = trainable_state(fresh)
    early = [name for name in proposed if ".blocks.8." in name or ".blocks.9." in name]
    late = [name for name in proposed if name not in early]
    if not early or not late:
        raise RuntimeError("the trainable mask does not split into blocks 8-9 and 10-11/norm")
    if any(not torch.equal(proposed[name], dinov2[name]) for name in early):
        raise RuntimeError("blocks 8-9 are not the shared DINOv2 initialization")
    if any(not torch.equal(proposed[name], proposed_file[name].cpu()) for name in late):
        raise RuntimeError("blocks 10-11 or the final norm do not match Proposed")
    if set(control_file) != set(candidate_file) or set(control_file) != set(proposed):
        raise RuntimeError("trainable parameter names do not correspond")
    vector = {}
    max_delta = 0.0
    for name in sorted(proposed):
        if tuple(control_file[name].shape) != tuple(candidate_file[name].shape) or tuple(control_file[name].shape) != tuple(proposed[name].shape):
            raise RuntimeError(f"shape mismatch at {name}")
        delta = candidate_file[name].float().cpu() - control_file[name].float().cpu()
        max_delta = max(max_delta, float(delta.abs().max()))
        vector[name] = (proposed[name].float() + SCALE * delta).to(dtype=proposed[name].dtype)
    if max_delta == 0:
        raise RuntimeError("Candidate and Control are identical")
    return {
        "weights": vector,
        "keys": len(vector),
        "early_blocks_match_dinov2": True,
        "late_blocks_match_proposed_file": True,
        "max_abs_candidate_minus_control": max_delta,
        "scale": SCALE,
    }


def load_task(device: torch.device) -> FourBlockStudent:
    model = FourBlockStudent().to(device).eval()
    own = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in torch.load(TASK_PATH, map_location="cpu", weights_only=False)["trainable"].items():
            own[name].copy_(value.to(device))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def geometry(device: torch.device) -> dict:
    dev_rows = family_rows(choose_families()["internal_dev"])
    dev_pairs = load_pair_table({row["spin_id"] for row in dev_rows})
    dev_windows = collect_windows(dev_rows, dev_pairs, LOW, HIGH)
    views = {}
    for row in dev_rows:
        for azimuth in range(72):
            if frame_path(row["spin_id"], azimuth).exists():
                views[(row["spin_id"], azimuth)] = row["square"]
    if len(views) != 64 * 72:
        raise RuntimeError(f"internal-dev frames are incomplete: {len(views)}")
    images = load_images(views)
    proposed = FourBlockStudent().to(device).eval()
    proposed.load_proposed(torch.load(DISTILL / "proposed.pt", map_location="cpu", weights_only=True)["trainable"])
    frozen = FourBlockStudent().to(device).eval()
    proposed_table = cache_references(proposed, images, device)
    frozen_table = cache_references(frozen, images, device)
    del proposed, frozen
    torch.cuda.empty_cache()
    task = load_task(device)
    scored = evaluate(task, images, dev_rows, dev_pairs, dev_windows, proposed_table, frozen_table, device)
    for parameter in task.parameters():
        parameter.requires_grad_(False)
    del task
    torch.cuda.empty_cache()
    return scored


def retrieval(device: torch.device) -> dict:
    from analyze_core50_trajectory import load_frame
    from eval_instance_aware_retrieval import FROZEN_CORE
    from readout_data import list_sequences
    from smoothie.data.core50 import DEV_CATEGORIES, DEV_GALLERY_SESSION, DEV_QUERY_SESSIONS, assert_development, development_protocol

    assert_development(development_protocol())
    sequences = list_sequences()
    rows, images = [], []
    for sequence in sequences:
        if int(sequence["category"]) not in DEV_CATEGORIES or int(sequence["session"]) not in (DEV_GALLERY_SESSION, *DEV_QUERY_SESSIONS):
            raise RuntimeError("a CORe50 sequence left development")
        for path in sequence["paths"]:
            rows.append({"frame": f"s{sequence['session']}/{sequence['object_id']}/{path.stem}", "object_id": sequence["object_id"], "session": int(sequence["session"]), "category": int(sequence["category"])})
            images.append(load_frame(path))
    with np.load(FROZEN_CORE, allow_pickle=True) as payload:
        frozen_sequences = [np.array(payload["features"][index], dtype=np.float32, copy=True) for index in range(len(sequences))]
    frozen = {}
    for sequence, bank in zip(sequences, frozen_sequences):
        for path, vector in zip(sequence["paths"], bank):
            frozen[f"s{sequence['session']}/{sequence['object_id']}/{path.stem}"] = vector
    banks = {"frozen": frozen}
    for name, path, complete in (
        ("proposed", DISTILL / "proposed.pt", False),
        ("control", OUT / "control_step100.pt", True),
        ("task", TASK_PATH, True),
    ):
        model = load_task(device) if name == "task" else load_student(path, device, complete)
        encoded = encode_bank(model, images, device)
        banks[name] = {row["frame"]: vector for row, vector in zip(rows, encoded)}
        del model
        torch.cuda.empty_cache()
    scores = {name: retrieval_by_object(bank, rows) for name, bank in banks.items()}
    keys = sorted(scores["task"])
    draw = np.random.default_rng(0).integers(0, len(keys), size=(10000, len(keys)))
    contrasts = {}
    for metric in ("mAP", "recall_at_1"):
        contrasts[metric] = {
            "task_minus_control": paired({key: scores["control"][key][metric] for key in keys}, {key: scores["task"][key][metric] for key in keys}, draw),
            "task_minus_proposed": paired({key: scores["proposed"][key][metric] for key in keys}, {key: scores["task"][key][metric] for key in keys}, draw),
            "task_minus_frozen": paired({key: scores["frozen"][key][metric] for key in keys}, {key: scores["task"][key][metric] for key in keys}, draw),
        }
    means = {name: {metric: float(np.mean([row[metric] for row in table.values()])) for metric in ("mAP", "recall_at_1")} for name, table in scores.items()}
    noninferior = contrasts["mAP"]["task_minus_proposed"]["lower95_one_sided"] > -0.002 and contrasts["recall_at_1"]["task_minus_proposed"]["lower95_one_sided"] > -0.005
    frozen_screen = means["task"]["mAP"] >= means["frozen"]["mAP"] - 0.03 and means["task"]["recall_at_1"] >= means["frozen"]["recall_at_1"] - 0.03
    return {
        "objects": len(keys),
        "frames": len(rows),
        "means": means,
        "contrasts": contrasts,
        "map_label": label_map(contrasts["mAP"]["task_minus_control"], contrasts["mAP"]["task_minus_proposed"]),
        "noninferior_versus_proposed": bool(noninferior),
        "frozen_screen": bool(frozen_screen),
    }


def multiview(device: torch.device) -> dict:
    from eval_instance_aware_multiview import balanced, encode_map, interval, label_for, one_sided_p, product_types, unit_mean
    from smoothie.data.abo import ROI_AZIMUTHS
    from train_instance_aware import build_pool

    saved = json.loads((OUT / "multiview_exploratory.json").read_text())
    locked = json.loads((OUT / "multiview_lock.json").read_text())["eval"]
    if [row["family"] for row in locked] != saved["families_order"]:
        raise RuntimeError("saved multiview order changed")
    pool = build_pool()
    types = product_types()
    catalog = json.loads((ROOT / "outputs/smoothie_train/pair_catalog.json").read_text())
    spatial = json.loads((ROOT / "outputs/smoothie_analysis/spatial_readout/split_manifest.json").read_text())
    fit = set(pool["families"])
    spins_of = defaultdict(list)
    for row in catalog["spins"]:
        family = spatial["spin_family"].get(row["spin_id"])
        if family in fit:
            spins_of[family].append(row)
    fit_types = defaultdict(list)
    squares = {}
    fit_views = defaultdict(list)
    for family, rows in spins_of.items():
        found = sorted({types.get(row["spin_id"]) for row in rows if types.get(row["spin_id"])})
        if len(found) != 1:
            continue
        fit_types[found[0]].append(family)
        for row in rows:
            squares[row["spin_id"]] = row["square"]
            for azimuth in sorted(int(item) for item in row["passed"] if int(item) not in ROI_AZIMUTHS):
                if frame_path(row["spin_id"], azimuth).exists():
                    fit_views[family].append((row["spin_id"], azimuth))
    categories = sorted(fit_types)
    needed = {}
    for pairs in fit_views.values():
        for spin_id, azimuth in pairs:
            needed[(spin_id, azimuth)] = squares[spin_id]
    for row in locked:
        for azimuth in row["views"]:
            needed[(row["spin_id"], azimuth)] = squares[row["spin_id"]]
    if len(needed) != 68850:
        raise RuntimeError(f"multiview view set changed: {len(needed)}")

    def load_one(key):
        spin_id, azimuth = key
        return key, official_crop(spin_id, azimuth, needed[key])

    images = {}
    with ThreadPoolExecutor(max_workers=16) as pool_workers:
        for key, image in pool_workers.map(load_one, list(needed)):
            images[key] = image
    model = load_task(device)
    encoded = encode_map(model, images, device)
    del model, images
    torch.cuda.empty_cache()
    family_vectors = {}
    for family, pairs in fit_views.items():
        rows = [encoded[(spin_id, azimuth)] for spin_id, azimuth in pairs if (spin_id, azimuth) in encoded]
        if rows:
            family_vectors[family] = unit_mean(rows)
    prototypes = [unit_mean([family_vectors[family] for family in fit_types[category] if family in family_vectors]) for category in categories]
    matrix = np.stack(prototypes)
    flags = []
    for row in locked:
        views = np.stack([encoded[(row["spin_id"], azimuth)] for azimuth in row["views"]])
        choice = categories[int(np.argmax((views @ matrix.T).mean(axis=0)))]
        flags.append(choice == row["product_type"])
    labels = [row["product_type"] for row in locked]
    saved_flags = {name: np.asarray([float(pred == label) for pred, label in zip(saved["predictions"][name], labels)]) for name in saved["predictions"]}
    task_flags = np.asarray(flags, dtype=np.float64)
    buckets = defaultdict(list)
    for label, flag in zip(labels, task_flags):
        buckets[label].append(flag)
    point = float(np.mean([np.mean(buckets[name]) for name in sorted(buckets)]))
    object_point = float(task_flags.mean())
    grouped = {name: defaultdict(list) for name in list(saved_flags) + ["task"]}
    for index, label in enumerate(labels):
        for name, values in saved_flags.items():
            grouped[name][label].append(values[index])
        grouped["task"][label].append(task_flags[index])
    grouped = {name: {key: np.asarray(value, dtype=np.float64) for key, value in rows.items()} for name, rows in grouped.items()}
    active = sorted(grouped["task"])
    generator = np.random.default_rng(0)
    draw = {category: generator.integers(0, len(grouped["task"][category]), size=(10000, len(grouped["task"][category]))) for category in active}
    curves = {name: balanced(grouped[name], draw) for name in grouped}
    contrasts = {}
    for reference in ("control", "proposed", "frozen"):
        delta = curves["task"] - curves[reference]
        reference_point = float(np.mean([np.mean(grouped[reference][category]) for category in active]))
        contrasts[f"task_minus_{reference}"] = interval(delta, point - reference_point)
    p_values = {
        comparison: {
            "margin_0": one_sided_p(curves["task"] - curves[reference], contrasts[comparison]["point"], 0.0),
            "margin_0.01": one_sided_p(curves["task"] - curves[reference], contrasts[comparison]["point"], 0.01),
        }
        for comparison, reference in (("task_minus_control", "control"), ("task_minus_proposed", "proposed"))
    }
    return {
        "families": len(locked),
        "categories": len(active),
        "category_balanced": point,
        "object_balanced": object_point,
        "saved_category_balanced": saved["accuracy"],
        "contrasts": contrasts,
        "p_values": p_values,
        "label": label_for(contrasts["task_minus_control"], contrasts["task_minus_proposed"]),
    }


def hmdb(device: torch.device) -> dict:
    from sklearn.linear_model import LogisticRegression

    from eval_instance_aware_hmdb51 import grab, group_curves, interval, label_for
    from eval_instance_aware_multiview import encode_map

    lock = json.loads((OUT / "hmdb51_lock.json").read_text())
    rows = load_hmdb_rows(lock)
    print(json.dumps({"hmdb_decode": len(rows)}), flush=True)
    decoded = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for path_text, images, _length in pool.map(grab, [row["path"] for row in rows], chunksize=8):
            decoded[path_text] = images
    order = rows
    images = {}
    for row_index, row in enumerate(order):
        frames = decoded[row["path"]]
        if frames is None:
            raise RuntimeError(f"locked clip became unreadable: {row['filename']}")
        for frame_index in range(8):
            images[(row_index, frame_index)] = frames[frame_index]
    del decoded
    banks = {}
    for name, loader in (
        ("frozen", lambda: frozen_model(device)),
        ("proposed", lambda: load_student(DISTILL / "proposed.pt", device, False)),
        ("control", lambda: load_student(OUT / "control_step100.pt", device, True)),
        ("task", lambda: load_task(device)),
    ):
        model = loader()
        encoded = encode_map(model, images, device)
        del model
        torch.cuda.empty_cache()
        features = []
        for row_index in range(len(order)):
            bank = np.stack([encoded[(row_index, frame_index)] for frame_index in range(8)])
            features.append(np.concatenate([bank[:4].mean(axis=0), bank[4:].mean(axis=0)]))
        banks[name] = np.stack(features)
        del encoded
    n_fit = len(lock["fit"])
    labels = np.asarray([row["class"] for row in order])
    eval_rows = order[n_fit:]
    scores, flag_bank = {}, {}
    for name, matrix in banks.items():
        classifier = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-4, fit_intercept=True, class_weight=None, random_state=0)
        classifier.fit(matrix[:n_fit], labels[:n_fit])
        predicted = classifier.predict(matrix[n_fit:])
        flags = (predicted == labels[n_fit:]).astype(np.float64)
        flag_bank[name] = flags
        buckets = defaultdict(list)
        for flag, row in zip(flags, eval_rows):
            buckets[row["class"]].append(float(flag))
        scores[name] = {"category_balanced_top1": float(np.mean([np.mean(buckets[key]) for key in sorted(buckets)])), "clip_top1": float(flags.mean())}
    grouped = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(eval_rows):
        grouped[row["class"]][row["source"]].append(index)
    groups = {class_name: [np.asarray(grouped[class_name][source], dtype=np.int64) for source in sorted(grouped[class_name])] for class_name in sorted(grouped)}
    generator = np.random.default_rng(0)
    draws = {class_name: generator.integers(0, len(groups[class_name]), size=(10000, len(groups[class_name]))) for class_name in groups}
    curves = {name: group_curves(flag_bank[name], eval_rows, draws, groups) for name in flag_bank}
    contrasts = {}
    for reference in ("control", "proposed", "frozen"):
        point = scores["task"]["category_balanced_top1"] - scores[reference]["category_balanced_top1"]
        contrasts[f"task_minus_{reference}"] = interval(curves["task"][0] - curves[reference][0], point)
    return {"scores": scores, "contrasts": contrasts, "label": label_for(contrasts["task_minus_control"], contrasts["task_minus_proposed"]), "eval_clips": len(eval_rows)}


def frozen_model(device: torch.device) -> FourBlockStudent:
    model = FourBlockStudent().to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def load_hmdb_rows(lock: dict) -> list[dict]:
    from eval_instance_aware_hmdb51 import VIDEO_ROOT

    found = {}
    for path in VIDEO_ROOT.rglob("*.avi"):
        found.setdefault(path.name, []).append(path)
    rows = []
    for row in lock["fit"] + lock["eval"]:
        matches = [path for path in found.get(row["filename"], []) if path.parent.name == row["class"]]
        if len(matches) > 1:
            matches = [sorted(matches, key=lambda path: (len(path.parts), str(path)))[0]]
        if len(matches) != 1:
            raise RuntimeError(f"missing locked clip {row['filename']}")
        rows.append({**row, "path": str(matches[0])})
    return rows


def main() -> None:
    progress_path = OUT / "progress.json"
    saved_progress = progress_path.read_bytes() if progress_path.exists() else None
    selection = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    readme = (README.stat().st_mtime, README.stat().st_size, sha256(README))
    try:
        if sha256(DISTILL / "proposed.pt") != PROPOSED_SHA:
            raise RuntimeError("Proposed checkpoint hash changed")
        if TASK_PATH.exists() and REPORT_PATH.exists():
            prior = json.loads(REPORT_PATH.read_text())
            if prior.get("scale") == SCALE and prior.get("formula") == "proposed + 1 * (candidate100 - control100)":
                print(json.dumps({"skipped": True, "reason": "task vector already recorded"}), flush=True)
                return
        built = build_vector()
        torch.save({"trainable": built["weights"], "role": "task_vector", "scale": SCALE, "formula": "proposed + 1 * (candidate100 - control100)"}, TASK_PATH)
        device = torch.device("cuda:0")
        scored = geometry(device)
        control = json.loads((OUT / "control_eval_step100.json").read_text())
        gate = geometry_gate(scored, control)
        report = {
            "exploratory": True,
            "official_winner": False,
            "new_training": False,
            "scale": SCALE,
            "formula": "proposed + 1 * (candidate100 - control100)",
            "correspondence": {key: built[key] for key in ("keys", "early_blocks_match_dinov2", "late_blocks_match_proposed_file", "max_abs_candidate_minus_control", "scale")},
            "geometry_gate": gate,
            "preservation": scored["preservation"],
            "turning": scored["turning"],
            "d5_versus_frozen": scored["d5_versus_frozen"],
            "direction_versus_proposed": scored["base"]["direction"],
            "downstream": None,
        }
        write_json(REPORT_PATH, report)
        print(json.dumps({"geometry_passed": gate["passed"], "checks": gate["checks"]}), flush=True)
        if not gate["passed"]:
            report["reason"] = "geometry_failed"
            write_json(REPORT_PATH, report)
            return
        report["downstream"] = {"retrieval": retrieval(device), "multiview": multiview(device), "hmdb51": hmdb(device)}
        write_json(REPORT_PATH, report)
        print(json.dumps({"downstream": True}), flush=True)
    finally:
        if saved_progress is not None:
            progress_path.write_bytes(saved_progress)
        if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection or (README.stat().st_mtime, README.stat().st_size, sha256(README)) != readme:
            raise RuntimeError("selection.json or README.md changed")


if __name__ == "__main__":
    main()
