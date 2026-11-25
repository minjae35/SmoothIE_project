"""Predictability and downstream readouts for the intermediate-preservation pair.

Encoders stay frozen. This does not retrain or replace the earlier downstream
results.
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

from cache_anchor_motion import PROPOSED_SHA, choose_families, family_rows, retrieval_by_object, sha256, write_json  # noqa: E402
from eval_instance_aware_retrieval import encode_bank, label_map, load_student, paired  # noqa: E402
from eval_predictability import comparison, identify, predict  # noqa: E402
from pilot_whole_partial import SELECTION, frame_path, official_crop  # noqa: E402
from train_instance_aware import DISTILL, FourBlockStudent, encode_chunks  # noqa: E402

OLD = ROOT / "outputs" / "smoothie_analysis" / "instance_aware"
OUT = ROOT / "outputs" / "smoothie_analysis" / "intermediate_preservation"
README = ROOT / "README.md"
CACHE = ROOT / "outputs" / "smoothie_analysis" / "vjepa_b" / "features.npz"


def encode_model(path: Path, images: np.ndarray, device, complete: bool) -> np.ndarray:
    model = load_student(path, device, complete)
    rows = []
    for start in range(0, len(images), 128):
        rows.append(encode_chunks(model, images[start : start + 128], device, False).float().cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.concatenate(rows, axis=0)


def predictability(device) -> dict:
    import eval_predictability as module

    rows = family_rows(choose_families()["internal_dev"])
    module.FAMILIES = [row["family"] for row in rows]
    stored = np.load(CACHE)
    lookup = {(str(spin), int(azimuth)): index for index, (spin, azimuth) in enumerate(zip(stored["spins"], stored["azimuths"]))}
    order = [(row["spin_id"], azimuth) for row in rows for azimuth in range(72)]
    indices = np.asarray([lookup[key] for key in order])
    banks = {
        "frozen": stored["frozen_cls"][indices].astype(np.float64).reshape(64, 72, 768),
        "proposed": stored["proposed_cls"][indices].astype(np.float64).reshape(64, 72, 768),
    }
    images = np.stack([official_crop(row["spin_id"], azimuth, row["square"]) for row in rows for azimuth in range(72)])
    banks["control"] = encode_model(OUT / "control_step100.pt", images, device, True).reshape(64, 72, 768)
    banks["candidate"] = encode_model(OUT / "candidate_step100.pt", images, device, True).reshape(64, 72, 768)
    detail = {name: predict(bank) for name, bank in banks.items()}
    identified = {name: {"extrapolation": identify(bank, detail[name]["hat"]), "copy": identify(bank, detail[name]["copy"])} for name, bank in banks.items()}
    metrics = {}
    for name in banks:
        metrics[name] = {
            "gain": module.family_mean(detail[name]["gain"]),
            "extrap_identification": module.family_mean(identified[name]["extrapolation"]),
            "copy_identification": module.family_mean(identified[name]["copy"]),
        }
    summary = {name: {key: float(np.mean(list(values.values()))) for key, values in table.items()} for name, table in metrics.items()}
    for name in banks:
        summary[name]["copy_error"] = float(detail[name]["copy_error"].mean())
        summary[name]["extrap_error"] = float(detail[name]["extrap_error"].mean())
    gain = {
        "candidate_minus_control": comparison(metrics["control"]["gain"], metrics["candidate"]["gain"]),
        "candidate_minus_proposed": comparison(metrics["proposed"]["gain"], metrics["candidate"]["gain"]),
    }
    identification = {
        "candidate_minus_control": comparison(metrics["control"]["extrap_identification"], metrics["candidate"]["extrap_identification"]),
        "candidate_minus_proposed": comparison(metrics["proposed"]["extrap_identification"], metrics["candidate"]["extrap_identification"]),
    }
    return {"summary": summary, "gain_contrasts": gain, "identification_contrasts": identification}


def retrieval(device) -> dict:
    from analyze_core50_trajectory import load_frame
    from eval_instance_aware_retrieval import FROZEN_CORE
    from readout_data import list_sequences
    from smoothie.data.core50 import DEV_CATEGORIES, DEV_GALLERY_SESSION, DEV_QUERY_SESSIONS, assert_development, development_protocol

    assert_development(development_protocol())
    sequences = list_sequences()
    rows, images = [], []
    for sequence in sequences:
        for path in sequence["paths"]:
            rows.append({"frame": f"s{sequence['session']}/{sequence['object_id']}/{path.stem}", "object_id": sequence["object_id"], "session": int(sequence["session"]), "category": int(sequence["category"])})
            images.append(load_frame(path))
    with np.load(FROZEN_CORE, allow_pickle=True) as payload:
        frozen_sequences = [np.array(payload["features"][index], dtype=np.float32, copy=True) for index in range(len(sequences))]
    banks = {"frozen": {}}
    for sequence, bank in zip(sequences, frozen_sequences):
        for path, vector in zip(sequence["paths"], bank):
            banks["frozen"][f"s{sequence['session']}/{sequence['object_id']}/{path.stem}"] = vector
    stacked = np.stack(images)
    for name, path, complete in (
        ("proposed", DISTILL / "proposed.pt", False),
        ("control", OUT / "control_step100.pt", True),
        ("candidate", OUT / "candidate_step100.pt", True),
    ):
        encoded = encode_model(path, stacked, device, complete)
        banks[name] = {row["frame"]: vector for row, vector in zip(rows, encoded)}
    scores = {name: retrieval_by_object(bank, rows) for name, bank in banks.items()}
    keys = sorted(scores["candidate"])
    draw = np.random.default_rng(0).integers(0, len(keys), size=(10000, len(keys)))
    contrasts = {}
    for metric in ("mAP", "recall_at_1"):
        contrasts[metric] = {
            "candidate_minus_control": paired({key: scores["control"][key][metric] for key in keys}, {key: scores["candidate"][key][metric] for key in keys}, draw),
            "candidate_minus_proposed": paired({key: scores["proposed"][key][metric] for key in keys}, {key: scores["candidate"][key][metric] for key in keys}, draw),
            "candidate_minus_frozen": paired({key: scores["frozen"][key][metric] for key in keys}, {key: scores["candidate"][key][metric] for key in keys}, draw),
        }
    means = {name: {metric: float(np.mean([row[metric] for row in table.values()])) for metric in ("mAP", "recall_at_1")} for name, table in scores.items()}
    noninferior = contrasts["mAP"]["candidate_minus_proposed"]["lower95_one_sided"] > -0.002 and contrasts["recall_at_1"]["candidate_minus_proposed"]["lower95_one_sided"] > -0.005
    frozen_screen = means["candidate"]["mAP"] >= means["frozen"]["mAP"] - 0.03 and means["candidate"]["recall_at_1"] >= means["frozen"]["recall_at_1"] - 0.03
    return {"means": means, "contrasts": contrasts, "map_label": label_map(contrasts["mAP"]["candidate_minus_control"], contrasts["mAP"]["candidate_minus_proposed"]), "noninferior_versus_proposed": bool(noninferior), "frozen_screen": bool(frozen_screen), "objects": len(keys)}


def multiview(device) -> dict:
    from eval_instance_aware_multiview import balanced, interval, one_sided_p, product_types, unit_mean
    from smoothie.data.abo import ROI_AZIMUTHS
    from train_instance_aware import build_pool

    saved = json.loads((OLD / "multiview_exploratory.json").read_text())
    locked = json.loads((OLD / "multiview_lock.json").read_text())["eval"]
    pool = build_pool()
    types = product_types()
    catalog = json.loads((ROOT / "outputs/smoothie_train/pair_catalog.json").read_text())
    spatial = json.loads((ROOT / "outputs/smoothie_analysis/spatial_readout/split_manifest.json").read_text())
    square_of = {row["spin_id"]: row["square"] for row in catalog["spins"]}
    fit = set(pool["families"])
    spins_of = defaultdict(list)
    for row in catalog["spins"]:
        family = spatial["spin_family"].get(row["spin_id"])
        if family in fit:
            spins_of[family].append(row)
    fit_types, squares, fit_views = defaultdict(list), {}, defaultdict(list)
    for family, members in spins_of.items():
        found = sorted({types.get(row["spin_id"]) for row in members if types.get(row["spin_id"])})
        if len(found) != 1:
            continue
        fit_types[found[0]].append(family)
        for row in members:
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
            needed[(row["spin_id"], azimuth)] = square_of[row["spin_id"]]
    if len(needed) != 68850:
        raise RuntimeError(f"multiview views changed: {len(needed)}")

    def load_one(key):
        spin_id, azimuth = key
        return key, official_crop(spin_id, azimuth, needed[key])

    images = {}
    with ThreadPoolExecutor(max_workers=16) as pool_workers:
        for key, image in pool_workers.map(load_one, list(needed)):
            images[key] = image
    keys = list(images)
    stacked = np.stack([images[key] for key in keys])
    del images
    flags = {}
    labels = [row["product_type"] for row in locked]
    for name, path in (("control", OUT / "control_step100.pt"), ("candidate", OUT / "candidate_step100.pt")):
        encoded_rows = encode_model(path, stacked, device, True)
        encoded = dict(zip(keys, encoded_rows))
        family_vectors = {}
        for family, pairs in fit_views.items():
            rows = [encoded[(spin_id, azimuth)] for spin_id, azimuth in pairs if (spin_id, azimuth) in encoded]
            if rows:
                family_vectors[family] = unit_mean(rows)
        prototypes = [unit_mean([family_vectors[family] for family in fit_types[category] if family in family_vectors]) for category in categories]
        matrix = np.stack(prototypes)
        chosen = []
        for row in locked:
            views = np.stack([encoded[(row["spin_id"], azimuth)] for azimuth in row["views"]])
            chosen.append(categories[int(np.argmax((views @ matrix.T).mean(axis=0)))])
        flags[name] = np.asarray([choice == label for choice, label in zip(chosen, labels)], dtype=np.float64)
        del encoded
        torch.cuda.empty_cache()
    del stacked
    for name in ("frozen", "proposed"):
        flags[name] = np.asarray([pred == label for pred, label in zip(saved["predictions"][name], labels)], dtype=np.float64)
    grouped = {name: defaultdict(list) for name in flags}
    for index, label in enumerate(labels):
        for name, values in flags.items():
            grouped[name][label].append(values[index])
    grouped = {name: {key: np.asarray(value, dtype=np.float64) for key, value in rows.items()} for name, rows in grouped.items()}
    active = sorted(grouped["candidate"])
    generator = np.random.default_rng(0)
    draw = {category: generator.integers(0, len(grouped["candidate"][category]), size=(10000, len(grouped["candidate"][category]))) for category in active}
    curves = {name: balanced(grouped[name], draw) for name in grouped}
    point = {name: float(np.mean([np.mean(grouped[name][category]) for category in active])) for name in grouped}
    contrasts = {}
    p_values = {}
    for reference in ("control", "proposed", "frozen"):
        contrasts[f"candidate_minus_{reference}"] = interval(curves["candidate"] - curves[reference], point["candidate"] - point[reference])
    for reference in ("control", "proposed"):
        p_values[f"candidate_minus_{reference}"] = {"margin_0": one_sided_p(curves["candidate"] - curves[reference], contrasts[f"candidate_minus_{reference}"]["point"], 0.0), "margin_0.01": one_sided_p(curves["candidate"] - curves[reference], contrasts[f"candidate_minus_{reference}"]["point"], 0.01)}
    return {"category_balanced": point, "contrasts": contrasts, "p_values": p_values}


def hmdb(device) -> dict:
    from sklearn.linear_model import LogisticRegression

    from eval_instance_aware_hmdb51 import group_curves, interval
    from eval_task_vector import load_hmdb_rows

    lock = json.loads((OLD / "hmdb51_lock.json").read_text())
    order = load_hmdb_rows(lock)
    from eval_instance_aware_hmdb51 import grab

    decoded = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for path_text, frames, _length in pool.map(grab, [row["path"] for row in order], chunksize=8):
            decoded[path_text] = frames
    images = {}
    for row_index, row in enumerate(order):
        frames = decoded[row["path"]]
        if frames is None:
            raise RuntimeError(f"locked clip unreadable: {row['filename']}")
        for frame_index, frame in enumerate(frames):
            images[(row_index, frame_index)] = frame
    del decoded
    keys = list(images)
    stacked = np.stack([images[key] for key in keys])
    del images
    index = {key: position for position, key in enumerate(keys)}
    n_fit = len(lock["fit"])
    labels = np.asarray([row["class"] for row in order])
    scores, flag_bank = {}, {}
    sources = (
        ("frozen", None, False),
        ("proposed", DISTILL / "proposed.pt", False),
        ("control", OUT / "control_step100.pt", True),
        ("candidate", OUT / "candidate_step100.pt", True),
    )
    for name, path, complete in sources:
        if path is None:
            model = FourBlockStudent().to(device).eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            rows = []
            for start in range(0, len(stacked), 128):
                rows.append(encode_chunks(model, stacked[start : start + 128], device, False).float().cpu().numpy())
            encoded_rows = np.concatenate(rows)
            del model
        else:
            encoded_rows = encode_model(path, stacked, device, complete)
        encoded = {key: encoded_rows[index[key]] for key in keys}
        features = []
        for row_index in range(len(order)):
            bank = np.stack([encoded[(row_index, frame_index)] for frame_index in range(8)])
            features.append(np.concatenate([bank[:4].mean(axis=0), bank[4:].mean(axis=0)]))
        matrix = np.stack(features)
        classifier = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-4, fit_intercept=True, class_weight=None, random_state=0)
        classifier.fit(matrix[:n_fit], labels[:n_fit])
        predicted = classifier.predict(matrix[n_fit:])
        flags = (predicted == labels[n_fit:]).astype(np.float64)
        flag_bank[name] = flags
        buckets = defaultdict(list)
        for flag, row in zip(flags, order[n_fit:]):
            buckets[row["class"]].append(float(flag))
        scores[name] = float(np.mean([np.mean(buckets[key]) for key in sorted(buckets)]))
        del encoded
        torch.cuda.empty_cache()
    eval_rows = order[n_fit:]
    grouped = defaultdict(lambda: defaultdict(list))
    for index_row, row in enumerate(eval_rows):
        grouped[row["class"]][row["source"]].append(index_row)
    groups = {class_name: [np.asarray(grouped[class_name][source], dtype=np.int64) for source in sorted(grouped[class_name])] for class_name in sorted(grouped)}
    generator = np.random.default_rng(0)
    draws = {class_name: generator.integers(0, len(groups[class_name]), size=(10000, len(groups[class_name]))) for class_name in groups}
    curves = {name: group_curves(flag_bank[name], eval_rows, draws, groups)[0] for name in flag_bank}
    contrasts = {f"candidate_minus_{reference}": interval(curves["candidate"] - curves[reference], scores["candidate"] - scores[reference]) for reference in ("control", "proposed", "frozen")}
    return {"category_balanced": scores, "contrasts": contrasts}


def main() -> None:
    progress_path = OLD / "progress.json"
    saved_progress = progress_path.read_bytes()
    selection = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    readme = (README.stat().st_mtime, README.stat().st_size, sha256(README))
    try:
        _run(selection, readme)
    finally:
        progress_path.write_bytes(saved_progress)


def _run(selection, readme) -> None:
    if sha256(DISTILL / "proposed.pt") != PROPOSED_SHA:
        raise RuntimeError("Proposed checkpoint hash changed")
    report = json.loads((OUT / "report.json").read_text())
    if report.get("downstream"):
        print(json.dumps({"skipped": True}), flush=True)
        return
    device = torch.device("cuda:0")
    if "predictability" not in report:
        report["predictability"] = predictability(device)
        write_json(OUT / "report.json", report)
        print(json.dumps({"predictability": report["predictability"]["summary"]}), flush=True)
    if "retrieval" not in report:
        report["retrieval"] = retrieval(device)
        write_json(OUT / "report.json", report)
        print(json.dumps({"retrieval": report["retrieval"]["means"], "label": report["retrieval"]["map_label"]}), flush=True)
    report["multiview"] = multiview(device)
    write_json(OUT / "report.json", report)
    print(json.dumps({"multiview": report["multiview"]["category_balanced"]}), flush=True)
    report["hmdb51"] = hmdb(device)
    print(json.dumps({"hmdb51": report["hmdb51"]["category_balanced"]}), flush=True)
    report["downstream"] = {"retrieval": True, "multiview": True, "hmdb51": True}
    report["replaces_previous_downstream"] = False
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection or (README.stat().st_mtime, README.stat().st_size, sha256(README)) != readme:
        raise RuntimeError("README.md or selection.json changed")
    write_json(OUT / "report.json", report)


if __name__ == "__main__":
    main()
