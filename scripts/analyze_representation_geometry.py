"""Trajectory geometry of existing representations. No training and no official eval.

The 40 families are the seed-0 block immediately after the 192 fit families.
They were not used to train the distillation students. Turning angle is the
angle between successive feature steps, so a smaller D(5°) does not by itself
make it smaller.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pilot_smooth_distill import BlockStudent  # noqa: E402
from pilot_whole_partial import (  # noqa: E402
    OLD,
    SELECTION,
    SPATIAL,
    encode_numpy,
    frame_path,
    load_records,
    official_crop,
    uniform_average,
)
from smoothie.engine.spatial_objective import family_mean_delta  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "representation_geometry"
DISTILL = ROOT / "outputs" / "smoothie_analysis" / "smooth_distill"
WHOLE = ROOT / "outputs" / "smoothie_analysis" / "whole_partial" / "manifest.json"
N = 40
PROBE_TRAIN = 20
RIDGE = 1.0
SEED = 0


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def progress(stage: str, **extra) -> None:
    payload = {"stage": stage, **extra}
    write_json(OUT / "progress.json", payload)
    print(json.dumps(payload), flush=True)


def choose_families(records: dict) -> list[dict]:
    spatial = json.loads(SPATIAL.read_text())
    old = json.loads(OLD.read_text())
    eligible = sorted({row["family"] for row in spatial["train_rows"]} - set(old["holdout_families"]) - {row["family"] for row in spatial["hold_rows"]})
    if len(eligible) != 1171:
        raise RuntimeError(f"expected 1171 eligible families, found {len(eligible)}")
    order = [eligible[int(index)] for index in np.random.default_rng(SEED).permutation(len(eligible))]
    manifest = json.loads(WHOLE.read_text())
    trained = set(manifest["families"])
    used_holdout = set(manifest["internal_holdout_families"])
    chosen = order[256 : 256 + N]
    if set(chosen) & trained or set(chosen) & used_holdout or set(chosen) & set(order[:256]):
        raise RuntimeError("the geometry sample overlaps training or the reserved holdout")
    spins_for: dict[str, list[str]] = {}
    for spin_id, family in spatial["spin_family"].items():
        spins_for.setdefault(family, []).append(spin_id)
    rows = []
    for family in chosen:
        spins = [spin_id for spin_id in sorted(spins_for.get(family, [])) if spin_id in records and frame_path(spin_id, 0).exists()]
        if not spins:
            raise RuntimeError(f"{family} has no recorded spin")
        spin_id = spins[0]
        rows.append({"family": family, "spin_id": spin_id, "square": records[spin_id]["square"]})
    return rows


def load_spin(row: dict) -> tuple[list[int], list[np.ndarray]]:
    azimuths, images = [], []
    for azimuth in range(72):
        if frame_path(row["spin_id"], azimuth).exists():
            azimuths.append(azimuth)
            images.append(official_crop(row["spin_id"], azimuth, row["square"]))
    if len(images) < 8:
        raise RuntimeError(f"{row['spin_id']} does not have a usable spin")
    return azimuths, images


def encode_all(model, device: torch.device, images: list[np.ndarray], five: bool) -> np.ndarray:
    def encode(batch):
        with torch.inference_mode():
            return model.encode_cls(normalize_uint8(batch, device))

    model.eval()
    with torch.inference_mode():
        if five:
            return np.concatenate([uniform_average(encode, images[start : start + 32]) for start in range(0, len(images), 32)])
        return encode_numpy(encode, images)


def segments(azimuths: list[int]) -> list[list[int]]:
    present = set(azimuths)
    ordered = sorted(present)
    groups = []
    current = [ordered[0]]
    for azimuth in ordered[1:]:
        if azimuth == current[-1] + 1:
            current.append(azimuth)
        else:
            groups.append(current)
            current = [azimuth]
    groups.append(current)
    if 0 in present and 71 in present and len(groups) > 1 and groups[0][0] == 0 and groups[-1][-1] == 71:
        groups = [groups[-1] + groups[0]] + groups[1:-1]
    return [group for group in groups if len(group) >= 4]


def geometry(azimuths: list[int], vectors: np.ndarray) -> dict:
    index = {azimuth: position for position, azimuth in enumerate(azimuths)}
    steps, turns, extrap, persist = [], [], [], []
    planarity = []
    ninety = []
    for group in segments(azimuths):
        z = np.stack([vectors[index[azimuth]] for azimuth in group])
        z = z / np.linalg.norm(z, axis=1, keepdims=True)
        step = z[1:] - z[:-1]
        norm = np.linalg.norm(step, axis=1)
        steps.extend((1.0 - np.sum(z[1:] * z[:-1], axis=1)).tolist())
        for position in range(len(step) - 1):
            if norm[position] < 1e-6 or norm[position + 1] < 1e-6:
                continue
            cosine = float(np.dot(step[position], step[position + 1]) / (norm[position] * norm[position + 1]))
            turns.append(float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))))
        if len(z) >= 3:
            hat = 2.0 * z[1:-1] - z[:-2]
            hat = hat / np.linalg.norm(hat, axis=1, keepdims=True)
            extrap.extend((1.0 - np.sum(hat * z[2:], axis=1)).tolist())
            persist.extend((1.0 - np.sum(z[1:-1] * z[2:], axis=1)).tolist())
        centered = z - z.mean(axis=0)
        singular = np.linalg.svd(centered, compute_uv=False)
        planarity.append(float((singular[0] ** 2 + singular[1] ** 2) / np.sum(singular ** 2)))
    for azimuth in azimuths:
        other = (azimuth + 18) % 72
        if other in index:
            ninety.append(float(np.dot(vectors[index[azimuth]], vectors[index[other]])))
    step_array = np.asarray(steps, dtype=np.float64)
    turn_array = np.asarray(turns, dtype=np.float64)
    extrap_array = np.asarray(extrap, dtype=np.float64)
    persist_array = np.asarray(persist, dtype=np.float64)
    return {
        "d5": float(step_array.mean()),
        "turning_deg": float(turn_array.mean()),
        "turning_std": float(turn_array.std()),
        "speed_cv": float(step_array.std() / step_array.mean()),
        "extrap_error": float(extrap_array.mean()),
        "persist_error": float(persist_array.mean()),
        "extrap_gain": float(persist_array.mean() - extrap_array.mean()),
        "planarity": float(np.mean(planarity)),
        "cosine_90": float(np.mean(ninety)),
        "n_steps": int(step_array.size),
        "n_turns": int(turn_array.size),
    }


def reference_cosine(rows: list[dict], encoded: dict[str, np.ndarray]) -> dict[str, float]:
    refs = []
    for row, vectors in zip(rows, encoded["frozen"]):
        position = row["azimuths"].index(0) if 0 in row["azimuths"] else 0
        refs.append(vectors[position])
    matrix = np.stack(refs)
    matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    similarity = matrix @ matrix.T
    return {row["family"]: float(np.mean([similarity[index, other] for other in range(len(rows)) if other != index])) for index, row in enumerate(rows)}


def ridge_probe(rows: list[dict], vectors_by_family: dict[str, np.ndarray], shuffled: bool) -> dict:
    rng = np.random.default_rng(SEED)
    def pack(subset, shuffle: bool):
        features, targets, angles = [], [], []
        for row in subset:
            theta = np.asarray(row["azimuths"], dtype=np.float64) * 5.0 * np.pi / 180.0
            if shuffle:
                theta = rng.permutation(theta)
            features.append(vectors_by_family[row["family"]])
            targets.append(np.stack([np.sin(theta), np.cos(theta)], axis=1))
            angles.append(theta)
        return np.concatenate(features), np.concatenate(targets), np.concatenate(angles)

    train, test = rows[:PROBE_TRAIN], rows[PROBE_TRAIN:]
    x_train, y_train, _angles = pack(train, shuffled)
    x_test, _y_test, angles = pack(test, False)
    gram = x_train.T @ x_train + RIDGE * np.eye(x_train.shape[1])
    weight = np.linalg.solve(gram, x_train.T @ y_train)
    prediction = x_test @ weight
    predicted = np.arctan2(prediction[:, 0], prediction[:, 1])
    delta = np.arctan2(np.sin(angles - predicted), np.cos(angles - predicted))
    per_family = []
    start = 0
    for row in test:
        count = len(row["azimuths"])
        per_family.append(float(np.degrees(np.abs(delta[start : start + count])).mean()))
        start += count
    return {"mae_deg": float(np.mean(per_family)), "families": per_family}


def compare(rows: list[dict], left: str, right: str, key: str) -> dict:
    labels = [row["family"] for row in rows]
    return family_mean_delta(
        np.asarray([row["geometry"][left][key] for row in rows], dtype=np.float64),
        np.asarray([row["geometry"][right][key] for row in rows], dtype=np.float64),
        labels,
        np.random.default_rng(SEED),
    )


def main() -> None:
    if (OUT / "report.json").exists():
        raise RuntimeError("the geometry report already exists")
    OUT.mkdir(parents=True, exist_ok=True)
    selection = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    records = load_records()
    families = choose_families(records)
    progress("load", families=len(families))
    device = torch.device("cuda:0")
    model = BlockStudent().to(device).eval()
    started = time.perf_counter()
    cached = []
    for index, row in enumerate(families, start=1):
        azimuths, images = load_spin(row)
        pixels = np.stack([image.reshape(-1).astype(np.float32) for image in images])
        pixels /= np.linalg.norm(pixels, axis=1, keepdims=True)
        frozen = encode_all(model, device, images, False)
        frozen5 = encode_all(model, device, images, True)
        cached.append({**row, "azimuths": azimuths, "pixels": pixels, "frozen": frozen, "frozen_5view": frozen5})
        if index in {1, 10, 20, 40}:
            progress("encode_frozen", index=index)
    for name in ("proposed", "control"):
        state = torch.load(DISTILL / f"{name}.pt", map_location="cpu", weights_only=True)
        model.load_trainable(state["trainable"])
        model.eval()
        for index, row in enumerate(cached, start=1):
            _azimuths, images = load_spin(row)
            row[name] = encode_all(model, device, images, False)
            if index == 40:
                progress("encode", model=name)
    del model
    torch.cuda.empty_cache()
    methods = ("pixels", "frozen", "frozen_5view", "proposed", "control")
    other = reference_cosine(cached, {"frozen": [row["frozen"] for row in cached]})
    summaries = []
    for row in cached:
        geometry_by_method = {"pixels": geometry(row["azimuths"], row["pixels"])}
        for name in methods[1:]:
            geometry_by_method[name] = geometry(row["azimuths"], row[name])
            geometry_by_method[name]["other_family_cosine"] = other[row["family"]] if name == "frozen" else None
        summaries.append({"family": row["family"], "spin_id": row["spin_id"], "frames": len(row["azimuths"]), "geometry": geometry_by_method})
    for name in ("frozen_5view", "proposed", "control"):
        refs = []
        for row in cached:
            position = row["azimuths"].index(0) if 0 in row["azimuths"] else 0
            refs.append(row[name][position])
        matrix = np.stack(refs)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        similarity = matrix @ matrix.T
        for index, row in enumerate(summaries):
            row["geometry"][name]["other_family_cosine"] = float(np.mean([similarity[index, other_index] for other_index in range(len(summaries)) if other_index != index]))
    probes = {}
    for name in methods[1:]:
        vectors = {row["family"]: row[name] for row in cached}
        probes[name] = {"real": ridge_probe(cached, vectors, False), "shuffled_azimuth": ridge_probe(cached, vectors, True)}
    keys = ("d5", "turning_deg", "turning_std", "speed_cv", "extrap_error", "extrap_gain", "planarity", "cosine_90")
    contrasts = {
        f"{right}_minus_{left}": {key: compare(summaries, left, right, key) for key in keys}
        for left, right in (("frozen", "frozen_5view"), ("frozen", "proposed"), ("frozen", "control"), ("control", "proposed"), ("pixels", "frozen"))
    }
    family_public = []
    for row in summaries:
        item = {"family": row["family"], "spin_id": row["spin_id"], "frames": row["frames"]}
        for name in methods:
            item[name] = {key: row["geometry"][name][key] for key in ("d5", "turning_deg", "turning_std", "speed_cv", "extrap_gain", "planarity", "cosine_90", "other_family_cosine") if key in row["geometry"][name] and row["geometry"][name][key] is not None}
        family_public.append(item)
    report = {
        "training": False,
        "official_eval": False,
        "test_or_davis": False,
        "sample": "seed-0 eligible positions 256 through 295, after the 64-family holdout and the 192 fit families",
        "reuse": [
            "These 40 families were inside the 915-family constrained-audit pool, but they were not used to train or select the distillation students.",
            "The distillation Go decision used the reserved 64-family holdout. That holdout is not this sample.",
            "Object-identity numbers cited in the written report come from that earlier holdout and the one existing CORe50 development run. This script does not rescore them.",
        ],
        "families": N,
        "probe_train_families": PROBE_TRAIN,
        "probe_test_families": N - PROBE_TRAIN,
        "ridge_alpha": RIDGE,
        "seconds": time.perf_counter() - started,
        "means": {name: {key: float(np.mean([row["geometry"][name][key] for row in summaries])) for key in keys} for name in methods},
        "contrasts": contrasts,
        "viewpoint_probe_mae_deg": {name: {"real": probes[name]["real"]["mae_deg"], "shuffled_azimuth": probes[name]["shuffled_azimuth"]["mae_deg"]} for name in methods[1:]},
        "family_results": family_public,
        "selection_json_updated": False,
    }
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection:
        raise RuntimeError("selection.json changed")
    write_json(OUT / "report.json", report)
    progress("done", d5=report["means"]["frozen"]["d5"], turning=report["means"]["frozen"]["turning_deg"])


if __name__ == "__main__":
    main()
