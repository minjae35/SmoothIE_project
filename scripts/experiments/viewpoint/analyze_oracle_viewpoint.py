"""Oracle viewpoint slot and a small viewpoint-information audit. No training.

The oracle pastes the true ABO angle into a periodic code and mixes it with
the frozen CLS. It is an upper bound on that architecture, not a learned model.
The audit reuses the 40 geometry families. Families after the equivariant
pilot's last index stay untouched.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_representation_geometry import choose_families, geometry, load_spin  # noqa: E402
from pilot_whole_partial import (  # noqa: E402
    ROI_AZIMUTHS,
    SELECTION,
    catalog_canvas,
    frame_path,
    load_records,
    retrieval,
)
from smoothie.data.abo import foreground_mask  # noqa: E402
from smoothie.engine.spatial_objective import family_mean_delta  # noqa: E402
from smoothie.models.frozen import FrozenEncoder  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "oracle_viewpoint"
SPATIAL = ROOT / "outputs" / "smoothie_analysis" / "spatial_readout" / "split_manifest.json"
SEED = 0
RIDGE = 1.0
ENERGIES = (0.10, 0.25, 0.50, 1.0)
HARMONICS = (1, 2)
PROBE_TRAIN = 20
RELATIVE_PAIRS = 24
LAYERS = (3, 7, 11)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def progress(stage: str, **extra) -> None:
    payload = {"stage": stage, **extra}
    write_json(OUT / "progress.json", payload)
    print(json.dumps(payload), flush=True)


def unit_rows(features: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.clip(norm, 1e-8, None)


def ideal_codes(azimuths: np.ndarray) -> np.ndarray:
    theta = np.asarray(azimuths, dtype=np.float64) * 5.0 * np.pi / 180.0
    columns = []
    for frequency in HARMONICS:
        columns.append(np.cos(frequency * theta))
        columns.append(np.sin(frequency * theta))
    return unit_rows(np.stack(columns, axis=1))


def combine(identity: np.ndarray, viewpoint: np.ndarray, energy: float) -> np.ndarray:
    mixed = np.concatenate(
        [np.sqrt(1.0 - energy) * identity, np.sqrt(energy) * viewpoint],
        axis=1,
    )
    return unit_rows(mixed)


def shuffle_codes(codes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    order = rng.permutation(len(codes))
    return codes[order]


def step_view_fraction(identity: np.ndarray, viewpoint: np.ndarray, azimuths: np.ndarray, energy: float) -> float:
    present = {int(azimuth): position for position, azimuth in enumerate(azimuths)}
    identity_energy, viewpoint_energy = [], []
    for azimuth, position in present.items():
        nxt = (azimuth + 1) % 72
        if nxt not in present:
            continue
        identity_step = np.sqrt(1.0 - energy) * (identity[present[nxt]] - identity[position])
        viewpoint_step = np.sqrt(energy) * (viewpoint[present[nxt]] - viewpoint[position])
        identity_energy.append(float(np.sum(identity_step ** 2)))
        viewpoint_energy.append(float(np.sum(viewpoint_step ** 2)))
    total = np.asarray(identity_energy) + np.asarray(viewpoint_energy)
    keep = total > 1e-12
    if not np.any(keep):
        return 1.0
    return float(np.mean(np.asarray(viewpoint_energy)[keep] / total[keep]))


def circular_mae(prediction: np.ndarray, theta: np.ndarray) -> float:
    predicted = np.arctan2(prediction[:, 0], prediction[:, 1])
    delta = np.arctan2(np.sin(theta - predicted), np.cos(theta - predicted))
    return float(np.degrees(np.abs(delta)).mean())


def fit_ridge(features: np.ndarray, target: np.ndarray) -> np.ndarray:
    gram = features.T @ features + RIDGE * np.eye(features.shape[1])
    return np.linalg.solve(gram, features.T @ target)


def angle_target(theta: np.ndarray) -> np.ndarray:
    return np.stack([np.sin(theta), np.cos(theta)], axis=1)


def paired(labels: list[str], left: np.ndarray, right: np.ndarray) -> dict:
    return family_mean_delta(left, right, labels, np.random.default_rng(SEED))


def summarize_geometry(rows: list[dict], vectors: dict[str, np.ndarray]) -> tuple[dict, list[dict]]:
    per_family = [geometry(row["azimuths"], vectors[row["family"]]) for row in rows]
    keys = ("d5", "turning_deg", "extrap_error", "extrap_gain", "cosine_90")
    means = {key: float(np.mean([item[key] for item in per_family])) for key in keys}
    return means, per_family


def foreground_patch_mean(patches: torch.Tensor, images: list[np.ndarray]) -> np.ndarray:
    means = []
    for vectors, image in zip(patches, images):
        mask = foreground_mask(np.asarray(image))
        keep = []
        for row in range(16):
            for col in range(16):
                tile = mask[row * 14 : (row + 1) * 14, col * 14 : (col + 1) * 14]
                if float(tile.mean()) >= 0.5:
                    keep.append(row * 16 + col)
        chosen = vectors[keep] if len(keep) >= 4 else vectors
        means.append(chosen.mean(dim=0).cpu().numpy())
    return np.stack(means)


def extract_batch(model, images: list[np.ndarray], device: torch.device) -> dict[str, np.ndarray]:
    batch = normalize_uint8(torch.stack([torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1) for image in images]), device)
    with torch.inference_mode():
        tokens = model.prepare_tokens_with_masks(batch)
        saved = {}
        for index, block in enumerate(model.blocks):
            tokens = block(tokens)
            if index in LAYERS:
                saved[f"cls_block_{index + 1}"] = tokens[:, 0].float().cpu().numpy()
        tokens = model.norm(tokens)
        if int(getattr(model, "num_register_tokens", 0)):
            raise RuntimeError("register tokens are not part of this audit")
        final_cls = tokens[:, 0].float()
        patches = tokens[:, 1:].float()
        if patches.shape[1:] != (256, 768):
            raise RuntimeError(f"unexpected patches {tuple(patches.shape)}")
    return {
        "final_cls": final_cls.cpu().numpy(),
        "patch_mean": patches.mean(dim=1).cpu().numpy(),
        "patch_foreground_mean": foreground_patch_mean(patches, images),
        **saved,
    }


def collect_spins(model, rows: list[dict], device: torch.device) -> tuple[list[dict], dict[str, dict[str, np.ndarray]]]:
    stored = {name: {} for name in ("final_cls", "patch_mean", "patch_foreground_mean", "cls_block_4", "cls_block_8", "cls_block_12")}
    prepared = []
    for index, row in enumerate(rows, start=1):
        azimuths, images = load_spin(row)
        parts = []
        for start in range(0, len(images), 32):
            parts.append(extract_batch(model, images[start : start + 32], device))
        merged = {name: np.concatenate([item[name] for item in parts]) for name in stored}
        for name, table in merged.items():
            stored[name][row["family"]] = unit_rows(table)
        prepared.append({**row, "azimuths": azimuths})
        if index in {1, 10, 20, 40}:
            progress("extract", index=index)
    return prepared, stored


def absolute_probe(rows: list[dict], vectors: dict[str, np.ndarray]) -> dict:
    def pack(subset):
        features, theta = [], []
        for row in subset:
            angles = np.asarray(row["azimuths"], dtype=np.float64) * 5.0 * np.pi / 180.0
            features.append(vectors[row["family"]])
            theta.append(angles)
        return np.concatenate(features), np.concatenate(theta)

    train, test = rows[:PROBE_TRAIN], rows[PROBE_TRAIN:]
    x_train, theta_train = pack(train)
    weight = fit_ridge(x_train, angle_target(theta_train))
    x_test, theta_test = pack(test)
    prediction = x_test @ weight
    per_family = []
    corrected = []
    start = 0
    for row in test:
        count = len(row["azimuths"])
        pred = prediction[start : start + count]
        theta = theta_test[start : start + count]
        start += count
        per_family.append(circular_mae(pred, theta))
        predicted = np.arctan2(pred[:, 0], pred[:, 1])
        error = np.arctan2(np.sin(theta - predicted), np.cos(theta - predicted))
        bias = np.arctan2(np.sin(error).mean(), np.cos(error).mean())
        shifted = np.stack([np.sin(predicted + bias), np.cos(predicted + bias)], axis=1)
        corrected.append(circular_mae(shifted, theta))
    return {
        "cross_family_mae_deg": float(np.mean(per_family)),
        "after_family_phase_mae_deg": float(np.mean(corrected)),
        "phase_correction_gain_deg": float(np.mean(per_family) - np.mean(corrected)),
    }


def within_family_probe(rows: list[dict], vectors: dict[str, np.ndarray]) -> dict:
    scores = []
    for row in rows[PROBE_TRAIN:]:
        order = np.argsort(np.asarray(row["azimuths"]))
        train_index = order[::2]
        test_index = order[1::2]
        features = vectors[row["family"]]
        theta = np.asarray(row["azimuths"], dtype=np.float64) * 5.0 * np.pi / 180.0
        weight = fit_ridge(features[train_index], angle_target(theta[train_index]))
        scores.append(circular_mae(features[test_index] @ weight, theta[test_index]))
    return {"within_family_mae_deg": float(np.mean(scores)), "families": len(scores)}


def relative_probe(rows: list[dict], vectors: dict[str, np.ndarray]) -> dict:
    rng = np.random.default_rng(SEED)

    def sample(subset):
        features, theta = [], []
        for row in subset:
            table = vectors[row["family"]]
            azimuths = np.asarray(row["azimuths"])
            if len(azimuths) < 2:
                continue
            for _draw in range(RELATIVE_PAIRS):
                left, right = rng.choice(len(azimuths), size=2, replace=False)
                delta = (((int(azimuths[right]) - int(azimuths[left]) + 36) % 72) - 36) * 5.0 * np.pi / 180.0
                features.append(np.concatenate([table[left], table[right]]))
                theta.append(delta)
        return np.stack(features), np.asarray(theta)

    x_train, theta_train = sample(rows[:PROBE_TRAIN])
    x_test, theta_test = sample(rows[PROBE_TRAIN:])
    weight = fit_ridge(x_train, angle_target(theta_train))
    return {"relative_mae_deg": circular_mae(x_test @ weight, theta_test), "test_pairs": int(len(theta_test))}


def symmetry(rows: list[dict], vectors: dict[str, np.ndarray]) -> dict:
    cos90, cos180 = [], []
    for row in rows:
        index = {azimuth: position for position, azimuth in enumerate(row["azimuths"])}
        table = vectors[row["family"]]
        right = [float(np.dot(table[index[azimuth]], table[index[(azimuth + 18) % 72]])) for azimuth in row["azimuths"] if (azimuth + 18) % 72 in index]
        opposite = [float(np.dot(table[index[azimuth]], table[index[(azimuth + 36) % 72]])) for azimuth in row["azimuths"] if (azimuth + 36) % 72 in index]
        if right:
            cos90.append(float(np.mean(right)))
        if opposite:
            cos180.append(float(np.mean(opposite)))
    return {
        "cosine_90": float(np.mean(cos90)),
        "cosine_180": float(np.mean(cos180)),
        "families_with_cosine_180_above_0.95": int(sum(value >= 0.95 for value in cos180)),
        "families": len(cos180),
    }


def same_angle_collision(rows: list[dict], vectors: dict[str, np.ndarray]) -> float:
    picked = []
    for row in rows:
        if 0 in row["azimuths"]:
            picked.append(vectors[row["family"]][row["azimuths"].index(0)])
    matrix = unit_rows(np.stack(picked))
    similarity = matrix @ matrix.T
    return float(np.mean(similarity[~np.eye(len(picked), dtype=bool)]))


def oracle_bundle(rows: list[dict], identity: dict[str, np.ndarray], energy: float, shuffled: bool) -> dict:
    rng = np.random.default_rng(SEED)
    vectors = {}
    fractions = []
    for row in rows:
        codes = ideal_codes(np.asarray(row["azimuths"]))
        if shuffled:
            codes = shuffle_codes(codes, rng)
        vectors[row["family"]] = combine(identity[row["family"]], codes, energy)
        fractions.append(step_view_fraction(identity[row["family"]], codes, np.asarray(row["azimuths"]), energy))
    means, per_family = summarize_geometry(rows, vectors)
    return {"means": means, "rows": per_family, "vectors": vectors, "view_step_fraction": float(np.mean(fractions))}


def family_retrieval(query, gallery, query_family, gallery_family, query_spin, gallery_spin) -> dict[str, dict[str, float]]:
    from collections import defaultdict

    ap, hit, _margin = retrieval(query, gallery, query_spin, gallery_spin, query_family, gallery_family)
    buckets = defaultdict(lambda: {"ap": [], "hit": []})
    for score, correct, family in zip(ap, hit, query_family):
        buckets[family]["ap"].append(float(score))
        buckets[family]["hit"].append(float(correct))
    return {family: {"map": float(np.mean(values["ap"])), "recall_at_1": float(np.mean(values["hit"]))} for family, values in buckets.items()}


def retrieval_summary(scores: dict[str, dict[str, float]], rows: list[dict]) -> dict:
    return {
        "map": float(np.mean([scores[row["family"]]["map"] for row in rows])),
        "recall_at_1": float(np.mean([scores[row["family"]]["recall_at_1"] for row in rows])),
    }


def main() -> None:
    if (OUT / "report.json").exists():
        raise RuntimeError("the oracle report already exists")
    OUT.mkdir(parents=True, exist_ok=True)
    selection = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    started = time.perf_counter()
    records = load_records()
    rows = choose_families(records)
    if len(rows) != 40:
        raise RuntimeError("the diagnostic sample is no longer the 40 geometry families")
    progress("extract")
    device = torch.device("cuda:0")
    encoder = FrozenEncoder("dinov2_vitb14", str(device))
    prepared, stored = collect_spins(encoder.model, rows, device)
    spatial = json.loads(SPATIAL.read_text())
    families = {row["family"] for row in prepared}
    spins = {row["spin_id"] for row in prepared}
    catalog = [
        row
        for row in spatial["train_rows"]
        if row["family"] in families and row["spin_id"] in spins and Path(row["path"]).exists()
    ]
    if len({row["family"] for row in catalog}) != 40:
        raise RuntimeError("an eval family has no catalog query")
    gallery_images, gallery_spins, gallery_families, gallery_azimuths = [], [], [], []
    for row in prepared:
        azimuths, images = load_spin(row)
        for azimuth, image in zip(azimuths, images):
            if azimuth in ROI_AZIMUTHS:
                continue
            gallery_images.append(image)
            gallery_spins.append(row["spin_id"])
            gallery_families.append(row["family"])
            gallery_azimuths.append(azimuth)
    queries = [catalog_canvas(row["path"]) for row in catalog]
    query_parts = []
    for start in range(0, len(queries), 32):
        query_parts.append(extract_batch(encoder.model, queries[start : start + 32], device)["final_cls"])
    gallery_parts = []
    for start in range(0, len(gallery_images), 32):
        gallery_parts.append(extract_batch(encoder.model, gallery_images[start : start + 32], device)["final_cls"])
    del encoder
    torch.cuda.empty_cache()
    query_cls = unit_rows(np.concatenate(query_parts))
    gallery_cls = unit_rows(np.concatenate(gallery_parts))
    progress("oracle")
    identity = stored["final_cls"]
    frozen_means, frozen_rows = summarize_geometry(prepared, identity)
    labels = [row["family"] for row in prepared]
    oracles = {}
    for energy in ENERGIES:
        for shuffled, tag in ((False, "aligned"), (True, "shuffled")):
            bundle = oracle_bundle(prepared, identity, energy, shuffled)
            key = f"energy_{energy:.2f}_{tag}"
            oracles[key] = {
                "view_energy": energy,
                "shuffled": shuffled,
                "means": bundle["means"],
                "view_step_fraction": bundle["view_step_fraction"],
                "same_azimuth_other_family_cosine": same_angle_collision(prepared, bundle["vectors"]),
                "turning_minus_frozen": paired(labels, np.asarray([item["turning_deg"] for item in frozen_rows]), np.asarray([item["turning_deg"] for item in bundle["rows"]])),
                "extrap_gain_minus_frozen": paired(labels, np.asarray([item["extrap_gain"] for item in frozen_rows]), np.asarray([item["extrap_gain"] for item in bundle["rows"]])),
                "vectors": bundle["vectors"],
            }
    query_spins = [row["spin_id"] for row in catalog]
    query_families = [row["family"] for row in catalog]
    frozen_retrieval = family_retrieval(query_cls, gallery_cls, query_families, gallery_families, query_spins, gallery_spins)
    retrievals = {"frozen": retrieval_summary(frozen_retrieval, prepared)}
    for key in ("energy_0.10_aligned", "energy_0.25_aligned", "energy_0.25_shuffled", "energy_0.50_aligned", "energy_1.00_aligned"):
        codes_by_slot = {}
        rng = np.random.default_rng(SEED)
        for row in prepared:
            codes = ideal_codes(np.asarray(row["azimuths"]))
            if oracles[key]["shuffled"]:
                codes = shuffle_codes(codes, rng)
            codes_by_slot[row["family"]] = {azimuth: vector for azimuth, vector in zip(row["azimuths"], codes)}
        gallery_view = np.stack([codes_by_slot[family][azimuth] for family, azimuth in zip(gallery_families, gallery_azimuths)])
        query_view = []
        for row in catalog:
            azimuth = int(row["best_frame_azimuth"])
            available = codes_by_slot[row["family"]]
            if azimuth not in available:
                azimuth = min(available, key=lambda item: min((item - azimuth) % 72, (azimuth - item) % 72))
            query_view.append(available[azimuth])
        energy = oracles[key]["view_energy"]
        retrievals[key] = retrieval_summary(
            family_retrieval(
                combine(query_cls, np.stack(query_view), energy),
                combine(gallery_cls, gallery_view, energy),
                query_families,
                gallery_families,
                query_spins,
                gallery_spins,
            ),
            prepared,
        )
    probes = {}
    for name, table in stored.items():
        probes[name] = {
            **absolute_probe(prepared, table),
            **within_family_probe(prepared, table),
            **relative_probe(prepared, table),
            **symmetry(prepared, table),
        }
    public_oracles = {}
    for key, payload in oracles.items():
        public_oracles[key] = {item: payload[item] for item in payload if item != "vectors"}
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection:
        raise RuntimeError("selection.json changed")
    report = {
        "learned_representation": False,
        "training": False,
        "official_eval": False,
        "test_or_davis": False,
        "selection_json_updated": False,
        "sample": "the existing 40 geometry families, seed-0 positions 256:296",
        "preserved_for_later": "eligible positions 416 onward were not read",
        "catalog_queries": len(catalog),
        "frozen": frozen_means,
        "oracles": public_oracles,
        "retrieval": retrievals,
        "probes": probes,
        "seconds": time.perf_counter() - started,
    }
    write_json(OUT / "report.json", report)
    progress("done", seconds=report["seconds"])


if __name__ == "__main__":
    main()
