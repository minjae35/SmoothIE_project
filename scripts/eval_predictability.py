"""Exploratory next-view prediction on the saved internal-dev CLS cache.

Frozen and Proposed features are the cached unit CLS. Control and Candidate
are encoded from the same crops with frozen weights. The predictor sees only
the two preceding 5-degree features. This does not replace downstream scores.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import PROPOSED_SHA, choose_families, family_rows, paired_interval, sha256, write_json  # noqa: E402
from eval_instance_aware_retrieval import load_student  # noqa: E402
from pilot_whole_partial import SELECTION, official_crop  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402
from train_instance_aware import DISTILL, OUT, FourBlockStudent, forward_cls  # noqa: E402

CACHE = ROOT / "outputs" / "smoothie_analysis" / "vjepa_b" / "features.npz"
README = ROOT / "README.md"
REPORT = OUT / "predictability_exploratory.json"


def encode_fp32(model, images: np.ndarray, device: torch.device) -> np.ndarray:
    rows = []
    with torch.inference_mode():
        for start in range(0, len(images), 64):
            batch = torch.from_numpy(np.ascontiguousarray(images[start : start + 64])).permute(0, 3, 1, 2)
            rows.append(forward_cls(model, normalize_uint8(batch, device)).float().cpu().numpy())
    return np.concatenate(rows, axis=0)


def stack_cache(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    stored = np.load(CACHE)
    lookup = {(str(spin), int(azimuth)): index for index, (spin, azimuth) in enumerate(zip(stored["spins"], stored["azimuths"]))}
    order = [(row["spin_id"], azimuth) for row in rows for azimuth in range(72)]
    missing = [key for key in order if key not in lookup]
    if missing or len(set(lookup)) != 64 * 72:
        raise RuntimeError("the internal-dev cache does not contain the saved 64 spins")
    indices = np.asarray([lookup[key] for key in order], dtype=np.int64)
    frozen = stored["frozen_cls"][indices].astype(np.float64).reshape(64, 72, 768)
    proposed = stored["proposed_cls"][indices].astype(np.float64).reshape(64, 72, 768)
    return frozen, proposed, [row["family"] for row in rows]


def predict(bank: np.ndarray) -> dict[str, np.ndarray]:
    past = bank[:, :-2]
    current = bank[:, 1:-1]
    future = bank[:, 2:]
    raw = 2.0 * current - past
    norm = np.linalg.norm(raw, axis=-1)
    if float(norm.min()) < 1e-8:
        raise RuntimeError("an extrapolation has no direction")
    hat = raw / norm[..., None]
    copy_error = 1.0 - np.sum(current * future, axis=-1)
    extrap_error = 1.0 - np.sum(hat * future, axis=-1)
    return {"copy_error": copy_error, "extrap_error": extrap_error, "gain": copy_error - extrap_error, "hat": hat, "copy": current}


def identify(bank: np.ndarray, query: np.ndarray) -> np.ndarray:
    flat = bank.reshape(64 * 72, 768)
    scores = query.reshape(64 * 70, 768) @ flat.T
    families = np.repeat(np.arange(64), 70)
    targets = np.tile(np.arange(2, 72), 64)
    scores[np.arange(scores.shape[0]), families * 72 + targets - 2] = -np.inf
    scores[np.arange(scores.shape[0]), families * 72 + targets - 1] = -np.inf
    choice = np.argmax(scores, axis=1)
    return (choice == families * 72 + targets).reshape(64, 70)


def family_mean(values: np.ndarray) -> dict[str, float]:
    means = values.mean(axis=1)
    return {family: float(mean) for family, mean in zip(FAMILIES, means)}


def comparison(reference: dict[str, float], candidate: dict[str, float]) -> dict:
    interval = paired_interval(reference, candidate)
    interval["improved"] = bool(interval["ci95"][0] > 0)
    return interval


FAMILIES: list[str] = []


def main() -> None:
    global FAMILIES
    selection = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    readme = (README.stat().st_mtime, README.stat().st_size, sha256(README))
    if REPORT.exists():
        prior = json.loads(REPORT.read_text())
        if prior.get("protocol") == "next_5deg_from_two_previous_cls" and "identification_gain_contrasts" in prior:
            print(json.dumps({"skipped": True}), flush=True)
            return
    if sha256(DISTILL / "proposed.pt") != PROPOSED_SHA:
        raise RuntimeError("Proposed checkpoint hash changed")
    rows = family_rows(choose_families()["internal_dev"])
    if len(rows) != 64 or len({row["spin_id"] for row in rows}) != 64:
        raise RuntimeError("internal-dev is not one spin for each of 64 families")
    FAMILIES = [row["family"] for row in rows]
    frozen, proposed, FAMILIES = stack_cache(rows)
    images = np.stack([official_crop(row["spin_id"], azimuth, row["square"]) for row in rows for azimuth in range(72)])
    device = torch.device("cuda:0")
    control = encode_fp32(load_student(OUT / "control_step100.pt", device, True), images, device).reshape(64, 72, 768)
    candidate = encode_fp32(load_student(OUT / "candidate_step100.pt", device, True), images, device).reshape(64, 72, 768)
    banks = {"frozen": frozen, "proposed": proposed, "control": control, "candidate": candidate}
    detail = {name: predict(bank) for name, bank in banks.items()}
    identified = {name: {"extrapolation": identify(bank, detail[name]["hat"]), "copy": identify(bank, detail[name]["copy"])} for name, bank in banks.items()}
    metrics = {}
    for name in banks:
        metrics[name] = {
            "copy_error": family_mean(detail[name]["copy_error"]),
            "extrap_error": family_mean(detail[name]["extrap_error"]),
            "gain": family_mean(detail[name]["gain"]),
            "copy_identification": family_mean(identified[name]["copy"]),
            "extrap_identification": family_mean(identified[name]["extrapolation"]),
        }
    summary = {
        name: {key: float(np.mean(list(values.values()))) for key, values in table.items()}
        for name, table in metrics.items()
    }
    gain_contrasts = {
        "candidate_minus_control": comparison(metrics["control"]["gain"], metrics["candidate"]["gain"]),
        "candidate_minus_proposed": comparison(metrics["proposed"]["gain"], metrics["candidate"]["gain"]),
        "candidate_minus_frozen": comparison(metrics["frozen"]["gain"], metrics["candidate"]["gain"]),
    }
    identification_contrasts = {
        "candidate_minus_control": comparison(metrics["control"]["extrap_identification"], metrics["candidate"]["extrap_identification"]),
        "candidate_minus_proposed": comparison(metrics["proposed"]["extrap_identification"], metrics["candidate"]["extrap_identification"]),
        "candidate_minus_frozen": comparison(metrics["frozen"]["extrap_identification"], metrics["candidate"]["extrap_identification"]),
    }
    identification_gain = {
        name: {family: metrics[name]["extrap_identification"][family] - metrics[name]["copy_identification"][family] for family in FAMILIES}
        for name in banks
    }
    identification_gain_contrasts = {
        "candidate_minus_control": comparison(identification_gain["control"], identification_gain["candidate"]),
        "candidate_minus_proposed": comparison(identification_gain["proposed"], identification_gain["candidate"]),
        "candidate_minus_frozen": comparison(identification_gain["frozen"], identification_gain["candidate"]),
    }
    within_model = {name: comparison(metrics[name]["extrap_error"], metrics[name]["copy_error"]) for name in banks}
    report = {
        "exploratory": True,
        "official_winner": False,
        "replaces_downstream": False,
        "new_training": False,
        "protocol": "next_5deg_from_two_previous_cls",
        "feature_cache": str(CACHE.relative_to(ROOT)),
        "features": "cached unit CLS for frozen and proposed; control and candidate encoded from the same official crops",
        "windows": {
            "families": 64,
            "targets_per_family": 70,
            "inputs": "azimuths k-2 and k-1 only",
            "target": "azimuth k, for k = 2..71",
            "wrap": False,
            "shared_across_models": True,
        },
        "identification": {
            "positive": "the encoded image at the target azimuth",
            "excluded_as_observations": "the two input azimuths",
            "same_object_wrong_views": 69,
            "other_object_views": 63 * 72,
            "tie": "earliest cache index",
        },
        "summary": summary,
        "gain_versus_copy": within_model,
        "gain_contrasts": gain_contrasts,
        "identification_contrasts": identification_contrasts,
        "identification_gain_versus_copy": {name: float(np.mean(list(values.values()))) for name, values in identification_gain.items()},
        "identification_gain_contrasts": identification_gain_contrasts,
        "candidate_gain_improves_on_control_and_proposed": bool(gain_contrasts["candidate_minus_control"]["improved"] and gain_contrasts["candidate_minus_proposed"]["improved"]),
        "candidate_identification_improves_on_control_and_proposed": bool(identification_contrasts["candidate_minus_control"]["improved"] and identification_contrasts["candidate_minus_proposed"]["improved"]),
    }
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection or (README.stat().st_mtime, README.stat().st_size, sha256(README)) != readme:
        raise RuntimeError("README.md or selection.json changed")
    write_json(REPORT, report)
    print(json.dumps({"summary": summary, "gain_improves": report["candidate_gain_improves_on_control_and_proposed"], "identification_improves": report["candidate_identification_improves_on_control_and_proposed"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
