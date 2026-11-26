"""Join existing straightness and regularity with predictability. No training.

Straightness is the saved family excess. Regularity is the saved family
Fixed-E (paired) and jerk. Predictability is the existing chord gain and
next-view identification on the same internal-dev families.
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

from cache_anchor_motion import PROPOSED_SHA, choose_families, family_rows, load_pair_table, sha256, write_json  # noqa: E402
from eval_fourier_proposed import family_scores  # noqa: E402
from eval_intermediate_downstream import encode_model  # noqa: E402
from eval_predictability import identify, predict, stack_cache  # noqa: E402
from pilot_second_order import TERTILES, collect_windows  # noqa: E402
from pilot_whole_partial import SELECTION, official_crop  # noqa: E402
from train_instance_aware import DISTILL  # noqa: E402

ABO = ROOT / "outputs" / "smoothie_analysis" / "abo_only_2000"
OUT = ABO / "trajectory_predictability.json"


def spearman(left: np.ndarray, right: np.ndarray) -> float:
    def rank(values: np.ndarray) -> np.ndarray:
        order = np.argsort(values, kind="mergesort")
        ranks = np.empty(len(values), dtype=np.float64)
        start = 0
        while start < len(values):
            stop = start + 1
            while stop < len(values) and values[order[stop]] == values[order[start]]:
                stop += 1
            ranks[order[start:stop]] = 0.5 * (start + stop - 1)
            start = stop
        return ranks

    ranked = np.corrcoef(rank(left), rank(right))[0, 1]
    return float(ranked)


def table_from_bank(rows: list[dict], bank: np.ndarray) -> dict:
    return {(row["spin_id"], azimuth): bank[index, azimuth].astype(np.float64) for index, row in enumerate(rows) for azimuth in range(72)}


def family_predictability(bank: np.ndarray, families: list[str]) -> dict[str, dict[str, float]]:
    detail = predict(bank)
    hits = identify(bank, detail["hat"])
    return {
        family: {"gain": float(detail["gain"][index].mean()), "identification": float(hits[index].mean())}
        for index, family in enumerate(families)
    }


def main() -> None:
    if sha256(DISTILL / "proposed.pt") != PROPOSED_SHA:
        raise RuntimeError("Proposed checkpoint hash changed")
    if SELECTION.stat().st_size != 13999:
        raise RuntimeError("selection.json size changed")
    rows = family_rows(choose_families()["internal_dev"])
    families = [row["family"] for row in rows]
    frozen_bank, proposed_bank, cached_families = stack_cache(rows)
    if cached_families != families:
        raise RuntimeError("feature cache family order changed")
    edges = json.loads(Path(TERTILES).read_text())["edges"]
    windows = collect_windows(rows, load_pair_table({row["spin_id"] for row in rows}), float(edges["small_max"]), float(edges["moderate_max"]))
    if len(windows) != 1199:
        raise RuntimeError(f"locked window count changed: {len(windows)}")
    proposed = table_from_bank(rows, proposed_bank)
    images = np.stack([official_crop(row["spin_id"], azimuth, row["square"]) for row in rows for azimuth in range(72)])
    device = torch.device("cuda:0")
    banks = {
        "frozen": frozen_bank,
        "proposed": proposed_bank,
        "abo_control": encode_model(ABO / "control_step2000.pt", images, device, True).reshape(64, 72, 768),
        "abo_candidate": encode_model(ABO / "candidate_step2000.pt", images, device, True).reshape(64, 72, 768),
    }
    geometry = {
        "frozen": family_scores(proposed, table_from_bank(rows, banks["frozen"]), windows, lambda _window: True),
        "proposed": family_scores(proposed, proposed, windows, lambda _window: True),
        "abo_control": json.loads((ABO / "control_eval_step2000.json").read_text())["families"],
        "abo_candidate": json.loads((ABO / "candidate_eval_step2000.json").read_text())["families"],
    }
    predictability = {name: family_predictability(bank, families) for name, bank in banks.items()}
    relations = {}
    for name in banks:
        shared = sorted(set(geometry[name]) & set(predictability[name]))
        if len(shared) < 3:
            raise RuntimeError(f"{name} does not have enough joined families")
        relations[name] = {}
        for source in ("excess", "paired", "jerk"):
            left = np.asarray([geometry[name][family][source] for family in shared], dtype=np.float64)
            for target in ("gain", "identification"):
                right = np.asarray([predictability[name][family][target] for family in shared], dtype=np.float64)
                relations[name][f"{source}_versus_{target}"] = {"spearman": spearman(left, right), "families": len(shared)}
    saved = json.loads((ABO / "report.json").read_text())["predictability"]["summary"]
    saved_names = {"frozen": "frozen", "proposed": "proposed", "abo_control": "control", "abo_candidate": "candidate"}
    means = {
        name: {
            "gain": float(np.mean([predictability[name][family]["gain"] for family in families])),
            "identification": float(np.mean([predictability[name][family]["identification"] for family in families])),
        }
        for name in banks
    }
    payload = {
        "trained": False,
        "straightness": "family excess; smaller is straighter",
        "regularity": "family paired Fixed-E and jerk; smaller is more regular",
        "predictability": "family mean chord gain and next-view identification",
        "relations": relations,
        "means": means,
        "matches_saved_predictability": {
            name: {
                "gain_delta": means[name]["gain"] - saved[saved_names[name]]["gain"],
                "identification_delta": means[name]["identification"] - saved[saved_names[name]]["extrap_identification"],
            }
            for name in banks
        },
    }
    write_json(OUT, payload)
    print(json.dumps({"written": str(OUT), "models": list(relations)}, indent=2))


if __name__ == "__main__":
    main()
