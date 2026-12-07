"""Score the existing spatial Frozen 5-shift average on the locked protocol.

The five shifts are the fixed pixel offsets already used by Frozen+5-shift.
This is not a temporal average over neighboring azimuths.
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

from cache_anchor_motion import choose_families, family_rows, load_pair_table  # noqa: E402
from distill_target_features import load_spins, score_candidate  # noqa: E402
from eval_temporal_cache import load_proposed  # noqa: E402
from pilot_second_order import TERTILES, collect_windows  # noqa: E402
from pilot_smooth_distill import BlockStudent, encode_units  # noqa: E402
from pilot_whole_partial import SHIFTS  # noqa: E402
from smoothie.metrics.common import l2_normalize_rows  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "frozen_5shift"
PROTOCOL = ROOT / "outputs" / "smoothie_analysis" / "metric_validity" / "protocol.json"
SELECTION = ROOT / "outputs" / "smoothie_train" / "selection.json"
CACHE = ROOT / "outputs" / "smoothie_analysis" / "vjepa_b" / "features.npz"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def plain(value):
        if isinstance(value, dict):
            return {str(key): plain(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        return value

    path.write_text(json.dumps(plain(payload), indent=2) + "\n")


def frozen_table(spins: set[str]) -> dict:
    payload = np.load(CACHE, allow_pickle=True)
    return {
        (str(spin), int(azimuth)): np.asarray(vector, dtype=np.float64)
        for spin, azimuth, vector in zip(payload["spins"], payload["azimuths"], payload["frozen_cls"])
        if str(spin) in spins
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    selection_before = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    if SHIFTS != ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)):
        raise RuntimeError("the fixed 5-shift offsets changed")
    confirmation = set(json.loads(PROTOCOL.read_text())["protocol"]["confirmation_split"]["families"])
    families = choose_families()["internal_dev"]
    if set(families) & confirmation:
        raise RuntimeError("internal-dev overlaps the confirmation split")
    rows = family_rows(families)
    if len(rows) != 64:
        raise RuntimeError("internal-dev is not the locked 64 families")
    spins = [row["spin_id"] for row in rows]
    edges = json.loads(Path(TERTILES).read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    pairs = load_pair_table(set(spins))
    windows = collect_windows(rows, pairs, low, high)
    if len(windows) != 1199:
        raise RuntimeError(f"locked window count changed: {len(windows)}")
    proposed = load_proposed()
    frozen = frozen_table(set(spins))
    proposed_table = {(row["spin_id"], azimuth): proposed[(row["spin_id"], azimuth)] for row in rows for azimuth in range(72)}
    device = torch.device("cuda:0")
    model = BlockStudent().to(device).eval()
    images = load_spins(rows)
    probe = encode_units(model, device, [images[0, 0]], False)[0]
    cached = l2_normalize_rows(frozen[(spins[0], 0)].reshape(1, -1))[0]
    match = float(np.dot(probe, cached))
    if match < 0.999:
        raise RuntimeError(f"frozen encoder does not match the internal-dev cache: {match}")
    flat = [images[index, azimuth] for index in range(len(rows)) for azimuth in range(72)]
    print(json.dumps({"stage": "encode", "images": len(flat), "shifts": [list(item) for item in SHIFTS]}), flush=True)
    encoded = encode_units(model, device, flat, True).reshape(len(rows), 72, 768)
    del model
    torch.cuda.empty_cache()
    score = score_candidate(proposed_table, encoded, frozen, rows, pairs, low, high, windows, spins)
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection_before:
        raise RuntimeError("selection.json changed")
    report = {
        "method": "spatial Frozen 5-shift average",
        "shifts": [list(item) for item in SHIFTS],
        "temporal_average": False,
        "trained": False,
        "families": len(rows),
        "cache_match_cosine": match,
        "confirmation_used": False,
        "official_test_used": False,
        "score": score,
        "passed": score["passed"],
        "seconds": time.perf_counter() - started,
    }
    write_json(OUT / "report.json", report)
    print(json.dumps({"passed": score["passed"], "seconds": round(report["seconds"], 1)}), flush=True)


if __name__ == "__main__":
    main()
