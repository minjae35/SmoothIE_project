"""Frozen CroCo v2 ViT-Base encoder on the locked internal-dev protocol.

The decoder is loaded only so the official checkpoint matches, and it is never run.
The representation is the mean of the final encoder patch tokens, then L2-normalized.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import choose_families, family_rows, load_pair_table  # noqa: E402
from distill_target_features import load_spins, score_candidate  # noqa: E402
from eval_fourier_proposed import family_scores  # noqa: E402
from eval_temporal_cache import load_proposed  # noqa: E402
from pilot_second_order import TERTILES, collect_windows, structure_report  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402
from smoothie.storage import published_path  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "croco_v2"
PROTOCOL = ROOT / "outputs" / "smoothie_analysis" / "metric_validity" / "protocol.json"
SELECTION = ROOT / "outputs" / "smoothie_train" / "selection.json"
README = ROOT / "README.md"
VJEPA = ROOT / "outputs" / "smoothie_analysis" / "vjepa_b" / "features.npz"
SHIFTS = ROOT / "outputs" / "smoothie_analysis" / "frozen_5shift" / "shift_features.npz"
SHIFT_REPORT = ROOT / "outputs" / "smoothie_analysis" / "frozen_5shift" / "report.json"
CKPT = published_path(ROOT, "CroCo_V2_ViTBase_SmallDecoder.pth")
CROCO_ROOT = published_path(ROOT, "croco")
BUDGET_SECONDS = 30 * 60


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


def stack_bank(table: dict, spins: list[str]) -> np.ndarray:
    rows = [table[(spin, azimuth)] for spin in spins for azimuth in range(72)]
    return np.stack(rows).reshape(len(spins), 72, 768).astype(np.float32)


def bank_from_parallel(spins, azimuths, vectors, wanted: set[str]) -> dict:
    table = {}
    for spin, azimuth, vector in zip(spins, azimuths, vectors):
        if str(spin) in wanted:
            table[(str(spin), int(azimuth))] = np.asarray(vector, dtype=np.float64)
    return table


def five_shift_average(raw: np.ndarray) -> np.ndarray:
    unit = raw / np.maximum(np.linalg.norm(raw, axis=-1, keepdims=True), 1e-12)
    mean = unit.mean(axis=2)
    return (mean / np.maximum(np.linalg.norm(mean, axis=-1, keepdims=True), 1e-12)).astype(np.float32)


def absolute_metrics(table: dict, proposed_table: dict, rows, pairs, low: float, high: float, windows) -> dict:
    structure = structure_report(table, rows, pairs, low, high)
    scored = family_scores(proposed_table, table, windows, lambda _window: True)

    def mean_distance(key: str) -> float:
        return float(np.mean([row[key] for row in structure["distances"].values()]))

    def mean_window(key: str) -> float:
        return float(np.mean([row[key] for row in scored.values()]))

    return {
        "windows": int(sum(row["n"] for row in scored.values())),
        "d5": mean_distance("d5"),
        "p95": mean_distance("p95"),
        "d90": mean_distance("d90"),
        "excess": mean_window("excess"),
        "fixed_excess": mean_window("paired"),
        "jerk": mean_window("jerk"),
        "rank": float(structure["rank"]["normalized_effective_rank"]),
        "variance": float(structure["rank"]["mean_variance"]),
        "within": float(np.mean(list(structure["within_family_variance"].values()))),
    }


def compact(score: dict) -> dict:
    return {
        "passed": score["passed"],
        "windows": score["windows_scored"],
        "d5_ratio": score["d5"]["point"],
        "d5_upper": score["d5"]["upper95_one_sided"],
        "p95_ratio": score["p95"]["point"],
        "p95_upper": score["p95"]["upper95_one_sided"],
        "excess": score["direction"]["excess"]["relative"],
        "excess_hi": score["direction"]["excess"]["ci95"][1],
        "fixed_excess": score["direction"]["paired"]["relative"],
        "fixed_excess_hi": score["direction"]["paired"]["ci95"][1],
        "jerk": score["direction"]["jerk"]["relative"],
        "jerk_hi": score["direction"]["jerk"]["ci95"][1],
        "rank_ratio": score["preservation"]["rank_ratio"],
        "variance_ratio": score["preservation"]["variance_ratio"],
        "d90_ratio": score["preservation"]["d90_ratio"],
        "within_ratio": score["preservation"]["within_ratio"],
        "a_pass": bool(score["d5"]["upper95_one_sided"] <= 1.02 and score["p95"]["upper95_one_sided"] <= 1.02),
        "b_pass": bool(score["direction"]["excess"]["passes_10"] and score["direction"]["paired"]["passes_10"] and score["direction"]["jerk"]["passes_10"]),
        "preservation_pass": score["preservation"]["passed"],
    }


def load_croco(device: torch.device):
    sys.path.insert(0, str(CROCO_ROOT))
    from models.croco import CroCoNet

    payload = torch.load(CKPT, map_location="cpu", weights_only=False)
    kwargs = payload.get("croco_kwargs", {})
    model = CroCoNet(**kwargs)
    model.load_state_dict(payload["model"], strict=True)
    if model.enc_embed_dim != 768:
        raise RuntimeError(f"encoder dim is {model.enc_embed_dim}, expected 768")
    model.to(device).eval()
    return model, kwargs


def encode_croco(model, device: torch.device, images: np.ndarray) -> np.ndarray:
    rows = []
    flat = images.reshape(-1, *images.shape[-3:])
    for start in range(0, len(flat), 64):
        batch = torch.from_numpy(np.stack(flat[start : start + 64])).permute(0, 3, 1, 2).contiguous()
        with torch.inference_mode():
            feat, _pos, masks = model._encode_image(normalize_uint8(batch, device), do_mask=False)
            if tuple(feat.shape[1:]) != (196, 768) or bool(masks.any()):
                raise RuntimeError(f"unexpected encoder tokens {tuple(feat.shape)}")
            pooled = F.normalize(feat.float().mean(dim=1), dim=-1)
        rows.append(pooled.cpu().numpy())
    encoded = np.concatenate(rows).reshape(images.shape[0], images.shape[1], 768)
    return encoded.astype(np.float32)


def core50_retrieval(encode_candidate, device: torch.device) -> dict:
    from analyze_core50_trajectory import load_frame
    from cache_anchor_motion import paired_interval, retrieval_by_object
    from pilot_second_order import load_student
    from pilot_smooth_distill import encode_list
    from readout_data import list_sequences
    from smoothie.data.core50 import DEV_CATEGORIES, DEV_GALLERY_SESSION, DEV_QUERY_SESSIONS, assert_development, development_protocol

    assert_development(development_protocol())
    sequences = list_sequences()
    rows = []
    images = []
    allowed = {DEV_GALLERY_SESSION, *DEV_QUERY_SESSIONS}
    for sequence in sequences:
        if int(sequence["category"]) not in DEV_CATEGORIES or int(sequence["session"]) not in allowed:
            raise RuntimeError("a CORe50 sequence left development")
        for path in sequence["paths"]:
            rows.append({"frame": f"s{sequence['session']}/{sequence['object_id']}/{path.stem}", "object_id": sequence["object_id"], "session": int(sequence["session"]), "category": int(sequence["category"])})
            images.append(load_frame(path))
    proposed = load_student(device).eval()
    proposed_rows = []
    candidate_rows = []
    array = np.stack(images)
    for start in range(0, len(images), 64):
        chunk = array[start : start + 64]
        proposed_rows.append(encode_list(proposed, device, [chunk[index] for index in range(len(chunk))]))
        candidate_rows.append(encode_candidate(chunk))
    del proposed
    torch.cuda.empty_cache()
    encoded = {"proposed": np.concatenate(proposed_rows), "croco": np.concatenate(candidate_rows)}
    features = {name: {row["frame"]: encoded[name][index] for index, row in enumerate(rows)} for name in encoded}
    scored = {name: retrieval_by_object(features[name], rows) for name in features}

    def column_of(name: str, metric: str) -> dict[str, float]:
        return {key: value[metric] for key, value in scored[name].items()}

    contrast = {metric: paired_interval(column_of("proposed", metric), column_of("croco", metric)) for metric in ("mAP", "recall_at_1")}
    means = {name: {metric: float(np.mean([row[metric] for row in values.values()])) for metric in ("mAP", "recall_at_1")} for name, values in scored.items()}
    passed = bool(contrast["mAP"]["lower95_one_sided"] > -0.002 and contrast["recall_at_1"]["lower95_one_sided"] > -0.005)
    return {"means": means, "croco_minus_proposed": contrast, "passed": passed, "frames": len(images), "split": "development"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    selection_before = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    readme_before = (README.stat().st_mtime, README.stat().st_size)
    if not CKPT.is_file() or not CROCO_ROOT.is_dir():
        raise RuntimeError("official CroCo code or CroCo_V2_ViTBase_SmallDecoder weights are missing")
    confirmation = set(json.loads(PROTOCOL.read_text())["protocol"]["confirmation_split"]["families"])
    families = choose_families()["internal_dev"]
    if set(families) & confirmation:
        raise RuntimeError("internal-dev overlaps the confirmation split")
    rows = family_rows(families)
    spins = [row["spin_id"] for row in rows]
    if [row["family"] for row in rows] != list(families) or len(rows) != 64:
        raise RuntimeError("internal-dev is not the locked 64 families")
    edges = json.loads(Path(TERTILES).read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    pairs = load_pair_table(set(spins))
    windows = collect_windows(rows, pairs, low, high)
    if len(windows) != 1199:
        raise RuntimeError(f"locked window count changed: {len(windows)}")
    proposed = load_proposed()
    cache = np.load(VJEPA, allow_pickle=True)
    wanted = set(spins)
    frozen_cls = bank_from_parallel(cache["spins"], cache["azimuths"], cache["frozen_cls"], wanted)
    frozen_mean = bank_from_parallel(cache["spins"], cache["azimuths"], cache["frozen_mean"], wanted)
    proposed_table = {(row["spin_id"], azimuth): proposed[(row["spin_id"], azimuth)] for row in rows for azimuth in range(72)}
    if set(frozen_cls) != set(proposed_table) or set(frozen_mean) != set(proposed_table):
        raise RuntimeError("cached DINOv2 views do not cover the locked spins")
    shift = np.load(SHIFTS, allow_pickle=True)
    shift_offsets = tuple(tuple(int(value) for value in row) for row in np.asarray(shift["shifts"]))
    if [str(item) for item in shift["spins"]] != spins or shift_offsets != ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)):
        raise RuntimeError("saved 5-shift features are not the locked internal-dev order")
    banks = {
        "frozen_cls": stack_bank(frozen_cls, spins),
        "frozen_patch_mean": stack_bank(frozen_mean, spins),
        "proposed": stack_bank(proposed_table, spins),
        "frozen_5shift": five_shift_average(np.asarray(shift["raw"])),
    }
    prior = json.loads(SHIFT_REPORT.read_text())["score"]["d5"]["point"]
    shift_score = score_candidate(proposed_table, banks["frozen_5shift"], frozen_cls, rows, pairs, low, high, windows, spins)
    if abs(shift_score["d5"]["point"] - prior) > 1e-4:
        raise RuntimeError(f"reconstructed 5-shift D5 {shift_score['d5']['point']} does not match the saved score {prior}")
    device = torch.device("cuda:0")
    model, kwargs = load_croco(device)
    images = load_spins(rows)
    print(json.dumps({"stage": "encode", "images": int(np.prod(images.shape[:2])), "kwargs": kwargs}), flush=True)
    banks["croco_patch_mean"] = encode_croco(model, device, images)
    del model
    torch.cuda.empty_cache()
    np.savez(OUT / "features.npz", families=np.asarray(families), spins=np.asarray(spins), features=banks["croco_patch_mean"])
    comparison = {}
    for name, bank in banks.items():
        score = score_candidate(proposed_table, bank, frozen_cls, rows, pairs, low, high, windows, spins)
        comparison[name] = {"absolute": absolute_metrics({(spin, azimuth): bank[index, azimuth] for index, spin in enumerate(spins) for azimuth in range(72)}, proposed_table, rows, pairs, low, high, windows), "locked": compact(score)}
        print(json.dumps({"stage": "scored", "model": name, "passed": score["passed"]}), flush=True)
    croco_passed = comparison["croco_patch_mean"]["locked"]["passed"]
    retrieval = None
    if croco_passed and time.perf_counter() - started < BUDGET_SECONDS:
        fresh, _kwargs = load_croco(device)

        def encode_candidate(chunk: np.ndarray) -> np.ndarray:
            return encode_croco(fresh, device, chunk[:, None]).reshape(len(chunk), 768)

        retrieval = core50_retrieval(encode_candidate, device)
        del fresh
    report = {
        "model": "CroCo_V2_ViTBase_SmallDecoder",
        "checkpoint": str(CKPT),
        "croco_kwargs": kwargs,
        "decoder_used": False,
        "readout": "mean of final encoder patch tokens, L2-normalized",
        "trained": False,
        "families": 64,
        "windows": 1199,
        "confirmation_used": False,
        "official_test_used": False,
        "comparison": comparison,
        "passed": croco_passed,
        "better_research_basis_than_dinov2": bool(croco_passed),
        "retrieval": retrieval,
        "seconds": time.perf_counter() - started,
    }
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection_before or (README.stat().st_mtime, README.stat().st_size) != readme_before:
        raise RuntimeError("selection.json or README.md changed")
    write_json(OUT / "report.json", report)
    print(json.dumps({"passed": croco_passed, "seconds": round(report["seconds"], 1)}), flush=True)


if __name__ == "__main__":
    main()
