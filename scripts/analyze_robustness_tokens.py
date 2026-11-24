"""Apply published DINOv2-B robustness tokens. No training and no new families.

The tokens are inserted after the class token, as the authors do when they
convert them into registers. The evaluated vector is that class token.
Retrieval uses the tie-aware family scorer. Older reports are not rewritten.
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

from analyze_oracle_viewpoint import combine, ideal_codes  # noqa: E402
from analyze_representation_geometry import choose_families, geometry, load_spin, ridge_probe  # noqa: E402
from pilot_smooth_distill import BlockStudent  # noqa: E402
from pilot_whole_partial import (  # noqa: E402
    ROI_AZIMUTHS,
    SELECTION,
    catalog_canvas,
    encode_numpy,
    load_records,
    uniform_average,
)
from smoothie.engine.spatial_objective import family_mean_delta  # noqa: E402
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.metrics.family_retrieval import family_max_retrieval  # noqa: E402
from smoothie.models.frozen import FrozenEncoder  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "robustness_tokens"
TOKENS = OUT / "dinov2_vitb14_tokens.pt"
DISTILL = ROOT / "outputs" / "smoothie_analysis" / "smooth_distill" / "proposed.pt"
SPATIAL = ROOT / "outputs" / "smoothie_analysis" / "spatial_readout" / "split_manifest.json"
ORACLE_CORRECTED = ROOT / "outputs" / "smoothie_analysis" / "oracle_viewpoint" / "retrieval_tie_corrected.json"
SEED = 0


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def progress(stage: str, **extra) -> None:
    payload = {"stage": stage, **extra}
    write_json(OUT / "progress.json", payload)
    print(json.dumps(payload), flush=True)


def load_tokens(device: torch.device) -> torch.Tensor:
    payload = torch.load(TOKENS, map_location="cpu", weights_only=False)
    tokens = payload["rtokens"] if isinstance(payload, dict) else payload
    if tuple(tokens.shape) != (1, 10, 768):
        raise RuntimeError(f"expected 10 DINOv2-B tokens, found {tuple(tokens.shape)}")
    if not torch.isfinite(tokens).all():
        raise RuntimeError("robustness tokens are not finite")
    return tokens.to(device)


def cls_with_tokens(model, tokens: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
    sequence = model.prepare_tokens_with_masks(images)
    extra = tokens.to(dtype=sequence.dtype).expand(sequence.shape[0], -1, -1)
    sequence = torch.cat((sequence[:, :1], extra, sequence[:, 1:]), dim=1)
    for block in model.blocks:
        sequence = block(sequence)
    return model.norm(sequence)[:, 0]


def encode_tokens(model, tokens: torch.Tensor, images: list[np.ndarray], device: torch.device) -> np.ndarray:
    def encode(batch):
        with torch.inference_mode():
            return cls_with_tokens(model, tokens, normalize_uint8(batch, device))

    return encode_numpy(encode, images)


def family_scores(query, gallery, query_family, gallery_family, query_spin, gallery_spin) -> dict[str, dict[str, float]]:
    from collections import defaultdict

    ap, hit, _margin = family_max_retrieval(query, gallery, query_spin, gallery_spin, query_family, gallery_family)
    buckets = defaultdict(lambda: {"ap": [], "hit": []})
    for score, correct, family in zip(ap, hit, query_family):
        buckets[family]["ap"].append(float(score))
        buckets[family]["hit"].append(float(correct))
    return {family: {"map": float(np.mean(values["ap"])), "recall_at_1": float(np.mean(values["hit"]))} for family, values in buckets.items()}


def mean_of(scores: dict[str, dict[str, float]], rows: list[dict]) -> dict:
    return {
        "map": float(np.mean([scores[row["family"]]["map"] for row in rows])),
        "recall_at_1": float(np.mean([scores[row["family"]]["recall_at_1"] for row in rows])),
    }


def summarize(rows: list[dict], vectors: dict[str, np.ndarray]) -> tuple[dict, list[dict]]:
    per_family = [geometry(row["azimuths"], vectors[row["family"]]) for row in rows]
    keys = ("d5", "turning_deg", "extrap_gain", "cosine_90")
    return {key: float(np.mean([item[key] for item in per_family])) for key in keys}, per_family


def paired(labels, left_rows, right_rows, key):
    return family_mean_delta(
        np.asarray([item[key] for item in left_rows], dtype=np.float64),
        np.asarray([item[key] for item in right_rows], dtype=np.float64),
        labels,
        np.random.default_rng(SEED),
    )


def main() -> None:
    if (OUT / "report.json").exists():
        raise RuntimeError("the robustness-token report already exists")
    selection = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    started = time.perf_counter()
    records = load_records()
    chosen = choose_families(records)
    progress("encode")
    device = torch.device("cuda:0")
    tokens = load_tokens(device)
    encoder = FrozenEncoder("dinov2_vitb14", str(device))
    model = encoder.model
    if int(getattr(model, "num_register_tokens", 0)):
        raise RuntimeError("the frozen backbone is expected to have no register tokens")
    prepared = []
    spins = {}
    gallery_images, gallery_spins, gallery_families, gallery_azimuths = [], [], [], []
    for index, row in enumerate(chosen, start=1):
        azimuths, images = load_spin(row)
        item = {**row, "azimuths": azimuths, "images": images}
        prepared.append(item)
        spins[row["family"]] = images
        for azimuth, image in zip(azimuths, images):
            if azimuth in ROI_AZIMUTHS:
                continue
            gallery_images.append(image)
            gallery_spins.append(row["spin_id"])
            gallery_families.append(row["family"])
            gallery_azimuths.append(azimuth)
        if index in {1, 20, 40}:
            progress("loaded", index=index)
    spatial = json.loads(SPATIAL.read_text())
    families = {row["family"] for row in prepared}
    catalog = [row for row in spatial["train_rows"] if row["family"] in families and row["spin_id"] in {item["spin_id"] for item in prepared} and Path(row["path"]).exists()]
    if len({row["family"] for row in catalog}) != len(prepared):
        raise RuntimeError("a diagnostic family has no catalog query")
    queries = [catalog_canvas(row["path"]) for row in catalog]
    query_spins = [row["spin_id"] for row in catalog]
    query_families = [row["family"] for row in catalog]

    def frozen_encode(batch):
        with torch.inference_mode():
            return encoder.encode(batch, batch_size=64)

    frozen_spins = {row["family"]: encode_numpy(frozen_encode, spins[row["family"]]) for row in prepared}
    frozen_gallery = encode_numpy(frozen_encode, gallery_images)
    frozen_query = encode_numpy(frozen_encode, queries)
    five_spins = {row["family"]: uniform_average(frozen_encode, spins[row["family"]]) for row in prepared}
    five_gallery = uniform_average(frozen_encode, gallery_images)
    five_query = uniform_average(frozen_encode, queries)
    robust_spins = {row["family"]: encode_tokens(model, tokens, spins[row["family"]], device) for row in prepared}
    robust_gallery = encode_tokens(model, tokens, gallery_images, device)
    robust_query = encode_tokens(model, tokens, queries, device)
    del encoder
    torch.cuda.empty_cache()
    student = BlockStudent().to(device).eval()
    student.load_trainable(torch.load(DISTILL, map_location="cpu", weights_only=True)["trainable"])

    def proposed_encode(batch):
        with torch.inference_mode():
            return student.encode_cls(normalize_uint8(batch, device))

    proposed_spins = {row["family"]: encode_numpy(proposed_encode, spins[row["family"]]) for row in prepared}
    proposed_gallery = encode_numpy(proposed_encode, gallery_images)
    proposed_query = encode_numpy(proposed_encode, queries)
    del student
    torch.cuda.empty_cache()
    progress("score")
    methods = {
        "frozen": (frozen_spins, frozen_gallery, frozen_query),
        "frozen_5view": (five_spins, five_gallery, five_query),
        "proposed": (proposed_spins, proposed_gallery, proposed_query),
        "robustness_tokens": (robust_spins, robust_gallery, robust_query),
    }
    labels = [row["family"] for row in prepared]
    summaries = {}
    retrievals = {}
    probes = {}
    banks = {}
    for name, (spin_vectors, gallery, query) in methods.items():
        means, rows = summarize(prepared, spin_vectors)
        summaries[name] = {"means": means, "rows": rows}
        retrievals[name] = mean_of(family_scores(query, gallery, query_families, gallery_families, query_spins, gallery_spins), prepared)
        probes[name] = {
            "real": ridge_probe(prepared, spin_vectors, False)["mae_deg"],
            "shuffled_azimuth": ridge_probe(prepared, spin_vectors, True)["mae_deg"],
        }
        banks[name] = collapse_stats(np.concatenate([spin_vectors[row["family"]] for row in prepared]))
    contrasts = {
        f"{name}_minus_frozen": {
            key: paired(labels, summaries["frozen"]["rows"], summaries[name]["rows"], key)
            for key in ("d5", "turning_deg", "extrap_gain", "cosine_90")
        }
        for name in methods
        if name != "frozen"
    }
    turning = contrasts["robustness_tokens_minus_frozen"]["turning_deg"]
    extrap = contrasts["robustness_tokens_minus_frozen"]["extrap_gain"]
    reasons = []
    if not (turning["point"] <= -10.0 and turning["entirely_negative"]):
        reasons.append("turning")
    if not (extrap["point"] > 0.0 and extrap["entirely_positive"]):
        reasons.append("extrapolation")
    if summaries["robustness_tokens"]["means"]["d5"] < 0.5 * summaries["frozen"]["means"]["d5"] and turning["point"] > -10.0:
        reasons.append("distance_without_straightening")
    rank = banks["robustness_tokens"].get("normalized_effective_rank")
    frozen_rank = banks["frozen"].get("normalized_effective_rank")
    if rank is None or frozen_rank is None or rank < 0.9 * frozen_rank:
        reasons.append("rank")
    if retrievals["robustness_tokens"]["map"] + 0.03 < retrievals["frozen"]["map"]:
        reasons.append("retrieval")
    oracle_retrieval = {"frozen": retrievals["frozen"]}
    for energy in (0.25, 1.0):
        gallery_view = []
        spin_codes = {}
        for row in prepared:
            codes = ideal_codes(np.asarray(row["azimuths"]))
            spin_codes[row["family"]] = {azimuth: code for azimuth, code in zip(row["azimuths"], codes)}
        gallery_view = np.stack([spin_codes[family][azimuth] for family, azimuth in zip(gallery_families, gallery_azimuths)])
        query_view = []
        for row in catalog:
            available = spin_codes[row["family"]]
            azimuth = int(row["best_frame_azimuth"])
            if azimuth not in available:
                azimuth = min(available, key=lambda item: min((item - azimuth) % 72, (azimuth - item) % 72))
            query_view.append(available[azimuth])
        oracle_retrieval[f"energy_{energy:.2f}_aligned"] = mean_of(
            family_scores(
                combine(frozen_query, np.stack(query_view), energy),
                combine(frozen_gallery, gallery_view, energy),
                query_families,
                gallery_families,
                query_spins,
                gallery_spins,
            ),
            prepared,
        )
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection:
        raise RuntimeError("selection.json changed")
    write_json(
        ORACLE_CORRECTED,
        {
            "replaces_report": False,
            "scorer": "family_max_retrieval counts a tie as not uniquely first",
            "sample": "the same 40 geometry families as oracle_viewpoint/report.json",
            "retrieval": oracle_retrieval,
        },
    )
    report = {
        "training": False,
        "learned_representation": False,
        "official_eval": False,
        "test_or_davis": False,
        "selection_json_updated": False,
        "sample": "the existing 40 geometry families, seed-0 positions 256:296",
        "preserved_for_later": "eligible positions 416 onward were not read",
        "tokens": "published DINOv2 ViT-B/14 robustness tokens, 10 tokens, backbone weights unchanged",
        "means": {name: summaries[name]["means"] for name in methods},
        "retrieval": retrievals,
        "viewpoint_probe_mae_deg": probes,
        "rank_variance": banks,
        "contrasts": contrasts,
        "straightens_without_losing_identity": not reasons,
        "reasons": reasons,
        "seconds": time.perf_counter() - started,
    }
    write_json(OUT / "report.json", report)
    progress("done", passed=report["straightens_without_losing_identity"], reasons=reasons)


if __name__ == "__main__":
    main()
