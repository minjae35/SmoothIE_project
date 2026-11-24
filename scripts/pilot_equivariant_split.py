"""Split a frozen DINOv2 CLS into identity and a cyclic viewpoint code.

This is not the turning-angle loss and not spin classification. The viewpoint
slot is a pair of circular harmonics. Training may see the relative azimuth.
The evaluated vector is one image through both heads, with the viewpoint slot
fixed at one quarter of the energy so its weight cannot be learned away.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_representation_geometry import geometry, ridge_probe  # noqa: E402
from pilot_smooth_distill import BlockStudent  # noqa: E402
from pilot_whole_partial import (  # noqa: E402
    ROI_AZIMUTHS,
    SELECTION,
    catalog_canvas,
    encode_numpy,
    frame_path,
    load_records,
    official_crop,
    retrieval,
    uniform_average,
)
from smoothie.engine.spatial_objective import family_mean_delta  # noqa: E402
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.models.frozen import FrozenEncoder  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "equivariant_split"
SPATIAL = ROOT / "outputs" / "smoothie_analysis" / "spatial_readout" / "split_manifest.json"
OLD = ROOT / "outputs" / "smoothie_analysis" / "masked_center" / "manifest.json"
WHOLE = ROOT / "outputs" / "smoothie_analysis" / "whole_partial" / "manifest.json"
DISTILL = ROOT / "outputs" / "smoothie_analysis" / "smooth_distill" / "proposed.pt"
SEED = 0
TRAIN_START = 336
TRAIN_COUNT = 80
EVAL_START = 296
EVAL_COUNT = 40
STEPS = 1000
BATCH = 32
LR = 1e-3
WEIGHT_DECAY = 0.05
CLIP = 1.0
TEMPERATURE = 0.1
VIEW_ENERGY = 0.25
IDENTITY_DIM = 128
HARMONICS = (1, 2)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def progress(stage: str, **extra) -> None:
    payload = {"stage": stage, **extra}
    write_json(OUT / "progress.json", payload)
    print(json.dumps(payload), flush=True)


class SplitHead(nn.Module):
    """Two readouts of one frozen CLS. Neither head sees the other head."""

    def __init__(self):
        super().__init__()
        self.identity = nn.Sequential(nn.Linear(768, 256), nn.GELU(), nn.Linear(256, IDENTITY_DIM))
        self.viewpoint = nn.Sequential(nn.Linear(768, 256), nn.GELU(), nn.Linear(256, 2 * len(HARMONICS)))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        identity = F.normalize(self.identity(features), dim=-1)
        pairs = F.normalize(self.viewpoint(features).reshape(-1, len(HARMONICS), 2), dim=-1)
        return combine(identity, pairs), identity, pairs


def combine(identity: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    viewpoint = F.normalize(pairs.reshape(pairs.shape[0], -1), dim=-1)
    return F.normalize(
        torch.cat(
            [identity * (1.0 - VIEW_ENERGY) ** 0.5, viewpoint * VIEW_ENERGY ** 0.5],
            dim=-1,
        ),
        dim=-1,
    )


def rotate_harmonics(pairs: torch.Tensor, delta_rad: torch.Tensor) -> torch.Tensor:
    """Rotate each circular harmonic by its own multiple of the relative angle."""
    rotated = []
    for index, frequency in enumerate(HARMONICS):
        angle = frequency * delta_rad
        cosine = torch.cos(angle).unsqueeze(-1)
        sine = torch.sin(angle).unsqueeze(-1)
        horizontal = pairs[:, index, 0:1]
        vertical = pairs[:, index, 1:2]
        rotated.append(torch.cat([cosine * horizontal - sine * vertical, sine * horizontal + cosine * vertical], dim=-1))
    return torch.stack(rotated, dim=1)


def split_losses(identity_a, identity_b, pairs_a, pairs_b, delta_rad: torch.Tensor, equivariant: bool) -> tuple[torch.Tensor, dict]:
    invariance = (1.0 - F.cosine_similarity(identity_a, identity_b, dim=-1)).mean()
    logits = identity_a @ identity_b.T / TEMPERATURE
    contrast = F.cross_entropy(logits, torch.arange(identity_a.shape[0], device=identity_a.device))
    equi = (rotate_harmonics(pairs_a, delta_rad) - pairs_b).square().mean()
    total = invariance + contrast + (equi if equivariant else identity_a.new_zeros(()))
    return total, {
        "invariance": float(invariance.detach()),
        "contrast": float(contrast.detach()),
        "equivariance": float(equi.detach()),
    }


def eligible_order() -> list[str]:
    spatial = json.loads(SPATIAL.read_text())
    old = json.loads(OLD.read_text())
    eligible = sorted(
        {row["family"] for row in spatial["train_rows"]}
        - set(old["holdout_families"])
        - {row["family"] for row in spatial["hold_rows"]}
    )
    if len(eligible) != 1171:
        raise RuntimeError(f"expected 1171 eligible families, found {len(eligible)}")
    return [eligible[int(index)] for index in np.random.default_rng(SEED).permutation(len(eligible))]


def choose_rows(order: list[str], start: int, count: int, records: dict) -> list[dict]:
    spatial = json.loads(SPATIAL.read_text())
    manifest = json.loads(WHOLE.read_text())
    blocked = set(order[:256]) | set(manifest["families"]) | set(manifest["internal_holdout_families"])
    chosen = order[start : start + count]
    if len(chosen) != count or set(chosen) & blocked or len(set(chosen)) != count:
        raise RuntimeError("the requested families overlap training, the 64-family decisions, or each other")
    spins_for = defaultdict(list)
    for spin_id, family in spatial["spin_family"].items():
        spins_for[family].append(spin_id)
    rows = []
    for family in chosen:
        spins = [spin_id for spin_id in sorted(spins_for.get(family, [])) if spin_id in records and records[spin_id].get("split") == "train" and frame_path(spin_id, 0).exists()]
        if not spins:
            raise RuntimeError(f"{family} has no train spin")
        spin_id = spins[0]
        rows.append({"family": family, "spin_id": spin_id, "square": records[spin_id]["square"]})
    return rows


def load_spin_images(row: dict, drop_roi: bool) -> tuple[list[int], list[np.ndarray]]:
    azimuths, images = [], []
    for azimuth in range(72):
        if drop_roi and azimuth in ROI_AZIMUTHS:
            continue
        if frame_path(row["spin_id"], azimuth).exists():
            azimuths.append(azimuth)
            images.append(official_crop(row["spin_id"], azimuth, row["square"]))
    if len(images) < 8:
        raise RuntimeError(f"{row['spin_id']} does not have a usable spin")
    return azimuths, images


def encode_frozen(encoder: FrozenEncoder, images: list[np.ndarray]) -> np.ndarray:
    def encode(batch):
        with torch.inference_mode():
            return encoder.encode(batch, batch_size=64)

    return encode_numpy(encode, images)


def cache_frozen(path: Path, rows: list[dict], encoder: FrozenEncoder) -> dict:
    if path.exists():
        payload = np.load(path, allow_pickle=False)
        if [str(item) for item in payload["spin_id"]] == [row["spin_id"] for row in rows]:
            return {"spin_id": payload["spin_id"], "family": payload["family"], "mask": payload["mask"], "cls": payload["cls"]}
        raise RuntimeError(f"{path} does not match this split")
    cls = np.zeros((len(rows), 72, 768), dtype=np.float32)
    mask = np.zeros((len(rows), 72), dtype=np.uint8)
    for index, row in enumerate(rows):
        azimuths, images = load_spin_images(row, drop_roi=False)
        encoded = encode_frozen(encoder, images)
        for azimuth, vector in zip(azimuths, encoded):
            cls[index, azimuth] = vector
            mask[index, azimuth] = 1
        if int(mask[index].sum()) < 8:
            raise RuntimeError(f"{row['spin_id']} cache is too short")
    np.savez(
        path,
        spin_id=np.asarray([row["spin_id"] for row in rows]),
        family=np.asarray([row["family"] for row in rows]),
        mask=mask,
        cls=cls,
    )
    return {"spin_id": np.asarray([row["spin_id"] for row in rows]), "family": np.asarray([row["family"] for row in rows]), "mask": mask, "cls": cls}


def sample_batch(cache: dict, rng: np.random.Generator, device: torch.device):
    present = [index for index in range(len(cache["cls"])) if int(cache["mask"][index].sum()) >= 2]
    picks = rng.choice(np.asarray(present), size=BATCH, replace=False)
    left_rows, right_rows, delta = [], [], []
    for index in picks:
        azimuths = np.flatnonzero(cache["mask"][index])
        left, right = rng.choice(azimuths, size=2, replace=False)
        left_rows.append(cache["cls"][index, int(left)])
        right_rows.append(cache["cls"][index, int(right)])
        delta.append((((int(right) - int(left) + 36) % 72) - 36) * 5.0 * np.pi / 180.0)
    return (
        torch.tensor(np.stack(left_rows), device=device),
        torch.tensor(np.stack(right_rows), device=device),
        torch.tensor(np.asarray(delta), dtype=torch.float32, device=device),
    )


def train_heads(cache: dict, device: torch.device) -> None:
    torch.manual_seed(SEED)
    equivariant = SplitHead().to(device)
    control = SplitHead().to(device)
    control.load_state_dict(equivariant.state_dict())
    optimizers = {
        "equivariant": torch.optim.AdamW(equivariant.parameters(), lr=LR, weight_decay=WEIGHT_DECAY),
        "split_control": torch.optim.AdamW(control.parameters(), lr=LR, weight_decay=WEIGHT_DECAY),
    }
    models = {"equivariant": equivariant, "split_control": control}
    rng = np.random.default_rng(SEED)
    history = OUT / "history.jsonl"
    if history.exists():
        history.unlink()
    for step in range(1, STEPS + 1):
        left, right, delta = sample_batch(cache, rng, device)
        row = {"step": step}
        for name, model in models.items():
            model.train()
            optimizers[name].zero_grad(set_to_none=True)
            _za, id_a, pairs_a = model(left)
            _zb, id_b, pairs_b = model(right)
            loss, parts = split_losses(id_a, id_b, pairs_a, pairs_b, delta, equivariant=name == "equivariant")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            optimizers[name].step()
            row[name] = {"loss": float(loss.detach()), **parts}
        if step == 1 or step % 50 == 0 or step == STEPS:
            with history.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            progress("train", step=step, equivariant=row["equivariant"]["loss"], split_control=row["split_control"]["loss"])
    for name, model in models.items():
        torch.save({"step": STEPS, "view_energy": VIEW_ENERGY, "model": model.state_dict()}, OUT / f"{name}.pt")


def apply_head(path: Path, features: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model = SplitHead().to(device).eval()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    combined, identity, viewpoint = [], [], []
    with torch.inference_mode():
        for start in range(0, len(features), 256):
            batch = torch.tensor(features[start : start + 256], device=device)
            full, ident, pairs = model(batch)
            combined.append(full.cpu().numpy())
            identity.append(ident.cpu().numpy())
            viewpoint.append(F.normalize(pairs.reshape(pairs.shape[0], -1), dim=-1).cpu().numpy())
    return np.concatenate(combined), np.concatenate(identity), np.concatenate(viewpoint)


def mean_geometry(rows: list[dict], vectors: dict[str, np.ndarray]) -> dict:
    summaries = []
    for row in rows:
        summaries.append(geometry(row["azimuths"], vectors[row["family"]]))
    keys = ("d5", "turning_deg", "turning_std", "speed_cv", "extrap_error", "extrap_gain", "planarity", "cosine_90", "n_turns")
    return {key: float(np.mean([item[key] for item in summaries])) for key in keys}, summaries


def paired(rows: list[dict], left: list[dict], right: list[dict], key: str) -> dict:
    return family_mean_delta(
        np.asarray([item[key] for item in left], dtype=np.float64),
        np.asarray([item[key] for item in right], dtype=np.float64),
        [row["family"] for row in rows],
        np.random.default_rng(SEED),
    )


def family_retrieval(query, gallery, query_family, gallery_family, query_spin, gallery_spin) -> dict[str, dict[str, float]]:
    ap, hit, _margin = retrieval(query, gallery, query_spin, gallery_spin, query_family, gallery_family)
    buckets = defaultdict(lambda: {"ap": [], "hit": []})
    for score, correct, family in zip(ap, hit, query_family):
        buckets[family]["ap"].append(float(score))
        buckets[family]["hit"].append(float(correct))
    return {family: {"map": float(np.mean(values["ap"])), "recall_at_1": float(np.mean(values["hit"]))} for family, values in buckets.items()}


def main() -> None:
    if (OUT / "report.json").exists():
        raise RuntimeError("the equivariant report already exists")
    OUT.mkdir(parents=True, exist_ok=True)
    selection = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    started = time.perf_counter()
    records = load_records()
    order = eligible_order()
    train_rows = choose_rows(order, TRAIN_START, TRAIN_COUNT, records)
    eval_rows = choose_rows(order, EVAL_START, EVAL_COUNT, records)
    if {row["family"] for row in train_rows} & {row["family"] for row in eval_rows}:
        raise RuntimeError("train and eval families overlap")
    write_json(
        OUT / "protocol.json",
        {
            "training": True,
            "official_eval": False,
            "test_or_davis": False,
            "train_families": [row["family"] for row in train_rows],
            "eval_families": [row["family"] for row in eval_rows],
            "train_positions": [TRAIN_START, TRAIN_START + TRAIN_COUNT],
            "eval_positions": [EVAL_START, EVAL_START + EVAL_COUNT],
            "view_energy": VIEW_ENERGY,
            "steps": STEPS,
            "excluded": "order 0:256 is the 64-family decision holdout plus the 192 fit families; order 256:296 is the geometry sample",
        },
    )
    device = torch.device("cuda:0")
    progress("encode_train")
    encoder = FrozenEncoder("dinov2_vitb14", str(device))
    train_cache = cache_frozen(OUT / "frozen_train.npz", train_rows, encoder)
    progress("train")
    train_heads(train_cache, device)
    progress("encode_eval")
    spatial = json.loads(SPATIAL.read_text())
    eval_families = {row["family"] for row in eval_rows}
    catalog = [row for row in spatial["train_rows"] if row["family"] in eval_families and Path(row["path"]).exists() and row["spin_id"] in {item["spin_id"] for item in eval_rows}]
    spin_azimuths = {}
    spin_images = {}
    gallery_images = []
    gallery_spins = []
    gallery_families = []
    gallery_slots = []
    for row in eval_rows:
        azimuths, images = load_spin_images(row, drop_roi=False)
        row["azimuths"] = azimuths
        spin_azimuths[row["family"]] = azimuths
        spin_images[row["family"]] = images
        for azimuth, image in zip(azimuths, images):
            if azimuth in ROI_AZIMUTHS:
                continue
            gallery_images.append(image)
            gallery_spins.append(row["spin_id"])
            gallery_families.append(row["family"])
            gallery_slots.append((row["family"], azimuth))
    queries = [catalog_canvas(row["path"]) for row in catalog]
    query_spins = [row["spin_id"] for row in catalog]
    query_families = [row["family"] for row in catalog]
    missing_queries = sorted({row["family"] for row in eval_rows} - set(query_families))
    if missing_queries:
        raise RuntimeError(f"{len(missing_queries)} eval families have no catalog query")
    frozen_gallery = encode_frozen(encoder, gallery_images)
    frozen_query = encode_frozen(encoder, queries)
    frozen_spins = {row["family"]: encode_frozen(encoder, spin_images[row["family"]]) for row in eval_rows}

    def frozen_encode(batch):
        with torch.inference_mode():
            return encoder.encode(batch, batch_size=64)

    five_gallery = uniform_average(frozen_encode, gallery_images)
    five_query = uniform_average(frozen_encode, queries)
    five_spins = {row["family"]: uniform_average(frozen_encode, spin_images[row["family"]]) for row in eval_rows}
    del encoder
    torch.cuda.empty_cache()
    student = BlockStudent().to(device).eval()
    student.load_trainable(torch.load(DISTILL, map_location="cpu", weights_only=True)["trainable"])

    def proposed_encode(batch):
        with torch.inference_mode():
            return student.encode_cls(normalize_uint8(batch, device))

    proposed_gallery = encode_numpy(proposed_encode, gallery_images)
    proposed_query = encode_numpy(proposed_encode, queries)
    proposed_spins = {row["family"]: encode_numpy(proposed_encode, spin_images[row["family"]]) for row in eval_rows}
    del student
    torch.cuda.empty_cache()
    progress("heads")
    methods = {}
    diagnostics = {}
    for name in ("equivariant", "split_control"):
        full_g, ident_g, view_g = apply_head(OUT / f"{name}.pt", frozen_gallery, device)
        full_q, _ident_q, _view_q = apply_head(OUT / f"{name}.pt", frozen_query, device)
        full_spins, ident_spins, view_spins = {}, {}, {}
        for row in eval_rows:
            full, ident, view = apply_head(OUT / f"{name}.pt", frozen_spins[row["family"]], device)
            full_spins[row["family"]] = full
            ident_spins[row["family"]] = ident
            view_spins[row["family"]] = view
        methods[name] = {"gallery": full_g, "query": full_q, "spins": full_spins}
        diagnostics[name] = {"identity": ident_spins, "viewpoint": view_spins, "identity_gallery": ident_g}
    methods["frozen"] = {"gallery": frozen_gallery, "query": frozen_query, "spins": frozen_spins}
    methods["frozen_5view"] = {"gallery": five_gallery, "query": five_query, "spins": five_spins}
    methods["proposed"] = {"gallery": proposed_gallery, "query": proposed_query, "spins": proposed_spins}
    per_method = {}
    retrievals = {}
    probes = {}
    for name, payload in methods.items():
        means, rows = mean_geometry(eval_rows, payload["spins"])
        per_method[name] = {"means": means, "rows": rows}
        retrievals[name] = family_retrieval(payload["query"], payload["gallery"], query_families, gallery_families, query_spins, gallery_spins)
        vectors = {row["family"]: payload["spins"][row["family"]] for row in eval_rows}
        probes[name] = {
            "real": ridge_probe(eval_rows, vectors, False)["mae_deg"],
            "shuffled_azimuth": ridge_probe(eval_rows, vectors, True)["mae_deg"],
        }
    for name in ("equivariant", "split_control"):
        for slot in ("identity", "viewpoint"):
            means, rows = mean_geometry(eval_rows, diagnostics[name][slot])
            per_method[f"{name}_{slot}"] = {"means": means, "rows": rows}
    names = ["frozen", "frozen_5view", "proposed", "equivariant", "split_control"]
    contrasts = {}
    for right in names:
        if right == "frozen":
            continue
        contrasts[f"{right}_minus_frozen"] = {
            key: paired(eval_rows, per_method["frozen"]["rows"], per_method[right]["rows"], key)
            for key in ("d5", "turning_deg", "extrap_gain", "cosine_90")
        }
    contrasts["equivariant_minus_split_control"] = {
        key: paired(eval_rows, per_method["split_control"]["rows"], per_method["equivariant"]["rows"], key)
        for key in ("d5", "turning_deg", "extrap_gain", "cosine_90")
    }
    contrasts["equivariant_identity_minus_frozen"] = {
        "turning_deg": paired(eval_rows, per_method["frozen"]["rows"], per_method["equivariant_identity"]["rows"], "turning_deg")
    }
    retrieval_means = {}
    retrieval_delta = {}
    for name in names:
        retrieval_means[name] = {
            "map": float(np.mean([retrievals[name][row["family"]]["map"] for row in eval_rows])),
            "recall_at_1": float(np.mean([retrievals[name][row["family"]]["recall_at_1"] for row in eval_rows])),
        }
    for name in names:
        if name == "frozen":
            continue
        retrieval_delta[f"{name}_minus_frozen"] = {
            metric: family_mean_delta(
                np.asarray([retrievals["frozen"][row["family"]][metric] for row in eval_rows]),
                np.asarray([retrievals[name][row["family"]][metric] for row in eval_rows]),
                [row["family"] for row in eval_rows],
                np.random.default_rng(SEED),
            )
            for metric in ("map", "recall_at_1")
        }
    banks = {}
    for name in names:
        stacked = np.concatenate([methods[name]["spins"][row["family"]] for row in eval_rows])
        banks[name] = collapse_stats(stacked)
    turning = contrasts["equivariant_minus_frozen"]["turning_deg"]
    extrap = contrasts["equivariant_minus_frozen"]["extrap_gain"]
    against_control = contrasts["equivariant_minus_split_control"]["turning_deg"]
    identity_turning = contrasts["equivariant_identity_minus_frozen"]["turning_deg"]
    retrieval_map = retrieval_delta["equivariant_minus_frozen"]["map"]
    reasons = []
    if not (turning["point"] <= -10.0 and turning["entirely_negative"]):
        reasons.append("turning")
    if not (extrap["point"] > 0.0 and extrap["entirely_positive"]):
        reasons.append("extrapolation")
    if not against_control["entirely_negative"]:
        reasons.append("not_better_than_control")
    if probes["equivariant"]["real"] > probes["frozen"]["real"]:
        reasons.append("viewpoint")
    if retrieval_map["entirely_negative"] or retrieval_delta["equivariant_minus_frozen"]["recall_at_1"]["entirely_negative"]:
        reasons.append("retrieval")
    if identity_turning["point"] <= -10.0:
        reasons.append("identity_only_smoothing")
    if per_method["equivariant"]["means"]["d5"] < 0.002:
        reasons.append("collapsed_step")
    if banks["equivariant"].get("collapsed"):
        reasons.append("collapsed_rank")
    report = {
        "training": True,
        "official_eval": False,
        "test_or_davis": False,
        "selection_json_updated": False,
        "steps": STEPS,
        "view_energy": VIEW_ENERGY,
        "eval_families": EVAL_COUNT,
        "train_families": TRAIN_COUNT,
        "catalog_queries": len(catalog),
        "means": {name: per_method[name]["means"] for name in list(per_method)},
        "retrieval": retrieval_means,
        "retrieval_delta": retrieval_delta,
        "viewpoint_probe_mae_deg": probes,
        "rank_variance": banks,
        "contrasts": contrasts,
        "passed": not reasons,
        "reasons": reasons,
        "seconds": time.perf_counter() - started,
    }
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection:
        raise RuntimeError("selection.json changed")
    write_json(OUT / "report.json", report)
    progress("done", passed=report["passed"], reasons=reasons)


if __name__ == "__main__":
    main()
