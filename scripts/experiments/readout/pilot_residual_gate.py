"""One 500-step content-conditioned residual gate.

The formula and the Go / stop rules are read from protocol.json, which was
written before this run. Holdout is scored after training and is not used to
change the step count, learning rate, or loss. Official ABO validation,
CORe50, and DAVIS are not read.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pilot_catalog_adapter import (  # noqa: E402
    SELECTION,
    apply_adapter,
    geometry,
    load_split,
    retrieval,
    subset,
    unit_rows,
)
from smoothie.engine.catalog_rank import masked_max_cosine  # noqa: E402
from smoothie.engine.feature_scale import TEMPERATURE  # noqa: E402
from smoothie.engine.masked_center import MOVING_AVERAGE, apply_five, window_neighbors  # noqa: E402
from smoothie.models.residual_adapter import ResidualAdapter  # noqa: E402
from smoothie.models.residual_gate import BIAS_INIT, RANK, ResidualGate  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "residual_gate"
PROTOCOL = OUT / "protocol.json"
ADAPTER_CHECKPOINT = ROOT / "outputs" / "smoothie_analysis" / "catalog_adapter" / "checkpoint_00500.pt"
STEPS = 500
SMOKE_STEPS = 5
BATCH = 64
SEED = 0
LR = 1e-3
WEIGHT_DECAY = 0.01
RETAINED = 0.70
STRUCTURE = 0.90
BOOTSTRAP = 2000


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def locked_protocol() -> dict:
    protocol = json.loads(PROTOCOL.read_text())
    if protocol["formula"]["gate"].find("b starts at -4") < 0:
        raise RuntimeError("protocol gate formula was changed")
    if protocol["optimizer"]["steps"] != STEPS or protocol["optimizer"]["lr"] != LR:
        raise RuntimeError("protocol optimizer does not match the locked run")
    if protocol["go"]["smoothness"].find("0.70") < 0 or protocol["go"]["uncertainty"].find("2000") < 0:
        raise RuntimeError("protocol success rule was changed")
    if protocol["data"]["holdout_used_for_training_or_selection"] or protocol["data"]["official_datasets"]:
        raise RuntimeError("protocol no longer keeps holdout and official data out")
    if abs(BIAS_INIT + 4.0) > 0 or RANK != 8 or abs(TEMPERATURE - 0.1) > 0:
        raise RuntimeError("gate constants do not match the locked formula")
    return protocol


def window_rows(features: np.ndarray, spins, azimuths, closed) -> dict:
    normalized = unit_rows(features)
    by_spin: dict[str, dict[int, np.ndarray]] = defaultdict(dict)
    for vector, spin_id, azimuth in zip(normalized, spins, azimuths):
        by_spin[spin_id][int(azimuth)] = vector
    rows = []
    for spin_id, frames in by_spin.items():
        available = set(frames)
        for azimuth, vector in frames.items():
            neighbors = window_neighbors(azimuth, closed[spin_id], available)
            if neighbors is None:
                continue
            stacked = np.stack([frames[item] for item in neighbors])
            smooth = np.asarray(apply_five(vector, stacked, MOVING_AVERAGE), dtype=np.float32)
            rows.append((spin_id, int(azimuth), np.asarray(vector, dtype=np.float32), smooth))
    rows.sort(key=lambda item: (item[0], item[1]))
    if not rows:
        raise RuntimeError("no complete MA-5 window")
    return {
        "spin": [item[0] for item in rows],
        "azimuth": [item[1] for item in rows],
        "frozen": np.stack([item[2] for item in rows]),
        "smooth": np.stack([item[3] for item in rows]),
    }


def families_for(spins, families) -> list[str]:
    found = {}
    for spin_id, family in zip(spins, families):
        found.setdefault(spin_id, family)
    return found


def prepare_split(rows, closed) -> dict:
    windows = window_rows(rows["gallery"], rows["gallery_spin"], rows["gallery_azimuth"], closed)
    family = families_for(rows["gallery_spin"], rows["gallery_family"])
    windows["family"] = [family[spin_id] for spin_id in windows["spin"]]
    windows["query"] = unit_rows(rows["query"]).astype(np.float32)
    windows["query_spin"] = rows["query_spin"]
    windows["query_family"] = rows["query_family"]
    return windows


def ranking_loss(query, own, gallery, allowed, own_mask):
    positive = (query.unsqueeze(1) * own).sum(dim=-1).masked_fill(~own_mask, -2.0).max(dim=1).values
    negative = masked_max_cosine(query, gallery, allowed)
    loss = F.softplus(-(positive - negative) / TEMPERATURE).mean()
    return loss, positive, negative


def training_batch(split_rows, device: torch.device):
    query = torch.from_numpy(split_rows["query"]).to(device)
    frozen = torch.from_numpy(split_rows["frozen"]).to(device)
    smooth = torch.from_numpy(split_rows["smooth"]).to(device)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, spin_id in enumerate(split_rows["spin"]):
        groups[spin_id].append(index)
    width = max(len(indexes) for indexes in groups.values())
    index = torch.zeros(len(split_rows["query_spin"]), width, dtype=torch.long, device=device)
    mask = torch.zeros(len(split_rows["query_spin"]), width, dtype=torch.bool, device=device)
    for row, spin_id in enumerate(split_rows["query_spin"]):
        found = groups.get(spin_id)
        if not found:
            raise RuntimeError(f"{spin_id} has no MA-5 window")
        index[row, : len(found)] = torch.tensor(found, device=device)
        mask[row, : len(found)] = True
    codes = {family: number for number, family in enumerate(sorted(set(split_rows["family"])))}
    query_family = torch.tensor([codes[family] for family in split_rows["query_family"]], device=device)
    gallery_family = torch.tensor([codes[family] for family in split_rows["family"]], device=device)
    allowed = gallery_family.unsqueeze(0) != query_family.unsqueeze(1)
    return query, frozen, smooth, index, mask, allowed


def run_steps(model, tensors, steps: int, seed: int, desc: str, history: list | None) -> None:
    query, frozen, smooth, index, mask, allowed = tensors
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(seed)
    model.train()
    bar = tqdm(range(steps), desc=desc, unit="step", dynamic_ncols=True, mininterval=0.5)
    for step in bar:
        choice = rng.choice(query.shape[0], size=BATCH, replace=False)
        chosen = torch.as_tensor(choice, device=query.device, dtype=torch.long)
        restored, opened = model(smooth, frozen)
        own = restored[index[chosen]]
        loss, positive, negative = ranking_loss(query[chosen], own, restored, allowed[chosen], mask[chosen])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        row = {
            "step": step + 1,
            "loss": float(loss.detach()),
            "margin_mean": float((positive - negative).detach().mean()),
            "gate_mean": float(opened.detach().mean()),
            "gate_p90": float(torch.quantile(opened.detach().float(), 0.9)),
        }
        if history is not None:
            history.append(row)
        bar.set_postfix(loss=f"{row['loss']:.4f}", gate=f"{row['gate_mean']:.4f}")
    optimizer.zero_grad(set_to_none=True)


def apply_gate(model: ResidualGate, smooth: np.ndarray, frozen: np.ndarray, device: torch.device) -> tuple[np.ndarray, float]:
    model.eval()
    outputs = []
    opened = []
    source_s = torch.from_numpy(np.asarray(smooth, dtype=np.float32))
    source_f = torch.from_numpy(np.asarray(frozen, dtype=np.float32))
    with torch.no_grad():
        for start in range(0, len(source_s), 4096):
            restored, gate = model(source_s[start : start + 4096].to(device), source_f[start : start + 4096].to(device))
            outputs.append(restored.cpu())
            opened.append(gate.cpu())
    gate_value = torch.cat(opened)
    return torch.cat(outputs).numpy(), float(gate_value.mean())


def per_query(query, gallery, query_spin, gallery_spin, query_family, gallery_family):
    scores = retrieval(query, gallery, query_spin, gallery_spin, query_family, gallery_family)
    query = unit_rows(query)
    gallery = unit_rows(gallery)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, spin_id in enumerate(gallery_spin):
        groups[spin_id].append(index)
    banks = {spin_id: gallery[indexes] for spin_id, indexes in groups.items()}
    average_precision = []
    hits = []
    for index, spin_id in enumerate(query_spin):
        family = query_family[index]
        vector = query[index]
        own = float((banks[spin_id] @ vector).max())
        ranked = [own]
        for other, bank in banks.items():
            if other == spin_id or gallery_family[groups[other][0]] == family:
                continue
            ranked.append(float((bank @ vector).max()))
        ahead = sum(score > own for score in ranked)
        average_precision.append(1.0 / (ahead + 1))
        hits.append(ahead == 0)
    return scores, np.asarray(average_precision, dtype=np.float64), np.asarray(hits, dtype=np.float64)


def interval(left: np.ndarray, right: np.ndarray, rng: np.random.Generator) -> dict:
    draw = rng.integers(0, len(left), size=(BOOTSTRAP, len(left)))
    delta = right[draw].mean(axis=1) - left[draw].mean(axis=1)
    low, high = np.quantile(delta, [0.025, 0.975])
    return {
        "point": float(right.mean() - left.mean()),
        "ci95": [float(low), float(high)],
        "entirely_positive": bool(low > 0.0),
    }


def smoke(device, tensors) -> dict:
    model = ResidualGate().to(device)
    with torch.no_grad():
        restored, opened = model(tensors[2][:32], tensors[1][:32])
        content = F.normalize(tensors[2][:32], dim=-1)
    cosine = float((restored * content).sum(dim=-1).min())
    if cosine <= 0.999 or not torch.isfinite(restored).all():
        raise RuntimeError("gate does not start at MA-5")
    before_weight = model.up.weight.detach().clone()
    before_bias = model.up.bias.detach().clone()
    run_steps(model, tensors, SMOKE_STEPS, seed=SEED + 1, desc="smoke", history=None)
    if torch.equal(before_weight, model.up.weight.detach()) and torch.equal(before_bias, model.up.bias.detach()):
        raise RuntimeError("AdamW smoke did not update the gate")
    with torch.no_grad():
        restored, opened = model(tensors[2][:64], tensors[1][:64])
    if not torch.isfinite(restored).all() or not torch.all((opened > 0) & (opened < 1)):
        raise RuntimeError("smoke output left the unit residual segment")
    result = {"steps": SMOKE_STEPS, "init_cosine_to_ma5_min": cosine, "updated": True, "bounded": True}
    del model
    torch.cuda.empty_cache()
    return result


def main() -> None:
    started = time.time()
    protocol = locked_protocol()
    protocol_mtime = PROTOCOL.stat().st_mtime
    selection_mtime = SELECTION.stat().st_mtime
    adapter_mtime = ADAPTER_CHECKPOINT.stat().st_mtime
    data = load_split()
    fit = prepare_split(subset(data, "fit"), data["closed"])
    hold = prepare_split(subset(data, "holdout"), data["closed"])
    if len(fit["query_spin"]) != 735 or len(hold["query_spin"]) != 173:
        raise RuntimeError("fit or holdout query count changed")
    if set(fit["query_spin"]) & set(hold["query_spin"]):
        raise RuntimeError("a spin is in both fit and holdout")
    full_hold = subset(data, "holdout")
    saved = json.loads((ROOT / "outputs/smoothie_analysis/catalog_spin/pilot_baseline.json").read_text())["holdout"]["retrieval"]
    check = retrieval(
        full_hold["query"],
        full_hold["gallery"],
        full_hold["query_spin"],
        full_hold["gallery_spin"],
        full_hold["query_family"],
        full_hold["gallery_family"],
    )
    if abs(check["error_rate"] - saved["error_rate"]) > 1e-5:
        raise RuntimeError("frozen holdout cache does not match the saved baseline")

    device = torch.device("cuda:0")
    tensors = training_batch(fit, device)
    smoke_result = smoke(device, tensors)
    model = ResidualGate().to(device)
    history: list[dict] = []
    run_steps(model, tensors, STEPS, seed=SEED, desc="residual-gate", history=history)
    with (OUT / "history.jsonl").open("w") as handle:
        for row in history:
            handle.write(json.dumps(row) + "\n")
    torch.save({"gate": model.state_dict(), "steps": STEPS, "rank": RANK, "bias_init": BIAS_INIT}, OUT / "checkpoint_00500.pt")

    adapter = ResidualAdapter().to(device)
    adapter.load_state_dict(torch.load(ADAPTER_CHECKPOINT, map_location=device)["adapter"])
    adapter.eval()
    hold_raw = subset(data, "holdout")
    adapted_gallery = apply_adapter(adapter, hold_raw["gallery"], device)
    adapted_query = apply_adapter(adapter, hold_raw["query"], device)
    hybrid_rows = window_rows(adapted_gallery, hold_raw["gallery_spin"], hold_raw["gallery_azimuth"], data["closed"])
    if hybrid_rows["spin"] != hold["spin"] or hybrid_rows["azimuth"] != hold["azimuth"]:
        raise RuntimeError("hybrid windows do not match the frozen windows")
    gated, gate_mean = apply_gate(model, hold["smooth"], hold["frozen"], device)

    methods = {
        "frozen": (hold["query"], hold["frozen"]),
        "ma5": (hold["query"], hold["smooth"]),
        "adapter_ma5": (adapted_query, hybrid_rows["smooth"]),
        "gate": (hold["query"], gated),
    }
    retrievals = {}
    curves = {}
    for name, (query, gallery) in methods.items():
        summary, average_precision, hits = per_query(
            query, gallery, hold["query_spin"], hold["spin"], hold["query_family"], hold["family"]
        )
        retrievals[name] = summary
        curves[name] = (average_precision, hits)
    geometries = {}
    for name, gallery in (
        ("frozen", hold["frozen"]),
        ("ma5", hold["smooth"]),
        ("adapter_ma5", hybrid_rows["smooth"]),
        ("gate", gated),
    ):
        geometries[name] = geometry(gallery, hold["spin"], hold["azimuth"], hold["family"], data["closed"])

    frozen_d5 = geometries["frozen"]["d5"]["mean"]
    ma5_d5 = geometries["ma5"]["d5"]["mean"]
    gate_d5 = geometries["gate"]["d5"]["mean"]
    if not ma5_d5 < frozen_d5:
        raise RuntimeError("MA-5 did not reduce holdout D(5°)")
    retained = (frozen_d5 - gate_d5) / (frozen_d5 - ma5_d5)
    smooth_ok = bool(retained >= RETAINED and gate_d5 < frozen_d5)
    point_ok = all(
        retrievals["gate"][key] > retrievals[baseline][key]
        for baseline in ("ma5", "adapter_ma5")
        for key in ("mAP", "recall_at_1")
    )
    structure_ok = (
        geometries["gate"]["normalized_effective_rank"] >= STRUCTURE * geometries["frozen"]["normalized_effective_rank"]
        and geometries["gate"]["mean_variance"] >= STRUCTURE * geometries["frozen"]["mean_variance"]
    )
    rng = np.random.default_rng(SEED)
    uncertainty = {
        "map_versus_ma5": interval(curves["ma5"][0], curves["gate"][0], rng),
        "map_versus_adapter_ma5": interval(curves["adapter_ma5"][0], curves["gate"][0], rng),
        "recall_versus_ma5": interval(curves["ma5"][1], curves["gate"][1], rng),
        "recall_versus_adapter_ma5": interval(curves["adapter_ma5"][1], curves["gate"][1], rng),
    }
    uncertainty_ok = uncertainty["map_versus_ma5"]["entirely_positive"] and uncertainty["map_versus_adapter_ma5"]["entirely_positive"]
    continue_verification = bool(smooth_ok and point_ok and structure_ok and uncertainty_ok)
    if SELECTION.stat().st_mtime != selection_mtime or ADAPTER_CHECKPOINT.stat().st_mtime != adapter_mtime:
        raise RuntimeError("an existing checkpoint or selection.json was modified")
    if PROTOCOL.stat().st_mtime != protocol_mtime:
        raise RuntimeError("protocol.json changed during the run")
    comparison = {
        "protocol": "outputs/smoothie_analysis/residual_gate/protocol.json",
        "smoke": smoke_result,
        "holdout_views": len(hold["spin"]),
        "holdout_retrieval": retrievals,
        "holdout_geometry": geometries,
        "retained_ma5_d5_fraction": retained,
        "gate_mean": gate_mean,
        "final_gate_mean_train": history[-1]["gate_mean"],
        "final_loss": history[-1]["loss"],
        "smooth_ok": smooth_ok,
        "retrieval_point_ok": point_ok,
        "structure_ok": structure_ok,
        "uncertainty": uncertainty,
        "uncertainty_ok": uncertainty_ok,
        "continue_verification": continue_verification,
        "verdict": "go" if continue_verification else "no_go",
        "elapsed_sec": time.time() - started,
    }
    write_json(OUT / "comparison.json", comparison)
    (OUT / "report.md").write_text(report(comparison))
    print(
        json.dumps(
            {
                "verdict": comparison["verdict"],
                "retained_ma5_d5_fraction": retained,
                "smooth_ok": smooth_ok,
                "retrieval_point_ok": point_ok,
                "structure_ok": structure_ok,
                "uncertainty_ok": uncertainty_ok,
                "gate_mean": gate_mean,
            },
            indent=2,
        )
    )


def report(comparison: dict) -> str:
    retrievals = comparison["holdout_retrieval"]
    geometries = comparison["holdout_geometry"]
    lines = [
        "# Discriminative residual gate",
        "",
        "Criteria were locked in protocol.json before the 500 updates.",
        "",
        "| | D(5°) | D(20°) | D(90°) | rank | variance | mAP | R@1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("frozen", "ma5", "adapter_ma5", "gate"):
        item = geometries[name]
        score = retrievals[name]
        lines.append(
            f"| {name} | {item['d5']['mean']:.6f} | {item['d20']['mean']:.6f} | {item['d90']['mean']:.6f} | "
            f"{item['normalized_effective_rank']:.6f} | {item['mean_variance']:.6g} | {score['mAP']:.4f} | {score['recall_at_1']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"MA-5 D(5°) fraction retained: {comparison['retained_ma5_d5_fraction']:.4f}.",
            f"Holdout gate mean: {comparison['gate_mean']:.4f}.",
            f"Verdict: {comparison['verdict']}.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
