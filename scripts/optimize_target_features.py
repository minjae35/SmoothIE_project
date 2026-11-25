"""Optimize cached Proposed features directly. No network update.

The variables are the 768-d vectors of the internal-dev spins. Success is the
locked protocol on all 1,199 windows. A passing point is an existence check
on this cache, not a trained predictor.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import choose_families, family_rows, load_pair_table  # noqa: E402
from eval_fourier_proposed import contrast, family_scores  # noqa: E402
from eval_temporal_cache import load_proposed  # noqa: E402
from pilot_second_order import TERTILES, collect_windows, column, preservation_point, ratio_upper, structure_report  # noqa: E402
from smoothie.data.abo import NEAR_STATIC, ROI_AZIMUTHS  # noqa: E402
from smoothie.engine.constrained_update import cross_family_cosine, family_means  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "target_features"
CACHE = ROOT / "outputs" / "smoothie_analysis" / "vjepa_b" / "features.npz"
PROTOCOL = ROOT / "outputs" / "smoothie_analysis" / "metric_validity" / "protocol.json"
SELECTION = ROOT / "outputs" / "smoothie_train" / "selection.json"
BUDGET_SECONDS = 25 * 60
LR = 1e-4
GATE_WEIGHT = 1000.0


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


def angle(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left_norm = left.norm(dim=-1).clamp_min(1e-6)
    right_norm = right.norm(dim=-1).clamp_min(1e-6)
    dot = (left * right).sum(dim=-1)
    sine = torch.sqrt((left_norm * right_norm).square() - dot.square().clamp_min(0.0))
    return torch.atan2(sine, dot)


def rank_and_variance(unit: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flat = unit.reshape(-1, unit.shape[-1])
    centered = flat - flat.mean(dim=0, keepdim=True)
    covariance = (centered.T @ centered) / (flat.shape[0] - 1)
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0.0)
    largest = eigenvalues.max()
    eigenvalues = torch.where(eigenvalues < 1e-8 * largest, torch.zeros_like(eigenvalues), eigenvalues)
    weight = eigenvalues.sum().clamp_min(1e-12)
    probability = eigenvalues / weight
    entropy = torch.where(eigenvalues > 0, -(probability * probability.clamp_min(1e-30).log()), torch.zeros_like(probability)).sum()
    return entropy.exp() / flat.shape[-1], weight / flat.shape[-1]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    selection_before = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    confirmation = set(json.loads(PROTOCOL.read_text())["protocol"]["confirmation_split"]["families"])
    rows = family_rows(choose_families()["internal_dev"])
    if {row["family"] for row in rows} & confirmation:
        raise RuntimeError("internal-dev overlaps the confirmation split")
    proposed = load_proposed()
    spins = [row["spin_id"] for row in rows]
    spin_index = {spin: index for index, spin in enumerate(spins)}
    edges = json.loads(Path(TERTILES).read_text())["edges"]
    low, high = float(edges["small_max"]), float(edges["moderate_max"])
    pairs = load_pair_table(set(spins))
    windows = collect_windows(rows, pairs, low, high)
    if len(windows) != 1199:
        raise RuntimeError(f"locked window count changed: {len(windows)}")
    base = np.stack([[proposed[(spin, azimuth)] for azimuth in range(72)] for spin in spins]).astype(np.float32)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    reference = torch.tensor(base, device=device)
    raw = torch.nn.Parameter(reference.clone())
    window_index = torch.tensor(
        [[spin_index[window["spin_id"]] * 72 + int(slot) for slot in window["slots"][:5]] for window in windows],
        device=device,
        dtype=torch.long,
    )
    small_pairs = []
    long_pairs = []
    for row in rows:
        spin = row["spin_id"]
        for (left, right), pair in pairs[spin].items():
            if left in ROI_AZIMUTHS or right in ROI_AZIMUTHS:
                continue
            change = float(pair["change"])
            if not (NEAR_STATIC < change <= low):
                continue
            small_pairs.append((spin_index[spin], spin_index[spin] * 72 + left, spin_index[spin] * 72 + right))
        for azimuth in range(72):
            other = (azimuth + 18) % 72
            if azimuth in ROI_AZIMUTHS or other in ROI_AZIMUTHS:
                continue
            long_pairs.append((spin_index[spin] * 72 + azimuth, spin_index[spin] * 72 + other))
    small_index = torch.tensor(small_pairs, device=device, dtype=torch.long)
    family_names = [row["family"] for row in rows]
    long_index = torch.tensor(long_pairs, device=device, dtype=torch.long)
    payload = np.load(CACHE, allow_pickle=True)
    frozen = {
        (str(spin), int(azimuth)): np.asarray(vector, dtype=np.float64)
        for spin, azimuth, vector in zip(payload["spins"], payload["azimuths"], payload["frozen_cls"])
        if str(spin) in spin_index
    }
    proposed_table = {(spin, azimuth): base[spin_index[spin], azimuth] for spin in spins for azimuth in range(72)}
    proposed_structure = structure_report(proposed_table, rows, pairs, low, high)
    frozen_structure = structure_report(frozen, rows, pairs, low, high)
    frozen_rank = frozen_structure["rank"]["normalized_effective_rank"]
    frozen_variance = frozen_structure["rank"]["mean_variance"]
    frozen_d90 = float(np.mean([row["d90"] for row in frozen_structure["distances"].values()]))
    proposed_within = float(np.mean(list(proposed_structure["within_family_variance"].values())))
    proposed_cross = cross_family_cosine(family_means(proposed_table, rows))

    def unit_of(parameter: torch.Tensor) -> torch.Tensor:
        return F.normalize(parameter, dim=-1)

    row_family = {row["family"]: index for index, row in enumerate(rows)}
    family_index = torch.tensor([row_family[window["family"]] for window in windows], device=device, dtype=torch.long)
    family_weight = (1.0 / torch.bincount(family_index).float()[family_index]) / len(row_family)
    with torch.no_grad():
        proposed_points = unit_of(reference).reshape(-1, 768)[window_index]
        proposed_coarse = angle(proposed_points[:, 2] - proposed_points[:, 0], proposed_points[:, 4] - proposed_points[:, 2])
    proposed_d5 = torch.tensor([proposed_structure["distances"][family]["d5"] for family in family_names], device=device)
    proposed_p95 = torch.tensor([proposed_structure["distances"][family]["p95"] for family in family_names], device=device)

    def family_mean(values: torch.Tensor) -> torch.Tensor:
        return (values * family_weight).sum()

    def b_terms(unit: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        points = unit.reshape(-1, 768)[window_index]
        chords = points[:, 1:] - points[:, :-1]
        fine = angle(chords[:, 1], chords[:, 2])
        coarse = angle(points[:, 2] - points[:, 0], points[:, 4] - points[:, 2])
        excess = family_mean(torch.relu(fine - 0.5 * coarse))
        paired = family_mean(torch.relu(fine - 0.5 * proposed_coarse))
        lengths = chords.norm(dim=-1).clamp_min(1e-6)
        jerk = family_mean((lengths.log()[:, 2:] - 2 * lengths.log()[:, 1:-1] + lengths.log()[:, :-2]).abs().mean(dim=-1))
        floor = torch.relu(1e-4 - lengths).mean()
        return excess, paired, jerk, floor

    with torch.no_grad():
        start_excess, start_paired, start_jerk, _floor = b_terms(unit_of(raw))
    optimizer = torch.optim.Adam([raw], lr=LR)
    upper_index = torch.triu_indices(len(spins), len(spins), offset=1, device=device)
    with torch.no_grad():
        proposed_means = F.normalize(unit_of(reference).mean(dim=1), dim=-1)
        proposed_cross_tensor = (proposed_means @ proposed_means.T)[upper_index[0], upper_index[1]].mean()
        proposed_within_mean = (reference - reference.mean(dim=1, keepdim=True)).square().sum(dim=-1).mean()

    def objective() -> torch.Tensor:
        unit = unit_of(raw)
        excess, paired, jerk, floor = b_terms(unit)
        flat = unit.reshape(-1, 768)
        small_distance = 1.0 - (flat[small_index[:, 1]] * flat[small_index[:, 2]]).sum(dim=-1)
        spin_of = small_index[:, 0]
        sums = torch.zeros(len(spins), device=device).scatter_add(0, spin_of, small_distance)
        counts = torch.zeros(len(spins), device=device).scatter_add(0, spin_of, torch.ones_like(small_distance))
        d5_ratio = (sums / counts.clamp_min(1.0)) / proposed_d5
        p95_ratio = torch.stack([torch.quantile(small_distance[spin_of == spin_id], 0.95) for spin_id in range(len(spins))]) / proposed_p95
        long_distance = 1.0 - (flat[long_index[:, 0]] * flat[long_index[:, 1]]).sum(dim=-1)
        long_spin = long_index[:, 0] // 72
        long_sums = torch.zeros(len(spins), device=device).scatter_add(0, long_spin, long_distance)
        long_counts = torch.zeros(len(spins), device=device).scatter_add(0, long_spin, torch.ones_like(long_distance))
        d90_ratio = (long_sums / long_counts.clamp_min(1.0)).mean() / frozen_d90
        within_ratio = (unit - unit.mean(dim=1, keepdim=True)).square().sum(dim=-1).mean() / proposed_within_mean
        means = F.normalize(unit.mean(dim=1), dim=-1)
        cross = (means @ means.T)[upper_index[0], upper_index[1]].mean()
        current_rank, current_variance = rank_and_variance(unit)
        penalties = [
            torch.relu(d5_ratio - 1.02).mean(),
            torch.relu(p95_ratio - 1.02).mean(),
            torch.relu(0.90 * frozen_rank - current_rank),
            torch.relu(0.90 * frozen_variance - current_variance),
            torch.relu(0.90 - d90_ratio) + torch.relu(d90_ratio - 1.10),
            torch.relu(0.90 - within_ratio),
            torch.relu((cross - proposed_cross_tensor).abs() - 0.02),
            floor,
        ]
        smoothness = excess / start_excess + paired / start_paired + jerk / start_jerk
        return smoothness + GATE_WEIGHT * torch.stack(penalties).square().sum()

    def evaluate(parameter: torch.Tensor) -> dict:
        array = F.normalize(parameter.detach(), dim=-1).cpu().numpy()
        table = {(spin, azimuth): array[index, azimuth] for index, spin in enumerate(spins) for azimuth in range(72)}
        structure = structure_report(table, rows, pairs, low, high)
        current = family_scores(proposed_table, table, windows, lambda _window: True)
        baseline = family_scores(proposed_table, proposed_table, windows, lambda _window: True)

        def col(scored, key):
            return {family: values[key] for family, values in scored.items()}

        direction = {
            "excess": contrast(col(baseline, "excess"), col(current, "excess")),
            "paired": contrast(col(baseline, "paired"), col(current, "paired")),
            "jerk": contrast(col(baseline, "jerk"), col(current, "jerk")),
        }
        d5 = ratio_upper(column(proposed_structure["distances"], "d5"), column(structure["distances"], "d5"))
        p95 = ratio_upper(column(proposed_structure["distances"], "p95"), column(structure["distances"], "p95"))
        preservation = preservation_point(structure, proposed_structure, frozen_structure)
        cross_now = cross_family_cosine(family_means(table, rows))
        below_tau = float(np.mean([row["below_tau"] for row in current.values()]))
        cross_delta = cross_now - proposed_cross
        passed = bool(
            d5["upper95_one_sided"] <= 1.02
            and p95["upper95_one_sided"] <= 1.02
            and direction["excess"]["passes_10"]
            and direction["paired"]["passes_10"]
            and direction["jerk"]["passes_10"]
            and preservation["passed"]
            and abs(cross_delta) <= 0.02
            and sum(row["n"] for row in current.values()) == 1199
        )
        return {
            "windows_scored": int(sum(row["n"] for row in current.values())),
            "d5": d5,
            "p95": p95,
            "direction": direction,
            "preservation": preservation,
            "cross_cosine": cross_now,
            "cross_delta": cross_delta,
            "below_tau": below_tau,
            "passed": passed,
        }

    def compact(score: dict) -> dict:
        return {
            "step": score["step"],
            "passed": score["passed"],
            "windows": score["windows_scored"],
            "d5": round(score["d5"]["point"], 4),
            "d5_upper": round(score["d5"]["upper95_one_sided"], 4),
            "p95_upper": round(score["p95"]["upper95_one_sided"], 4),
            "excess": round(score["direction"]["excess"]["relative"], 4),
            "excess_hi": round(score["direction"]["excess"]["ci95"][1], 4),
            "paired": round(score["direction"]["paired"]["relative"], 4),
            "paired_hi": round(score["direction"]["paired"]["ci95"][1], 4),
            "jerk": round(score["direction"]["jerk"]["relative"], 4),
            "jerk_hi": round(score["direction"]["jerk"]["ci95"][1], 4),
            "rank": round(score["preservation"]["rank_ratio"], 4),
            "variance": round(score["preservation"]["variance_ratio"], 4),
            "d90": round(score["preservation"]["d90_ratio"], 4),
            "within": round(score["preservation"]["within_ratio"], 4),
            "cross_delta": round(score["cross_delta"], 5),
            "below_tau": round(score["below_tau"], 4),
        }

    history = []
    secured = None

    def record(parameter: torch.Tensor, step_id: int, loss_value: float | None) -> dict:
        score = evaluate(parameter)
        score["step"] = step_id
        score["loss"] = loss_value
        score["seconds"] = time.perf_counter() - started
        history.append(score)
        print(json.dumps(compact(score)), flush=True)
        return score

    record(raw, 0, None)
    step = 0
    while time.perf_counter() - started < BUDGET_SECONDS and step < 4000:
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([raw], 1.0)
        optimizer.step()
        step += 1
        if step % 100 == 0:
            score = record(raw, step, float(loss.detach()))
            if score["passed"]:
                secured = score
                torch.save(F.normalize(raw.detach(), dim=-1).cpu(), OUT / "target.pt")
                break
    report = {
        "method": "direct optimization of cached 768-d Proposed features",
        "network_trained": False,
        "cache": "internal-dev Proposed CLS",
        "confirmation_families_scored": False,
        "steps": step,
        "seconds": time.perf_counter() - started,
        "target_secured": bool(secured and secured["passed"]),
        "secured_point": secured,
        "history": history,
    }
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection_before:
        raise RuntimeError("selection.json changed")
    write_json(OUT / "report.json", report)
    print(json.dumps({"secured": report["target_secured"], "steps": step, "seconds": round(report["seconds"], 1)}), flush=True)


if __name__ == "__main__":
    main()
