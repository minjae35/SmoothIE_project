"""250-step Control and Candidate run for the instance-aware A+B design.

Control minimizes the preservation loss. The candidate adds the A+B hinge.
Both start from Proposed, update the last four blocks and the final norm, and
stop at 250 steps. This does not read a downstream label or loss.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_anchor_motion import (  # noqa: E402
    PROPOSED_SHA,
    choose_families,
    encode_list,
    family_rows,
    load_pair_table,
    sha256,
)
from distill_target_features import score_candidate  # noqa: E402
from eval_fourier_proposed import contrast, family_scores  # noqa: E402
from pilot_second_order import (  # noqa: E402
    column,
    preservation_point,
    ratio_upper,
    structure_report,
    window_vector,
)
from pilot_smooth_distill import BlockStudent  # noqa: E402
from pilot_whole_partial import SELECTION, frame_path, official_crop  # noqa: E402
from smoothie.data.abo import NEAR_STATIC, ROI_AZIMUTHS  # noqa: E402
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.metrics.trajectory import chord_angle_deg, log_speed_jerk, window_scores  # noqa: E402
from smoothie.models.smoothie import FROZEN_BLOCKS, load_dinov2_vitb14, normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "instance_aware"
DISTILL = ROOT / "outputs" / "smoothie_analysis" / "smooth_distill"
CATALOG = ROOT / "outputs" / "smoothie_train" / "pair_catalog.json"
SPATIAL = ROOT / "outputs" / "smoothie_analysis" / "spatial_readout" / "split_manifest.json"
OLD = ROOT / "outputs" / "smoothie_analysis" / "masked_center" / "manifest.json"
README = ROOT / "README.md"
OPEN_BLOCKS = 8
STEPS = 250
BATCH = 16
PRESERVE = 128
LR = 1e-5
BETAS = (0.9, 0.999)
EPS = 1e-8
WEIGHT_DECAY = 0.05
CLIP = 1.0
SEED = 0
DIM = 768
CHECK_STEPS = (50, 100, 250)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_plain(payload), indent=2) + "\n")


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def progress(stage: str, **extra) -> None:
    payload = {"stage": stage, **extra}
    write_json(OUT / "progress.json", payload)
    print(json.dumps(payload), flush=True)


class FourBlockStudent(nn.Module):
    """Proposed initialization. The last four blocks and the final norm train."""

    def __init__(self):
        super().__init__()
        self.backbone = load_dinov2_vitb14()
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        for block in self.backbone.blocks[OPEN_BLOCKS:]:
            for parameter in block.parameters():
                parameter.requires_grad_(True)
        for parameter in self.backbone.norm.parameters():
            parameter.requires_grad_(True)
        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def load_proposed(self, state: dict[str, torch.Tensor]) -> None:
        own = dict(self.named_parameters())
        required = [name for name in own if name.startswith("backbone.blocks.10.") or name.startswith("backbone.blocks.11.") or name.startswith("backbone.norm.")]
        missing = [name for name in required if name not in state]
        if missing:
            raise RuntimeError(f"Proposed is missing weights: {missing[:4]}")
        for name, value in state.items():
            if name in own and own[name].requires_grad:
                own[name].data.copy_(value.to(own[name].device, dtype=own[name].dtype))

    def trainable(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]


def forward_cls(model: FourBlockStudent, images: torch.Tensor) -> torch.Tensor:
    tokens = model.backbone.prepare_tokens_with_masks(images)
    with torch.no_grad():
        for block in model.backbone.blocks[:OPEN_BLOCKS]:
            tokens = block(tokens)
    tokens = tokens.detach()
    for block in model.backbone.blocks[OPEN_BLOCKS:]:
        tokens = torch.utils.checkpoint.checkpoint(block, tokens, use_reentrant=False)
    tokens = model.backbone.norm(tokens)
    return F.normalize(tokens[:, 0].float(), dim=-1)


def encode_chunks(model, images: np.ndarray, device: torch.device, grad: bool) -> torch.Tensor:
    rows = []
    context = torch.enable_grad() if grad else torch.inference_mode()
    with context:
        for start in range(0, len(images), 64):
            batch = torch.from_numpy(np.ascontiguousarray(images[start : start + 64])).permute(0, 3, 1, 2)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                rows.append(forward_cls(model, normalize_uint8(batch, device)))
    return torch.cat(rows, dim=0)


def spectrum(unit: torch.Tensor) -> dict[str, torch.Tensor]:
    count = unit.shape[0]
    centered = unit.double() - unit.double().mean(dim=0, keepdim=True)
    pre = (centered.square().mean(dim=0) * (count / (count - 1))).mean()
    gram = centered @ centered.T / (count - 1)
    eigenvalues = torch.linalg.eigvalsh(gram)
    largest = eigenvalues[-1]
    mask = (eigenvalues >= 1e-8 * largest).to(eigenvalues.dtype).detach()
    clipped = eigenvalues * mask
    total = clipped.sum()
    probabilities = clipped / total.clamp_min(1e-30)
    positive = probabilities > 0
    entropy = -(probabilities[positive] * probabilities[positive].log()).sum()
    rank = entropy.exp() / DIM
    variance = total / DIM
    off = gram - torch.diag(torch.diagonal(gram))
    covariance = (DIM * off).square().sum() / DIM
    return {"pre_variance": pre, "rank": rank, "variance": variance, "covariance": covariance, "total": total}


def hinge_parts(rank, variance, d90, within, frozen_rank, frozen_variance, frozen_d90, proposed_within) -> dict[str, torch.Tensor]:
    ratio_rank = rank / frozen_rank
    ratio_variance = variance / frozen_variance
    ratio_d90 = d90 / frozen_d90
    ratio_within = within / proposed_within
    return {
        "rank": torch.relu(0.95 - ratio_rank),
        "variance": torch.relu(0.95 - ratio_variance),
        "d90_low": torch.relu(0.90 - ratio_d90),
        "d90_high": torch.relu(ratio_d90 - 1.10),
        "within": torch.relu(0.90 - ratio_within),
    }


def weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (values * weights).sum() / weights.sum()


def weighted_quantile(values: torch.Tensor, weights: torch.Tensor, keys: list[str], level: float) -> torch.Tensor:
    order = sorted(range(len(keys)), key=lambda index: (float(values[index].detach()), keys[index]))
    total = float(weights.detach().sum())
    covered = 0.0
    chosen = order[-1]
    for index in order:
        covered += float(weights[index].detach())
        if covered / total >= level:
            chosen = index
            break
    return values[chosen]


def angle_of(left: torch.Tensor, right: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    left_norm = left.norm(dim=-1)
    right_norm = right.norm(dim=-1)
    valid = (left_norm >= 1e-6) & (right_norm >= 1e-6)
    unit_left = left / left_norm.clamp_min(1e-12).unsqueeze(-1)
    unit_right = right / right_norm.clamp_min(1e-12).unsqueeze(-1)
    degrees = (360.0 / np.pi) * torch.atan2((unit_left - unit_right).norm(dim=-1), (unit_left + unit_right).norm(dim=-1))
    return degrees, valid


def build_pool() -> dict:
    spatial = json.loads(SPATIAL.read_text())
    old = json.loads(OLD.read_text())
    catalog = json.loads(CATALOG.read_text())
    eligible = sorted({row["family"] for row in spatial["train_rows"]} - set(old["holdout_families"]) - {row["family"] for row in spatial["hold_rows"]})
    if len(eligible) != 1171:
        raise RuntimeError(f"expected 1171 eligible families, found {len(eligible)}")
    order = [eligible[int(index)] for index in np.random.default_rng(SEED).permutation(len(eligible))]
    internal = set(order[:64])
    audit = set(order[256:])
    if set(json.loads((ROOT / "outputs/smoothie_analysis/whole_partial/manifest.json").read_text())["internal_holdout_families"]) != internal:
        raise RuntimeError("internal-dev is not the saved 64")
    kept = set(order[64:])
    by_family = defaultdict(list)
    for row in catalog["spins"]:
        family = spatial["spin_family"].get(row["spin_id"])
        if family in kept:
            by_family[family].append(row)
    windows = []
    for family in sorted(by_family):
        for row in sorted(by_family[family], key=lambda item: item["spin_id"]):
            near = {(int(a), int(b)) for a, b in row["near"]}
            present = {int(item) for item in row["passed"]}
            closed = 0 in present and 71 in present
            variance_pool = sorted(azimuth for azimuth in present if azimuth not in ROI_AZIMUTHS)
            if len(variance_pool) < 1:
                continue
            limit = 72 if closed else 68
            for start in range(limit):
                slots = [(start + offset) % 72 for offset in range(5)] if closed else list(range(start, start + 5))
                if any(slot not in present or slot in ROI_AZIMUTHS for slot in slots):
                    continue
                if any((left, right) not in near for left, right in zip(slots, slots[1:])):
                    continue
                center = slots[2]
                options = []
                for delta in (18, -18):
                    other = (center + delta) % 72
                    if other in present and other not in ROI_AZIMUTHS:
                        options.append(other)
                if not options:
                    continue
                windows.append({
                    "family": family,
                    "spin_id": row["spin_id"],
                    "square": row["square"],
                    "slots": slots,
                    "center": center,
                    "options": options,
                    "variance_pool": variance_pool,
                })
    return {"windows": windows, "audit": audit, "families": sorted({row["family"] for row in windows}), "spins": sorted({row["spin_id"] for row in windows})}


def lock_schedule(pool: dict) -> dict:
    windows = pool["windows"]
    rng = np.random.default_rng(SEED)
    for window in windows:
        window["far"] = int(window["options"][int(rng.integers(0, len(window["options"])))])
        window["variance"] = [int(window["variance_pool"][int(rng.integers(0, len(window["variance_pool"])))]) for _ in range(2)]
        window["id"] = f"{window['family']}|{window['spin_id']}|{window['center']:02d}"
    order = rng.permutation(len(windows))
    counts = defaultdict(int)
    for window in windows:
        counts[window["family"]] += 1
    for window in windows:
        window["weight"] = 1.0 / counts[window["family"]]
    families = sorted({window["family"] for window in windows})
    family_rng = np.random.default_rng(SEED)
    family_order = [families[int(index)] for index in family_rng.permutation(len(families))]
    spins = defaultdict(list)
    for window in windows:
        spins[window["family"]].append(window)
    preserve = []
    cursor = 0
    for _step in range(STEPS):
        picks = []
        for _seat in range(PRESERVE):
            picks.append(family_order[cursor % len(family_order)])
            cursor += 1
        if len(set(picks)) != PRESERVE:
            raise RuntimeError("a preservation bundle repeated a family")
        bundle = []
        for family in picks:
            choice = spins[family][int(rng.integers(0, len(spins[family])))]
            azimuth = int(choice["variance_pool"][int(rng.integers(0, len(choice["variance_pool"])))])
            bundle.append({"family": family, "spin_id": choice["spin_id"], "square": choice["square"], "azimuth": azimuth})
        preserve.append(bundle)
    batches = []
    cursor = 0
    for _step in range(STEPS):
        batches.append([windows[int(order[cursor + offset])] for offset in range(BATCH)])
        cursor += BATCH
    return {"batches": batches, "preserve": preserve, "counts": dict(counts)}


def needed_views(windows: list[dict], schedule: dict, dev_rows: list[dict]) -> dict[tuple[str, int], list[float]]:
    views = {}
    for window in windows:
        for azimuth in list(window["slots"]) + [window["far"], *window["variance"]]:
            views[(window["spin_id"], int(azimuth))] = window["square"]
    for bundle in schedule["preserve"]:
        for item in bundle:
            views[(item["spin_id"], int(item["azimuth"]))] = item["square"]
    for row in dev_rows:
        for azimuth in range(72):
            if frame_path(row["spin_id"], azimuth).exists():
                views[(row["spin_id"], azimuth)] = row["square"]
    return views


def load_images(views: dict[tuple[str, int], list[float]]) -> dict[tuple[str, int], np.ndarray]:
    keys = list(views)
    def one(key):
        spin, azimuth = key
        return key, official_crop(spin, azimuth, views[key])
    found = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for index, (key, image) in enumerate(pool.map(one, keys)):
            found[key] = image
            if index % 5000 == 0:
                progress("loading_images", done=index, total=len(keys))
    return found


def stack_views(images: dict, keys: list[tuple[str, int]]) -> np.ndarray:
    return np.stack([images[key] for key in keys])


def reference_statistics(proposed: dict, frozen: dict, windows: list[dict]) -> dict:
    def collect(table: dict, proposed_table: dict) -> dict[str, list]:
        values = defaultdict(list)
        for window in windows:
            points = np.stack([table[(window["spin_id"], azimuth)] for azimuth in window["slots"][:5]]).astype(np.float64)
            points /= np.linalg.norm(points, axis=1, keepdims=True)
            edges = 1.0 - np.sum(points[:-1] * points[1:], axis=1)
            chords = np.diff(points, axis=0)
            fine, fine_ok = _numpy_angle(chords[1], chords[2])
            coarse, coarse_ok = _numpy_angle(points[2] - points[0], points[4] - points[2])
            proposed_points = np.stack([proposed_table[(window["spin_id"], azimuth)] for azimuth in window["slots"][:5]]).astype(np.float64)
            proposed_points /= np.linalg.norm(proposed_points, axis=1, keepdims=True)
            proposed_coarse, proposed_ok = _numpy_angle(proposed_points[2] - proposed_points[0], proposed_points[4] - proposed_points[2])
            lengths = np.linalg.norm(chords, axis=1)
            jerk = None
            if np.all(lengths >= 1e-6):
                logs = np.log(lengths)
                jerk = np.abs(logs[2:] - 2 * logs[1:-1] + logs[:-2])
            far = table[(window["spin_id"], window["far"])]
            far = far / np.linalg.norm(far)
            center = points[2]
            d90 = 1.0 - float(np.dot(center, far))
            left = table[(window["spin_id"], window["variance"][0])]
            right = table[(window["spin_id"], window["variance"][1])]
            within = 0.5 * float(np.sum((left / np.linalg.norm(left) - right / np.linalg.norm(right)) ** 2))
            weight = window["weight"]
            for edge, position in zip(edges, range(4)):
                values["d5"].append((float(edge), weight / 4.0, f"{window['id']}|d5|{position}"))
            if fine_ok and coarse_ok:
                values["excess"].append((float(max(0.0, fine - coarse / 2.0)), weight, window["id"]))
            if fine_ok and proposed_ok:
                values["paired"].append((float(max(0.0, fine - proposed_coarse / 2.0)), weight, window["id"]))
            if jerk is not None:
                for position, item in enumerate(jerk):
                    values["jerk"].append((float(item), weight / 2.0, f"{window['id']}|j|{position}"))
            if coarse_ok:
                values["coarse"].append((float(coarse), weight, window["id"]))
            values["d90"].append((d90, weight, window["id"]))
            values["within"].append((within, weight, window["id"]))
        return values

    def finish(values: dict) -> dict[str, float]:
        done = {}
        for name, rows in values.items():
            total = sum(weight for _value, weight, _key in rows)
            done[name] = float(sum(value * weight for value, weight, _key in rows) / total)
            if name in {"d5", "coarse"}:
                level = 0.95 if name == "d5" else 0.90
                ordered = sorted(rows, key=lambda item: (item[0], item[2]))
                covered = 0.0
                chosen = ordered[-1][0]
                for value, weight, _key in ordered:
                    covered += weight
                    if covered / total >= level:
                        chosen = value
                        break
                done[f"{name}_quantile"] = float(chosen)
        return done

    proposed_values = finish(collect(proposed, proposed))
    frozen_values = finish(collect(frozen, proposed))
    caps = {
        "d5": min(1.02 * proposed_values["d5"], 0.95 * frozen_values["d5"]),
        "d5_p95": 1.02 * proposed_values["d5_quantile"],
        "excess": 0.90 * proposed_values["excess"],
        "paired": 0.90 * proposed_values["paired"],
        "jerk": 0.90 * proposed_values["jerk"],
        "coarse": proposed_values["coarse"] + 2.0,
        "coarse_p90": proposed_values["coarse_quantile"] + 2.0,
    }
    for name in ("d5", "excess", "paired", "jerk", "coarse"):
        if proposed_values[name] <= 1e-8:
            raise RuntimeError(f"Proposed reference {name} is not identifiable")
    if proposed_values["within"] <= 1e-8 or frozen_values["d90"] <= 1e-8:
        raise RuntimeError("a preservation denominator is not identifiable")
    return {"proposed": proposed_values, "frozen": frozen_values, "caps": caps}


def _numpy_angle(left: np.ndarray, right: np.ndarray) -> tuple[float, bool]:
    if float(np.linalg.norm(left)) < 1e-6 or float(np.linalg.norm(right)) < 1e-6:
        return 0.0, False
    unit_left = left / np.linalg.norm(left)
    unit_right = right / np.linalg.norm(right)
    return float((360.0 / np.pi) * np.arctan2(np.linalg.norm(unit_left - unit_right), np.linalg.norm(unit_left + unit_right))), True


def batch_terms(encoded: torch.Tensor, proposed_points: np.ndarray, windows: list[dict]) -> dict[str, torch.Tensor]:
    points = encoded[: BATCH * 5].view(BATCH, 5, DIM)
    far = encoded[BATCH * 5 : BATCH * 6]
    variance = encoded[BATCH * 6 : BATCH * 8].view(BATCH, 2, DIM)
    edges = 1.0 - (points[:, :-1] * points[:, 1:]).sum(dim=-1)
    fine, fine_ok = angle_of(points[:, 2] - points[:, 1], points[:, 3] - points[:, 2])
    coarse, coarse_ok = angle_of(points[:, 2] - points[:, 0], points[:, 4] - points[:, 2])
    lengths = (points[:, 1:] - points[:, :-1]).norm(dim=-1)
    jerk_ok = torch.all(lengths >= 1e-6, dim=-1)
    logs = lengths.clamp_min(1e-12).log()
    jerk = (logs[:, 2:] - 2 * logs[:, 1:-1] + logs[:, :-2]).abs()
    d90 = 1.0 - (points[:, 2] * far).sum(dim=-1)
    within = 0.5 * (variance[:, 0] - variance[:, 1]).square().sum(dim=-1)
    proposed = torch.tensor(proposed_points, device=encoded.device, dtype=torch.float32)
    proposed_coarse, proposed_ok = angle_of(proposed[:, 2] - proposed[:, 0], proposed[:, 4] - proposed[:, 2])
    excess = torch.relu(fine - coarse / 2.0)
    paired = torch.relu(fine - proposed_coarse.detach() / 2.0)
    return {
        "edges": edges,
        "fine_ok": fine_ok & coarse_ok,
        "paired_ok": fine_ok & proposed_ok,
        "excess": excess,
        "paired": paired,
        "jerk": jerk,
        "jerk_ok": jerk_ok,
        "coarse": coarse,
        "coarse_ok": coarse_ok,
        "d90": d90,
        "within": within,
    }


def smoothness(terms: dict, windows: list[dict], caps: dict, proposed_reference: dict) -> tuple[torch.Tensor, dict]:
    weights = torch.tensor([window["weight"] for window in windows], device=terms["edges"].device, dtype=torch.float32)
    edge_weights = weights.repeat_interleave(4) / 4.0
    d5 = weighted_mean(terms["edges"].reshape(-1), edge_weights)
    d5_keys = [f"{window['id']}|d5|{position}" for window in windows for position in range(4)]
    d5_p95 = weighted_quantile(terms["edges"].reshape(-1), edge_weights, d5_keys, 0.95)
    pieces = {"d5": torch.relu(d5 - caps["d5"]) / proposed_reference["d5"], "d5_p95": torch.relu(d5_p95 - caps["d5_p95"]) / proposed_reference["d5_quantile"]}
    for name, cap_name, reference_name in (("excess", "excess", "excess"), ("paired", "paired", "paired")):
        mask = terms["fine_ok"] if name == "excess" else terms["paired_ok"]
        if int(mask.sum()) == 0:
            raise RuntimeError(f"the batch has no defined {name}")
        value = weighted_mean(terms[name][mask], weights[mask])
        pieces[name] = torch.relu(value - caps[cap_name]) / proposed_reference[reference_name]
    if int(terms["jerk_ok"].sum()) == 0:
        raise RuntimeError("the batch has no defined jerk")
    jerk_values = terms["jerk"][terms["jerk_ok"]].reshape(-1)
    jerk_weights = weights[terms["jerk_ok"]].repeat_interleave(2) / 2.0
    jerk_keys = [f"{window['id']}|j|{position}" for window, ok in zip(windows, terms["jerk_ok"].detach().cpu().tolist()) if ok for position in range(2)]
    if len(jerk_keys) != len(jerk_values):
        raise RuntimeError("jerk observations do not match their keys")
    jerk = weighted_mean(jerk_values, jerk_weights)
    pieces["jerk"] = torch.relu(jerk - caps["jerk"]) / proposed_reference["jerk"]
    if int(terms["coarse_ok"].sum()) == 0:
        raise RuntimeError("the batch has no defined coarse angle")
    coarse_values = terms["coarse"][terms["coarse_ok"]]
    coarse_weights = weights[terms["coarse_ok"]]
    coarse_keys = [window["id"] for window, ok in zip(windows, terms["coarse_ok"].detach().cpu().tolist()) if ok]
    coarse = weighted_mean(coarse_values, coarse_weights)
    coarse_p90 = weighted_quantile(coarse_values, coarse_weights, coarse_keys, 0.90)
    pieces["coarse"] = torch.relu(coarse - caps["coarse"]) / proposed_reference["coarse"]
    pieces["coarse_p90"] = torch.relu(coarse_p90 - caps["coarse_p90"]) / proposed_reference["coarse_quantile"]
    if len(pieces) != 7:
        raise RuntimeError("S is not the specified seven terms")
    loss = torch.stack([pieces[name] for name in ("d5", "d5_p95", "excess", "paired", "jerk", "coarse", "coarse_p90")]).mean()
    return loss, {name: float(value.detach()) for name, value in pieces.items()}


def preservation_loss(student: torch.Tensor, frozen_unit: torch.Tensor, proposed_within: torch.Tensor, d90: torch.Tensor, within: torch.Tensor, frozen_d90: torch.Tensor, proposed_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
    current = spectrum(student)
    frozen = spectrum(frozen_unit)
    if float(current["pre_variance"]) <= 1e-8 or not torch.isfinite(current["pre_variance"]):
        raise RuntimeError("the preservation batch collapsed")
    parts = hinge_parts(current["rank"], current["variance"], d90, within, frozen["rank"].detach(), frozen["variance"].detach(), frozen_d90.detach(), proposed_w.detach())
    penalty = torch.stack(list(parts.values())).mean()
    covariance_ratio = current["covariance"] / torch.maximum(frozen["covariance"].detach(), torch.tensor(1e-8, device=student.device, dtype=torch.float64))
    loss = penalty + 0.01 * covariance_ratio.float()
    logged = {name: float(value.detach()) for name, value in parts.items()}
    logged["covariance_ratio"] = float(covariance_ratio.detach())
    logged["H"] = float(penalty.detach())
    return loss, penalty, logged


def adam_deltas(parameters: list[nn.Parameter], grads: list[torch.Tensor], moments: dict, step: int) -> list[torch.Tensor]:
    beta1, beta2 = BETAS
    deltas = []
    for parameter, grad in zip(parameters, grads):
        state = moments.setdefault(id(parameter), {"m": torch.zeros_like(parameter), "v": torch.zeros_like(parameter)})
        state["m"].mul_(beta1).add_(grad, alpha=1 - beta1)
        state["v"].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        corrected_m = state["m"] / (1 - beta1 ** step)
        corrected_v = state["v"] / (1 - beta2 ** step)
        decay = WEIGHT_DECAY if parameter.ndim > 1 else 0.0
        adaptive = LR * corrected_m / (corrected_v.sqrt() + EPS)
        deltas.append(-(adaptive + LR * decay * parameter.detach()))
    return deltas


def project_update(deltas: list[torch.Tensor], constraint: list[torch.Tensor] | None) -> tuple[list[torch.Tensor], dict]:
    flat = torch.cat([delta.detach().reshape(-1) for delta in deltas])
    if constraint is None:
        return deltas, {"fired": False, "relative": 0.0, "before": None, "after": None}
    grad = torch.cat([item.reshape(-1) for item in constraint])
    norm_sq = torch.dot(grad, grad)
    before = torch.dot(grad, flat)
    fired = bool(float(norm_sq) > 1e-20 and float(before) > 0)
    if fired:
        scale = before / norm_sq
        flat = flat - scale * grad
    after = torch.dot(grad, flat)
    relative = float((flat - torch.cat([delta.detach().reshape(-1) for delta in deltas])).norm() / flat.new_tensor(0) ) if False else None
    original = torch.cat([delta.detach().reshape(-1) for delta in deltas])
    relative = float((flat - original).norm() / original.norm()) if float(original.norm()) > 0 else None
    cursor = 0
    projected = []
    for delta in deltas:
        count = delta.numel()
        projected.append(flat[cursor : cursor + count].view_as(delta).to(delta.dtype))
        cursor += count
    return projected, {"fired": fired, "relative": relative, "before": float(before), "after": float(after)}


def apply_update(parameters: list[nn.Parameter], deltas: list[torch.Tensor]) -> None:
    with torch.no_grad():
        for parameter, delta in zip(parameters, deltas):
            parameter.add_(delta)


def clipped_grads(parameters: list[nn.Parameter]) -> tuple[list[torch.Tensor], float]:
    grads = [parameter.grad.detach() for parameter in parameters]
    norm = torch.nn.utils.clip_grad_norm_(parameters, CLIP)
    clipped = [parameter.grad.detach().clone() for parameter in parameters]
    for parameter, grad in zip(parameters, grads):
        parameter.grad = grad
    return clipped, float(norm)


def flat_grad(parameters: list[nn.Parameter]) -> torch.Tensor:
    return torch.cat([parameter.grad.detach().reshape(-1) for parameter in parameters])


def verify_math(device: torch.device) -> dict:
    hinge = torch.tensor(0.95, requires_grad=True)
    value = torch.relu(0.95 - hinge)
    value.backward()
    if float(hinge.grad) != 0.0:
        raise RuntimeError("the hinge boundary does not have a zero subgradient")
    generator = np.random.default_rng(SEED)
    sample = generator.normal(size=(128, DIM)).astype(np.float64)
    sample /= np.linalg.norm(sample, axis=1, keepdims=True)
    numpy_rank = collapse_stats(sample)
    gpu = spectrum(torch.tensor(sample, device=device))
    rank_gap = abs(float(gpu["rank"]) - numpy_rank["normalized_effective_rank"])
    variance_gap = abs(float(gpu["variance"]) - numpy_rank["mean_variance"])
    if rank_gap > 1e-8 or variance_gap > 1e-8:
        raise RuntimeError(f"GPU rank does not match collapse_stats: {rank_gap}, {variance_gap}")
    left = generator.normal(size=4)
    right = generator.normal(size=4)
    manual = _numpy_angle(left, right)[0]
    library = chord_angle_deg(left, right)
    if abs(manual - library) > 1e-8:
        raise RuntimeError("the training angle does not match chord_angle_deg")
    layer = nn.Linear(3, 2, bias=True).to(device)
    layer.train()
    data = torch.randn(5, 3, device=device)
    target = torch.randn(5, 2, device=device)
    reference = nn.Linear(3, 2, bias=True).to(device)
    reference.load_state_dict(layer.state_dict())
    loss = (layer(data) - target).square().mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(layer.parameters(), CLIP)
    moments = {}
    deltas = adam_deltas(list(layer.parameters()), [parameter.grad.detach().clone() for parameter in layer.parameters()], moments, 1)
    apply_update(list(layer.parameters()), deltas)
    optimizer = torch.optim.AdamW([
        {"params": [reference.weight], "weight_decay": WEIGHT_DECAY},
        {"params": [reference.bias], "weight_decay": 0.0},
    ], lr=LR, betas=BETAS, eps=EPS)
    loss = (reference(data) - target).square().mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), CLIP)
    optimizer.step()
    weight_gap = float((layer.weight - reference.weight).abs().max())
    bias_gap = float((layer.bias - reference.bias).abs().max())
    if weight_gap > 1e-7 or bias_gap > 1e-7:
        raise RuntimeError(f"manual AdamW does not match torch AdamW: {weight_gap}, {bias_gap}")
    parameter = nn.Parameter(torch.zeros(2, device=device))
    harm = torch.ones(2, device=device)
    update, info = project_update([torch.ones(2, device=device)], [harm])
    if not info["fired"] or float(update[0].abs().max()) > 1e-6 or abs(info["after"]) > 1e-6:
        raise RuntimeError("a conflicting update was not removed")
    safe, safe_info = project_update([-torch.ones(2, device=device)], [harm])
    if safe_info["fired"] or float((safe[0] + 1).abs().max()) > 1e-6:
        raise RuntimeError("a helpful update was projected away")
    orthogonal, orthogonal_info = project_update([torch.tensor([1.0, -1.0], device=device)], [torch.tensor([1.0, 1.0], device=device)])
    if orthogonal_info["fired"]:
        raise RuntimeError("an orthogonal update was treated as a conflict")
    return {"rank_gap": rank_gap, "variance_gap": variance_gap, "angle_gap": abs(manual - library), "adam_weight_gap": weight_gap, "adam_bias_gap": bias_gap, "projection": "conflict_removed_helpful_kept"}


def cache_references(model_of, images: dict, device: torch.device) -> dict[tuple[str, int], np.ndarray]:
    keys = list(images)
    found = {}
    for start in range(0, len(keys), 128):
        chunk = keys[start : start + 128]
        encoded = encode_chunks(model_of, stack_views(images, chunk), device, False)
        for key, vector in zip(chunk, encoded.float().cpu().numpy()):
            found[key] = vector
        if start % 5120 == 0:
            progress("reference_encode", done=start, total=len(keys))
    return found


def window_batch(images: dict, windows: list[dict], references: dict) -> tuple[np.ndarray, np.ndarray]:
    keys = []
    for window in windows:
        keys.extend((window["spin_id"], azimuth) for azimuth in window["slots"][:5])
    for window in windows:
        keys.append((window["spin_id"], window["far"]))
    for window in windows:
        keys.extend((window["spin_id"], azimuth) for azimuth in window["variance"])
    proposed = np.stack([references[(window["spin_id"], azimuth)] for window in windows for azimuth in window["slots"][:5]])
    return stack_views(images, keys), proposed.reshape(len(windows), 5, DIM)


def evaluate(model, images, dev_rows, dev_pairs, dev_windows, proposed_table, frozen_table, device) -> dict:
    model.eval()
    keys = [(row["spin_id"], azimuth) for row in dev_rows for azimuth in range(72) if (row["spin_id"], azimuth) in images]
    encoded = {}
    for start in range(0, len(keys), 128):
        chunk = keys[start : start + 128]
        vectors = encode_chunks(model, stack_views(images, chunk), device, False).float().cpu().numpy()
        encoded.update(dict(zip(chunk, vectors)))
    spins = [row["spin_id"] for row in dev_rows]
    matrix = np.stack([np.stack([encoded[(spin, azimuth)] for azimuth in range(72)]) for spin in spins])
    low, high = motion_thresholds()
    base = score_candidate(proposed_table, matrix, frozen_table, dev_rows, dev_pairs, low, high, dev_windows, spins)
    table = {(spin, azimuth): matrix[index, azimuth] for index, spin in enumerate(spins) for azimuth in range(72)}
    families = family_scores(proposed_table, table, dev_windows, lambda _window: True)
    coarse = defaultdict(list)
    proposed_coarse = defaultdict(list)
    for window in dev_windows:
        current = window_scores(window_vector(table, window))
        baseline = window_scores(window_vector(proposed_table, window))
        if current is None or baseline is None or log_speed_jerk(window_vector(table, window)) is None:
            continue
        coarse[window["family"]].append(current["alpha_coarse"])
        proposed_coarse[window["family"]].append(baseline["alpha_coarse"])
    target = [float(np.mean(values)) for values in coarse.values()]
    baseline = [float(np.mean(values)) for values in proposed_coarse.values()]
    turning = {
        "mean": float(np.mean(target)),
        "p90": float(np.quantile(target, 0.9)),
        "proposed_mean": float(np.mean(baseline)),
        "proposed_p90": float(np.quantile(baseline, 0.9)),
    }
    turning["passed"] = bool(turning["mean"] <= turning["proposed_mean"] + 2.0 and turning["p90"] <= turning["proposed_p90"] + 2.0)
    structure = structure_report(table, dev_rows, dev_pairs, low, high)
    frozen_structure = structure_report(frozen_table, dev_rows, dev_pairs, low, high)
    d5 = float(np.mean(list(column(structure["distances"], "d5").values())))
    frozen_d5 = float(np.mean(list(column(frozen_structure["distances"], "d5").values())))
    model.train()
    return {"base": base, "families": families, "turning": turning, "d5_versus_frozen": {"point": d5, "frozen": frozen_d5, "passed": bool(d5 <= 0.95 * frozen_d5)}, "preservation": base["preservation"]}


@cache
def motion_thresholds() -> tuple[float, float]:
    path = ROOT / "outputs/abo_prep/train_tertiles.json"
    edges = json.loads(path.read_text())["edges"]
    return float(edges["small_max"]), float(edges["moderate_max"])


def __getattr__(name: str):
    # Historical evaluators import these constants directly.
    if name in ("LOW", "HIGH"):
        low, high = motion_thresholds()
        return low if name == "LOW" else high
    raise AttributeError(name)


def train_role(role: str, images, schedule, references, frozen_preserve, caps, device, dev_bundle) -> dict:
    model = FourBlockStudent().to(device)
    state = torch.load(DISTILL / "proposed.pt", map_location="cpu", weights_only=True)
    model.load_proposed(state["trainable"])
    model.train()
    parameters = model.trainable()
    moments = {}
    frozen_probe = model.backbone.blocks[0].norm1.weight.detach().clone()
    history = []
    checks = {}
    started = time.perf_counter()
    for step, (windows, bundle) in enumerate(zip(schedule["batches"], schedule["preserve"]), start=1):
        batch_images, proposed_points = window_batch(images, windows, references)
        preserve_keys = [(item["spin_id"], item["azimuth"]) for item in bundle]
        preserve_images = stack_views(images, preserve_keys)
        packed = np.concatenate([batch_images, preserve_images], axis=0)
        encoded = encode_chunks(model, packed, device, True)
        terms = batch_terms(encoded[: len(batch_images)], proposed_points, windows)
        student_preserve = encoded[len(batch_images) :]
        frozen_unit = torch.tensor(np.stack([frozen_preserve[key] for key in preserve_keys]), device=device)
        proposed_unit = torch.tensor(np.stack([references[key] for key in preserve_keys]), device=device)
        weights = torch.tensor([window["weight"] for window in windows], device=device, dtype=torch.float32)
        d90_student = weighted_mean(terms["d90"], weights)
        within_student = weighted_mean(terms["within"], weights)
        with torch.no_grad():
            frozen_points = torch.tensor(np.stack([frozen_preserve[(window["spin_id"], azimuth)] for window in windows for azimuth in window["slots"][:5]]), device=device).view(BATCH, 5, DIM)
            frozen_far = torch.tensor(np.stack([frozen_preserve[(window["spin_id"], window["far"])] for window in windows]), device=device)
            proposed_var = torch.tensor(np.stack([references[(window["spin_id"], azimuth)] for window in windows for azimuth in window["variance"]]), device=device).view(BATCH, 2, DIM)
            frozen_d90 = weighted_mean(1.0 - (frozen_points[:, 2] * frozen_far).sum(dim=-1), weights)
            proposed_w = weighted_mean(0.5 * (proposed_var[:, 0] - proposed_var[:, 1]).square().sum(dim=-1), weights)
        loss_p, hinge, parts = preservation_loss(student_preserve, frozen_unit, proposed_unit, d90_student, within_student, frozen_d90, proposed_w)
        loss_s, smooth_parts = (None, None)
        if role == "candidate":
            loss_s, smooth_parts = smoothness(terms, windows, caps["caps"], caps["proposed"])
            loss = loss_p + loss_s
        else:
            loss = loss_p
        if not torch.isfinite(loss):
            raise RuntimeError(f"{role} loss is not finite at step {step}")
        gradient_pair = None
        if loss_s is not None:
            grad_p = torch.autograd.grad(loss_p, parameters, retain_graph=True)
            grad_s = torch.autograd.grad(loss_s, parameters, retain_graph=True)
            flat_p = torch.cat([grad.reshape(-1) for grad in grad_p])
            flat_s = torch.cat([grad.reshape(-1) for grad in grad_s])
            denom = flat_p.norm() * flat_s.norm()
            gradient_pair = {
                "cosine": None if float(denom) == 0 else float(torch.dot(flat_p, flat_s) / denom),
                "norm_p": float(flat_p.norm()),
                "norm_s": float(flat_s.norm()),
            }
        model.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        clipped, grad_norm = clipped_grads(parameters)
        model.zero_grad(set_to_none=True)
        hinge.backward()
        constraint = flat_grad(parameters)
        model.zero_grad(set_to_none=True)
        deltas = adam_deltas(parameters, clipped, moments, step)
        projected, info = project_update(deltas, [constraint])
        apply_update(parameters, projected)
        row = {"step": step, "loss": float(loss.detach()), "P": float(loss_p.detach()), "S": None if loss_s is None else float(loss_s.detach()), "grad_norm": grad_norm, "projection": info, "gradients": gradient_pair, "preservation": parts, "smoothness": smooth_parts}
        history.append(row)
        if step in {1, 2, 3} or step in CHECK_STEPS:
            progress("train", role=role, step=step, loss=row["loss"], projection=info["fired"], H=parts["H"])
        if step in CHECK_STEPS:
            torch.save({"trainable": {name: parameter.detach().cpu() for name, parameter in model.named_parameters() if parameter.requires_grad}, "step": step, "role": role}, OUT / f"{role}_step{step:03d}.pt")
            checks[str(step)] = evaluate(model, images, *dev_bundle, device)
            write_json(OUT / f"{role}_eval_step{step:03d}.json", checks[str(step)])
            preservation = checks[str(step)]["preservation"]
            if not preservation["passed"]:
                progress("stopped", role=role, step=step, reason="preservation")
                break
        if step == 3 and role == "control":
            elapsed = time.perf_counter() - started
            progress("speed", seconds_for_3_steps=elapsed, estimated_250_hours=elapsed / 3 * STEPS * 2 / 3600, estimated_full_hours=elapsed / 3 * 2598 * 2 / 3600)
    if not torch.equal(model.backbone.blocks[0].norm1.weight.detach(), frozen_probe):
        raise RuntimeError(f"{role} changed a frozen block")
    with (OUT / f"{role}_history.jsonl").open("w") as handle:
        for row in history:
            handle.write(json.dumps(_plain(row)) + "\n")
    return {"steps": history[-1]["step"], "checks": checks, "seconds": time.perf_counter() - started}


def compare_runs(control: dict, candidate: dict) -> dict:
    found = {}
    for step in CHECK_STEPS:
        key = str(step)
        if key not in control["checks"] or key not in candidate["checks"]:
            continue
        left = control["checks"][key]["families"]
        right = candidate["checks"][key]["families"]
        shared = sorted(set(left) & set(right))
        versus_control = {}
        for metric in ("excess", "paired", "jerk"):
            versus_control[metric] = contrast({family: left[family][metric] for family in shared}, {family: right[family][metric] for family in shared})
        current = candidate["checks"][key]
        versus_proposed = current["base"]["direction"]
        found[key] = {
            "candidate_preservation": current["preservation"],
            "control_preservation": control["checks"][key]["preservation"],
            "versus_proposed": versus_proposed,
            "versus_control": versus_control,
            "turning": current["turning"],
            "d5_versus_frozen": current["d5_versus_frozen"],
            "d5_upper": current["base"]["d5"]["upper95_one_sided"],
            "p95_upper": current["base"]["p95"]["upper95_one_sided"],
            "both_fixed_e_and_j_pass_proposed": bool(versus_proposed["paired"]["passes_10"] and versus_proposed["jerk"]["passes_10"]),
            "both_fixed_e_and_j_pass_control": bool(versus_control["paired"]["passes_10"] and versus_control["jerk"]["passes_10"]),
            "preservation_both": bool(current["preservation"]["passed"] and control["checks"][key]["preservation"]["passed"]),
        }
    return found


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    selection = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    readme = (README.stat().st_mtime, README.stat().st_size, sha256(README))
    if sha256(DISTILL / "proposed.pt") != PROPOSED_SHA:
        raise RuntimeError("Proposed checkpoint hash changed")
    device = torch.device("cuda:0")
    verified = verify_math(device)
    progress("verified", **verified)
    pool = build_pool()
    schedule = lock_schedule(pool)
    dev_names = choose_families()["internal_dev"]
    dev_rows = family_rows(dev_names)
    dev_pairs = load_pair_table({row["spin_id"] for row in dev_rows})
    from pilot_second_order import collect_windows
    low, high = motion_thresholds()
    dev_windows = collect_windows(dev_rows, dev_pairs, low, high)
    views = needed_views(pool["windows"], schedule, dev_rows)
    progress("schedule", families=len(pool["families"]), spins=len(pool["spins"]), windows=len(pool["windows"]), audit_overlap=len(set(pool["families"]) & pool["audit"]), views=len(views), dev_windows=len(dev_windows))
    images = load_images(views)
    proposed_model = FourBlockStudent().to(device).eval()
    state = torch.load(DISTILL / "proposed.pt", map_location="cpu", weights_only=True)
    proposed_model.load_proposed(state["trainable"])
    frozen_model = FourBlockStudent().to(device).eval()
    progress("encode_proposed")
    proposed = cache_references(proposed_model, images, device)
    progress("encode_frozen")
    frozen = cache_references(frozen_model, images, device)
    caps = reference_statistics(proposed, frozen, pool["windows"])
    write_json(OUT / "reference_caps.json", caps)
    dev_keys = [(row["spin_id"], azimuth) for row in dev_rows for azimuth in range(72)]
    missing = [key for key in dev_keys if key not in images]
    if missing:
        raise RuntimeError(f"{len(missing)} internal-dev frames are missing")
    proposed_table = {key: proposed[key] for key in dev_keys}
    frozen_table = {key: frozen[key] for key in dev_keys}
    proposed_eval = evaluate(proposed_model, images, dev_rows, dev_pairs, dev_windows, proposed_table, frozen_table, device)
    if not proposed_eval["preservation"]["passed"]:
        write_json(OUT / "report.json", {"trained": False, "reason": "proposed_already_violates_preservation", "proposed": proposed_eval["preservation"], "verified": verified})
        progress("held", reason="proposed_preservation")
        return
    same = encode_chunks(proposed_model, stack_views(images, dev_keys[:8]), device, False)
    other = encode_chunks(frozen_model, stack_views(images, dev_keys[:8]), device, False)
    # The two training arms are constructed separately. Their step-0 outputs match because both load Proposed.
    probe = FourBlockStudent().to(device).eval()
    probe.load_proposed(state["trainable"])
    again = encode_chunks(probe, stack_views(images, dev_keys[:8]), device, False)
    if float((same - again).abs().max()) > 1e-6:
        raise RuntimeError("two Proposed loads do not match")
    del proposed_model, frozen_model, probe
    torch.cuda.empty_cache()
    dev_bundle = (dev_rows, dev_pairs, dev_windows, proposed_table, frozen_table)
    progress("train_control")
    control = train_role("control", images, schedule, proposed, frozen, caps, device, dev_bundle)
    if control["steps"] < STEPS:
        write_json(OUT / "report.json", {"trained": True, "stopped_early": True, "role": "control", "step": control["steps"], "verified": verified, "proposed_preservation": proposed_eval["preservation"]})
        progress("done", stopped=control["steps"])
        return
    progress("train_candidate")
    candidate = train_role("candidate", images, schedule, proposed, frozen, caps, device, dev_bundle)
    compared = compare_runs(control, candidate) if "250" in candidate["checks"] or candidate["checks"] else {}
    if candidate["checks"]:
        compared = compare_runs(control, candidate)
    report = {
        "trained": True,
        "verified": verified,
        "families": len(pool["families"]),
        "spins": len(pool["spins"]),
        "windows": len(pool["windows"]),
        "audit_overlap": len(set(pool["families"]) & pool["audit"]),
        "documented_counts": {"families": 1078, "spins": 1106, "windows": 20780},
        "count_note": "The literal four-small-edge rule on the eligible train families, excluding internal-dev, is the locked cohort. It does not reproduce the prose counts, and no extra family was dropped to force them.",
        "proposed_preservation": proposed_eval["preservation"],
        "control_steps": control["steps"],
        "candidate_steps": candidate["steps"],
        "comparisons": compared,
        "downstream_used": False,
    }
    write_json(OUT / "report.json", report)
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection or (README.stat().st_mtime, README.stat().st_size, sha256(README)) != readme:
        raise RuntimeError("README.md or selection.json changed")
    progress("trained", control=control["steps"], candidate=candidate["steps"])


if __name__ == "__main__":
    main()
