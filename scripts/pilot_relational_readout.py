"""One relational-readout pilot and its nonlocal control.

The run uses cached frozen CLS from the ABO train partition. It does not open
ABO validation, CORe50, or DAVIS, and it does not write official checkpoints.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smoothie.data.pairs import _crop  # noqa: E402
from smoothie.data.relational_split import (  # noqa: E402
    BATCH_GROUPS,
    SEED,
    STEPS,
    assign_nonlocal,
    build_schedule,
    choose_split,
    leakage_issues,
    select_bank,
)
from smoothie.engine.relational_eval import (  # noqa: E402
    compare_locality,
    cross_group_cosine,
    holdout_retrieval,
    judge_pilot,
    neighbor_diagnostics,
    offset_pairs,
    paired_bootstrap,
    representation_stats,
    summarize_groups,
    _group_stats,
)
from smoothie.engine.relational_objective import (  # noqa: E402
    MIX,
    TAU,
    bank_keep,
    learning_rate,
    parameter_grad_norm,
    relational_loss,
    relation_log_probs,
)
from smoothie.metrics.common import l2_normalize_rows  # noqa: E402
from smoothie.models.frozen import FrozenEncoder  # noqa: E402
from smoothie.models.residual_readout import MAX_RESIDUAL_NORM, ResidualReadout  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "relational_readout"
CATALOG_PATH = ROOT / "outputs" / "smoothie_train" / "pair_catalog.json"
SPLIT_PATH = ROOT / "outputs" / "abo_prep" / "split.json"
EVAL_STEPS = (0, 200, 400, 600, 800, 1000)
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_plain(payload), indent=2) + "\n")


def load_catalog() -> dict[str, dict]:
    payload = json.loads(CATALOG_PATH.read_text())
    if payload.get("n_eligible_train") != 1972 or not payload.get("views_filtered"):
        raise RuntimeError("the pair catalog is not the filtered 1972-spin train catalog")
    return {row["spin_id"]: row for row in payload["spins"]}


def load_group_meta() -> dict[str, dict]:
    payload = json.loads(SPLIT_PATH.read_text())
    meta = {}
    for group in payload["groups"]:
        meta[group["group_id"]] = {
            "split": group["split"],
            "spin_ids": list(group["spin_ids"]),
            "listing_ids": list(group["listing_ids"]),
        }
    return meta


def excluded_groups() -> dict[str, list[str]]:
    """Groups already used to diagnose earlier Task 2 pilots."""
    analysis = ROOT / "outputs" / "smoothie_analysis"
    distill = json.loads((analysis / "temporal_distill_pilot" / "split.json").read_text())
    contrast = json.loads((analysis / "contrastive_stage_a" / "stage_a.json").read_text())
    early = json.loads((analysis / "pilot" / "pilot.json").read_text())
    window = json.loads((analysis / "local_window.json").read_text())
    return {
        "temporal_distill_fit_holdout": list(distill["fit_groups"]) + list(distill["holdout_groups"]),
        "contrastive_update_holdout": list(contrast["update_spins"]) + list(contrast["holdout_spins"]),
        "early_cosine_subset": list(early["subset_spins"]),
        "local_window_probe_holdout": list(window["probe_spins"]) + list(window["holdout_spins"]),
    }


def listing_audit(meta: dict[str, dict], group_ids: list[str]) -> dict:
    owners: dict[str, str] = {}
    shared = 0
    non_single = 0
    non_train = 0
    for group_id in group_ids:
        row = meta[group_id]
        if row["split"] != "train":
            non_train += 1
        if row["spin_ids"] != [group_id]:
            non_single += 1
        for listing in row["listing_ids"]:
            owner = owners.get(listing)
            if owner is not None and owner != group_id:
                shared += 1
            owners[listing] = group_id
    return {
        "groups": len(group_ids),
        "shared_listings": shared,
        "non_singletons": non_single,
        "non_train": non_train,
    }


def prepare() -> dict:
    catalog = load_catalog()
    meta = load_group_meta()
    missing = [spin_id for spin_id in catalog if spin_id not in meta]
    if missing:
        raise RuntimeError(f"{len(missing)} catalog spins have no linked group")
    audit = listing_audit(meta, list(catalog))
    if audit["shared_listings"] or audit["non_singletons"] or audit["non_train"]:
        raise RuntimeError(f"train catalog is not object-disjoint: {audit}")
    sources = excluded_groups()
    excluded = set()
    source_counts = {}
    for name, group_ids in sources.items():
        present = sorted(set(group_ids) & set(catalog))
        source_counts[name] = len(present)
        excluded.update(present)
    split = choose_split(list(catalog), excluded, seed=SEED)
    issues = leakage_issues(meta, split["fit_groups"], split["holdout_groups"], split["fit_groups"])
    if issues:
        raise RuntimeError("; ".join(issues[:8]))
    passed = {spin_id: [int(azimuth) for azimuth in row["passed"]] for spin_id, row in catalog.items()}
    bank = select_bank(split["fit_groups"], passed, seed=SEED)
    schedule = build_schedule(split["fit_groups"], catalog, steps=STEPS, batch_groups=BATCH_GROUPS, seed=SEED)
    hold_near = {group: [tuple(pair) for pair in catalog[group]["near"]] for group in split["holdout_groups"]}
    if any(len(pairs) == 0 for pairs in hold_near.values()):
        raise RuntimeError("a holdout group has no 5° small pair")
    manifest = {
        "seed": SEED,
        "fit_groups": split["fit_groups"],
        "holdout_groups": split["holdout_groups"],
        "n_pool": split["n_pool"],
        "n_excluded": len(excluded),
        "n_unused": split["n_unused"],
        "exclusion_counts": source_counts,
        "listing_audit": audit,
        "leakage_issues": issues,
        "bank": bank,
        "bank_views_per_group": 8,
        "cross_views": {group: min(passed[group]) for group in split["holdout_groups"]},
        "schedule_preview": {
            "draws": int(len(schedule["group"])),
            "near_fraction": schedule["near_fraction"],
            "substituted_draws": schedule["substituted_draws"],
            "draws_per_group_min": schedule["draws_per_group_min"],
            "draws_per_group_max": schedule["draws_per_group_max"],
        },
        "holdout_near_pairs": int(sum(len(pairs) for pairs in hold_near.values())),
        "uses_validation": False,
        "uses_core50": False,
        "uses_test_or_davis": False,
        "category_used_for_sampling": False,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "manifest.json", manifest)
    np.savez(
        OUT / "schedule_main.npz",
        group=schedule["group"],
        anchor=schedule["anchor"],
        partner=schedule["partner"],
        kind=schedule["kind"],
    )
    return {"catalog": catalog, "manifest": manifest, "schedule": schedule}


def encode_spins(catalog: dict[str, dict], spin_ids: list[str], device: torch.device) -> np.ndarray:
    encoder = FrozenEncoder("dinov2_vitb14", device.type if device.type == "cpu" else str(device))
    if any(parameter.requires_grad for parameter in encoder.model.parameters()):
        raise RuntimeError("the DINOv2 encoder is trainable")
    table = np.zeros((len(spin_ids), 72, 768), dtype=np.float32)
    for index, spin_id in enumerate(tqdm(spin_ids, desc="encode CLS", unit="spin")):
        row = catalog[spin_id]
        azimuths = [int(azimuth) for azimuth in row["passed"]]
        images = [_crop(spin_id, azimuth, row["square"]) for azimuth in azimuths]
        batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()
        raw = encoder.encode(batch, batch_size=128).numpy()
        unit = l2_normalize_rows(raw.astype(np.float64)).astype(np.float32)
        for azimuth, vector in zip(azimuths, unit):
            table[index, azimuth] = vector
    return table


def load_or_encode(catalog: dict[str, dict], spin_ids: list[str], device: torch.device) -> np.ndarray:
    path = OUT / "features.npz"
    if path.exists():
        payload = np.load(path, allow_pickle=False)
        stored = [str(item) for item in payload["spin_id"].tolist()]
        if stored == spin_ids:
            table = np.array(payload["cls"], dtype=np.float32, copy=True)
            payload.close()
            print(f"reused CLS cache {table.shape}", flush=True)
            return table
        payload.close()
    table = encode_spins(catalog, spin_ids, device)
    np.savez(path, spin_id=np.asarray(spin_ids), cls=table)
    print(f"saved CLS cache {table.shape}", flush=True)
    return table


def vector_maps(spin_ids: list[str], table: np.ndarray, catalog: dict[str, dict]) -> dict[str, dict[int, np.ndarray]]:
    index = {spin_id: position for position, spin_id in enumerate(spin_ids)}
    packed = {}
    for spin_id in spin_ids:
        packed[spin_id] = {
            int(azimuth): table[index[spin_id], int(azimuth)].astype(np.float64)
            for azimuth in catalog[spin_id]["passed"]
        }
    return packed


def attach_nonlocal(schedule: dict, catalog: dict[str, dict], vectors: dict[str, dict[int, np.ndarray]]) -> dict:
    assigned = assign_nonlocal(schedule, catalog, vectors)
    if assigned["coverage"] < 0.95:
        raise RuntimeError(f"nonlocal coverage is {assigned['coverage']:.4f}")
    np.savez(
        OUT / "schedule.npz",
        group=assigned["group"],
        anchor=assigned["anchor"],
        partner=assigned["partner"],
        nonlocal_partner=assigned["nonlocal"],
        kind=assigned["kind"],
        gap=assigned["gap"],
    )
    return assigned


def subset_catalog(catalog: dict[str, dict], group_ids: list[str]) -> dict[str, dict]:
    return {group_id: catalog[group_id] for group_id in group_ids}


def make_model(device: torch.device) -> ResidualReadout:
    torch.manual_seed(SEED)
    model = ResidualReadout()
    if model.trainable_parameter_count() != 196608:
        raise RuntimeError(f"expected 196608 parameters, found {model.trainable_parameter_count()}")
    if float(model.fc2.weight.abs().max()) != 0.0:
        raise RuntimeError("W2 is not zero at initialization")
    return model.to(device)


def teacher_health(frozen: torch.Tensor, bank: torch.Tensor, keep: torch.Tensor) -> dict:
    log_probs = relation_log_probs(frozen, bank, keep, TAU)
    probs = log_probs.exp()
    entropy = -(probs * log_probs.masked_fill(~keep, 0.0)).sum(dim=-1)
    kept = keep.sum(dim=-1).clamp_min(1).float()
    uniform = torch.log(kept)
    return {
        "entropy": float(entropy.mean()),
        "uniform_entropy": float(uniform.mean()),
        "entropy_ratio": float((entropy / uniform).mean()),
        "max_probability": float(probs.max(dim=-1).values.mean()),
    }


def apply_readout(model: ResidualReadout, table: np.ndarray, device: torch.device) -> np.ndarray:
    flat = table.reshape(-1, table.shape[-1])
    present = np.abs(flat).sum(axis=1) > 0
    output = np.zeros_like(flat)
    index = np.flatnonzero(present)
    model.eval()
    with torch.no_grad():
        chunks = []
        for start in range(0, len(index), 4096):
            batch = torch.from_numpy(flat[index[start : start + 4096]]).to(device)
            chunks.append(model(batch).float().cpu().numpy())
        if chunks:
            output[index] = np.concatenate(chunks)
    model.train()
    return output.reshape(table.shape)


def tables_for(spin_ids: list[str], matrix: np.ndarray, group_ids: list[str]) -> dict[str, np.ndarray]:
    index = {spin_id: position for position, spin_id in enumerate(spin_ids)}
    return {group_id: matrix[index[group_id]] for group_id in group_ids}


def pair_map(catalog: dict[str, dict], group_ids: list[str], name: str) -> dict[str, list[tuple[int, int]]]:
    if name == "near":
        return {group: [tuple(map(int, pair)) for pair in catalog[group]["near"]] for group in group_ids}
    return {group: [tuple(map(int, pair)) for pair in catalog[group]["mid"]] for group in group_ids}


def distance_block(catalog: dict[str, dict], group_ids: list[str], features: dict[str, np.ndarray]) -> dict:
    near = summarize_groups(_group_stats(pair_map(catalog, group_ids, "near"), features))
    mid = summarize_groups(_group_stats(pair_map(catalog, group_ids, "mid"), features))
    passed = {group: [int(azimuth) for azimuth in catalog[group]["passed"]] for group in group_ids}
    far = {
        "d20": summarize_groups(_group_stats({group: offset_pairs(passed[group], 4) for group in group_ids}, features)),
        "d90": summarize_groups(_group_stats({group: offset_pairs(passed[group], 18) for group in group_ids}, features)),
    }
    return {"d5": near, "d10": mid, **far}


def score_split(
    catalog: dict[str, dict],
    spin_ids: list[str],
    matrix: np.ndarray,
    group_ids: list[str],
    cross_views: dict[str, int] | None,
    diagnostics: bool,
) -> dict:
    features = tables_for(spin_ids, matrix, group_ids)
    distances = distance_block(catalog, group_ids, features)
    near_views = {}
    for group, pairs in pair_map(catalog, group_ids, "near").items():
        near_views[group] = sorted({azimuth for pair in pairs for azimuth in pair})
    stats = representation_stats(features, near_views)
    payload = {"distance": distances, "collapse": stats, "per_group_d5": _group_stats(pair_map(catalog, group_ids, "near"), features)}
    if diagnostics and cross_views is not None:
        payload["cross_cosine"] = cross_group_cosine(features, cross_views)
        payload["neighbor"] = neighbor_diagnostics(pair_map(catalog, group_ids, "near"), features)
        payload["retrieval"] = holdout_retrieval(features)
    return payload


def run_arm(
    name: str,
    model: ResidualReadout,
    schedule: dict,
    partner_key: str,
    table: torch.Tensor,
    spin_index: dict[str, int],
    bank: torch.Tensor,
    bank_groups: torch.Tensor,
    code_of: dict[str, int],
    catalog: dict[str, dict],
    spin_ids: list[str],
    cpu_table: np.ndarray,
    holdout: list[str],
    fit: list[str],
    cross_views: dict[str, int],
    device: torch.device,
) -> dict:
    arm_dir = OUT / name
    arm_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate(0), weight_decay=WEIGHT_DECAY)
    group_index = torch.tensor([spin_index[group] for group in schedule["group"].tolist()], device=device)
    sample_code = torch.tensor([code_of[group] for group in schedule["group"].tolist()], device=device)
    anchor = torch.tensor(schedule["anchor"].astype(np.int64), device=device)
    partner = torch.tensor(schedule[partner_key].astype(np.int64), device=device)
    history = []
    checkpoints = []
    log_path = arm_dir / "history.jsonl"
    if log_path.exists():
        log_path.unlink()

    def capture(updates: int) -> dict:
        model.eval()
        learned = apply_readout(model, cpu_table, device)
        frozen_hold = score_split(catalog, spin_ids, cpu_table, holdout, cross_views, diagnostics=updates in (0, STEPS))
        learned_hold = score_split(catalog, spin_ids, learned, holdout, cross_views, diagnostics=updates in (0, STEPS))
        frozen_fit = score_split(catalog, spin_ids, cpu_table, fit, None, diagnostics=False)
        learned_fit = score_split(catalog, spin_ids, learned, fit, None, diagnostics=False)
        model.train()
        row = {
            "updates": updates,
            "holdout": {"frozen": frozen_hold, "learned": learned_hold},
            "fit": {
                "frozen_d5": frozen_fit["distance"]["d5"]["mean"],
                "learned_d5": learned_fit["distance"]["d5"]["mean"],
            },
        }
        checkpoints.append(row)
        if updates in EVAL_STEPS:
            torch.save({"updates": updates, "model": model.state_dict()}, arm_dir / f"checkpoint_{updates:05d}.pt")
        return row

    capture(0)
    progress = tqdm(range(STEPS), desc=name, unit="step")
    for step in progress:
        start = step * BATCH_GROUPS
        stop = start + BATCH_GROUPS
        groups = group_index[start:stop]
        frozen_i = table[groups, anchor[start:stop]]
        frozen_j = table[groups, partner[start:stop]]
        keep = bank_keep(sample_code[start:stop], bank_groups)
        if step == 0:
            health = teacher_health(frozen_i, bank, keep)
            masked = int((~keep).sum(dim=1)[0])
            if masked != 8 or int(keep.sum(dim=1)[0]) != bank.shape[0] - 8:
                raise RuntimeError("the bank mask does not drop exactly one linked group")
            if health["max_probability"] > 0.99 or health["entropy_ratio"] > 0.98 or health["entropy_ratio"] < 0.02:
                write_json(arm_dir / "teacher_health.json", health)
                raise RuntimeError(f"teacher relation distribution is degenerate: {health}")
            write_json(arm_dir / "teacher_health.json", health)
        for param_group in optimizer.param_groups:
            param_group["lr"] = learning_rate(step)
        student_i = model(frozen_i)
        student_j = model(frozen_j)
        if step == 0:
            gap = float((student_i - frozen_i).abs().max())
            if gap > 1e-4:
                raise RuntimeError(f"initial readout differs from frozen CLS by {gap}")
        _loss, terms = relational_loss(student_i, student_j, frozen_i, frozen_j, bank, keep, TAU, MIX)
        if not torch.isfinite(terms["temporal"]) or not torch.isfinite(terms["preserve"]):
            raise RuntimeError(f"{name} produced a non-finite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        terms["temporal"].backward(retain_graph=True)
        grad_temporal = parameter_grad_norm(model)
        optimizer.zero_grad(set_to_none=True)
        terms["preserve"].backward(retain_graph=True)
        grad_preserve = parameter_grad_norm(model)
        optimizer.zero_grad(set_to_none=True)
        loss = terms["temporal"] + terms["preserve"]
        loss.backward()
        grad_total = float(torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP))
        if step == 0 and (grad_temporal <= 0.0 or grad_preserve > 1e-4):
            raise RuntimeError(
                f"init gradients are temporal {grad_temporal:.3e}, preserve {grad_preserve:.3e}"
            )
        optimizer.step()
        with torch.no_grad():
            residual = model.residual(torch.cat([frozen_i, frozen_j], dim=0))
            residual_norm = torch.linalg.vector_norm(residual, dim=-1)
        row = {
            "step": step + 1,
            "lr": learning_rate(step),
            "loss": float(loss.detach()),
            "temporal": float(terms["temporal"].detach()),
            "preserve": float(terms["preserve"].detach()),
            "residual_mean": float(residual_norm.mean()),
            "residual_max": float(residual_norm.max()),
            "grad_temporal": grad_temporal,
            "grad_preserve": grad_preserve,
            "grad_total": grad_total,
        }
        history.append(row)
        with log_path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        progress.set_postfix(
            loss=f"{row['loss']:.4f}",
            temporal=f"{row['temporal']:.4f}",
            preserve=f"{row['preserve']:.5f}",
            refresh=False,
        )
        if (step + 1) in EVAL_STEPS:
            capture(step + 1)
    if len(history) != STEPS:
        raise RuntimeError(f"{name} ran {len(history)} updates")
    write_json(arm_dir / "metrics.json", {"history_tail": history[-1], "checkpoints": checkpoints})
    return {"history": history, "checkpoints": checkpoints}


def compact_checkpoint(row: dict) -> dict:
    frozen = row["holdout"]["frozen"]
    learned = row["holdout"]["learned"]
    return {
        "updates": row["updates"],
        "fit_d5_frozen": row["fit"]["frozen_d5"],
        "fit_d5_learned": row["fit"]["learned_d5"],
        "hold_d5_frozen": frozen["distance"]["d5"]["mean"],
        "hold_d5_learned": learned["distance"]["d5"]["mean"],
        "hold_d5_p95_frozen": frozen["distance"]["d5"]["p95"],
        "hold_d5_p95_learned": learned["distance"]["d5"]["p95"],
        "rank_frozen": frozen["collapse"]["normalized_effective_rank"],
        "rank_learned": learned["collapse"]["normalized_effective_rank"],
        "variance_frozen": frozen["collapse"]["mean_variance"],
        "variance_learned": learned["collapse"]["mean_variance"],
    }


def decide(main: dict, control: dict) -> dict:
    final = main["checkpoints"][-1]
    control_final = control["checkpoints"][-1]
    if final["updates"] != STEPS or control_final["updates"] != STEPS:
        raise RuntimeError("the decision checkpoint is not the 1000-step model")
    frozen = final["holdout"]["frozen"]
    learned = final["holdout"]["learned"]
    frozen_point = {
        "d5": frozen["distance"]["d5"]["mean"],
        "normalized_effective_rank": frozen["collapse"]["normalized_effective_rank"],
        "mean_variance": frozen["collapse"]["mean_variance"],
        "cross_cosine": frozen["cross_cosine"]["mean"],
    }
    learned_point = {
        "d5": learned["distance"]["d5"]["mean"],
        "normalized_effective_rank": learned["collapse"]["normalized_effective_rank"],
        "mean_variance": learned["collapse"]["mean_variance"],
        "cross_cosine": learned["cross_cosine"]["mean"],
    }
    bootstrap = paired_bootstrap(frozen["per_group_d5"], learned["per_group_d5"], seed=SEED)
    fit_ratio = final["fit"]["learned_d5"] / final["fit"]["frozen_d5"]
    decision = judge_pilot(frozen_point, learned_point, bootstrap, fit_ratio)
    start_loss = main["history"][0]["temporal"]
    end_loss = main["history"][-1]["temporal"]
    residual = main["history"][-1]["residual_mean"]
    relative_drop = (start_loss - end_loss) / max(abs(start_loss), 1e-12)
    if residual < 1e-4 and relative_drop < 0.01:
        decision["verdict"] = "optimization"
    control_ratio = control_final["holdout"]["learned"]["distance"]["d5"]["mean"] / control_final["holdout"]["frozen"]["distance"]["d5"]["mean"]
    locality = compare_locality(decision["d5_ratio"], control_ratio)
    return {
        "main": decision,
        "bootstrap": bootstrap,
        "locality": locality,
        "locality_claim": bool(decision["verdict"] == "pass" and locality == "main_lower"),
        "fit_d5_ratio": float(fit_ratio),
        "control_d5_ratio": float(control_ratio),
        "temporal_loss_start": start_loss,
        "temporal_loss_end": end_loss,
        "residual_mean_end": residual,
        "main_curve": [compact_checkpoint(row) for row in main["checkpoints"]],
        "control_curve": [compact_checkpoint(row) for row in control["checkpoints"]],
        "main_final_diagnostics": {
            "d20_frozen": frozen["distance"]["d20"]["mean"],
            "d20_learned": learned["distance"]["d20"]["mean"],
            "d90_frozen": frozen["distance"]["d90"]["mean"],
            "d90_learned": learned["distance"]["d90"]["mean"],
            "neighbor_frozen": frozen["neighbor"],
            "neighbor_learned": learned["neighbor"],
            "retrieval_frozen": frozen["retrieval"],
            "retrieval_learned": learned["retrieval"],
            "effective_rank_frozen": frozen["collapse"]["effective_rank"],
            "effective_rank_learned": learned["collapse"]["effective_rank"],
        },
        "official_selection_used": False,
    }


def write_report(payload: dict) -> None:
    decision = payload["decision"]["main"]
    boot = payload["decision"]["bootstrap"]
    curve = payload["decision"]["main_curve"][-1]
    control = payload["decision"]["control_curve"][-1]
    diag = payload["decision"]["main_final_diagnostics"]
    lines = [
        "# Relational readout pilot",
        "",
        "이 숫자는 ABO train 내부 holdout이다. 공식 selection, ABO validation, CORe50, DAVIS는 열지 않았다.",
        "",
        f"판정: **{decision['verdict']}**. Locality 비교: {payload['decision']['locality']}.",
        "",
        f"Holdout D(5°) {curve['hold_d5_frozen']:.6f} → {curve['hold_d5_learned']:.6f} (ratio {decision['d5_ratio']:.4f}).",
        f"Normalized rank ratio {decision['rank_ratio']:.4f}, variance ratio {decision['variance_ratio']:.4f}, cross-group cosine rise {decision['cross_rise']:.5f}.",
        f"Paired bootstrap delta {boot['mean_delta']:.6f}, 95% CI [{boot['ci95'][0]:.6f}, {boot['ci95'][1]:.6f}], groups improved {boot['fraction_improved']:.3f}.",
        f"Fit D(5°) ratio {payload['decision']['fit_d5_ratio']:.4f}. Control D(5°) ratio {payload['decision']['control_d5_ratio']:.4f}.",
        f"Temporal loss {payload['decision']['temporal_loss_start']:.5f} → {payload['decision']['temporal_loss_end']:.5f}. Residual mean {payload['decision']['residual_mean_end']:.5f}.",
        "",
        f"D(20°) {diag['d20_frozen']:.6f} → {diag['d20_learned']:.6f}. D(90°) {diag['d90_frozen']:.6f} → {diag['d90_learned']:.6f}.",
        f"Margin {diag['neighbor_frozen']['margin']:.5f} → {diag['neighbor_learned']['margin']:.5f}. Top-1 flip {diag['neighbor_frozen']['top1_flip']:.4f} → {diag['neighbor_learned']['top1_flip']:.4f}.",
        f"Internal holdout mAP {diag['retrieval_frozen']['mAP']:.4f} → {diag['retrieval_learned']['mAP']:.4f}, R@1 {diag['retrieval_frozen']['recall_at_1']:.4f} → {diag['retrieval_learned']['recall_at_1']:.4f}.",
        "",
        f"Nonlocal coverage {payload['nonlocal']['coverage']:.4f}, mean distance gap {payload['nonlocal']['gap_mean']:.5f}, 20° draws {payload['nonlocal']['offset_20']}, 90° draws {payload['nonlocal']['offset_90']}.",
        f"Schedule near fraction {payload['schedule']['near_fraction']:.4f}. Excluded previously used groups {payload['manifest']['n_excluded']}.",
    ]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


def smoke(model: ResidualReadout, schedule: dict, table: torch.Tensor, spin_index: dict[str, int], bank: torch.Tensor, bank_groups: torch.Tensor, code_of: dict[str, int], device: torch.device) -> dict:
    probe = ResidualReadout().to(device)
    probe.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(probe.parameters(), lr=learning_rate(0), weight_decay=WEIGHT_DECAY)
    group_index = torch.tensor([spin_index[group] for group in schedule["group"][: BATCH_GROUPS * 2].tolist()], device=device)
    sample_code = torch.tensor([code_of[group] for group in schedule["group"][: BATCH_GROUPS * 2].tolist()], device=device)
    anchor = torch.tensor(schedule["anchor"][: BATCH_GROUPS * 2].astype(np.int64), device=device)
    partner = torch.tensor(schedule["partner"][: BATCH_GROUPS * 2].astype(np.int64), device=device)
    losses = []
    for step in range(2):
        start = step * BATCH_GROUPS
        stop = start + BATCH_GROUPS
        frozen_i = table[group_index[start:stop], anchor[start:stop]]
        frozen_j = table[group_index[start:stop], partner[start:stop]]
        keep = bank_keep(sample_code[start:stop], bank_groups)
        for param_group in optimizer.param_groups:
            param_group["lr"] = learning_rate(step)
        student_i = probe(frozen_i)
        student_j = probe(frozen_j)
        if step == 0 and float((student_i - frozen_i).abs().max()) > 1e-4:
            raise RuntimeError("smoke init does not match the frozen CLS")
        _loss, terms = relational_loss(student_i, student_j, frozen_i, frozen_j, bank, keep, TAU, MIX)
        if step == 0 and float(terms["preserve"]) > 1e-4:
            raise RuntimeError(f"smoke preserve loss is {float(terms['preserve'])}")
        optimizer.zero_grad(set_to_none=True)
        (terms["temporal"] + terms["preserve"]).backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), GRAD_CLIP)
        optimizer.step()
        losses.append(float((terms["temporal"] + terms["preserve"]).detach()))
    if not np.isfinite(losses).all():
        raise RuntimeError("smoke loss is not finite")
    if float(probe.fc2.weight.abs().max()) <= 0.0:
        raise RuntimeError("two smoke steps left W2 at zero")
    result = {"steps": 2, "loss": losses, "w2_max_abs": float(probe.fc2.weight.detach().abs().max())}
    write_json(OUT / "smoke.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    started = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    prepared = prepare()
    catalog = prepared["catalog"]
    manifest = prepared["manifest"]
    spin_ids = manifest["fit_groups"] + manifest["holdout_groups"]
    if set(manifest["fit_groups"]) & set(manifest["holdout_groups"]):
        raise RuntimeError("fit and holdout overlap after preparation")
    table = load_or_encode(catalog, spin_ids, device)
    vectors = vector_maps(spin_ids, table, catalog)
    assigned = attach_nonlocal(prepared["schedule"], subset_catalog(catalog, manifest["fit_groups"]), vectors)
    write_json(
        OUT / "config.json",
        {
            "method": "frozen_dinov2_cls_residual_relational",
            "mlp": "768-128-768",
            "bias": False,
            "max_residual_norm": MAX_RESIDUAL_NORM,
            "tau": TAU,
            "mix": MIX,
            "loss": "temporal_kl + preserve_cosine",
            "optimizer": "AdamW",
            "lr_base": 1e-3,
            "lr_floor": 1e-4,
            "warmup_steps": 50,
            "weight_decay": WEIGHT_DECAY,
            "grad_clip": GRAD_CLIP,
            "steps": STEPS,
            "batch_groups": BATCH_GROUPS,
            "seed": SEED,
            "eval_steps": list(EVAL_STEPS),
            "decision_checkpoint": STEPS,
            "augmentation": False,
            "backbone": "frozen dinov2_vitb14 final CLS",
        },
    )
    write_json(OUT / "nonlocal.json", {key: value for key, value in assigned.items() if not isinstance(value, np.ndarray)})
    device_table = torch.from_numpy(table).to(device)
    spin_index = {spin_id: index for index, spin_id in enumerate(spin_ids)}
    code_of = {group: index for index, group in enumerate(manifest["fit_groups"])}
    bank_rows = []
    bank_codes = []
    for group in manifest["fit_groups"]:
        for azimuth in manifest["bank"][group]:
            bank_rows.append(table[spin_index[group], int(azimuth)])
            bank_codes.append(code_of[group])
    bank = torch.from_numpy(np.stack(bank_rows)).to(device)
    bank_groups = torch.tensor(bank_codes, device=device)
    model = make_model(device)
    torch.save(model.state_dict(), OUT / "init.pt")
    smoke_result = smoke(model, assigned, device_table, spin_index, bank, bank_groups, code_of, device)
    print("smoke", json.dumps(smoke_result), flush=True)
    if not args.train:
        print(f"smoke only, elapsed {time.time() - started:.1f}s", flush=True)
        return
    model.load_state_dict(torch.load(OUT / "init.pt", map_location=device, weights_only=True))
    main_result = run_arm(
        "main",
        model,
        assigned,
        "partner",
        device_table,
        spin_index,
        bank,
        bank_groups,
        code_of,
        catalog,
        spin_ids,
        table,
        manifest["holdout_groups"],
        manifest["fit_groups"],
        manifest["cross_views"],
        device,
    )
    control_model = make_model(device)
    control_model.load_state_dict(torch.load(OUT / "init.pt", map_location=device, weights_only=True))
    control_result = run_arm(
        "control",
        control_model,
        assigned,
        "nonlocal",
        device_table,
        spin_index,
        bank,
        bank_groups,
        code_of,
        catalog,
        spin_ids,
        table,
        manifest["holdout_groups"],
        manifest["fit_groups"],
        manifest["cross_views"],
        device,
    )
    decision = decide(main_result, control_result)
    payload = {
        "decision": decision,
        "nonlocal": {key: value for key, value in assigned.items() if not isinstance(value, np.ndarray)},
        "schedule": manifest["schedule_preview"],
        "manifest": {
            "n_excluded": manifest["n_excluded"],
            "n_pool": manifest["n_pool"],
            "exclusion_counts": manifest["exclusion_counts"],
            "listing_audit": manifest["listing_audit"],
            "holdout_near_pairs": manifest["holdout_near_pairs"],
        },
        "elapsed_s": time.time() - started,
    }
    # The saved schedule fraction can change after nonlocal replacement.
    payload["schedule"] = {
        **manifest["schedule_preview"],
        "near_fraction_after_replacement": assigned["near_fraction"],
        "replaced_draws": assigned["replaced_draws"],
    }
    write_json(OUT / "decision.json", payload)
    write_report(payload)
    print(json.dumps(_plain({"verdict": decision["main"]["verdict"], "locality": decision["locality"], "d5_ratio": decision["main"]["d5_ratio"]})), flush=True)


if __name__ == "__main__":
    main()
