"""Smoothness-driven self-distillation, one fixed 500-step pilot.

The proposed student matches a frozen DINOv2 5-view teacher. The control uses
the same inputs and budget with the frozen single-view feature as the target.
No retrieval loss, labels, or CORe50 training. Test and DAVIS stay closed.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pilot_constrained_whole import load_eval_images  # noqa: E402
from pilot_whole_partial import (  # noqa: E402
    SELECTION,
    SHIFTS,
    SPLIT,
    load_manifest,
    score_method,
    shift_white,
    uniform_average,
    write_json,
)
from smoothie.engine.spatial_objective import family_mean_delta  # noqa: E402
from smoothie.models.frozen import FrozenEncoder  # noqa: E402
from smoothie.models.smoothie import FROZEN_BLOCKS, load_dinov2_vitb14, normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "smooth_distill"
CACHE = ROOT / "outputs" / "smoothie_analysis" / "whole_partial" / "cache"
CHECKPOINT = ROOT / "outputs" / "smoothie_analysis" / "constrained_whole" / "checkpoint_step500.pt"
STEPS = 500
BATCH = 32
LR = 1e-5
WEIGHT_DECAY = 0.05
CLIP = 1.0
SEED = 0


class BlockStudent(nn.Module):
    """Frozen DINOv2 with the last two blocks and the final LayerNorm open."""

    def __init__(self):
        super().__init__()
        self.backbone = load_dinov2_vitb14()
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        for block in self.backbone.blocks[FROZEN_BLOCKS:]:
            for parameter in block.parameters():
                parameter.requires_grad_(True)
        for parameter in self.backbone.norm.parameters():
            parameter.requires_grad_(True)
        names = [name for name, parameter in self.named_parameters() if parameter.requires_grad]
        allowed = tuple(f"backbone.blocks.{index}." for index in range(FROZEN_BLOCKS, 12))
        if not names or any(not (name.startswith(allowed) or name.startswith("backbone.norm.")) for name in names):
            raise RuntimeError(f"unexpected trainable parameters: {names}")
        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def encode_cls(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone.prepare_tokens_with_masks(images)
        with torch.no_grad():
            for block in self.backbone.blocks[:FROZEN_BLOCKS]:
                tokens = block(tokens)
        tokens = tokens.detach()
        for block in self.backbone.blocks[FROZEN_BLOCKS:]:
            tokens = block(tokens)
        tokens = self.backbone.norm(tokens)
        return tokens[:, 0]

    def trainable_state(self) -> dict[str, torch.Tensor]:
        return {name: parameter.detach().cpu().clone() for name, parameter in self.named_parameters() if parameter.requires_grad}

    def load_trainable(self, state: dict[str, torch.Tensor]) -> None:
        own = dict(self.named_parameters())
        missing = [name for name, parameter in own.items() if parameter.requires_grad and name not in state]
        if missing:
            raise RuntimeError(f"missing student weights: {missing}")
        for name, value in state.items():
            own[name].data.copy_(value.to(own[name].device, dtype=own[name].dtype))


def progress(stage: str, **extra) -> None:
    payload = {"stage": stage, **extra}
    write_json(OUT / "progress.json", payload)
    print(json.dumps(payload), flush=True)


def fingerprint(path: Path) -> dict:
    stat = path.stat()
    return {"size": stat.st_size, "mtime": stat.st_mtime}


def cosine_distill(student: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    left = F.normalize(student, dim=-1)
    right = F.normalize(target, dim=-1)
    return (1.0 - (left * right).sum(dim=-1)).mean()


def mean_cosine(left: np.ndarray, right: np.ndarray) -> float:
    left = left / np.linalg.norm(left, axis=1, keepdims=True)
    right = right / np.linalg.norm(right, axis=1, keepdims=True)
    return float((left * right).sum(axis=1).mean())


def train_views(manifest: dict) -> list[dict]:
    hold_families = set(manifest["internal_holdout_families"])
    hold_spins = {row["spin_id"] for row in manifest["hold_spins"]}
    views = []
    for family, row in manifest["families"].items():
        if family in hold_families or row["spin_id"] in hold_spins:
            raise RuntimeError("a training family overlaps the holdout")
        path = CACHE / f"{row['spin_id']}.npz"
        with np.load(path) as data:
            azimuths = sorted(int(key[1:]) for key in data.files if key.startswith("w"))
        if not azimuths:
            raise RuntimeError(f"{row['spin_id']} has no cached whole view")
        for azimuth in azimuths:
            views.append({"family": family, "spin_id": row["spin_id"], "azimuth": azimuth})
    split = json.loads(SPLIT.read_text())
    official = {spin_id for group in split["groups"] if group["split"] in {"val", "test"} for spin_id in group["spin_ids"]}
    if {view["spin_id"] for view in views} & official or hold_spins & official:
        raise RuntimeError("train or holdout spins intersect ABO validation or test")
    return views


def load_images(views: list[dict]) -> list[np.ndarray]:
    by_spin: dict[str, dict] = {}
    images = []
    for view in views:
        if view["spin_id"] not in by_spin:
            by_spin[view["spin_id"]] = np.load(CACHE / f"{view['spin_id']}.npz")
        images.append(np.array(by_spin[view["spin_id"]][f"w{view['azimuth']}"], dtype=np.uint8, copy=True))
    for data in by_spin.values():
        data.close()
    return images


def encode_units(model, device: torch.device, images: list[np.ndarray], five: bool) -> np.ndarray:
    def encode(batch):
        with torch.inference_mode():
            return model.encode_cls(normalize_uint8(batch, device))

    model.eval()
    if five:
        with torch.inference_mode():
            parts = [uniform_average(encode, images[start : start + 128]) for start in range(0, len(images), 128)]
        return np.concatenate(parts, axis=0)
    rows = []
    for start in range(0, len(images), 64):
        tensor = torch.stack([torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).contiguous() for image in images[start : start + 64]])
        with torch.inference_mode():
            rows.append(F.normalize(model.encode_cls(normalize_uint8(tensor, device)), dim=-1).float().cpu())
    return torch.cat(rows).numpy()


def make_schedule(n_views: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    picks = np.stack([rng.choice(n_views, size=BATCH, replace=False) for _ in range(STEPS)])
    shifts = rng.integers(0, len(SHIFTS), size=(STEPS, BATCH))
    return picks.astype(np.int64), shifts.astype(np.int64)


def train_role(name: str, model: BlockStudent, device: torch.device, images: list[np.ndarray], targets: np.ndarray, picks: np.ndarray, shifts: np.ndarray, errors: list) -> None:
    try:
        torch.cuda.set_device(device)
        model.train()
        frozen_probe = model.backbone.blocks[0].norm1.weight.detach().cpu().clone()
        initial = model.trainable_state()
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)
        history = []
        for step in range(STEPS):
            batch_images = [shift_white(images[int(index)], *SHIFTS[int(shift)]) for index, shift in zip(picks[step], shifts[step])]
            tensor = torch.stack([torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).contiguous() for image in batch_images])
            target = torch.from_numpy(targets[picks[step]]).to(device)
            student = model.encode_cls(normalize_uint8(tensor, device))
            loss = cosine_distill(student, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, CLIP))
            optimizer.step()
            with torch.no_grad():
                cosine = float((F.normalize(student, dim=-1) * F.normalize(target, dim=-1)).sum(dim=-1).mean())
            history.append({"step": step + 1, "loss": float(loss.detach()), "cosine": cosine, "grad_norm": grad_norm})
            if step + 1 in {1, 50, 250, 500}:
                print(json.dumps({"model": name, "step": step + 1, "loss": history[-1]["loss"], "cosine": cosine, "grad_norm": grad_norm}), flush=True)
            if not np.isfinite(history[-1]["loss"]):
                raise RuntimeError(f"{name} loss is not finite")
        if not torch.equal(model.backbone.blocks[0].norm1.weight.detach().cpu(), frozen_probe):
            raise RuntimeError(f"{name} changed a frozen block")
        changed = model.trainable_state()
        movement = float(np.mean([torch.linalg.vector_norm(changed[key] - initial[key]).item() for key in initial]))
        torch.save({"trainable": changed, "step": STEPS, "role": name}, OUT / f"{name}.pt")
        with (OUT / f"{name}_history.jsonl").open("w") as handle:
            for row in history:
                handle.write(json.dumps(row) + "\n")
        grads = [row["grad_norm"] for row in history]
        write_json(OUT / f"{name}_train.json", {"movement_l2_mean": movement, "loss_start": history[0]["loss"], "loss_end": history[-1]["loss"], "cosine_start": history[0]["cosine"], "cosine_end": history[-1]["cosine"], "grad_norm_start": history[0]["grad_norm"], "grad_norm_end": history[-1]["grad_norm"], "grad_norm_median": float(np.median(grads))})
        del model
        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        errors.append(exc)
        raise


def public(scored: dict) -> dict:
    keys = ("d5", "d5_p95", "d90", "rank", "variance", "map", "recall_at_1", "forwards_per_image", "d5_relative_reduction", "d90_ratio", "rank_fraction_of_frozen", "variance_fraction_of_frozen", "d5_family_delta", "map_delta_vs_frozen", "recall_delta_vs_frozen")
    return {key: scored[key] for key in keys if key in scored}


def diagnose(proposed: dict, control: dict, init_teacher_cosine: float, teacher_cosine: dict) -> dict:
    proposed_gain = proposed["train"]["cosine_end"] - proposed["train"]["cosine_start"]
    closer = teacher_cosine["proposed"] - init_teacher_cosine
    reasons = []
    if proposed["train"]["grad_norm_median"] < 1e-3 or (proposed["train"]["movement_l2_mean"] < 1e-3 and proposed_gain < 0.01):
        reasons.append("block_update_is_weak")
    if closer > 0.002 and proposed["recovery_of_teacher_d5"] < 0.5:
        reasons.append("matches_shifted_teacher_without_real_5deg_smoothness")
    if proposed_gain > 0.01 and closer <= 0.002 and proposed["recovery_of_teacher_d5"] < 0.5:
        reasons.append("training_shift_fits_but_does_not_transfer_to_heldout_views")
    if proposed["recovery_of_teacher_d5"] < 0.5 and abs(proposed["recovery_of_teacher_d5"] - control["recovery_of_teacher_d5"]) < 0.1:
        reasons.append("five_view_target_does_not_change_smoothness_beyond_control")
    if not reasons:
        reasons.append("no_single_failure_mode_beyond_the_recorded_distances")
    return {
        "proposed_train_cosine_gain": proposed_gain,
        "control_train_cosine_gain": control["train"]["cosine_end"] - control["train"]["cosine_start"],
        "proposed_holdout_teacher_cosine_minus_init": closer,
        "reasons": reasons,
    }


def run_official() -> dict:
    """ABO validation and CORe50 development, only after the internal gate passes."""
    from eval_constrained_official import (
        as_map,
        abo_public,
        category_rows,
        check_equivalence,
        d90_group_equal,
        encode_bank,
        load_abo,
        load_core,
        object_delta,
        plain,
    )
    from eval_frozen_baseline import OUT as BASELINE
    from eval_frozen_baseline import _protocol_from_cache
    from select_smoothie import core50_protocol
    from smoothie.data.core50 import TEST_CATEGORIES, TEST_GALLERY_SESSION, TEST_QUERY_SESSIONS, assert_development
    from smoothie.engine.benchmarks import average_object_then_session, evaluate_abo, evaluate_core50
    from smoothie.engine.selection import select_checkpoint

    official_dir = OUT / "official_dev"
    if (official_dir / "report.json").exists():
        raise RuntimeError("the official distill report already exists")
    protocol = _protocol_from_cache()
    if protocol.get("split") != "val":
        raise RuntimeError("ABO protocol is not validation")
    core_protocol = core50_protocol()
    assert_development(core_protocol)
    manifest_frames = json.loads((BASELINE / "core50_manifest.json").read_text())["frames"]
    sessions = {row["session"] for row in manifest_frames}
    if sessions & ({TEST_GALLERY_SESSION} | set(TEST_QUERY_SESSIONS)) or any(row.get("category") in TEST_CATEGORIES for row in manifest_frames):
        raise RuntimeError("CORe50 cache contains a test session or category")
    progress("official_load")
    device0 = torch.device("cuda:0")
    device1 = torch.device("cuda:1")
    model0 = BlockStudent().to(device0).eval()
    model1 = BlockStudent().to(device1).eval()
    equivalence = check_equivalence([(model0, device0), (model1, device1)])
    workers = [(model0, device0), (model1, device1)] if equivalence["passed"] else [(model0, device0)]
    abo_keys, abo_images = load_abo()
    progress("official_abo", frames=len(abo_images), gpus=len(workers))
    abo = {
        "frozen": as_map(abo_keys, encode_bank(workers, abo_images, "single")),
        "frozen_5view": as_map(abo_keys, encode_bank(workers, abo_images, "five")),
    }
    for name in ("proposed", "control"):
        state = torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=True)
        for model, _device in workers:
            model.load_trainable(state["trainable"])
            model.eval()
        abo[name] = as_map(abo_keys, encode_bank(workers, abo_images, "single"))
    del abo_images
    core_keys, core_images = load_core()
    progress("official_core50", frames=len(core_images))
    for model, _device in workers:
        fresh = BlockStudent()
        model.load_trainable(fresh.trainable_state())
        model.eval()
        del fresh
    core = {
        "frozen": as_map(core_keys, encode_bank(workers, core_images, "single")),
        "frozen_5view": as_map(core_keys, encode_bank(workers, core_images, "five")),
    }
    for name in ("proposed", "control"):
        state = torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=True)
        for model, _device in workers:
            model.load_trainable(state["trainable"])
            model.eval()
        core[name] = as_map(core_keys, encode_bank(workers, core_images, "single"))
    del core_images, model0
    if len(workers) > 1:
        del model1
    torch.cuda.empty_cache()
    metas = [json.loads(path.read_text()) for path in sorted((BASELINE / "abo_cache").glob("*.json"))]
    published = json.loads((BASELINE / "comparison.json").read_text())
    abo_scored = {}
    for name, features in abo.items():
        scored = evaluate_abo(protocol, features)
        scored.pop("pair_index", None)
        public_row = abo_public(scored, features, protocol, metas)
        public_row["forwards_per_image"] = 5 if name == "frozen_5view" else 1
        public_row["d90"] = d90_group_equal(protocol, features)
        abo_scored[name] = public_row
    published_abo = published["abo_validation"]["dinov2_vitb14"]
    published_core = published["core50_development"]["dinov2_vitb14"]
    frozen_gap = abs(abo_scored["frozen"]["d5"] - published_abo["smoothness"]["primary_mean_d"])
    if frozen_gap > 1e-6:
        raise RuntimeError(f"recomputed frozen ABO validation D(5°) does not match the published number: {frozen_gap}")
    core_scored = {}
    rows = {}
    for name, features in core.items():
        official = evaluate_core50(core_protocol, features)
        detail = category_rows(core_protocol, features)
        reproduced = average_object_then_session(detail)
        if abs(reproduced["mAP"] - official["same_category"]["mAP"]) > 1e-8:
            raise RuntimeError("same-category rows do not match evaluate_core50")
        core_scored[name] = official
        rows[name] = detail
    if abs(core_scored["frozen"]["same_category"]["mAP"] - published_core["same_category"]["mAP"]) > 1e-6:
        raise RuntimeError("recomputed frozen CORe50 development does not match the published mAP")
    contrasts = {
        left + "_to_" + right: {
            "mAP": object_delta(rows[left], rows[right], "mAP"),
            "recall_at_1": object_delta(rows[left], rows[right], "recall_at_1"),
        }
        for left, right in (("frozen", "proposed"), ("frozen", "control"), ("control", "proposed"), ("frozen", "frozen_5view"))
    }
    frozen_reference = {
        "primary_mean_d": published_abo["smoothness"]["primary_mean_d"],
        "normalized_effective_rank": published_abo["collapse"]["normalized_effective_rank"],
        "mean_variance": published_abo["collapse"]["mean_variance"],
        "same_category_mAP": published_core["same_category"]["mAP"],
        "same_category_recall_at_1": published_core["same_category"]["recall_at_1"],
    }
    selection = {}
    for name in ("proposed", "control"):
        decision = select_checkpoint(
            [{
                "name": name,
                "epoch": STEPS,
                "primary_mean_d": abo_scored[name]["d5"],
                "primary_p95": abo_scored[name]["p95"],
                "normalized_effective_rank": abo_scored[name]["rank"],
                "mean_variance": abo_scored[name]["variance"],
                "same_category_mAP": core_scored[name]["same_category"]["mAP"],
                "same_category_recall_at_1": core_scored[name]["same_category"]["recall_at_1"],
            }],
            frozen_reference,
        )
        selection[name] = {"selected": decision["selected"], "rejected": decision["rejected"], "passed": decision["selected"] != "frozen_dinov2"}
    payload = {
        "official_eval": True,
        "splits": {"abo": "validation", "core50": "development", "test": False, "davis": False},
        "selection_json_updated": False,
        "equivalence": equivalence,
        "abo_validation": abo_scored,
        "core50_development": {name: {"mAP": core_scored[name]["same_category"]["mAP"], "recall_at_1": core_scored[name]["same_category"]["recall_at_1"]} for name in core_scored},
        "core50_object_paired": contrasts,
        "selection_in_memory_only": selection,
    }
    write_json(official_dir / "report.json", plain(payload))
    return plain(payload)


def main() -> None:
    if SHIFTS != ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)):
        raise RuntimeError("the student shifts are not the fixed 5-view shifts")
    if (OUT / "report.json").exists():
        raise RuntimeError("the distill report already exists and will not be overwritten")
    OUT.mkdir(parents=True, exist_ok=True)
    guards = {str(path): fingerprint(path) for path in (SELECTION, CHECKPOINT, CACHE)}
    manifest = load_manifest()
    views = train_views(manifest)
    families = {view["family"] for view in views}
    if families & set(manifest["internal_holdout_families"]):
        raise RuntimeError("training families overlap the evaluation families")
    progress("index", train_views=len(views), train_families=len(families), holdout_families=len(manifest["internal_holdout_families"]))
    images = load_images(views)
    device0 = torch.device("cuda:0")
    teacher_path = OUT / "teacher_features.npz"
    if teacher_path.exists():
        stored = np.load(teacher_path)
        frozen_target = np.array(stored["frozen"], copy=True)
        five_target = np.array(stored["teacher"], copy=True)
        if len(frozen_target) != len(views):
            raise RuntimeError("the reused teacher cache does not match the training views")
    else:
        progress("teacher_cache")
        model = BlockStudent().to(device0)
        model.eval()
        probe = torch.from_numpy(np.array(images[0], copy=True)).permute(2, 0, 1).unsqueeze(0)
        reference = FrozenEncoder("dinov2_vitb14", "cuda:0")
        with torch.inference_mode():
            student = F.normalize(model.encode_cls(normalize_uint8(probe, device0)), dim=-1)
            frozen = F.normalize(reference.encode(probe), dim=-1).to(device0)
        cosine = float((student * frozen).sum())
        del reference
        if cosine < 0.999:
            raise RuntimeError(f"student init does not match frozen DINOv2, cosine {cosine}")
        frozen_target = encode_units(model, device0, images, five=False)
        five_target = encode_units(model, device0, images, five=True)
        np.savez(teacher_path, frozen=frozen_target, teacher=five_target)
        del model
        torch.cuda.empty_cache()
        write_json(OUT / "teacher_gap.json", {"init_cosine": cosine, "target_cosine": mean_cosine(frozen_target, five_target)})
    picks, shifts = make_schedule(len(views))
    np.savez(OUT / "schedule.npz", picks=picks, shifts=shifts)
    write_json(OUT / "protocol.json", {"steps": STEPS, "batch": BATCH, "lr": LR, "weight_decay": WEIGHT_DECAY, "clip": CLIP, "seed": SEED, "shifts": [list(pair) for pair in SHIFTS], "train_families": len(families), "train_views": len(views), "holdout_families": len(manifest["internal_holdout_families"]), "loss": "mean 1 - cosine", "proposed_target": "L2-normalized 5-view teacher of the unshifted image", "control_target": "L2-normalized frozen feature of the unshifted image", "retrieval_loss": False, "labels": False, "core50_training": False})
    errors: list[BaseException] = []
    device1 = torch.device("cuda:1")
    proposed_model = BlockStudent().to(device0)
    control_model = BlockStudent().to(device1)
    threads = [
        threading.Thread(target=train_role, args=("proposed", proposed_model, device0, images, five_target, picks, shifts, errors)),
        threading.Thread(target=train_role, args=("control", control_model, device1, images, frozen_target, picks, shifts, errors)),
    ]
    progress("train")
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    del proposed_model, control_model, images, frozen_target, five_target
    torch.cuda.empty_cache()
    progress("eval_holdout")
    hold_images, order, meta, closed, queries, query_spins, query_families, gallery_spins, gallery_families = load_eval_images(manifest)
    if set(query_families) - set(manifest["internal_holdout_families"]) or set(query_spins) & {view["spin_id"] for view in views}:
        raise RuntimeError("holdout queries overlap the training spins or leave the holdout families")
    model = BlockStudent().to(device0)
    model.eval()
    frozen_matrix = encode_units(model, device0, hold_images, False)
    frozen_query = encode_units(model, device0, queries, False)
    frozen5_matrix = encode_units(model, device0, hold_images, True)
    frozen5_query = encode_units(model, device0, queries, True)
    encoded = {}
    for name in ("proposed", "control"):
        state = torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=True)
        model.load_trainable(state["trainable"])
        model.eval()
        encoded[name] = (encode_units(model, device0, hold_images, False), encode_units(model, device0, queries, False))
    del model
    torch.cuda.empty_cache()
    score_args = (order, meta, closed, query_spins, query_families, gallery_spins, gallery_families)
    frozen_score, frozen_retrieval, frozen_geometry = score_method("frozen", frozen_matrix, frozen_query, *score_args, None, None)
    frozen5_score, _frozen5_retrieval, frozen5_geometry = score_method("uniform_5view", frozen5_matrix, frozen5_query, *score_args, frozen_geometry, frozen_retrieval)
    proposed_score, proposed_retrieval, proposed_geometry = score_method("proposed", encoded["proposed"][0], encoded["proposed"][1], *score_args, frozen_geometry, frozen_retrieval)
    control_score, control_retrieval, control_geometry = score_method("control", encoded["control"][0], encoded["control"][1], *score_args, frozen_geometry, frozen_retrieval)
    teacher_gain = frozen_score["d5"] - frozen5_score["d5"]
    if teacher_gain <= 0:
        raise RuntimeError("the 5-view teacher does not reduce holdout D(5°)")

    def recovery(scored: dict) -> float:
        return (frozen_score["d5"] - scored["d5"]) / teacher_gain

    proposed_vs_control = family_mean_delta(control_geometry["_d5_values"], proposed_geometry["_d5_values"], proposed_geometry["_d5_labels"], np.random.default_rng(SEED))
    retrieval_vs_control = {
        "map": family_mean_delta(control_retrieval[0], proposed_retrieval[0], query_families, np.random.default_rng(SEED)),
        "recall_at_1": family_mean_delta(control_retrieval[1], proposed_retrieval[1], query_families, np.random.default_rng(SEED)),
    }
    recall = proposed_score["recall_delta_vs_frozen"]
    checks = {
        "recovers_half_of_teacher_d5_gain": recovery(proposed_score) >= 0.5,
        "d90_within_90_to_110": 0.90 <= proposed_score["d90_ratio"] <= 1.10,
        "rank_at_least_90": proposed_score["rank_fraction_of_frozen"] >= 0.90,
        "variance_at_least_90": proposed_score["variance_fraction_of_frozen"] >= 0.90,
        "map_not_worse": proposed_score["map_delta_vs_frozen"]["point"] >= 0.0 and not proposed_score["map_delta_vs_frozen"]["entirely_negative"],
        "recall_not_worse": recall["point"] >= 0.0 and not recall["entirely_negative"],
        "smoother_than_control": bool(proposed_vs_control["entirely_negative"]),
    }
    cosines = {
        "proposed_to_frozen": mean_cosine(encoded["proposed"][0], frozen_matrix),
        "proposed_to_teacher": mean_cosine(encoded["proposed"][0], frozen5_matrix),
        "control_to_frozen": mean_cosine(encoded["control"][0], frozen_matrix),
        "control_to_teacher": mean_cosine(encoded["control"][0], frozen5_matrix),
    }
    summary = {
        "proposed": {"recovery_of_teacher_d5": recovery(proposed_score), "train": json.loads((OUT / "proposed_train.json").read_text())},
        "control": {"recovery_of_teacher_d5": recovery(control_score), "train": json.loads((OUT / "control_train.json").read_text())},
    }
    report = {
        "training": True,
        "official_eval": False,
        "test_or_davis": False,
        "steps": STEPS,
        "holdout_families": len(manifest["internal_holdout_families"]),
        "train_families": len(families),
        "train_views": len(views),
        "teacher_d5_gain": teacher_gain,
        "training_stats": summary,
        "frozen": public(frozen_score),
        "frozen_5view": public(frozen5_score),
        "proposed": public(proposed_score),
        "control": public(control_score),
        "recovery_of_teacher_d5": {"proposed": recovery(proposed_score), "control": recovery(control_score)},
        "proposed_minus_control_d5": proposed_vs_control,
        "proposed_minus_control_retrieval": retrieval_vs_control,
        "holdout_cosine": cosines,
        "go": {"checks": checks, "passed": all(checks.values())},
        "init_holdout_cosine_to_teacher": mean_cosine(frozen_matrix, frozen5_matrix),
        "diagnosis": diagnose({"train": summary["proposed"]["train"], "recovery_of_teacher_d5": recovery(proposed_score)}, {"train": summary["control"]["train"], "recovery_of_teacher_d5": recovery(control_score)}, mean_cosine(frozen_matrix, frozen5_matrix), {"proposed": cosines["proposed_to_teacher"], "control": cosines["control_to_teacher"]}),
        "selection_json_updated": False,
    }
    after = {str(path): fingerprint(path) for path in (SELECTION, CHECKPOINT, CACHE)}
    if after != guards:
        raise RuntimeError("selection.json, the constrained checkpoint, or the training cache changed")
    if (OUT / "report.json").exists():
        raise RuntimeError("the distill report already exists and will not be overwritten")
    write_json(OUT / "report.json", report)
    if report["go"]["passed"]:
        official = run_official()
        report["official_eval"] = True
        report["official_report"] = str(OUT / "official_dev" / "report.json")
        report["official"] = official
        write_json(OUT / "report.json", report)
    progress("done", go=report["go"]["passed"], recovery=report["recovery_of_teacher_d5"], official=report["official_eval"])


if __name__ == "__main__":
    main()
