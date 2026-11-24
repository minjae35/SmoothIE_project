"""Official ABO validation and CORe50 development for the fixed constrained checkpoint.

The checkpoint, 5-view shifts, scorer, and selection rule are used as they
stand. Test and DAVIS stay closed. This file does not write selection.json.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_frozen_baseline import DEV_OBJECTS, OUT as BASELINE, _collapse_sample, _protocol_from_cache  # noqa: E402
from pilot_whole_partial import (  # noqa: E402
    SHIFTS,
    build_models,
    load_manifest,
    to_tensor,
    uniform_average,
)
from select_smoothie import core50_protocol  # noqa: E402
from smoothie.data.core50 import TEST_CATEGORIES, TEST_GALLERY_SESSION, TEST_QUERY_SESSIONS, assert_development  # noqa: E402
from smoothie.engine.benchmarks import average_object_then_session, evaluate_abo, evaluate_core50  # noqa: E402
from smoothie.engine.selection import select_checkpoint  # noqa: E402
from smoothie.engine.spatial_objective import family_mean_delta  # noqa: E402
from smoothie.metrics.retrieval import retrieval_scores  # noqa: E402
from smoothie.models.frozen import FrozenEncoder  # noqa: E402
from smoothie.models.smoothie import normalize_uint8  # noqa: E402

OUT = ROOT / "outputs" / "smoothie_analysis" / "constrained_whole" / "official_dev"
CHECKPOINT = ROOT / "outputs" / "smoothie_analysis" / "constrained_whole" / "checkpoint_step500.pt"
SELECTION = ROOT / "outputs" / "smoothie_train" / "selection.json"
INIT_LORA = ROOT / "outputs" / "smoothie_analysis" / "whole_partial" / "init_lora.pt"
SEED = 0
EQUIVALENCE_LIMIT = 1e-4
PRIOR_OFFICIAL = (
    "outputs/frozen_baseline/comparison.json",
    "outputs/smoothie_analysis/feature_scale/comparison.json",
    "outputs/smoothie_analysis/masked_center/comparison.json",
    "outputs/smoothie_analysis/relational_readout/exploratory_official.json",
    "outputs/smoothie_analysis/spatial_readout/exploratory_official.json",
)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def plain(value):
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items() if key != "pair_index"}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def progress(stage: str, **extra) -> None:
    payload = {"stage": stage, **extra}
    write_json(OUT / "progress.json", payload)
    print(json.dumps(payload), flush=True)


def fingerprint(path: Path) -> dict:
    stat = path.stat()
    return {"size": stat.st_size, "mtime": stat.st_mtime}


def make_encode(model, device: torch.device):
    def encode(batch: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            return model.encode_cls(normalize_uint8(batch, device))

    return encode


def encode_single(model, device: torch.device, images: list[np.ndarray], batch: int = 64) -> np.ndarray:
    rows = []
    for start in range(0, len(images), batch):
        tensor = torch.stack([to_tensor(image) for image in images[start : start + batch]])
        rows.append(make_encode(model, device)(tensor).float().cpu())
    return torch.cat(rows).numpy()


def five_view(model, device: torch.device, images: list[np.ndarray], chunk: int = 128) -> np.ndarray:
    encode = make_encode(model, device)
    parts = []
    for start in range(0, len(images), chunk):
        parts.append(uniform_average(encode, images[start : start + chunk]))
    return np.concatenate(parts, axis=0)


def parallel_map(workers, images: list[np.ndarray], runner) -> np.ndarray:
    if len(workers) == 1:
        return runner(workers[0][0], workers[0][1], images)
    cuts = [round(index * len(images) / len(workers)) for index in range(len(workers) + 1)]
    parts = [None] * len(workers)
    errors = []

    def run(index: int) -> None:
        try:
            model, device = workers[index]
            parts[index] = runner(model, device, images[cuts[index] : cuts[index + 1]])
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(index,)) for index in range(len(workers))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    if any(part is None for part in parts):
        raise RuntimeError("a GPU encode thread failed")
    return np.concatenate(parts, axis=0)


def check_equivalence(workers) -> dict:
    probe = load_abo()[1][:32]
    primary = workers[0]
    single = encode_single(primary[0], primary[1], probe)
    split = parallel_map(workers, probe, encode_single) if len(workers) > 1 else single
    single_gap = 0.0
    if len(workers) > 1:
        other = encode_single(workers[1][0], workers[1][1], probe)
        single_gap = float(np.max(np.abs(single - other)))
    split_gap = float(np.max(np.abs(single - split)))
    five_primary = five_view(primary[0], primary[1], probe[:8], chunk=8)
    five_split = parallel_map(workers, probe[:8], lambda model, device, images: five_view(model, device, images, chunk=8))
    five_gap = float(np.max(np.abs(five_primary - five_split)))
    passed = max(single_gap, split_gap, five_gap) <= EQUIVALENCE_LIMIT
    return {
        "gpus_tested": [str(device) for _model, device in workers],
        "single_gpu_to_gpu_max_abs": single_gap,
        "single_split_max_abs": split_gap,
        "five_view_split_max_abs": five_gap,
        "limit": EQUIVALENCE_LIMIT,
        "passed": passed,
    }


def load_abo() -> tuple[list[str], list[np.ndarray]]:
    keys = []
    images = []
    for path in sorted((BASELINE / "abo_cache").glob("*.npz")):
        with np.load(path) as data:
            azimuths = np.array(data["fixed_az"], copy=True)
            frames = np.array(data["fixed"], dtype=np.uint8, copy=True)
        for image, azimuth in zip(frames, azimuths):
            keys.append(f"{path.stem}:{int(azimuth)}")
            images.append(image)
    return keys, images


def load_core() -> tuple[list[str], list[np.ndarray]]:
    keys = []
    images = []
    for path in sorted((BASELINE / "core50_cache").glob("*.npz")):
        with np.load(path) as data:
            markers = [str(key) for key in data["keys"]]
            frames = np.array(data["images"], dtype=np.uint8, copy=True)
        if len(markers) != len(frames):
            raise RuntimeError(f"CORe50 cache length mismatch in {path.name}")
        keys.extend(markers)
        images.extend(list(frames))
    return keys, images


def as_map(keys: list[str], matrix: np.ndarray) -> dict[str, np.ndarray]:
    if len(keys) != len(matrix):
        raise RuntimeError("feature rows do not match keys")
    return {key: matrix[index] for index, key in enumerate(keys)}


def encode_bank(workers, images: list[np.ndarray], kind: str) -> np.ndarray:
    runner = encode_single if kind == "single" else five_view
    return parallel_map(workers, images, runner)


def category_rows(protocol: dict, features: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for session in protocol["query_sessions"]:
        for members in protocol["by_category"].values():
            if len(members) < 2:
                continue
            subset = [item for item in protocol["gallery"] if item["object_id"] in members]
            subset_features = np.stack([features[item["frame"]] for item in subset])
            subset_ids = [item["object_id"] for item in subset]
            for object_id in members:
                frame_ids = protocol["queries"][session][object_id]
                queries = np.stack([features[frame] for frame in frame_ids])
                score = retrieval_scores(queries, [object_id] * len(frame_ids), subset_features, subset_ids)
                rows.append({"session": session, "object_id": object_id, "mAP": score["mAP"], "recall_at_1": score["recall_at_1"]})
    return rows


def object_delta(left: list[dict], right: list[dict], metric: str) -> dict:
    order = [row["object_id"] for row in left]
    if order != [row["object_id"] for row in right]:
        raise RuntimeError("object rows are not paired")
    return family_mean_delta(
        np.asarray([row[metric] for row in left], dtype=np.float64),
        np.asarray([row[metric] for row in right], dtype=np.float64),
        order,
        np.random.default_rng(SEED),
    )


def d90_group_equal(protocol: dict, features: dict[str, np.ndarray]) -> dict:
    group_means = []
    pairs = 0
    for group in protocol["groups"]:
        spin_means = []
        for spin in group["spins"]:
            distances = []
            for pair in spin["pairs"]:
                if int(pair["offset"]) != 90:
                    continue
                left = features[pair["key_a"]].astype(np.float64)
                right = features[pair["key_b"]].astype(np.float64)
                left = left / np.linalg.norm(left)
                right = right / np.linalg.norm(right)
                distances.append(float(1.0 - np.dot(left, right)))
            if distances:
                spin_means.append(float(np.mean(distances)))
                pairs += len(distances)
        if spin_means:
            group_means.append(float(np.mean(spin_means)))
    return {"mean": float(np.mean(group_means)), "n_groups": len(group_means), "n_pairs": pairs}


def abo_public(scored: dict, features: dict[str, np.ndarray], protocol: dict, metas: list[dict]) -> dict:
    collapse = _collapse_sample(features, metas)
    return {
        "d5": scored["primary_mean_d"],
        "p95": scored["curve"]["5_small"]["p95"],
        "d90": d90_group_equal(protocol, features),
        "curve_90": {name: scored["curve"][name] for name in ("90_small", "90_moderate", "90_high")},
        "rank": collapse.get("normalized_effective_rank"),
        "variance": collapse.get("mean_variance"),
        "n_groups": scored["n_groups"],
        "collapse_rows": collapse.get("n_rows"),
        "forwards_per_image": None,
    }


def selection_row(name: str, abo: dict, core: dict, epoch: int) -> dict:
    return {
        "name": name,
        "epoch": epoch,
        "primary_mean_d": abo["d5"],
        "primary_p95": abo["p95"],
        "normalized_effective_rank": abo["rank"],
        "mean_variance": abo["variance"],
        "same_category_mAP": core["same_category"]["mAP"],
        "same_category_recall_at_1": core["same_category"]["recall_at_1"],
    }


def joint_go(abo: dict, frozen_abo: dict, retrieval_vs_frozen5: dict) -> dict:
    d5_reduction = (frozen_abo["d5"] - abo["d5"]) / frozen_abo["d5"]
    d90_ratio = abo["d90"]["mean"] / frozen_abo["d90"]["mean"]
    recall = retrieval_vs_frozen5["recall_at_1"]
    checks = {
        "d5_at_least_5_percent_lower_than_frozen": d5_reduction >= 0.05,
        "d90_within_90_to_110_of_frozen": 0.90 <= d90_ratio <= 1.10,
        "rank_at_least_90_of_frozen": abo["rank"] >= 0.90 * frozen_abo["rank"],
        "variance_at_least_90_of_frozen": abo["variance"] >= 0.90 * frozen_abo["variance"],
        "map_above_frozen_5view_ci_lower_above_zero": bool(retrieval_vs_frozen5["mAP"]["entirely_positive"]),
        "recall_not_worse_than_frozen_5view": recall["point"] >= 0.0 and not recall["entirely_negative"],
    }
    return {"d5_relative_reduction": d5_reduction, "d90_ratio": d90_ratio, "checks": checks, "passed": all(checks.values())}


def main() -> None:
    if SHIFTS != ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)):
        raise RuntimeError("the 5-view offsets changed")
    if (OUT / "report.json").exists():
        raise RuntimeError("the official report already exists and will not be overwritten")
    OUT.mkdir(parents=True, exist_ok=True)
    guards = {str(path): fingerprint(path) for path in (SELECTION, CHECKPOINT, INIT_LORA)}
    protocol = _protocol_from_cache()
    if protocol.get("split") != "val":
        raise RuntimeError("ABO protocol is not validation")
    core_protocol = core50_protocol()
    assert_development(core_protocol)
    manifest_frames = json.loads((BASELINE / "core50_manifest.json").read_text())["frames"]
    sessions = {row["session"] for row in manifest_frames}
    if sessions & ({TEST_GALLERY_SESSION} | set(TEST_QUERY_SESSIONS)) or any(row.get("category") in TEST_CATEGORIES for row in manifest_frames):
        raise RuntimeError("CORe50 cache contains a test session or category")
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if int(state["step"]) != 500:
        raise RuntimeError("the checkpoint is not the constrained 500-step model")
    progress("loading", checkpoint_step=500, shifts=[list(pair) for pair in SHIFTS])

    device0 = torch.device("cuda:0")
    device1 = torch.device("cuda:1")
    model0, _classifier = build_models(len(load_manifest()["class_names"]), device0)
    init_lora = torch.load(INIT_LORA, map_location="cpu", weights_only=True)
    for name, value in init_lora.items():
        if not torch.equal(model0.lora_state()[name].cpu(), value.cpu()):
            raise RuntimeError("initialization does not match the frozen-matched LoRA")
    model0.eval()
    _keys, abo_images = load_abo()
    reference = FrozenEncoder("dinov2_vitb14", "cuda:0")
    probe = torch.stack([to_tensor(image) for image in abo_images[:16]])
    with torch.inference_mode():
        student = torch.nn.functional.normalize(model0.encode_cls(normalize_uint8(probe, device0)), dim=-1)
        frozen = torch.nn.functional.normalize(reference.encode(probe), dim=-1).to(device0)
    cosine = float((student * frozen).sum(dim=-1).mean())
    del reference, student, frozen, probe
    torch.cuda.empty_cache()
    if cosine < 0.999:
        raise RuntimeError(f"init LoRA does not match frozen DINOv2 on ABO validation, cosine {cosine}")

    model1, _other = build_models(len(load_manifest()["class_names"]), device1)
    model1.load_lora_state(init_lora)
    model1.eval()
    equivalence = check_equivalence([(model0, device0), (model1, device1)])
    workers = [(model0, device0), (model1, device1)] if equivalence["passed"] else [(model0, device0)]
    if not equivalence["passed"]:
        del model1
        torch.cuda.empty_cache()
    progress("equivalence", **equivalence, gpus_used=[str(device) for _model, device in workers])

    def run_bank(kind: str, images: list[np.ndarray]) -> np.ndarray:
        return encode_bank(workers, images, kind)

    abo_keys, abo_images = load_abo()
    progress("encode_abo", frames=len(abo_images))
    abo = {
        "frozen": as_map(abo_keys, run_bank("single", abo_images)),
        "frozen_5view": as_map(abo_keys, run_bank("five", abo_images)),
    }
    for model, _device in workers:
        model.load_lora_state(state["lora"])
        model.eval()
    abo["constrained"] = as_map(abo_keys, run_bank("single", abo_images))
    abo["constrained_5view"] = as_map(abo_keys, run_bank("five", abo_images))
    del abo_images

    core_keys, core_images = load_core()
    progress("encode_core50", frames=len(core_images))
    for model, _device in workers:
        model.load_lora_state(init_lora)
        model.eval()
    core = {
        "frozen": as_map(core_keys, run_bank("single", core_images)),
        "frozen_5view": as_map(core_keys, run_bank("five", core_images)),
    }
    for model, _device in workers:
        model.load_lora_state(state["lora"])
        model.eval()
    core["constrained"] = as_map(core_keys, run_bank("single", core_images))
    core["constrained_5view"] = as_map(core_keys, run_bank("five", core_images))
    del core_images, model0
    if len(workers) > 1:
        del model1
    torch.cuda.empty_cache()

    progress("score")
    metas = [json.loads(path.read_text()) for path in sorted((BASELINE / "abo_cache").glob("*.json"))]
    published = json.loads((BASELINE / "comparison.json").read_text())
    abo_scored = {}
    core_scored = {}
    rows = {}
    for name, features in abo.items():
        scored = evaluate_abo(protocol, features)
        scored.pop("pair_index", None)
        public = abo_public(scored, features, protocol, metas)
        public["forwards_per_image"] = 5 if name.endswith("5view") else 1
        abo_scored[name] = public
    published_abo = published["abo_validation"]["dinov2_vitb14"]
    published_core = published["core50_development"]["dinov2_vitb14"]
    frozen_gap = abs(abo_scored["frozen"]["d5"] - published_abo["smoothness"]["primary_mean_d"])
    frozen_rank_gap = abs(abo_scored["frozen"]["rank"] - published_abo["collapse"]["normalized_effective_rank"])
    frozen_variance_gap = abs(abo_scored["frozen"]["variance"] - published_abo["collapse"]["mean_variance"])
    if frozen_gap > 1e-6 or frozen_rank_gap > 1e-5 or frozen_variance_gap > 1e-8:
        raise RuntimeError(
            f"recomputed frozen ABO validation does not match the published numbers: d5 {frozen_gap}, rank {frozen_rank_gap}, variance {frozen_variance_gap}"
        )
    for name, features in core.items():
        official = evaluate_core50(core_protocol, features)
        detail = category_rows(core_protocol, features)
        reproduced = average_object_then_session(detail)
        if abs(reproduced["mAP"] - official["same_category"]["mAP"]) > 1e-8 or abs(reproduced["recall_at_1"] - official["same_category"]["recall_at_1"]) > 1e-8:
            raise RuntimeError("same-category rows do not match evaluate_core50")
        core_scored[name] = official
        rows[name] = detail
    core_gap = abs(core_scored["frozen"]["same_category"]["mAP"] - published_core["same_category"]["mAP"])
    core_recall_gap = abs(core_scored["frozen"]["same_category"]["recall_at_1"] - published_core["same_category"]["recall_at_1"])
    if core_gap > 1e-6 or core_recall_gap > 1e-6:
        raise RuntimeError(f"recomputed frozen CORe50 development does not match the published numbers: mAP {core_gap}, R@1 {core_recall_gap}")

    def retrieval_pair(left: str, right: str) -> dict:
        return {"mAP": object_delta(rows[left], rows[right], "mAP"), "recall_at_1": object_delta(rows[left], rows[right], "recall_at_1")}

    frozen_reference = {
        "primary_mean_d": published["abo_validation"]["dinov2_vitb14"]["smoothness"]["primary_mean_d"],
        "normalized_effective_rank": published["abo_validation"]["dinov2_vitb14"]["collapse"]["normalized_effective_rank"],
        "mean_variance": published["abo_validation"]["dinov2_vitb14"]["collapse"]["mean_variance"],
        "same_category_mAP": published["core50_development"]["dinov2_vitb14"]["same_category"]["mAP"],
        "same_category_recall_at_1": published["core50_development"]["dinov2_vitb14"]["same_category"]["recall_at_1"],
    }
    selection = {}
    for name in ("constrained", "constrained_5view"):
        decision = select_checkpoint([selection_row(name, abo_scored[name], core_scored[name], 500)], frozen_reference)
        selection[name] = {"selected": decision["selected"], "rejected": decision["rejected"], "passed": decision["selected"] != "frozen_dinov2"}
    contrasts = {
        "frozen_5view_minus_frozen": retrieval_pair("frozen", "frozen_5view"),
        "constrained_minus_frozen": retrieval_pair("frozen", "constrained"),
        "constrained_5view_minus_frozen": retrieval_pair("frozen", "constrained_5view"),
        "constrained_5view_minus_frozen_5view": retrieval_pair("frozen_5view", "constrained_5view"),
    }
    report = {
        "training": False,
        "official_eval": True,
        "splits": {"abo": "validation", "core50": "development", "test": False, "davis": False},
        "checkpoint": "outputs/smoothie_analysis/constrained_whole/checkpoint_step500.pt",
        "checkpoint_step": 500,
        "selection_json_updated": False,
        "shifts": [list(pair) for pair in SHIFTS],
        "fill": 255,
        "average": "uniform mean of five unit CLS, then L2-normalized",
        "init_cosine_with_frozen_on_abo_validation": cosine,
        "frozen_abs_diff_from_published": {"d5": frozen_gap, "rank": frozen_rank_gap, "variance": frozen_variance_gap, "same_category_mAP": core_gap, "same_category_recall_at_1": core_recall_gap},
        "equivalence": equivalence,
        "gpus_used": [str(device) for _model, device in workers],
        "abo_frames": len(abo_keys),
        "core50_frames": len(core_keys),
        "abo_validation": abo_scored,
        "core50_development": {
            name: {
                "same_category_mAP": core_scored[name]["same_category"]["mAP"],
                "same_category_recall_at_1": core_scored[name]["same_category"]["recall_at_1"],
                "forwards_per_image": 5 if name.endswith("5view") else 1,
            }
            for name in core_scored
        },
        "core50_object_paired": contrasts,
        "selection_rule": "existing select_checkpoint: rank and variance at least 90% of frozen, same-category mAP and R@1 drop under 0.03, and D(5° small) strictly lower than frozen",
        "selection": selection,
        "joint_go_rule": "D(5°) at least 5% lower than frozen, D(90°) within 90-110% of frozen, rank and variance at least 90%, same-category mAP above Frozen+5-view with object-level 95% CI lower bound above 0, and R@1 not worse than Frozen+5-view",
        "joint_go": joint_go(abo_scored["constrained_5view"], abo_scored["frozen"], contrasts["constrained_5view_minus_frozen_5view"]),
        "prior_official_development_results": [path for path in PRIOR_OFFICIAL if (ROOT / path).exists()],
        "limitations": [
            "ABO validation and CORe50 development were already scored by the frozen baseline, feature scale, masked center, relational readout, and spatial readout runs.",
            "Those development numbers were not used to train or choose this checkpoint, but they are no longer an unseen confirmation set for the research program.",
            "The official selection rule compares each candidate with Frozen. It does not score the extra retrieval contribution over Frozen+5-view.",
            "D(5°) and P95 are the official 5° small-appearance group means. D(90°) is the group-equal mean of every official 90° pair across appearance bins.",
            "ABO test, CORe50 test, and DAVIS were not opened.",
        ],
    }
    after = {str(path): fingerprint(path) for path in (SELECTION, CHECKPOINT, INIT_LORA)}
    if after != guards:
        raise RuntimeError("selection.json or a checkpoint changed")
    write_json(OUT / "report.json", plain(report))
    progress("done", report=str(OUT / "report.json"), joint_passed=report["joint_go"]["passed"], selection=selection)


if __name__ == "__main__":
    main()
