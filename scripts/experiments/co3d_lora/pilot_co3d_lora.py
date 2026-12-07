"""One CO3Dv2 LoRA pilot. Train sequences only. Holdout is scored after training.

The objective, weights, and Go rule are fixed in the protocol file before the
first optimizer step. ABO validation and CORe50 development are opened only
if the holdout gate passes. Test and DAVIS are not opened.
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_frozen_baseline import _collapse_sample, _load_features, _protocol_from_cache  # noqa: E402
from select_smoothie import core50_protocol  # noqa: E402
from smoothie.data.abo import ROI_AZIMUTHS  # noqa: E402
from smoothie.data.co3d_pairs import (  # noqa: E402
    assert_train_only,
    camera_center,
    composite_foreground,
    model_input,
    natural_plate,
    pairwise_ray_angles,
    select_viewpoint_pairs,
    valid_mask_mass,
)
from smoothie.engine.benchmarks import evaluate_abo, evaluate_core50  # noqa: E402
from smoothie.engine.co3d_objective import (  # noqa: E402
    BACKGROUND_WEIGHT,
    NEGATIVE_CEILING,
    VIEW_WEIGHT,
    balanced_pair_loss,
    downstream_go,
    holdout_promising,
)
from smoothie.engine.feature_scale import moving_average  # noqa: E402
from smoothie.engine.masked_center import window_neighbors  # noqa: E402
from smoothie.metrics.collapse import collapse_stats  # noqa: E402
from smoothie.metrics.common import l2_normalize_rows  # noqa: E402
from smoothie.models.frozen import FrozenEncoder, normalization_for  # noqa: E402
from smoothie.models.lora_student import LORA_ALPHA, LORA_RANK, LoRAStudent  # noqa: E402

DATA = Path("/workspace/datasets/CO3Dv2_single_sequence")
SPLIT_PATH = DATA / "smoothie_sequence_split.json"
OUT = ROOT / "outputs" / "smoothie_analysis" / "co3d_lora"
BASELINE = ROOT / "outputs" / "frozen_baseline"
SELECTION = ROOT / "outputs" / "smoothie_train" / "selection.json"
RECORDS = ROOT / "outputs" / "abo_prep" / "spin_records.jsonl"
STEPS = 1000
BATCH_SEQUENCES = 32
PAIRS_PER_SEQUENCE = 24
HOLDOUT_SMALL = 12
HOLDOUT_OTHER = 8
SEED = 0
LR = 1e-4
WEIGHT_DECAY = 0.01


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def load_jgz(path: Path):
    with gzip.open(path, "rt") as handle:
        return json.load(handle)


def split_records() -> tuple[list[dict], set[str]]:
    payload = json.loads(SPLIT_PATH.read_text())
    train = [row for row in payload["sequences"] if row["split"] == "train"]
    holdout = {row["sequence_name"] for row in payload["sequences"] if row["split"] == "internal_holdout"}
    if len(train) != 68 or len(holdout) != 20:
        raise RuntimeError(f"expected 68/20, found {len(train)}/{len(holdout)}")
    assert_train_only({row["sequence_name"] for row in train}, holdout)
    return train, holdout


def category_frames() -> dict[str, list]:
    frames = {}
    for path in sorted(DATA.glob("*/frame_annotations.jgz")):
        frames[path.parent.name] = load_jgz(path)
    return frames


def valid_rows(frames: dict[str, list], category: str, name: str) -> list[dict]:
    rows = [
        row
        for row in frames[category]
        if row["sequence_name"] == name and valid_mask_mass((row.get("mask") or {}).get("mass"))
    ]
    rows.sort(key=lambda row: row["frame_number"])
    return rows


def ray_angles(rows: list[dict]) -> np.ndarray:
    centers = np.stack(
        [
            camera_center(np.asarray(row["viewpoint"]["R"], dtype=np.float64), np.asarray(row["viewpoint"]["T"], dtype=np.float64))
            for row in rows
        ]
    )
    return pairwise_ray_angles(centers)


def read_rgb(row: dict) -> np.ndarray:
    with Image.open(DATA / row["image"]["path"]) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def read_mask(row: dict) -> np.ndarray:
    with Image.open(DATA / row["mask"]["path"]) as image:
        mask = np.asarray(image)
    if mask.ndim == 3:
        mask = mask[..., 0]
    return mask


def build_examples(train: list[dict], frames: dict[str, list], holdout: set[str]) -> list[dict]:
    rng = np.random.default_rng(SEED)
    tables = {}
    examples = []
    ordered = sorted(train, key=lambda row: (row["category"], row["sequence_name"]))
    for record in ordered:
        if record["sequence_name"] in holdout:
            raise RuntimeError("holdout sequence was listed as train")
        rows = valid_rows(frames, record["category"], record["sequence_name"])
        angles = ray_angles(rows)
        pairs = select_viewpoint_pairs(angles, PAIRS_PER_SEQUENCE, rng)
        tables[record["sequence_name"]] = rows
        for left, right, angle in pairs:
            examples.append(
                {
                    "category": record["category"],
                    "sequence_name": record["sequence_name"],
                    "anchor_index": left,
                    "view_index": right,
                    "anchor_frame": rows[left]["frame_number"],
                    "view_frame": rows[right]["frame_number"],
                    "angle": angle,
                }
            )
    if len({row["sequence_name"] for row in examples}) < BATCH_SEQUENCES:
        raise RuntimeError("not enough train sequences with a 2–5° pair")
    print(f"train examples {len(examples)} sequences {len({row['sequence_name'] for row in examples})}", flush=True)
    return examples


def build_cache(examples: list[dict], frames: dict[str, list], train: list[dict]) -> dict:
    cache = OUT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    stamp = cache / "stamp.json"
    expected = {"examples": len(examples), "seed": SEED, "pairs": PAIRS_PER_SEQUENCE}
    if stamp.is_file() and json.loads(stamp.read_text()).get("examples") == expected["examples"] and (cache / "images.npz").is_file():
        print("reusing image cache", flush=True)
        return {"cache": str(cache), "reused": True, **expected}
    ordered = sorted(train, key=lambda row: (row["category"], row["sequence_name"]))
    by_name = {row["sequence_name"]: row for row in ordered}
    plates = {}
    for index, record in enumerate(ordered):
        rows = valid_rows(frames, record["category"], record["sequence_name"])
        donor = rows[len(rows) // 2]
        plates[record["sequence_name"]] = natural_plate(read_rgb(donor), read_mask(donor))
        if index % 10 == 0:
            print(f"plates {index + 1}/{len(ordered)}", flush=True)
    anchors = []
    views = []
    backgrounds = []
    foregrounds = []
    names = [row["sequence_name"] for row in ordered]
    for example in tqdm(examples, desc="cache images", unit="pair"):
        source = by_name[example["sequence_name"]]
        rows = valid_rows(frames, source["category"], source["sequence_name"])
        anchor_row = rows[example["anchor_index"]]
        view_row = rows[example["view_index"]]
        image = read_rgb(anchor_row)
        mask = read_mask(anchor_row)
        if mask.shape[:2] != image.shape[:2]:
            raise RuntimeError(f"mask size mismatch {example['sequence_name']}")
        donor_name = names[(names.index(example["sequence_name"]) + 1) % len(names)]
        if donor_name == example["sequence_name"]:
            raise RuntimeError("background donor is the same sequence")
        mixed = composite_foreground(image, mask, plates[donor_name])
        anchors.append(model_input(image))
        views.append(model_input(read_rgb(view_row)))
        backgrounds.append(model_input(mixed))
        foregrounds.append(float((mask > 127).mean()))
        example["donor_sequence"] = donor_name
    np.savez(
        cache / "images.npz",
        anchor=np.stack(anchors),
        view=np.stack(views),
        background=np.stack(backgrounds),
    )
    (cache / "examples.json").write_text(json.dumps(examples))
    stamp.write_text(json.dumps({**expected, "foreground_median": float(np.median(foregrounds))}))
    print(f"cached {len(examples)} foreground median {np.median(foregrounds):.3f}", flush=True)
    return {"cache": str(cache), "reused": False, "foreground_median": float(np.median(foregrounds)), **expected}


def normalize(images: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return images.float().div_(255.0).sub_(mean).div_(std)


def load_cached() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    data = np.load(OUT / "cache" / "images.npz")
    examples = json.loads((OUT / "cache" / "examples.json").read_text())
    return data["anchor"], data["view"], data["background"], examples


def smoke(student: LoRAStudent, device: torch.device, images: np.ndarray, mean, std) -> dict:
    frozen = FrozenEncoder("dinov2_vitb14", str(device))
    sample = torch.from_numpy(np.ascontiguousarray(images[:2])).to(device)
    student.eval()
    with torch.no_grad():
        learned = student.encode_cls(normalize(sample.clone(), mean, std))
        reference = frozen.encode(sample.cpu()).to(device)
    gap = float((learned - reference).abs().max())
    if gap > 1e-4:
        raise RuntimeError(f"LoRA init CLS differs from frozen by {gap}")
    student.train()
    anchor = normalize(sample.clone(), mean, std)
    view = normalize(sample.flip(0).clone(), mean, std)
    terms = balanced_pair_loss(
        student.encode_cls(anchor),
        student.encode_cls(view),
        student.encode_cls(anchor),
        student.encode_cls(view),
    )
    terms["loss"].backward()
    b_grad = 0.0
    a_grad = 0.0
    frozen_grad = False
    for name, parameter in student.named_parameters():
        if parameter.requires_grad and parameter.grad is not None:
            if name.endswith("_B.weight"):
                b_grad += float(parameter.grad.norm())
            if name.endswith("_A.weight"):
                a_grad += float(parameter.grad.norm())
        elif parameter.grad is not None and float(parameter.grad.abs().sum()) > 0:
            frozen_grad = True
    student.zero_grad(set_to_none=True)
    if b_grad == 0.0 or frozen_grad:
        raise RuntimeError(f"smoke gradient failed b={b_grad} frozen={frozen_grad}")
    del frozen
    torch.cuda.empty_cache()
    report = {"init_max_abs": gap, "b_grad_norm": b_grad, "a_grad_norm": a_grad, "passed": True}
    print(f"smoke passed init {gap:.3e} B grad {b_grad:.3e} A grad {a_grad:.3e}", flush=True)
    return report


def train(student: LoRAStudent, device: torch.device, mean, std) -> dict:
    anchor_np, view_np, background_np, examples = load_cached()
    by_sequence = defaultdict(list)
    for index, example in enumerate(examples):
        by_sequence[example["sequence_name"]].append(index)
    sequences = sorted(by_sequence)
    holdout = {row["sequence_name"] for row in json.loads(SPLIT_PATH.read_text())["sequences"] if row["split"] == "internal_holdout"}
    assert_train_only(set(sequences), holdout)
    rng = np.random.default_rng(SEED)
    optimizer = torch.optim.AdamW(student.trainable_parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    history = OUT / "history.jsonl"
    if history.exists():
        history.unlink()
    student.train()
    started = time.time()
    progress = tqdm(range(STEPS), desc="co3d-lora", unit="step", mininterval=0.5, dynamic_ncols=True)
    for step in progress:
        chosen = [sequences[int(index)] for index in rng.choice(len(sequences), BATCH_SEQUENCES, replace=False)]
        rows = [int(rng.choice(by_sequence[name])) for name in chosen]
        anchor = torch.from_numpy(np.ascontiguousarray(anchor_np[rows])).to(device, non_blocking=True)
        view = torch.from_numpy(np.ascontiguousarray(view_np[rows])).to(device, non_blocking=True)
        background = torch.from_numpy(np.ascontiguousarray(background_np[rows])).to(device, non_blocking=True)
        encoded_anchor = student.encode_cls(normalize(anchor, mean, std))
        encoded_view = student.encode_cls(normalize(view, mean, std))
        encoded_background = student.encode_cls(normalize(background, mean, std))
        negative = torch.roll(encoded_anchor, shifts=1, dims=0)
        terms = balanced_pair_loss(encoded_anchor, encoded_view, encoded_background, negative)
        terms["loss"].backward()
        torch.nn.utils.clip_grad_norm_(student.trainable_parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        row = {
            "step": step + 1,
            "loss": float(terms["loss"].detach()),
            "view_distance": float(terms["view_distance"]),
            "background_distance": float(terms["background_distance"]),
            "negative_hinge": float(terms["negative_hinge"]),
            "negative_cosine": float(terms["negative_cosine"]),
        }
        with history.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        progress.set_postfix(loss=f"{row['loss']:.4f}", view=f"{row['view_distance']:.4f}", neg=f"{row['negative_hinge']:.4f}")
    progress.close()
    torch.save({"step": STEPS, "lora": student.lora_state(), "rank": LORA_RANK, "alpha": LORA_ALPHA}, OUT / "checkpoint_01000.pt")
    elapsed = time.time() - started
    (OUT / "train_time.json").write_text(json.dumps({"seconds": elapsed, "steps": STEPS}))
    print(f"trained {STEPS} steps in {elapsed:.1f}s", flush=True)
    return {"seconds": elapsed, "final": row}


def encode_pairs(student: LoRAStudent, frozen: FrozenEncoder, device, mean, std, rows_by_key: dict, pairs: list[dict]) -> tuple[dict, dict]:
    keys = []
    images = []
    seen = set()
    for pair in pairs:
        for side in ("anchor", "other"):
            key = (pair["category"], pair["sequence_name"] if side == "anchor" else pair["other_sequence"], pair[f"{side}_frame"] if side == "anchor" else pair["other_frame"])
            # rebuilt below
            pass
    needed = {}
    for pair in pairs:
        needed[(pair["category"], pair["sequence_name"], pair["anchor_frame"])] = rows_by_key[(pair["category"], pair["sequence_name"], pair["anchor_frame"])]
        needed[(pair["other_category"], pair["other_sequence"], pair["other_frame"])] = rows_by_key[(pair["other_category"], pair["other_sequence"], pair["other_frame"])]
    batch = []
    batch_keys = []
    learned = {}
    reference = {}

    def flush() -> None:
        if not batch:
            return
        tensor = torch.from_numpy(np.stack(batch)).to(device)
        with torch.no_grad():
            student_out = student.encode_cls(normalize(tensor.clone(), mean, std)).float().cpu().numpy()
            frozen_out = frozen.encode(tensor.cpu(), batch_size=32).numpy()
        for key, left, right in zip(batch_keys, student_out, frozen_out):
            learned[key] = left
            reference[key] = right
        batch.clear()
        batch_keys.clear()

    for key, row in tqdm(needed.items(), desc="holdout frames", unit="img"):
        batch.append(model_input(read_rgb(row)))
        batch_keys.append(key)
        if len(batch) == 32:
            flush()
    flush()
    return learned, reference


def holdout_pairs(frames, holdout_records: list[dict]) -> tuple[list[dict], dict]:
    rng = np.random.default_rng(SEED + 1)
    pairs = []
    rows_by_key = {}
    for record in sorted(holdout_records, key=lambda row: (row["category"], row["sequence_name"])):
        rows = valid_rows(frames, record["category"], record["sequence_name"])
        angles = ray_angles(rows)
        bins = {
            "small": select_viewpoint_pairs(angles, HOLDOUT_SMALL, rng, 2.0, 5.0),
            "mid": select_viewpoint_pairs(angles, HOLDOUT_OTHER, rng, 15.0, 30.0),
            "large": select_viewpoint_pairs(angles, HOLDOUT_OTHER, rng, 60.0, 90.0),
        }
        for row in rows:
            rows_by_key[(record["category"], record["sequence_name"], row["frame_number"])] = row
        for name, chosen in bins.items():
            for left, right, angle in chosen:
                pairs.append(
                    {
                        "bin": name,
                        "category": record["category"],
                        "sequence_name": record["sequence_name"],
                        "anchor_frame": rows[left]["frame_number"],
                        "other_category": record["category"],
                        "other_sequence": record["sequence_name"],
                        "other_frame": rows[right]["frame_number"],
                        "angle": angle,
                    }
                )
    return pairs, rows_by_key


def pair_distance(features: dict, pair: dict) -> float:
    left = features[(pair["category"], pair["sequence_name"], pair["anchor_frame"])]
    right = features[(pair["other_category"], pair["other_sequence"], pair["other_frame"])]
    left = left / np.linalg.norm(left)
    right = right / np.linalg.norm(right)
    return float(1.0 - np.dot(left, right))


def summarize(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"n": 0, "median": None}
    return {
        "n": int(array.size),
        "median": float(np.median(array)),
        "p25": float(np.percentile(array, 25)),
        "p75": float(np.percentile(array, 75)),
    }


def separation(features: dict, pairs: list[dict], rng: np.random.Generator) -> float:
    frames = {}
    for pair in pairs:
        if pair["bin"] != "small":
            continue
        frames.setdefault(pair["sequence_name"], []).append((pair["category"], pair["sequence_name"], pair["anchor_frame"]))
    sequences = sorted(frames)
    pool = []
    for name in sequences:
        unique = list(dict.fromkeys(frames[name]))[:8]
        pool.append(unique)
    scores = []
    guard = 0
    while len(scores) < 200 and guard < 5000:
        guard += 1
        left_i, right_i = rng.choice(len(pool), 2, replace=False)
        left = pool[int(left_i)][int(rng.integers(len(pool[int(left_i)])))]
        right = pool[int(right_i)][int(rng.integers(len(pool[int(right_i)])))]
        a = features[left]
        b = features[right]
        a = a / np.linalg.norm(a)
        b = b / np.linalg.norm(b)
        scores.append(float(np.dot(a, b)))
    return float(np.median(scores))


def evaluate_holdout(student, device, mean, std, frames, holdout_records) -> dict:
    pairs, rows_by_key = holdout_pairs(frames, holdout_records)
    frozen = FrozenEncoder("dinov2_vitb14", str(device))
    student.eval()
    learned, reference = encode_pairs(student, frozen, device, mean, std, rows_by_key, pairs)
    del frozen
    torch.cuda.empty_cache()
    report = {}
    for name, features in (("frozen", reference), ("learned", learned)):
        small = [pair_distance(features, pair) for pair in pairs if pair["bin"] == "small"]
        large = [pair_distance(features, pair) for pair in pairs if pair["bin"] == "large"]
        stats = collapse_stats(np.stack(list(features.values())))
        report[name] = {
            "small_distance": float(np.median(small)),
            "small": summarize(small),
            "mid": summarize([pair_distance(features, pair) for pair in pairs if pair["bin"] == "mid"]),
            "large_distance": float(np.median(large)),
            "large": summarize(large),
            "different_sequence_cosine": separation(features, pairs, np.random.default_rng(SEED + 2)),
            "normalized_effective_rank": stats["normalized_effective_rank"],
            "mean_variance": stats["mean_variance"],
            "n_frames": len(features),
        }
    decision = holdout_promising(report["frozen"], report["learned"])
    report["decision"] = decision
    print(
        f"holdout small {report['frozen']['small_distance']:.4f}->{report['learned']['small_distance']:.4f} "
        f"large {report['frozen']['large_distance']:.4f}->{report['learned']['large_distance']:.4f} "
        f"promising {decision['promising']}",
        flush=True,
    )
    return report


def ma5_abo(frozen_features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    closed = {}
    with RECORDS.open() as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                closed[row["spin_id"]] = bool(row.get("closed_index"))
    by_spin = defaultdict(dict)
    for key, vector in frozen_features.items():
        spin_id, azimuth = key.split(":")
        by_spin[spin_id][int(azimuth)] = l2_normalize_rows(vector.reshape(1, -1))[0].astype(np.float32)
    mapped = {}
    for spin_id, views in by_spin.items():
        available = {azimuth for azimuth in views if azimuth not in ROI_AZIMUTHS}
        for azimuth, center in views.items():
            if azimuth in ROI_AZIMUTHS:
                continue
            neighbors = window_neighbors(azimuth, closed.get(spin_id, False), available)
            if neighbors is None:
                mapped[f"{spin_id}:{azimuth}"] = center
            else:
                stacked = np.stack([views[item] for item in neighbors])
                mapped[f"{spin_id}:{azimuth}"] = moving_average(center, stacked)
    return mapped


def ma5_core50(frozen_features: dict[str, np.ndarray], manifest: dict) -> dict[str, np.ndarray]:
    grouped = defaultdict(list)
    for row in manifest["frames"]:
        grouped[(row["session"], row["object_id"])].append(row)
    output = {}
    for rows in grouped.values():
        ordered = sorted(rows, key=lambda item: int(item["frame"].rsplit("_", 1)[1]))
        vectors = {int(item["frame"].rsplit("_", 1)[1]): l2_normalize_rows(frozen_features[item["frame"]].reshape(1, -1))[0] for item in ordered}
        for item in ordered:
            index = int(item["frame"].rsplit("_", 1)[1])
            needed = (index - 2, index - 1, index + 1, index + 2)
            if any(frame not in vectors for frame in needed):
                output[item["frame"]] = vectors[index].astype(np.float32)
                continue
            neighbors = np.stack([vectors[frame] for frame in needed])
            output[item["frame"]] = moving_average(vectors[index].astype(np.float32), neighbors.astype(np.float32))
    return output


def encode_cached_images(student, device, mean, std, paths: list[Path], image_key: str, key_fn, desc: str) -> dict[str, np.ndarray]:
    features = {}
    batch = []
    keys = []

    def flush() -> None:
        if not batch:
            return
        tensor = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).contiguous().to(device)
        with torch.no_grad():
            encoded = student.encode_cls(normalize(tensor, mean, std)).float().cpu().numpy()
        for key, vector in zip(keys, encoded):
            features[key] = vector
        batch.clear()
        keys.clear()

    total = 0
    for path in paths:
        with np.load(path) as data:
            total += len(data[image_key])
    progress = tqdm(total=total, desc=desc, unit="img", mininterval=0.5, dynamic_ncols=True)
    student.eval()
    for path in paths:
        with np.load(path) as data:
            markers = key_fn(data, path)
            for image, key in zip(data[image_key], markers):
                batch.append(np.array(image, dtype=np.uint8, copy=True))
                keys.append(key)
                if len(batch) == 64:
                    flush()
                    progress.update(64)
    flush()
    progress.update(len(keys) and 0)
    progress.close()
    return features


def official_eval(student, device, mean, std) -> dict:
    published = json.loads(SELECTION.read_text())["frozen"]["primary_mean_d"]
    frozen_abo = _load_features(BASELINE / "features" / "dinov2_vitb14" / "fixed.npz")
    protocol = _protocol_from_cache()
    frozen_report = evaluate_abo(protocol, frozen_abo)
    if abs(frozen_report["primary_mean_d"] - published) > 1e-8:
        raise RuntimeError("frozen ABO D(5) did not reproduce selection.json")
    abo_paths = sorted((BASELINE / "abo_cache").glob("*.npz"))

    def abo_keys(data, path):
        return [f"{path.stem}:{int(azimuth)}" for azimuth in data["fixed_az"].astype(int)]

    learned_abo = encode_cached_images(student, device, mean, std, abo_paths, "fixed", abo_keys, "ABO val")
    learned_report = evaluate_abo(protocol, learned_abo)
    ma5_features = ma5_abo(frozen_abo)
    ma5_report = evaluate_abo(protocol, ma5_features)
    metas = [json.loads(path.read_text()) for path in sorted((BASELINE / "abo_cache").glob("*.json"))]
    frozen_core = _load_features(BASELINE / "features" / "dinov2_vitb14" / "core50.npz")
    core_paths = sorted((BASELINE / "core50_cache").glob("*.npz"))

    def core_keys(data, _path):
        return [str(key) for key in data["keys"]]

    learned_core = encode_cached_images(student, device, mean, std, core_paths, "images", core_keys, "CORe50 dev")
    protocol_core = core50_protocol()
    frozen_core_report = evaluate_core50(protocol_core, frozen_core)
    learned_core_report = evaluate_core50(protocol_core, learned_core)
    manifest = json.loads((BASELINE / "core50_manifest.json").read_text())
    ma5_core = evaluate_core50(protocol_core, ma5_core50(frozen_core, manifest))
    frozen_row = {
        "primary_mean_d": frozen_report["primary_mean_d"],
        "normalized_effective_rank": _collapse_sample(frozen_abo, metas)["normalized_effective_rank"],
        "mean_variance": _collapse_sample(frozen_abo, metas)["mean_variance"],
        "same_category_mAP": frozen_core_report["same_category"]["mAP"],
        "same_category_recall_at_1": frozen_core_report["same_category"]["recall_at_1"],
    }
    learned_collapse = _collapse_sample(learned_abo, metas)
    learned_row = {
        "primary_mean_d": learned_report["primary_mean_d"],
        "normalized_effective_rank": learned_collapse["normalized_effective_rank"],
        "mean_variance": learned_collapse["mean_variance"],
        "same_category_mAP": learned_core_report["same_category"]["mAP"],
        "same_category_recall_at_1": learned_core_report["same_category"]["recall_at_1"],
    }
    decision = downstream_go(frozen_row, learned_row)
    return {
        "frozen": {**frozen_row, "full_mAP": frozen_core_report["full_gallery"]["mAP"], "full_recall_at_1": frozen_core_report["full_gallery"]["recall_at_1"]},
        "learned": {**learned_row, "full_mAP": learned_core_report["full_gallery"]["mAP"], "full_recall_at_1": learned_core_report["full_gallery"]["recall_at_1"]},
        "ma5": {
            "primary_mean_d": ma5_report["primary_mean_d"],
            "same_category_mAP": ma5_core["same_category"]["mAP"],
            "same_category_recall_at_1": ma5_core["same_category"]["recall_at_1"],
        },
        "decision": decision,
    }


def write_report(payload: dict) -> None:
    hold = payload["holdout"]
    decision = payload["verdict"]
    lines = [
        "# CO3Dv2 LoRA pilot",
        "",
        "Train 68 sequence만 학습했다. Holdout 20은 학습과 설정 선택에 쓰지 않았다. 공식 selection과 기존 checkpoint는 바꾸지 않았다.",
        "",
        f"판정: `{decision}`.",
        payload["summary"],
        "",
        "## Holdout",
        "",
        "| | 2–5° distance | 60–90° distance | 다른 sequence cosine | rank | variance |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("frozen", "learned"):
        row = hold[name]
        lines.append(
            f"| {name} | {row['small_distance']:.4f} | {row['large_distance']:.4f} | {row['different_sequence_cosine']:.4f} | {row['normalized_effective_rank']:.4f} | {row['mean_variance']:.6f} |"
        )
    lines.append("")
    lines.append(f"Holdout gate: `{hold['decision']['promising']}`, reasons `{hold['decision']['reasons'] or '없음'}`.")
    if "official" in payload:
        official = payload["official"]
        lines.extend(
            [
                "",
                "## 공식 단일 이미지",
                "",
                "| | ABO D(5°) | same-cat mAP | R@1 |",
                "| --- | ---: | ---: | ---: |",
                f"| frozen | {official['frozen']['primary_mean_d']:.6f} | {official['frozen']['same_category_mAP']:.5f} | {official['frozen']['same_category_recall_at_1']:.5f} |",
                f"| learned | {official['learned']['primary_mean_d']:.6f} | {official['learned']['same_category_mAP']:.5f} | {official['learned']['same_category_recall_at_1']:.5f} |",
                f"| MA-5 sequence | {official['ma5']['primary_mean_d']:.6f} | {official['ma5']['same_category_mAP']:.5f} | {official['ma5']['same_category_recall_at_1']:.5f} |",
                "",
                f"Downstream gate: `{official['decision']['go']}`, reasons `{official['decision']['reasons'] or '없음'}`.",
            ]
        )
    else:
        lines.extend(["", "Holdout gate를 통과하지 못해 ABO Validation과 CORe50 Development는 열지 않았다."])
    lines.append("")
    lines.append("수치는 `comparison.json`에 있다.")
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        "steps": STEPS,
        "batch_sequences": BATCH_SEQUENCES,
        "pairs_per_sequence": PAIRS_PER_SEQUENCE,
        "seed": SEED,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "view_weight": VIEW_WEIGHT,
        "background_weight": BACKGROUND_WEIGHT,
        "negative_ceiling": NEGATIVE_CEILING,
        "objective": "balanced cosine distance on a 2-5 degree view and a masked background swap, plus a stop-gradient hinge if another sequence exceeds cosine 0.50",
        "holdout_rule": "smoother small distance, large distance at least half of frozen, different-sequence cosine not up by more than 0.05, rank and variance at least 90 percent",
        "go_rule": "official single-image D(5) lower, rank and variance at least 90 percent, retrieval drop under 0.03, and mAP or R@1 strictly above frozen",
        "train_sequences_only": True,
    }
    write_json(OUT / "protocol.json", protocol)
    train_records, holdout_names = split_records()
    frames = category_frames()
    examples = build_examples(train_records, frames, holdout_names)
    cache_info = build_cache(examples, frames, train_records)
    device = torch.device("cuda:0")
    stats = normalization_for("dinov2_vitb14")
    mean = torch.tensor(stats["mean"], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(stats["std"], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    student = LoRAStudent().to(device)
    anchor_np, _, _, _ = load_cached()
    smoke_report = smoke(student, device, anchor_np, mean, std)
    write_json(OUT / "smoke.json", smoke_report)
    trained = train(student, device, mean, std)
    holdout_records = [row for row in json.loads(SPLIT_PATH.read_text())["sequences"] if row["split"] == "internal_holdout"]
    holdout = evaluate_holdout(student, device, mean, std, frames, holdout_records)
    payload = {
        "protocol": protocol,
        "cache": cache_info,
        "smoke": smoke_report,
        "train": trained,
        "holdout": holdout,
    }
    if holdout["decision"]["promising"]:
        payload["official"] = official_eval(student, device, mean, std)
        payload["verdict"] = "go" if payload["official"]["decision"]["go"] else "no_go_downstream"
        payload["summary"] = (
            "Holdout gate는 통과했다. 공식 ABO Validation과 CORe50 Development를 한 번 평가했다."
            if payload["verdict"] == "go"
            else "Holdout은 유망해 보였지만 공식 downstream 개선이 없어 추가 학습으로 확대하지 않는다."
        )
    else:
        payload["verdict"] = "no_go_holdout"
        payload["summary"] = "Holdout에서 smoothness와 분리, rank, variance를 동시에 개선하지 못했다. ABO와 CORe50은 열지 않았고 추가 학습으로 확대하지 않는다."
    write_json(OUT / "comparison.json", payload)
    write_report(payload)
    print(payload["verdict"], flush=True)


if __name__ == "__main__":
    main()
