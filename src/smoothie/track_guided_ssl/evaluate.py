"""Development evaluation for the frozen DINO ViT-S/16 and the two trained teachers.

Features are the L2-normalized CLS. The DINO head is not written to the cache.
SOP test, Washington, SSv2 official validation, and DexYCB subjects 08/09 stay closed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from smoothie.track_guided_ssl.data import RUN, dataset_roots, eval_tensor, load_config, load_manifest
from smoothie.track_guided_ssl.decisions import stage1_decision

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
SERIALS_NOTE = "camera index follows meta.yml serial order"


def _roots():
    roots = dataset_roots()
    return Path(roots["dexycb"]) / "extracted", Path(roots["sop"]), Path(roots["ssv2"])


@torch.no_grad()
def cls_representation(model, images: torch.Tensor) -> torch.Tensor:
    model.eval()
    images = images.to(next(model.parameters()).device)
    _, features = model(images)
    return F.normalize(features.float(), dim=-1)


def cache_matches_forward(model, image, destination: Path) -> np.ndarray:
    tensor = eval_tensor(image).unsqueeze(0)
    features = cls_representation(model, tensor).cpu().numpy()
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(destination, cls=features.astype(np.float16))
    stored = np.load(destination)["cls"].astype(np.float32)
    again = cls_representation(model, tensor).cpu().numpy()
    if stored.shape[-1] != 384 or features.shape[-1] != 384:
        raise RuntimeError("downstream features must be the 384-d CLS")
    if not np.allclose(stored, features, atol=1e-3) or not np.allclose(again, features, atol=1e-5):
        raise RuntimeError("evaluation cache does not match the single-crop forward")
    return features


def _load_eval(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        return eval_tensor(image.convert("RGB"))


def _encode(model, paths: list[Path], destination: Path, batch_size: int = 128) -> np.ndarray:
    from concurrent.futures import ThreadPoolExecutor

    destination.mkdir(parents=True, exist_ok=True)
    done = destination / "done.json"
    array_path = destination / "cls.f16.npy"
    progress = destination / "progress.json"
    if done.is_file() and array_path.is_file():
        stored = json.loads(done.read_text())
        if stored.get("count") == len(paths):
            return np.load(array_path)
    if array_path.is_file() and progress.is_file() and not done.is_file():
        mem = np.lib.format.open_memmap(array_path, mode="r+", dtype=np.float16, shape=(len(paths), 384))
        start_at = int(json.loads(progress.read_text()).get("count", 0))
    else:
        mem = np.lib.format.open_memmap(array_path, mode="w+", dtype=np.float16, shape=(len(paths), 384))
        start_at = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(start_at, len(paths), batch_size):
            batch = paths[start : start + batch_size]
            tensors = list(pool.map(_load_eval, batch))
            features = cls_representation(model, torch.stack(tensors)).cpu().numpy().astype(np.float16)
            mem[start : start + len(batch)] = features
            if start // batch_size % 20 == 0:
                mem.flush()
                progress.write_text(json.dumps({"count": start + len(batch)}))
    mem.flush()
    done.write_text(json.dumps({"count": len(paths), "representation": "normalized_cls_384"}))
    return np.array(mem)


def _bootstrap(values: np.ndarray, clusters: np.ndarray, repeats: int = 10000, seed: int = 20261129) -> dict:
    order = np.argsort(clusters)
    clusters = np.asarray(clusters)[order]
    values = np.asarray(values, dtype=np.float64)[order]
    unique, starts = np.unique(clusters, return_index=True)
    means = np.add.reduceat(values, starts) / np.diff(np.append(starts, len(values)))
    generator = np.random.default_rng(seed)
    draws = means[generator.integers(0, len(means), size=(repeats, len(means)))].mean(axis=1)
    percentiles = np.percentile(draws, [5, 10, 90, 95])
    return {"mean": float(means.mean()), "p05": float(percentiles[0]), "p10": float(percentiles[1]), "p90": float(percentiles[2]), "p95": float(percentiles[3]), "clusters": int(len(unique))}


def _rank_variance(values: np.ndarray) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    variance = float(array.var(axis=0).mean())
    centered = array - array.mean(axis=0, keepdims=True)
    energy = np.linalg.svd(centered, compute_uv=False) ** 2
    total = float(energy.sum())
    probability = energy[energy > 0] / total
    rank = float(np.exp(-np.sum(probability * np.log(probability))))
    return rank, variance


def sop_scores(features: np.ndarray, instances: np.ndarray, device: torch.device) -> dict:
    values = torch.as_tensor(features, device=device)
    values = values / values.norm(dim=1, keepdim=True).clamp_min(1e-8)
    correct = np.empty(len(instances), dtype=np.float64)
    for start in range(0, len(instances), 1024):
        stop = min(start + 1024, len(instances))
        similarity = values[start:stop] @ values.T
        similarity[torch.arange(stop - start, device=device), torch.arange(start, stop, device=device)] = -2
        neighbor = instances[similarity.argmax(dim=1).cpu().numpy()]
        correct[start:stop] = (neighbor == instances[start:stop]).astype(np.float64)
    unique = np.unique(instances)
    per_instance = np.asarray([correct[instances == item].mean() for item in unique])
    return {
        "recall_at_1": float(per_instance.mean()),
        "image_weighted_recall_at_1": float(correct.mean()),
        "per_instance": per_instance,
        "instance": unique,
    }


def _crop_visible(joints_2d: np.ndarray, width: int, height: int) -> np.ndarray:
    if height <= width:
        new_h, new_w = 256, int(round(width * 256 / height))
    else:
        new_w, new_h = 256, int(round(height * 256 / width))
    left = max((new_w - 224) // 2, 0)
    top = max((new_h - 224) // 2, 0)
    x = joints_2d[:, 0] * new_w / width - left
    y = joints_2d[:, 1] * new_h / height - top
    return (x >= 0) & (x < 224) & (y >= 0) & (y < 224)


def _object_joints(label_path: Path, grasp: int):
    with np.load(label_path) as label:
        joints = label["joint_3d"][0]
        observed = label["joint_2d"][0]
        pose = label["pose_y"][grasp]
    if joints.shape != (21, 3) or not np.isfinite(joints).all() or np.min(joints) <= -0.5:
        return None
    rotation, translation = pose[:, :3], pose[:, 3]
    return (joints - translation) @ rotation, observed


def dex_tables(features_by_key: dict[str, np.ndarray]) -> dict:
    dex, _, _ = _roots()
    forbidden = {"20201002-subject-08", "20201015-subject-09"}
    subjects = sorted(path.name for path in dex.iterdir() if path.is_dir() and path.name not in {"calibration"} | forbidden)
    if forbidden & set(subjects):
        raise RuntimeError("final DexYCB subjects were opened")
    rows = []
    camera_size = {}
    for subject in subjects:
        for sequence in sorted(path for path in (dex / subject).iterdir() if path.is_dir()):
            meta = yaml.safe_load((sequence / "meta.yml").read_text())
            for camera, serial in enumerate(meta["serials"]):
                camera_dir = sequence / serial
                for image in sorted(camera_dir.glob("color_*.jpg")):
                    frame = int(image.stem.split("_")[1])
                    key = f"{subject}/{sequence.name}/{camera}/{frame}"
                    if key not in features_by_key:
                        continue
                    label = camera_dir / f"labels_{frame:06d}.npz"
                    parsed = _object_joints(label, int(meta["ycb_grasp_ind"]))
                    if parsed is None:
                        continue
                    joints, observed = parsed
                    if camera_dir not in camera_size:
                        with Image.open(image) as handle:
                            camera_size[camera_dir] = handle.size
                    width, height = camera_size[camera_dir]
                    visible = _crop_visible(observed, width, height)
                    rows.append({
                        "key": key,
                        "subject": subject,
                        "sequence": f"{subject}/{sequence.name}",
                        "camera": camera,
                        "frame": frame,
                        "ycb": int(meta["ycb_ids"][int(meta["ycb_grasp_ind"])]),
                        "joints": joints.astype(np.float32),
                        "visible": visible,
                    })
    return {"rows": rows}


def vobs(rows: list[dict], features: dict[str, np.ndarray]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        if row["subject"] != "20200928-subject-07":
            continue
        grouped.setdefault(row["sequence"], []).append(row)
    names, scores = [], []
    for name, items in grouped.items():
        by_frame: dict[int, list[dict]] = {}
        for item in items:
            by_frame.setdefault(item["frame"], []).append(item)
        distances = []
        for frame_rows in by_frame.values():
            for left_index, left in enumerate(frame_rows):
                for right in frame_rows[left_index + 1 :]:
                    a = features[left["key"]]
                    b = features[right["key"]]
                    distances.append(float(np.sum((a - b) ** 2)))
        if distances:
            names.append(name)
            scores.append(float(np.mean(distances)))
    return {"sequence": names, "vobs": np.asarray(scores, dtype=np.float64)}


def object_probe(rows: list[dict], features: dict[str, np.ndarray]) -> dict:
    from smoothie.crossview_change.eval.readout import fit_logistic, predict_logistic

    fit_subjects = {row["subject"] for row in rows} - {"20200928-subject-07"}
    cameras = {0, 2, 5}

    def bundles(subjects: set[str]):
        grouped: dict[str, list[dict]] = {}
        labels = {}
        for row in rows:
            if row["subject"] not in subjects or row["camera"] not in cameras:
                continue
            grouped.setdefault((row["sequence"], row["frame"]), []).append(row)
            labels[row["sequence"]] = row["ycb"]
        by_sequence: dict[str, list[tuple]] = {}
        for (sequence, frame), items in grouped.items():
            if len(items) < 3:
                continue
            by_sequence.setdefault(sequence, []).append((frame, items))
        xs, ys, names = [], [], []
        for sequence, frames in by_sequence.items():
            frames = sorted(frames)
            chosen = np.linspace(0, len(frames) - 1, min(10, len(frames)))
            for index in dict.fromkeys(int(round(item)) for item in chosen):
                vectors = np.stack([features[item["key"]] for item in frames[index][1]])
                pooled = vectors.mean(axis=0)
                pooled = pooled / max(np.linalg.norm(pooled), 1e-8)
                xs.append(pooled)
                ys.append(labels[sequence])
                names.append(sequence)
        return np.stack(xs).astype(np.float32), np.asarray(ys), np.asarray(names)

    fit_x, fit_y, _ = bundles(fit_subjects)
    val_x, val_y, val_name = bundles({"20200928-subject-07"})
    classes = sorted(set(fit_y.tolist()) | set(val_y.tolist()))
    mapping = {label: index for index, label in enumerate(classes)}
    model = fit_logistic(fit_x, np.asarray([mapping[int(item)] for item in fit_y]), len(classes), lam=0.01, device="cuda:0")
    prediction = predict_logistic(val_x, model)
    correct = prediction == np.asarray([mapping[int(item)] for item in val_y])
    per_sequence = []
    names = []
    for sequence in dict.fromkeys(val_name.tolist()):
        chosen = val_name == sequence
        names.append(sequence)
        per_sequence.append(float(correct[chosen].mean()))
    return {"accuracy": float(np.mean(per_sequence)), "sequence": names, "correct": np.asarray(per_sequence), "classes": len(classes), "lambda": 0.01}


def hand_probe(rows: list[dict], features: dict[str, np.ndarray]) -> dict:
    from smoothie.crossview_change.targets.linalg import fit_shared_ridge, predict_ridge

    train_cameras = {0, 1, 2, 4, 5, 6}
    train, val = [], []
    for row in rows:
        if row["camera"] not in train_cameras or not bool(row["visible"].all()):
            continue
        item = (row["sequence"], features[row["key"]], row["joints"], row["visible"])
        (val if row["subject"] == "20200928-subject-07" else train).append(item)
    train_x = np.stack([item[1] for item in train])
    train_y = np.stack([item[2].reshape(-1) for item in train])
    weights = np.ones(len(train_x))
    model = fit_shared_ridge(train_x, train_y, weights, l2=0.01)
    mean_pose = np.mean(np.stack([item[2] for item in train]), axis=0)

    def scores(split, predictor):
        grouped: dict[str, list[float]] = {}
        for sequence, vector, target, visible in split:
            prediction = predictor(vector).reshape(21, 3)
            error = np.linalg.norm(prediction[visible] - target[visible], axis=1).mean()
            grouped.setdefault(sequence, []).append(float(error))
        names = sorted(grouped)
        return names, np.asarray([float(np.mean(grouped[name])) for name in names])

    names, learned = scores(val, lambda vector: predict_ridge(vector[None], model)[0])
    _, baseline = scores(val, lambda vector: mean_pose.reshape(-1))
    return {"sequence": names, "mpjpe": learned, "train_mean_mpjpe": baseline}


def ssv2_scores(model, device: torch.device) -> dict:
    _, _, root = _roots()
    split = json.loads((root / "pilot_split.json").read_text())
    directory = getattr(model, "feature_name", "unnamed")
    def matrix(clips, name):
        paths = []
        for clip in clips:
            frames = [root / "clips" / "_frames" / clip["id"] / f"{index:02d}.jpg" for index in range(8)]
            if not all(path.is_file() for path in frames):
                raise FileNotFoundError(str(frames[0]))
            paths.extend(frames)
        features = _encode(model, paths, RUN / "features" / directory / name, batch_size=128)
        return features.reshape(len(clips), 8 * 384).astype(np.float32)
    fit_x = matrix(split["fit"], "ssv2_fit")
    val_x = matrix(split["validation"], "ssv2_val")
    fit_y = np.asarray([item["class"] for item in split["fit"]])
    val_y = np.asarray([item["class"] for item in split["validation"]])
    best = None
    grid = []
    for lr in (1e-3, 3e-3):
        for decay in (0.0, 1e-4):
            prediction = _linear_probe(fit_x, fit_y, val_x, lr, decay, device)
            correct = (prediction == val_y).astype(np.float64)
            row = {"lr": lr, "weight_decay": decay, "top1": float(correct.mean()), "correct": correct}
            grid.append({key: value for key, value in row.items() if key != "correct"})
            if best is None or row["top1"] > best["top1"]:
                best = row
    return {"top1": best["top1"], "correct": best["correct"], "clip": [item["id"] for item in split["validation"]], "grid": grid, "short_classes": len(split["short_classes"])}


def _linear_probe(fit_x, fit_y, val_x, lr, decay, device, epochs=30, seed=123) -> np.ndarray:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    weight_cpu = torch.empty(174, fit_x.shape[1])
    torch.nn.init.normal_(weight_cpu, std=0.01, generator=generator)
    weight = torch.nn.Parameter(weight_cpu.to(device))
    bias = torch.nn.Parameter(torch.zeros(174, device=device))
    optimizer = torch.optim.AdamW(
        [{"params": [weight], "weight_decay": decay}, {"params": [bias], "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.999),
    )
    inputs = torch.as_tensor(fit_x)
    target = torch.as_tensor(fit_y)
    for _ in range(epochs):
        order = torch.randperm(len(inputs), generator=generator)
        for start in range(0, len(inputs), 512):
            chosen = order[start : start + 512]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(inputs[chosen].to(device) @ weight.T + bias, target[chosen].to(device))
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        return torch.argmax(torch.as_tensor(val_x, device=device) @ weight.T + bias, dim=1).cpu().numpy()


def development_dlocal(model) -> dict:
    manifest = load_manifest()
    clips = [clip for clip in manifest["clips"] if clip["role"] == "diagnostic"]
    paths, pairs = [], []
    root = Path(dataset_roots()["walking_tours"]) / "frames"
    cursor = 0
    for clip in clips:
        # 1 second is two stored frames. Use the clip's t and t+1s endpoints that exist.
        indexes = [clip["frames"][0], clip["frames"][2]]
        for index in indexes:
            paths.append(root / clip["city"] / f"{index:06d}.jpg")
        pairs.append((cursor, cursor + 1, clip["video_id"] + ":" + str(clip["pts"][0])))
        cursor += 2
    directory = getattr(model, "feature_name", "unnamed")
    features = _encode(model, paths, RUN / "features" / directory / "wt_diagnostic", batch_size=128).astype(np.float32)
    distances, clusters = [], []
    for left, right, name in pairs:
        distances.append(float(np.sum((features[left] - features[right]) ** 2)))
        clusters.append(name)
    return {"dlocal": float(np.mean(distances)), "per_clip": np.asarray(distances), "clip": clusters}


def compare_arm(name: str, point: float, baseline: float, difference: np.ndarray, clusters: np.ndarray) -> dict:
    contrast = _bootstrap(difference, clusters)
    contrast["point"] = point
    contrast["baseline"] = baseline
    return contrast


def smoke(device: str = "cuda:0") -> None:
    from smoothie.track_guided_ssl.data import limit_threads
    limit_threads()
    """A few real images through every eval path, before the full run."""
    from smoothie.track_guided_ssl.model import build_pair
    from smoothie.track_guided_ssl.data import checkpoint_path

    torch_device = torch.device(device)
    _, teacher = build_pair(str(checkpoint_path()), 0.0)
    teacher.to(torch_device).eval()
    teacher.feature_name = "smoke"
    dex, sop, ssv2 = _roots()
    table = sop / "Stanford_Online_Products" / "Ebay_train.txt"
    paths, instances = [], []
    for line in table.read_text().splitlines()[1:65]:
        _, class_id, _, relative = line.split()
        paths.append(sop / "Stanford_Online_Products" / relative)
        instances.append(int(class_id))
    features = _encode(teacher, paths, RUN / "features" / "smoke" / "sop", batch_size=32)
    scores = sop_scores(features.astype(np.float32), np.asarray(instances), torch_device)
    sequence = next(path for path in (dex / "20200928-subject-07").iterdir() if path.is_dir())
    dex_paths = []
    for camera in sorted(path for path in sequence.iterdir() if path.is_dir()):
        dex_paths.extend(sorted(camera.glob("color_*.jpg"))[:2])
    _encode(teacher, dex_paths, RUN / "features" / "smoke" / "dex", batch_size=8)
    print(json.dumps({"sop_images": len(paths), "sop_r1": scores["recall_at_1"], "dex_images": len(dex_paths), "feature_dim": int(features.shape[1])}), flush=True)


def write_stage1(report: dict) -> dict:
    decision = stage1_decision(report)
    destination = RUN / "decisions"
    destination.mkdir(parents=True, exist_ok=True)
    payload = {"decision": decision, "report": {key: value for key, value in report.items() if key != "tasks"}}
    # Arrays are summarized by the caller. Keep the decision JSON small.
    (destination / "stage1.json").write_text(json.dumps({"decision": decision, "summary": report.get("summary", {})}, indent=2))
    return decision


def _teacher(name: str, device: torch.device):
    from smoothie.track_guided_ssl.data import checkpoint_path
    from smoothie.track_guided_ssl.model import build_pair

    _, teacher = build_pair(str(checkpoint_path()), 0.0)
    if name != "frozen":
        checkpoint = torch.load(RUN / "runs" / "seed17" / name / "last.pt", map_location="cpu", weights_only=False)
        teacher.load_state_dict(checkpoint["teacher"])
    teacher.feature_name = name
    return teacher.to(device).eval()


def _dex_records() -> list[dict]:
    dex, _, _ = _roots()
    forbidden = {"20201002-subject-08", "20201015-subject-09"}
    records = []
    for subject in sorted(path.name for path in dex.iterdir() if path.is_dir() and path.name not in forbidden | {"calibration"}):
        for sequence in sorted(path for path in (dex / subject).iterdir() if path.is_dir()):
            meta = yaml.safe_load((sequence / "meta.yml").read_text())
            for camera, serial in enumerate(meta["serials"]):
                for image in sorted((sequence / serial).glob("color_*.jpg")):
                    frame = int(image.stem.split("_")[1])
                    records.append({
                        "key": f"{subject}/{sequence.name}/{camera}/{frame}",
                        "path": image,
                        "subject": subject,
                        "sequence": f"{subject}/{sequence.name}",
                        "camera": camera,
                        "frame": frame,
                        "grasp": int(meta["ycb_grasp_ind"]),
                        "ycb": int(meta["ycb_ids"][int(meta["ycb_grasp_ind"])]),
                    })
    return records


class FeatureTable:
    """Row lookup over a feature memmap. Membership follows the encoded keys."""

    def __init__(self, array: np.ndarray, keys: list[str]):
        self.array = array
        self.index = {key: index for index, key in enumerate(keys)}

    def __contains__(self, key: str) -> bool:
        return key in self.index

    def __getitem__(self, key: str) -> np.ndarray:
        return np.asarray(self.array[self.index[key]], dtype=np.float32)


def _as_list(value):
    return value.tolist() if hasattr(value, "tolist") else list(value)


def _contrast(track: dict, other: dict, value_key: str, name_key: str) -> dict:
    other_values = dict(zip(_as_list(other[name_key]), _as_list(other[value_key])))
    names = []
    difference = []
    for name, value in zip(_as_list(track[name_key]), _as_list(track[value_key])):
        names.append(str(name))
        difference.append(float(value) - float(other_values[name]))
    return _bootstrap(np.asarray(difference), np.asarray(names))


def run_development(device: str = "cuda:0") -> dict:
    from smoothie.track_guided_ssl.data import limit_threads
    limit_threads()
    torch_device = torch.device(device)
    names = ["frozen", "framewise_mask", "track_mask"]
    train_cameras = {0, 1, 2, 4, 5, 6}
    dex_records = [
        item for item in _dex_records()
        if item["subject"] == "20200928-subject-07" or item["camera"] in train_cameras
    ]
    dex_paths = [item["path"] for item in dex_records]
    dex_keys = [item["key"] for item in dex_records]
    _, sop_root, _ = _roots()
    sop_paths, instances = [], []
    table = sop_root / "Stanford_Online_Products" / "Ebay_train.txt"
    for line in table.read_text().splitlines()[1:]:
        _, class_id, _, relative = line.split()
        sop_paths.append(sop_root / "Stanford_Online_Products" / relative)
        instances.append(int(class_id))
    instances = np.asarray(instances)
    stored = {}
    for name in names:
        print(f"encoding {name}", flush=True)
        model = _teacher(name, torch_device)
        sop = _encode(model, sop_paths, RUN / "features" / name / "sop")
        dex = _encode(model, dex_paths, RUN / "features" / name / "dex")
        stored[name] = {
            "sop": sop_scores(sop.astype(np.float32), instances, torch_device),
            "dex": FeatureTable(dex, dex_keys),
            "video": ssv2_scores(model, torch_device),
            "dlocal": development_dlocal(model),
        }
        del model
        torch.cuda.empty_cache()
        print(f"encoded {name}", flush=True)
    rows = dex_tables(stored["frozen"]["dex"])["rows"]
    detail = {}
    summary = {"models": {}}
    for name in names:
        table = stored[name]["dex"]
        observed = vobs(rows, table)
        objects = object_probe(rows, table)
        hand = hand_probe(rows, table)
        subject = np.stack([table[row["key"]] for row in rows if row["subject"] == "20200928-subject-07"])
        rank, variance = _rank_variance(subject)
        detail[name] = {
            "sop": stored[name]["sop"],
            "video": stored[name]["video"],
            "vobs": observed,
            "object": objects,
            "hand": hand,
            "dlocal": stored[name]["dlocal"]["dlocal"],
            "rank": rank,
            "variance": variance,
        }
        summary["models"][name] = {
            "sop_r1": stored[name]["sop"]["recall_at_1"],
            "ssv2": stored[name]["video"]["top1"],
            "vobs": float(observed["vobs"].mean()),
            "object": objects["accuracy"],
            "dlocal": stored[name]["dlocal"]["dlocal"],
            "hand": float(hand["mpjpe"].mean()),
            "hand_train_mean": float(hand["train_mean_mpjpe"].mean()),
            "rank": rank,
            "variance": variance,
        }
    cfg = load_config()
    report = {
        "tasks": {},
        "vobs_track": summary["models"]["track_mask"]["vobs"],
        "vobs_framewise": summary["models"]["framewise_mask"]["vobs"],
        "dlocal_track": summary["models"]["track_mask"]["dlocal"],
        "dlocal_framewise": summary["models"]["framewise_mask"]["dlocal"],
        "rank_ratio": summary["models"]["track_mask"]["rank"] / summary["models"]["frozen"]["rank"],
        "variance_ratio": summary["models"]["track_mask"]["variance"] / summary["models"]["frozen"]["variance"],
        "hand_limit": cfg["hand_relative_limit"],
        "harm_margin": cfg["harm_margin"],
    }
    point_names = {"sop": "sop_r1", "dex": "object", "ssv2": "ssv2"}
    for task, value_key, name_key in (
        ("sop", "per_instance", "instance"),
        ("dex", "correct", "sequence"),
        ("ssv2", "correct", "clip"),
    ):
        source = {"sop": "sop", "dex": "object", "ssv2": "video"}[task]
        report["tasks"][task] = {
            "track": summary["models"]["track_mask"][point_names[task]],
            "frozen": summary["models"]["frozen"][point_names[task]],
            "framewise": summary["models"]["framewise_mask"][point_names[task]],
            "versus_framewise": _contrast(detail["track_mask"][source], detail["framewise_mask"][source], value_key, name_key),
            "versus_frozen": _contrast(detail["track_mask"][source], detail["frozen"][source], value_key, name_key),
        }
    frozen_hand = dict(zip(detail["frozen"]["hand"]["sequence"], detail["frozen"]["hand"]["mpjpe"]))
    names = list(detail["track_mask"]["hand"]["sequence"])
    relative = np.asarray([
        (float(value) - float(frozen_hand[name])) / float(frozen_hand[name])
        for name, value in zip(names, detail["track_mask"]["hand"]["mpjpe"])
    ])
    report["hand_relative_p95"] = _bootstrap(relative, np.asarray(names))["p95"]
    from smoothie.track_guided_ssl.decisions import stage1_decision
    decision = stage1_decision(report)
    (RUN / "decisions").mkdir(parents=True, exist_ok=True)
    (RUN / "decisions" / "development_points.json").write_text(json.dumps(summary, indent=2))
    (RUN / "decisions" / "stage1.json").write_text(json.dumps({"decision": decision, "summary": summary, "contrasts": {
        task: {
            "versus_framewise": {key: value["versus_framewise"][key] for key in ("mean", "p05", "p10", "p90", "p95")},
            "versus_frozen": {key: value["versus_frozen"][key] for key in ("mean", "p05", "p10", "p90", "p95")},
        }
        for task, value in report["tasks"].items()
    }, "rank_ratio": report["rank_ratio"], "variance_ratio": report["variance_ratio"], "hand_relative_p95": report["hand_relative_p95"]}, indent=2))
    print(json.dumps({"summary": summary, "decision": decision}), flush=True)
    return {"summary": summary, "decision": decision}


def main() -> None:
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "development":
        run_development()
    else:
        smoke()


if __name__ == "__main__":
    main()
