"""Sequential MNIST translation positive control.

Ordered and shuffled models share the initial weights, the triplets, and the
sampling stream. Only the order of the three frames changes. The architecture
below is written to disk before any update and then loaded back unchanged.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.svm import SVR
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import MNIST

from smoothie.metrics.collapse import collapse_stats
from smoothie.metrics.trajectory import chord_angle_deg, excess_deg

ROOT = Path("/workspace/SmoothIE_project")
OUT = ROOT / "outputs" / "smoothie_analysis" / "sequential_mnist_pc"
SELECTION = ROOT / "outputs" / "smoothie_train" / "selection.json"
MNIST_ROOT = Path("/workspace/datasets/MNIST")
SEED = 0
FIT_COUNT = 4096
HOLD_COUNT = 1024
PROBE_SEQUENCES = 256
LENGTH = 20
CANVAS = 64
DIGIT = 28
MAX_ORIGIN = CANVAS - DIGIT
BATCH = 32
STEPS = 300
LR = 1e-3
WEIGHT_DECAY = 1e-4
ALPHA = 1.0
BETA = 0.25
TINY = 1e-6
RIDGE = 1.0

CONFIG = {
    "experiment": "sequential_mnist_translation_positive_control",
    "frozen_before_training": True,
    "input": [1, CANVAS, CANVAS],
    "pixel_input_scale": "cnn sees uint8/255; pixel probe and pixel geometry use raw uint8 intensities",
    "output_dim": 128,
    "learned_layers": [
        {"type": "conv", "in_channels": 1, "out_channels": 32, "kernel": 3, "stride": 1, "padding": 1},
        {"type": "relu"},
        {"type": "blur_pool", "kernel": [1, 2, 1], "stride": 2},
        {"type": "conv", "in_channels": 32, "out_channels": 64, "kernel": 3, "stride": 1, "padding": 1},
        {"type": "relu"},
        {"type": "blur_pool", "kernel": [1, 2, 1], "stride": 2},
        {"type": "conv", "in_channels": 64, "out_channels": 128, "kernel": 3, "stride": 1, "padding": 1},
        {"type": "relu"},
        {"type": "blur_pool", "kernel": [1, 2, 1], "stride": 2},
        {"type": "conv", "in_channels": 128, "out_channels": 128, "kernel": 3, "stride": 1, "padding": 1},
        {"type": "relu"},
        {"type": "blur_pool", "kernel": [1, 2, 1], "stride": 2},
        {"type": "conv", "in_channels": 128, "out_channels": 128, "kernel": 3, "stride": 1, "padding": 1},
        {"type": "relu"},
        {"type": "flatten"},
        {"type": "linear", "in_features": 2048, "out_features": 256},
        {"type": "relu"},
        {"type": "linear", "in_features": 256, "out_features": 128},
    ],
    "learned_weighted_layers": 7,
    "blur_pool": "fixed binomial blur then stride-2 subsampling, not a learned layer",
    "output_activation": "none",
    "optimizer": {"name": "AdamW", "lr": LR, "weight_decay": WEIGHT_DECAY, "steps": STEPS, "batch": BATCH},
    "loss": {"alpha": ALPHA, "beta": BETA, "variance_epsilon": 1e-4, "covariance_divisor": "output_dim", "covariance_denominator": "batch-1"},
    "probe_fit_sequences": PROBE_SEQUENCES,
    "probe_fit_reason": "full fit set is 4096 sequences x 20 frames; pixel RBF-SVR at that size was estimated at hours, so 256 fit sequences and all 20 frames are locked before any score",
    "svr": {"C": 1.0, "gamma": "scale", "epsilon": 0.1},
    "linear_probe": {"frame": 0, "ridge": RIDGE, "standardize": True},
    "direction": "one of four cardinal directions, 1 pixel per frame, starts that stay inside for 20 frames",
}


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
    if isinstance(value, Path):
        return str(value)
    return value


class BlurPool(nn.Module):
    def __init__(self):
        super().__init__()
        base = torch.tensor([1.0, 2.0, 1.0])
        kernel = base[:, None] * base[None, :]
        kernel = kernel / kernel.sum()
        self.register_buffer("kernel", kernel[None, None])

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        channels = images.shape[1]
        weight = self.kernel.expand(channels, 1, 3, 3)
        blurred = F.conv2d(images, weight, padding=1, groups=channels)
        return blurred[:, :, ::2, ::2]


class StraightCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv4 = nn.Conv2d(128, 128, 3, padding=1)
        self.conv5 = nn.Conv2d(128, 128, 3, padding=1)
        self.pool = BlurPool()
        self.fc1 = nn.Linear(2048, 256)
        self.fc2 = nn.Linear(256, 128)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        hidden = self.pool(F.relu(self.conv1(images)))
        hidden = self.pool(F.relu(self.conv2(hidden)))
        hidden = self.pool(F.relu(self.conv3(hidden)))
        hidden = self.pool(F.relu(self.conv4(hidden)))
        hidden = F.relu(self.conv5(hidden))
        if hidden.shape[-2:] != (4, 4):
            raise RuntimeError(f"unexpected spatial size {tuple(hidden.shape)}")
        hidden = torch.flatten(hidden, 1)
        return self.fc2(F.relu(self.fc1(hidden)))


def check_straight_line() -> None:
    line = torch.arange(3, dtype=torch.float32)[:, None] * torch.tensor([[0.0, 2.0]])
    loss, tiny = straightness(line[0:1], line[1:2], line[2:3])
    if tiny.any() or abs(float(loss) + 1.0) > 1e-5:
        raise RuntimeError("a constant raw displacement is not straight")


def straightness(first: torch.Tensor, second: torch.Tensor, third: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    left = second - first
    right = third - second
    left_norm = left.norm(dim=-1)
    right_norm = right.norm(dim=-1)
    tiny = (left_norm < TINY) | (right_norm < TINY)
    cosine = (left * right).sum(dim=-1) / left_norm.clamp_min(1e-12) / right_norm.clamp_min(1e-12)
    valid = (~tiny) & torch.isfinite(cosine)
    loss = -cosine[valid].mean() if bool(valid.any()) else first.new_zeros(())
    return loss, tiny


def variance_penalty(features: torch.Tensor) -> torch.Tensor:
    centered = features - features.mean(dim=0)
    variance = centered.square().sum(dim=0) / (features.shape[0] - 1)
    std = torch.sqrt(variance + 1e-4)
    return torch.relu(1.0 - std).mean()


def covariance_penalty(features: torch.Tensor) -> torch.Tensor:
    centered = features - features.mean(dim=0)
    covariance = (centered.T @ centered) / (features.shape[0] - 1)
    off = covariance.square().sum() - covariance.diagonal().square().sum()
    return off / features.shape[1]


def load_mnist() -> tuple[np.ndarray, np.ndarray]:
    dataset = MNIST(str(MNIST_ROOT), train=True, download=True)
    images = dataset.data.numpy().astype(np.uint8)
    labels = dataset.targets.numpy().astype(np.int64)
    if images.shape != (60000, 28, 28):
        raise RuntimeError(f"unexpected MNIST shape {images.shape}")
    return images, labels


def valid_origin(start: int, step: int) -> bool:
    last = start + (LENGTH - 1) * step
    return 0 <= start <= MAX_ORIGIN and 0 <= last <= MAX_ORIGIN


def generate(images: np.ndarray, labels: np.ndarray, rng: np.random.Generator) -> dict:
    order = rng.permutation(len(images))
    fit_ids = np.sort(order[:FIT_COUNT])
    hold_ids = np.sort(order[FIT_COUNT : FIT_COUNT + HOLD_COUNT])
    probe_ids = np.sort(rng.choice(fit_ids, size=PROBE_SEQUENCES, replace=False))
    selected = np.sort(np.concatenate([fit_ids, hold_ids]))
    clips = np.zeros((len(selected), LENGTH, CANVAS, CANVAS), dtype=np.uint8)
    centers = np.zeros((len(selected), LENGTH, 2), dtype=np.float64)
    directions = np.zeros((len(selected), 2), dtype=np.int64)
    index_of = {int(image_id): index for index, image_id in enumerate(selected)}
    options = ((1, 0), (-1, 0), (0, 1), (0, -1))
    for image_id in selected:
        slot = index_of[int(image_id)]
        step_x, step_y = options[int(rng.integers(0, 4))]
        x_choices = [origin for origin in range(MAX_ORIGIN + 1) if valid_origin(origin, step_x)]
        y_choices = [origin for origin in range(MAX_ORIGIN + 1) if valid_origin(origin, step_y)]
        origin_x = int(x_choices[int(rng.integers(0, len(x_choices)))])
        origin_y = int(y_choices[int(rng.integers(0, len(y_choices)))])
        directions[slot] = (step_x, step_y)
        digit = images[int(image_id)]
        for frame in range(LENGTH):
            x_pos = origin_x + frame * step_x
            y_pos = origin_y + frame * step_y
            clips[slot, frame, y_pos : y_pos + DIGIT, x_pos : x_pos + DIGIT] = digit
            centers[slot, frame] = (x_pos + 13.5, y_pos + 13.5)
    return {
        "fit_ids": fit_ids,
        "hold_ids": hold_ids,
        "probe_ids": probe_ids,
        "selected": selected,
        "clips": clips,
        "centers": centers,
        "directions": directions,
        "labels": labels[selected],
        "index_of": index_of,
    }


def build_schedule(fit_slots: np.ndarray, rng: np.random.Generator) -> list[dict]:
    permutations = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    schedule = []
    for _step in range(STEPS):
        chosen = rng.choice(len(fit_slots), size=BATCH, replace=False)
        starts = rng.integers(0, LENGTH - 2, size=BATCH)
        perms = rng.integers(0, len(permutations), size=BATCH)
        schedule.append(
            {
                "slots": fit_slots[chosen].astype(int),
                "starts": starts.astype(int),
                "permutations": [permutations[int(item)] for item in perms],
            }
        )
    return schedule


def frames_of(data: dict, step: dict, shuffled: bool) -> torch.Tensor:
    batch = []
    for slot, start, permutation in zip(step["slots"], step["starts"], step["permutations"]):
        frames = data["clips"][slot, start : start + 3]
        if shuffled:
            frames = frames[list(permutation)]
        batch.append(frames)
    array = np.stack(batch).astype(np.float32) / 255.0
    return torch.from_numpy(array)


def train_model(initial: dict, data: dict, schedule: list[dict], shuffled: bool, device: torch.device) -> tuple[dict, list[dict], float]:
    model = StraightCNN().to(device)
    model.load_state_dict(initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    history = []
    started = time.perf_counter()
    for step, batch in enumerate(schedule):
        images = frames_of(data, batch, shuffled).to(device)
        flat = images.reshape(BATCH * 3, 1, CANVAS, CANVAS)
        encoded = model(flat).view(BATCH, 3, -1)
        straight, tiny = straightness(encoded[:, 0], encoded[:, 1], encoded[:, 2])
        variance = torch.stack([variance_penalty(encoded[:, time_index]) for time_index in range(3)]).mean()
        covariance = torch.stack([covariance_penalty(encoded[:, time_index]) for time_index in range(3)]).mean()
        loss = straight + ALPHA * variance + BETA * covariance
        if not torch.isfinite(loss):
            raise RuntimeError(f"{'shuffled' if shuffled else 'ordered'} loss is not finite at step {step + 1}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        displacements = (encoded[:, 1:] - encoded[:, :-1]).detach()
        norms = displacements.norm(dim=-1)
        history.append(
            {
                "step": step + 1,
                "loss": float(loss.detach()),
                "straightness": float(straight.detach()),
                "variance": float(variance.detach()),
                "covariance": float(covariance.detach()),
                "mean_step_norm": float(norms.mean()),
                "min_step_norm": float(norms.min()),
                "tiny_fraction": float(tiny.float().mean()),
            }
        )
        if step + 1 == 20:
            elapsed = time.perf_counter() - started
            if elapsed / 20.0 * (2 * STEPS) > 3600:
                raise RuntimeError(f"20-step rate implies the 600 updates exceed one GPU hour ({elapsed:.1f}s for 20 steps)")
        if step + 1 in (1, 20, 300):
            print(json.dumps({"stage": "train", "shuffled": shuffled, **history[-1]}), flush=True)
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}, history, time.perf_counter() - started


def encode_split(state: dict, data: dict, slots: np.ndarray, device: torch.device) -> np.ndarray:
    model = StraightCNN().to(device).eval()
    model.load_state_dict(state)
    rows = []
    with torch.inference_mode():
        for start in range(0, len(slots), 64):
            chunk = slots[start : start + 64]
            images = torch.from_numpy(data["clips"][chunk].astype(np.float32) / 255.0).unsqueeze(2)
            images = images.reshape(-1, 1, CANVAS, CANVAS).to(device)
            encoded = []
            for cursor in range(0, len(images), 256):
                encoded.append(model(images[cursor : cursor + 256]).cpu())
            rows.append(torch.cat(encoded).view(len(chunk), LENGTH, -1).numpy())
    return np.concatenate(rows).astype(np.float32)


def sequence_geometry(raw: np.ndarray) -> dict:
    unit_norms = np.linalg.norm(raw, axis=1)
    usable = np.isfinite(raw).all(axis=1) & (unit_norms >= TINY)
    unit = np.zeros_like(raw, dtype=np.float64)
    unit[usable] = raw[usable] / unit_norms[usable, None]
    distances = []
    for frame in range(LENGTH - 1):
        if usable[frame] and usable[frame + 1]:
            distances.append(1.0 - float(np.dot(unit[frame], unit[frame + 1])))
    displacements = np.diff(raw.astype(np.float64), axis=0)
    displacement_norm = np.linalg.norm(displacements, axis=1)
    straight = []
    tiny = 0
    possible_straight = LENGTH - 2
    for frame in range(possible_straight):
        if displacement_norm[frame] < TINY or displacement_norm[frame + 1] < TINY:
            tiny += 1
            continue
        cosine = float(np.dot(displacements[frame], displacements[frame + 1]) / (displacement_norm[frame] * displacement_norm[frame + 1]))
        if np.isfinite(cosine):
            straight.append(float(np.clip(cosine, -1.0, 1.0)))
        else:
            tiny += 1
    steps = np.linalg.norm(np.diff(unit, axis=0), axis=1)
    step_ok = []
    for frame in range(LENGTH - 1):
        if usable[frame] and usable[frame + 1] and steps[frame] >= TINY:
            step_ok.append(steps[frame])
        else:
            step_ok.append(np.nan)
    step_ok = np.asarray(step_ok)
    jerk = []
    speed = []
    for frame in range(LENGTH - 3):
        window = step_ok[frame : frame + 3]
        if np.any(~np.isfinite(window)):
            jerk.append(np.nan)
        else:
            logs = np.log(window)
            jerk.append(abs(float(logs[2] - 2 * logs[1] + logs[0])))
    for frame in range(LENGTH - 2):
        if np.isfinite(step_ok[frame]) and np.isfinite(step_ok[frame + 1]):
            speed.append(abs(float(np.log(step_ok[frame + 1]) - np.log(step_ok[frame]))))
        else:
            speed.append(np.nan)
    angles = []
    coarse = []
    excess = []
    for center in range(2, LENGTH - 2):
        if not np.all(usable[center - 2 : center + 3]):
            angles.append(np.nan)
            coarse.append(np.nan)
            excess.append(np.nan)
            continue
        points = unit[center - 2 : center + 3]
        alpha = chord_angle_deg(points[2] - points[1], points[3] - points[2])
        wide = chord_angle_deg(points[2] - points[0], points[4] - points[2])
        angles.append(np.nan if alpha is None else alpha)
        coarse.append(np.nan if wide is None else wide)
        excess.append(np.nan if alpha is None or wide is None else excess_deg(alpha, wide))
    return {
        "S": straight,
        "tiny_triplets": tiny,
        "possible_triplets": possible_straight,
        "D": distances,
        "E": excess,
        "alpha": angles,
        "alpha_coarse": coarse,
        "J": jerk,
        "V": speed,
    }


def summarize(values: list[float], upper: float) -> dict:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return {"mean": None, "tail": None, "n": 0}
    return {"mean": float(array.mean()), "tail": float(np.quantile(array, upper)), "n": int(len(array))}


def per_id_summary(rows: list[dict], key: str, upper: float) -> dict[str, float]:
    output = {}
    for row in rows:
        summary = summarize(row[key], upper)
        if summary["mean"] is not None:
            output[row["image_id"]] = summary["mean"]
            output[row["image_id"] + "|tail"] = summary["tail"]
    return output


def means_only(rows: list[dict], key: str) -> dict[str, float]:
    return {row["image_id"]: float(np.mean(row[key])) for row in rows if len(row[key]) > 0}


def paired(reference: dict[str, float], candidate: dict[str, float]) -> dict:
    keys = sorted(set(reference) & set(candidate))
    if len(keys) < 2:
        return {"units": len(keys), "point": None, "ci95": None, "lower95_one_sided": None, "upper95_one_sided": None}
    delta = np.array([candidate[key] - reference[key] for key in keys], dtype=np.float64)
    draw = np.random.default_rng(SEED).integers(0, len(keys), size=(10000, len(keys)))
    samples = delta[draw].mean(axis=1)
    return {
        "units": len(keys),
        "point": float(delta.mean()),
        "ci95": [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))],
        "lower95_one_sided": float(np.quantile(samples, 0.05)),
        "upper95_one_sided": float(np.quantile(samples, 0.95)),
    }


def aggregate_geometry(features: np.ndarray, image_ids: np.ndarray) -> tuple[list[dict], dict]:
    rows = []
    possible = {"D": 0, "E": 0, "J": 0, "V": 0, "S": 0}
    computable = {"D": 0, "E": 0, "J": 0, "V": 0, "S": 0}
    tiny = 0
    for image_id, raw in zip(image_ids, features):
        scored = sequence_geometry(raw)
        rows.append({"image_id": str(int(image_id)), **scored})
        possible["D"] += LENGTH - 1
        possible["E"] += LENGTH - 4
        possible["J"] += LENGTH - 3
        possible["V"] += LENGTH - 2
        possible["S"] += scored["possible_triplets"]
        computable["D"] += len(scored["D"])
        computable["E"] += int(np.isfinite(scored["E"]).sum())
        computable["J"] += int(np.isfinite(scored["J"]).sum())
        computable["V"] += int(np.isfinite(scored["V"]).sum())
        computable["S"] += len(scored["S"])
        tiny += scored["tiny_triplets"]
    coverage = {"possible": possible, "computable": computable, "tiny_raw_triplets": tiny, "tiny_fraction": tiny / possible["S"]}
    return rows, coverage


def display_block(rows: list[dict]) -> dict:
    block = {}
    for key, upper in (("D", 0.95), ("E", 0.90), ("J", 0.90), ("V", 0.90), ("alpha", 0.90), ("alpha_coarse", 0.90)):
        per_id = []
        tails = []
        for row in rows:
            summary = summarize(row[key], upper)
            if summary["mean"] is not None:
                per_id.append(summary["mean"])
                tails.append(summary["tail"])
        block[key] = {
            "id_mean": None if not per_id else float(np.mean(per_id)),
            "id_mean_of_within_tail": None if not tails else float(np.mean(tails)),
            "ids": len(per_id),
        }
    straight = means_only(rows, "S")
    block["S"] = {"id_mean": None if not straight else float(np.mean(list(straight.values()))), "ids": len(straight)}
    return block


def fit_svr(features: np.ndarray, targets: np.ndarray) -> tuple[SVR, SVR, np.ndarray, np.ndarray]:
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    scaled = (features - mean) / std
    horizontal = SVR(C=1.0, gamma="scale", epsilon=0.1)
    vertical = SVR(C=1.0, gamma="scale", epsilon=0.1)
    horizontal.fit(scaled, targets[:, 0])
    vertical.fit(scaled, targets[:, 1])
    return horizontal, vertical, mean, std


def predict_position(model_x: SVR, model_y: SVR, mean: np.ndarray, std: np.ndarray, features: np.ndarray) -> np.ndarray:
    scaled = (features - mean) / std
    return np.stack([model_x.predict(scaled), model_y.predict(scaled)], axis=1)


def position_errors(features: np.ndarray, centers: np.ndarray, model_x, model_y, mean, std) -> dict[str, dict[str, float]]:
    truth = centers[:, 2:]
    read = predict_position(model_x, model_y, mean, std, features[:, 2:].reshape(-1, features.shape[-1])).reshape(len(features), LENGTH - 2, 2)
    copy = predict_position(model_x, model_y, mean, std, features[:, 1:-1].reshape(-1, features.shape[-1])).reshape(len(features), LENGTH - 2, 2)
    extrapolated = (2.0 * features[:, 1:-1] - features[:, :-2]).reshape(-1, features.shape[-1])
    extra = predict_position(model_x, model_y, mean, std, extrapolated).reshape(len(features), LENGTH - 2, 2)
    def rmse(prediction: np.ndarray) -> dict[str, float]:
        per_id = np.sqrt(np.mean(np.square(prediction - truth).sum(axis=-1), axis=1))
        return {str(index): float(value) for index, value in enumerate(per_id)}
    return {"read": rmse(read), "copy": rmse(copy), "extrap": rmse(extra)}


def ridge_probe(features: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    scaled = (features - mean) / std
    targets = np.eye(10, dtype=np.float64)[labels]
    gram = scaled.T @ scaled
    gram.flat[:: features.shape[1] + 1] += RIDGE
    weight = np.linalg.solve(gram, scaled.T @ targets)
    return weight, mean, std


def classify(features: np.ndarray, weight: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((features - mean) / std @ weight).argmax(axis=1)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    selection_before = (SELECTION.stat().st_mtime, SELECTION.stat().st_size)
    started = time.perf_counter()
    check_straight_line()
    write_json(OUT / "config.json", CONFIG)
    loaded = json.loads((OUT / "config.json").read_text())
    if loaded["learned_weighted_layers"] != 7 or loaded["output_dim"] != 128:
        raise RuntimeError("the frozen config does not match the specified network")
    images, labels = load_mnist()
    rng = np.random.default_rng(SEED)
    data = generate(images, labels, rng)
    if not np.array_equal(np.sort(data["fit_ids"]), data["fit_ids"]):
        raise RuntimeError("fit ids were not stored independently of presentation order")
    manifest = {
        "seed": SEED,
        "fit_ids": data["fit_ids"],
        "hold_ids": data["hold_ids"],
        "probe_ids": data["probe_ids"],
        "fit_count": int(len(data["fit_ids"])),
        "hold_count": int(len(data["hold_ids"])),
        "probe_locked_before_training": True,
    }
    write_json(OUT / "manifest.json", manifest)
    fit_slots = np.array([data["index_of"][int(image_id)] for image_id in data["fit_ids"]])
    hold_slots = np.array([data["index_of"][int(image_id)] for image_id in data["hold_ids"]])
    probe_slots = np.array([data["index_of"][int(image_id)] for image_id in data["probe_ids"]])
    schedule = build_schedule(fit_slots, rng)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    initial_model = StraightCNN()
    initial = {key: value.detach().cpu().clone() for key, value in initial_model.state_dict().items()}
    torch.save(initial, OUT / "init.pt")
    print(json.dumps({"stage": "train_ordered", "device": str(device)}), flush=True)
    ordered_state, ordered_history, ordered_seconds = train_model(initial, data, schedule, False, device)
    torch.save(ordered_state, OUT / "ordered.pt")
    print(json.dumps({"stage": "train_shuffled"}), flush=True)
    shuffled_state, shuffled_history, shuffled_seconds = train_model(initial, data, schedule, True, device)
    torch.save(shuffled_state, OUT / "shuffled.pt")
    (OUT / "ordered_history.jsonl").write_text("".join(json.dumps(row) + "\n" for row in ordered_history))
    (OUT / "shuffled_history.jsonl").write_text("".join(json.dumps(row) + "\n" for row in shuffled_history))

    probe_started = time.perf_counter()
    states = {"init": initial, "ordered": ordered_state, "shuffled": shuffled_state}
    hold_features = {name: encode_split(state, data, hold_slots, device) for name, state in states.items()}
    probe_features = {name: encode_split(state, data, probe_slots, device) for name, state in states.items()}
    fit_frame0 = {name: encode_split(state, data, fit_slots, device)[:, 0] for name, state in states.items()}
    pixel_hold = data["clips"][hold_slots].reshape(len(hold_slots), LENGTH, -1).astype(np.float32)
    pixel_probe = data["clips"][probe_slots].reshape(len(probe_slots), LENGTH, -1).astype(np.float32)
    pixel_frame0 = data["clips"][fit_slots, 0].reshape(len(fit_slots), -1).astype(np.float32)
    representations = {
        "ordered": hold_features["ordered"],
        "shuffled": hold_features["shuffled"],
        "init": hold_features["init"],
        "pixel": pixel_hold,
    }
    geometry = {}
    coverage = {}
    blocks = {}
    for name, features in representations.items():
        rows, covered = aggregate_geometry(features, data["hold_ids"])
        geometry[name] = rows
        coverage[name] = covered
        blocks[name] = display_block(rows)
    rank = {}
    for name, features in representations.items():
        flat = features.reshape(-1, features.shape[-1])
        finite = flat[np.isfinite(flat).all(axis=1)]
        rank[name] = collapse_stats(finite)
        rank[name]["dimension"] = int(features.shape[-1])
        rank[name]["collapsed"] = bool(rank[name].get("collapsed", False))

    position = {}
    gains = {}
    probe_centers = data["centers"][probe_slots]
    hold_centers = data["centers"][hold_slots]
    probe_bank = {**probe_features, "pixel": pixel_probe}
    for name, features in representations.items():
        source = probe_bank[name].reshape(-1, probe_bank[name].shape[-1])
        model_x, model_y, mean, std = fit_svr(source, probe_centers.reshape(-1, 2))
        keyed = position_errors(features, hold_centers, model_x, model_y, mean, std)
        mapped = {}
        for kind, values in keyed.items():
            mapped[kind] = {str(int(data["hold_ids"][int(index)])): value for index, value in values.items()}
        position[name] = {kind: {"id_mean": float(np.mean(list(values.values())))} for kind, values in mapped.items()}
        position[name]["per_id"] = mapped
        gains[name] = {image_id: mapped["copy"][image_id] - mapped["extrap"][image_id] for image_id in mapped["copy"]}

    digit = {}
    fit_labels = data["labels"][fit_slots]
    hold_labels = data["labels"][hold_slots]
    frame0_bank = {**fit_frame0, "pixel": pixel_frame0}
    hold_frame0 = {name: features[:, 0] for name, features in hold_features.items()}
    hold_frame0["pixel"] = pixel_hold[:, 0]
    for name in ("ordered", "shuffled", "init", "pixel"):
        weight, mean, std = ridge_probe(frame0_bank[name], fit_labels)
        predicted = classify(hold_frame0[name], weight, mean, std)
        per_id = {str(int(image_id)): float(pred == label) for image_id, pred, label in zip(data["hold_ids"], predicted, hold_labels)}
        digit[name] = {"accuracy": float(np.mean(list(per_id.values()))), "per_id": per_id}
    probe_seconds = time.perf_counter() - probe_started

    straight_ids = {
        name: means_only(geometry[name], "S")
        for name in representations
    }
    s_contrast = paired(straight_ids["shuffled"], straight_ids["ordered"])
    extrap_vs_copy = paired(position["ordered"]["per_id"]["copy"], position["ordered"]["per_id"]["extrap"])
    digit_contrast = paired(digit["shuffled"]["per_id"], digit["ordered"]["per_id"])
    position_contrast = {
        other: {
            "extrap_rmse": paired(position[other]["per_id"]["extrap"], position["ordered"]["per_id"]["extrap"]),
            "gain": paired(gains[other], gains["ordered"]),
        }
        for other in ("shuffled", "init", "pixel")
    }
    geometry_contrast = {}
    for key in ("D", "E", "J", "V"):
        geometry_contrast[key] = {}
        for other in ("shuffled", "init", "pixel"):
            reference = {row["image_id"]: float(np.nanmean(row[key])) for row in geometry[other] if np.isfinite(row[key]).any()}
            candidate = {row["image_id"]: float(np.nanmean(row[key])) for row in geometry["ordered"] if np.isfinite(row[key]).any()}
            geometry_contrast[key][other] = paired(reference, candidate)

    tiny_fraction = coverage["ordered"]["tiny_fraction"]
    nonfinite = any(not np.isfinite(row["loss"]) for row in ordered_history + shuffled_history)
    collapsed = any(rank[name]["collapsed"] for name in ("ordered", "shuffled"))
    withheld = bool(tiny_fraction > 0.01)
    failed = bool(nonfinite or collapsed)
    s_pass = s_contrast["point"] is not None and s_contrast["point"] >= 0.10 and s_contrast["ci95"][0] > 0
    prediction_pass = extrap_vs_copy["point"] is not None and extrap_vs_copy["point"] < 0 and extrap_vs_copy["ci95"][1] < 0
    digit_pass = digit["ordered"]["accuracy"] >= 0.70 and digit_contrast["lower95_one_sided"] > -0.03
    passed = bool(s_pass and prediction_pass and digit_pass and not withheld and not failed)
    report = {
        "trained": True,
        "passed_original_pc": passed,
        "judgment_withheld": withheld,
        "failed_constant_or_nonfinite": failed,
        "gates": {"raw_S": s_pass, "extrapolation_beats_copy": prediction_pass, "digit": digit_pass},
        "seconds": {"ordered_train": ordered_seconds, "shuffled_train": shuffled_seconds, "probe_cpu_and_inference": probe_seconds, "total": time.perf_counter() - started},
        "device": str(device),
        "coverage": coverage,
        "blocks": blocks,
        "rank": rank,
        "position_id_mean": {name: {kind: position[name][kind] for kind in ("read", "copy", "extrap")} for name in position},
        "gain_id_mean": {name: float(np.mean(list(values.values()))) for name, values in gains.items()},
        "digit_accuracy": {name: digit[name]["accuracy"] for name in digit},
        "paired": {
            "ordered_minus_shuffled_S": s_contrast,
            "ordered_extrap_minus_copy": extrap_vs_copy,
            "ordered_minus_shuffled_digit": digit_contrast,
            "position": position_contrast,
            "geometry_ordered_minus_reference": geometry_contrast,
        },
        "confirmation_not_used": True,
        "official_test_not_used": True,
    }
    if (SELECTION.stat().st_mtime, SELECTION.stat().st_size) != selection_before:
        raise RuntimeError("selection.json changed")
    write_json(OUT / "report.json", report)
    print(json.dumps({"stage": "done", "passed": passed, "withheld": withheld, "S": s_contrast, "digit": report["digit_accuracy"], "gain": report["gain_id_mean"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
