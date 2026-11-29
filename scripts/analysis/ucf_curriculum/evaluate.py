"""Locked test readout. Category labels are used only here."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import CUT, Encoder, ROOT_OUT

OUT = Path(ROOT_OUT)
VIDEOS = Path("/dev/shm/ucf101_dl/UCF-101")
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)


def rows(split: str):
    name = "trainlist01.txt" if split == "train" else "testlist01.txt"
    output = []
    for line in (OUT / "ucfTrainTestlist" / name).read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split()
        label = int(parts[1]) - 1 if len(parts) > 1 else None
        output.append((parts[0], label))
    if split == "test":
        classes = (OUT / "ucfTrainTestlist" / "classInd.txt").read_text().splitlines()
        lookup = {line.split()[1]: int(line.split()[0]) - 1 for line in classes if line.strip()}
        output = [(name, lookup[name.split("/")[0]]) for name, _ in output]
    return output


def read_frame(capture, index):
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    if not ok or frame is None:
        return None
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(frame).permute(2, 0, 1)


def frame_distance(frames, lookup, left, right):
    if frames.get(left) is None or frames.get(right) is None:
        return None
    difference = float((frames[left].float().mean(0) - frames[right].float().mean(0)).abs().mean()) / 255
    if difference > CUT:
        return None
    return float(((lookup[left] - lookup[right]) ** 2).sum())


def encode(model, device):
    features = {}
    distances = {}
    model.eval()
    for split in ("train", "test"):
        hidden_rows = []
        adjacent_rows = []
        stride_rows = []
        labels = []
        names = []
        for name, label in rows(split):
            capture = cv2.VideoCapture(str(VIDEOS / name))
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if count < 9:
                capture.release()
                continue
            picks = [int(round(i * (count - 1) / 7)) for i in range(8)]
            wanted = list(dict.fromkeys(picks + [0, 1, 8]))
            frames = {index: read_frame(capture, index) for index in wanted}
            capture.release()
            if any(frames[index] is None for index in picks):
                continue
            order = [index for index in wanted if frames[index] is not None]
            batch = torch.stack([frames[index] for index in order]).float().cuda() / 255
            batch = (batch - MEAN.cuda()) / STD.cuda()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                hidden, _ = model(batch)
            hidden = F.normalize(hidden.float(), dim=-1)
            lookup = {index: hidden[position] for position, index in enumerate(order)}
            hidden_rows.append(torch.stack([lookup[index] for index in picks]).mean(0).cpu())
            labels.append(label)
            names.append(name)
            adjacent_rows.append(frame_distance(frames, lookup, 0, 1) if split == "test" else None)
            stride_rows.append(frame_distance(frames, lookup, 0, 8) if split == "test" else None)
        features[split] = torch.stack(hidden_rows)
        distances[split] = {"adjacent": adjacent_rows, "stride8": stride_rows, "names": names, "labels": labels}
    torch.save({"train": features["train"], "test": features["test"], "meta": distances}, OUT / device / "features.pt")
    return features, distances


def probe(train_x, train_y, test_x, test_y):
    layer = nn.Linear(512, 101).cuda()
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.1, momentum=0.9)
    train_x, train_y = train_x.cuda(), torch.tensor(train_y).cuda()
    test_x = test_x.cuda()
    for _ in range(20):
        order = torch.randperm(len(train_x), device="cuda")
        for start in range(0, len(train_x), 256):
            picked = order[start:start + 256]
            loss = F.cross_entropy(layer(train_x[picked]), train_y[picked])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    with torch.inference_mode():
        prediction = layer(test_x).argmax(1).cpu().numpy()
    target = np.asarray(test_y)
    return prediction, float((prediction == target).mean())


def bootstrap(scores, rng):
    scores = np.asarray(scores, dtype=np.float64)
    if len(scores) == 0:
        return {"n": 0, "point": None, "ci95": None}
    draw = scores[rng.integers(0, len(scores), size=(10000, len(scores)))].mean(1)
    return {"n": int(len(scores)), "point": float(scores.mean()), "ci95": [float(np.quantile(draw, 0.025)), float(np.quantile(draw, 0.975))]}


def main() -> None:
    device_name = sys.argv[1]
    torch.manual_seed(0)
    model = Encoder().cuda()
    checkpoint = torch.load(OUT / device_name / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert checkpoint["arm"] == device_name and checkpoint["step"] == 30000
    model.load_state_dict(checkpoint["model"])
    features, distances = encode(model, device_name)
    torch.manual_seed(0)
    prediction, accuracy = probe(features["train"], distances["train"]["labels"], features["test"], distances["test"]["labels"])
    rng = np.random.default_rng(0)
    correct = (prediction == np.asarray(distances["test"]["labels"])).astype(np.float64)
    adjacent = [value for value in distances["test"]["adjacent"] if value is not None]
    stride8 = [value for value in distances["test"]["stride8"] if value is not None]
    payload = {
        "arm": device_name,
        "top1": accuracy,
        "top1_videos": bootstrap(correct, rng),
        "adjacent": bootstrap(adjacent, rng),
        "stride8": bootstrap(stride8, rng),
        "per_video": {
            "names": distances["test"]["names"],
            "adjacent": distances["test"]["adjacent"],
            "stride8": distances["test"]["stride8"],
            "correct": correct.tolist(),
        },
    }
    centered = features["test"].float() - features["test"].float().mean(0)
    singular = torch.linalg.svdvals(centered)
    payload["effective_rank"] = float((singular / singular.sum()).clamp_min(1e-12).neg().mul((singular / singular.sum()).clamp_min(1e-12).log()).sum().exp())
    (OUT / device_name / "eval.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()
