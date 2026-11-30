"""Stanford Online Products train retrieval. Test images stay unused."""

from __future__ import annotations

import zipfile

import numpy as np
import torch

from smoothie.crossview_change.eval.readout import project_readouts
from smoothie.crossview_change.eval.images import encode_center
from smoothie.crossview_change.paths import FEATURE_DIR, SOP_ROOT

SOP_ZIP_BYTES = 3083860082


def _train_table() -> tuple[list, np.ndarray]:
    root = SOP_ROOT / "Stanford_Online_Products"
    table = root / "Ebay_train.txt"
    archive = SOP_ROOT / "Stanford_Online_Products.zip"
    if not table.is_file():
        if not archive.is_file() or archive.stat().st_size != SOP_ZIP_BYTES:
            raise FileNotFoundError(archive)
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(SOP_ROOT)
    paths, instances = [], []
    for line in table.read_text().splitlines()[1:]:
        image_id, class_id, _super, relative = line.split()
        paths.append(root / relative)
        instances.append(int(class_id))
        del image_id
    return paths, np.asarray(instances, dtype=np.int64)


def load_sop_features(device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    paths, instances = _train_table()
    cls, patch = encode_center(paths, FEATURE_DIR / "sop_train_center.npz", device, batch_size=64)
    return cls, patch, instances


def _metrics(embedding: np.ndarray, instances: np.ndarray, device: torch.device) -> dict:
    values = torch.as_tensor(embedding, device=device)
    values = values / values.norm(dim=1, keepdim=True).clamp_min(1e-8)
    correct = np.zeros(len(instances), dtype=np.float64)
    average_precision = np.zeros(len(instances), dtype=np.float64)
    for start in range(0, len(instances), 256):
        stop = min(start + 256, len(instances))
        similarity = (values[start:stop] @ values.T).float()
        similarity[torch.arange(stop - start, device=device), torch.arange(start, stop, device=device)] = -2
        neighbor = instances[similarity.argmax(dim=1).cpu().numpy()]
        correct[start:stop] = (neighbor == instances[start:stop]).astype(np.float64)
        rows = similarity.cpu().numpy()
        for row_index, row in enumerate(rows):
            query = start + row_index
            positive = np.flatnonzero(instances == instances[query])
            positive = positive[positive != query]
            order = np.argsort(-row)
            rank = np.empty(len(row), dtype=np.int32)
            rank[order] = np.arange(1, len(row) + 1)
            precision = np.arange(1, len(positive) + 1) / np.sort(rank[positive])
            average_precision[query] = float(precision.mean())
    unique = np.unique(instances)
    per_instance = np.asarray([correct[instances == item].mean() for item in unique])
    per_map = np.asarray([average_precision[instances == item].mean() for item in unique])
    return {
        "recall_at_1": float(per_instance.mean()),
        "image_weighted_recall_at_1": float(correct.mean()),
        "map": float(per_map.mean()),
        "correct": correct,
        "instance": instances,
    }


def sop_retrieval(cls: np.ndarray, patch: np.ndarray, instances: np.ndarray, weight: np.ndarray, readout: str, device: torch.device) -> dict:
    projected = project_readouts(cls.astype(np.float32), patch.astype(np.float32), weight)[readout]
    return _metrics(projected, instances, device)
