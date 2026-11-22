"""RGB-crop dataset for one object split. It never chooses the split itself."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from smoothie.data.store import abo_training_image_path, abo_training_root, training_spin_ids
from smoothie.data.transforms import POLICY_PAD_SQUARE, eval_transform


class RGBCropDataset(Dataset):
    def __init__(self, root: Path | str, records: list[dict], policy: str = POLICY_PAD_SQUARE):
        self.root = Path(root)
        self.records = list(records)
        self.transform = eval_transform(policy)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        path = self.root / record["path"]
        with Image.open(path) as image:
            tensor = self.transform(image)
        return {
            "image": tensor,
            "object_id": record["object_id"],
            "category": record["category"],
            "sequence": record["sequence"],
            "path": record["path"],
        }


class ABOTrainDataset(Dataset):
    """ABO training views from eligible train spins only."""

    def __init__(self, records: list[dict], allowed_spin_ids: set[str], config: dict | None = None, buckets: dict | None = None):
        allowed = set(allowed_spin_ids)
        blocked = sorted({record.get("spin_id") for record in records} - allowed)
        if blocked:
            raise ValueError("training records include spins outside the eligible train set")
        self.root = abo_training_root(config)
        self.records = list(records)
        self.allowed_spin_ids = allowed
        self.config = config
        self.buckets = buckets

    @classmethod
    def from_selection(cls, chosen: list[dict], records: list[dict], config: dict | None = None, buckets: dict | None = None):
        allowed = training_spin_ids(chosen)
        kept = [record for record in records if record.get("spin_id") in allowed]
        return cls(kept, allowed, config, buckets)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        path = abo_training_image_path(record["path"], self.config, self.buckets)
        with Image.open(path) as image:
            image = image.convert("RGB")
        return {
            "image": image,
            "spin_id": record.get("spin_id"),
            "path": record["path"],
        }
