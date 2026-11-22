"""Local dataset roots and ABO JPEG checks.

Paths come from configs/datasets.yaml. Training and evaluation open files
that are already stored. They do not download images.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from PIL import Image

from smoothie.data.abo import MIN_SMALL_PAIRS, MIN_TRIPLETS, change_bin

_CONFIG_KEYS = ("abo", "core50", "davis2017")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def dataset_config(path: Path | None = None) -> dict:
    config_path = path or (repo_root() / "configs" / "datasets.yaml")
    with config_path.open() as handle:
        loaded = yaml.safe_load(handle)
    missing = [key for key in _CONFIG_KEYS if not loaded.get(key)]
    if missing:
        raise KeyError(f"dataset config is missing {missing}")
    return loaded


def dataset_root(name: str, config: dict | None = None) -> Path:
    loaded = config or dataset_config()
    return Path(loaded[name])


def abo_dirs(config: dict | None = None) -> dict[str, str]:
    loaded = config or dataset_config()
    dirs = loaded.get("abo_dirs")
    if not isinstance(dirs, dict) or set(dirs) != {"train", "val", "ineligible"}:
        raise KeyError("abo_dirs must define train, val, and ineligible")
    cleaned = {}
    for key, value in dirs.items():
        path = Path(str(value))
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"invalid ABO directory: {value}")
        cleaned[key] = path.as_posix()
    return cleaned


def _inside(root: Path, path: Path) -> None:
    if root != path and root not in path.parents:
        raise ValueError(f"image path escapes the ABO root: {path}")


def load_spin_buckets(config: dict | None = None) -> dict[str, str]:
    loaded = config or dataset_config()
    path = dataset_root("abo", loaded) / "spin_buckets.json"
    with path.open() as handle:
        payload = json.load(handle)
    buckets = payload.get("spins", payload)
    if not isinstance(buckets, dict):
        raise ValueError("spin_buckets.json must map spin ids to train, val, or ineligible")
    return buckets


def abo_image_path(relative: str, config: dict | None = None, buckets: dict | None = None) -> Path:
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"image path escapes the ABO root: {relative}")
    loaded = config or dataset_config()
    root = dataset_root("abo", loaded).resolve()
    dirs = abo_dirs(loaded)
    for folder in dirs.values():
        prefix = Path(folder).parts
        if relative_path.parts[: len(prefix)] == prefix:
            path = (root / relative_path).resolve()
            _inside(root, path)
            return path
    if len(relative_path.parts) < 2:
        raise ValueError(f"cannot find the spin id in {relative}")
    spin_id = relative_path.parts[-2]
    table = buckets if buckets is not None else load_spin_buckets(loaded)
    kind = table.get(spin_id)
    if kind not in dirs:
        raise KeyError(f"spin {spin_id} is not in the ABO folder map")
    path = (root / dirs[kind] / relative_path).resolve()
    _inside(root, path)
    return path


def abo_training_root(config: dict | None = None) -> Path:
    loaded = config or dataset_config()
    return (dataset_root("abo", loaded) / abo_dirs(loaded)["train"]).resolve()


def abo_training_image_path(relative: str, config: dict | None = None, buckets: dict | None = None) -> Path:
    """Training may open a file only when it lives under eligible/train."""
    path = abo_image_path(relative, config, buckets)
    root = abo_training_root(config)
    if root != path and root not in path.parents:
        raise ValueError("training reads only eligible/train")
    return path


def jpeg_is_intact(path: Path, width: int, height: int) -> bool:
    if not path.is_file():
        return False
    try:
        with path.open("rb") as handle:
            head = handle.read(2)
            handle.seek(-2, 2)
            tail = handle.read(2)
        if head != b"\xff\xd8" or tail != b"\xff\xd9":
            return False
        with Image.open(path) as image:
            return image.size == (int(width), int(height))
    except Exception:
        return False


def geometry_eligible(small_pairs: int, triplets: int) -> bool:
    """Final keep rule: at least 12 small 5° pairs and 10 uninterrupted triplets."""
    return int(small_pairs) >= MIN_SMALL_PAIRS and int(triplets) >= MIN_TRIPLETS


def small_pair_count(pairs: list[dict], low: float, high: float) -> int:
    count = 0
    for pair in pairs:
        change = pair.get("change")
        if pair.get("valid") and change is not None and change_bin(change, low, high) == "small":
            count += 1
    return count


def load_pair_eligibility(records_path: Path, tertiles_path: Path) -> dict[str, dict]:
    """Read the saved pair measurements. This does not open images."""
    edges = load_json(tertiles_path)["edges"]
    low, high = edges["small_max"], edges["moderate_max"]
    found = {}
    with records_path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("status") != "ok":
                continue
            spin_id = record["spin_id"]
            found[spin_id] = {
                "small_pairs": small_pair_count(record.get("pairs", []), low, high),
                "triplets": int(record.get("triplets") or 0),
                "split": record.get("split"),
            }
    return found


def select_spins_to_store(measurements: dict, split_doc: dict, excluded: dict, quality: dict[str, dict]) -> list[dict]:
    """Eligible train and validation spins.

    A spin must already have status ok, agree with the split manifest, and
    meet the saved small-pair and triplet floors. ROI success alone is not enough.
    Test spins and excluded pilot spins stay out.
    """
    split_of = {}
    test_ids = set()
    for group in split_doc["groups"]:
        for spin_id in group["spin_ids"]:
            split_of[spin_id] = group["split"]
            if group["split"] == "test":
                test_ids.add(spin_id)
    excluded_ids = set()
    for group in excluded.get("groups", []):
        excluded_ids.update(group["spin_ids"])
    chosen = []
    for row in measurements.get("spins", []):
        spin_id = row["spin_id"]
        split = row.get("split")
        if row.get("status") != "ok" or split not in ("train", "val"):
            continue
        if spin_id in test_ids or spin_id in excluded_ids:
            continue
        if split_of.get(spin_id) != split:
            continue
        stats = quality.get(spin_id)
        if stats is None or not geometry_eligible(stats["small_pairs"], stats["triplets"]):
            continue
        chosen.append(
            {
                "spin_id": spin_id,
                "split": split,
                "group_id": row.get("group_id"),
                "small_pairs": stats["small_pairs"],
                "triplets": stats["triplets"],
            }
        )
    return chosen


def training_spin_ids(chosen: list[dict]) -> set[str]:
    """Training uses the eligible train split only."""
    return {row["spin_id"] for row in chosen if row["split"] == "train"}


def select_eligible_manifest(buckets: dict[str, str]) -> list[dict]:
    """Download selection from the frozen eligible manifest.

    ``train`` and ``val`` are the spins that already met the small-pair and
    triplet floors. ``ineligible`` stays out. This does not recompute those floors.
    """
    chosen = []
    for spin_id, kind in buckets.items():
        if kind in ("train", "val"):
            chosen.append({"spin_id": spin_id, "split": kind})
        elif kind != "ineligible":
            raise ValueError(f"unknown manifest bucket {kind} for {spin_id}")
    return chosen


def load_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)
