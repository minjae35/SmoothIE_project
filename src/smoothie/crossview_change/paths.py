"""Output locations for this design. Kept apart from any restored legacy tree.

Raw datasets are listed in configs/datasets.yaml. Caches and checkpoints stay
under the run directory so a later restore of the old project tree does not
share those files.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from smoothie.root import repo_root

ROOT = repo_root()
DATA = ROOT / "outputs" / "crossview_v1"
RUN = DATA / "runs" / "smoothie_crossview_change_v1"


def dataset_roots(config_path: Path | None = None) -> dict[str, Path]:
    path = config_path or (ROOT / "configs" / "datasets.yaml")
    loaded = yaml.safe_load(path.read_text()) or {}
    missing = [key for key in ("dexycb", "sop", "ssv2") if not loaded.get(key)]
    if missing:
        raise KeyError(f"dataset config is missing {missing}")
    return {key: Path(loaded[key]) for key in ("dexycb", "sop", "ssv2")}


_ROOTS = dataset_roots()
DEX_ROOT = _ROOTS["dexycb"] / "extracted"
DEX_ARCHIVES = _ROOTS["dexycb"] / "archives"
SOP_ROOT = _ROOTS["sop"]
SSV2_ROOT = _ROOTS["ssv2"]
DINOV2_REPO = DATA / "models" / "dinov2"
DINOV2_WEIGHTS = Path("/root/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth")
MANIFEST = RUN / "manifest.json"
FEATURE_DIR = RUN / "features"
TARGET_DIR = RUN / "targets"
DECISION_DIR = RUN / "decisions"
PILOT_DIR = RUN / "pilot"
EVAL_DIR = RUN / "pilot_eval"
