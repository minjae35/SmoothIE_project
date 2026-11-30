"""Constants copied from the frozen execution spec. Do not tune these."""

from __future__ import annotations

from pathlib import Path

import yaml

from .paths import ROOT

SERIALS = (
    "836212060125",
    "839512060362",
    "840412060917",
    "841412060263",
    "932122060857",
    "932122060861",
    "932122061900",
    "932122062010",
)

SUBJECTS = (
    "20200709-subject-01",
    "20200813-subject-02",
    "20200820-subject-03",
    "20200903-subject-04",
    "20200908-subject-05",
    "20200918-subject-06",
    "20200928-subject-07",
    "20201002-subject-08",
    "20201015-subject-09",
    "20201022-subject-10",
)

S1_TRAIN = (0, 1, 2, 3, 4, 5, 9)
S1_VAL = (6,)
S1_TEST = (7, 8)
FIT_SUBJECTS = (0, 1, 2, 3, 4)
CALIBRATION_SUBJECTS = (5, 9)
TRAIN_CAMERAS = (0, 1, 2, 4, 5, 6)
HELDOUT_CAMERAS = (3, 7)
SHIFTS = ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3))
LAGS = (3, 9, 18)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_config(path: str | Path | None = None) -> dict:
    config_path = Path(path) if path else ROOT / "configs" / "smoothie_crossview_change_v1.yaml"
    with open(config_path) as handle:
        payload = yaml.safe_load(handle)
    if payload["design_id"] != "smoothie_crossview_change_v1":
        raise ValueError(payload["design_id"])
    if payload["allow_automatic_backbone_change"] or payload["allow_automatic_loss_search"]:
        raise ValueError("automatic search is disabled by the frozen spec")
    return payload
