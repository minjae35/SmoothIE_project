"""One pair per spin, with the 80/20 small-5° and moderate-10° mixture.

A batch contains distinct spins. Both views receive the same mild color
perturbation after the pair has already been accepted. Those magnitudes are
operating choices, not design constants.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from smoothie.data.pairs import _crop


def sample_jitter(rng: np.random.Generator, strength: dict) -> dict[str, float]:
    return {
        "brightness": float(rng.uniform(1.0 - strength["brightness"], 1.0 + strength["brightness"])),
        "contrast": float(rng.uniform(1.0 - strength["contrast"], 1.0 + strength["contrast"])),
        "saturation": float(rng.uniform(1.0 - strength["saturation"], 1.0 + strength["saturation"])),
        "hue": float(rng.uniform(-strength["hue"], strength["hue"])),
    }


def apply_jitter(image: Image.Image, params: dict[str, float]) -> torch.Tensor:
    tensor = TF.to_tensor(image)
    tensor = TF.adjust_brightness(tensor, params["brightness"])
    tensor = TF.adjust_contrast(tensor, params["contrast"])
    tensor = TF.adjust_saturation(tensor, params["saturation"])
    tensor = TF.adjust_hue(tensor, params["hue"])
    return tensor


def plan_epoch(
    spins: list[dict],
    epoch: int,
    seed: int,
    global_batch: int,
    near_probability: float = 0.8,
    jitter_strength: dict | None = None,
) -> dict:
    """Use each selected spin once. The same seed and epoch rebuild the same plan.

    The included spins are a prefix of one permutation, so every spin has the
    same chance to be dropped when the count is trimmed to a whole batch.
    Kinds are then assigned to the requested 80/20 mix. A spin that lacks the
    needed kind keeps the kind it has, and that count is reported as a
    substitution. Lists stay in permutation order so both GPUs build the same
    plan without depending on set iteration.
    """
    if global_batch < 2:
        raise ValueError("a VICReg batch needs at least two spins")
    usable = [row for row in spins if row["near"] or row["mid"]]
    rng = np.random.default_rng(seed + epoch * 100003)
    order = [int(index) for index in rng.permutation(len(usable))]
    target = (len(usable) // global_batch) * global_batch
    if target < global_batch:
        raise RuntimeError("not enough eligible spins to fill the epoch")
    chosen = order[:target]
    both: list[int] = []
    near_only: list[int] = []
    mid_only: list[int] = []
    for index in chosen:
        has_near = bool(usable[index]["near"])
        has_mid = bool(usable[index]["mid"])
        if has_near and has_mid:
            both.append(index)
        elif has_near:
            near_only.append(index)
        elif has_mid:
            mid_only.append(index)
    requested_near = int(round(near_probability * target))
    requested_mid = target - requested_near
    used_near_target = min(max(requested_near, len(near_only)), target - len(mid_only))
    near_from_both = used_near_target - len(near_only)
    both_order = [both[int(index)] for index in rng.permutation(len(both))] if both else []
    kind_of = {index: "near" for index in near_only}
    kind_of.update({index: "mid" for index in mid_only})
    kind_of.update({index: "near" for index in both_order[:near_from_both]})
    kind_of.update({index: "mid" for index in both_order[near_from_both:]})
    strength = jitter_strength or {"brightness": 0.2, "contrast": 0.2, "saturation": 0.1, "hue": 0.02}
    draws = []
    used_near = 0
    used_mid = 0
    for index in chosen:
        kind = kind_of[index]
        pool = usable[index][kind]
        pair = pool[int(rng.integers(0, len(pool)))]
        draws.append(
            {
                "spin_id": usable[index]["spin_id"],
                "square": usable[index]["square"],
                "azimuths": [int(pair[0]), int(pair[1])],
                "kind": kind,
                "jitter": sample_jitter(rng, strength),
            }
        )
        used_near += int(kind == "near")
        used_mid += int(kind == "mid")
    if len(draws) != target or len({draw["spin_id"] for draw in draws}) != target:
        raise RuntimeError("epoch plan lost a spin or repeated one")
    return {
        "draws": draws,
        "requested_near": requested_near,
        "requested_mid": requested_mid,
        "used_near": used_near,
        "used_mid": used_mid,
        "substituted": abs(used_near - requested_near),
        "dropped": len(usable) - target,
        "near_fraction": used_near / target,
    }


class PairBatch(Dataset):
    def __init__(self, draws: list[dict]):
        self.draws = draws

    def __len__(self) -> int:
        return len(self.draws)

    def __getitem__(self, index: int):
        draw = self.draws[index]
        left = Image.fromarray(_crop(draw["spin_id"], draw["azimuths"][0], draw["square"]))
        right = Image.fromarray(_crop(draw["spin_id"], draw["azimuths"][1], draw["square"]))
        return {
            "left": apply_jitter(left, draw["jitter"]),
            "right": apply_jitter(right, draw["jitter"]),
            "kind": draw["kind"],
            "spin_id": draw["spin_id"],
        }
