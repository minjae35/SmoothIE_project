"""Evaluation preprocessing shared by every model.

The frozen policy is pad-to-square. Val crops are already tight, and most are
wider than 256/224, so a short-side resize plus center crop cuts the object.
"""

from __future__ import annotations

from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
POLICY_CENTER_CROP = "center_crop"
POLICY_PAD_SQUARE = "pad_square"


def pad_to_square(image: Image.Image) -> Image.Image:
    width, height = image.size
    side = max(width, height)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(image, ((side - width) // 2, (side - height) // 2))
    return canvas


def geometry(image: Image.Image, policy: str) -> Image.Image:
    if image.mode != "RGB":
        image = image.convert("RGB")
    if policy == POLICY_CENTER_CROP:
        image = F.resize(image, 256, interpolation=InterpolationMode.BICUBIC, antialias=True)
        return F.center_crop(image, 224)
    if policy == POLICY_PAD_SQUARE:
        image = pad_to_square(image)
        return F.resize(image, [224, 224], interpolation=InterpolationMode.BICUBIC, antialias=True)
    raise ValueError(f"unknown preprocess policy: {policy}")


def eval_transform(policy: str = POLICY_PAD_SQUARE):
    def _apply(image: Image.Image):
        image = geometry(image, policy)
        tensor = F.to_tensor(image)
        return F.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)

    return _apply
