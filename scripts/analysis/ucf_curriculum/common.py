"""Shared SimCLR batch for the UCF101 curriculum. No coefficient search."""

from __future__ import annotations

import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18
from torchvision.transforms import functional as TF

ROOT_OUT = "/workspace/SmoothIE_project/outputs/smoothie_analysis/ucf_curriculum"
TEMPERATURE = 0.5
CUT = 0.20
BATCH = 128
UPDATES = 30000
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        net = resnet18(weights=None)
        self.backbone = nn.Sequential(*list(net.children())[:-1])
        self.projector = nn.Sequential(nn.Linear(512, 2048), nn.ReLU(inplace=True), nn.Linear(2048, 128))

    def forward(self, images):
        hidden = self.backbone(images).flatten(1).float()
        return hidden, self.projector(hidden)


def coefficient(step: int, arm: str) -> float:
    if arm == "early" and 1 <= step <= 10000:
        return 1.0
    if arm == "late" and 10001 <= step <= 20000:
        return 1.0
    if arm in {"control", "early", "late"}:
        return 0.0
    raise ValueError(arm)


def learning_rate(step: int) -> float:
    base = 0.3 * BATCH / 256
    if step <= 1000:
        return base * step / 1000
    progress = (step - 1000) / (UPDATES - 1000)
    return 0.5 * base * (1 + math.cos(math.pi * progress))


def generator(step: int, index: int, view: int) -> torch.Generator:
    seed = int(hashlib.sha256(f"{step}:{index}:{view}".encode()).hexdigest()[:8], 16)
    output = torch.Generator()
    output.manual_seed(seed)
    return output


def _jitter(image, gen):
    def unit():
        return float(torch.rand(1, generator=gen))

    if unit() < 0.8:
        for fn, amount in (
            (TF.adjust_brightness, 0.8),
            (TF.adjust_contrast, 0.8),
            (TF.adjust_saturation, 0.8),
        ):
            image = fn(image, 1 + (unit() * 2 - 1) * amount)
        image = TF.adjust_hue(image, (unit() * 2 - 1) * 0.2)
    if unit() < 0.2:
        image = TF.rgb_to_grayscale(image, num_output_channels=3)
    if unit() < 0.5:
        sigma = 0.1 + unit() * 1.9
        image = TF.gaussian_blur(image, kernel_size=9, sigma=sigma)
    return image


def crop_window(height: int, width: int, gen: torch.Generator):
    area = height * width
    for _ in range(10):
        target = float(torch.empty(1).uniform_(0.08, 1.0, generator=gen)) * area
        log_ratio = torch.empty(1).uniform_(math.log(0.75), math.log(4 / 3), generator=gen)
        aspect = float(log_ratio.exp())
        crop_w = int(round(math.sqrt(target * aspect)))
        crop_h = int(round(math.sqrt(target / aspect)))
        if 0 < crop_w <= width and 0 < crop_h <= height:
            top = int(torch.randint(0, height - crop_h + 1, (1,), generator=gen))
            left = int(torch.randint(0, width - crop_w + 1, (1,), generator=gen))
            return top, left, crop_h, crop_w
    return 0, 0, height, width


def _draw(step: int, index: int, view: int, height: int, width: int):
    """Same random draws as augment(). View 2 continues the view-0 crop generator."""
    source = 0 if view == 2 else view
    gen = generator(step, index, source)
    top, left, crop_h, crop_w = crop_window(height, width, gen)
    flip = float(torch.rand(1, generator=gen)) < 0.5
    if view != 2:
        gen = generator(step, index, view + 10)

    def unit():
        return float(torch.rand(1, generator=gen))

    color = unit() < 0.8
    if color:
        brightness = 1 + (unit() * 2 - 1) * 0.8
        contrast = 1 + (unit() * 2 - 1) * 0.8
        saturation = 1 + (unit() * 2 - 1) * 0.8
        hue = (unit() * 2 - 1) * 0.2
    else:
        brightness = contrast = saturation = 1.0
        hue = 0.0
    gray = unit() < 0.2
    blur = unit() < 0.5
    sigma = 0.1 + unit() * 1.9 if blur else 1.0
    return top, left, crop_h, crop_w, flip, color, brightness, contrast, saturation, hue, gray, blur, sigma


def augment(frame: torch.Tensor, step: int, index: int, view: int) -> torch.Tensor:
    """frame is CHW uint8. view 2 reuses view 0 so the temporal pair shares a crop."""
    top, left, height, width, flip, color, brightness, contrast, saturation, hue, gray, blur, sigma = _draw(
        step, index, view, frame.shape[1], frame.shape[2]
    )
    image = TF.resized_crop(frame, top, left, height, width, [224, 224], antialias=True)
    if flip:
        image = TF.hflip(image)
    if color:
        image = TF.adjust_brightness(image, brightness)
        image = TF.adjust_contrast(image, contrast)
        image = TF.adjust_saturation(image, saturation)
        image = TF.adjust_hue(image, hue)
    if gray:
        image = TF.rgb_to_grayscale(image, num_output_channels=3)
    if blur:
        image = TF.gaussian_blur(image, kernel_size=9, sigma=sigma)
    return TF.normalize(image.float() / 255, MEAN, STD)


def _blend_batch(image, other, ratio):
    ratio = ratio.to(dtype=torch.float32, device=image.device).view(-1, 1, 1, 1)
    return (ratio * image + (1.0 - ratio) * other).clamp(0, 255).to(torch.uint8)


def _gray_batch(image):
    red, green, blue = image.unbind(dim=1)
    gray = (0.2989 * red + 0.587 * green + 0.114 * blue).to(torch.uint8).unsqueeze(1)
    return gray.expand_as(image).contiguous()


def _hue_batch(image, hue):
    from torchvision.transforms._functional_tensor import _rgb2hsv, convert_image_dtype

    hsv = _rgb2hsv(convert_image_dtype(image, torch.float32))
    channel_h, channel_s, channel_v = hsv.unbind(dim=1)
    channel_h = (channel_h + hue.view(-1, 1, 1)) % 1.0
    index = torch.floor(channel_h * 6.0)
    fraction = channel_h * 6.0 - index
    index = index.to(torch.int32) % 6
    p = (channel_v * (1.0 - channel_s)).clamp(0, 1)
    q = (channel_v * (1.0 - channel_s * fraction)).clamp(0, 1)
    t = (channel_v * (1.0 - channel_s * (1.0 - fraction))).clamp(0, 1)
    mask = index.unsqueeze(1) == torch.arange(6, device=image.device).view(1, 6, 1, 1)
    first = torch.stack((channel_v, q, p, p, t, channel_v), 1)
    second = torch.stack((t, channel_v, channel_v, q, p, p), 1)
    third = torch.stack((p, p, t, channel_v, channel_v, q), 1)
    output = (mask.unsqueeze(1) * torch.stack((first, second, third), 1)).sum(2)
    return convert_image_dtype(output, torch.uint8)


def _blur_batch(image, sigma):
    from torchvision.transforms._functional_tensor import _get_gaussian_kernel1d

    kernels = []
    for value in sigma.tolist():
        line = _get_gaussian_kernel1d(9, float(value), torch.float32, image.device)
        kernels.append(torch.outer(line, line))
    weight = torch.stack(kernels).repeat_interleave(3, 0).unsqueeze(1)
    flat = image.reshape(1, -1, image.shape[-2], image.shape[-1]).float()
    flat = F.pad(flat, (4, 4, 4, 4), mode="reflect")
    output = F.conv2d(flat, weight, groups=image.shape[0] * 3)
    return output.round().clamp(0, 255).to(torch.uint8).reshape_as(image)


def augment_many(frames: torch.Tensor, step: int, view: int) -> torch.Tensor:
    """Batched equivalent of augment(). frames is BCHW uint8 on CUDA."""
    count, _, height, width = frames.shape
    crops = []
    flags = []
    for index in range(count):
        drawn = _draw(step, index, view, height, width)
        image = TF.resized_crop(frames[index], drawn[0], drawn[1], drawn[2], drawn[3], [224, 224], antialias=True)
        if drawn[4]:
            image = TF.hflip(image)
        crops.append(image)
        flags.append(drawn[5:])
    image = torch.stack(crops)
    color = torch.tensor([row[0] for row in flags], device=image.device)
    brightness = torch.tensor([row[1] for row in flags], device=image.device)
    contrast = torch.tensor([row[2] for row in flags], device=image.device)
    saturation = torch.tensor([row[3] for row in flags], device=image.device)
    hue = torch.tensor([row[4] for row in flags], device=image.device)
    gray = torch.tensor([row[5] for row in flags], device=image.device)
    blur = torch.tensor([row[6] for row in flags], device=image.device)
    sigma = torch.tensor([row[7] for row in flags], device=image.device)
    if bool(color.any()):
        picked = color.nonzero(as_tuple=False).flatten()
        changed = image[picked]
        changed = _blend_batch(changed, torch.zeros_like(changed), brightness[picked])
        changed = _blend_batch(changed, _gray_batch(changed).float().mean(dim=(1, 2, 3), keepdim=True), contrast[picked])
        changed = _blend_batch(changed, _gray_batch(changed), saturation[picked])
        changed = _hue_batch(changed, hue[picked])
        image = image.clone()
        image[picked] = changed
    if bool(gray.any()):
        image = torch.where(gray.view(-1, 1, 1, 1), _gray_batch(image), image)
    if bool(blur.any()):
        picked = blur.nonzero(as_tuple=False).flatten()
        image = image.clone()
        image[picked] = _blur_batch(image[picked], sigma[picked])
    mean = torch.tensor(MEAN, device=image.device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=image.device, dtype=torch.float32).view(1, 3, 1, 1)
    return (image.float() / 255 - mean) / std


def nt_xent(first, second) -> torch.Tensor:
    first = F.normalize(first.float(), dim=-1)
    second = F.normalize(second.float(), dim=-1)
    joined = torch.cat((first, second), 0)
    logits = joined @ joined.T / TEMPERATURE
    logits.fill_diagonal_(-1e9)
    labels = torch.arange(len(first), device=joined.device)
    labels = torch.cat((labels + len(first), labels))
    return F.cross_entropy(logits, labels)


def temporal_l2(anchor, nxt, eligible) -> torch.Tensor:
    anchor = F.normalize(anchor.float(), dim=-1)
    nxt = F.normalize(nxt.float(), dim=-1)
    distance = ((anchor - nxt) ** 2).sum(-1)
    keep = eligible.float()
    if float(keep.sum()) == 0:
        return distance.sum() * 0
    return (distance * keep).sum() / keep.sum()
