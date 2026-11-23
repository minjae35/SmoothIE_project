"""Frozen pretrained encoders.

Both models stay in eval mode. The vector used everywhere is the final
backbone CLS, before a classifier or projector. Pixel normalization follows
the checkpoint. The caller already resized the image to 224.
"""

from __future__ import annotations

import torch
from torchvision.models import ViT_B_16_Weights, vit_b_16

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ENCODER_NAMES = ("dinov2_vitb14", "supervised_vitb16")


def normalization_for(name: str) -> dict[str, tuple[float, float, float]]:
    if name == "dinov2_vitb14":
        # DINOv2's published preprocessing uses these constants. The resize and
        # center crop in that recipe are not applied: ABO and CORe50 already
        # supply a 224 input.
        return {"mean": IMAGENET_MEAN, "std": IMAGENET_STD}
    if name == "supervised_vitb16":
        weights = ViT_B_16_Weights.IMAGENET1K_V1
        transform = weights.transforms()
        return {"mean": tuple(transform.mean), "std": tuple(transform.std)}
    raise KeyError(name)


class FrozenEncoder:
    def __init__(self, name: str, device: str):
        if name not in ENCODER_NAMES:
            raise KeyError(name)
        self.name = name
        self.device = torch.device(device)
        stats = normalization_for(name)
        mean = torch.tensor(stats["mean"], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(stats["std"], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.mean = mean
        self.std = std
        self.model = self._load(name).to(self.device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def _load(self, name: str) -> torch.nn.Module:
        if name == "dinov2_vitb14":
            model = torch.hub.load(
                "/root/.cache/torch/hub/facebookresearch_dinov2_main",
                "dinov2_vitb14",
                source="local",
                pretrained=True,
            )
            return model
        weights = ViT_B_16_Weights.IMAGENET1K_V1
        model = vit_b_16(weights=weights)
        model.heads = torch.nn.Identity()
        return model

    @torch.inference_mode()
    def encode(self, images: torch.Tensor, batch_size: int = 64) -> torch.Tensor:
        """images: uint8 or float NCHW in [0, 1] or [0, 255]. Returns float32 CLS."""
        if images.ndim != 4 or images.shape[1:] != (3, 224, 224):
            raise ValueError(f"expected NCHW 224 RGB, got {tuple(images.shape)}")
        outputs = []
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size].to(self.device, non_blocking=True)
            if batch.dtype == torch.uint8:
                batch = batch.float().div_(255.0)
            else:
                batch = batch.float()
                if float(batch.max()) > 1.5:
                    batch = batch.div_(255.0)
            batch = (batch - self.mean) / self.std
            if self.name == "dinov2_vitb14":
                cls = self.model(batch)
            else:
                cls = self._supervised_cls(batch)
            outputs.append(cls.float().cpu())
        return torch.cat(outputs, dim=0)

    def _supervised_cls(self, batch: torch.Tensor) -> torch.Tensor:
        tokens = self.model._process_input(batch)
        class_token = self.model.class_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat([class_token, tokens], dim=1)
        encoded = self.model.encoder(tokens)
        return encoded[:, 0]
