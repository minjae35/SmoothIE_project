"""DINOv2 ViT-B/14 with the last two blocks and a two-layer projector.

Patch embedding, token embeddings, and the first ten blocks stay frozen.
Blocks 11 and 12, the final LayerNorm, and the projector take gradients.
The loss sees the projector. Evaluation discards it and uses the CLS.
"""

from __future__ import annotations

import torch
from torch import nn

from smoothie.models.frozen import normalization_for

FROZEN_BLOCKS = 10
PROJECTOR_DIM = 2048


def load_dinov2_vitb14() -> nn.Module:
    model = torch.hub.load(
        "/root/.cache/torch/hub/facebookresearch_dinov2_main",
        "dinov2_vitb14",
        source="local",
        pretrained=True,
    )
    if getattr(model, "num_register_tokens", 0):
        raise RuntimeError("SmoothIE uses DINOv2 ViT-B/14 without register tokens")
    if len(model.blocks) != 12:
        raise RuntimeError(f"expected 12 blocks, found {len(model.blocks)}")
    return model


class SmoothIE(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = load_dinov2_vitb14()
        self.projector = nn.Sequential(
            nn.Linear(768, PROJECTOR_DIM),
            nn.ReLU(inplace=True),
            nn.Linear(PROJECTOR_DIM, PROJECTOR_DIM),
        )
        self.freeze_pretrained()

    def freeze_pretrained(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        for block in self.backbone.blocks[FROZEN_BLOCKS:]:
            for parameter in block.parameters():
                parameter.requires_grad_(True)
        for parameter in self.backbone.norm.parameters():
            parameter.requires_grad_(True)
        for parameter in self.projector.parameters():
            parameter.requires_grad_(True)

    def trainable_parameter_groups(self, encoder_lr: float, projector_lr: float, weight_decay: float) -> list[dict]:
        encoder = [parameter for block in self.backbone.blocks[FROZEN_BLOCKS:] for parameter in block.parameters()]
        encoder.extend(self.backbone.norm.parameters())
        return [
            {"params": encoder, "lr": encoder_lr, "weight_decay": weight_decay},
            {"params": list(self.projector.parameters()), "lr": projector_lr, "weight_decay": weight_decay},
        ]

    def encode_cls(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone.prepare_tokens_with_masks(images)
        with torch.no_grad():
            for block in self.backbone.blocks[:FROZEN_BLOCKS]:
                tokens = block(tokens)
        tokens = tokens.detach()
        for block in self.backbone.blocks[FROZEN_BLOCKS:]:
            tokens = block(tokens)
        tokens = self.backbone.norm(tokens)
        return tokens[:, 0]

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cls = self.encode_cls(images)
        return cls, self.projector(cls)

    @torch.inference_mode()
    def embed(self, images: torch.Tensor) -> torch.Tensor:
        was_training = self.training
        self.eval()
        cls = self.encode_cls(images)
        if was_training:
            self.train()
        return cls


def normalize_uint8(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    stats = normalization_for("dinov2_vitb14")
    mean = torch.tensor(stats["mean"], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(stats["std"], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    return images.to(device).float().div(255.0).sub(mean).div(std)
