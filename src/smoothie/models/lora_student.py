"""DINOv2 ViT-B/14 with Q/V LoRA on the last two blocks.

The original backbone, including those blocks and the final LayerNorm, stays
frozen. LoRA B is zero, so the student CLS matches frozen DINOv2 at init.
The backbone stays in eval mode: drop path would change the CLS before any
update. Only the 768-d CLS is returned.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from smoothie.models.smoothie import FROZEN_BLOCKS, load_dinov2_vitb14

LORA_RANK = 8
LORA_ALPHA = 8.0


class QVLoRALinear(nn.Module):
    """Frozen fused QKV projection plus LoRA on Q and V only."""

    def __init__(self, qkv: nn.Linear, rank: int = LORA_RANK, alpha: float = LORA_ALPHA):
        super().__init__()
        if qkv.in_features != qkv.out_features // 3:
            raise RuntimeError("expected a fused QKV projection")
        self.qkv = qkv
        self.qkv.weight.requires_grad_(False)
        if self.qkv.bias is not None:
            self.qkv.bias.requires_grad_(False)
        dim = qkv.in_features
        self.scale = float(alpha) / float(rank)
        self.q_A = nn.Linear(dim, rank, bias=False)
        self.q_B = nn.Linear(rank, dim, bias=False)
        self.v_A = nn.Linear(dim, rank, bias=False)
        self.v_B = nn.Linear(rank, dim, bias=False)
        nn.init.kaiming_uniform_(self.q_A.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.v_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.q_B.weight)
        nn.init.zeros_(self.v_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.qkv(x)
        dim = x.shape[-1]
        q_delta = self.q_B(self.q_A(x)) * self.scale
        v_delta = self.v_B(self.v_A(x)) * self.scale
        return torch.cat((out[..., :dim] + q_delta, out[..., dim : 2 * dim], out[..., 2 * dim :] + v_delta), dim=-1)


class LoRAStudent(nn.Module):
    def __init__(self, rank: int = LORA_RANK, alpha: float = LORA_ALPHA, adapted_blocks: int = 2):
        super().__init__()
        self.backbone = load_dinov2_vitb14()
        self.rank = rank
        self.alpha = alpha
        if adapted_blocks < 1 or adapted_blocks > len(self.backbone.blocks):
            raise ValueError("adapted_blocks must cover at least the last block")
        # The default keeps the existing last-two-block student. A caller can
        # ask for the last block alone without changing that default.
        self.adapted_blocks = int(adapted_blocks)
        self.frozen_until = len(self.backbone.blocks) - self.adapted_blocks
        adapted = []
        for block in self.backbone.blocks[self.frozen_until :]:
            block.attn.qkv = QVLoRALinear(block.attn.qkv, rank=rank, alpha=alpha)
            adapted.append(block.attn.qkv)
        self.adapted = nn.ModuleList(adapted)
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        for module in self.adapted:
            for name, parameter in module.named_parameters():
                parameter.requires_grad_(name.split(".")[0] in {"q_A", "q_B", "v_A", "v_B"})
        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def encode_cls(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone.prepare_tokens_with_masks(images)
        with torch.no_grad():
            for block in self.backbone.blocks[: self.frozen_until]:
                tokens = block(tokens)
        tokens = tokens.detach()
        for block in self.backbone.blocks[self.frozen_until :]:
            tokens = block(tokens)
        tokens = self.backbone.norm(tokens)
        return tokens[:, 0]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.encode_cls(images)

    def lora_state(self) -> dict[str, torch.Tensor]:
        return {name: parameter.detach().cpu() for name, parameter in self.adapted.named_parameters() if parameter.requires_grad}

    def load_lora_state(self, state: dict[str, torch.Tensor]) -> None:
        own = dict(self.adapted.named_parameters())
        missing = [name for name in own if own[name].requires_grad and name not in state]
        if missing:
            raise RuntimeError(f"missing LoRA weights: {missing}")
        for name, value in state.items():
            own[name].data.copy_(value.to(own[name].device, dtype=own[name].dtype))
