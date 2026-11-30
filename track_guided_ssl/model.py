"""DINO ViT-S/16 with the official block math, plus the Q/K used to build masks.

Returning Q, K, and attention uses the same matmul as the residual stream.
It does not run a second, modified pass.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

def drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
    return x.div(keep) * mask.floor_()


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Attention(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor):
        batch, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, channels // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv[0], qkv[1], qkv[2]
        attn = (query @ key.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ value).transpose(1, 2).reshape(batch, tokens, channels)
        return self.proj(out), attn, query, key


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, drop_prob: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.drop_path = DropPath(drop_prob) if drop_prob > 0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * 4))

    def forward(self, x: torch.Tensor, tracks: bool = False):
        residual, attn, query, key = self.attn(self.norm1(x))
        x = x + self.drop_path(residual)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        if tracks:
            return x, attn, query, key
        return x


class PatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 16, dim: int = 384):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class VisionTransformer(nn.Module):
    def __init__(self, drop_path_rate: float = 0.0):
        super().__init__()
        dim, depth, heads = 384, 12, 6
        self.embed_dim = dim
        self.patch_embed = PatchEmbed(16, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 197, dim))
        rates = [value.item() for value in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList(Block(dim, heads, rate) for rate in rates)
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def interpolate_pos_encoding(self, tokens: torch.Tensor, width: int, height: int) -> torch.Tensor:
        patches = tokens.shape[1] - 1
        stored = self.pos_embed.shape[1] - 1
        if patches == stored and width == height:
            return self.pos_embed
        class_pos = self.pos_embed[:, :1]
        patch_pos = self.pos_embed[:, 1:]
        dim = tokens.shape[-1]
        grid = int(math.sqrt(stored))
        # Official DINO adds 0.1 so bicubic interpolation does not land on an off-by-one size.
        target_w = width / self.patch_embed.patch_size + 0.1
        target_h = height / self.patch_embed.patch_size + 0.1
        patch_pos = patch_pos.reshape(1, grid, grid, dim).permute(0, 3, 1, 2)
        patch_pos = nn.functional.interpolate(
            patch_pos,
            scale_factor=(target_w / grid, target_h / grid),
            mode="bicubic",
        )
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, -1, dim)
        return torch.cat((class_pos, patch_pos), dim=1)

    def prepare_tokens(self, images: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = images.shape
        tokens = self.patch_embed(images)
        cls = self.cls_token.expand(batch, -1, -1)
        tokens = torch.cat((cls, tokens), dim=1)
        return tokens + self.interpolate_pos_encoding(tokens, width, height)

    def forward(self, images: torch.Tensor, tracks: bool = False):
        tokens = self.prepare_tokens(images)
        attn = query = key = None
        for index, block in enumerate(self.blocks):
            if tracks and index == len(self.blocks) - 1:
                tokens, attn, query, key = block(tokens, tracks=True)
            else:
                tokens = block(tokens)
        tokens = self.norm(tokens)
        if tracks:
            return tokens[:, 0], tokens[:, 1:], attn, query, key
        return tokens[:, 0]


class DINOHead(nn.Module):
    def __init__(self, out_dim: int = 65536):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(384, 2048),
            nn.GELU(),
            nn.Linear(2048, 2048),
            nn.GELU(),
            nn.Linear(2048, 256),
        )
        last = nn.Linear(256, out_dim, bias=False)
        self.last_layer = nn.utils.weight_norm(last)
        self.last_layer.weight_g.data.fill_(1.0)
        self.last_layer.weight_g.requires_grad = False

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = nn.functional.normalize(self.mlp(features), dim=-1, p=2)
        return self.last_layer(hidden)


class DINO(nn.Module):
    def __init__(self, drop_path_rate: float = 0.0):
        super().__init__()
        self.backbone = VisionTransformer(drop_path_rate)
        self.head = DINOHead()

    def forward(self, images: torch.Tensor, tracks: bool = False):
        if tracks:
            cls, patches, attn, query, key = self.backbone(images, tracks=True)
            return self.head(cls), cls, patches, attn, query, key
        cls = self.backbone(images)
        return self.head(cls), cls


def load_official_teacher(model: DINO, path: str) -> None:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    teacher = checkpoint["teacher"]
    backbone = {key[len("backbone.") :]: value for key, value in teacher.items() if key.startswith("backbone.")}
    head = {key[len("head.") :]: value for key, value in teacher.items() if key.startswith("head.")}
    model.backbone.load_state_dict(backbone, strict=True)
    model.head.load_state_dict(head, strict=True)
    model.head.last_layer.weight_g.requires_grad = False


def build_pair(path: str, drop_path_rate: float = 0.1) -> tuple[DINO, DINO]:
    """Copy the official teacher into both the student and the EMA teacher."""
    student = DINO(drop_path_rate)
    teacher = DINO(0.0)
    load_official_teacher(student, path)
    teacher.load_state_dict(student.state_dict())
    teacher.head.last_layer.weight_g.requires_grad = False
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    return student, teacher


def set_drop_path(model: DINO, rate: float) -> None:
    for block in model.backbone.blocks:
        if isinstance(block.drop_path, DropPath):
            block.drop_path.drop_prob = rate


def adamw_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    decay, plain = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim == 1 or name.endswith(".bias"):
            plain.append(parameter)
        else:
            decay.append(parameter)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": plain, "weight_decay": 0.0},
    ]
