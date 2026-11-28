"""Vision Transformer implemented from scratch (no timm).

All hyperparameters live in ViTConfig so experiments only touch the dataclass.
Sized by default for small-data overfit tests — scale dim/depth up later.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class ViTConfig:
    # 128 verified to memorize (98% train acc on 400 views); the same model at
    # 384 (577 tokens) stalls at ~40% — from-scratch ViT optimization breaks
    # down at high token counts without warmup/pretraining (see claude_logs.txt
    # 2026-07-17). Raise resolution only together with warmup or a bigger patch.
    img_size: int = 128
    patch_size: int = 16
    in_chans: int = 3
    num_classes: int = 5
    dim: int = 256
    depth: int = 6
    num_heads: int = 4
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    attn_dropout: float = 0.0
    pos_dropout: float = 0.0

    @property
    def num_patches(self) -> int:
        return (self.img_size // self.patch_size) ** 2


class PatchEmbed(nn.Module):
    """Split image into patches and linearly project: Conv2d with stride=patch."""

    def __init__(self, cfg: ViTConfig):
        super().__init__()
        assert cfg.img_size % cfg.patch_size == 0, "img_size must divide by patch_size"
        self.proj = nn.Conv2d(
            cfg.in_chans, cfg.dim, kernel_size=cfg.patch_size, stride=cfg.patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)  # [B, dim, H/P, W/P]
        return x.flatten(2).transpose(1, 2)  # [B, N, dim]


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, cfg: ViTConfig):
        super().__init__()
        assert cfg.dim % cfg.num_heads == 0, "dim must divide by num_heads"
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.dim // cfg.num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(cfg.dim, cfg.dim * 3)
        self.proj = nn.Linear(cfg.dim, cfg.dim)
        self.attn_drop = nn.Dropout(cfg.attn_dropout)
        self.proj_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)  # [3, B, heads, N, head_dim]
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj_drop(self.proj(out))


class MLP(nn.Module):
    def __init__(self, cfg: ViTConfig):
        super().__init__()
        hidden = int(cfg.dim * cfg.mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(cfg.dim, hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(hidden, cfg.dim),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """Pre-norm transformer encoder block."""

    def __init__(self, cfg: ViTConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.dim)
        self.attn = MultiHeadSelfAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.dim)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ViT(nn.Module):
    def __init__(self, cfg: ViTConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = PatchEmbed(cfg)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, cfg.num_patches + 1, cfg.dim))
        self.pos_drop = nn.Dropout(cfg.pos_dropout)
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.depth)])
        self.norm = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.num_classes)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            fan_in = m.in_channels * m.kernel_size[0] * m.kernel_size[1]
            nn.init.trunc_normal_(m.weight, std=math.sqrt(1.0 / fan_in))
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.pos_drop(x + self.pos_embed)
        x = self.blocks(x)
        return self.norm(x)[:, 0]  # CLS token

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


@dataclass
class MultiViewViTConfig:
    """Per-breast multi-view ViT built on a PRETRAINED timm backbone.

    The from-scratch ViT above hits a token-count optimization wall past ~128px
    (claude_logs.txt); at 768/1024 it will not train. A pretrained backbone plus
    a large patch (to cap token count) is the way to bring resolution up. timm
    resizes the pretrained pos-embed to the requested img_size automatically.
    """
    model_name: str = "vit_base_patch16_384.augreg_in21k_ft_in1k"
    pretrained: bool = True
    in_chans: int = 3
    num_birads_classes: int = 5
    num_views: int = 2
    image_size: int = 768
    drop_rate: float = 0.0
    drop_path_rate: float = 0.1
    fusion_depth: int = 4
    fusion_heads: int = 8


class MultiViewViT(nn.Module):
    """Shared pretrained ViT per view -> transformer view-fusion -> BI-RADS head.

    Mirrors convnext.MultiViewConvNeXt so the two backbones are drop-in swappable
    in the trainer. View fusion and head are identical.
    """

    def __init__(self, cfg: "MultiViewViTConfig"):
        super().__init__()
        import timm

        self.cfg = cfg
        self.num_views = cfg.num_views

        self.backbone = timm.create_model(
            cfg.model_name,
            pretrained=cfg.pretrained,
            in_chans=cfg.in_chans,
            num_classes=0,
            img_size=cfg.image_size,
            drop_rate=cfg.drop_rate,
            drop_path_rate=cfg.drop_path_rate,
        )
        self.num_features = self.backbone.num_features

        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.num_features))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_views + 1, self.num_features)
        )
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.num_features,
            nhead=cfg.fusion_heads,
            dim_feedforward=self.num_features * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=cfg.fusion_depth
        )
        self.birads_head = nn.Sequential(
            nn.Linear(self.num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, cfg.num_birads_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, V, C, H, W]
        B, V, C, H, W = x.shape
        feats = self.backbone(x.reshape(B * V, C, H, W))  # timm head -> [B*V, D]
        feats = feats.view(B, V, self.num_features)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        fused = torch.cat((cls_tokens, feats), dim=1) + self.pos_embed
        patient_embedding = self.transformer_encoder(fused)[:, 0]
        return self.birads_head(patient_embedding)


if __name__ == "__main__":
    cfg = ViTConfig()
    model = ViT(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"ViT config: {cfg}")
    print(f"Params: {n_params / 1e6:.2f}M")
    x = torch.randn(2, cfg.in_chans, cfg.img_size, cfg.img_size)
    print(f"Output shape: {model(x).shape}")
