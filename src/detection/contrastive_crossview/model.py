import math
from pathlib import Path

import timm
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.detection.backbones import MAMMO_CLIP_MEAN, MAMMO_CLIP_STD, MAMMO_CLIP_TIMM_NAME, load_timm_backbone_weights
from src.detection.contrastive_crossview.config import ContrastiveConfig
from src.detection.second_look.model import mammo_clip_full_encoder_weights

VIEW_NAMES = ("CC", "MLO")


def projection_head(in_features: int, cfg: ContrastiveConfig) -> nn.Sequential:
    head = nn.Sequential(
        nn.Linear(in_features, cfg.head_hidden), nn.GELU(), nn.Dropout(cfg.head_dropout), nn.Linear(cfg.head_hidden, cfg.embed_dim))
    nn.init.normal_(head[-1].weight, std=0.02)
    nn.init.zeros_(head[-1].bias)
    return head


class CrossViewEncoder(nn.Module):
    def __init__(self, cfg: ContrastiveConfig, pretrained: bool) -> None:
        super().__init__()
        self.backbone = timm.create_model(MAMMO_CLIP_TIMM_NAME, pretrained=False, num_classes=0)
        if pretrained:
            missing = load_timm_backbone_weights(self.backbone, mammo_clip_full_encoder_weights(Path(cfg.pretrained_dir)))
            if missing:
                raise RuntimeError(f"Mammo-CLIP weights missing for {len(missing)} tensors, e.g. {missing[:3]}")
        self.backbone.set_grad_checkpointing(cfg.grad_checkpointing)
        self._freeze_early_stages(cfg.trainable_stages)
        self.heads = nn.ModuleDict({name: projection_head(self.backbone.num_features, cfg) for name in VIEW_NAMES})
        self.log_scale = nn.Parameter(torch.tensor(math.log(cfg.init_logit_scale)))
        self.bias = nn.Parameter(torch.tensor(cfg.init_logit_bias))

    def _freeze_early_stages(self, trainable_stages: int) -> None:
        self.backbone.requires_grad_(False)
        blocks = self.backbone.blocks
        for module in [*blocks[len(blocks) - trainable_stages:], self.backbone.conv_head, self.backbone.bn2]:
            module.requires_grad_(True)

    def train(self, mode: bool = True) -> "CrossViewEncoder":
        super().train(mode)
        for module in self.backbone.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def features(self, crops: Tensor) -> Tensor:
        pixels = ((crops.float() / 255.0 - MAMMO_CLIP_MEAN) / MAMMO_CLIP_STD).expand(-1, 3, -1, -1)
        return self.backbone(pixels)

    def embed(self, crops: Tensor, views: Tensor) -> Tensor:
        features = self.features(crops).float()
        projected = torch.zeros(len(features), self.heads["CC"][-1].out_features, device=features.device)
        for index, name in enumerate(VIEW_NAMES):
            chosen = views == index
            if chosen.any():
                projected[chosen] = self.heads[name](features[chosen]).float()
        return F.normalize(projected, dim=1)

    def pair_logits(self, cc: Tensor, mlo: Tensor) -> Tensor:
        return cc @ mlo.T * self.log_scale.exp() + self.bias
