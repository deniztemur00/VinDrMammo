from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import timm
from timm.layers import freeze_batch_norm_2d
import torch
from torch import Tensor, nn

from src.detection.backbones import (
    MAMMO_CLIP_MEAN,
    MAMMO_CLIP_STD,
    MAMMO_CLIP_TIMM_NAME,
    load_timm_backbone_weights,
)
from src.detection.second_look.model import mammo_clip_full_encoder_weights
from src.detection.sota.config import SotaConfig

CHECKPOINT_FILE = "model.pt"
META_FILE = "sota_stage2.json"
LOGIT_EPS = 1e-6


class DualContextStage2(nn.Module):
    def __init__(
        self,
        num_classes: int = 4,
        weights_path: Optional[Path] = None,
        drop_path_rate: float = 0.2,
        dropout: float = 0.3,
        fusion_dim: int = 512,
        grad_checkpointing: bool = True,
        freeze_bn: bool = True,
    ) -> None:
        super().__init__()
        if grad_checkpointing and not freeze_bn:
            raise ValueError("grad_checkpointing=True with trainable BN double-updates BN stats; set freeze_bn=True")
        self.num_classes = num_classes
        self.drop_path_rate = drop_path_rate
        self.dropout_rate = dropout
        self.fusion_dim = fusion_dim
        self.grad_checkpointing = grad_checkpointing
        self.freeze_bn = freeze_bn

        self.encoder = timm.create_model(
            MAMMO_CLIP_TIMM_NAME, pretrained=False, num_classes=0, drop_path_rate=drop_path_rate
        )
        if weights_path is not None:
            missing = load_timm_backbone_weights(self.encoder, weights_path)
            if missing:
                raise RuntimeError(f"Missing Mammo-CLIP weights for {len(missing)} tensors, e.g. {missing[:3]}")
        if freeze_bn:
            # timm's freeze_batch_norm_2d preserves SiLU inside BatchNormAct2d
            freeze_batch_norm_2d(self.encoder)
        self.encoder.set_grad_checkpointing(grad_checkpointing)

        dim = self.encoder.num_features
        self.fusion = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head_obj = nn.Linear(fusion_dim, 1)
        self.head_cls = nn.Linear(fusion_dim, num_classes)
        nn.init.normal_(self.head_obj.weight, std=0.01)
        nn.init.constant_(self.head_obj.bias, -1.5)
        nn.init.normal_(self.head_cls.weight, std=0.01)
        nn.init.zeros_(self.head_cls.bias)

    @classmethod
    def from_config(cls, cfg: SotaConfig, pretrained: bool = True) -> "DualContextStage2":
        weights = mammo_clip_full_encoder_weights(Path(cfg.pretrained_dir)) if pretrained else None
        return cls(
            num_classes=len(cfg.class_names),
            weights_path=weights,
            drop_path_rate=cfg.drop_path_rate,
            dropout=cfg.dropout,
            fusion_dim=cfg.fusion_dim,
            grad_checkpointing=cfg.grad_checkpointing,
            freeze_bn=cfg.freeze_backbone_bn,
        )

    def save_pretrained(self, directory: Path, cfg: Optional[SotaConfig] = None) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory / CHECKPOINT_FILE)
        meta = {
            "num_classes": self.num_classes,
            "drop_path_rate": self.drop_path_rate,
            "dropout": self.dropout_rate,
            "fusion_dim": self.fusion_dim,
            "grad_checkpointing": self.grad_checkpointing,
            "freeze_bn": self.freeze_bn,
            "config": asdict(cfg) if cfg is not None else None,
        }
        (directory / META_FILE).write_text(json.dumps(meta, indent=2))

    @classmethod
    def from_pretrained(cls, directory: Path, state_dict_file: Optional[Path] = None) -> "DualContextStage2":
        directory = Path(directory)
        meta_path = directory / META_FILE
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            model = cls(
                num_classes=meta["num_classes"],
                weights_path=None,
                drop_path_rate=meta.get("drop_path_rate", 0.2),
                dropout=meta.get("dropout", 0.3),
                fusion_dim=meta.get("fusion_dim", 512),
                grad_checkpointing=meta.get("grad_checkpointing", False),
                freeze_bn=meta.get("freeze_bn", True),
            )
            ckpt = state_dict_file or (directory / CHECKPOINT_FILE)
        else:
            model = cls(weights_path=None, grad_checkpointing=False, freeze_bn=True)
            ckpt = state_dict_file or directory
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        return model

    def encode_crops(self, crops: Tensor) -> Tensor:
        pixels = ((crops - MAMMO_CLIP_MEAN) / MAMMO_CLIP_STD).expand(-1, 3, -1, -1)
        return self.encoder(pixels)

    def forward(self, tight: Tensor, wide: Tensor) -> tuple[Tensor, Tensor]:
        n = tight.shape[0]
        feats = self.encode_crops(torch.cat([tight, wide], dim=0))
        h = self.fusion(torch.cat([feats[:n], feats[n:]], dim=1))
        return self.head_obj(h).squeeze(1), self.head_cls(h)


def build_stage2_optimizer(
    model: DualContextStage2, lr: float, backbone_lr_mult: float, weight_decay: float
) -> torch.optim.AdamW:
    groups = []
    for is_body, mult in ((True, backbone_lr_mult), (False, 1.0)):
        decay, no_decay = [], []
        for name, param in model.named_parameters():
            if not param.requires_grad or (name.startswith("encoder.") != is_body):
                continue
            (no_decay if param.ndim <= 1 or name.endswith(".bias") else decay).append(param)
        if decay:
            groups.append({"params": decay, "lr": lr * mult, "weight_decay": weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "lr": lr * mult, "weight_decay": 0.0})

    summary = [(round(g["lr"], 8), g["weight_decay"], sum(p.numel() for p in g["params"])) for g in groups]
    frozen_bn = sum(1 for m in model.modules() if "FrozenBatchNorm" in type(m).__name__)
    train_bn = sum(1 for m in model.modules() if isinstance(m, nn.BatchNorm2d) and m.weight is not None and m.weight.requires_grad)
    drop_paths = [m.drop_prob for m in model.modules() if hasattr(m, "drop_prob")]
    max_dp = max(drop_paths) if drop_paths else 0.0
    print(
        f"PRE-FLIGHT AUDIT: AdamW groups={summary} | FrozenBN={frozen_bn} TrainBN={train_bn} "
        f"| DropPath={len(drop_paths)} max={max_dp:.3f} | input=grayscale_3x_canonical",
        flush=True,
    )
    if model.grad_checkpointing and train_bn > 0:
        raise RuntimeError(f"Expected 0 trainable BNs with grad_checkpointing=True, got {train_bn}")
    return torch.optim.AdamW(groups, lr=lr)


def fuse_predictions(
    s1_logits: Tensor,
    s2_obj: Tensor,
    s2_cls_logits: Tensor,
    stage1_weight: float = 0.5,
    cls_mode: str = "logit",
    cls_logit_weight: float = 0.5,
) -> tuple[Tensor, Tensor]:
    s1_max_logit = s1_logits.max(dim=1).values
    agnostic_prob = torch.sigmoid(stage1_weight * s1_max_logit + (1.0 - stage1_weight) * s2_obj)
    if cls_mode == "logit":
        s2_joint = s2_obj[:, None] + cls_logit_weight * s2_cls_logits
        per_class_prob = torch.sigmoid(stage1_weight * s1_logits + (1.0 - stage1_weight) * s2_joint)
    elif cls_mode == "blend":
        s1_probs = torch.sigmoid(s1_logits)
        s1_cond = s1_probs / s1_probs.max(dim=1, keepdim=True).values.clamp(min=LOGIT_EPS)
        per_class_prob = agnostic_prob[:, None] * (0.5 * s1_cond + 0.5 * torch.sigmoid(s2_cls_logits))
    elif cls_mode == "s2only":
        per_class_prob = agnostic_prob[:, None] * torch.sigmoid(s2_cls_logits)
    else:
        raise ValueError(f"Unknown cls_mode: {cls_mode}")
    return agnostic_prob, per_class_prob
