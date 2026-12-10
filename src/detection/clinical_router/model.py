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
from src.detection.clinical_router.config import ClinicalRouterConfig, DENSITY_NAMES, FINDING_BIRADS_THRESHOLDS
from src.detection.second_look.model import mammo_clip_full_encoder_weights

CHECKPOINT_FILE = "model.pt"
META_FILE = "clinical_router_mt.json"


class DualContextClinicalMT(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        weights_path: Optional[Path] = None,
        drop_path_rate: float = 0.2,
        dropout: float = 0.3,
        fusion_dim: int = 512,
        grad_checkpointing: bool = True,
        freeze_bn: bool = True,
    ) -> None:
        super().__init__()
        if grad_checkpointing and not freeze_bn:
            raise ValueError("grad_checkpointing=True requires freeze_bn=True to avoid double BN updates")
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
            freeze_batch_norm_2d(self.encoder)
        self.encoder.set_grad_checkpointing(grad_checkpointing)

        dim = self.encoder.num_features
        self.roi_fusion = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.global_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ROI-level heads
        self.head_obj = nn.Linear(fusion_dim, 1)
        self.head_cls = nn.Linear(fusion_dim, num_classes)
        self.head_b45 = nn.Linear(fusion_dim, 1)
        self.head_fbirads = nn.Linear(fusion_dim, len(FINDING_BIRADS_THRESHOLDS))
        self.head_pathology = nn.Linear(fusion_dim, 1)

        # Image-level clinical context & QC heads
        self.head_density = nn.Linear(fusion_dim, len(DENSITY_NAMES))
        self.head_pos_qc = nn.Linear(fusion_dim, 1)

        for head, bias in (
            (self.head_obj, -1.5),
            (self.head_b45, -2.0),
            (self.head_pathology, 0.0),
            (self.head_pos_qc, -1.0),
        ):
            nn.init.normal_(head.weight, std=0.01)
            nn.init.constant_(head.bias, bias)
        for head in (self.head_cls, self.head_fbirads, self.head_density):
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

    @classmethod
    def from_config(cls, cfg: ClinicalRouterConfig, pretrained: bool = True) -> "DualContextClinicalMT":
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

    def save_pretrained(self, directory: Path, cfg: Optional[ClinicalRouterConfig] = None) -> None:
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
    def from_pretrained(cls, directory: Path) -> "DualContextClinicalMT":
        directory = Path(directory)
        meta = json.loads((directory / META_FILE).read_text())
        model = cls(
            num_classes=meta["num_classes"],
            weights_path=None,
            drop_path_rate=meta.get("drop_path_rate", 0.2),
            dropout=meta.get("dropout", 0.3),
            fusion_dim=meta.get("fusion_dim", 512),
            grad_checkpointing=False,
            freeze_bn=meta.get("freeze_bn", True),
        )
        model.load_state_dict(torch.load(directory / CHECKPOINT_FILE, map_location="cpu", weights_only=True))
        return model

    def encode_crops(self, crops: Tensor) -> Tensor:
        pixels = ((crops - MAMMO_CLIP_MEAN) / MAMMO_CLIP_STD).expand(-1, 3, -1, -1)
        return self.encoder(pixels)

    def forward(self, tight: Tensor, wide: Tensor, global_img: Optional[Tensor] = None) -> dict[str, Tensor]:
        n_roi = tight.shape[0]
        if global_img is not None:
            all_in = torch.cat([tight, wide, global_img], dim=0)
            feats = self.encode_crops(all_in)
            f_tight = feats[:n_roi]
            f_wide = feats[n_roi : 2 * n_roi]
            f_glob = feats[2 * n_roi :]
        else:
            feats = self.encode_crops(torch.cat([tight, wide], dim=0))
            f_tight, f_wide, f_glob = feats[:n_roi], feats[n_roi:], None

        h_roi = self.roi_fusion(torch.cat([f_tight, f_wide], dim=1))
        out = {
            "obj": self.head_obj(h_roi).squeeze(1),
            "cls": self.head_cls(h_roi),
            "b45": self.head_b45(h_roi).squeeze(1),
            "fbirads": self.head_fbirads(h_roi),
            "pathology": self.head_pathology(h_roi).squeeze(1),
            "roi_embed": h_roi,
        }
        if f_glob is not None:
            h_g = self.global_proj(f_glob)
            out["density"] = self.head_density(h_g)
            out["pos_qc"] = self.head_pos_qc(h_g).squeeze(1)
            out["global_embed"] = h_g
        return out


def build_mt_optimizer(
    model: DualContextClinicalMT, lr: float, backbone_lr_mult: float, weight_decay: float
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
        f"PRE-FLIGHT AUDIT: DualContextClinicalMT | AdamW groups={summary} | "
        f"FrozenBN={frozen_bn} TrainBN={train_bn} | DropPath={len(drop_paths)} max={max_dp:.3f} | "
        f"input=grayscale_3x_canonical | scanner_input=NONE",
        flush=True,
    )
    if model.grad_checkpointing and train_bn > 0:
        raise RuntimeError(f"Expected 0 trainable BNs with grad_checkpointing=True, got {train_bn}")
    return torch.optim.AdamW(groups, lr=lr)
