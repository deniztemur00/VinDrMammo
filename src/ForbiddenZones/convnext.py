"""BI-RADS-only 4-view ConvNeXt classifier.

Distilled from classifiers_gem.MultiViewClassifier: shared timm ConvNeXt
backbone -> per-view pooled features -> transformer view-fusion (CLS token)
-> single BI-RADS head. Density/findings heads dropped for the bottom-up
BI-RADS phase. All hyperparameters live in ConvNeXtConfig.
"""

from dataclasses import dataclass

import timm
import torch
import torch.nn as nn


@dataclass
class ConvNeXtConfig:
    model_name: str = "convnextv2_nano.fcmae_ft_in1k"  # ~15M backbone; the
    # nano variant that passed the earlier overfit tests. convnext_tiny (28M) at
    # 768px underfit ~8k breasts with lr 1e-4 (session 5) — too much capacity.
    pretrained: bool = True
    in_chans: int = 3
    num_birads_classes: int = 5
    num_views: int = 2  # per-breast: CC + MLO
    image_size: int = 768
    drop_rate: float = 0.0
    drop_path_rate: float = 0.1
    # Only 2 view-tokens (CC+MLO) to fuse — 2 layers/4 heads is ample; the
    # previous 4/8 added ~13M for no reason (session 5).
    fusion_depth: int = 2
    fusion_heads: int = 4
    fusion_mode: str = "mean"  # "mean" | "transformer". mean = the PROVEN path:
    # feat_norm + mean-pool overfits 20 imgs to acc 1.0 (net_doctor session 6).
    # transformer CLS-readout collapses to ln(n) — degenerate, fix before use.


def _pooled_features(backbone: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Pool a timm backbone into a per-sample vector via its own head norm.

    forward_head(pre_logits=True) applies ConvNeXt's pool->LayerNorm2d->flatten;
    a bare spatial mean skips that norm and collapses features to near-input-
    invariant vectors (root cause of an earlier single-class collapse, see
    claude_logs.txt).
    """
    if hasattr(backbone, "forward_head"):
        return backbone.forward_head(backbone.forward_features(x), pre_logits=True)
    feats = backbone.forward_features(x)
    if feats.dim() == 4:
        return feats.mean(dim=(2, 3))
    if feats.dim() == 3:
        return feats[:, 0]
    return feats


class BIRADSHead(nn.Module):
    def __init__(self, in_features: int, out_classes: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, out_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class MultiViewConvNeXt(nn.Module):
    def __init__(self, cfg: ConvNeXtConfig):
        super().__init__()
        self.cfg = cfg
        self.num_views = cfg.num_views

        self.backbone = timm.create_model(
            cfg.model_name,
            pretrained=cfg.pretrained,
            in_chans=cfg.in_chans,
            num_classes=0,
            drop_rate=cfg.drop_rate,
            drop_path_rate=cfg.drop_path_rate,
        )
        self.num_features = self.backbone.num_features

        # ConvNeXtV2 pre_logits features come out at L2 norm ~62 (std ~2.4). A
        # fresh head/transformer on that scale can't stabilize — the real reason
        # the fusion model couldn't overfit 20 imgs (net_doctor probe, session 6).
        # Normalize per-view features to unit scale before fusion + head.
        self.feat_norm = nn.LayerNorm(self.num_features)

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
            norm_first=True,  # pre-norm: post-norm couldn't overfit 20 imgs
                              # (net_doctor, claude_logs.txt 2026-07-21 session 6)
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=cfg.fusion_depth
        )
        # Final norm on the fused CLS token before the head — pre-norm layers
        # leave the residual stream un-normalized at the output.
        self.fusion_norm = nn.LayerNorm(self.num_features)

        # Diagnostic: bypass the transformer, mean-pool per-view features straight
        # to the head. net_doctor proved this path memorizes (SimpleSingleView);
        # the transformer path could not overfit 20 imgs even with pre-norm.
        self.fusion_mode = getattr(cfg, "fusion_mode", "transformer")

        self.birads_head = BIRADSHead(self.num_features, cfg.num_birads_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, V, C, H, W]
        B, V, C, H, W = x.shape
        feats = _pooled_features(self.backbone, x.reshape(B * V, C, H, W))
        feats = self.feat_norm(feats).view(B, V, self.num_features)

        if self.fusion_mode == "mean":
            patient_embedding = feats.mean(dim=1)
        else:
            cls_tokens = self.cls_token.expand(B, -1, -1)
            fused = torch.cat((cls_tokens, feats), dim=1) + self.pos_embed
            patient_embedding = self.fusion_norm(
                self.transformer_encoder(fused)[:, 0])

        return self.birads_head(patient_embedding)


if __name__ == "__main__":
    cfg = ConvNeXtConfig()
    model = MultiViewConvNeXt(cfg)
    print(f"Config: {cfg}")
    print(f"Params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    x = torch.randn(2, cfg.num_views, cfg.in_chans, cfg.image_size, cfg.image_size)
    print(f"Output: {model(x).shape}")
