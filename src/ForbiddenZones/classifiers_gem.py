import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Tuple, Dict, Any
import timm


@dataclass
class BaseClassifierConfig:
    num_birads_classes: int = 4
    num_density_classes: int = 4
    # 10 VinDr-Mammo findings + "No Finding" — see dataset_gem.FINDING_SEVERITY
    num_findings_classes: int = 11
    in_chans: int = 3
    pretrained: bool = True
    image_size: Tuple[int, int] = (512, 512)


@dataclass
class TimmClassifierConfig(BaseClassifierConfig):
    model_name: str = "resnet50"
    drop_rate: float = 0.3


@dataclass
class MultiViewConfig(BaseClassifierConfig):
    # Lean multi-view classifier: shared timm backbone + transformer view-fusion
    # + plain per-task MLP heads (no MoE). Sized for VinDr-Mammo's small
    # findings-balanced subset (~1800 train studies) where a 128M-param MoE-ViT
    # was shown to fail to even memorize a 65-study overfit test.
    model_name: str = "convnextv2_nano.fcmae_ft_in1k"
    image_size: Tuple[int, int] = (384, 384)
    drop_rate: float = 0.2
    drop_path_rate: float = 0.1
    num_views: int = 4
    fusion_depth: int = 2
    fusion_heads: int = 8
    # "transformer" (learned CLS-token fusion, default) or "avgmax" (Nguyen et
    # al. 2022 "multi-view BI-RADS/density" recipe: average the CC+MLO features
    # per side, then max across left/right — the recipe that reported 0.58/0.62
    # macro-F1 on a VinDr-Mammo-structured private dataset, vs. this repo's
    # transformer-fusion runs collapsing near 0 macro-F1). Requires
    # dataset_gem.MammoDataset's fixed view_order = [R-CC, L-CC, R-MLO, L-MLO].
    fusion: str = "transformer"


@dataclass
class MoEViTConfig(BaseClassifierConfig):
    # ViT backbone — any timm ViT model that accepts img_size at construction
    model_name: str = "vit_base_patch16_384"
    image_size: Tuple[int, int] = (384, 384)
    drop_rate: float = 0.1
    # Stochastic depth — strong regulariser for ViTs (DeiT-III default 0.1–0.2)
    drop_path_rate: float = 0.1
    # MoE settings
    num_experts: int = 8        # total experts shared across tasks
    top_k: int = 2              # experts activated per token per task
    expert_hidden_dim: int = 1024
    expert_dropout: float = 0.1
    router_dropout: float = 0.05
    # auxiliary load-balancing loss weight (added to total training loss)
    load_balance_weight: float = 0.01
    # router z-loss coefficient (ST-MoE, Zoph 2022) — penalises router logit norm
    # to prevent the softmax from collapsing onto a single expert and the logits
    # from exploding under fp16/bf16. Typical range 1e-3 to 1e-2.
    router_z_loss_weight: float = 1e-3
    # Multi-view fusion: dataset stacks {L-CC, R-CC, L-MLO, R-MLO} → (V=4, C, H, W)
    num_views: int = 4
    fusion_depth: int = 2
    fusion_heads: int = 8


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


class DensityHead(nn.Module):
    def __init__(self, in_features: int, out_classes: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, out_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class FindingsHead(nn.Module):
    def __init__(self, in_features: int, out_classes: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, out_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


def _infer_num_features(model: nn.Module) -> int:
    if hasattr(model, "num_features") and model.num_features:
        return int(model.num_features)
    # common timm head attribute fallbacks
    for attr in ("head", "classifier", "fc"):
        head = getattr(model, attr, None)
        if isinstance(head, nn.Linear):
            return head.in_features
        if isinstance(head, nn.Sequential):
            for m in reversed(head):
                if isinstance(m, nn.Linear):
                    return m.in_features
    # try running a dummy forward_features if available
    if hasattr(model, "forward_features"):
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                dummy = torch.zeros(1, getattr(model, "in_chans", 3), 32, 32)
                feats = model.forward_features(dummy)
                if feats is None:
                    raise RuntimeError("Backbone returned None during inference")
                if feats.dim() == 4:
                    return feats.shape[1]
                if feats.dim() == 3:
                    return feats.shape[2]
        finally:
            if was_training:
                model.train()
    raise RuntimeError("Could not infer feature dimension from timm model")


def _pooled_features(backbone: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Pool a timm backbone's spatial/sequence output into a per-sample vector.

    Uses the backbone's own forward_head(pre_logits=True) when available so
    architectures with a norm-in-head design (ConvNeXt/ConvNeXtV2's
    pool -> LayerNorm2d -> flatten) get their head norm applied. Skipping that
    norm and doing a bare spatial mean collapses ConvNeXtV2 features to
    near-input-invariant vectors (std ~30x smaller, verified empirically) —
    this is what caused BIRADS/density/findings predictions to collapse to a
    single class during the small-subset overfit diagnostic.
    """
    if hasattr(backbone, "forward_head"):
        feats = backbone.forward_features(x)
        return backbone.forward_head(feats, pre_logits=True)

    feats = backbone.forward_features(x) if hasattr(backbone, "forward_features") else backbone(x)
    if feats.dim() == 4:  # (B, C, H, W)
        return feats.mean(dim=(2, 3))
    if feats.dim() == 3:  # (B, N, C) e.g. ViT-like — CLS token
        return feats[:, 0]
    return feats


class SingleViewTimmClassifier(nn.Module):
    """
    Generic timm-based multitask classifier.
    Provide config.model_name (e.g. 'resnext50_32x4d', 'convnext_base', 'vit_base_patch16_224').
    """

    def __init__(self, config: TimmClassifierConfig):
        super().__init__()
        self.config = config
        self.cnn = timm.create_model(
            config.model_name,
            pretrained=config.pretrained,
            in_chans=config.in_chans,
            num_classes=0,
            drop_rate=getattr(config, "drop_rate", 0.0),
        )
        num_features = _infer_num_features(self.cnn)

        self.birads_head = BIRADSHead(num_features, config.num_birads_classes)
        self.density_head = DensityHead(num_features, config.num_density_classes)
        self.findings_head = FindingsHead(num_features, config.num_findings_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = _pooled_features(self.cnn, x)

        return {
            "birads_logits": self.birads_head(feats),
            "density_logits": self.density_head(feats),
            "findings_logits": self.findings_head(feats),
        }


class MultiViewClassifier(nn.Module):
    """
    Processes multiple views of a mammogram study using a shared timm backbone
    (CNN or ViT) and fuses per-view features for patient-level classification.
    Plain MLP task heads — no MoE — sized for datasets too small to support
    per-task expert routing (see MultiViewConfig docstring).

    config.fusion selects the fusion strategy:
      - "transformer" (default): learned CLS-token Transformer Encoder fusion.
      - "avgmax": average(CC, MLO) per side, then max(left, right) — no
        learned fusion params at all, matching Nguyen et al. 2022.
    """

    def __init__(
        self,
        config,
        num_views: int = None,
        transformer_depth: int = None,
        transformer_heads: int = None,
    ):
        super().__init__()
        self.config = config
        self.num_views = num_views if num_views is not None else config.num_views
        transformer_depth = transformer_depth or getattr(config, "fusion_depth", 4)
        transformer_heads = transformer_heads or getattr(config, "fusion_heads", 8)

        # 1. Shared backbone. ViT-style models need img_size at construction to
        # size their positional embeddings; CNN backbones (ConvNeXt, etc.) don't
        # accept the kwarg at all, so only pass it when the model looks ViT-like.
        backbone_kwargs = dict(
            pretrained=config.pretrained,
            in_chans=config.in_chans,
            num_classes=0,
            drop_rate=getattr(config, "drop_rate", 0.0),
            drop_path_rate=getattr(config, "drop_path_rate", 0.0),
        )
        if any(tag in config.model_name for tag in ("vit_", "deit_", "beit_", "swin_")):
            backbone_kwargs["img_size"] = config.image_size
        self.cnn = timm.create_model(config.model_name, **backbone_kwargs)
        self.num_features = _infer_num_features(self.cnn)

        self.fusion = getattr(config, "fusion", "transformer")
        if self.fusion == "transformer":
            # 2. Transformer Fusion Module
            self.cls_token = nn.Parameter(torch.zeros(1, 1, self.num_features))
            self.pos_embed = nn.Parameter(
                torch.zeros(1, self.num_views + 1, self.num_features)
            )

            nn.init.trunc_normal_(self.cls_token, std=0.02)
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.num_features,
                nhead=transformer_heads,
                dim_feedforward=self.num_features * 4,
                dropout=0.1,
                activation="gelu",
                batch_first=True,
            )
            self.transformer_encoder = nn.TransformerEncoder(
                encoder_layer, num_layers=transformer_depth
            )
        elif self.fusion != "avgmax":
            raise ValueError(f"Unknown fusion mode: {self.fusion!r}")

        # 3. Patient-level Classification Heads
        self.birads_head = BIRADSHead(self.num_features, config.num_birads_classes)
        self.density_head = DensityHead(self.num_features, config.num_density_classes)
        self.findings_head = FindingsHead(
            self.num_features, config.num_findings_classes
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # x shape: [B, NumViews, C, H, W]
        B, V, C, H, W = x.shape

        # Reshape for shared CNN processing: [B * NumViews, C, H, W]
        x = x.reshape(B * V, C, H, W)

        # 1. Extract pooled features from each view -> [B * NumViews, NumFeatures]
        feats = _pooled_features(self.cnn, x)

        # Reshape back to per-patient view sequence: [B, NumViews, NumFeatures]
        feats = feats.view(B, V, self.num_features)

        if self.fusion == "avgmax":
            # Nguyen et al. 2022 recipe: average CC+MLO per side, max across
            # sides. Assumes dataset_gem.MammoDataset's fixed view_order =
            # [R-CC, L-CC, R-MLO, L-MLO] (V must be 4).
            right = (feats[:, 0] + feats[:, 2]) / 2  # R-CC, R-MLO
            left = (feats[:, 1] + feats[:, 3]) / 2  # L-CC, L-MLO
            patient_embedding = torch.maximum(left, right)
        else:
            # 2. Fuse features with Transformer
            # Prepend CLS token: [B, NumViews + 1, NumFeatures]
            cls_tokens = self.cls_token.expand(B, -1, -1)
            transformer_input = torch.cat((cls_tokens, feats), dim=1)
            transformer_input = transformer_input + self.pos_embed
            transformer_output = self.transformer_encoder(transformer_input)
            patient_embedding = transformer_output[:, 0]

        # 3. Get patient-level predictions from the aggregated [CLS] token
        return {
            "birads_logits": self.birads_head(patient_embedding),
            "density_logits": self.density_head(patient_embedding),
            "findings_logits": self.findings_head(patient_embedding),
        }


# ---------------------------------------------------------------------------
# Mixture-of-Experts ViT multitask classifier
# ---------------------------------------------------------------------------

class _Expert(nn.Module):
    """Single feed-forward expert."""

    def __init__(self, in_features: int, hidden_dim: int, out_features: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _TopKRouter(nn.Module):
    """
    Sparse top-k router with auxiliary load-balancing loss.

    Implements the GShard/Switch-style gating:
      - During training, adds jitter noise so all experts get gradient signal
        early in training before specialization hardens.
      - Returns per-example softmax gates (only top-k non-zero) and an
        auxiliary scalar loss that penalises unbalanced expert utilisation.
    """

    def __init__(self, in_features: int, num_experts: int, top_k: int, dropout: float):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(in_features, num_experts, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        # x: (B, D)
        logits = self.gate(self.dropout(x))  # (B, E)

        # Jitter improves expert exploration early in training
        if self.training:
            logits = logits + torch.randn_like(logits) * 0.1

        top_k_vals, top_k_idx = logits.topk(self.top_k, dim=-1)  # (B, k)
        sparse = torch.full_like(logits, float("-inf"))
        sparse.scatter_(-1, top_k_idx, top_k_vals)
        gates = torch.softmax(sparse, dim=-1)  # (B, E), k entries non-zero

        # Auxiliary load-balancing loss (Zoph et al., 2022 / Switch Transformer)
        # encourages uniform routing across experts
        router_probs = torch.softmax(logits, dim=-1)            # (B, E)
        importance = router_probs.mean(dim=0)                    # (E,)
        selection = (gates > 0).float().mean(dim=0)              # (E,) fraction routed
        # loss ∝ dot(importance, selection) * E  — minimised when uniform
        aux_loss = (importance * selection).sum() * self.num_experts

        # Router z-loss (ST-MoE, Zoph et al. 2022): penalises (log sum exp logits)^2
        # to keep the router logit norm small. This is the single biggest stability
        # fix for sparse MoE training under fp16/bf16 — without it the gating
        # softmax tends to saturate and the model collapses to a single expert.
        z_loss = torch.logsumexp(logits, dim=-1).pow(2).mean()

        return gates, aux_loss, z_loss


class _TaskMoELayer(nn.Module):
    """
    Task-specific MoE layer: private router, shared-pool experts.

    Each task (birads / density / findings) has its own router so routing
    decisions can specialise per task, while the expert weights are fully
    independent (not shared across tasks to allow deep specialisation).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_experts: int,
        top_k: int,
        expert_hidden_dim: int,
        expert_dropout: float,
        router_dropout: float,
    ):
        super().__init__()
        self.router = _TopKRouter(in_features, num_experts, top_k, router_dropout)
        self.experts = nn.ModuleList(
            [_Expert(in_features, expert_hidden_dim, out_features, expert_dropout)
             for _ in range(num_experts)]
        )

    def forward(self, x: torch.Tensor):
        gates, aux_loss, z_loss = self.router(x)      # (B, E), scalar, scalar

        # Stack expert outputs: (B, E, out_features)
        expert_out = torch.stack([exp(x) for exp in self.experts], dim=1)

        # Weighted combination: gates (B, E, 1) broadcasts over out_features
        output = (gates.unsqueeze(-1) * expert_out).sum(dim=1)  # (B, out_features)
        return output, aux_loss, z_loss


class MoEViTClassifier(nn.Module):
    """
    Multitask Mixture-of-Experts classifier with a ViT backbone.

    Architecture
    ────────────
    ViT backbone  →  CLS-token embedding (D)
                          │
              ┌───────────┼───────────┐
         BiRADS MoE   Density MoE   Findings MoE
         (own router,  (own router,  (own router,
          8 experts)    8 experts)    8 experts)
              │               │              │
         BiRADS head    Density head   Findings head

    Each MoE layer uses top-k=2 sparse routing with a load-balancing
    auxiliary loss so all experts remain active throughout training.
    The three sets of experts are independent — each task can develop
    distinct specialisations (morphology, texture, severity grading).

    The forward pass returns ``aux_loss`` in the output dict. The trainer
    must add it to the total loss (already pre-scaled by load_balance_weight).
    """

    def __init__(self, config: MoEViTConfig):
        super().__init__()
        self.config = config
        self.num_views = config.num_views

        # drop_path_rate enables stochastic depth in the ViT blocks (timm supports
        # this on all vit_* / deit_* / beit_* models). Strong regulariser at
        # high model capacity — DeiT-III uses 0.1–0.2 for vit_base.
        self.backbone = timm.create_model(
            config.model_name,
            pretrained=config.pretrained,
            in_chans=config.in_chans,
            num_classes=0,
            drop_rate=config.drop_rate,
            drop_path_rate=config.drop_path_rate,
            img_size=config.image_size,
        )
        d: int = int(_infer_num_features(self.backbone))
        self.num_features = d

        # Multi-view fusion: per-view CLS embeddings are aggregated by a small
        # transformer with a learned [CLS] token; the resulting patient
        # embedding flows into the task-specific MoE layers.
        self.view_cls_token = nn.Parameter(torch.zeros(1, 1, d))
        self.view_pos_embed = nn.Parameter(torch.zeros(1, self.num_views + 1, d))
        nn.init.trunc_normal_(self.view_cls_token, std=0.02)
        nn.init.trunc_normal_(self.view_pos_embed, std=0.02)

        fusion_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=config.fusion_heads,
            dim_feedforward=d * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.view_fusion = nn.TransformerEncoder(fusion_layer, num_layers=config.fusion_depth)

        moe_kwargs = dict(
            in_features=d,
            out_features=d // 2,
            num_experts=config.num_experts,
            top_k=config.top_k,
            expert_hidden_dim=config.expert_hidden_dim,
            expert_dropout=config.expert_dropout,
            router_dropout=config.router_dropout,
        )
        self.birads_moe = _TaskMoELayer(**moe_kwargs)
        self.density_moe = _TaskMoELayer(**moe_kwargs)
        self.findings_moe = _TaskMoELayer(**moe_kwargs)

        half_d = d // 2
        self.birads_head = nn.Sequential(
            nn.LayerNorm(half_d),
            nn.Linear(half_d, config.num_birads_classes),
        )
        self.density_head = nn.Sequential(
            nn.LayerNorm(half_d),
            nn.Linear(half_d, config.num_density_classes),
        )
        self.findings_head = nn.Sequential(
            nn.LayerNorm(half_d),
            nn.Linear(half_d, config.num_findings_classes),
        )

        self.load_balance_weight = config.load_balance_weight
        self.router_z_loss_weight = config.router_z_loss_weight

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Accept (B, V, C, H, W) multi-view input or legacy (B, C, H, W)
        if x.dim() == 5:
            B, V, C, H, W = x.shape
            x = x.reshape(B * V, C, H, W)
        elif x.dim() == 4:
            B, V = x.shape[0], 1
        else:
            raise ValueError(f"Expected 4D or 5D input, got shape {tuple(x.shape)}")

        if hasattr(self.backbone, "forward_features"):
            feats = self.backbone.forward_features(x)
        else:
            feats = self.backbone(x)

        if feats.dim() == 4:      # CNN: (B*V, C, H, W)
            feats = feats.mean(dim=(2, 3))
        elif feats.dim() == 3:    # ViT: (B*V, N, D) — CLS token at position 0
            feats = feats[:, 0]

        # Aggregate per-view embeddings into a single patient embedding
        if V > 1:
            feats = feats.view(B, V, self.num_features)
            cls = self.view_cls_token.expand(B, -1, -1)         # (B, 1, D)
            tokens = torch.cat((cls, feats), dim=1) + self.view_pos_embed
            fused = self.view_fusion(tokens)
            feats = fused[:, 0]                                  # (B, D)

        birads_feats, birads_aux, birads_z = self.birads_moe(feats)
        density_feats, density_aux, density_z = self.density_moe(feats)
        findings_feats, findings_aux, findings_z = self.findings_moe(feats)

        aux_loss = (
            (birads_aux + density_aux + findings_aux) * self.load_balance_weight
            + (birads_z + density_z + findings_z) * self.router_z_loss_weight
        )

        return {
            "birads_logits": self.birads_head(birads_feats),
            "density_logits": self.density_head(density_feats),
            "findings_logits": self.findings_head(findings_feats),
            "aux_loss": aux_loss,
        }
