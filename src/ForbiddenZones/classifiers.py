import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Tuple, Dict, Any
import timm


@dataclass
class BaseClassifierConfig:
    num_birads_classes: int = 3
    num_density_classes: int = 4
    num_findings_classes: int = 8
    in_chans: int = 3
    pretrained: bool = True
   


@dataclass
class TimmClassifierConfig(BaseClassifierConfig):
    model_name: str = "resnet50"
    drop_rate: float = 0.3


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
        m = model
        m.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, getattr(m, "in_chans", 3), 32, 32)
            feats = m.forward_features(dummy)
            if feats is None:
                raise RuntimeError("Backbone returned None during inference")
            if feats.dim() == 4:
                return feats.shape[1]
            if feats.dim() == 3:
                return feats.shape[2]
    raise RuntimeError("Could not infer feature dimension from timm model")


class TimmClassifier(nn.Module):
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
        # get features from timm model
        if hasattr(self.cnn, "forward_features"):
            feats = self.cnn.forward_features(x)
        else:
            feats = self.cnn(x)

        if feats.dim() == 4:  # (B, C, H, W)
            feats = feats.mean(dim=(2, 3))
        elif feats.dim() == 3:  # (B, N, C) e.g. ViT-like
            feats = feats[:, 0]

        return {
            "birads_logits": self.birads_head(feats),
            "density_logits": self.density_head(feats),
            "findings_logits": self.findings_head(feats),
        }
