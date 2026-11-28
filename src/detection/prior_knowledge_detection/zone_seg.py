from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.detection.prior_knowledge_detection.config import IGNORE_ZONE, ZONE_CLASSES
from src.detection.torchvision_models import TorchvisionDetector

FPN_CHANNELS = 256
HEAD_CHANNELS = 128
P3_STRIDE = 8


class ZoneSegHead(nn.Module):
    def __init__(self, in_channels: int = FPN_CHANNELS, num_zones: int = ZONE_CLASSES) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, HEAD_CHANNELS, 3, padding=1, bias=False),
            nn.GroupNorm(32, HEAD_CHANNELS),
            nn.ReLU(inplace=True),
            nn.Conv2d(HEAD_CHANNELS, HEAD_CHANNELS, 3, padding=1, bias=False),
            nn.GroupNorm(32, HEAD_CHANNELS),
            nn.ReLU(inplace=True),
            nn.Conv2d(HEAD_CHANNELS, num_zones, 1),
        )

    def forward(self, p3: Tensor) -> Tensor:
        return self.layers(p3)


def zone_seg_loss(logits: Tensor, canvas_masks: Tensor) -> Tensor:
    # sample the canvas mask at P3 cell centres so targets and logits share one grid
    targets = canvas_masks[:, P3_STRIDE // 2 :: P3_STRIDE, P3_STRIDE // 2 :: P3_STRIDE].long()
    if targets.shape[-2:] != logits.shape[-2:]:
        raise ValueError(f"zone target {tuple(targets.shape)} does not match P3 logits {tuple(logits.shape)}")
    if not (targets != IGNORE_ZONE).any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits.float(), targets, ignore_index=IGNORE_ZONE)


class ZoneSegDetector(TorchvisionDetector):
    zone_seg_weight: float = 1.0

    def __init__(self, arch: str, num_classes: int, canvas_hw: tuple[int, int], pretrained: bool) -> None:
        if not arch.startswith("retinanet"):
            raise ValueError(f"zone segmentation head implemented for RetinaNet only, got {arch}")
        super().__init__(arch, num_classes, canvas_hw, pretrained)
        self.zone_head = ZoneSegHead()

    def forward(self, pixel_values: Tensor, labels: list[dict]) -> SimpleNamespace:
        retinanet = self.model
        masks = torch.stack([label["zone_mask"] for label in labels])
        images, targets = retinanet.transform(list(pixel_values), self._absolute_targets(labels))
        features = list(retinanet.backbone(images.tensors).values())
        anchors = retinanet.anchor_generator(images, features)
        losses = retinanet.compute_loss(targets, retinanet.head(features), anchors)
        losses["zone_seg"] = self.zone_seg_weight * zone_seg_loss(self.zone_head(features[0]), masks)
        return SimpleNamespace(loss=sum(losses.values()), loss_dict=losses)

    @torch.no_grad()
    def predict_zones(self, pixel_values: Tensor) -> Tensor:
        images, _ = self.model.transform(list(pixel_values))
        p3 = next(iter(self.model.backbone(images.tensors).values()))
        return self.zone_head(p3).argmax(dim=1)
