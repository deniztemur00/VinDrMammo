from collections import OrderedDict
from functools import partial
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import timm
from timm.layers import freeze_batch_norm_2d
import torch
from torch import nn
from torchvision.models import detection
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.retinanet import RetinaNet, RetinaNetHead
from torchvision.ops import box_convert
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork, LastLevelP6P7

from src.detection.backbones import (
    MAMMO_CLIP_MEAN,
    MAMMO_CLIP_STD,
    MAMMO_CLIP_TIMM_NAME,
    load_timm_backbone_weights,
    mammo_clip_timm_weights,
)

TORCHVISION_PREFIX = "torchvision/"
MAMMO_CLIP_RETINANET = "retinanet_mammoclip_b5_fpn"
FOCAL_PRIOR_PROB = 0.01
SCORE_THRESHOLD = 0.001
MAX_DETECTIONS = 100
CHECKPOINT_FILE = "model.pt"
META_FILE = "detector.json"
MAMMO_ANCHOR_BASES = (32, 64, 128, 256, 512)
MAMMO_ANCHOR_SCALES = (1.0, 2 ** (1 / 3), 2 ** (2 / 3))
FPN_CHANNELS = 256


class MammoClipBackboneWithFPN(nn.Module):
    def __init__(
        self,
        pretrained: bool,
        pretrained_dir: Optional[str],
        freeze_bn: bool,
        drop_path_rate: float = 0.0,
        grad_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        if grad_checkpointing and not freeze_bn:
            raise ValueError("grad_checkpointing=True with trainable BatchNorm2d double-updates BN stats; set freeze_backbone_bn=True")
        self.body = timm.create_model(
            MAMMO_CLIP_TIMM_NAME, pretrained=False, features_only=True, out_indices=(2, 3, 4), drop_path_rate=drop_path_rate
        )
        if pretrained:
            if not pretrained_dir:
                raise ValueError("pretrained_dir is required for Mammo-CLIP RetinaNet")
            missing = load_timm_backbone_weights(self.body, mammo_clip_timm_weights(Path(pretrained_dir)))
            if missing:
                raise RuntimeError(f"Mammo-CLIP backbone weights missing for {len(missing)} tensors, e.g. {missing[:3]}")
        if freeze_bn:
            freeze_batch_norm_2d(self.body)
        self.body.set_grad_checkpointing(grad_checkpointing)
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=self.body.feature_info.channels(),
            out_channels=FPN_CHANNELS,
            extra_blocks=LastLevelP6P7(FPN_CHANNELS, FPN_CHANNELS),
        )
        self.out_channels = FPN_CHANNELS

    def forward(self, x: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        features = OrderedDict((str(i), feat) for i, feat in enumerate(self.body(x)))
        return self.fpn(features)


class TorchvisionDetector(nn.Module):
    # torchvision reserves label 0 for background, so dataset labels are shifted by one
    def __init__(
        self,
        arch: str,
        num_classes: int,
        canvas_hw: tuple[int, int],
        pretrained: bool,
        pretrained_dir: Optional[str] = None,
        freeze_backbone_bn: bool = True,
        trainable_backbone_layers: int = 3,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.num_classes = num_classes
        self.canvas_hw = tuple(canvas_hw)
        self.freeze_backbone_bn = freeze_backbone_bn
        self.trainable_backbone_layers = trainable_backbone_layers
        self.drop_path_rate = drop_path_rate
        if arch == MAMMO_CLIP_RETINANET:
            self.model = _build_mammoclip_retinanet(
                num_classes + 1, self.canvas_hw, pretrained, pretrained_dir, freeze_backbone_bn, drop_path_rate
            )
        else:
            self.model = _build(arch, pretrained, self.canvas_hw, trainable_backbone_layers)
            _replace_class_head(self.model, num_classes + 1)

    @classmethod
    def from_coco(
        cls,
        arch: str,
        num_classes: int,
        canvas_hw: tuple[int, int],
        pretrained_dir: Optional[str] = None,
        freeze_backbone_bn: bool = True,
        trainable_backbone_layers: int = 3,
        drop_path_rate: float = 0.0,
    ) -> "TorchvisionDetector":
        return cls(
            arch, num_classes, canvas_hw, pretrained=True, pretrained_dir=pretrained_dir,
            freeze_backbone_bn=freeze_backbone_bn, trainable_backbone_layers=trainable_backbone_layers,
            drop_path_rate=drop_path_rate,
        )

    @classmethod
    def from_pretrained(cls, directory: Path) -> "TorchvisionDetector":
        meta = json.loads((Path(directory) / META_FILE).read_text())
        detector = cls(
            meta["arch"], meta["num_classes"], meta["canvas_hw"], pretrained=False,
            freeze_backbone_bn=meta.get("freeze_backbone_bn", True),
            trainable_backbone_layers=meta.get("trainable_backbone_layers", 3),
            drop_path_rate=meta.get("drop_path_rate", 0.0),
        )
        detector.load_state_dict(torch.load(Path(directory) / CHECKPOINT_FILE, map_location="cpu"))
        return detector

    def save_pretrained(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory / CHECKPOINT_FILE)
        meta = {
            "arch": self.arch,
            "num_classes": self.num_classes,
            "canvas_hw": list(self.canvas_hw),
            "freeze_backbone_bn": self.freeze_backbone_bn,
            "trainable_backbone_layers": self.trainable_backbone_layers,
            "drop_path_rate": self.drop_path_rate,
        }
        (directory / META_FILE).write_text(json.dumps(meta))

    def forward(self, pixel_values: torch.Tensor, labels: list[dict]) -> SimpleNamespace:
        losses = self.model(list(pixel_values), self._absolute_targets(labels))
        return SimpleNamespace(loss=sum(losses.values()), loss_dict=losses)

    @torch.no_grad()
    def predict(self, pixel_values: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        detections = []
        for d in self.model(list(pixel_values)):
            # RetinaNet scores every output slot, including the never-trained background slot 0
            foreground = d["labels"] > 0
            detections.append(
                {
                    "boxes": d["boxes"][foreground].float().cpu(),
                    "scores": d["scores"][foreground].float().cpu(),
                    "labels": (d["labels"][foreground] - 1).cpu(),
                }
            )
        return detections

    def _absolute_targets(self, labels: list[dict]) -> list[dict]:
        height, width = self.canvas_hw
        scale = torch.tensor([width, height, width, height], dtype=torch.float32)
        return [
            {
                "boxes": box_convert(t["boxes"].float() * scale.to(t["boxes"].device), "cxcywh", "xyxy"),
                "labels": t["class_labels"] + 1,
            }
            for t in labels
        ]


def _build_mammoclip_retinanet(
    num_outputs: int,
    canvas_hw: tuple[int, int],
    pretrained: bool,
    pretrained_dir: Optional[str],
    freeze_bn: bool,
    drop_path_rate: float = 0.0,
) -> RetinaNet:
    backbone = MammoClipBackboneWithFPN(pretrained, pretrained_dir, freeze_bn, drop_path_rate=drop_path_rate)
    anchor_sizes = tuple(tuple(round(base * s) for s in MAMMO_ANCHOR_SCALES) for base in MAMMO_ANCHOR_BASES)
    aspect_ratios = ((0.5, 1.0, 2.0),) * len(anchor_sizes)
    anchor_generator = AnchorGenerator(sizes=anchor_sizes, aspect_ratios=aspect_ratios)
    head = RetinaNetHead(
        FPN_CHANNELS, anchor_generator.num_anchors_per_location()[0], num_outputs, norm_layer=partial(nn.GroupNorm, 32)
    )
    head.regression_head._loss_type = "giou"
    nn.init.constant_(head.classification_head.cls_logits.bias, -math.log((1 - FOCAL_PRIOR_PROB) / FOCAL_PRIOR_PROB))
    return RetinaNet(
        backbone,
        num_classes=num_outputs,
        min_size=min(canvas_hw),
        max_size=max(canvas_hw),
        image_mean=[MAMMO_CLIP_MEAN] * 3,
        image_std=[MAMMO_CLIP_STD] * 3,
        anchor_generator=anchor_generator,
        head=head,
        score_thresh=SCORE_THRESHOLD,
        detections_per_img=MAX_DETECTIONS,
    )


def _build(arch: str, pretrained: bool, canvas_hw: tuple[int, int], trainable_backbone_layers: int) -> nn.Module:
    builder = getattr(detection, arch)
    sizes = {"min_size": min(canvas_hw), "max_size": max(canvas_hw)}
    if arch.startswith("fasterrcnn"):
        limits = {"box_score_thresh": SCORE_THRESHOLD, "box_detections_per_img": MAX_DETECTIONS}
    else:
        limits = {"score_thresh": SCORE_THRESHOLD, "detections_per_img": MAX_DETECTIONS}
    weights = "COCO_V1" if pretrained else None
    return builder(
        weights=weights, weights_backbone=None, trainable_backbone_layers=trainable_backbone_layers, **sizes, **limits
    )


def _replace_class_head(model: nn.Module, num_outputs: int) -> None:
    if hasattr(model, "roi_heads"):
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_outputs)
        return
    head = model.head.classification_head
    old = head.cls_logits
    head.cls_logits = nn.Conv2d(old.in_channels, head.num_anchors * num_outputs, kernel_size=3, padding=1)
    nn.init.normal_(head.cls_logits.weight, std=0.01)
    nn.init.constant_(head.cls_logits.bias, -math.log((1 - FOCAL_PRIOR_PROB) / FOCAL_PRIOR_PROB))
    head.num_classes = num_outputs
