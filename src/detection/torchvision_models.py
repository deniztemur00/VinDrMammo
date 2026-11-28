import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torchvision.models import detection
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_convert

TORCHVISION_PREFIX = "torchvision/"
FOCAL_PRIOR_PROB = 0.01
SCORE_THRESHOLD = 0.001
MAX_DETECTIONS = 100
CHECKPOINT_FILE = "model.pt"
META_FILE = "detector.json"


class TorchvisionDetector(nn.Module):
    # torchvision reserves label 0 for background, so dataset labels are shifted by one
    def __init__(self, arch: str, num_classes: int, canvas_hw: tuple[int, int], pretrained: bool) -> None:
        super().__init__()
        self.arch = arch
        self.num_classes = num_classes
        self.canvas_hw = tuple(canvas_hw)
        self.model = _build(arch, pretrained, self.canvas_hw)
        _replace_class_head(self.model, num_classes + 1)

    @classmethod
    def from_coco(cls, arch: str, num_classes: int, canvas_hw: tuple[int, int]) -> "TorchvisionDetector":
        return cls(arch, num_classes, canvas_hw, pretrained=True)

    @classmethod
    def from_pretrained(cls, directory: Path) -> "TorchvisionDetector":
        meta = json.loads((Path(directory) / META_FILE).read_text())
        detector = cls(meta["arch"], meta["num_classes"], meta["canvas_hw"], pretrained=True)
        detector.load_state_dict(torch.load(Path(directory) / CHECKPOINT_FILE, map_location="cpu"))
        return detector

    def save_pretrained(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory / CHECKPOINT_FILE)
        meta = {"arch": self.arch, "num_classes": self.num_classes, "canvas_hw": list(self.canvas_hw)}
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


def _build(arch: str, pretrained: bool, canvas_hw: tuple[int, int]) -> nn.Module:
    builder = getattr(detection, arch)
    sizes = {"min_size": min(canvas_hw), "max_size": max(canvas_hw)}
    if arch.startswith("fasterrcnn"):
        limits = {"box_score_thresh": SCORE_THRESHOLD, "box_detections_per_img": MAX_DETECTIONS}
    else:
        limits = {"score_thresh": SCORE_THRESHOLD, "detections_per_img": MAX_DETECTIONS}
    weights = "COCO_V1" if pretrained else None
    return builder(weights=weights, weights_backbone=None, **sizes, **limits)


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
