import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import Tensor
from torchvision.models.detection.image_list import ImageList

from src.detection.four_view_prior.config import FourViewConfig
from src.detection.four_view_prior.fusion import FourViewFusion
from src.detection.torchvision_models import CHECKPOINT_FILE, META_FILE, TorchvisionDetector

LEVEL_STRIDES = [8, 16, 32]


class FourViewDetector(TorchvisionDetector):
    def __init__(self, arch: str, num_classes: int, canvas_hw: tuple[int, int], pretrained: bool, cfg: FourViewConfig) -> None:
        if not arch.startswith("retinanet"):
            raise ValueError(f"four-view fusion implemented for RetinaNet only, got {arch}")
        super().__init__(arch, num_classes, canvas_hw, pretrained)
        self.cfg = cfg
        self.fusion = FourViewFusion(cfg) if cfg.fusion and cfg.fusion_mode == "dense" else None

    @classmethod
    def from_config(cls, cfg: FourViewConfig, arch: str) -> "FourViewDetector":
        return cls(arch, len(cfg.class_names), cfg.canvas_hw, pretrained=True, cfg=cfg)

    @classmethod
    def from_pretrained(cls, directory: Path) -> "FourViewDetector":
        meta = json.loads((Path(directory) / META_FILE).read_text())
        cfg = FourViewConfig(**meta["config"])
        detector = cls(meta["arch"], meta["num_classes"], meta["canvas_hw"], pretrained=True, cfg=cfg)
        detector.load_state_dict(torch.load(Path(directory) / CHECKPOINT_FILE, map_location="cpu"))
        return detector

    def save_pretrained(self, directory: Path) -> None:
        super().save_pretrained(directory)
        meta_path = Path(directory) / META_FILE
        meta = json.loads(meta_path.read_text())
        meta_path.write_text(json.dumps({**meta, "config": asdict(self.cfg)}))

    def fused_features(self, images: ImageList, geometry: dict[str, Tensor]) -> list[Tensor]:
        features = list(self.model.backbone(images.tensors).values())
        if self.fusion is None:
            return features
        return self.fusion(features, geometry["nipples"], geometry["mm_per_px"], geometry["present"], LEVEL_STRIDES)

    def forward(self, pixel_values: Tensor, labels: list[dict], geometry: dict[str, Tensor]) -> SimpleNamespace:
        retinanet = self.model
        images, targets = retinanet.transform(list(pixel_values), self._absolute_targets(labels))
        features = self.fused_features(images, geometry)
        keep = geometry["present"].nonzero().flatten().tolist()
        features = [level[keep] for level in features]
        subset = ImageList(images.tensors[keep], [images.image_sizes[i] for i in keep])
        anchors = retinanet.anchor_generator(subset, features)
        losses = retinanet.compute_loss([targets[i] for i in keep], retinanet.head(features), anchors)
        return SimpleNamespace(loss=sum(losses.values()), loss_dict=losses)

    @torch.no_grad()
    def predict(self, pixel_values: Tensor, geometry: dict[str, Tensor]) -> list[dict[str, Tensor]]:
        retinanet = self.model
        original_sizes = [tuple(image.shape[-2:]) for image in pixel_values]
        images, _ = retinanet.transform(list(pixel_values))
        features = self.fused_features(images, geometry)
        head_outputs = retinanet.head(features)
        anchors = retinanet.anchor_generator(images, features)
        anchors_per_level = [level.size(2) * level.size(3) for level in features]
        num_anchors = head_outputs["cls_logits"].size(1) // sum(anchors_per_level)
        split_sizes = [count * num_anchors for count in anchors_per_level]
        split_outputs = {key: list(value.split(split_sizes, dim=1)) for key, value in head_outputs.items()}
        split_anchors = [list(a.split(split_sizes)) for a in anchors]
        detections = retinanet.postprocess_detections(split_outputs, split_anchors, images.image_sizes)
        detections = retinanet.transform.postprocess(detections, images.image_sizes, original_sizes)
        return [self._foreground(d) for d in detections]

    @staticmethod
    def _foreground(detection: dict[str, Tensor]) -> dict[str, Tensor]:
        foreground = detection["labels"] > 0
        return {
            "boxes": detection["boxes"][foreground].float().cpu(),
            "scores": detection["scores"][foreground].float().cpu(),
            "labels": (detection["labels"][foreground] - 1).cpu(),
        }
