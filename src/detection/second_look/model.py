import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import timm
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import Tensor, nn
from torchvision.ops import nms

from src.detection.backbones import (
    MAMMO_CLIP_B5_FILE,
    MAMMO_CLIP_MEAN,
    MAMMO_CLIP_REPO,
    MAMMO_CLIP_STD,
    MAMMO_CLIP_TIMM_NAME,
    efficientnet_pytorch_to_timm,
    load_mammo_clip_image_encoder,
    load_timm_backbone_weights,
    timm_block_names,
)
from src.detection.second_look.config import SecondLookConfig
from src.detection.second_look.crops import canvas_to_native, crop_windows, cut_crops, stack_natives
from src.detection.second_look.sampling import RoiSampler, SampledRois
from src.detection.torchvision_models import CHECKPOINT_FILE, META_FILE, TORCHVISION_PREFIX, TorchvisionDetector

HEAD_KEYS = {"_conv_head": "conv_head", "_bn1": "bn2"}
FULL_ENCODER_FILE = "mammo_clip_b5_upmc_timm_with_head.safetensors"
LOGIT_EPS = 1e-6


def mammo_clip_full_encoder_weights(cache_dir: Path) -> Path:
    target = cache_dir / FULL_ENCODER_FILE
    if target.exists():
        return target
    from huggingface_hub import hf_hub_download

    source = load_mammo_clip_image_encoder(hf_hub_download(MAMMO_CLIP_REPO, MAMMO_CLIP_B5_FILE))
    encoder = timm.create_model(MAMMO_CLIP_TIMM_NAME, pretrained=False, num_classes=0)
    converted = efficientnet_pytorch_to_timm(source, timm_block_names(encoder))
    for key, value in source.items():
        module, _, param = key.rpartition(".")
        if module in HEAD_KEYS:
            converted[f"{HEAD_KEYS[module]}.{param}"] = value
    save_file({k: v.contiguous() for k, v in converted.items()}, str(target))
    return target


class ROIClassifier(nn.Module):
    def __init__(self, dropout: float, weights_path: Optional[Path], grad_checkpointing: bool, drop_path: float = 0.0) -> None:
        super().__init__()
        self.encoder = timm.create_model(MAMMO_CLIP_TIMM_NAME, pretrained=False, num_classes=0, drop_path_rate=drop_path)
        self.encoder.set_grad_checkpointing(grad_checkpointing)
        if weights_path is not None:
            missing = load_timm_backbone_weights(self.encoder, weights_path)
            if missing:
                raise RuntimeError(f"Mammo-CLIP encoder weights missing for {len(missing)} tensors, e.g. {missing[:3]}")
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.encoder.num_features, 1)
        nn.init.normal_(self.classifier.weight, std=0.01)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, crops: Tensor) -> Tensor:
        pixels = ((crops - MAMMO_CLIP_MEAN) / MAMMO_CLIP_STD).expand(-1, 3, -1, -1)
        return self.classifier(self.dropout(self.encoder(pixels))).squeeze(1)


class SecondLookDetector(TorchvisionDetector):
    def __init__(self, cfg: SecondLookConfig, pretrained: bool) -> None:
        super().__init__(cfg.model_name.removeprefix(TORCHVISION_PREFIX), len(cfg.class_names), cfg.canvas_hw, pretrained)
        self.cfg = cfg
        weights = mammo_clip_full_encoder_weights(Path(cfg.pretrained_dir)) if pretrained else None
        self.second_look = ROIClassifier(cfg.stage2_dropout, weights, cfg.stage2_grad_checkpointing, cfg.stage2_drop_path)
        self.sampler: Optional[RoiSampler] = None
        self.second_look_trainable = True

    @classmethod
    def from_pretrained(cls, directory: Path) -> "SecondLookDetector":
        meta = json.loads((Path(directory) / META_FILE).read_text())
        detector = cls(SecondLookConfig(**meta["config"]), pretrained=False)
        detector.load_state_dict(torch.load(Path(directory) / CHECKPOINT_FILE, map_location="cpu"))
        return detector

    def save_pretrained(self, directory: Path) -> None:
        super().save_pretrained(directory)
        meta_path = Path(directory) / META_FILE
        meta = json.loads(meta_path.read_text())
        meta_path.write_text(json.dumps({**meta, "config": asdict(self.cfg)}))

    def forward(
        self, pixel_values: Tensor, labels: list[dict], natives: list[Tensor], native_scales: Tensor, mm_per_px: list[float]
    ) -> SimpleNamespace:
        retinanet = self.model
        images, targets = retinanet.transform(list(pixel_values), self._absolute_targets(labels))
        features = list(retinanet.backbone(images.tensors).values())
        head_outputs = retinanet.head(features)
        image_scores = head_outputs["cls_logits"][..., 1:].detach().float().amax(dim=(1, 2)).sigmoid()
        anchors = retinanet.anchor_generator(images, features)
        losses = retinanet.compute_loss(targets, head_outputs, anchors)
        if not self.second_look_trainable:
            return SimpleNamespace(loss=sum(losses.values()), loss_dict=losses, stats={}, image_scores=image_scores)

        proposals = self.proposals(head_outputs, anchors, features, images.image_sizes)
        sampled = [
            self.sampler(p["boxes"], p["scores"], t["boxes"], native, scale, mm)
            for p, t, native, scale, mm in zip(proposals, targets, natives, native_scales, mm_per_px)
        ]
        logits = self.second_look(self.crops(stack_natives(natives), [s.boxes for s in sampled], native_scales, mm_per_px))
        roi_labels = torch.cat([s.labels for s in sampled])
        valid = roi_labels >= 0
        smoothing = self.cfg.stage2_label_smoothing
        targets = roi_labels[valid] * (1 - smoothing) + 0.5 * smoothing
        bce = F.binary_cross_entropy_with_logits(logits[valid].float(), targets)
        losses["second_look"] = self.cfg.stage2_loss_weight * bce
        stats = roi_statistics(sampled, logits)
        return SimpleNamespace(loss=sum(losses.values()), loss_dict=losses, stats=stats, sampled=sampled, logits=logits, image_scores=image_scores)

    @torch.no_grad()
    def predict(
        self, pixel_values: Tensor, natives: list[Tensor], native_scales: Tensor, mm_per_px: list[float]
    ) -> list[dict[str, Tensor]]:
        detections = [self._agnostic(self._foreground_on_device(d)) for d in self.model(list(pixel_values))]
        windows = [d["boxes"] for d in detections]
        crops = self.crops(stack_natives(natives), windows, native_scales, mm_per_px)
        chunk = self.cfg.inference_crop_chunk
        stage2 = torch.cat([self.second_look(part).float() for part in crops.split(chunk)]) if len(crops) else crops.new_zeros(0)
        outputs = []
        for detection, logits in zip(detections, stage2.split([len(w) for w in windows])):
            fused = fuse_logits(detection["scores"], logits, self.cfg.stage1_fusion_weight)
            outputs.append({
                "boxes": detection["boxes"].float().cpu(),
                "scores": fused.sigmoid().cpu(),
                "labels": detection["labels"].cpu(),
                "stage1_scores": detection["scores"].float().cpu(),
            })
        return outputs

    def crops(self, native_batch: Tensor, boxes: list[Tensor], native_scales: Tensor, mm_per_px: list[float]) -> Tensor:
        cfg = self.cfg
        windows = [
            crop_windows(canvas_to_native(b.float(), scale), mm, cfg.crop_context, cfg.min_crop_mm)
            for b, scale, mm in zip(boxes, native_scales, mm_per_px)
        ]
        return cut_crops(native_batch, windows, cfg.crop_size)

    @torch.no_grad()
    def proposals(self, head_outputs, anchors, features, image_sizes) -> list[dict[str, Tensor]]:
        per_level = [level.size(2) * level.size(3) for level in features]
        num_anchors = head_outputs["cls_logits"].size(1) // sum(per_level)
        sizes = [count * num_anchors for count in per_level]
        split_outputs = {key: list(value.split(sizes, dim=1)) for key, value in head_outputs.items()}
        split_anchors = [list(a.split(sizes)) for a in anchors]
        detections = self.model.postprocess_detections(split_outputs, split_anchors, image_sizes)
        return [self._agnostic(self._foreground_on_device(d)) for d in detections]

    @staticmethod
    def _foreground_on_device(detection: dict[str, Tensor]) -> dict[str, Tensor]:
        # torchvision scores the never-trained background slot 0 too; those boxes are not candidates
        foreground = detection["labels"] > 0
        return {
            "boxes": detection["boxes"][foreground].float(),
            "scores": detection["scores"][foreground].float(),
            "labels": detection["labels"][foreground] - 1,
        }

    def _agnostic(self, detection: dict[str, Tensor]) -> dict[str, Tensor]:
        keep = nms(detection["boxes"], detection["scores"], self.cfg.proposal_nms_iou)
        return {key: value[keep] for key, value in detection.items()}


def fuse_logits(stage1_scores: Tensor, stage2_logits: Tensor, stage1_weight: float) -> Tensor:
    stage1 = torch.logit(stage1_scores.float().clamp(LOGIT_EPS, 1 - LOGIT_EPS))
    return stage1_weight * stage1 + (1 - stage1_weight) * stage2_logits.float()


@torch.no_grad()
def roi_statistics(sampled: list[SampledRois], logits: Tensor) -> dict[str, float]:
    labels = torch.cat([s.labels for s in sampled])
    probabilities = logits.float().sigmoid()
    stats = {"roi_positive_fraction": (labels == 1).float().mean().item(), "roi_ignored_fraction": (labels < 0).float().mean().item()}
    for name, value in (("positive", 1.0), ("negative", 0.0)):
        chosen = labels == value
        stats[f"roi_{name}_probability"] = probabilities[chosen].mean().item() if chosen.any() else float("nan")
    return stats
