import copy
import json
import math
from typing import Optional

import timm
import torch
from torch import nn
from torchvision.ops import batched_nms, box_convert, nms
import transformers
from packaging.version import Version
from pathlib import Path

from huggingface_hub import hf_hub_download
from transformers import AutoModelForObjectDetection, PreTrainedModel, TimmBackboneConfig

from src.detection.backbones import (
    MAMMO_CLIP_MEAN,
    MAMMO_CLIP_STD,
    MAMMO_CLIP_TIMM_NAME,
    load_timm_backbone_weights,
    mammo_clip_timm_weights,
)
from src.detection.config import DetectionConfig
from src.detection.grounding_models import GroundingDetector, is_grounding_model
from src.detection.torchvision_models import TORCHVISION_PREFIX, TorchvisionDetector
from src.detection.ultralytics_models import ULTRALYTICS_PREFIX, UltralyticsDetector


FOCAL_PRIOR_PROB = 0.01


MIN_TRANSFORMERS = Version("4.56.0")


def require_fixed_denoising_mask() -> None:
    # transformers < 4.56 adds a boolean denoising mask to attention logits (+1), leaking GT into matching queries
    if Version(transformers.__version__) < MIN_TRANSFORMERS:
        raise RuntimeError(f"transformers {transformers.__version__} has the RT-DETR denoising-mask bug; need >= {MIN_TRANSFORMERS}")


require_fixed_denoising_mask()


MAMMO_CLIP_STAGE_CHANNELS = [64, 176, 512]


def build_model(cfg: DetectionConfig) -> nn.Module:
    if cfg.model_name.startswith(TORCHVISION_PREFIX):
        return TorchvisionDetector.from_coco(
            cfg.model_name.removeprefix(TORCHVISION_PREFIX),
            len(cfg.class_names),
            cfg.canvas_hw,
            pretrained_dir=cfg.pretrained_dir,
            freeze_backbone_bn=cfg.freeze_backbone_bn,
            trainable_backbone_layers=cfg.trainable_backbone_layers,
            drop_path_rate=cfg.drop_path_rate,
        )
    if cfg.model_name.startswith(ULTRALYTICS_PREFIX):
        return UltralyticsDetector(cfg.model_name.removeprefix(ULTRALYTICS_PREFIX), cfg.class_names, cfg.pretrained_dir)
    if is_grounding_model(cfg.model_name):
        return GroundingDetector(cfg.model_name, cfg.class_names)
    coco_model = _load_coco_detector(cfg)
    model = _with_mammo_clip_backbone(coco_model, cfg) if cfg.backbone == "mammo_clip_b5" else coco_model
    reset_class_bias_to_focal_prior(model)
    return model


def _load_coco_detector(cfg: DetectionConfig) -> PreTrainedModel:
    id2label = dict(enumerate(cfg.class_names))
    return AutoModelForObjectDetection.from_pretrained(
        cfg.model_name,
        num_labels=len(id2label),
        id2label=id2label,
        label2id={name: idx for idx, name in id2label.items()},
        ignore_mismatched_sizes=True,
    )


def _with_mammo_clip_backbone(coco_model: PreTrainedModel, cfg: DetectionConfig) -> PreTrainedModel:
    if not cfg.freeze_backbone_bn:
        raise ValueError("Mammo-CLIP B5 with grad_checkpointing=True requires freeze_backbone_bn=True to avoid BN double-update")
    config = copy.deepcopy(coco_model.config)
    # timm's own BN freezing keeps the SiLU inside BatchNormAct2d; RT-DETR's replace_batch_norm would drop it
    config.backbone_config = TimmBackboneConfig(
        backbone=MAMMO_CLIP_TIMM_NAME, out_indices=(2, 3, 4), use_pretrained_backbone=False,
        freeze_batch_norm_2d=cfg.freeze_backbone_bn,
    )
    config.freeze_backbone_batch_norms = False
    config.encoder_in_channels = MAMMO_CLIP_STAGE_CHANNELS
    model = type(coco_model)(config)
    if cfg.drop_path_rate > 0:
        timm_wrapper = model.model.backbone.model
        timm_wrapper._backbone = timm.create_model(
            MAMMO_CLIP_TIMM_NAME, pretrained=False, features_only=True, out_indices=(2, 3, 4),
            drop_path_rate=cfg.drop_path_rate,
        )
        if cfg.freeze_backbone_bn:
            timm_wrapper.freeze_batch_norm_2d()
    _transfer_matching_weights(coco_model, model, skip_prefix="model.backbone.")
    backbone = model.model.backbone.model._backbone
    missing = load_timm_backbone_weights(backbone, mammo_clip_timm_weights(Path(cfg.pretrained_dir)))
    if missing:
        raise RuntimeError(f"Mammo-CLIP backbone weights missing for {len(missing)} tensors, e.g. {missing[:3]}")
    backbone.set_grad_checkpointing(True)
    return model


def _transfer_matching_weights(source: nn.Module, target: nn.Module, skip_prefix: str) -> None:
    target_state = target.state_dict()
    matching = {
        k: v for k, v in source.state_dict().items()
        if not k.startswith(skip_prefix) and k in target_state and v.shape == target_state[k].shape
    }
    target.load_state_dict(matching, strict=False)


def pixel_normalizer(cfg: DetectionConfig):
    if cfg.model_name.startswith((TORCHVISION_PREFIX, ULTRALYTICS_PREFIX)):
        return lambda images: images
    if cfg.backbone == "mammo_clip_b5":
        return lambda images: (images - MAMMO_CLIP_MEAN) / MAMMO_CLIP_STD
    stats = hf_processor_normalization(cfg.model_name)
    if stats is None:
        return lambda images: images
    mean, std = (torch.tensor(values).view(1, -1, 1, 1) for values in stats)
    return lambda images: (images - mean.to(images)) / std.to(images)


def hf_processor_normalization(model_name: str) -> Optional[tuple[list[float], list[float]]]:
    processor = json.loads(Path(hf_hub_download(model_name, "preprocessor_config.json")).read_text())
    if not processor.get("do_normalize"):
        return None
    return processor["image_mean"], processor["image_std"]


CLASS_HEAD_NAMES = ("class_embed", "score_head")


def reset_class_bias_to_focal_prior(model: PreTrainedModel) -> None:
    # HF re-inits new heads with prior 1/(num_labels+1) or 0; DETR-family focal losses expect 0.01 for sparse targets
    bias = -math.log((1 - FOCAL_PRIOR_PROB) / FOCAL_PRIOR_PROB)
    heads = [
        module for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and any(key in name for key in CLASS_HEAD_NAMES)
    ]
    if not heads:
        raise RuntimeError(f"no classification heads found in {type(model).__name__}")
    with torch.no_grad():
        for head in heads:
            head.bias.fill_(bias)


def build_param_groups(model: nn.Module, cfg: DetectionConfig) -> list[dict]:
    groups: dict[tuple[bool, bool], list[nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            is_backbone = "backbone" in name and "fpn" not in name
            key = (is_backbone, param.ndim <= 1)
            groups.setdefault(key, []).append(param)
    return [
        {
            "params": params,
            "lr": cfg.lr * (cfg.backbone_lr_mult if is_backbone else 1.0),
            "weight_decay": 0.0 if is_norm_or_bias else cfg.weight_decay,
        }
        for (is_backbone, is_norm_or_bias), params in groups.items()
    ]


def build_optimizer(model: nn.Module, cfg: DetectionConfig) -> torch.optim.Optimizer:
    groups = build_param_groups(model, cfg)
    summary = [(round(g["lr"], 8), g["weight_decay"], sum(p.numel() for p in g["params"])) for g in groups]
    frozen_bn = sum(1 for m in model.modules() if "FrozenBatchNorm" in type(m).__name__)
    train_bn = sum(
        1 for m in model.modules() if isinstance(m, nn.BatchNorm2d) and m.weight is not None and m.weight.requires_grad
    )
    print(f"optimizer {cfg.optimizer} groups(lr,wd,params)={summary} | bn trainable={train_bn} frozen={frozen_bn} | input={cfg.input_mode}")
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(groups, lr=cfg.lr, momentum=cfg.momentum)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(groups, lr=cfg.lr)
    raise ValueError(f"unknown optimizer {cfg.optimizer}")


def warmup_cosine(total_steps: int, warmup_steps: int, min_ratio: float):
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return factor


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float, ramp_steps: int = 2000) -> None:
        self.module = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = decay
        self.ramp_steps = ramp_steps
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        decay = self.decay * (1 - math.exp(-self.updates / self.ramp_steps))
        for ema_value, value in zip(self.module.state_dict().values(), model.state_dict().values()):
            if ema_value.dtype.is_floating_point:
                ema_value.mul_(decay).add_(value.detach(), alpha=1 - decay)
            else:
                ema_value.copy_(value)


def to_hf_labels(targets: list[dict], canvas_hw: tuple[int, int], device: torch.device) -> list[dict]:
    height, width = canvas_hw
    norm = torch.tensor([width, height, width, height], dtype=torch.float32)
    return [
        {
            "class_labels": t["labels"].to(device),
            "boxes": (box_convert(t["boxes"], "xyxy", "cxcywh") / norm).to(device),
        }
        for t in targets
    ]


@torch.no_grad()
def postprocess(
    logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    canvas_hw: tuple[int, int],
    max_detections: int,
    nms_iou: Optional[float] = None,
) -> list[dict[str, torch.Tensor]]:
    height, width = canvas_hw
    num_classes = logits.shape[-1]
    num_candidates = logits.shape[1] * num_classes if nms_iou else max_detections
    scores, flat_idx = logits.float().sigmoid().flatten(1).topk(num_candidates, dim=1)
    query_idx = flat_idx // num_classes
    boxes = box_convert(pred_boxes.float(), "cxcywh", "xyxy")
    boxes = boxes * boxes.new_tensor([width, height, width, height])
    boxes = boxes.gather(1, query_idx.unsqueeze(-1).expand(-1, -1, 4))
    detections = []
    for b, s, i in zip(boxes, scores, flat_idx):
        labels = i % num_classes
        keep = batched_nms(b, s, labels, nms_iou)[:max_detections] if nms_iou else slice(None)
        detections.append({"boxes": b[keep].cpu(), "scores": s[keep].cpu(), "labels": labels[keep].cpu()})
    return detections


def class_agnostic_nms(detection: dict[str, torch.Tensor], iou: Optional[float]) -> dict[str, torch.Tensor]:
    # boxes of different classes on the same spot suppress each other; the highest-scoring label survives
    if iou is None or not len(detection["boxes"]):
        return detection
    keep = nms(detection["boxes"].float(), detection["scores"].float(), iou)
    return {**detection, **{key: detection[key][keep] for key in ("boxes", "scores", "labels")}}
