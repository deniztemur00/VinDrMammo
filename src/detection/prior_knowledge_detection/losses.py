import torch
from torch import Tensor
from torchvision.models.detection.retinanet import RetinaNetClassificationHead, RetinaNetRegressionHead
from torchvision.ops import generalized_box_iou_loss, sigmoid_focal_loss

from src.detection.torchvision_models import TorchvisionDetector


def anchor_weights(targets_per_image: dict[str, Tensor], matched_idxs: Tensor, dtype: torch.dtype) -> Tensor:
    weights = torch.ones(matched_idxs.shape, dtype=dtype, device=matched_idxs.device)
    foreground = matched_idxs >= 0
    weights[foreground] = targets_per_image["box_weights"][matched_idxs[foreground]].to(dtype)
    return weights


class BoxWeightedClassificationHead(RetinaNetClassificationHead):
    def compute_loss(self, targets, head_outputs, matched_idxs) -> Tensor:
        losses = []
        for targets_per_image, logits, matched in zip(targets, head_outputs["cls_logits"], matched_idxs):
            foreground = matched >= 0
            gt_classes = torch.zeros_like(logits)
            gt_classes[foreground, targets_per_image["labels"][matched[foreground]]] = 1.0
            valid = matched != self.BETWEEN_THRESHOLDS
            per_anchor = sigmoid_focal_loss(logits[valid], gt_classes[valid], reduction="none").sum(dim=1)
            weighted = per_anchor * anchor_weights(targets_per_image, matched, per_anchor.dtype)[valid]
            losses.append(weighted.sum() / max(1, int(foreground.sum())))
        return torch.stack(losses).sum() / len(targets)


class BoxWeightedRegressionHead(RetinaNetRegressionHead):
    def compute_loss(self, targets, head_outputs, anchors, matched_idxs) -> Tensor:
        if self._loss_type != "giou":
            raise ValueError(f"box weighting implemented for giou only, got {self._loss_type}")
        losses = []
        for targets_per_image, regression, anchors_per_image, matched in zip(
            targets, head_outputs["bbox_regression"], anchors, matched_idxs
        ):
            foreground = torch.where(matched >= 0)[0]
            matched_gt = targets_per_image["boxes"][matched[foreground]]
            predicted = self.box_coder.decode_single(regression[foreground], anchors_per_image[foreground])
            per_anchor = generalized_box_iou_loss(predicted, matched_gt, reduction="none", eps=1e-7)
            weighted = per_anchor * targets_per_image["box_weights"][matched[foreground]].to(per_anchor.dtype)
            losses.append(weighted.sum() / max(1, foreground.numel()))
        return torch.stack(losses).sum() / max(1, len(targets))


class BoxWeightedDetector(TorchvisionDetector):
    def _absolute_targets(self, labels: list[dict]) -> list[dict]:
        targets = super()._absolute_targets(labels)
        return [dict(target, box_weights=label["box_weights"]) for target, label in zip(targets, labels)]


def enable_box_weighted_loss(detector: TorchvisionDetector) -> None:
    # class swap only changes compute_loss; parameters, optimizer state and EMA stay valid
    if not detector.arch.startswith("retinanet"):
        raise ValueError(f"box-weighted loss implemented for RetinaNet only, got {detector.arch}")
    detector.__class__ = BoxWeightedDetector
    detector.model.head.classification_head.__class__ = BoxWeightedClassificationHead
    detector.model.head.regression_head.__class__ = BoxWeightedRegressionHead
