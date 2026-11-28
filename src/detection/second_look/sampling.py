import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torchvision.ops import box_iou

from src.detection.second_look.config import SecondLookConfig
from src.detection.second_look.crops import native_to_canvas

JITTERED, PROPOSAL_POSITIVE, HARD_NEGATIVE, EASY_NEGATIVE = range(4)
KIND_NAMES = ("jittered_gt", "proposal_positive", "hard_negative", "easy_negative")
IGNORE = -1.0
EASY_ASPECT_LOG_RANGE = 0.3


@dataclass
class SampledRois:
    boxes: Tensor
    labels: Tensor
    kinds: Tensor


def uniform(shape: tuple[int, ...], low: float, high: float, device: torch.device) -> Tensor:
    return torch.rand(shape, device=device) * (high - low) + low


class RoiSampler:
    def __init__(self, cfg: SecondLookConfig, gt_side_mm: Tensor) -> None:
        self.cfg = cfg
        self.gt_side_mm = gt_side_mm

    def __call__(
        self, proposals: Tensor, scores: Tensor, gt: Tensor, native: Tensor, native_scale: Tensor, mm_per_px: float
    ) -> SampledRois:
        cfg = self.cfg
        positives, positive_kinds = self._positives(proposals, gt)
        num_hard = cfg.hard_negatives_positive_image if len(gt) else cfg.hard_negatives_normal_image
        hard = self._hard_negatives(proposals, scores, gt, num_hard)
        num_easy = cfg.rois_per_image - len(positives) - len(hard)
        easy = self._easy_negatives(native, native_scale, mm_per_px, num_easy)
        boxes = torch.cat([positives, hard, easy])
        kinds = torch.cat([
            positive_kinds,
            torch.full((len(hard),), HARD_NEGATIVE, device=boxes.device),
            torch.full((len(easy),), EASY_NEGATIVE, device=boxes.device),
        ])
        return SampledRois(boxes, self.iou_labels(boxes, gt), kinds)

    def iou_labels(self, boxes: Tensor, gt: Tensor) -> Tensor:
        if not len(gt):
            return boxes.new_zeros(len(boxes))
        best = box_iou(boxes, gt).amax(dim=1)
        labels = torch.full_like(best, IGNORE)
        labels[best >= self.cfg.positive_iou] = 1.0
        labels[best < self.cfg.negative_iou] = 0.0
        return labels

    def _positives(self, proposals: Tensor, gt: Tensor) -> tuple[Tensor, Tensor]:
        if not len(gt):
            return proposals.new_zeros((0, 4)), proposals.new_zeros(0, dtype=torch.long)
        jittered = self._jitter(gt.repeat_interleave(self.cfg.jitter_per_gt, dim=0))
        matched = self._best_matching_proposals(proposals, gt)
        boxes = torch.cat([jittered, matched])
        kinds = torch.cat([
            torch.full((len(jittered),), JITTERED, device=gt.device),
            torch.full((len(matched),), PROPOSAL_POSITIVE, device=gt.device),
        ])
        keep = torch.randperm(len(boxes), device=gt.device)[: self.cfg.max_positives]
        return boxes[keep], kinds[keep]

    def _jitter(self, boxes: Tensor) -> Tensor:
        size = boxes[:, 2:] - boxes[:, :2]
        centre = (boxes[:, :2] + boxes[:, 2:]) / 2
        shift = self.cfg.jitter_shift
        centre = centre + uniform(centre.shape, -shift, shift, boxes.device) * size
        log_scale = math.log(self.cfg.jitter_scale)
        size = size * uniform(size.shape, -log_scale, log_scale, boxes.device).exp()
        return torch.cat([centre - size / 2, centre + size / 2], dim=1)

    def _best_matching_proposals(self, proposals: Tensor, gt: Tensor) -> Tensor:
        if not len(proposals):
            return proposals.new_zeros((0, 4))
        best_iou, best_index = box_iou(gt, proposals).max(dim=1)
        return proposals[best_index[best_iou >= self.cfg.positive_iou]]

    def _hard_negatives(self, proposals: Tensor, scores: Tensor, gt: Tensor, count: int) -> Tensor:
        if len(gt) and len(proposals):
            background = box_iou(proposals, gt).amax(dim=1) < self.cfg.negative_iou
            proposals, scores = proposals[background], scores[background]
        pool = scores.argsort(descending=True)[: self.cfg.hard_pool]
        return proposals[pool[torch.randperm(len(pool), device=pool.device)[:count]]]

    def _easy_negatives(self, native: Tensor, native_scale: Tensor, mm_per_px: float, count: int) -> Tensor:
        if count <= 0:
            return native_scale.new_zeros((0, 4))
        stride = self.cfg.tissue_stride
        tissue = (native[::stride, ::stride] > self.cfg.tissue_threshold).nonzero().float()
        if not len(tissue):
            tissue = torch.tensor([[native.shape[0] / 2 / stride, native.shape[1] / 2 / stride]], device=native.device)
        picked = tissue[torch.randint(len(tissue), (count,), device=native.device)]
        centre = picked.flip(1) * stride + stride / 2
        side = self.gt_side_mm[torch.randint(len(self.gt_side_mm), (count,), device=native.device)] / mm_per_px
        aspect = uniform((count,), -EASY_ASPECT_LOG_RANGE, EASY_ASPECT_LOG_RANGE, native.device).exp()
        half = torch.stack([side, side * aspect], dim=1) / 2
        return native_to_canvas(torch.cat([centre - half, centre + half], dim=1), native_scale)
