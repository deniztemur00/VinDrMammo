import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions import StudentT
from torchvision.models.detection.image_list import ImageList
from torchvision.ops import MultiScaleRoIAlign, box_iou, sigmoid_focal_loss

from src.detection.four_view_prior.config import CONTRALATERAL, IPSILATERAL, FourViewConfig
from src.detection.four_view_prior.model import FourViewDetector

SLOTS_PER_STUDY = 4
CC_SLOTS = (0, 2)
FPN_LEVELS = ["0", "1", "2"]
ROI_SIZE = 7
GEOMETRY_DIM = 6
POSITIVE_IOU = 0.5
NEGATIVE_IOU = 0.4
EPS = 1e-4
MAX_DELTA = 4.0


class StudentTBias(nn.Module):
    def __init__(self, scale_mm: float, nu: float, loc_mm: float = 0.0) -> None:
        super().__init__()
        self.loc = nn.Parameter(torch.tensor(loc_mm))
        self.log_scale = nn.Parameter(torch.tensor(math.log(scale_mm)))
        self.log_nu_minus_one = nn.Parameter(torch.tensor(math.log(nu - 1.0)))

    def forward(self, difference_mm: Tensor, loc_sign: float = 1.0) -> Tensor:
        distribution = StudentT(1.0 + self.log_nu_minus_one.exp(), loc_sign * self.loc, self.log_scale.exp())
        return distribution.log_prob(difference_mm.float())

    def describe(self) -> dict[str, float]:
        return {"loc_mm": self.loc.item(), "scale_mm": self.log_scale.exp().item(), "nu": 1 + self.log_nu_minus_one.exp().item()}


class CandidateEncoder(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.pool = MultiScaleRoIAlign(FPN_LEVELS, ROI_SIZE, sampling_ratio=2)
        self.mlp = nn.Sequential(
            nn.Flatten(), nn.Linear(256 * ROI_SIZE * ROI_SIZE, 2 * dim), nn.ReLU(inplace=True),
            nn.Linear(2 * dim, dim), nn.ReLU(inplace=True),
        )

    def forward(self, features: dict[str, Tensor], boxes: list[Tensor], image_sizes: list[tuple[int, int]]) -> Tensor:
        return self.mlp(self.pool(features, boxes, image_sizes))


class CrossViewAttention(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.query, self.key, self.value = (nn.Linear(dim, dim) for _ in range(3))
        self.null_value = nn.Parameter(torch.zeros(dim))
        self.null_gate = nn.Sequential(nn.Linear(GEOMETRY_DIM, 32), nn.ReLU(inplace=True), nn.Linear(32, 1))
        self.scale = dim**-0.5

    def forward(self, own: Tensor, own_geometry: Tensor, other: Tensor | None, bias: Tensor | None) -> tuple[Tensor, Tensor]:
        null_logit = self.null_gate(own_geometry)
        if other is None or not len(other):
            return self.null_value.expand(len(own), -1), torch.ones(len(own), device=own.device)
        logits = self.query(own) @ self.key(other).T * self.scale + bias
        weights = torch.softmax(torch.cat([null_logit, logits], dim=1), dim=1)
        context = weights[:, :1] * self.null_value + weights[:, 1:] @ self.value(other)
        return context, weights[:, 0]


class ROIRefiner(nn.Module):
    def __init__(self, cfg: FourViewConfig) -> None:
        super().__init__()
        dim = cfg.roi_dim
        self.encoder = CandidateEncoder(dim)
        self.geometry = nn.Sequential(nn.Linear(GEOMETRY_DIM, dim), nn.ReLU(inplace=True))
        self.ipsilateral = CrossViewAttention(dim)
        self.contralateral = CrossViewAttention(dim)
        self.ipsilateral_bias = StudentTBias(cfg.init_sigma_mm, cfg.init_nu, loc_mm=cfg.init_mu_mm)
        self.contralateral_bias = StudentTBias(cfg.contra_scale_mm, cfg.init_nu)
        self.head = nn.Sequential(nn.LayerNorm(4 * dim), nn.Linear(4 * dim, dim), nn.ReLU(inplace=True), nn.Linear(dim, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, embeddings: list[Tensor], geometry: list[Tensor], positions_mm: list[Tensor], usable: Tensor) -> tuple[list[Tensor], list[Tensor]]:
        deltas, null_weights = [], []
        for image, (own, own_geometry) in enumerate(zip(embeddings, geometry)):
            if not usable[image]:
                deltas.append(own.new_zeros(len(own)))
                null_weights.append(own.new_ones(len(own)))
                continue
            study, slot = divmod(image, SLOTS_PER_STUDY)
            partner = study * SLOTS_PER_STUDY + IPSILATERAL[slot]
            mirror = study * SLOTS_PER_STUDY + CONTRALATERAL[slot]
            ipsi, ipsi_null = self.ipsilateral(own, own_geometry, *self._partner(
                embeddings, usable, partner, lambda: self._radial_bias(positions_mm[image], positions_mm[partner], slot)))
            contra, _ = self.contralateral(own, own_geometry, *self._partner(
                embeddings, usable, mirror, lambda: self._position_bias(positions_mm[image], positions_mm[mirror])))
            fused = torch.cat([own, self.geometry(own_geometry), ipsi, contra], dim=1)
            # bounded correction: the fusion can change a box's odds by at most e^MAX_DELTA either way
            deltas.append(MAX_DELTA * torch.tanh(self.head(fused).squeeze(1) / MAX_DELTA))
            null_weights.append(ipsi_null)
        return deltas, null_weights

    @staticmethod
    def _partner(embeddings, usable, index, bias_fn):
        if not usable[index] or not len(embeddings[index]):
            return None, None
        return embeddings[index], bias_fn()

    def _radial_bias(self, own_mm: Tensor, other_mm: Tensor, slot: int) -> Tensor:
        # mu is the CC-minus-MLO offset of the nipple distance; its sign flips when the query is the MLO view
        gap = own_mm[:, 2:3] - other_mm[:, 2][None, :]
        return self.ipsilateral_bias(gap, loc_sign=1.0 if slot in CC_SLOTS else -1.0)

    def _position_bias(self, own_mm: Tensor, other_mm: Tensor) -> Tensor:
        return self.contralateral_bias(torch.cdist(own_mm[:, :2].float(), other_mm[:, :2].float()))


def candidate_geometry(boxes: Tensor, nipple: Tensor, mm_per_px: Tensor, is_cc: bool) -> tuple[Tensor, Tensor]:
    centre = (boxes[:, :2] + boxes[:, 2:]) / 2
    offset_mm = (centre - nipple) * mm_per_px
    radius_mm = offset_mm.norm(dim=1, keepdim=True)
    size_mm = (boxes[:, 2:] - boxes[:, :2]) * mm_per_px
    positions = torch.cat([offset_mm, radius_mm], dim=1)
    features = torch.cat([offset_mm / 100, radius_mm / 100, size_mm / 50, torch.full_like(radius_mm, float(is_cc))], dim=1)
    return features, positions


class ROIFusionDetector(FourViewDetector):
    def __init__(self, arch: str, num_classes: int, canvas_hw: tuple[int, int], pretrained: bool, cfg: FourViewConfig) -> None:
        super().__init__(arch, num_classes, canvas_hw, pretrained, cfg)
        self.refiner = ROIRefiner(cfg)

    def forward(self, pixel_values: Tensor, labels: list[dict], geometry: dict[str, Tensor]) -> SimpleNamespace:
        retinanet = self.model
        images, targets = retinanet.transform(list(pixel_values), self._absolute_targets(labels))
        features = retinanet.backbone(images.tensors)
        levels = list(features.values())
        keep = geometry["present"].nonzero().flatten().tolist()
        subset = ImageList(images.tensors[keep], [images.image_sizes[i] for i in keep])
        kept_levels = [level[keep] for level in levels]
        head_outputs = retinanet.head(kept_levels)
        anchors = retinanet.anchor_generator(subset, kept_levels)
        losses = retinanet.compute_loss([targets[i] for i in keep], head_outputs, anchors)

        candidates = self._expand(self._candidates(head_outputs, anchors, kept_levels, subset.image_sizes), keep, len(levels[0]))
        refined, null_weights = self._refine(features, images.image_sizes, candidates, geometry)
        losses["roi_refine"] = self.cfg.roi_loss_weight * self._refine_loss(refined, candidates, targets, keep)
        losses["roi_null_weight"] = torch.cat(null_weights).float().mean().detach()
        return SimpleNamespace(loss=sum(v for k, v in losses.items() if k != "roi_null_weight"), loss_dict=losses)

    @torch.no_grad()
    def predict(self, pixel_values: Tensor, geometry: dict[str, Tensor]) -> list[dict[str, Tensor]]:
        retinanet = self.model
        original_sizes = [tuple(image.shape[-2:]) for image in pixel_values]
        images, _ = retinanet.transform(list(pixel_values))
        features = retinanet.backbone(images.tensors)
        levels = list(features.values())
        head_outputs = retinanet.head(levels)
        anchors = retinanet.anchor_generator(images, levels)
        candidates = self._candidates(head_outputs, anchors, levels, images.image_sizes)
        refined, _ = self._refine(features, images.image_sizes, candidates, geometry)
        detections = [
            {"boxes": c["boxes"], "scores": torch.sigmoid(logits), "labels": c["labels"]}
            for c, logits in zip(candidates, refined)
        ]
        detections = retinanet.transform.postprocess(detections, images.image_sizes, original_sizes)
        return [self._foreground(d) for d in detections]

    @torch.no_grad()
    def _candidates(self, head_outputs, anchors, levels, image_sizes) -> list[dict[str, Tensor]]:
        per_level = [level.size(2) * level.size(3) for level in levels]
        num_anchors = head_outputs["cls_logits"].size(1) // sum(per_level)
        sizes = [count * num_anchors for count in per_level]
        split_outputs = {key: list(value.split(sizes, dim=1)) for key, value in head_outputs.items()}
        split_anchors = [list(a.split(sizes)) for a in anchors]
        detections = self.model.postprocess_detections(split_outputs, split_anchors, image_sizes)
        # torchvision scores the never-trained background slot 0 too; those boxes are not candidates
        return [{k: v[d["labels"] > 0].detach() for k, v in d.items()} for d in detections]

    @staticmethod
    def _expand(candidates: list[dict], keep: list[int], total: int) -> list[dict]:
        empty = {"boxes": torch.zeros((0, 4)), "scores": torch.zeros(0), "labels": torch.zeros(0, dtype=torch.int64)}
        full = [None] * total
        for index, candidate in zip(keep, candidates):
            full[index] = candidate
        device = candidates[0]["boxes"].device
        return [c if c is not None else {k: v.to(device) for k, v in empty.items()} for c in full]

    def _refine(self, features, image_sizes, candidates, geometry) -> tuple[list[Tensor], list[Tensor]]:
        boxes = [c["boxes"] for c in candidates]
        embeddings = list(self.refiner.encoder(features, boxes, image_sizes).split([len(b) for b in boxes]))
        base_logits = [torch.logit(c["scores"].clamp(EPS, 1 - EPS)) for c in candidates]
        geometry_features, positions = zip(*[
            candidate_geometry(b, geometry["nipples"][i], geometry["mm_per_px"][i], (i % SLOTS_PER_STUDY) in CC_SLOTS)
            for i, b in enumerate(boxes)
        ])
        deltas, null_weights = self.refiner(embeddings, list(geometry_features), list(positions), geometry["usable"])
        return [base + delta.float() for base, delta in zip(base_logits, deltas)], null_weights

    def _refine_loss(self, refined, candidates, targets, keep) -> Tensor:
        losses, positives = [], 0
        for index in keep:
            logits, boxes, gt = refined[index], candidates[index]["boxes"], targets[index]["boxes"]
            if not len(boxes):
                continue
            label = torch.zeros_like(logits)
            valid = torch.ones_like(logits, dtype=torch.bool)
            if len(gt):
                best_iou = box_iou(boxes, gt).max(dim=1).values
                label = (best_iou >= POSITIVE_IOU).float()
                valid = (best_iou >= POSITIVE_IOU) | (best_iou < NEGATIVE_IOU)
            positives += int(label[valid].sum())
            losses.append(sigmoid_focal_loss(logits[valid], label[valid], reduction="sum"))
        if not losses:
            return refined[keep[0]].sum() * 0.0
        return torch.stack(losses).sum() / max(1, positives)
