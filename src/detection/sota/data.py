from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.ops import box_iou

from src.detection.second_look.crops import crop_windows, cut_crops
from src.detection.data import resolve_image_path
from src.detection.sota.config import SotaConfig


def canonicalize_image_and_boxes(img: np.ndarray, boxes: np.ndarray, laterality: str) -> tuple[np.ndarray, np.ndarray]:
    if laterality != "R":
        return img, boxes
    w = float(img.shape[1])
    out_b = boxes.copy()
    if len(out_b):
        out_b[:, [0, 2]] = w - out_b[:, [2, 0]]
    return np.ascontiguousarray(img[:, ::-1]), out_b


def jitter_boxes(boxes: np.ndarray, rng: np.random.Generator, copies: int = 2) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    rep = np.repeat(boxes, copies, axis=0)
    bw = np.maximum(rep[:, 2] - rep[:, 0], 4.0)
    bh = np.maximum(rep[:, 3] - rep[:, 1], 4.0)
    cx = (rep[:, 0] + rep[:, 2]) * 0.5 + rng.uniform(-0.20, 0.20, size=len(rep)) * bw
    cy = (rep[:, 1] + rep[:, 3]) * 0.5 + rng.uniform(-0.20, 0.20, size=len(rep)) * bh
    log_s = math.log(1.25)
    nw = bw * np.exp(rng.uniform(-log_s, log_s, size=len(rep)))
    nh = bh * np.exp(rng.uniform(-log_s, log_s, size=len(rep)))
    return np.stack([cx - nw * 0.5, cy - nh * 0.5, cx + nw * 0.5, cy + nh * 0.5], axis=1).astype(np.float32)


def sample_easy_tissue_boxes(
    img: np.ndarray, mm_per_px: float, gt_side_mm: np.ndarray, count: int, rng: np.random.Generator
) -> np.ndarray:
    if count <= 0:
        return np.zeros((0, 4), dtype=np.float32)
    stride = 16
    ys, xs = np.nonzero(img[::stride, ::stride] > 10)
    if len(xs) == 0:
        xs = np.array([img.shape[1] // (2 * stride)])
        ys = np.array([img.shape[0] // (2 * stride)])
    pick = rng.integers(0, len(xs), size=count)
    cx = xs[pick].astype(np.float32) * stride + stride * 0.5
    cy = ys[pick].astype(np.float32) * stride + stride * 0.5
    sides = gt_side_mm[rng.integers(0, len(gt_side_mm), size=count)] / mm_per_px
    aspect = np.exp(rng.uniform(-0.3, 0.3, size=count)).astype(np.float32)
    hw, hh = sides * 0.5, sides * aspect * 0.5
    return np.stack([cx - hw, cy - hh, cx + hw, cy + hh], axis=1).astype(np.float32)


def compute_gt_side_mm(records: pd.DataFrame, spacing: dict[str, float]) -> np.ndarray:
    sides = []
    for rec in records.itertuples(index=False):
        if len(rec.boxes) == 0:
            continue
        mm = float(spacing.get(rec.image_id, 0.085))
        s = np.maximum(rec.boxes[:, 2] - rec.boxes[:, 0], rec.boxes[:, 3] - rec.boxes[:, 1]) * mm
        sides.append(s)
    return np.concatenate(sides).astype(np.float32)


def assign_roi_targets(
    rois: np.ndarray,
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    num_classes: int,
    positive_iou: float = 0.5,
    negative_iou: float = 0.3,
    multilabel_iou: float = 0.4,
    image_birads: str = "",
    birads2_obj_weight: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_r = len(rois)
    y_obj = np.zeros(n_r, dtype=np.float32)
    y_cls = np.zeros((n_r, num_classes), dtype=np.float32)
    if len(gt_boxes) > 0:
        ious = box_iou(torch.from_numpy(rois), torch.from_numpy(gt_boxes)).numpy()
        mx = ious.max(axis=1)
        y_obj[:] = -1.0
        y_obj[mx >= positive_iou] = 1.0
        y_obj[mx < negative_iou] = 0.0
        for k in range(n_r):
            if y_obj[k] == 1.0:
                for h in np.flatnonzero(ious[k] >= multilabel_iou):
                    y_cls[k, gt_labels[h]] = 1.0
        obj_w = np.ones(n_r, dtype=np.float32)
    else:
        # Training-only BI-RADS-2 hard-negative upweighting; ambiguous ~is_positive BI-RADS 3-5 masked
        if image_birads == "BI-RADS 2":
            obj_w = np.full(n_r, birads2_obj_weight, dtype=np.float32)
        elif image_birads == "BI-RADS 1":
            obj_w = np.ones(n_r, dtype=np.float32)
        else:
            obj_w = np.zeros(n_r, dtype=np.float32)
    return y_obj, y_cls, obj_w


def sync_augment_crops(tight: Tensor, wide: Tensor, rng: np.random.Generator) -> tuple[Tensor, Tensor]:
    n, _, h, w = tight.shape
    out_t, out_w = tight.clone(), wide.clone()
    for i in range(n):
        t_i, w_i = out_t[i], out_w[i]
        if rng.random() < 0.5:
            t_i = torch.flip(t_i, dims=[1])
            w_i = torch.flip(w_i, dims=[1])
        if rng.random() < 0.5:
            angle = math.radians(float(rng.uniform(-12.0, 12.0)))
            ca, sa = math.cos(angle), math.sin(angle)
            theta = torch.tensor([[[ca, -sa, 0.0], [sa, ca, 0.0]]], dtype=torch.float32)
            grid = F.affine_grid(theta, (1, 1, h, w), align_corners=False)
            t_i = F.grid_sample(t_i[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
            w_i = F.grid_sample(w_i[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
        if rng.random() < 0.5:
            gamma = float(rng.uniform(0.82, 1.22))
            t_i = t_i.clamp(1e-5, 1.0).pow(gamma)
            w_i = w_i.clamp(1e-5, 1.0).pow(gamma)
        if rng.random() < 0.5:
            alpha = float(rng.uniform(0.90, 1.10))
            beta = float(rng.uniform(-0.06, 0.06))
            t_i = (t_i * alpha + beta).clamp(0.0, 1.0)
            w_i = (w_i * alpha + beta).clamp(0.0, 1.0)
        out_t[i], out_w[i] = t_i, w_i
    return out_t, out_w


def cut_dual_native_crops(
    native_gray_u8: np.ndarray, boxes_canon: np.ndarray, mm_per_px: float, cfg: SotaConfig, device: torch.device | None = None
) -> tuple[Tensor, Tensor]:
    native = torch.from_numpy(native_gray_u8)[None, None].float().div_(255.0)
    rois_t = torch.from_numpy(boxes_canon.astype(np.float32))
    if device is not None:
        native = native.to(device)
        rois_t = rois_t.to(device)
    w_tight = crop_windows(rois_t, mm_per_px, cfg.tight_context, cfg.tight_min_mm)
    w_wide = crop_windows(rois_t, mm_per_px, cfg.wide_context, cfg.wide_min_mm)
    return cut_crops(native, [w_tight], cfg.crop_size), cut_crops(native, [w_wide], cfg.crop_size)


class DualContextRoiDataset(Dataset):
    def __init__(
        self,
        records: pd.DataFrame,
        proposals: dict[str, dict[str, np.ndarray]],
        spacing: dict[str, float],
        birads_map: dict[str, str],
        gt_side_mm: np.ndarray,
        cfg: SotaConfig,
        augment: bool = True,
    ) -> None:
        self.records = records.reset_index(drop=True)
        self.proposals = proposals
        self.spacing = spacing
        self.birads_map = birads_map
        self.gt_side_mm = gt_side_mm
        self.cfg = cfg
        self.image_root = Path(cfg.image_root)
        self.num_classes = len(cfg.class_names)
        self.augment = augment
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        cfg = self.cfg
        rec = self.records.iloc[idx]
        rng = np.random.default_rng(cfg.seed + self.epoch * 100003 + idx)
        img_path = resolve_image_path(rec, self.image_root)
        raw = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise FileNotFoundError(f"Missing PNG {img_path}")
        mm = float(self.spacing.get(rec.image_id, 0.085))
        gt_b = rec.boxes.astype(np.float32)
        gt_l = rec.labels.astype(np.int64)
        prop_b = self.proposals[rec.image_id]["boxes"].astype(np.float32)
        prop_s = self.proposals[rec.image_id]["scores"].astype(np.float32)

        img, gt_b = canonicalize_image_and_boxes(raw, gt_b, rec.laterality)
        _, prop_b = canonicalize_image_and_boxes(raw, prop_b, rec.laterality)
        h_img, w_img = img.shape

        if len(gt_b) > 0:
            _, uniq_idx = np.unique(np.round(gt_b, 1), axis=0, return_index=True)
            uniq_gt = gt_b[np.sort(uniq_idx)]
            jit = jitter_boxes(uniq_gt, rng, copies=2)
            matched = np.zeros((0, 4), dtype=np.float32)
            if len(prop_b) > 0:
                ious = box_iou(torch.from_numpy(uniq_gt), torch.from_numpy(prop_b)).numpy()
                best_i = ious.argmax(axis=1)
                best_v = ious[np.arange(len(uniq_gt)), best_i]
                if (best_v >= cfg.positive_iou).any():
                    matched = prop_b[best_i[best_v >= cfg.positive_iou]]
            pos_pool = np.concatenate([jit, matched], axis=0) if len(matched) else jit
            if len(pos_pool) > cfg.max_positives_per_image:
                pos_pool = pos_pool[rng.choice(len(pos_pool), cfg.max_positives_per_image, replace=False)]

            hard = np.zeros((0, 4), dtype=np.float32)
            if len(prop_b) > 0:
                bg_mask = box_iou(torch.from_numpy(prop_b), torch.from_numpy(gt_b)).amax(dim=1).numpy() < cfg.negative_iou
                bg_b, bg_s = prop_b[bg_mask], prop_s[bg_mask]
                if len(bg_b) > 0:
                    top_p = np.argsort(-bg_s)[: cfg.hard_pool]
                    pick = top_p[rng.choice(len(top_p), min(cfg.hard_negatives_positive_image, len(top_p)), replace=False)]
                    hard = bg_b[pick]
            n_easy = max(0, cfg.rois_positive_image - len(pos_pool) - len(hard))
            easy = sample_easy_tissue_boxes(img, mm, self.gt_side_mm, n_easy, rng)
            rois = np.concatenate([pos_pool, hard, easy], axis=0)
        else:
            hard = np.zeros((0, 4), dtype=np.float32)
            if len(prop_b) > 0:
                top_p = np.argsort(-prop_s)[: cfg.hard_pool]
                pick = top_p[rng.choice(len(top_p), min(cfg.hard_negatives_normal_image, len(top_p)), replace=False)]
                hard = prop_b[pick]
            n_easy = max(0, cfg.rois_normal_image - len(hard))
            easy = sample_easy_tissue_boxes(img, mm, self.gt_side_mm, n_easy, rng)
            rois = np.concatenate([hard, easy], axis=0)

        rois[:, [0, 2]] = np.clip(rois[:, [0, 2]], 0.0, float(w_img))
        rois[:, [1, 3]] = np.clip(rois[:, [1, 3]], 0.0, float(h_img))

        y_obj, y_cls, obj_w = assign_roi_targets(
            rois, gt_b, gt_l, self.num_classes,
            cfg.positive_iou, cfg.negative_iou, cfg.multilabel_iou,
            self.birads_map.get(rec.image_id, ""), cfg.birads2_obj_weight,
        )
        c_tight, c_wide = cut_dual_native_crops(img, rois, mm, cfg)
        if self.augment:
            c_tight, c_wide = sync_augment_crops(c_tight, c_wide, rng)

        return {
            "tight": c_tight,
            "wide": c_wide,
            "y_obj": torch.from_numpy(y_obj),
            "y_cls": torch.from_numpy(y_cls),
            "obj_w": torch.from_numpy(obj_w),
        }


def collate_rois(batch: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    return {k: torch.cat([b[k] for b in batch], dim=0) for k in batch[0]}
