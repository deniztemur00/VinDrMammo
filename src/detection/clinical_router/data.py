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

from src.detection.clinical_router.config import ClinicalRouterConfig, DENSITY_NAMES
from src.detection.data import resolve_image_path
from src.detection.sota.data import (
    assign_roi_targets,
    canonicalize_image_and_boxes,
    cut_dual_native_crops,
    jitter_boxes,
    sample_easy_tissue_boxes,
    sync_augment_crops,
)

DENSITY_TO_IDX = {name: i for i, name in enumerate(DENSITY_NAMES)}

FBIRADS_ORDINAL: dict[str, tuple[int, int, int, int]] = {
    "BI-RADS 3": (0, 0, 0, 0),
    "BI-RADS 4A": (1, 0, 0, 0),
    "BI-RADS 4B": (1, 1, 0, 0),
    "BI-RADS 4C": (1, 1, 1, 0),
    "BI-RADS 5": (1, 1, 1, 1),
    "BI-RADS 4": (1, -1, -1, 0),
}


def load_clinical_metadata(
    csv_path: str | Path, positioning_csv: str | Path
) -> dict[str, dict]:
    df = pd.read_csv(csv_path, low_memory=False)
    imgs = df.drop_duplicates("image_id")

    birads_map = imgs.set_index("image_id")["breast_birads"].fillna("").astype(str).to_dict()
    density_map = {
        iid: DENSITY_TO_IDX.get(str(val), -1)
        for iid, val in zip(imgs["image_id"], imgs["breast_density"])
    }

    pos_df = pd.read_csv(positioning_csv, low_memory=False)
    pos_qc_map = {
        iid: 1 if (grp == "Bad").any() else 0
        for iid, grp in pos_df.groupby("SOPInstanceUID")["qualitativeLabel"]
    }

    box_meta: dict[str, list[tuple[np.ndarray, np.ndarray, int]]] = {}
    les = df[df["lesion_type"].notna() & (df["lesion_type"] != "No Finding")]
    for iid, grp in les.groupby("image_id", sort=False):
        entries = []
        for r in grp.itertuples(index=False):
            b = np.array([float(r.crp_xmin), float(r.crp_ymin), float(r.crp_xmax), float(r.crp_ymax)], dtype=np.float32)
            fb = str(r.finding_birads) if pd.notna(r.finding_birads) else ""
            ord_v = np.array(FBIRADS_ORDINAL.get(fb, (-1, -1, -1, -1)), dtype=np.float32)
            pa = str(r.pathology) if pd.notna(r.pathology) else ""
            path_y = 1 if pa == "Malignant" else (0 if pa == "Benign" else -1)
            entries.append((b, ord_v, path_y))
        box_meta[str(iid)] = entries

    return {
        "birads_map": birads_map,
        "density_map": density_map,
        "pos_qc_map": pos_qc_map,
        "box_meta": box_meta,
    }


def make_global_square_crop(img_canon: np.ndarray, crop_size: int) -> Tensor:
    h, w = img_canon.shape
    side = max(h, w)
    sq = np.zeros((side, side), dtype=np.uint8)
    sq[:h, :w] = img_canon
    resized = cv2.resize(sq, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(resized)[None].float().div_(255.0)


def augment_global_crop(g: Tensor, rng: np.random.Generator) -> Tensor:
    out = g.clone()
    _, h, w = out.shape
    if rng.random() < 0.5:
        angle = math.radians(float(rng.uniform(-8.0, 8.0)))
        ca, sa = math.cos(angle), math.sin(angle)
        theta = torch.tensor([[[ca, -sa, 0.0], [sa, ca, 0.0]]], dtype=torch.float32)
        grid = F.affine_grid(theta, (1, 1, h, w), align_corners=False)
        out = F.grid_sample(out[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    if rng.random() < 0.5:
        gamma = float(rng.uniform(0.85, 1.18))
        out = out.clamp(1e-5, 1.0).pow(gamma)
    if rng.random() < 0.5:
        alpha = float(rng.uniform(0.90, 1.10))
        beta = float(rng.uniform(-0.05, 0.05))
        out = (out * alpha + beta).clamp(0.0, 1.0)
    return out


def match_gt_box_metadata(
    gt_boxes_orig: np.ndarray,
    entries: list[tuple[np.ndarray, np.ndarray, int]],
) -> tuple[np.ndarray, np.ndarray]:
    n = len(gt_boxes_orig)
    fb_arr = np.full((n, 4), -1.0, dtype=np.float32)
    pa_arr = np.full((n,), -1.0, dtype=np.float32)
    if n == 0 or not entries:
        return fb_arr, pa_arr
    m_boxes = np.stack([e[0] for e in entries], axis=0)
    ious = box_iou(torch.from_numpy(gt_boxes_orig), torch.from_numpy(m_boxes)).numpy()
    for i in range(n):
        best = int(ious[i].argmax())
        if ious[i, best] >= 0.90:
            fb_arr[i] = entries[best][1]
            pa_arr[i] = float(entries[best][2])
    return fb_arr, pa_arr


def assign_mt_roi_targets(
    rois: np.ndarray,
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    gt_fbirads: np.ndarray,
    gt_path: np.ndarray,
    num_classes: int,
    positive_iou: float,
    negative_iou: float,
    multilabel_iou: float,
    image_birads: str,
    birads2_obj_weight: float,
) -> dict[str, np.ndarray]:
    y_obj, y_cls, obj_w = assign_roi_targets(
        rois, gt_boxes, gt_labels, num_classes,
        positive_iou, negative_iou, multilabel_iou,
        image_birads, birads2_obj_weight,
    )
    n_r = len(rois)
    y_b45 = np.full(n_r, -1.0, dtype=np.float32)
    b45_w = np.zeros(n_r, dtype=np.float32)
    y_fb = np.full((n_r, 4), -1.0, dtype=np.float32)
    y_path = np.full(n_r, -1.0, dtype=np.float32)

    neg_m = y_obj == 0.0
    y_b45[neg_m] = 0.0
    b45_w[neg_m] = obj_w[neg_m]

    if len(gt_boxes) > 0:
        ious = box_iou(torch.from_numpy(rois), torch.from_numpy(gt_boxes)).numpy()
        for k in range(n_r):
            if y_obj[k] != 1.0:
                continue
            hits = np.flatnonzero(ious[k] >= multilabel_iou)
            if len(hits) == 0:
                hits = np.array([int(ious[k].argmax())])
            # Combine co-located boxes by max suspicion
            fb_h = gt_fbirads[hits]
            for t in range(4):
                valid_t = fb_h[:, t] >= 0
                if valid_t.any():
                    y_fb[k, t] = float(fb_h[valid_t, t].max())
            if y_fb[k, 0] >= 0:
                y_b45[k] = y_fb[k, 0]
                b45_w[k] = 1.5 if y_b45[k] > 0.5 else 1.0
            pa_h = gt_path[hits]
            valid_p = pa_h >= 0
            if valid_p.any():
                y_path[k] = float(pa_h[valid_p].max())

    return {
        "y_obj": y_obj,
        "y_cls": y_cls,
        "obj_w": obj_w,
        "y_b45": y_b45,
        "b45_w": b45_w,
        "y_fb": y_fb,
        "y_path": y_path,
    }


class ClinicalRouterDataset(Dataset):
    def __init__(
        self,
        records: pd.DataFrame,
        proposals: dict[str, dict[str, np.ndarray]],
        spacing: dict[str, float],
        meta: dict[str, dict],
        gt_side_mm: np.ndarray,
        cfg: ClinicalRouterConfig,
        augment: bool = True,
    ) -> None:
        self.records = records.reset_index(drop=True)
        self.proposals = proposals
        self.spacing = spacing
        self.birads_map = meta["birads_map"]
        self.density_map = meta["density_map"]
        self.pos_qc_map = meta["pos_qc_map"]
        self.box_meta = meta["box_meta"]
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
        gt_b_orig = rec.boxes.astype(np.float32)
        gt_l = rec.labels.astype(np.int64)
        gt_fb, gt_pa = match_gt_box_metadata(gt_b_orig, self.box_meta.get(rec.image_id, []))

        prop_b = self.proposals[rec.image_id]["boxes"].astype(np.float32)
        prop_s = self.proposals[rec.image_id]["scores"].astype(np.float32)

        img, gt_b = canonicalize_image_and_boxes(raw, gt_b_orig, rec.laterality)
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

        tgt = assign_mt_roi_targets(
            rois, gt_b, gt_l, gt_fb, gt_pa, self.num_classes,
            cfg.positive_iou, cfg.negative_iou, cfg.multilabel_iou,
            self.birads_map.get(rec.image_id, ""), cfg.birads2_obj_weight,
        )
        c_tight, c_wide = cut_dual_native_crops(img, rois, mm, cfg)
        if self.augment:
            c_tight, c_wide = sync_augment_crops(c_tight, c_wide, rng)

        g_crop = make_global_square_crop(img, cfg.crop_size)
        if self.augment:
            g_crop = augment_global_crop(g_crop, rng)

        y_dens = int(self.density_map.get(rec.image_id, -1))
        y_pos = int(self.pos_qc_map.get(rec.image_id, -1)) if rec.view_position == "MLO" else -1

        return {
            "tight": c_tight,
            "wide": c_wide,
            "global_img": g_crop[None],
            "y_obj": torch.from_numpy(tgt["y_obj"]),
            "y_cls": torch.from_numpy(tgt["y_cls"]),
            "obj_w": torch.from_numpy(tgt["obj_w"]),
            "y_b45": torch.from_numpy(tgt["y_b45"]),
            "b45_w": torch.from_numpy(tgt["b45_w"]),
            "y_fb": torch.from_numpy(tgt["y_fb"]),
            "y_path": torch.from_numpy(tgt["y_path"]),
            "y_density": torch.tensor([y_dens], dtype=torch.long),
            "y_pos_qc": torch.tensor([float(y_pos)], dtype=torch.float32),
        }


def collate_mt_batch(batch: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    return {k: torch.cat([b[k] for b in batch], dim=0) for k in batch[0]}
