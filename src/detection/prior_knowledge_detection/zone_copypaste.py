import os
import pickle
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import pandas as pd
import torch

from src.detection.data import BalancedSampler, MammoDetectionDataset, fit_to_canvas, mirror_horizontally, pad_to_canvas
from src.detection.prior_knowledge_detection.zone_decision import (
    FEATURES,
    ZONES,
    anatomical_features,
    fit_zone_model,
    load_landmarks,
    zone_training_pixels,
)
from src.detection.zone_analysis import box_key, build_lesion_table

TISSUE_THRESH = 15
GRID_STRIDE = 16
CONTEXT_PAD = 0.30
MAX_SITES_PER_ZONE = 40
VIEW_VALID_ZONES = {
    "CC": ("background", "retroareolar", "inner_half", "no-mans_land"),
    "MLO": ("background", "retroareolar", "milky_way"),
}
FORBIDDEN_ZONES = {"retroareolar", "inner_half", "no-mans_land", "milky_way"}
ZONE_ID = {name: idx for idx, name in ZONES.items()}


def _canonical_image(image_root: Path, study_id: str, image_id: str, laterality: str) -> tuple[np.ndarray, int]:
    img = cv2.imread(str(image_root / study_id / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
    width = img.shape[1]
    if laterality == "R":
        img = np.ascontiguousarray(img[:, ::-1])
    return img, width


def _radial_field(ph: int, pw: int) -> np.ndarray:
    yy, xx = np.mgrid[0:ph, 0:pw]
    cy, cx = (ph - 1) / 2.0, (pw - 1) / 2.0
    ry, rx = max(ph / 2.0, 1.0), max(pw / 2.0, 1.0)
    return np.sqrt(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2)


def _ring_median(patch: np.ndarray, r: np.ndarray) -> float:
    ring = (r >= 0.72) & (r <= 1.0) & (patch > TISSUE_THRESH)
    if ring.sum() < 20:
        ring = patch > TISSUE_THRESH
    return float(np.median(patch[ring])) if ring.any() else float(np.median(patch))


def _extract_patch(img: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    h, w = img.shape
    x1, y1, x2, y2 = box
    bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
    pad_x = max(12, int(round(bw * CONTEXT_PAD)))
    pad_y = max(12, int(round(bh * CONTEXT_PAD)))
    px1 = max(0, int(np.floor(x1)) - pad_x)
    py1 = max(0, int(np.floor(y1)) - pad_y)
    px2 = min(w, int(np.ceil(x2)) + pad_x)
    py2 = min(h, int(np.ceil(y2)) + pad_y)
    patch = img[py1:py2, px1:px2].copy()
    rel_box = np.array([x1 - px1, y1 - py1, x2 - px1, y2 - py1], dtype=np.float32)
    bg_src = _ring_median(patch, _radial_field(*patch.shape))
    return patch, rel_box, bg_src


def blend_laplacian_2band(dst: np.ndarray, patch: np.ndarray, x0: int, y0: int, is_calc: bool = False) -> np.ndarray:
    ph, pw = patch.shape
    out = dst.copy()
    roi = out[y0 : y0 + ph, x0 : x0 + pw].astype(np.float32)
    src = patch.astype(np.float32)
    r = _radial_field(ph, pw)
    tissue = (roi > TISSUE_THRESH).astype(np.float32)
    bg_src = _ring_median(patch, r)
    bg_dst = _ring_median(roi.astype(np.uint8), r)
    src_h = np.clip(src - bg_src + bg_dst, 0.0, 255.0)

    sigma = max(5.0, 0.14 * min(ph, pw))
    k = max(5, min(int(round(sigma * 4)) | 1, 101))
    src_low = cv2.GaussianBlur(src_h, (k, k), sigma)
    dst_low = cv2.GaussianBlur(roi, (k, k), sigma)
    src_high = src_h - src_low
    dst_high = roi - dst_low

    low_scale = 0.5 if is_calc else 1.0
    alpha_low = np.where(r <= 0.45, 1.0, np.where(r >= 1.0, 0.0, 0.5 * (1.0 + np.cos(np.pi * (r - 0.45) / 0.55)))) * tissue * low_scale
    alpha_high = np.where(r <= 0.72, 1.0, np.where(r >= 0.98, 0.0, 0.5 * (1.0 + np.cos(np.pi * (r - 0.72) / 0.26)))) * tissue
    blended = (1.0 - alpha_low) * dst_low + alpha_low * src_low + (1.0 - alpha_high) * dst_high + alpha_high * src_high
    out[y0 : y0 + ph, x0 : x0 + pw] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def _sample_normal_sites(img: np.ndarray, mark: pd.Series, orig_width: int, zone_model, rng: np.random.Generator) -> dict[str, np.ndarray]:
    h, w = img.shape
    ys = np.arange(GRID_STRIDE // 2, h, GRID_STRIDE)
    xs = np.arange(GRID_STRIDE // 2, w, GRID_STRIDE)
    gx, gy = np.meshgrid(xs, ys)
    flat_x, flat_y = gx.ravel(), gy.ravel()
    tissue = img[flat_y, flat_x] > TISSUE_THRESH
    if not tissue.any():
        return {}
    tx, ty = flat_x[tissue], flat_y[tissue]
    orig_x = (orig_width - tx) if mark.laterality == "R" else tx
    feats = anatomical_features(orig_x, ty, mark, orig_width)[FEATURES]
    proba = zone_model.predict_proba(feats)
    valid_ids = [ZONE_ID[z] for z in VIEW_VALID_ZONES[mark.view_position]]
    cls_list = list(zone_model.classes_)
    masked = np.full_like(proba, -1.0)
    for col_idx, cls_id in enumerate(cls_list):
        if int(cls_id) in valid_ids:
            masked[:, col_idx] = proba[:, col_idx]
    zone_ids = np.array([int(cls_list[i]) for i in masked.argmax(axis=1)], dtype=np.uint8)
    # 65x65 box mean approximates local parenchymal intensity around each candidate site
    local_bg = cv2.blur(img.astype(np.float32), (65, 65))[ty, tx]

    sites: dict[str, np.ndarray] = {}
    for zname in VIEW_VALID_ZONES[mark.view_position]:
        sel = np.flatnonzero(zone_ids == ZONE_ID[zname])
        if len(sel) == 0:
            continue
        pick = rng.choice(sel, min(MAX_SITES_PER_ZONE, len(sel)), replace=False)
        sites[zname] = np.column_stack([tx[pick], ty[pick], local_bg[pick]]).astype(np.float32)
    return sites


def build_or_load_zone_copypaste_cache(
    train_records: pd.DataFrame,
    image_root: str,
    class_names: list[str],
    cache_path: Path,
    seed: int = 3407,
    zone_model_path: Path | None = None,
) -> dict:
    if cache_path.exists():
        return pickle.loads(cache_path.read_bytes())

    rng = np.random.default_rng(seed)
    root = Path(image_root)
    marks = load_landmarks()
    train_ids = set(train_records.image_id)

    if zone_model_path is not None and zone_model_path.exists():
        zone_model = pickle.loads(zone_model_path.read_bytes())
    else:
        pos_ids = set(train_records[train_records.is_positive | train_records.has_untargeted].image_id)
        pixels = zone_training_pixels(pos_ids, marks, rng)
        zone_model = fit_zone_model(pixels)

    label_ids = {name: idx for idx, name in enumerate(class_names)}
    lesions = build_lesion_table()
    lesions = lesions[lesions.image_id.isin(train_ids)].reset_index(drop=True)
    lesion_bank = []
    for row in lesions.itertuples():
        if row.lesion_type not in label_ids:
            continue
        view = row.view
        zone = row.zone if row.zone in VIEW_VALID_ZONES[view] else "background"
        img, width = _canonical_image(root, row.study_id, row.image_id, row.laterality)
        box = np.array([row.crp_xmin, row.crp_ymin, row.crp_xmax, row.crp_ymax], dtype=np.float32)
        if row.laterality == "R":
            box[0], box[2] = width - box[2], width - box[0]
        patch, rel_box, bg_src = _extract_patch(img, box)
        lesion_bank.append({
            "patch": patch,
            "rel_box": rel_box,
            "label": label_ids[row.lesion_type],
            "lesion_type": row.lesion_type,
            "view": view,
            "zone": zone,
            "bg_src": bg_src,
            "study_id": row.study_id,
        })

    clean_neg = train_records[(~train_records.is_positive) & (~train_records.has_untargeted)]
    detected_ids = set(marks.index[marks.detected])
    target_sites: dict[str, dict[str, np.ndarray]] = {}
    print(f"building zone_copypaste cache: {len(lesion_bank)} lesions extracted; indexing {len(clean_neg)} clean normals...", flush=True)
    for step, row in enumerate(clean_neg.itertuples(), 1):
        if row.image_id not in detected_ids:
            continue
        img, width = _canonical_image(root, row.study_id, row.image_id, row.laterality)
        sites = _sample_normal_sites(img, marks.loc[row.image_id], width, zone_model, rng)
        if sites:
            target_sites[row.image_id] = sites
        if step % 3000 == 0:
            print(f"  indexed {step}/{len(clean_neg)} clean normals ({len(target_sites)} usable)", flush=True)

    cache = {"lesion_bank": lesion_bank, "target_sites": target_sites}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    partial = cache_path.with_suffix(".partial")
    partial.write_bytes(pickle.dumps(cache))
    os.replace(partial, cache_path)
    return cache


class ZoneCopyPasteSampler(BalancedSampler):
    def __init__(
        self,
        records: pd.DataFrame,
        neg_per_pos: float,
        seed: int,
        synthetic_ratio: float,
        eligible_target_ids: set[str],
    ) -> None:
        super().__init__(records, neg_per_pos, seed)
        self.num_records = len(records)
        self.synthetic_ratio = synthetic_ratio
        self.eligible_negatives = np.array(
            [idx for idx in self.negatives if records.iloc[idx].image_id in eligible_target_ids], dtype=np.int64
        )
        self.num_synthetic = min(len(self.eligible_negatives), round(len(self.positives) * synthetic_ratio))
        total_pos = len(self.positives) + self.num_synthetic
        self.num_pure_negatives = min(len(self.negatives) - self.num_synthetic, round(total_pos * neg_per_pos))

    def __len__(self) -> int:
        return len(self.positives) + self.num_synthetic + self.num_pure_negatives

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        synth_base = rng.choice(self.eligible_negatives, self.num_synthetic, replace=False)
        remaining_neg = np.setdiff1d(self.negatives, synth_base, assume_unique=True)
        pure_neg = rng.choice(remaining_neg, self.num_pure_negatives, replace=False)
        # encode synthetic Copy-Paste targets by offsetting index by num_records (persistent-worker safe)
        indices = np.concatenate([self.positives, synth_base + self.num_records, pure_neg])
        rng.shuffle(indices)
        return iter(indices.tolist())


class ZoneCopyPasteDataset(MammoDetectionDataset):
    def __init__(
        self,
        records: pd.DataFrame,
        image_root: str,
        canvas_hw: tuple[int, int],
        augment: bool,
        input_mode: str,
        cache: dict,
        fz_prob: float = 0.5,
        max_bg_diff: float = 25.0,
        calc_label_id: int = 1,
    ) -> None:
        super().__init__(records, image_root, canvas_hw, augment, input_mode)
        self.target_sites: dict[str, dict[str, np.ndarray]] = cache["target_sites"]
        self.fz_prob = fz_prob
        self.max_bg_diff = max_bg_diff
        self.calc_label_id = calc_label_id
        self.bank_by_view_zone: dict[tuple[str, str], list[dict]] = {}
        for item in cache["lesion_bank"]:
            self.bank_by_view_zone.setdefault((item["view"], item["zone"]), []).append(item)

    def __getitem__(self, raw_idx: int) -> tuple[torch.Tensor, dict]:
        is_synth = raw_idx >= len(self.records)
        idx = raw_idx - len(self.records) if is_synth else raw_idx
        record = self.records.iloc[idx]
        image = cv2.imread(str(self.image_root / record.study_id / f"{record.image_id}.png"), cv2.IMREAD_GRAYSCALE)
        source_width = image.shape[1]
        boxes, labels = record.boxes.copy(), record.labels.copy()

        mirrored = record.laterality == "R"
        if mirrored:
            image, boxes = mirror_horizontally(image, boxes)

        if is_synth:
            pasted = self._paste_lesion(image, record.image_id, record.view_position, record.study_id)
            if pasted is not None:
                image, pasted_box, pasted_label = pasted
                boxes = pasted_box.reshape(1, 4).astype(np.float32)
                labels = np.array([pasted_label], dtype=np.int64)

        image, boxes, scale = fit_to_canvas(image, boxes, self.canvas_hw)
        if self.augmentations is not None:
            out = self.augmentations(image=image, bboxes=boxes, labels=labels)
            image = out["image"]
            boxes = np.asarray(out["bboxes"], np.float32).reshape(-1, 4)
            labels = np.asarray(out["labels"], np.int64)

        image = pad_to_canvas(self.to_three_channels(image), self.canvas_hw)
        target = {
            "boxes": torch.from_numpy(boxes),
            "labels": torch.from_numpy(labels),
            "index": idx,
            "scale": scale,
            "mirrored": mirrored,
            "source_width": source_width,
        }
        return torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0), target

    def _paste_lesion(
        self, dst: np.ndarray, image_id: str, view: str, study_id: str
    ) -> tuple[np.ndarray, np.ndarray, int] | None:
        sites_by_zone = self.target_sites.get(image_id)
        if not sites_by_zone:
            return None
        available = [z for z in sites_by_zone if (view, z) in self.bank_by_view_zone]
        if not available:
            return None
        fz_avail = [z for z in available if z in FORBIDDEN_ZONES]
        want_fz = fz_avail and (np.random.random() < self.fz_prob or "background" not in available)
        zone_pool = fz_avail if want_fz else (["background"] if "background" in available else available)

        h, w = dst.shape
        for max_diff in (self.max_bg_diff, self.max_bg_diff + 15.0):
            for _ in range(12):
                zone = zone_pool[np.random.randint(len(zone_pool))]
                bank = self.bank_by_view_zone[(view, zone)]
                item = bank[np.random.randint(len(bank))]
                if item["study_id"] == study_id:
                    continue
                patch, rel_box = self._jitter_patch(item["patch"], item["rel_box"])
                ph, pw = patch.shape
                if ph >= h - 4 or pw >= w - 4:
                    continue
                sites = sites_by_zone[zone]
                diffs = np.abs(sites[:, 2] - item["bg_src"])
                order = np.argsort(diffs)
                for s_idx in order[:6]:
                    if diffs[s_idx] > max_diff:
                        break
                    cx, cy = int(round(sites[s_idx, 0])), int(round(sites[s_idx, 1]))
                    x0, y0 = cx - pw // 2, cy - ph // 2
                    if x0 < 2 or y0 < 2 or x0 + pw >= w - 2 or y0 + ph >= h - 2:
                        continue
                    roi = dst[y0 : y0 + ph, x0 : x0 + pw]
                    bx1, by1, bx2, by2 = [int(round(v)) for v in rel_box]
                    core = roi[max(0, by1) : min(ph, by2), max(0, bx1) : min(pw, bx2)]
                    if core.size == 0 or (core > TISSUE_THRESH).mean() < 0.98 or (roi > TISSUE_THRESH).mean() < 0.88:
                        continue
                    blended = blend_laplacian_2band(dst, patch, x0, y0, is_calc=(item["label"] == self.calc_label_id))
                    new_box = rel_box + np.array([x0, y0, x0, y0], dtype=np.float32)
                    return blended, new_box, item["label"]
        return None

    @staticmethod
    def _jitter_patch(patch: np.ndarray, rel_box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out_p = patch
        box = rel_box.copy()
        if np.random.random() < 0.5:
            out_p = np.ascontiguousarray(out_p[::-1])
            ph = out_p.shape[0]
            box[1], box[3] = ph - box[3], ph - box[1]
        scale = float(np.random.uniform(0.9, 1.1))
        nh = max(16, int(round(out_p.shape[0] * scale)))
        nw = max(16, int(round(out_p.shape[1] * scale)))
        sx, sy = nw / out_p.shape[1], nh / out_p.shape[0]
        out_p = cv2.resize(out_p, (nw, nh), interpolation=cv2.INTER_LINEAR)
        box = np.array([box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy], dtype=np.float32)
        return out_p, box
