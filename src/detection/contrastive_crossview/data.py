from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from src.detection.contrastive_crossview.config import ContrastiveConfig
from src.detection.contrastive_crossview.crops import crop_window, cut_crop, jitter_intensity, jitter_window, load_view, mirror_boxes
from src.detection.zone_analysis import centre_inside

VIEWS = ("CC", "MLO")
ROLES = ("lesion", "hard", "tissue", "normal")
TISSUE_STRIDE = 8
TISSUE_TRIES = 20


@dataclass
class CropBatch:
    crops: torch.Tensor
    views: torch.Tensor
    pair_keys: torch.Tensor
    roles: torch.Tensor
    items: torch.Tensor


class CrossViewCropDataset(Dataset):
    def __init__(
        self, cfg: ContrastiveConfig, pairs: pd.DataFrame, normals: pd.DataFrame, images: pd.DataFrame,
        negatives: dict[str, np.ndarray], window_mm: np.ndarray, train: bool,
    ) -> None:
        self.cfg, self.pairs, self.normals, self.train = cfg, pairs.reset_index(drop=True), normals.reset_index(drop=True), train
        self.images = images.set_index("image_id")
        self.negatives, self.window_mm = negatives, window_mm

    def __len__(self) -> int:
        return len(self.pairs) + len(self.normals)

    def __getitem__(self, index: int) -> list[tuple[np.ndarray, int, int, int, int]]:
        rng = np.random.default_rng(np.random.randint(2**31)) if self.train else np.random.default_rng(index)
        if index < len(self.pairs):
            return self._pair_item(index, rng)
        return self._normal_item(index, rng)

    def _pair_item(self, index: int, rng: np.random.Generator) -> list:
        pair, cfg = self.pairs.iloc[index], self.cfg
        out = []
        for view, image_id, box in ((0, pair.image_id_cc, pair.cc_box), (1, pair.image_id_mlo, pair.mlo_box)):
            image, meta = self._image(image_id)
            gt = mirror_boxes(meta.boxes, image.shape[1], meta.laterality)
            out.append(self._crop(image, mirror_boxes(box, image.shape[1], meta.laterality)[0], meta.mm_per_px, rng, view, index, "lesion", index))
            hard_count = cfg.hard_per_view if self.train else cfg.val_candidates_per_view
            for negative in self._negatives(image_id, image.shape[1], meta.laterality, hard_count, rng):
                out.append(self._crop(image, negative, meta.mm_per_px, rng, view, -1, "hard", index))
            if self.train:
                for _ in range(cfg.tissue_per_view):
                    out.append(self._crop(image, self._tissue_box(image, gt, meta.mm_per_px, rng), meta.mm_per_px, rng, view, -1, "tissue", index, fixed=True))
        return out

    def _normal_item(self, index: int, rng: np.random.Generator) -> list:
        breast = self.normals.iloc[index - len(self.pairs)]
        count = self.cfg.normal_per_view if self.train else self.cfg.val_candidates_per_view
        out = []
        for view, image_id in ((0, breast.image_id_cc), (1, breast.image_id_mlo)):
            image, meta = self._image(image_id)
            for negative in self._negatives(image_id, image.shape[1], meta.laterality, count, rng):
                out.append(self._crop(image, negative, meta.mm_per_px, rng, view, -1, "normal", index))
        return out

    def _image(self, image_id: str) -> tuple[np.ndarray, pd.Series]:
        meta = self.images.loc[image_id]
        return load_view(self.cfg.image_root, meta.study_id, image_id, meta.laterality), meta

    def _negatives(self, image_id: str, width: int, laterality: str, count: int, rng: np.random.Generator) -> np.ndarray:
        pool = self.negatives.get(image_id, np.zeros((0, 4), np.float32))
        if self.train and len(pool) > count:
            pool = pool[np.sort(rng.choice(len(pool), count, replace=False))]
        return mirror_boxes(pool[:count], width, laterality)

    def _tissue_box(self, image: np.ndarray, gt: np.ndarray, mm_per_px: float, rng: np.random.Generator) -> np.ndarray:
        ys, xs = np.nonzero(image[::TISSUE_STRIDE, ::TISSUE_STRIDE] > self.cfg.tissue_threshold)
        half = rng.choice(self.window_mm) / mm_per_px / self.cfg.crop_context / 2
        for _ in range(TISSUE_TRIES):
            pick = rng.integers(len(xs))
            cx, cy = xs[pick] * TISSUE_STRIDE, ys[pick] * TISSUE_STRIDE
            box = np.array([[cx - half, cy - half, cx + half, cy + half]], np.float32)
            if not len(gt) or not centre_inside(box, gt).any():
                break
        return box[0]

    def _crop(self, image, box, mm_per_px, rng, view, pair_key, role, item, fixed: bool = False) -> tuple:
        cfg = self.cfg
        window = crop_window(box, mm_per_px, cfg.crop_context, cfg.min_crop_mm)
        angle = 0.0
        if self.train:
            if not fixed:
                window = jitter_window(window, cfg.jitter_shift, cfg.jitter_scale, rng)
            angle = rng.uniform(-cfg.rotation_deg, cfg.rotation_deg)
        crop = cut_crop(image, window, cfg.crop_size, angle)
        if self.train:
            crop = jitter_intensity(crop, cfg.intensity_jitter, rng)
        return crop, view, pair_key, ROLES.index(role), item


def collate_items(items: list[list[tuple]]) -> CropBatch:
    flat = [entry for item in items for entry in item]
    crops, views, keys, roles, owners = zip(*flat)
    return CropBatch(
        crops=torch.from_numpy(np.stack(crops))[:, None],
        views=torch.tensor(views), pair_keys=torch.tensor(keys), roles=torch.tensor(roles), items=torch.tensor(owners),
    )


class PairBatchSampler(Sampler[list[int]]):
    def __init__(self, num_pairs: int, num_normals: int, pairs_per_batch: int, normals_per_batch: int, seed: int) -> None:
        self.num_pairs, self.num_normals = num_pairs, num_normals
        self.pairs_per_batch, self.normals_per_batch = pairs_per_batch, normals_per_batch
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return -(-self.num_pairs // self.pairs_per_batch)

    def __iter__(self):
        order = self.rng.permutation(self.num_pairs)
        for start in range(0, self.num_pairs, self.pairs_per_batch):
            normals = self.num_pairs + self.rng.choice(self.num_normals, self.normals_per_batch, replace=False)
            yield [*order[start:start + self.pairs_per_batch].tolist(), *normals.tolist()]
