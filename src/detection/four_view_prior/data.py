from pathlib import Path
from typing import Iterator

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from src.detection.data import build_augmentations, fit_to_canvas, mirror_horizontally, pad_to_canvas
from src.detection.four_view_prior.config import LANDMARKS_DIR, SPACING_CSV, VIEW_SLOTS

MISSING = -1
SCALE_PROBE_PX = 100.0


def load_nipples() -> pd.DataFrame:
    landmarks = pd.concat(
        [pd.read_csv(LANDMARKS_DIR / f"{view}_landmarks.csv") for view in ("mlo", "cc")], ignore_index=True
    ).set_index("image_id")[["nipple_x", "nipple_y"]]
    spacing = pd.read_csv(SPACING_CSV, index_col="image_id").imager_pixel_spacing_row_mm.rename("spacing_mm")
    return landmarks.join(spacing, how="left")


def build_studies(records: pd.DataFrame) -> pd.DataFrame:
    slot = records.laterality + "-" + records.view_position
    indexed = records.assign(slot=slot, row=np.arange(len(records))).drop_duplicates(["study_id", "slot"])
    table = indexed.pivot(index="study_id", columns="slot", values="row").reindex(columns=list(VIEW_SLOTS))
    rows = table.fillna(MISSING).astype(int)
    flags = records.groupby("study_id").agg(is_positive=("is_positive", "any"), has_untargeted=("has_untargeted", "any"))
    return rows.join(flags).reset_index()


def per_image_augmentations() -> A.Compose:
    # vertical flip is drawn once per study so the two breasts stay comparable
    transforms = [t for t in build_augmentations().transforms if not isinstance(t, A.VerticalFlip)]
    return A.Compose(
        transforms,
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"], min_visibility=0.3, clip=True),
        keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
    )


class FourViewDataset(Dataset):
    def __init__(
        self, records: pd.DataFrame, image_root: str, canvas_hw: tuple[int, int], augment: bool, nipples: pd.DataFrame
    ) -> None:
        self.records = records.reset_index(drop=True)
        self.studies = build_studies(self.records)
        self.image_root = Path(image_root)
        self.canvas_hw = canvas_hw
        self.augmentations = per_image_augmentations() if augment else None
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.nipples = nipples.reindex(self.records.image_id)

    def __len__(self) -> int:
        return len(self.studies)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, list[dict]]:
        study = self.studies.iloc[idx]
        flip = self.augmentations is not None and np.random.rand() < 0.5
        images, targets = [], []
        for slot in VIEW_SLOTS:
            row = int(study[slot])
            image, target = self.load_view(row, flip) if row != MISSING else self.empty_view()
            images.append(image)
            targets.append(target)
        return torch.stack(images), targets

    def load_view(self, row: int, flip: bool) -> tuple[torch.Tensor, dict]:
        record = self.records.iloc[row]
        image = cv2.imread(str(self.image_root / record.study_id / f"{record.image_id}.png"), cv2.IMREAD_GRAYSCALE)
        source_width = image.shape[1]
        boxes, labels = record.boxes.copy(), record.labels.copy()
        nipple = self.nipples.iloc[row]
        nipple_valid = bool(np.isfinite([nipple.nipple_x, nipple.nipple_y]).all())
        point = np.array([[nipple.nipple_x, nipple.nipple_y] if nipple_valid else [0.0, 0.0]], np.float32)

        mirrored = record.laterality == "R"
        if mirrored:
            image, boxes = mirror_horizontally(image, boxes)
            point[:, 0] = source_width - point[:, 0]
        image, boxes, scale = fit_to_canvas(image, boxes, self.canvas_hw)
        point = point * scale

        if flip:
            image = np.ascontiguousarray(image[::-1])
            boxes[:, [1, 3]] = image.shape[0] - boxes[:, [3, 1]]
            point[:, 1] = image.shape[0] - point[:, 1]
        zoom = 1.0
        if self.augmentations is not None:
            # two reference points 100 px from the nipple measure the zoom the random affine actually applied
            probes = np.vstack([point, point + [SCALE_PROBE_PX, 0], point + [0, SCALE_PROBE_PX]]).astype(np.float32)
            out = self.augmentations(image=image, bboxes=boxes, labels=labels, keypoints=probes)
            image, probes = out["image"], np.asarray(out["keypoints"], np.float32).reshape(-1, 2)
            boxes = np.asarray(out["bboxes"], np.float32).reshape(-1, 4)
            labels = np.asarray(out["labels"], np.int64)
            point = probes[:1]
            zoom = float(np.sqrt(np.prod(np.linalg.norm(probes[1:] - probes[0], axis=1) / SCALE_PROBE_PX)))

        image = pad_to_canvas(self.to_three_channels(image), self.canvas_hw)
        target = {
            "boxes": torch.from_numpy(boxes),
            "labels": torch.from_numpy(labels),
            "nipple": torch.from_numpy(point[0]),
            "nipple_valid": nipple_valid,
            "mm_per_px": float(nipple.spacing_mm / (scale * zoom)),
            "present": True,
            "index": row,
            "scale": scale,
            "mirrored": mirrored,
            "flipped": flip,
            "source_width": source_width,
        }
        return torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0), target

    def empty_view(self) -> tuple[torch.Tensor, dict]:
        target = {
            "boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.int64),
            "nipple": torch.zeros(2), "nipple_valid": False, "mm_per_px": 1.0, "present": False, "index": MISSING,
        }
        return torch.zeros(3, *self.canvas_hw), target

    def to_three_channels(self, image: np.ndarray) -> np.ndarray:
        return np.stack([image, self.clahe.apply(image), cv2.GaussianBlur(image, (5, 5), 1.0)], axis=-1)


class StudySampler(Sampler[int]):
    def __init__(self, studies: pd.DataFrame, negative_ratio: float, seed: int) -> None:
        self.positives = np.flatnonzero(studies.is_positive.to_numpy())
        self.negatives = np.flatnonzero((~studies.is_positive & ~studies.has_untargeted).to_numpy())
        self.num_negatives = min(len(self.negatives), round(len(self.positives) * negative_ratio))
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.positives) + self.num_negatives

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        indices = np.concatenate([self.positives, rng.choice(self.negatives, self.num_negatives, replace=False)])
        rng.shuffle(indices)
        return iter(indices.tolist())


def collate_studies(batch: list[tuple[torch.Tensor, list[dict]]]) -> tuple[torch.Tensor, list[dict]]:
    images = torch.cat([views for views, _ in batch])
    targets = [target for _, views in batch for target in views]
    return images, targets
