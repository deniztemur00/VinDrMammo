from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch

from src.detection.data import MammoDetectionDataset, fit_to_canvas, mirror_horizontally, pad_to_canvas, resolve_image_path
from src.detection.prior_knowledge_detection.config import IGNORE_ZONE
from src.detection.prior_knowledge_detection.zones import BoxKey, record_box_weights


class ZoneWeightedDataset(MammoDetectionDataset):
    def __init__(
        self,
        records: pd.DataFrame,
        image_root: str,
        canvas_hw: tuple[int, int],
        augment: bool,
        box_weights: dict[BoxKey, float],
    ) -> None:
        # labels are swapped for box indices so albumentations reports which boxes survive augmentation
        box_indices = records.boxes.apply(lambda boxes: np.arange(len(boxes), dtype=np.int64))
        super().__init__(records.assign(labels=box_indices), image_root, canvas_hw, augment)
        self.class_labels = records.labels.tolist()
        self.box_weights = record_box_weights(records, box_weights)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        image, target = super().__getitem__(idx)
        kept = target["labels"].numpy()
        target["labels"] = torch.from_numpy(self.class_labels[idx][kept])
        target["box_weights"] = torch.from_numpy(self.box_weights[idx][kept])
        return image, target


def zone_mask_path(mask_dir: Path, record: pd.Series) -> Path:
    return mask_dir / f"{record.image_id}_{record.study_id}.nii.gz"


def read_canvas_zone_mask(path: Path, resized_hw: tuple[int, int]) -> np.ndarray:
    # masks live in the canonical frame (R flipped, longest side 1024), the same orientation as the mirrored canvas
    mask = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))[0].astype(np.uint8)
    return cv2.resize(mask, (resized_hw[1], resized_hw[0]), interpolation=cv2.INTER_NEAREST)


class ZoneMaskDataset(MammoDetectionDataset):
    def __init__(
        self, records: pd.DataFrame, image_root: str, canvas_hw: tuple[int, int], augment: bool, mask_dir: str
    ) -> None:
        super().__init__(records, image_root, canvas_hw, augment)
        self.mask_dir = Path(mask_dir)
        self.has_mask = np.array([zone_mask_path(self.mask_dir, r).exists() for _, r in records.iterrows()])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        record = self.records.iloc[idx]
        image = cv2.imread(str(resolve_image_path(record, self.image_root)), cv2.IMREAD_GRAYSCALE)
        source_width = image.shape[1]
        boxes, labels = record.boxes.copy(), record.labels.copy()

        mirrored = record.laterality == "R"
        if mirrored:
            image, boxes = mirror_horizontally(image, boxes)
        image, boxes, scale = fit_to_canvas(image, boxes, self.canvas_hw)
        mask = self.zone_mask(idx, image.shape[:2])

        if self.augmentations is not None:
            out = self.augmentations(image=image, mask=mask, bboxes=boxes, labels=labels)
            image, mask = out["image"], out["mask"]
            boxes = np.asarray(out["bboxes"], np.float32).reshape(-1, 4)
            labels = np.asarray(out["labels"], np.int64)

        image = pad_to_canvas(self.to_three_channels(image), self.canvas_hw)
        canvas_mask = np.full(self.canvas_hw, 0 if self.has_mask[idx] else IGNORE_ZONE, np.uint8)
        canvas_mask[: mask.shape[0], : mask.shape[1]] = mask
        target = {
            "boxes": torch.from_numpy(boxes),
            "labels": torch.from_numpy(labels),
            "zone_mask": torch.from_numpy(canvas_mask),
            "index": idx,
            "scale": scale,
            "mirrored": mirrored,
            "source_width": source_width,
        }
        return torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0), target

    def zone_mask(self, idx: int, resized_hw: tuple[int, int]) -> np.ndarray:
        if not self.has_mask[idx]:
            return np.full(resized_hw, IGNORE_ZONE, np.uint8)
        return read_canvas_zone_mask(zone_mask_path(self.mask_dir, self.records.iloc[idx]), resized_hw)
