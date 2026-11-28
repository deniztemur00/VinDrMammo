import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch

from src.detection.data import (
    MammoDetectionDataset,
    build_augmentations,
    fit_to_canvas,
    mirror_horizontally,
    pad_to_canvas,
)

NATIVE_KEYS = ("native", "native_scale", "mm_per_px")
NATIVE_ONLY_SKIPPED = {"GaussNoise"}


def load_mm_per_px(spacing_csv: str, image_ids: pd.Series) -> np.ndarray:
    spacing = pd.read_csv(spacing_csv).set_index("image_id").imager_pixel_spacing_row_mm
    values = spacing.reindex(image_ids).to_numpy(np.float32)
    if np.isnan(values).any():
        raise ValueError(f"{np.isnan(values).sum()} images without pixel spacing")
    return values


def build_replay_augmentations() -> A.ReplayCompose:
    compose = build_augmentations()
    return A.ReplayCompose(list(compose.transforms), bbox_params=compose.processors["bboxes"].params)


def native_to_canvas_centres(scale_x: float, scale_y: float) -> np.ndarray:
    # cv2 warps act on pixel centres; a resize by s maps centre u to (u + 0.5) * s - 0.5
    shift = np.array([[1, 0, -0.5], [0, 1, -0.5], [0, 0, 1]])
    unshift = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]])
    return shift @ np.diag([scale_x, scale_y, 1.0]) @ unshift


def native_affine(canvas_matrix: np.ndarray, scale_x: float, scale_y: float) -> np.ndarray:
    to_canvas = native_to_canvas_centres(scale_x, scale_y)
    return np.linalg.inv(to_canvas) @ canvas_matrix @ to_canvas


def replay_on_native(replay: dict, transforms: list, native: np.ndarray, scale_xy: tuple[float, float]) -> np.ndarray:
    for transform, step in zip(transforms, replay["transforms"]):
        if not step["applied"] or type(transform).__name__ in NATIVE_ONLY_SKIPPED:
            continue
        params = step["params"]
        if isinstance(transform, A.Affine):
            matrix = native_affine(np.asarray(params["matrix"]), *scale_xy)
            native = cv2.warpAffine(
                native, matrix[:2].astype(np.float64), (native.shape[1], native.shape[0]),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
        elif isinstance(transform, A.VerticalFlip):
            native = np.ascontiguousarray(native[::-1])
        else:
            native = transform.apply(native, **{**params, "shape": native.shape})
    return native


class SecondLookDataset(MammoDetectionDataset):
    def __init__(
        self, records: pd.DataFrame, image_root: str, canvas_hw: tuple[int, int], augment: bool, mm_per_px: np.ndarray
    ) -> None:
        super().__init__(records, image_root, canvas_hw, augment)
        self.augmentations = build_replay_augmentations() if augment else None
        self.mm_per_px = mm_per_px

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        record = self.records.iloc[idx]
        native = cv2.imread(str(self.image_root / record.study_id / f"{record.image_id}.png"), cv2.IMREAD_GRAYSCALE)
        source_width = native.shape[1]
        boxes, labels = record.boxes.copy(), record.labels.copy()

        mirrored = record.laterality == "R"
        if mirrored:
            native, boxes = mirror_horizontally(native, boxes)
        image, boxes, scale = fit_to_canvas(native, boxes, self.canvas_hw)
        scale_xy = (image.shape[1] / native.shape[1], image.shape[0] / native.shape[0])

        if self.augmentations is not None:
            out = self.augmentations(image=image, bboxes=boxes, labels=labels)
            image = out["image"]
            boxes = np.asarray(out["bboxes"], np.float32).reshape(-1, 4)
            labels = np.asarray(out["labels"], np.int64)
            native = replay_on_native(out["replay"], self.augmentations.transforms, native, scale_xy)

        canvas = pad_to_canvas(self.to_three_channels(image), self.canvas_hw)
        target = {
            "boxes": torch.from_numpy(boxes),
            "labels": torch.from_numpy(labels),
            "index": idx,
            "scale": scale,
            "mirrored": mirrored,
            "source_width": source_width,
            "native": torch.from_numpy(np.ascontiguousarray(native)),
            "native_scale": torch.tensor(scale_xy, dtype=torch.float32),
            "mm_per_px": float(self.mm_per_px[idx]),
        }
        return torch.from_numpy(canvas).permute(2, 0, 1).float().div_(255.0), target


def without_native(target: dict) -> dict:
    return {key: value for key, value in target.items() if key not in NATIVE_KEYS}
