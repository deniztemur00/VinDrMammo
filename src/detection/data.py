import ast
from pathlib import Path
from typing import Iterator

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from src.detection.config import DetectionConfig

BOX_COLUMNS = ["crp_xmin", "crp_ymin", "crp_xmax", "crp_ymax"]


def resolve_image_path(record, image_root: Path) -> Path:
    img_path = record["image_path"] if isinstance(record, pd.Series) and "image_path" in record.index else getattr(record, "image_path", None)
    if img_path is not None and pd.notna(img_path):
        return Path(str(img_path))
    return image_root / record.study_id / f"{record.image_id}.png"


def load_records(cfg: DetectionConfig) -> pd.DataFrame:
    df = pd.read_csv(cfg.csv_path)
    meta_cols = [c for c in ["dataset", "study_id", "laterality", "view_position", "split", "image_path"] if c in df.columns]
    images = df.drop_duplicates("image_id").set_index("image_id")[meta_cols]
    findings = df.assign(category=df.finding_categories.apply(ast.literal_eval)).explode("category")
    findings = findings[findings.category != "No Finding"]
    findings = findings.assign(label_name=findings.category.map(cfg.class_map))

    label_ids = {name: idx for idx, name in enumerate(cfg.class_names)}
    targeted = findings.dropna(subset=["label_name"]).drop_duplicates(["image_id", *BOX_COLUMNS, "label_name"])
    grouped = targeted.groupby("image_id")
    boxes = grouped[BOX_COLUMNS].apply(lambda g: g.to_numpy(np.float32))
    labels = grouped.label_name.apply(lambda s: s.map(label_ids).to_numpy(np.int64))

    images["boxes"] = boxes.reindex(images.index).apply(_empty_boxes_if_missing)
    images["labels"] = labels.reindex(images.index).apply(_empty_labels_if_missing)
    images["is_positive"] = images.labels.apply(len) > 0
    images["has_untargeted"] = images.index.isin(findings[findings.label_name.isna()].image_id)
    return images.reset_index()


def _empty_boxes_if_missing(value) -> np.ndarray:
    return value if isinstance(value, np.ndarray) else np.zeros((0, 4), np.float32)


def _empty_labels_if_missing(value) -> np.ndarray:
    return value if isinstance(value, np.ndarray) else np.zeros((0,), np.int64)


def split_records(records: pd.DataFrame, cfg: DetectionConfig) -> dict[str, pd.DataFrame]:
    if getattr(cfg, "exclude_untargeted_only", False):
        records = records[~(records.has_untargeted & ~records.is_positive)]
    training = records[records.split == "training"]
    if cfg.overfit_images:
        subset = _limit(training, cfg.overfit_images, cfg.seed).reset_index(drop=True)
        return {"train": subset, "val": subset, "test": subset}
    val_datasets = getattr(cfg, "val_datasets", None)
    val_ds_list = [d.strip() for d in val_datasets.split(",") if d.strip()] if isinstance(val_datasets, str) else list(val_datasets or [])
    if "dataset" in training.columns and val_ds_list:
        val_pool = training[training.dataset.isin(val_ds_list)]
    else:
        val_pool = training
    val_studies = _sample_val_studies(val_pool, cfg.val_fraction, cfg.seed)
    splits = {
        "train": training[~training.study_id.isin(val_studies)],
        "val": val_pool[val_pool.study_id.isin(val_studies)],
        "test": records[records.split == "test"],
    }
    if cfg.limit_images:
        splits = {name: _limit(split, cfg.limit_images, cfg.seed) for name, split in splits.items()}
    return {name: split.reset_index(drop=True) for name, split in splits.items()}


def _sample_val_studies(training: pd.DataFrame, fraction: float, seed: int) -> set[str]:
    study_is_positive = training.groupby("study_id").is_positive.any()
    rng = np.random.default_rng(seed)
    val_studies: set[str] = set()
    for _, group in study_is_positive.groupby(study_is_positive):
        study_ids = group.index.to_numpy()
        rng.shuffle(study_ids)
        val_studies.update(study_ids[: round(len(study_ids) * fraction)])
    return val_studies


def _limit(split: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    positives = split[split.is_positive].sample(frac=1, random_state=seed).head(n // 2)
    negatives = split[~split.is_positive].sample(frac=1, random_state=seed).head(n - len(positives))
    return pd.concat([positives, negatives])


def build_augmentations() -> A.Compose:
    return A.Compose(
        [
            A.VerticalFlip(p=0.5),
            A.Affine(
                scale=(0.85, 1.15),
                rotate=(-10, 10),
                translate_percent=(-0.03, 0.03),
                rotate_method="ellipse",
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                p=0.7,
            ),
            A.RandomGamma(gamma_limit=(80, 120), p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
            A.GaussNoise(std_range=(0.01, 0.03), p=0.2),
        ],
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"], min_visibility=0.3, clip=True),
    )


class MammoDetectionDataset(Dataset):
    def __init__(
        self,
        records: pd.DataFrame,
        image_root: str,
        canvas_hw: tuple[int, int],
        augment: bool = False,
        input_mode: str = "three_channel",
    ) -> None:
        self.records = records
        self.image_root = Path(image_root)
        self.canvas_hw = canvas_hw
        self.input_mode = input_mode
        self.augmentations = build_augmentations() if augment else None
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        record = self.records.iloc[idx]
        img_path = resolve_image_path(record, self.image_root)
        image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Missing image: {img_path}")
        source_width = image.shape[1]
        boxes, labels = record.boxes.copy(), record.labels.copy()

        mirrored = record.laterality == "R"
        if mirrored:
            image, boxes = mirror_horizontally(image, boxes)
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

    def to_three_channels(self, image: np.ndarray) -> np.ndarray:
        if self.input_mode == "grayscale_3x":
            return np.repeat(image[..., None], 3, axis=-1)
        return np.stack([image, self.clahe.apply(image), cv2.GaussianBlur(image, (5, 5), 1.0)], axis=-1)


def mirror_horizontally(image: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    width = image.shape[1]
    mirrored = boxes.copy()
    mirrored[:, [0, 2]] = width - boxes[:, [2, 0]]
    return np.ascontiguousarray(image[:, ::-1]), mirrored


def fit_to_canvas(
    image: np.ndarray, boxes: np.ndarray, canvas_hw: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, float]:
    height, width = image.shape[:2]
    scale = min(canvas_hw[0] / height, canvas_hw[1] / width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return resized, boxes * scale, scale


def pad_to_canvas(image: np.ndarray, canvas_hw: tuple[int, int]) -> np.ndarray:
    canvas = np.zeros((*canvas_hw, image.shape[2]), dtype=image.dtype)
    canvas[: image.shape[0], : image.shape[1]] = image
    return canvas


class BalancedSampler(Sampler[int]):
    def __init__(self, records: pd.DataFrame, neg_per_pos: float, seed: int) -> None:
        self.positives = np.flatnonzero(records.is_positive.to_numpy())
        clean_negative = ~records.is_positive & ~records.has_untargeted
        self.negatives = np.flatnonzero(clean_negative.to_numpy())
        self.num_negatives = min(len(self.negatives), round(len(self.positives) * neg_per_pos))
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.positives) + self.num_negatives

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        negatives = rng.choice(self.negatives, self.num_negatives, replace=False)
        indices = np.concatenate([self.positives, negatives])
        rng.shuffle(indices)
        return iter(indices.tolist())


def collate(batch: list[tuple[torch.Tensor, dict]]) -> tuple[torch.Tensor, list[dict]]:
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)
