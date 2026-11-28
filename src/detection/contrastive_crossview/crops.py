from pathlib import Path

import cv2
import numpy as np


def load_view(image_root: str, study_id: str, image_id: str, laterality: str) -> np.ndarray:
    image = cv2.imread(str(Path(image_root) / study_id / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
    return np.ascontiguousarray(image[:, ::-1]) if laterality == "R" else image


def mirror_boxes(boxes: np.ndarray, width: int, laterality: str) -> np.ndarray:
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4).copy()
    if laterality == "R":
        boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
    return boxes


def crop_window(box: np.ndarray, mm_per_px: float, context: float, min_mm: float) -> tuple[float, float, float]:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    longest = max(box[2] - box[0], box[3] - box[1])
    return cx, cy, max(longest * context, min_mm / mm_per_px)


def jitter_window(window: tuple[float, float, float], shift: float, scale: float, rng: np.random.Generator) -> tuple[float, float, float]:
    cx, cy, side = window
    dx, dy = rng.uniform(-shift, shift, 2) * side / 2
    return cx + dx, cy + dy, side * np.exp(rng.uniform(-np.log(scale), np.log(scale)))


def cut_crop(image: np.ndarray, window: tuple[float, float, float], size: int, angle: float = 0.0) -> np.ndarray:
    cx, cy, side = window
    half = 0.75 * side
    x0, y0 = int(np.floor(cx - half)), int(np.floor(cy - half))
    x1, y1 = int(np.ceil(cx + half)), int(np.ceil(cy + half))
    region = np.zeros((y1 - y0, x1 - x0), np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, image.shape[1]), min(y1, image.shape[0])
    if sx1 > sx0 and sy1 > sy0:
        region[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = image[sy0:sy1, sx0:sx1]
    scale = size / side
    local_x, local_y = cx - x0, cy - y0
    if scale < 1:
        shrunk = cv2.resize(region, (max(1, round(region.shape[1] * scale)), max(1, round(region.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        local_x *= shrunk.shape[1] / region.shape[1]
        local_y *= shrunk.shape[0] / region.shape[0]
        region, scale = shrunk, 1.0
    matrix = cv2.getRotationMatrix2D((local_x, local_y), angle, scale)
    matrix[:, 2] += (size / 2 - local_x, size / 2 - local_y)
    return cv2.warpAffine(region, matrix, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def jitter_intensity(crop: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    values = crop.astype(np.float32) / 255.0
    contrast, brightness, gamma = rng.uniform(1 - strength, 1 + strength), rng.uniform(-strength, strength), rng.uniform(1 - strength, 1 + strength)
    values = np.clip((values - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0) ** gamma
    return (values * 255.0).round().astype(np.uint8)
