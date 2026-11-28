import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO

from src.detection.config import PROJECT_ROOT

IMAGE_ROOT = Path("/home/deniztemur/Dataset/vindrmammo_findings_dataset_cropped")
DATASET_CSV = PROJECT_ROOT / "metadata/all_dataset_with_cropped_coords.csv"
MLO_POSE_MODEL = PROJECT_ROOT / "src/models/best_mlo_pectoral_muscle.pt"
OUTPUT_DIR = Path("/home/deniztemur/Results/FourViewPrior/landmarks")
POSE_SIZE = 640
POSE_BATCH = 32
KEYPOINTS = ("nipple", "pectoral_upper", "pectoral_lower")
TISSUE_THRESHOLD = 5
TIP_BAND_FRACTION = 0.01


def load_images() -> pd.DataFrame:
    columns = ["image_id", "study_id", "laterality", "view_position", "split"]
    return pd.read_csv(DATASET_CSV, usecols=columns).drop_duplicates("image_id").reset_index(drop=True)


def read_crop(record: pd.Series, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    return cv2.imread(str(IMAGE_ROOT / record.study_id / f"{record.image_id}.png"), flags)


def pose_padding(height: int, width: int, laterality: str) -> tuple[float, int, int, int, int]:
    # mirrors MammogramZoneLabeler.process_mlo, the preprocessing the pose model was trained with
    scale = POSE_SIZE / max(height, width)
    new_w, new_h = int(width * scale), int(height * scale)
    pad_top = (POSE_SIZE - new_h) // 2
    pad_left = 0 if laterality == "L" else POSE_SIZE - new_w
    return scale, new_w, new_h, pad_top, pad_left


def to_pose_input(image: np.ndarray, laterality: str) -> np.ndarray:
    scale, new_w, new_h, pad_top, pad_left = pose_padding(*image.shape[:2], laterality)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(
        resized, pad_top, POSE_SIZE - new_h - pad_top, pad_left, POSE_SIZE - new_w - pad_left,
        cv2.BORDER_CONSTANT, value=0,
    )


def to_crop_frame(points: np.ndarray, height: int, width: int, laterality: str) -> np.ndarray:
    scale, _, _, pad_top, pad_left = pose_padding(height, width, laterality)
    return np.column_stack([(points[:, 0] - pad_left) / scale, (points[:, 1] - pad_top) / scale])


def mlo_landmarks(records: pd.DataFrame) -> pd.DataFrame:
    model = YOLO(str(MLO_POSE_MODEL), task="pose")
    rows = []
    for start in tqdm(range(0, len(records), POSE_BATCH), desc="MLO pose"):
        batch = records.iloc[start : start + POSE_BATCH]
        images = [read_crop(r) for _, r in batch.iterrows()]
        results = model([to_pose_input(img, r.laterality) for img, (_, r) in zip(images, batch.iterrows())], verbose=False)
        for (_, record), image, result in zip(batch.iterrows(), images, results):
            rows.append({"image_id": record.image_id, **pose_row(result, image.shape[:2], record.laterality)})
    return pd.DataFrame(rows)


def pose_row(result, shape: tuple[int, int], laterality: str) -> dict:
    if result.keypoints is None or not len(result.boxes):
        return {"detected": False}
    points = to_crop_frame(result.keypoints.xy[0].cpu().numpy(), *shape, laterality)
    confidence = result.keypoints.conf[0].cpu().numpy()
    row = {"detected": True, "box_conf": float(result.boxes.conf[0])}
    for name, (x, y), conf in zip(KEYPOINTS, points, confidence):
        row.update({f"{name}_x": x, f"{name}_y": y, f"{name}_conf": float(conf)})
    return row


def cc_nipple(image: np.ndarray, laterality: str) -> dict:
    # canonical orientation (R mirrored) puts the chest wall at x=0, so the nipple is the anterior-most tissue
    gray = image[:, ::-1] if laterality == "R" else image
    _, tissue = cv2.threshold(gray, TISSUE_THRESHOLD, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(tissue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"detected": False}
    breast = np.zeros_like(tissue)
    cv2.drawContours(breast, [max(contours, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)
    columns = np.nonzero(breast.any(axis=0))[0]
    tip_x = columns.max()
    band = breast[:, max(0, tip_x - int(TIP_BAND_FRACTION * gray.shape[1])) : tip_x + 1]
    tip_y = float(np.median(np.nonzero(band.any(axis=1))[0]))
    x = gray.shape[1] - 1 - tip_x if laterality == "R" else tip_x
    return {"detected": True, "nipple_x": float(x), "nipple_y": tip_y}


def cc_landmarks(records: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {"image_id": r.image_id, **cc_nipple(read_crop(r, cv2.IMREAD_GRAYSCALE), r.laterality)}
        for _, r in tqdm(records.iterrows(), total=len(records), desc="CC nipple")
    ]
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Nipple (CC, MLO) and pectoral line (MLO) for every VinDr image, crop frame.")
    parser.add_argument("--views", nargs="+", default=["MLO", "CC"], choices=["MLO", "CC"])
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    images = load_images()
    extractors = {"MLO": mlo_landmarks, "CC": cc_landmarks}
    for view in args.views:
        records = images[images.view_position == view]
        records = records.head(args.limit) if args.limit else records
        landmarks = records.merge(extractors[view](records), on="image_id", validate="one_to_one")
        suffix = f"_limit{args.limit}" if args.limit else ""
        landmarks.to_csv(OUTPUT_DIR / f"{view.lower()}_landmarks{suffix}.csv", index=False)
        print(f"{view}: {len(landmarks)} images, detected {int(landmarks.detected.sum())}")


if __name__ == "__main__":
    main()
