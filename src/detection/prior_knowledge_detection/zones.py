import numpy as np
import pandas as pd

from src.detection.data import BOX_COLUMNS
from src.detection.prior_knowledge_detection.config import PriorDetectionConfig

BoxKey = tuple[str, float, float, float, float]


def box_key(image_id: str, box: np.ndarray) -> BoxKey:
    # records hold float32 boxes; casting both sides first keeps e.g. 932.65 in the same 0.1 bin
    return (image_id, *np.round(np.asarray(box, np.float32).astype(np.float64), 1).tolist())


def load_box_weights(cfg: PriorDetectionConfig) -> dict[BoxKey, float]:
    findings = pd.read_csv(cfg.findings_csv, usecols=["finding_id", "image_id", *BOX_COLUMNS])
    zones = pd.read_csv(cfg.zone_assignment_csv, usecols=["finding_id", "zone"])
    boxes = findings.merge(zones, on="finding_id", validate="one_to_one")
    boxes["weight"] = boxes.zone.map(cfg.zone_loss_weights).fillna(1.0)
    weights: dict[BoxKey, float] = {}
    for row in boxes.itertuples(index=False):
        key = box_key(row.image_id, [getattr(row, c) for c in BOX_COLUMNS])
        weights[key] = max(weights.get(key, 1.0), row.weight)
    return weights


def record_box_weights(records: pd.DataFrame, weights: dict[BoxKey, float]) -> list[np.ndarray]:
    per_image = []
    for image_id, boxes in zip(records.image_id, records.boxes):
        keys = [box_key(image_id, box) for box in boxes]
        missing = [key for key in keys if key not in weights]
        if missing:
            raise KeyError(f"{len(missing)} boxes without a zone, e.g. {missing[0]}")
        per_image.append(np.array([weights[key] for key in keys], np.float32))
    return per_image
