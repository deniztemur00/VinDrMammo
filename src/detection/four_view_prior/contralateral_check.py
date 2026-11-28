import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.detection.data import load_records
from src.detection.four_view_prior.data import load_nipples
from src.detection.four_view_prior.landmarks import IMAGE_ROOT
from src.detection.prior_knowledge_detection.compare import score_run, validation_set
from src.detection.prior_knowledge_detection.config import PriorDetectionConfig
from src.detection.zone_analysis import BOX_COLUMNS, greedy_match

PRIOR_ROOT = Path("/home/deniztemur/Results/PriorKnowledge")
BASELINE_FOLD_RUN = "retinanet_r50_fpn_v2_four_class_e40_baseline_fold{}"
OUTPUT_DIR = Path("/home/deniztemur/Results/FourViewPrior/contralateral_check")
DOWNSAMPLE = 4
TISSUE_THRESHOLD = 5
FP_RATE = 1.0


class CanonicalImage:
    def __init__(self, image_id: str, study_id: str, laterality: str, nipple: pd.Series) -> None:
        image = cv2.imread(str(IMAGE_ROOT / study_id / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
        self.width = image.shape[1]
        self.mirrored = laterality == "R"
        image = image[:, ::-1] if self.mirrored else image
        small = cv2.resize(image, (image.shape[1] // DOWNSAMPLE, image.shape[0] // DOWNSAMPLE), interpolation=cv2.INTER_AREA)
        tissue = small[small > TISSUE_THRESHOLD].astype(np.float32)
        self.pixels = (small.astype(np.float32) - tissue.mean()) / max(tissue.std(), 1.0)
        nipple_x = self.width - nipple.nipple_x if self.mirrored else nipple.nipple_x
        self.nipple = np.array([nipple_x, nipple.nipple_y]) / DOWNSAMPLE

    def canonical_box(self, box: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = box
        if self.mirrored:
            x0, x1 = self.width - x1, self.width - x0
        return np.array([x0, y0, x1, y1]) / DOWNSAMPLE

    def patch_stats(self, box: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = np.round(box).astype(int)
        patch = self.pixels[max(y0, 0) : max(y1, y0 + 1), max(x0, 0) : max(x1, x0 + 1)]
        return np.array([patch.mean(), patch.std(), np.percentile(patch, 90)]) if patch.size else np.full(3, np.nan)


def mirror_box(box: np.ndarray, own: CanonicalImage, other: CanonicalImage) -> np.ndarray:
    # chest wall at x = 0 in both canonical images; scale by nipple depth and anchor at the nipple row
    ratio = other.nipple[0] / max(own.nipple[0], 1.0)
    x0, y0, x1, y1 = box
    return np.array([x0 * ratio, other.nipple[1] + (y0 - own.nipple[1]) * ratio,
                     x1 * ratio, other.nipple[1] + (y1 - own.nipple[1]) * ratio])


def asymmetry(own_box: np.ndarray, own: CanonicalImage, other: CanonicalImage) -> np.ndarray:
    return own.patch_stats(own_box) - other.patch_stats(mirror_box(own_box, own, other))


def fold_candidates(fold: int, nipples: pd.DataFrame, partners: dict[str, tuple[str, str, str]]) -> pd.DataFrame:
    run_dir = PRIOR_ROOT / BASELINE_FOLD_RUN.format(fold)
    gt, lesions, images = validation_set(fold)
    summary, _, detections = score_run("baseline", run_dir, gt, lesions, images)
    threshold = summary.query("rule == 'centre' and fp_rate == @FP_RATE").threshold.iloc[0]
    miss_type = detections.query("rule == 'centre' and fp_rate == @FP_RATE").set_index("finding_id").miss_type
    predictions = dict(tuple(pd.read_csv(run_dir / "metrics" / "val_predictions.csv").groupby("image_id")))
    gt_by_image = dict(tuple(gt.groupby("image_id")))
    lesion_by_key = lesions.set_index("key")
    rows = []
    for image_id in images:
        preds = predictions.get(image_id)
        if preds is None or image_id not in partners:
            continue
        study_id, laterality, other_id = partners[image_id]
        own = CanonicalImage(image_id, study_id, laterality, nipples.loc[image_id])
        other = CanonicalImage(other_id, study_id, "L" if laterality == "R" else "R", nipples.loc[other_id])
        image_gt = gt_by_image.get(image_id, gt.iloc[:0])
        boxes, scores = preds[BOX_COLUMNS].to_numpy(float), preds.score.to_numpy(float)
        _, is_tp = greedy_match(boxes, scores, image_gt[BOX_COLUMNS].to_numpy(float), "centre")
        for gt_row in image_gt.itertuples():
            lesion = lesion_by_key.loc[gt_row.key] if gt_row.key in lesion_by_key.index else None
            box = own.canonical_box(np.array([getattr(gt_row, c) for c in BOX_COLUMNS]))
            rows.append(candidate_row(fold, image_id, "lesion", np.nan, asymmetry(box, own, other),
                                      lesion.lesion_type if lesion is not None else None,
                                      miss_type.get(lesion.finding_id) if lesion is not None else None))
        for box, score in zip(boxes[(scores >= threshold) & ~is_tp], scores[(scores >= threshold) & ~is_tp]):
            rows.append(candidate_row(fold, image_id, "false_alarm", score, asymmetry(own.canonical_box(box), own, other),
                                      None, "normal_image" if image_id not in gt_by_image else "lesion_image"))
    return pd.DataFrame(rows)


def candidate_row(fold, image_id, kind, score, stats, lesion_type, detail) -> dict:
    return {"fold": fold, "image_id": image_id, "kind": kind, "score": score, "lesion_type": lesion_type, "detail": detail,
            "d_mean": stats[0], "d_std": stats[1], "d_p90": stats[2]}


def contralateral_partners(images: pd.DataFrame) -> dict[str, tuple[str, str, str]]:
    slots = images.set_index(["study_id", "view_position", "laterality"]).image_id
    slots = slots[~slots.index.duplicated()]
    partners = {}
    for (study_id, view, laterality), image_id in slots.items():
        other = slots.get((study_id, view, "L" if laterality == "R" else "R"))
        if other is not None:
            partners[image_id] = (study_id, laterality, other)
    return partners


def separation(candidates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    false_alarms = candidates[candidates.kind == "false_alarm"]
    groups = {"all lesions": candidates[candidates.kind == "lesion"]}
    lesions = groups["all lesions"]
    groups.update({f"type={t}": g for t, g in lesions.groupby("lesion_type")})
    groups.update({f"missed={m}": g for m, g in lesions[lesions.detail != "found"].groupby("detail")})
    for name, group in groups.items():
        row = {"lesion_group": name, "lesions": len(group), "false_alarms": len(false_alarms)}
        for feature in ("d_mean", "d_std", "d_p90"):
            both = pd.concat([group, false_alarms]).dropna(subset=[feature])
            label = (both.kind == "lesion").to_numpy()
            row[f"auc_{feature}"] = roc_auc_score(label, both[feature]) if label.any() and (~label).any() else np.nan
            row[f"median_{feature}_lesion"] = group[feature].median()
        rows.append(row)
    row = {"lesion_group": "(false alarms)", "false_alarms": len(false_alarms)}
    row.update({f"median_{f}_lesion": false_alarms[f].median() for f in ("d_mean", "d_std", "d_p90")})
    return pd.DataFrame(rows + [row])


def main() -> None:
    parser = argparse.ArgumentParser(description="Does left-right asymmetry separate lesions from false alarms?")
    parser.add_argument("--folds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    nipples = load_nipples()
    images = load_records(PriorDetectionConfig(class_set="four_class"))
    partners = contralateral_partners(images[images.split == "training"])
    candidates = pd.concat([fold_candidates(fold, nipples, partners) for fold in args.folds], ignore_index=True)
    candidates.to_csv(OUTPUT_DIR / "candidates.csv", index=False)
    table = separation(candidates)
    table.to_csv(OUTPUT_DIR / "separation.csv", index=False)
    print(f"folds {args.folds}: candidates {candidates.kind.value_counts().to_dict()}, "
          f"false alarms by image {candidates[candidates.kind == 'false_alarm'].detail.value_counts().to_dict()}")
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.precision", 3):
        print(table)


if __name__ == "__main__":
    main()
