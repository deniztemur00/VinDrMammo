import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier

from src.detection.data import load_records
from src.detection.four_view_prior.config import LANDMARKS_DIR, SPACING_CSV
from src.detection.prior_knowledge_detection.compare import agnostic_nms_frame, validation_set
from src.detection.prior_knowledge_detection.config import PriorDetectionConfig
from src.detection.prior_knowledge_detection.folds import assign_folds
from src.detection.zone_analysis import BOX_COLUMNS, MASK_ZONES, ZONE_INFERENCE_DIR, centre_inside

BASELINE_FOLD_RUN = "/home/deniztemur/Results/PriorKnowledge/retinanet_r50_fpn_v2_four_class_e40_baseline_fold{}"
OUTPUT_ROOT = Path("/home/deniztemur/Results/PriorKnowledge/zone_decision")
ZONES = {0: "background", **MASK_ZONES}
PIXELS_PER_ZONE = 200
NUM_FOLDS = 5
AGNOSTIC_NMS_IOU = 0.3
FP_BUDGETS = (0.5, 1.0)
BIAS_GRID = np.arange(-1.5, 3.01, 0.25)
SEARCH_PASSES = 3
SCORE_EPS = 1e-4
FEATURES = ["u_mm", "v_mm", "rel_u", "rel_v", "depth_mm", "pectoral_mm", "is_mlo", "is_right"]


def load_landmarks() -> pd.DataFrame:
    marks = pd.concat([pd.read_csv(LANDMARKS_DIR / f"{v}_landmarks.csv") for v in ("cc", "mlo")], ignore_index=True)
    spacing = pd.read_csv(SPACING_CSV, index_col="image_id").imager_pixel_spacing_row_mm.rename("spacing_mm")
    return marks.set_index("image_id").join(spacing)


def crop_widths(records: pd.DataFrame, image_root: str) -> pd.Series:
    widths = [Image.open(Path(image_root) / study / f"{image}.png").size[0] for study, image in zip(records.study_id, records.image_id)]
    return pd.Series(widths, index=records.image_id.to_numpy(), dtype=float)


def anatomical_features(x: np.ndarray, y: np.ndarray, mark: pd.Series, crop_width: float) -> pd.DataFrame:
    # canonical orientation: right breasts mirrored so the chest wall is at x = 0 and the nipple points right
    right = mark.laterality == "R"
    mirror = (lambda v: crop_width - v) if right else (lambda v: v)
    mm = mark.spacing_mm
    nipple_x, nipple_y = mirror(mark.nipple_x), mark.nipple_y
    xs = mirror(np.asarray(x, float))
    depth = max(nipple_x * mm, 1.0)
    u, v = (nipple_x - xs) * mm, (np.asarray(y, float) - nipple_y) * mm
    pectoral = np.full(len(xs), np.nan)
    if mark.view_position == "MLO" and np.isfinite(mark.get("pectoral_upper_x", np.nan)):
        p1 = np.array([mirror(mark.pectoral_upper_x), mark.pectoral_upper_y])
        p2 = np.array([mirror(mark.pectoral_lower_x), mark.pectoral_lower_y])
        direction = (p2 - p1) / max(np.linalg.norm(p2 - p1), 1e-6)
        pectoral = ((xs - p1[0]) * direction[1] - (np.asarray(y, float) - p1[1]) * direction[0]) * mm
    return pd.DataFrame({"u_mm": u, "v_mm": v, "rel_u": u / depth, "rel_v": v / depth, "depth_mm": depth,
                         "pectoral_mm": pectoral, "is_mlo": float(mark.view_position == "MLO"), "is_right": float(right)})


def zone_training_pixels(image_ids: set[str], marks: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    manifest = pd.read_csv(ZONE_INFERENCE_DIR / "inference_manifest.csv").set_index("image_id")
    rows = []
    for image_id in sorted(image_ids & set(manifest.index) & set(marks.index[marks.detected])):
        meta, mark = manifest.loc[image_id], marks.loc[image_id]
        mask = sitk.GetArrayFromImage(sitk.ReadImage(str(ZONE_INFERENCE_DIR / "predTs" / f"{meta.key}.nii.gz")))[0]
        for zone in np.unique(mask):
            ys, xs = np.nonzero(mask == zone)
            pick = rng.choice(len(xs), min(PIXELS_PER_ZONE, len(xs)), replace=False)
            x_crop = xs[pick] / meta.scale
            x_crop = meta.crop_width - x_crop if meta.flipped else x_crop
            frame = anatomical_features(x_crop, ys[pick] / meta.scale, mark, meta.crop_width)
            rows.append(frame.assign(zone=int(zone), image_id=image_id))
    return pd.concat(rows, ignore_index=True)


def fit_zone_model(pixels: pd.DataFrame) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=3407).fit(pixels[FEATURES], pixels.zone)


def candidate_zones(candidates: pd.DataFrame, model, marks: pd.DataFrame, widths: pd.Series) -> pd.DataFrame:
    parts = []
    for image_id, frame in candidates.groupby("image_id"):
        if image_id not in marks.index or not marks.loc[image_id, "detected"]:
            parts.append(frame.assign(zone="background", zone_confidence=np.nan))
            continue
        cx = (frame.crp_xmin + frame.crp_xmax).to_numpy() / 2
        cy = (frame.crp_ymin + frame.crp_ymax).to_numpy() / 2
        proba = model.predict_proba(anatomical_features(cx, cy, marks.loc[image_id], widths[image_id])[FEATURES])
        best = proba.argmax(axis=1)
        parts.append(frame.assign(zone=[ZONES[int(model.classes_[b])] for b in best], zone_confidence=proba.max(axis=1)))
    return pd.concat(parts)


def fold_candidates(fold: int, records: pd.DataFrame) -> pd.DataFrame:
    preds = pd.read_csv(Path(BASELINE_FOLD_RUN.format(fold)) / "metrics" / "val_predictions.csv")
    preds = pd.concat([agnostic_nms_frame(g, AGNOSTIC_NMS_IOU) for _, g in preds.groupby("image_id")])
    gt = records.set_index("image_id").boxes
    on_lesion, lesion_index = [], []
    for image_id, frame in preds.groupby("image_id", sort=False):
        boxes = gt.get(image_id, np.zeros((0, 4)))
        inside = centre_inside(frame[BOX_COLUMNS].to_numpy(float), boxes) if len(boxes) else np.zeros((len(frame), 1), bool)
        on_lesion.append(pd.Series(inside.any(axis=1), index=frame.index))
        lesion_index.append(pd.Series(np.where(inside.any(axis=1), inside.argmax(axis=1), -1), index=frame.index))
    return preds.assign(fold=fold, on_lesion=pd.concat(on_lesion), lesion_index=pd.concat(lesion_index))


def sensitivity_at_budget(candidates: pd.DataFrame, num_images: int, num_lesions: int, budget: float, logits: np.ndarray) -> float:
    frame = candidates.assign(logit=logits)
    on = frame[frame.on_lesion]
    best = on.groupby(["image_id", "lesion_index"]).logit.max()
    duplicates = on.logit.to_numpy()[on.logit.to_numpy() < on.groupby(["image_id", "lesion_index"]).logit.transform("max").to_numpy()]
    false_alarms = np.sort(np.concatenate([frame.loc[~frame.on_lesion, "logit"].to_numpy(), duplicates]))[::-1]
    allowed = int(budget * num_images)
    threshold = false_alarms[allowed] if allowed < len(false_alarms) else -np.inf
    return float((best > threshold).sum() / num_lesions)


def fit_zone_offsets(candidates: pd.DataFrame, sizes: dict[int, tuple[int, int]], weights: dict[str, float]) -> dict[str, float]:
    zones = [z for z in ZONES.values() if z != "background" and (candidates.zone == z).any()]
    base = np.log(candidates.score.clip(SCORE_EPS, 1 - SCORE_EPS) / (1 - candidates.score.clip(SCORE_EPS, 1 - SCORE_EPS))).to_numpy()
    offsets = {z: 0.0 for z in zones}

    def objective(current: dict[str, float]) -> float:
        logits = base + candidates.zone.map(current).fillna(0.0).to_numpy()
        return float(np.mean([
            sensitivity_at_budget(candidates[candidates.fold == f], *sizes[f], budget, logits[(candidates.fold == f).to_numpy()])
            for f in sizes for budget in FP_BUDGETS
        ]))

    for _ in range(SEARCH_PASSES):
        for zone in zones:
            scores = {b: objective({**offsets, zone: b}) for b in BIAS_GRID}
            offsets[zone] = max(scores, key=scores.get)
    return offsets


def main() -> None:
    parser = argparse.ArgumentParser(description="Zone-aware decision rule: zone log-odds offsets fitted on folds != --fold.")
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    cfg = PriorDetectionConfig(class_set="four_class")
    records = load_records(cfg)
    training = records[records.split == "training"]
    folds = assign_folds(training, NUM_FOLDS, cfg.seed)
    image_fold = training.study_id.map(folds).set_axis(training.image_id)
    marks = load_landmarks()
    widths = crop_widths(training, cfg.image_root)
    rng = np.random.default_rng(cfg.seed)

    lesion_images = set(training[training.is_positive | training.has_untargeted].image_id)
    pixels = zone_training_pixels({i for i in lesion_images if image_fold[i] != args.fold}, marks, rng)
    held_pixels = zone_training_pixels({i for i in lesion_images if image_fold[i] == args.fold}, marks, rng)
    model = fit_zone_model(pixels)
    agreement = (model.predict(held_pixels[FEATURES]) == held_pixels.zone).groupby(held_pixels.zone).mean()
    print(f"zone model: {len(pixels)} training pixels; held-out fold {args.fold} pixel agreement with nnU-Net by zone:",
          {ZONES[int(z)]: round(a, 3) for z, a in agreement.items()})

    candidates = pd.concat([fold_candidates(f, training) for f in range(NUM_FOLDS)], ignore_index=True)
    candidates = candidate_zones(candidates, model, marks, widths)
    sizes = {}
    for f in range(NUM_FOLDS):
        gt, lesions, images = validation_set(f)
        sizes[f] = (len(images), len(gt))
    print("candidates by zone:", candidates.zone.value_counts().to_dict())

    results = {}
    for name, weights in {"equal_weights": {}}.items():
        train_folds = {f: s for f, s in sizes.items() if f != args.fold}
        offsets = fit_zone_offsets(candidates[candidates.fold != args.fold], train_folds, weights)
        results[name] = offsets
        print(f"{name}: zone log-odds offsets fitted on folds {sorted(train_folds)}: {offsets}")
        held = candidates[candidates.fold == args.fold]
        logit = np.log(held.score.clip(SCORE_EPS, 1 - SCORE_EPS) / (1 - held.score.clip(SCORE_EPS, 1 - SCORE_EPS)))
        adjusted = 1 / (1 + np.exp(-(logit + held.zone.map(offsets).fillna(0.0))))
        out = OUTPUT_ROOT / f"zone_offsets_{name}_fold{args.fold}" / "metrics"
        out.mkdir(parents=True, exist_ok=True)
        held.assign(score=adjusted)[["image_id", "study_id", "label", "score", *BOX_COLUMNS]].to_csv(out / "val_predictions.csv", index=False)
        print(f"  held-out fold {args.fold} predictions -> {out}")
    pd.DataFrame(results).to_csv(OUTPUT_ROOT / f"offsets_fold{args.fold}.csv")


if __name__ == "__main__":
    main()
