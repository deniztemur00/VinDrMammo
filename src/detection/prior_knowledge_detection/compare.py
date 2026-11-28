import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from torchvision.ops import nms

from src.detection.data import load_records
from src.detection.prior_knowledge_detection.config import PriorDetectionConfig
from src.detection.prior_knowledge_detection.folds import prior_splits
from src.detection.zone_analysis import (
    BOX_COLUMNS,
    build_lesion_table,
    load_ground_truth,
    match_run,
    study_resampling_weights,
    threshold_at_fp_rate,
)

BASELINE_RUN = Path("/home/deniztemur/Results/Detection/retinanet_r50_fpn_v2_four_class_e40")
OUTPUT_ROOT = Path("/home/deniztemur/Results/PriorKnowledge/comparisons")
FP_RATES = (0.5, 1.0)
FROC_RATES = (0.1, 0.25, 0.5, 1.0, 2.0)
RULES = ("centre", "iou30")


def validation_set(fold: Optional[int] = None) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    cfg = PriorDetectionConfig(class_set="four_class", fold=fold)
    val_images = prior_splits(load_records(cfg), cfg)["val"]
    gt, _ = load_ground_truth("training")
    gt = gt[gt.image_id.isin(set(val_images.image_id))].reset_index(drop=True)
    lesions = build_lesion_table()
    lesions = lesions[lesions.key.isin(set(gt.key))].reset_index(drop=True)
    lesions["size_tertile"] = pd.qcut(lesions.box_area, 3, labels=["small", "medium", "large"])
    return gt, lesions, sorted(val_images.image_id)


def load_val_predictions(run_dir: Path, agnostic_nms_iou: Optional[float] = None) -> dict[str, pd.DataFrame]:
    preds = pd.read_csv(run_dir / "metrics" / "val_predictions.csv")
    by_image = dict(tuple(preds.groupby("image_id")))
    if agnostic_nms_iou is None:
        return by_image
    return {image_id: agnostic_nms_frame(frame, agnostic_nms_iou) for image_id, frame in by_image.items()}


def agnostic_nms_frame(frame: pd.DataFrame, iou: float) -> pd.DataFrame:
    keep = nms(torch.tensor(frame[BOX_COLUMNS].to_numpy(float)), torch.tensor(frame.score.to_numpy(float)), iou)
    return frame.iloc[keep.numpy()]


def score_run(
    name: str, run_dir: Path, gt: pd.DataFrame, lesions: pd.DataFrame, images: list[str],
    agnostic_nms_iou: Optional[float] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    predictions = load_val_predictions(run_dir, agnostic_nms_iou)
    summary, froc, detections = [], [], []
    for rule in RULES:
        hits, scores, is_tp = match_run(predictions, gt, images, rule)
        lesion_hits = hits.reindex(lesions.key).to_numpy()
        for rate in sorted(set(FP_RATES) | set(FROC_RATES)):
            threshold = threshold_at_fp_rate(scores, is_tp, len(images), rate)
            sensitivity = float((lesion_hits >= threshold).mean())
            froc.append({"model": name, "rule": rule, "fp_rate": rate, "sensitivity": sensitivity})
            if rate not in FP_RATES:
                continue
            summary.append({
                "model": name, "rule": rule, "fp_rate": rate, "threshold": threshold,
                "achieved_fp_per_image": float(((scores >= threshold) & ~is_tp).sum() / len(images)),
                "sensitivity": sensitivity, "found": int((lesion_hits >= threshold).sum()), "lesions": len(lesions),
            })
            detections.append(lesions[["finding_id", "study_id", "lesion_type", "size_tertile", "zone"]].assign(
                model=name, rule=rule, fp_rate=rate, hit_score=lesion_hits, threshold=threshold,
                detected=lesion_hits >= threshold, miss_type=miss_types(lesion_hits, threshold),
            ))
    return pd.DataFrame(summary), pd.DataFrame(froc), pd.concat(detections, ignore_index=True)


def miss_types(hit_scores: np.ndarray, threshold: float) -> np.ndarray:
    return np.select(
        [hit_scores >= threshold, hit_scores >= threshold / 2, np.isfinite(hit_scores)],
        ["found", "near_miss", "weak_box"],
        default="no_box",
    )


def paired_comparison(detections: pd.DataFrame, baseline: str, lever: str) -> pd.DataFrame:
    rows = []
    for (rule, rate), group in detections.groupby(["rule", "fp_rate"]):
        wide = group.pivot(index="finding_id", columns="model", values="detected")
        studies = group.drop_duplicates("finding_id").set_index("finding_id").study_id.reindex(wide.index)
        gained = int((wide[lever] & ~wide[baseline]).sum())
        lost = int((~wide[lever] & wide[baseline]).sum())
        low, high = bootstrap_difference(wide[lever].to_numpy(), wide[baseline].to_numpy(), studies)
        rows.append({
            "rule": rule, "fp_rate": rate, "baseline_sens": wide[baseline].mean(), "lever_sens": wide[lever].mean(),
            "difference": wide[lever].mean() - wide[baseline].mean(), "ci_low": low, "ci_high": high,
            "gained": gained, "lost": lost,
            "mcnemar_p": binomtest(gained, gained + lost).pvalue if gained + lost else 1.0,
        })
    return pd.DataFrame(rows)


def bootstrap_difference(lever: np.ndarray, baseline: np.ndarray, study_ids: pd.Series) -> tuple[float, float]:
    weights, studies = study_resampling_weights(study_ids)
    index = studies.get_indexer(study_ids)
    n = weights @ np.bincount(index, minlength=len(studies))
    delta = weights @ np.bincount(index, weights=lever.astype(float) - baseline.astype(float), minlength=len(studies))
    return tuple(np.percentile(delta / n, [2.5, 97.5]))


def miss_breakdown(detections: pd.DataFrame, by: str) -> pd.DataFrame:
    primary = detections[(detections.rule == "centre") & (detections.fp_rate == 1.0)]
    return primary.pivot_table(index=[by], columns=["model", "miss_type"], values="finding_id",
                               aggfunc="count", fill_value=0, observed=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare a prior-knowledge run with the baseline on the val split.")
    parser.add_argument("--lever_run", type=Path, required=True)
    parser.add_argument("--baseline_run", type=Path, default=BASELINE_RUN)
    parser.add_argument("--fold", type=int, default=None, help="score the held-out fold instead of the official val split")
    parser.add_argument("--agnostic_nms_iou", type=float, default=None, help="class-agnostic NMS on both runs (off by default)")
    args = parser.parse_args()
    suffix = f"_agnostic{args.agnostic_nms_iou}" if args.agnostic_nms_iou is not None else ""
    out_dir = OUTPUT_ROOT / f"{args.lever_run.name}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    gt, lesions, images = validation_set(args.fold)
    print(f"val images {len(images)}, GT boxes {len(gt)}, lesion set {len(lesions)}, zones {lesions.zone.value_counts().to_dict()}")
    names = {"baseline": args.baseline_run, "lever": args.lever_run}
    scored = [score_run(name, run_dir, gt, lesions, images, args.agnostic_nms_iou) for name, run_dir in names.items()]
    summary, froc, detections = (pd.concat(parts, ignore_index=True) for parts in zip(*scored))
    paired = paired_comparison(detections, "baseline", "lever")
    froc_wide = froc.pivot_table(index=["rule", "model"], columns="fp_rate", values="sensitivity")
    froc_wide["mean"] = froc_wide[list(FROC_RATES)].mean(axis=1)

    tables = {
        "operating_points": summary, "froc": froc_wide, "paired": paired,
        "miss_type": miss_breakdown(detections, "rule"), "miss_by_lesion_type": miss_breakdown(detections, "lesion_type"),
        "miss_by_size": miss_breakdown(detections, "size_tertile"), "miss_by_zone": miss_breakdown(detections, "zone"),
    }
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.precision", 3):
        for name, table in tables.items():
            table.to_csv(out_dir / f"{name}.csv")
            print(f"\n== {name} ==\n{table}")
    detections.to_csv(out_dir / "lesion_detections.csv", index=False)


if __name__ == "__main__":
    main()
