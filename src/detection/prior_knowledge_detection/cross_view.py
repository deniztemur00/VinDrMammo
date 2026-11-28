import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.stats import shapiro

from src.detection.prior_knowledge_detection.compare import score_run, validation_set
from src.detection.zone_analysis import BOX_COLUMNS, ZONE_INFERENCE_DIR, breast_mask, canonical_boxes, centre_inside

PRIOR_ROOT = Path("/home/deniztemur/Results/PriorKnowledge")
BASELINE_FOLD_RUN = "retinanet_r50_fpn_v2_four_class_e40_baseline_fold{}"
OUTPUT_DIR = PRIOR_ROOT / "cross_view_feasibility"
SPACING_CSV = Path(__file__).resolve().parents[3] / "vindrmammo_voxel_info/voxel_spacing_per_image.csv"
RETROAREOLAR_LABEL = 1
NIPPLE_ROW_HALF_WIDTH = 5
FP_RATES = (0.5, 1.0)


def load_manifest() -> pd.DataFrame:
    manifest = pd.read_csv(ZONE_INFERENCE_DIR / "inference_manifest.csv")
    spacing = pd.read_csv(SPACING_CSV, usecols=["image_id", "imager_pixel_spacing_row_mm"])
    manifest = manifest.merge(spacing, on="image_id", validate="one_to_one")
    manifest["mm_per_canonical_px"] = manifest.imager_pixel_spacing_row_mm / manifest.scale
    return manifest.set_index("image_id")


def nipple_point(image: np.ndarray, zones: np.ndarray) -> tuple[float, float]:
    rows, _ = np.nonzero(zones == RETROAREOLAR_LABEL)
    if not len(rows):
        return np.nan, np.nan
    centre_row = int(rows.mean())
    band = breast_mask(image)[max(0, centre_row - NIPPLE_ROW_HALF_WIDTH) : centre_row + NIPPLE_ROW_HALF_WIDTH + 1]
    columns = np.nonzero(band.any(axis=0))[0]
    return (float(columns.max()), float(centre_row)) if len(columns) else (np.nan, np.nan)


def nipple_points(manifest: pd.DataFrame, cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_csv(cache, index_col="image_id")
    rows = []
    for image_id, meta in manifest.iterrows():
        image = sitk.GetArrayFromImage(sitk.ReadImage(str(ZONE_INFERENCE_DIR / "imagesTs" / f"{meta.key}_0000.nii.gz")))[0]
        zones = sitk.GetArrayFromImage(sitk.ReadImage(str(ZONE_INFERENCE_DIR / "predTs" / f"{meta.key}.nii.gz")))[0]
        x, y = nipple_point(image, zones)
        rows.append({"image_id": image_id, "nipple_x": x, "nipple_y": y})
    nipples = pd.DataFrame(rows).set_index("image_id")
    nipples.to_csv(cache)
    return nipples


def nipple_distance_mm(boxes: np.ndarray, image_id: str, manifest: pd.DataFrame, nipples: pd.DataFrame) -> np.ndarray:
    meta, nipple = manifest.loc[image_id], nipples.loc[image_id]
    canonical = canonical_boxes(np.asarray(boxes, float).reshape(-1, 4), meta)
    cx, cy = (canonical[:, 0] + canonical[:, 2]) / 2, (canonical[:, 1] + canonical[:, 3]) / 2
    return np.hypot(cx - nipple.nipple_x, cy - nipple.nipple_y) * meta.mm_per_canonical_px


def fold_detections(folds: list[int]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    lesion_parts, detection_parts, predictions = [], [], {}
    for fold in folds:
        run_dir = PRIOR_ROOT / BASELINE_FOLD_RUN.format(fold)
        gt, lesions, images = validation_set(fold)
        _, _, detections = score_run("baseline", run_dir, gt, lesions, images)
        lesion_parts.append(lesions.assign(fold=fold))
        detection_parts.append(detections[detections.rule == "centre"])
        preds = pd.read_csv(run_dir / "metrics" / "val_predictions.csv")
        predictions.update(dict(tuple(preds.groupby("image_id"))))
    return pd.concat(lesion_parts, ignore_index=True), pd.concat(detection_parts, ignore_index=True), predictions


def pair_lesions(lesions: pd.DataFrame) -> pd.DataFrame:
    counts = lesions.groupby(["study_id", "laterality", "view"]).size().unstack("view", fill_value=0)
    lesions = lesions.join(counts.rename(columns=lambda v: f"n_{v}"), on=["study_id", "laterality"])
    other = np.where(lesions.view == "CC", lesions.n_MLO, lesions.n_CC)
    lesions["pairing"] = np.select(
        [other == 0, (lesions.n_CC == 1) & (lesions.n_MLO == 1)], ["no_box_in_other_view", "one_to_one"], "multiple"
    )
    partners = lesions[lesions.pairing == "one_to_one"].set_index(["study_id", "laterality", "view"]).finding_id
    flipped_view = lesions.view.map({"CC": "MLO", "MLO": "CC"})
    keys = list(zip(lesions.study_id, lesions.laterality, flipped_view))
    lesions["partner_id"] = [partners.get(key) if p == "one_to_one" else None for key, p in zip(keys, lesions.pairing)]
    return lesions


def rescue_ceiling(lesions: pd.DataFrame, detections: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rate in FP_RATES:
        detected = detections[detections.fp_rate == rate].set_index("finding_id").detected
        missed = lesions[~lesions.finding_id.map(detected)]
        paired = missed[missed.pairing == "one_to_one"]
        partner_found = paired.partner_id.map(detected)
        rows.append({
            "fp_rate": rate, "lesions": len(lesions), "missed": len(missed),
            "missed_no_box_in_other_view": int((missed.pairing == "no_box_in_other_view").sum()),
            "missed_multiple_lesions": int((missed.pairing == "multiple").sum()),
            "missed_one_to_one": len(paired), "partner_detected": int(partner_found.sum()),
            "rescue_ceiling_of_all_misses": partner_found.sum() / len(missed),
        })
    return pd.DataFrame(rows)


def distance_differences(lesions: pd.DataFrame) -> pd.DataFrame:
    cc = lesions[(lesions.pairing == "one_to_one") & (lesions.view == "CC")].set_index("partner_id")
    mlo = lesions.set_index("finding_id").loc[cc.index]
    return pd.DataFrame({
        "study_id": cc.study_id.to_numpy(), "lesion_type": cc.lesion_type.to_numpy(),
        "d_cc_mm": cc.nipple_mm.to_numpy(), "d_mlo_mm": mlo.nipple_mm.to_numpy(),
    }).assign(delta_mm=lambda d: d.d_cc_mm - d.d_mlo_mm)


def gaussian_fit(differences: pd.DataFrame) -> pd.DataFrame:
    delta = differences.delta_mm.dropna().to_numpy()
    mad_sigma = 1.4826 * np.median(np.abs(delta - np.median(delta)))
    return pd.DataFrame([{
        "pairs": len(delta), "mean_mm": delta.mean(), "sd_mm": delta.std(ddof=1), "median_mm": np.median(delta),
        "robust_sigma_mm": mad_sigma, "abs_p50_mm": np.percentile(np.abs(delta), 50),
        "abs_p90_mm": np.percentile(np.abs(delta), 90), "shapiro_p": shapiro(delta).pvalue,
        "within_1_robust_sigma": np.mean(np.abs(delta - np.median(delta)) <= mad_sigma),
        "within_2_robust_sigma": np.mean(np.abs(delta - np.median(delta)) <= 2 * mad_sigma),
    }])


def best_hit_box(preds: pd.DataFrame, gt_box: np.ndarray) -> tuple[np.ndarray, float]:
    inside = centre_inside(preds[BOX_COLUMNS].to_numpy(float), gt_box.reshape(1, 4))[:, 0]
    if not inside.any():
        return None, np.nan
    best = preds[inside].score.idxmax()
    return preds.loc[best, BOX_COLUMNS].to_numpy(float), float(preds.loc[best, "score"])


def candidate_separation(
    lesions: pd.DataFrame, detections: pd.DataFrame, predictions: dict[str, pd.DataFrame],
    manifest: pd.DataFrame, nipples: pd.DataFrame, sigma_mm: float, rate: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    detected = detections[detections.fp_rate == rate].set_index("finding_id").detected
    by_id = lesions.set_index("finding_id")
    gt_by_image = {image_id: g[BOX_COLUMNS].to_numpy(float) for image_id, g in lesions.groupby("image_id")}
    rows = []
    for finding_id, lesion in by_id.iterrows():
        if lesion.pairing != "one_to_one" or detected[finding_id] or not detected[lesion.partner_id]:
            continue
        partner = by_id.loc[lesion.partner_id]
        partner_box, _ = best_hit_box(predictions[partner.image_id], partner[BOX_COLUMNS].to_numpy(float))
        preds = predictions.get(lesion.image_id)
        true_box, true_score = best_hit_box(preds, lesion[BOX_COLUMNS].to_numpy(float)) if preds is not None else (None, np.nan)
        if partner_box is None or true_box is None:
            rows.append({"finding_id": finding_id, "has_true_candidate": False})
            continue
        boxes, scores = preds[BOX_COLUMNS].to_numpy(float), preds.score.to_numpy(float)
        on_any_lesion = centre_inside(boxes, gt_by_image[lesion.image_id]).any(axis=1)
        partner_mm = nipple_distance_mm(partner_box, partner.image_id, manifest, nipples)[0]
        gap = np.abs(nipple_distance_mm(boxes, lesion.image_id, manifest, nipples) - partner_mm)
        true_gap = abs(nipple_distance_mm(true_box, lesion.image_id, manifest, nipples)[0] - partner_mm)
        false_gap, false_scores = gap[~on_any_lesion], scores[~on_any_lesion]
        reweighted = lambda s, g: s * np.exp(-0.5 * (g / sigma_mm) ** 2)
        rows.append({
            "finding_id": finding_id, "has_true_candidate": True, "true_score": true_score, "true_gap_mm": true_gap,
            "false_candidates": len(false_gap), "median_false_gap_mm": np.median(false_gap) if len(false_gap) else np.nan,
            "rank_by_score": 1 + int((false_scores > true_score).sum()),
            "rank_reweighted": 1 + int((reweighted(false_scores, false_gap) > reweighted(true_score, true_gap)).sum()),
        })
    per_lesion = pd.DataFrame(rows)
    with_true = per_lesion[per_lesion.has_true_candidate]
    gaps_true = with_true.true_gap_mm.to_numpy()
    summary = pd.DataFrame([{
        "fp_rate": rate, "missed_with_detected_partner": len(per_lesion),
        "no_candidate_on_lesion": int((~per_lesion.has_true_candidate).sum()), "with_candidate": len(with_true),
        "median_true_gap_mm": np.median(gaps_true) if len(gaps_true) else np.nan,
        "median_false_gap_mm": with_true.median_false_gap_mm.median(),
        "median_rank_by_score": with_true.rank_by_score.median(), "median_rank_reweighted": with_true.rank_reweighted.median(),
        "rank1_by_score": int((with_true.rank_by_score == 1).sum()), "rank1_reweighted": int((with_true.rank_reweighted == 1).sum()),
        "rank_improved": int((with_true.rank_reweighted < with_true.rank_by_score).sum()),
        "rank_worsened": int((with_true.rank_reweighted > with_true.rank_by_score).sum()),
    }])
    return summary, per_lesion


def main() -> None:
    parser = argparse.ArgumentParser(description="Feasibility of a CC<->MLO nipple-distance prior on OOF predictions.")
    parser.add_argument("--folds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    nipples = nipple_points(manifest, OUTPUT_DIR / "nipple_points.csv")
    print(f"nipple found in {int(nipples.nipple_x.notna().sum())}/{len(nipples)} lesion images")

    lesions, detections, predictions = fold_detections(args.folds)
    lesions = lesions[lesions.image_id.isin(nipples.index[nipples.nipple_x.notna()])]
    lesions["nipple_mm"] = [
        nipple_distance_mm(row[BOX_COLUMNS].to_numpy(float), row.image_id, manifest, nipples)[0]
        for _, row in lesions.iterrows()
    ]
    lesions = pair_lesions(lesions)
    print(f"folds {args.folds}: lesions {len(lesions)}, pairing {lesions.pairing.value_counts().to_dict()}")

    differences = distance_differences(lesions)
    fit = gaussian_fit(differences)
    sigma = float(fit.robust_sigma_mm.iloc[0])
    separation = [candidate_separation(lesions, detections, predictions, manifest, nipples, sigma, r) for r in FP_RATES]
    tables = {
        "rescue_ceiling": rescue_ceiling(lesions, detections),
        "gaussian_fit": fit,
        "delta_by_lesion_type": differences.groupby("lesion_type").delta_mm.describe(),
        "candidate_separation": pd.concat([s for s, _ in separation], ignore_index=True),
    }
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.precision", 3):
        for name, table in tables.items():
            table.to_csv(OUTPUT_DIR / f"{name}.csv")
            print(f"\n== {name} ==\n{table}")
    lesions.to_csv(OUTPUT_DIR / "lesions_with_pairs.csv", index=False)
    differences.to_csv(OUTPUT_DIR / "pair_differences.csv", index=False)
    for (_, per_lesion), rate in zip(separation, FP_RATES):
        per_lesion.to_csv(OUTPUT_DIR / f"candidate_separation_fp{rate}.csv", index=False)


if __name__ == "__main__":
    main()
