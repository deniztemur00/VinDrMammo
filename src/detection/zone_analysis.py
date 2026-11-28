import argparse
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from matplotlib.patches import Rectangle
from skimage.filters import threshold_otsu
from scipy.stats import fisher_exact, mannwhitneyu
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportion_confint

from src.detection.config import CLASS_SETS, PROJECT_ROOT

SEED = 3407
BOX_COLUMNS = ["crp_xmin", "crp_ymin", "crp_xmax", "crp_ymax"]
CATEGORY_TO_CLASS = CLASS_SETS["four_class"]
FINDINGS_CSV = PROJECT_ROOT / "export/fz_findings.csv"
ZONES_CSV = PROJECT_ROOT / "export/fz_zone_assignment.csv"
SEGFORMER_ZONES_CSV = PROJECT_ROOT / ".scratch/segformer_2026-10-24/fz_zone_assignment_segformer_b5.csv"
DATASET_CSV = PROJECT_ROOT / "metadata/all_dataset_with_cropped_coords.csv"
OUTPUT_ROOT = Path("/home/deniztemur/Results/ZoneAnalysis")
DETECTION_ROOT = Path("/home/deniztemur/Results/Detection")
FOUR_CLASS_RUNS = {
    "RT-DETRv2": "rtdetrv2_r50_four_class_e40",
    "D-FINE-L": "dfine_l_four_class_e40",
    "Faster R-CNN v2": "fasterrcnn_r50_fpn_v2_four_class_e40",
    "RetinaNet v2": "retinanet_r50_fpn_v2_four_class_e40",
    "YOLO11-L": "yolo11l_four_class_e40",
    "MedROV": "medrov_four_class_e40",
}
MAMMO_CLIP = "Mammo-CLIP"
RUNS = {**FOUR_CLASS_RUNS, MAMMO_CLIP: "mammo_clip_retinanet_released"}
MAMMO_CLIP_CLASSES = {"Mass", "Calcification"}
FP_RATES = (0.5, 1.0)
RULES = ("centre", "iou30", "centre_per_class")
IOU_HIT = 0.3
BOOTSTRAP_RESAMPLES = 2000
MIN_ANALYSABLE_ZONE = 10
ADJUSTED_CONTRASTS = {
    "CC no-mans_land": {"views": ["CC"], "zones": ["no-mans_land"]},
    "MLO milky_way": {"views": ["MLO"], "zones": ["milky_way"]},
    "retroareolar (CC+MLO)": {"views": ["CC", "MLO"], "zones": ["retroareolar"]},
    "any forbidden zone": {"views": ["CC", "MLO"], "zones": ["no-mans_land", "milky_way", "retroareolar", "inner_half"]},
}
COVARIATES = "C(lesion_type) + log_area + C(density) + C(model)"
ZONE_INFERENCE_DIR = PROJECT_ROOT / ".scratch/fz_inference_2026-09-19"
MASK_ZONES = {1: "retroareolar", 2: "inner_half", 3: "no-mans_land", 4: "milky_way"}
VIEW_TARGET = {"CC": "no-mans_land", "MLO": "milky_way"}
ZONE_COLORS = {"no-mans_land": "#2a78d6", "milky_way": "#2a78d6", "retroareolar": "#eb6834", "inner_half": "#1baf7a"}
ZONE_LABELS = {"background": "background", "no-mans_land": "no-man's land", "milky_way": "milky way",
               "retroareolar": "retroareolar", "inner_half": "medial half"}
NEUTRAL = "#8a8983"
TEXT_MUTED = "#6b6a64"
GRID = "#e4e3dd"
PREDICTION_COLOR = "#e34948"


def box_key(df: pd.DataFrame) -> pd.Series:
    rounded = df[BOX_COLUMNS].round(1).astype(str)
    return df.image_id + "|" + rounded.agg("|".join, axis=1)


def verify_findings_join() -> int:
    dataset = pd.read_csv(DATASET_CSV)
    dataset = dataset[dataset.finding_categories != "['No Finding']"]
    findings = pd.read_csv(FINDINGS_CSV)
    joined = findings.assign(key=box_key(findings)).merge(
        dataset.assign(key=box_key(dataset))[["key"]], on="key", how="inner", validate="one_to_one"
    )
    if len(joined) != len(findings) or len(findings) != len(dataset):
        raise ValueError(f"join mismatch: {len(joined)} joined, {len(findings)} findings, {len(dataset)} dataset rows")
    return len(joined)


def load_zones(path: Path, suffix: str) -> pd.DataFrame:
    zones = pd.read_csv(path)[["finding_id", "zone", "center_zone", "zone_frac"]]
    return zones.rename(columns={c: f"{c}{suffix}" for c in ["zone", "center_zone", "zone_frac"]})


def build_lesion_table() -> pd.DataFrame:
    findings = pd.read_csv(FINDINGS_CSV)
    lesions = findings[findings.is_primary & findings.primary_category.isin(CATEGORY_TO_CLASS)].copy()
    lesions = lesions.assign(key=box_key(lesions)).drop_duplicates("key")
    lesions = lesions.merge(load_zones(ZONES_CSV, ""), on="finding_id", validate="one_to_one")
    lesions = lesions.merge(load_zones(SEGFORMER_ZONES_CSV, "_segformer"), on="finding_id", validate="one_to_one")
    lesions["lesion_type"] = lesions.primary_category.map(CATEGORY_TO_CLASS)
    lesions["box_area"] = lesions.box_width * lesions.box_height
    lesions["box_area_rel_breast"] = lesions.box_area_frac
    lesions["density"] = lesions.breast_density.str.replace("DENSITY ", "", regex=False)
    lesions["view"] = lesions.view_position
    columns = [
        "finding_id", "image_id", "study_id", "split", "laterality", "view", "lesion_type", "primary_category",
        "finding_categories", "zone", "center_zone", "zone_frac", "zone_segformer", "center_zone_segformer",
        "zone_frac_segformer", *BOX_COLUMNS, "box_area", "box_area_rel_breast", "density", "finding_birads",
        "breast_birads", "key",
    ]
    return lesions[columns].reset_index(drop=True)


def zone_count_table(lesions: pd.DataFrame, zone_column: str = "zone") -> pd.DataFrame:
    table = pd.crosstab([lesions.view, lesions[zone_column]], lesions.lesion_type, margins=True, margins_name="All")
    return table


def load_test_ground_truth() -> tuple[pd.DataFrame, list[str]]:
    return load_ground_truth("test")


def load_ground_truth(split: str) -> tuple[pd.DataFrame, list[str]]:
    dataset = pd.read_csv(DATASET_CSV)
    test_images = sorted(dataset[dataset.split == split].image_id.unique())
    boxes = dataset[(dataset.split == split) & (dataset.finding_categories != "['No Finding']")].copy()
    boxes["classes"] = boxes.finding_categories.apply(
        lambda s: frozenset(CATEGORY_TO_CLASS[c] for c in eval(s) if c in CATEGORY_TO_CLASS)
    )
    boxes = boxes[boxes.classes.apply(len) > 0].assign(key=box_key(boxes[boxes.classes.apply(len) > 0]))
    merged = boxes.groupby("key").agg(
        image_id=("image_id", "first"), **{c: (c, "first") for c in BOX_COLUMNS}, classes=("classes", lambda s: frozenset().union(*s))
    )
    return merged.reset_index(), test_images


def load_predictions(run: str) -> dict[str, pd.DataFrame]:
    preds = pd.read_csv(DETECTION_ROOT / run / "metrics" / "test_predictions.csv")
    return dict(tuple(preds.groupby("image_id")))


def pairwise_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def centre_inside(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    cx = (pred[:, 0] + pred[:, 2]) / 2
    cy = (pred[:, 1] + pred[:, 3]) / 2
    return (
        (cx[:, None] >= gt[None, :, 0]) & (cx[:, None] <= gt[None, :, 2])
        & (cy[:, None] >= gt[None, :, 1]) & (cy[:, None] <= gt[None, :, 3])
    )


def greedy_match(
    pred_boxes: np.ndarray, pred_scores: np.ndarray, gt_boxes: np.ndarray, rule: str
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (hit score per GT, -inf if never hit; is_tp per prediction) for predictions processed by score."""
    gt_hit = np.full(len(gt_boxes), -np.inf)
    is_tp = np.zeros(len(pred_boxes), dtype=bool)
    if not len(gt_boxes) or not len(pred_boxes):
        return gt_hit, is_tp
    ious = pairwise_iou(pred_boxes, gt_boxes)
    eligible = centre_inside(pred_boxes, gt_boxes) if rule.startswith("centre") else ious >= IOU_HIT
    for det in np.argsort(-pred_scores, kind="stable"):
        candidates = eligible[det] & np.isinf(gt_hit)
        if candidates.any():
            best = int(np.argmax(np.where(candidates, ious[det], -1.0)))
            gt_hit[best] = pred_scores[det]
            is_tp[det] = True
    return gt_hit, is_tp


def match_run(
    predictions: dict[str, pd.DataFrame], gt: pd.DataFrame, test_images: list[str], rule: str
) -> tuple[pd.Series, np.ndarray, np.ndarray]:
    """Returns (hit score per GT key, all prediction scores, is_tp per prediction)."""
    groups = [None] if rule != "centre_per_class" else sorted(set().union(*gt.classes))
    gt_by_image = dict(tuple(gt.groupby("image_id")))
    hits, scores, tps = {}, [], []
    for image_id in test_images:
        preds = predictions.get(image_id)
        image_gt = gt_by_image.get(image_id, gt.iloc[:0])
        for cls in groups:
            p = preds if preds is None or cls is None else preds[preds.label == cls]
            g = image_gt if cls is None else image_gt[np.array([cls in c for c in image_gt.classes], dtype=bool)]
            p_boxes = p[BOX_COLUMNS].to_numpy(float) if p is not None else np.zeros((0, 4))
            p_scores = p.score.to_numpy(float) if p is not None else np.zeros(0)
            gt_hit, is_tp = greedy_match(p_boxes, p_scores, g[BOX_COLUMNS].to_numpy(float), rule)
            for key, score in zip(g.key, gt_hit):
                hits[key] = max(hits.get(key, -np.inf), score)
            scores.append(p_scores)
            tps.append(is_tp)
    return pd.Series(hits, dtype=float), np.concatenate(scores), np.concatenate(tps)


def threshold_at_fp_rate(scores: np.ndarray, is_tp: np.ndarray, num_images: int, rate: float) -> float:
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    fp_per_image = np.cumsum(~is_tp[order]) / num_images
    tie_group_end = np.append(ranked[1:] != ranked[:-1], True)
    within = (fp_per_image <= rate) & tie_group_end
    return float(ranked[within].min()) if within.any() else np.inf


def restrict_to_classes(gt: pd.DataFrame, classes: set[str]) -> pd.DataFrame:
    kept = gt.classes.apply(lambda c: c & classes)
    return gt.assign(classes=kept)[kept.apply(len) > 0]


def operating_points(
    lesions: pd.DataFrame, gt: pd.DataFrame, test_images: list[str], rules: tuple[str, ...] = RULES
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (per model x rule x op summary, long table of lesion detection flags)."""
    summary, detections = [], []
    for model, run in RUNS.items():
        predictions = load_predictions(run)
        model_gt = restrict_to_classes(gt, MAMMO_CLIP_CLASSES) if model == MAMMO_CLIP else gt
        model_lesions = lesions[lesions.lesion_type.isin(MAMMO_CLIP_CLASSES)] if model == MAMMO_CLIP else lesions
        for rule in rules:
            hits, scores, is_tp = match_run(predictions, model_gt, test_images, rule)
            for rate in FP_RATES:
                threshold = threshold_at_fp_rate(scores, is_tp, len(test_images), rate)
                lesion_hits = hits.reindex(model_lesions.key).to_numpy()
                summary.append({
                    "model": model, "rule": rule, "fp_rate": rate, "threshold": threshold,
                    "achieved_fp_per_image": float(((scores >= threshold) & ~is_tp).sum() / len(test_images)),
                    "sensitivity_all_gt": float((hits >= threshold).mean()), "num_gt": len(hits),
                    "sensitivity_lesion_set": float((lesion_hits >= threshold).mean()), "num_lesions": len(model_lesions),
                })
                detections.append(pd.DataFrame({
                    "finding_id": model_lesions.finding_id.to_numpy(), "model": model, "rule": rule, "fp_rate": rate,
                    "hit_score": lesion_hits, "detected": lesion_hits >= threshold,
                }))
        print(f"  matched {model}")
    return pd.DataFrame(summary), pd.concat(detections, ignore_index=True)


def wilson_interval(hits: int, n: int) -> tuple[float, float]:
    return proportion_confint(hits, n, method="wilson") if n else (np.nan, np.nan)


def study_resampling_weights(study_ids: pd.Series, num_resamples: int = BOOTSTRAP_RESAMPLES) -> tuple[np.ndarray, pd.Index]:
    studies = pd.Index(sorted(study_ids.unique()))
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(studies), size=(num_resamples, len(studies)))
    weights = np.stack([np.bincount(row, minlength=len(studies)) for row in draws])
    return weights, studies


def bootstrap_difference(
    in_zone: np.ndarray, in_background: np.ndarray, detected: np.ndarray, study_index: np.ndarray, weights: np.ndarray
) -> tuple[float, float]:
    def per_study(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = np.bincount(study_index[mask], minlength=weights.shape[1])
        hits = np.bincount(study_index[mask], weights=detected[mask].astype(float), minlength=weights.shape[1])
        return weights @ n, weights @ hits

    with np.errstate(invalid="ignore", divide="ignore"):
        zone_n, zone_hits = per_study(in_zone)
        bg_n, bg_hits = per_study(in_background)
        diffs = zone_hits / zone_n - bg_hits / bg_n
    return tuple(np.nanpercentile(diffs, [2.5, 97.5])) if np.isfinite(diffs).any() else (np.nan, np.nan)


def zone_comparison(table: pd.DataFrame, zone_column: str, weights: np.ndarray, studies: pd.Index) -> pd.DataFrame:
    """Per model x op: sensitivity of each forbidden zone vs background of the same view."""
    rows = []
    for (model, rate), group in table.groupby(["model", "fp_rate"], sort=False):
        study_index = studies.get_indexer(group.study_id)
        detected = group.detected.to_numpy()
        for view in ("CC", "MLO"):
            background = (group.view == view).to_numpy() & (group[zone_column] == "background").to_numpy()
            bg_n, bg_hits = int(background.sum()), int(detected[background].sum())
            for zone in sorted(set(group.loc[group.view == view, zone_column]) - {"background"}):
                in_zone = (group.view == view).to_numpy() & (group[zone_column] == zone).to_numpy()
                n, hits = int(in_zone.sum()), int(detected[in_zone].sum())
                boot_lo, boot_hi = (
                    bootstrap_difference(in_zone, background, detected, study_index, weights)
                    if n >= MIN_ANALYSABLE_ZONE else (np.nan, np.nan)
                )
                rows.append({
                    "model": model, "fp_rate": rate, "view": view, "zone": zone,
                    "n": n, "hits": hits, "sens": hits / n if n else np.nan, **dict(zip(("sens_lo", "sens_hi"), wilson_interval(hits, n))),
                    "bg_n": bg_n, "bg_hits": bg_hits, "bg_sens": bg_hits / bg_n,
                    **dict(zip(("bg_lo", "bg_hi"), wilson_interval(bg_hits, bg_n))),
                    "diff": (hits / n if n else np.nan) - bg_hits / bg_n, "diff_lo": boot_lo, "diff_hi": boot_hi,
                    "fisher_p": fisher_exact([[hits, n - hits], [bg_hits, bg_n - bg_hits]])[1],
                    "descriptive_only": n < MIN_ANALYSABLE_ZONE,
                })
    return pd.DataFrame(rows)


def contrast_frame(table: pd.DataFrame, zone_column: str, views: list[str], zones: list[str]) -> pd.DataFrame:
    selected = table[table.view.isin(views) & table[zone_column].isin(["background", *zones])]
    return selected.assign(
        in_zone=(selected[zone_column] != "background").astype(int),
        detected=selected.detected.astype(int),
        log_area=np.log(selected.box_area),
    )


def fit_gee(frame: pd.DataFrame, formula: str):
    model = smf.gee(formula, groups="study_id", data=frame, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Independence())
    return model.fit()


def model_heterogeneity_p(frame: pd.DataFrame, view_term: str) -> float:
    interaction = fit_gee(frame, f"detected ~ in_zone * C(model) + C(lesion_type) + log_area + C(density){view_term}")
    terms = [t for t in interaction.params.index if t.startswith("in_zone:")]
    return float(interaction.wald_test(" , ".join(f"{t} = 0" for t in terms), scalar=True).pvalue)


def adjusted_zone_effects(table: pd.DataFrame, zone_column: str) -> pd.DataFrame:
    """Pooled logistic GEE over the four-class models, study-clustered robust SEs; in_zone odds ratio per contrast."""
    rows = []
    pooled = table[table.model.isin(FOUR_CLASS_RUNS)]
    for rate, by_rate in pooled.groupby("fp_rate"):
        for name, spec in ADJUSTED_CONTRASTS.items():
            frame = contrast_frame(by_rate, zone_column, spec["views"], spec["zones"])
            view_term = " + C(view)" if len(spec["views"]) > 1 else ""
            result = fit_gee(frame, f"detected ~ in_zone + {COVARIATES}{view_term}")
            one_model = frame[frame.model == frame.model.iloc[0]]
            zone_studies = one_model.loc[one_model.in_zone == 1, "study_id"].nunique()
            lo, hi = result.conf_int().loc["in_zone"]
            rows.append({
                "fp_rate": rate, "contrast": name, "zone_lesions": int(one_model.in_zone.sum()), "zone_studies": zone_studies,
                "background_lesions": int((one_model.in_zone == 0).sum()),
                "odds_ratio": np.exp(result.params["in_zone"]), "or_lo": np.exp(lo), "or_hi": np.exp(hi),
                "p": result.pvalues["in_zone"],
                "model_x_zone_p": model_heterogeneity_p(frame, view_term) if zone_studies >= MIN_ANALYSABLE_ZONE else np.nan,
                "log_area_or": np.exp(result.params["log_area"]),
                "descriptive_only": zone_studies < MIN_ANALYSABLE_ZONE,
            })
    return pd.DataFrame(rows)


def confounder_profile(lesions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (view, zone), group in lesions.groupby(["view", "zone"]):
        background = lesions[(lesions.view == view) & (lesions.zone == "background")]
        type_share = group.lesion_type.value_counts(normalize=True)
        rows.append({
            "view": view, "zone": zone, "n": len(group),
            **{f"share_{t}": type_share.get(t, 0.0) for t in sorted(set(CATEGORY_TO_CLASS.values()))},
            "median_box_area": group.box_area.median(), "median_rel_area": group.box_area_rel_breast.median(),
            "area_vs_bg_mannwhitney_p": mannwhitneyu(group.box_area, background.box_area).pvalue if zone != "background" else np.nan,
        })
    return pd.DataFrame(rows)


def stratified_sensitivity(table: pd.DataFrame, zone_column: str) -> pd.DataFrame:
    """Sensitivity pooled over the four-class models, per stratum of lesion type and box-size tertile."""
    pooled = table[table.model.isin(FOUR_CLASS_RUNS)].copy()
    tertile_edges = pooled.drop_duplicates("finding_id").box_area.quantile([1 / 3, 2 / 3]).to_numpy()
    pooled["size_tertile"] = np.digitize(pooled.box_area, tertile_edges).astype(str)
    pooled["size_tertile"] = pooled.size_tertile.map({"0": "small", "1": "medium", "2": "large"})
    rows = []
    for stratifier in ("lesion_type", "size_tertile"):
        for (rate, view, stratum), group in pooled.groupby(["fp_rate", "view", stratifier]):
            background = group[group[zone_column] == "background"]
            for zone in sorted(set(group[zone_column]) - {"background"}):
                in_zone = group[group[zone_column] == zone]
                rows.append({
                    "fp_rate": rate, "stratifier": stratifier, "stratum": stratum, "view": view, "zone": zone,
                    "zone_lesions": in_zone.finding_id.nunique(), "zone_sens": in_zone.detected.mean(),
                    "bg_lesions": background.finding_id.nunique(), "bg_sens": background.detected.mean(),
                    "diff": in_zone.detected.mean() - background.detected.mean(),
                })
    return pd.DataFrame(rows)


ROBUSTNESS_VARIANTS = {
    "primary (centre hit, ResEnc-L region)": ("centre", "zone"),
    "SegFormer-B5 zones": ("centre", "zone_segformer"),
    "centre-point zone": ("centre", "center_zone"),
    "IoU>=0.3 hit": ("iou30", "zone"),
    "per-class centre hit": ("centre_per_class", "zone"),
}


def robustness_summary(
    lesions: pd.DataFrame, detections: pd.DataFrame, weights: np.ndarray, studies: pd.Index
) -> tuple[pd.DataFrame, pd.DataFrame]:
    comparisons, adjusted = [], []
    for variant, (rule, zone_column) in ROBUSTNESS_VARIANTS.items():
        table = detection_table(lesions, detections, rule)
        comparisons.append(zone_comparison(table, zone_column, weights, studies).assign(variant=variant))
        adjusted.append(adjusted_zone_effects(table, zone_column).assign(variant=variant))
    comparisons = pd.concat(comparisons, ignore_index=True)
    four_class = comparisons[comparisons.model.isin(FOUR_CLASS_RUNS)]
    summary = four_class.groupby(["variant", "fp_rate", "view", "zone"], sort=False).agg(
        n=("n", "first"), mean_diff=("diff", "mean"), min_diff=("diff", "min"), max_diff=("diff", "max"),
        models_ci_below_0=("diff_hi", lambda s: int((s < 0).sum())), models_ci_above_0=("diff_lo", lambda s: int((s > 0).sum())),
    ).reset_index()
    return summary, pd.concat(adjusted, ignore_index=True)


def plot_difference_forest(comparison: pd.DataFrame, path: Path) -> None:
    targets = [("CC", "no-mans_land", "CC no-man's land"), ("MLO", "milky_way", "MLO milky way")]
    models = list(RUNS)
    fig, axes = plt.subplots(len(targets), len(FP_RATES), figsize=(10, 6.5), sharex=True, sharey=True)
    for row, (view, zone, title) in enumerate(targets):
        for col, rate in enumerate(FP_RATES):
            ax = axes[row, col]
            cells = comparison[(comparison.view == view) & (comparison.zone == zone) & (comparison.fp_rate == rate)].set_index("model")
            for y, model in enumerate(models):
                r = cells.loc[model]
                color = NEUTRAL if model == MAMMO_CLIP else ZONE_COLORS[zone]
                ax.plot([r.diff_lo, r.diff_hi], [y, y], color=color, lw=2, solid_capstyle="round")
                ax.plot(r["diff"], y, "o", ms=8, color=color, mec="white", mew=2)
                ax.text(0.62, y, f"{r.hits}/{r.n} vs {r.bg_hits}/{r.bg_n}", va="center", fontsize=8, color=TEXT_MUTED)
            ax.axvline(0, color=TEXT_MUTED, lw=1, zorder=0)
            ax.axhline(len(FOUR_CLASS_RUNS) - 0.5, color=GRID, lw=1, ls=":")
            ax.set_title(f"{title} — {rate:g} FP/image", fontsize=10, loc="left")
            ax.set_xlim(-0.5, 0.95)
            ax.grid(axis="x", color=GRID, lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_yticks(range(len(models)), models)
    axes[0, 0].invert_yaxis()
    fig.supxlabel("sensitivity difference: zone − same-view background (study bootstrap 95% CI)", fontsize=9)
    fig.suptitle("Forbidden-zone vs background sensitivity, centre-hit rule, official test split (Mammo-CLIP: mass + calc only)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_zone_sensitivity(comparison: pd.DataFrame, rate: float, path: Path) -> None:
    models = list(RUNS)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4), sharey=True)
    for ax, view in zip(axes, ("CC", "MLO")):
        cells = comparison[(comparison.view == view) & (comparison.fp_rate == rate)]
        zones = ["background", *sorted(cells.zone.unique(), key=lambda z: (z != VIEW_TARGET[view], z))]
        offsets = np.linspace(-0.27, 0.27, len(zones))
        for zone, offset in zip(zones, offsets):
            for y, model in enumerate(models):
                r = cells[(cells.model == model) & ((cells.zone == zone) if zone != "background" else (cells.zone == VIEW_TARGET[view]))].iloc[0]
                sens, lo, hi = (r.bg_sens, r.bg_lo, r.bg_hi) if zone == "background" else (r.sens, r.sens_lo, r.sens_hi)
                n = r.bg_n if zone == "background" else r.n
                hollow = n < MIN_ANALYSABLE_ZONE
                color = ZONE_COLORS.get(zone, NEUTRAL)
                ax.plot([lo, hi], [y + offset] * 2, color=color, lw=1.5, alpha=0.5 if hollow else 1)
                ax.plot(sens, y + offset, "o", ms=7, color=color, mfc="white" if hollow else color, mew=1.5,
                        label=f"{ZONE_LABELS[zone]} (n={n}{', descriptive' if hollow else ''})" if y == 0 else None)
        ax.set_title(f"{view} — {rate:g} FP/image", fontsize=10, loc="left")
        ax.set_xlim(0, 1.02)
        ax.set_xlabel("sensitivity (Wilson 95% CI)", fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    axes[0].set_yticks(range(len(models)), models)
    axes[0].invert_yaxis()
    fig.suptitle("Per-zone sensitivity (centre-hit rule; n shown for the four-class models; Mammo-CLIP mass + calc only)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def canonical_boxes(boxes: np.ndarray, manifest_row: pd.Series) -> np.ndarray:
    scaled = boxes * manifest_row.scale
    if manifest_row.flipped:
        width = manifest_row.crop_width * manifest_row.scale
        scaled[:, [0, 2]] = width - scaled[:, [2, 0]]
    return scaled


def plot_missed_examples(table: pd.DataFrame, detections_model: str, threshold: float, path: Path, max_examples: int = 6) -> pd.DataFrame:
    """Target-zone lesions missed by at least 5 of the 6 four-class models at the given operating point."""
    four_class = table[table.model.isin(FOUR_CLASS_RUNS) & table.zone.isin(VIEW_TARGET.values())]
    misses = four_class.groupby("finding_id").agg(missed_by=("detected", lambda s: int((~s.astype(bool)).sum())))
    candidates = misses[misses.missed_by >= len(FOUR_CLASS_RUNS) - 1].index
    lesions = table.drop_duplicates("finding_id").set_index("finding_id").loc[candidates].reset_index()
    picked = lesions.sample(min(max_examples, len(lesions)), random_state=SEED) if len(lesions) else lesions
    manifest = pd.read_csv(ZONE_INFERENCE_DIR / "inference_manifest.csv").set_index("image_id")
    predictions = load_predictions(RUNS[detections_model])
    fig, axes = plt.subplots(1, max(1, len(picked)), figsize=(3.2 * max(1, len(picked)), 6.6))
    for ax, lesion in zip(np.atleast_1d(axes), picked.itertuples()):
        meta = manifest.loc[lesion.image_id]
        image = sitk.GetArrayFromImage(sitk.ReadImage(str(ZONE_INFERENCE_DIR / "imagesTs" / f"{meta.key}_0000.nii.gz")))[0]
        mask = sitk.GetArrayFromImage(sitk.ReadImage(str(ZONE_INFERENCE_DIR / "predTs" / f"{meta.key}.nii.gz")))[0]
        ax.imshow(image, cmap="gray")
        overlay = np.zeros((*mask.shape, 4))
        for zone_id, zone in MASK_ZONES.items():
            overlay[mask == zone_id] = (*matplotlib.colors.to_rgb(ZONE_COLORS[zone]), 0.3)
        ax.imshow(overlay)
        gt = canonical_boxes(np.array([[getattr(lesion, c) for c in BOX_COLUMNS]]), meta)[0]
        ax.add_patch(Rectangle(gt[:2], *(gt[2:] - gt[:2]), fill=False, ec="white", lw=2))
        preds = predictions.get(lesion.image_id)
        if preds is not None:
            shown = preds[preds.score >= threshold]
            for box, score in zip(canonical_boxes(shown[BOX_COLUMNS].to_numpy(float), meta), shown.score):
                ax.add_patch(Rectangle(box[:2], *(box[2:] - box[:2]), fill=False, ec=PREDICTION_COLOR, lw=1.5, ls="--"))
                ax.text(box[0], box[1] - 6, f"{score:.2f}", color=PREDICTION_COLOR, fontsize=7)
        ax.set_title(f"{lesion.view} {ZONE_LABELS[lesion.zone]}\n{lesion.lesion_type}, {lesion.finding_birads}\n"
                     f"missed by {misses.loc[lesion.finding_id, 'missed_by']}/6", fontsize=8)
        ax.axis("off")
    fig.suptitle(f"Target-zone lesions missed by ≥5/6 models at 1.0 FP/image (white = GT; dashed = {detections_model} boxes ≥ threshold)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return lesions.assign(missed_by=lesions.finding_id.map(misses.missed_by))


TRAINING_PREDICTIONS_DIR = OUTPUT_ROOT / "training_predictions"
WHOLE_DATASET_ZONES = {"no-mans_land": ["CC"], "milky_way": ["MLO"], "retroareolar": ["CC", "MLO"], "inner_half": ["CC"]}
FROC_GRID = np.round(np.arange(0.05, 2.01, 0.05), 2)
ZONE_GROUPS = [("CC", "background"), ("CC", "no-mans_land"), ("CC", "retroareolar"), ("CC", "inner_half"),
               ("MLO", "background"), ("MLO", "milky_way"), ("MLO", "retroareolar")]


def zone_froc_curves(lesions: pd.DataFrame) -> pd.DataFrame:
    """Sensitivity per view-zone along the global FP/image axis (centre rule, four-class models)."""
    gt, test_images = load_test_ground_truth()
    rows = []
    for model, run in FOUR_CLASS_RUNS.items():
        hits, scores, is_tp = match_run(load_predictions(run), gt, test_images, "centre")
        lesion_hits = lesions.assign(hit=hits.reindex(lesions.key).to_numpy())
        for rate in FROC_GRID:
            threshold = threshold_at_fp_rate(scores, is_tp, len(test_images), rate)
            for view, zone in ZONE_GROUPS:
                cell = lesion_hits[(lesion_hits.view == view) & (lesion_hits.zone == zone)]
                rows.append({"model": model, "fp_rate": rate, "view": view, "zone": zone, "n": len(cell),
                             "sens": float((cell.hit >= threshold).mean())})
    return pd.DataFrame(rows)


def lesion_roles(lesions: pd.DataFrame) -> pd.Series:
    """single = only lesion in the image; dominant = largest box; secondary = any smaller lesion in the same image."""
    per_image = lesions.groupby("image_id").box_area
    largest = lesions.box_area == per_image.transform("max")
    role = np.where(per_image.transform("size") == 1, "single", np.where(largest, "dominant", "secondary"))
    return pd.Series(role, index=lesions.index)


def satisfaction_of_search(table: pd.DataFrame, lesions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    roles = lesions.assign(role=lesion_roles(lesions))[["finding_id", "image_id", "role"]]
    pooled = table[table.model.isin(FOUR_CLASS_RUNS)].merge(roles[["finding_id", "role"]], on="finding_id")
    raw = pooled.groupby(["fp_rate", "role"]).agg(lesions=("finding_id", "nunique"), sens=("detected", "mean"),
                                                  median_area=("box_area", "median")).reset_index()
    adjusted = []
    for rate, frame in pooled.groupby("fp_rate"):
        frame = frame.assign(detected=frame.detected.astype(int), log_area=np.log(frame.box_area))
        result = fit_gee(frame, f"detected ~ C(role, Treatment('single')) + {COVARIATES} + C(view)")
        for term in [t for t in result.params.index if t.startswith("C(role")]:
            lo, hi = result.conf_int().loc[term]
            adjusted.append({"fp_rate": rate, "term": term.split("T.")[-1].rstrip("]"), "odds_ratio": np.exp(result.params[term]),
                             "or_lo": np.exp(lo), "or_hi": np.exp(hi), "p": result.pvalues[term]})
    dominant = pooled[pooled.role == "dominant"][["model", "fp_rate", "image_id", "detected"]].rename(columns={"detected": "dominant_detected"})
    secondary = pooled[pooled.role == "secondary"].merge(dominant, on=["model", "fp_rate", "image_id"])
    conditional = secondary.groupby(["fp_rate", "dominant_detected"]).agg(
        pairs=("detected", "size"), secondary_sens=("detected", "mean")).reset_index()
    return raw, pd.DataFrame(adjusted), conditional


def add_chest_wall_depth(lesions: pd.DataFrame) -> pd.DataFrame:
    """Box centre position along the canonical x axis: 0 = chest wall (image edge), 1 = nipple side of the crop."""
    geometry = pd.read_csv(ZONE_INFERENCE_DIR / "box_geometry.csv")
    manifest = pd.read_csv(ZONE_INFERENCE_DIR / "inference_manifest.csv")[["image_id", "out_width"]]
    merged = lesions.merge(geometry, on="finding_id").merge(manifest, on="image_id")
    merged["depth_from_chest_wall"] = (merged.can_xmin + merged.can_xmax) / 2 / merged.out_width
    return lesions.merge(merged[["finding_id", "depth_from_chest_wall"]], on="finding_id", validate="one_to_one")


def depth_gradient(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pooled = table[table.model.isin(FOUR_CLASS_RUNS)].copy()
    edges = pooled.drop_duplicates("finding_id").depth_from_chest_wall.quantile([0.2, 0.4, 0.6, 0.8]).to_numpy()
    pooled["depth_quintile"] = np.digitize(pooled.depth_from_chest_wall, edges) + 1
    binned = pooled.groupby(["fp_rate", "depth_quintile"]).agg(
        lesions=("finding_id", "nunique"), depth_lo=("depth_from_chest_wall", "min"), depth_hi=("depth_from_chest_wall", "max"),
        sens=("detected", "mean"), median_area=("box_area", "median"),
        share_in_forbidden_zone=("zone", lambda z: float((z != "background").mean())),
    ).reset_index()
    adjusted = []
    for rate, frame in pooled.groupby("fp_rate"):
        frame = frame.assign(detected=frame.detected.astype(int), log_area=np.log(frame.box_area),
                             depth_10=frame.depth_from_chest_wall * 10)
        for label, formula in [("unadjusted", "detected ~ depth_10 + C(model)"),
                               ("adjusted", f"detected ~ depth_10 + {COVARIATES} + C(view)")]:
            result = fit_gee(frame, formula)
            lo, hi = result.conf_int().loc["depth_10"]
            adjusted.append({"fp_rate": rate, "model": label, "or_per_10pct_towards_nipple": np.exp(result.params["depth_10"]),
                             "or_lo": np.exp(lo), "or_hi": np.exp(hi), "p": result.pvalues["depth_10"]})
    return binned, pd.DataFrame(adjusted)


def breast_mask(image: np.ndarray) -> np.ndarray:
    return image > threshold_otsu(image)


def false_positive_zones(lesions: pd.DataFrame, operating: pd.DataFrame) -> pd.DataFrame:
    """Where do false alarms fall on the test lesion images (the only test images with zone masks)?"""
    manifest = pd.read_csv(ZONE_INFERENCE_DIR / "inference_manifest.csv").set_index("image_id")
    gt, _ = load_test_ground_truth()
    gt_by_image = dict(tuple(gt.groupby("image_id")))
    images = sorted(lesions.image_id.unique())
    labelled = {}
    for image_id in images:
        meta = manifest.loc[image_id]
        image = sitk.GetArrayFromImage(sitk.ReadImage(str(ZONE_INFERENCE_DIR / "imagesTs" / f"{meta.key}_0000.nii.gz")))[0]
        mask = sitk.GetArrayFromImage(sitk.ReadImage(str(ZONE_INFERENCE_DIR / "predTs" / f"{meta.key}.nii.gz")))[0].astype(np.int16)
        mask[(mask == 0) & ~breast_mask(image)] = -1
        labelled[image_id] = (meta, mask)
    rows = []
    for model, run in FOUR_CLASS_RUNS.items():
        predictions = load_predictions(run)
        threshold = operating.query("model == @model and rule == 'centre' and fp_rate == 1.0").threshold.iloc[0]
        for image_id in images:
            meta, mask = labelled[image_id]
            preds = predictions.get(image_id)
            if preds is None:
                continue
            boxes, scores = preds[BOX_COLUMNS].to_numpy(float), preds.score.to_numpy(float)
            _, is_tp = greedy_match(boxes, scores, gt_by_image[image_id][BOX_COLUMNS].to_numpy(float), "centre")
            false_alarms = canonical_boxes(boxes[(scores >= threshold) & ~is_tp], meta)
            cx = np.clip(((false_alarms[:, 0] + false_alarms[:, 2]) / 2).astype(int), 0, mask.shape[1] - 1)
            cy = np.clip(((false_alarms[:, 1] + false_alarms[:, 3]) / 2).astype(int), 0, mask.shape[0] - 1)
            for label in mask[cy, cx]:
                rows.append({"model": model, "view": meta.view_position, "label": int(label)})
    false_alarms = pd.DataFrame(rows)
    areas = []
    for image_id, (meta, mask) in labelled.items():
        labels, counts = np.unique(mask, return_counts=True)
        areas += [{"view": meta.view_position, "label": int(l), "pixels": int(c)} for l, c in zip(labels, counts)]
    areas = pd.DataFrame(areas).groupby(["view", "label"]).pixels.sum()
    counts = false_alarms.groupby(["view", "label"]).size().div(len(FOUR_CLASS_RUNS)).rename("fp_per_model")
    table = pd.concat([counts, areas], axis=1).fillna(0).reset_index()
    table["zone"] = table.label.map({-1: "outside breast", 0: "background", **MASK_ZONES})
    table["fp_per_mpx"] = table.fp_per_model / table.pixels * 1e6
    bg_density = table[table.label == 0].set_index("view").fp_per_mpx
    table["density_vs_background"] = table.fp_per_mpx / table.view.map(bg_density)
    return table[table.pixels > 0][["view", "zone", "fp_per_model", "pixels", "fp_per_mpx", "density_vs_background"]]


def consensus_misses(table: pd.DataFrame) -> pd.DataFrame:
    pooled = table[table.model.isin(FOUR_CLASS_RUNS)]
    per_lesion = pooled.groupby(["fp_rate", "finding_id", "view", "zone"]).detected.sum().rename("models_detecting").reset_index()
    return per_lesion.groupby(["fp_rate", "view", "zone"]).agg(
        lesions=("finding_id", "size"), missed_by_all=("models_detecting", lambda s: float((s == 0).mean())),
        found_by_all=("models_detecting", lambda s: float((s == len(FOUR_CLASS_RUNS)).mean())),
        mean_models_detecting=("models_detecting", "mean"),
    ).reset_index()


def plot_zone_froc(curves: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, view in zip(axes, ("CC", "MLO")):
        for zone in [z for v, z in ZONE_GROUPS if v == view]:
            cell = curves[(curves.view == view) & (curves.zone == zone)].groupby("fp_rate").sens
            n = int(curves[(curves.view == view) & (curves.zone == zone)].n.iloc[0])
            color = ZONE_COLORS.get(zone, NEUTRAL)
            dashed = n < MIN_ANALYSABLE_ZONE
            ax.fill_between(FROC_GRID, cell.min(), cell.max(), color=color, alpha=0.08 if dashed else 0.18, lw=0)
            ax.plot(FROC_GRID, cell.mean(), color=color, lw=2, ls="--" if dashed else "-",
                    label=f"{ZONE_LABELS[zone]} (n={n}{', descriptive' if dashed else ''})")
        ax.set_title(f"{view}", fontsize=10, loc="left")
        ax.set_xlabel("false positives per image (all 4000 test images)", fontsize=9)
        ax.set_ylim(0, 1.02)
        ax.grid(color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, frameon=False, loc="lower right")
    axes[0].set_ylabel("lesion sensitivity (mean of 6 models; band = min-max)", fontsize=9)
    fig.suptitle("Sensitivity along the whole operating curve, per zone (centre-hit rule)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_depth_gradient(binned: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for rate, color in zip(FP_RATES, ("#2a78d6", "#eb6834")):
        cell = binned[binned.fp_rate == rate]
        centres = (cell.depth_lo + cell.depth_hi) / 2
        ax.plot(centres, cell.sens, "o-", color=color, lw=2, ms=7, label=f"{rate:g} FP/image")
    for _, r in binned[binned.fp_rate == FP_RATES[0]].iterrows():
        ax.text((r.depth_lo + r.depth_hi) / 2, 0.42, f"n={int(r.lesions)}\n{r.share_in_forbidden_zone:.0%} FZ", ha="center", fontsize=7, color=TEXT_MUTED)
    ax.set_xlabel("lesion position: 0 = chest wall (posterior) → 1 = nipple side", fontsize=9)
    ax.set_ylabel("sensitivity (mean of 6 models)", fontsize=9)
    ax.set_ylim(0.4, 1)
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Detection vs posterior depth (quintiles of 423 test lesions)", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_insights(lesions: pd.DataFrame, detections: pd.DataFrame, out_dir: Path) -> None:
    lesions = add_chest_wall_depth(lesions)
    table = detection_table(lesions, detections, "centre")
    print("\nINSIGHT 0  depth sanity: median depth by zone\n" + lesions.groupby(["view", "zone"]).depth_from_chest_wall.median().round(2).to_string())

    curves = zone_froc_curves(lesions)
    curves.to_csv(out_dir / "zone_froc_curves.csv", index=False)
    plot_zone_froc(curves, out_dir / "zone_froc_curves.png")
    summary = curves[curves.fp_rate.isin([0.1, 0.25, 0.5, 1.0, 2.0])].groupby(["view", "zone", "fp_rate"]).sens.mean().unstack().round(3)
    print("\nINSIGHT 1  per-zone sensitivity along the FROC axis (mean of 6 models)\n" + summary.to_string())

    raw, adjusted, conditional = satisfaction_of_search(table, lesions)
    for name, frame in [("sos_raw", raw), ("sos_adjusted", adjusted), ("sos_conditional", conditional)]:
        frame.to_csv(out_dir / f"{name}.csv", index=False)
    print("\nINSIGHT 2  lesion blindness / satisfaction of search (pooled 6 models)\n" + raw.round(3).to_string(index=False))
    print("\nadjusted OR vs single-lesion images (type, log area, density, model, view; study-clustered)\n" + adjusted.round(3).to_string(index=False))
    print("\nsecondary lesion sensitivity given the dominant lesion in the same image was / was not detected\n" + conditional.round(3).to_string(index=False))

    binned, depth_effect = depth_gradient(table)
    binned.to_csv(out_dir / "depth_gradient.csv", index=False)
    depth_effect.to_csv(out_dir / "depth_effect.csv", index=False)
    plot_depth_gradient(binned, out_dir / "depth_gradient.png")
    print("\nINSIGHT 3  posterior depth (0 = chest wall)\n" + binned.round(3).to_string(index=False))
    print("\n" + depth_effect.round(3).to_string(index=False))

    consensus = consensus_misses(table)
    consensus.to_csv(out_dir / "consensus_misses.csv", index=False)
    print("\nINSIGHT 4  model consensus per zone\n" + consensus.round(3).to_string(index=False))

    fp_zones = false_positive_zones(lesions, pd.read_csv(out_dir / "operating_points.csv"))
    fp_zones.to_csv(out_dir / "false_positive_zones.csv", index=False)
    print("\nINSIGHT 5  false alarms by zone on the 353 test lesion images, 1.0 FP/img threshold, mean per model\n"
          + fp_zones.round(3).to_string(index=False))


def all_lesion_detections(operating: pd.DataFrame) -> pd.DataFrame:
    """Every primary 4-class lesion (train + test) scored at the thresholds fixed on the 4000 test images."""
    lesions = build_lesion_table()
    test_gt, _ = load_ground_truth("test")
    train_gt, _ = load_ground_truth("training")
    gt = pd.concat([test_gt, train_gt], ignore_index=True)
    images = sorted(lesions.image_id.unique())
    subsets = pd.concat([
        pd.read_csv(TRAINING_PREDICTIONS_DIR / f"{run}.csv", usecols=["image_id", "subset"]).drop_duplicates("image_id")
        for run in FOUR_CLASS_RUNS.values()
    ]).drop_duplicates("image_id").set_index("image_id").subset
    rows = []
    for model, run in FOUR_CLASS_RUNS.items():
        training = pd.read_csv(TRAINING_PREDICTIONS_DIR / f"{run}.csv")
        predictions = {**load_predictions(run), **dict(tuple(training.drop(columns="subset").groupby("image_id")))}
        hits, _, _ = match_run(predictions, gt, images, "centre")
        lesion_hits = hits.reindex(lesions.key).to_numpy()
        subset = np.where(lesions.split == "test", "test (unseen)",
                          np.where(lesions.image_id.map(subsets) == "val", "val (unseen)", "train (seen)"))
        for rate in FP_RATES:
            threshold = operating.query("model == @model and rule == 'centre' and fp_rate == @rate").threshold.iloc[0]
            rows.append(lesions.assign(model=model, fp_rate=rate, subset=subset, hit_score=lesion_hits,
                                       detected=lesion_hits >= threshold))
        print(f"  scored {model}: images without training predictions "
              f"{len(set(lesions[lesions.split == 'training'].image_id) - set(training.image_id))}")
    return pd.concat(rows, ignore_index=True)


def found_inside_vs_elsewhere(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, rate, subset), group in table.groupby(["model", "fp_rate", "subset"], sort=False):
        for zone, views in WHOLE_DATASET_ZONES.items():
            same_view = group[group.view.isin(views)]
            inside, elsewhere = same_view[same_view.zone == zone], same_view[same_view.zone == "background"]
            rows.append({"model": model, "fp_rate": rate, "subset": subset, "zone": zone,
                         "inside_n": len(inside), "inside_found": int(inside.detected.sum()),
                         "elsewhere_n": len(elsewhere), "elsewhere_found": int(elsewhere.detected.sum())})
    frame = pd.DataFrame(rows)
    frame["inside_pct"] = 100 * frame.inside_found / frame.inside_n
    frame["elsewhere_pct"] = 100 * frame.elsewhere_found / frame.elsewhere_n
    frame["gap"] = frame.inside_pct - frame.elsewhere_pct
    return frame


def run_whole_dataset(out_dir: Path) -> None:
    operating = pd.read_csv(out_dir / "operating_points.csv")
    table = all_lesion_detections(operating)
    table.drop(columns=["key"]).to_csv(out_dir / "whole_dataset_detections.csv", index=False)
    unseen = table[table.subset != "train (seen)"].assign(subset="unseen (test + val)")
    everything = table.assign(subset="all lesions")
    combined = pd.concat([table, unseen, everything], ignore_index=True)
    print("\nWHOLE DATASET: overall sensitivity by subset (centre hit, test thresholds)\n"
          + combined.groupby(["fp_rate", "subset", "model"]).detected.mean().unstack("model").round(3).to_string())
    print("\nlesions per subset x zone\n" + pd.crosstab([table.view, table.zone], table.subset).div(len(FOUR_CLASS_RUNS) * len(FP_RATES)).astype(int).to_string())
    rates = found_inside_vs_elsewhere(combined)
    rates.to_csv(out_dir / "whole_dataset_found_rates.csv", index=False)
    mean = rates.groupby(["fp_rate", "subset", "zone"], sort=False).agg(
        inside_n=("inside_n", "first"), inside_pct=("inside_pct", "mean"), elsewhere_pct=("elsewhere_pct", "mean"),
        gap=("gap", "mean"), min_gap=("gap", "min"), max_gap=("gap", "max")).reset_index()
    print("\nfound inside zone vs elsewhere (same view), mean of 6 models\n" + mean.round(1).to_string(index=False))

    weights, studies = study_resampling_weights(table.study_id)
    for name, subset_table in [("unseen", unseen), ("all", everything)]:
        comparison = zone_comparison(subset_table, "zone", weights, studies)
        comparison.to_csv(out_dir / f"whole_dataset_zone_sensitivity_{name}.csv", index=False)
        adjusted = adjusted_zone_effects(subset_table, "zone")
        adjusted.to_csv(out_dir / f"whole_dataset_adjusted_{name}.csv", index=False)
        print(f"\nPER MODEL ({name}), 1 FP/image\n" + format_comparison(comparison[comparison.fp_rate == 1.0]))
        print(f"\nPOOLED GEE ({name})\n" + adjusted.drop(columns=["log_area_or"]).round(3).to_string(index=False))


def detection_table(lesions: pd.DataFrame, detections: pd.DataFrame, rule: str) -> pd.DataFrame:
    return detections[detections.rule == rule].merge(lesions, on="finding_id", validate="many_to_one")


def format_comparison(comparison: pd.DataFrame) -> str:
    shown = comparison.assign(
        zone_sens=comparison.apply(lambda r: f"{r.hits}/{r.n} {r.sens:.2f} [{r.sens_lo:.2f},{r.sens_hi:.2f}]", axis=1),
        bg=comparison.apply(lambda r: f"{r.bg_hits}/{r.bg_n} {r.bg_sens:.2f}", axis=1),
        diff_ci=comparison.apply(lambda r: f"{r['diff']:+.3f} [{r.diff_lo:+.2f},{r.diff_hi:+.2f}]", axis=1),
        p=comparison.fisher_p.round(3),
    )
    return shown[["model", "fp_rate", "view", "zone", "zone_sens", "bg", "diff_ci", "p"]].to_string(index=False)


def run_lesion_table(out_dir: Path) -> pd.DataFrame:
    print(f"join fz_findings <-> dataset: {verify_findings_join()} rows matched 1:1")
    lesions = build_lesion_table()
    lesions.to_csv(out_dir / "lesion_table_all_splits.csv", index=False)
    test = lesions[lesions.split == "test"]
    print(f"primary 4-class lesions: all {len(lesions)}, test {len(test)}")
    print(zone_count_table(test).to_string())
    print("\nfull cohort zone counts:\n" + lesions.groupby(["view", "zone"]).size().to_string())
    return test


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_ROOT / date.today().isoformat())
    parser.add_argument("--reuse-detections", action="store_true")
    parser.add_argument("--insights-only", action="store_true")
    parser.add_argument("--whole-dataset", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.whole_dataset:
        run_whole_dataset(args.out_dir)
        return
    lesions = run_lesion_table(args.out_dir)
    lesions.to_csv(args.out_dir / "lesion_table_test.csv", index=False)
    detections = run_operating_points(lesions, args.out_dir, args.reuse_detections)
    if args.insights_only:
        run_insights(lesions, detections, args.out_dir)
        return
    weights, studies = study_resampling_weights(lesions.study_id)
    primary = zone_comparison(detection_table(lesions, detections, "centre"), "zone", weights, studies)
    primary.to_csv(args.out_dir / "zone_sensitivity_primary.csv", index=False)
    print("\n3e PRIMARY (centre hit, ResEnc-L region zones); diff = zone - same-view background, study bootstrap 95% CI\n")
    print(format_comparison(primary))
    adjusted = adjusted_zone_effects(detection_table(lesions, detections, "centre"), "zone")
    adjusted.to_csv(args.out_dir / "adjusted_zone_effects_primary.csv", index=False)
    print("\n3f POOLED GEE (6 four-class models, model fixed effect, adjusted for type, log area, density; study-clustered)\n")
    print(adjusted.round(3).to_string(index=False))

    profile = confounder_profile(lesions)
    profile.to_csv(args.out_dir / "confounder_profile.csv", index=False)
    print("\n3g LESION MIX AND SIZE BY ZONE (test lesions)\n")
    print(profile.round(3).to_string(index=False))
    strata = stratified_sensitivity(detection_table(lesions, detections, "centre"), "zone")
    strata.to_csv(args.out_dir / "stratified_sensitivity.csv", index=False)
    shown = strata[strata.zone.isin(["no-mans_land", "milky_way"])]
    print("\n3g STRATIFIED (pooled over 6 four-class models; lesions = unique lesions per cell)\n")
    print(shown.round(3).to_string(index=False))

    robust, robust_adjusted = robustness_summary(lesions, detections, weights, studies)
    robust.to_csv(args.out_dir / "robustness_differences.csv", index=False)
    robust_adjusted.to_csv(args.out_dir / "robustness_adjusted.csv", index=False)
    print("\n3h ROBUSTNESS: zone - background difference over the 6 four-class models\n")
    print(robust[robust.n >= MIN_ANALYSABLE_ZONE].round(3).to_string(index=False))
    print("\n3h ROBUSTNESS: pooled adjusted odds ratio\n")
    shown = robust_adjusted[["variant", "fp_rate", "contrast", "zone_lesions", "zone_studies", "odds_ratio", "or_lo", "or_hi", "p", "model_x_zone_p"]]
    print(shown.round(3).to_string(index=False))
    run_figures(lesions, detections, primary, args.out_dir)


def run_figures(lesions: pd.DataFrame, detections: pd.DataFrame, primary: pd.DataFrame, out_dir: Path) -> None:
    plot_difference_forest(primary, out_dir / "forest_zone_difference.png")
    for rate in FP_RATES:
        plot_zone_sensitivity(primary, rate, out_dir / f"zone_sensitivity_fp{rate:g}.png")
    operating = pd.read_csv(out_dir / "operating_points.csv")
    threshold = operating.query("model == 'D-FINE-L' and rule == 'centre' and fp_rate == 1.0").threshold.iloc[0]
    table = detection_table(lesions, detections, "centre").query("fp_rate == 1.0")
    missed = plot_missed_examples(table, "D-FINE-L", threshold, out_dir / "missed_target_zone_examples.png")
    missed.to_csv(out_dir / "missed_target_zone_lesions.csv", index=False)
    print(f"\n3i figures written; target-zone lesions missed by >=5/6 models at 1.0 FP: {len(missed)}")
    print(missed[["finding_id", "view", "zone", "lesion_type", "box_area", "finding_birads", "density", "missed_by"]].round(0).to_string(index=False))


def run_operating_points(lesions: pd.DataFrame, out_dir: Path, reuse: bool) -> pd.DataFrame:
    if reuse and (out_dir / "lesion_detections.csv").exists():
        return pd.read_csv(out_dir / "lesion_detections.csv")
    gt, test_images = load_test_ground_truth()
    print(f"\ntest images {len(test_images)}, 4-class GT boxes (class-agnostic) {len(gt)}, "
          f"lesion keys found in GT {lesions.key.isin(gt.key).sum()}/{len(lesions)}")
    summary, detections = operating_points(lesions, gt, test_images)
    summary.to_csv(out_dir / "operating_points.csv", index=False)
    detections.to_csv(out_dir / "lesion_detections.csv", index=False)
    print(summary.round(3).to_string(index=False))
    return detections


if __name__ == "__main__":
    main()
