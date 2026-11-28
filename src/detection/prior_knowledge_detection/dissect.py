import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from src.detection.data import load_records
from src.detection.prior_knowledge_detection.compare import load_val_predictions, validation_set
from src.detection.prior_knowledge_detection.config import PriorDetectionConfig
from src.detection.prior_knowledge_detection.zone_decision import (
    candidate_zones,
    crop_widths,
    fit_zone_model,
    load_landmarks,
    zone_training_pixels,
)
from src.detection.zone_analysis import BOX_COLUMNS, greedy_match, threshold_at_fp_rate

OUTPUT_ROOT = Path("/home/deniztemur/Results/PriorKnowledge/dissection")
AGNOSTIC_NMS_IOU = 0.3
BUDGETS = (0.1, 0.25, 0.5, 1.0, 2.0)
DECISION_BUDGETS = (0.5, 1.0)
REQUIRED_BUDGET_BINS = [0, 0.5, 1.0, 2.0, 5.0, np.inf]
REQUIRED_BUDGET_LABELS = ["<=0.5", "0.5-1", "1-2", "2-5", ">5"]
NO_CANDIDATE = "no candidate"
MIN_ADJUSTED_ZONE = 30
ZONE_ORDER = ["background", "no-mans_land", "milky_way", "retroareolar", "inner_half"]
ADJUSTED_FORMULA = (
    "detected ~ C(zone, Treatment('background')) + C(lesion_type, Treatment('Mass')) + C(size_tertile, Treatment('medium'))"
    " + C(density_group, Treatment('C')) + C(view)"
)
CRUDE_FORMULA = "detected ~ C(zone, Treatment('background'))"


def match_fold(run_dir: Path, fold: int) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    gt, lesions, images = validation_set(fold)
    predictions = load_val_predictions(run_dir, AGNOSTIC_NMS_IOU)
    gt_by_image = dict(tuple(gt.groupby("image_id")))
    empty = next(iter(predictions.values())).iloc[:0]
    hits, matched = {}, []
    for image_id in images:
        frame = predictions.get(image_id, empty)
        image_gt = gt_by_image.get(image_id, gt.iloc[:0])
        gt_hit, is_tp = greedy_match(frame[BOX_COLUMNS].to_numpy(float), frame.score.to_numpy(float), image_gt[BOX_COLUMNS].to_numpy(float), "centre")
        hits.update(zip(image_gt.key, gt_hit))
        matched.append(frame.assign(is_tp=is_tp, image_has_lesion=len(image_gt) > 0))
    preds = pd.concat(matched, ignore_index=True).assign(fold=fold)
    lesions = lesions.drop(columns="size_tertile").assign(fold=fold, hit_score=lesions.key.map(hits).to_numpy())
    false_alarm_scores = np.sort(preds.score[~preds.is_tp].to_numpy())
    above = len(false_alarm_scores) - np.searchsorted(false_alarm_scores, lesions.hit_score.to_numpy(), side="left")
    lesions["required_fp_rate"] = np.where(np.isfinite(lesions.hit_score), above / len(images), np.inf)
    for budget in BUDGETS:
        threshold = threshold_at_fp_rate(preds.score.to_numpy(), preds.is_tp.to_numpy(), len(images), budget)
        lesions[f"detected@{budget}"] = lesions.hit_score >= threshold
        preds[f"false_alarm@{budget}"] = (preds.score >= threshold) & ~preds.is_tp
    return lesions, preds, len(images)


def match_run(pattern: str, folds: list[int]) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    parts = [match_fold(Path(pattern.format(fold)), fold) for fold in folds]
    lesions = pd.concat([p[0] for p in parts], ignore_index=True)
    preds = pd.concat([p[1] for p in parts], ignore_index=True)
    return add_lesion_strata(lesions), preds, sum(p[2] for p in parts)


def add_lesion_strata(lesions: pd.DataFrame) -> pd.DataFrame:
    lesions = lesions.copy()
    lesions["size_tertile"] = pd.qcut(lesions.box_area, 3, labels=["small", "medium", "large"]).astype(str)
    lesions["density_group"] = lesions.density.replace({"A": "A/B", "B": "A/B"})
    lesions["outcome@1.0"] = lesion_outcome(lesions, 1.0)
    lesions["required_budget"] = required_budget_bin(lesions.required_fp_rate)
    return lesions


def lesion_outcome(lesions: pd.DataFrame, budget: float) -> pd.Series:
    has_candidate = np.isfinite(lesions.hit_score)
    return pd.Series(
        np.select([lesions[f"detected@{budget}"], has_candidate], ["found", "ranks low"], default=NO_CANDIDATE),
        index=lesions.index,
    )


def required_budget_bin(required: pd.Series) -> pd.Series:
    bins = pd.cut(required.replace(np.inf, np.nan), REQUIRED_BUDGET_BINS, labels=REQUIRED_BUDGET_LABELS, right=True, include_lowest=True)
    return bins.astype(str).replace("nan", NO_CANDIDATE)


def sensitivity_summary(lesions: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({budget: [lesions[f"detected@{budget}"].mean()] for budget in BUDGETS}, index=["sensitivity"])


def type_by_zone(lesions: pd.DataFrame, budget: float) -> pd.DataFrame:
    detected = lesions[f"detected@{budget}"]
    table = lesions.assign(detected=detected).groupby(["lesion_type", "zone"]).detected.agg(n="size", found="sum", sensitivity="mean")
    return table.unstack("zone").reindex(columns=ZONE_ORDER, level=1)


def zone_composition(lesions: pd.DataFrame) -> pd.DataFrame:
    shares = pd.crosstab(lesions.zone, lesions.lesion_type, normalize="index").round(3)
    sizes = pd.crosstab(lesions.zone, lesions.size_tertile, normalize="index").round(3).add_prefix("size_")
    density = pd.crosstab(lesions.zone, lesions.density_group, normalize="index").round(3).add_prefix("density_")
    counts = lesions.zone.value_counts().rename("n")
    return pd.concat([counts, shares, sizes, density], axis=1).reindex(ZONE_ORDER)


def zone_odds_ratios(lesions: pd.DataFrame, budget: float) -> pd.DataFrame:
    frame = lesions.assign(detected=lesions[f"detected@{budget}"].astype(int))
    frame = frame[frame.zone.map(frame.zone.value_counts()) >= MIN_ADJUSTED_ZONE]
    rows = []
    for name, formula in (("crude", CRUDE_FORMULA), ("adjusted", ADJUSTED_FORMULA)):
        result = smf.gee(formula, groups="study_id", data=frame, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Independence()).fit()
        intervals = result.conf_int()
        for term in result.params.index:
            if term == "Intercept":
                continue
            rows.append({
                "budget": budget, "model": name, "term": term, "odds_ratio": np.exp(result.params[term]),
                "or_lo": np.exp(intervals.loc[term, 0]), "or_hi": np.exp(intervals.loc[term, 1]), "p": result.pvalues[term],
            })
    return pd.DataFrame(rows)


def standardised_zone_sensitivity(lesions: pd.DataFrame, budget: float) -> pd.DataFrame:
    detected = lesions[f"detected@{budget}"]
    background = lesions.zone == "background"
    type_sensitivity_background = detected[background].groupby(lesions.lesion_type[background]).mean()
    rows = []
    for zone in ZONE_ORDER:
        in_zone = lesions.zone == zone
        if not in_zone.any():
            continue
        mix = lesions.lesion_type[in_zone].value_counts(normalize=True)
        expected = float((mix * type_sensitivity_background.reindex(mix.index)).sum())
        rows.append({"budget": budget, "zone": zone, "n": int(in_zone.sum()), "observed": detected[in_zone].mean(),
                     "expected_from_type_mix": expected, "observed_minus_expected": detected[in_zone].mean() - expected})
    return pd.DataFrame(rows)


def outcome_by_budget(lesions: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    rows = []
    for budget in BUDGETS:
        outcome = lesion_outcome(lesions, budget)
        groups = lesions.groupby(by) if by else [("all", lesions)]
        for key, group in groups:
            counts = outcome[group.index].value_counts()
            rows.append({"budget": budget, by or "group": key, "n": len(group),
                         **{name: int(counts.get(name, 0)) for name in ("found", "ranks low", NO_CANDIDATE)}})
    return pd.DataFrame(rows)


def required_budget_table(lesions: pd.DataFrame, by: str) -> pd.DataFrame:
    order = REQUIRED_BUDGET_LABELS + [NO_CANDIDATE]
    return pd.crosstab(lesions[by], lesions.required_budget).reindex(columns=order, fill_value=0)


def zone_model(records: pd.DataFrame, image_root: str):
    marks = load_landmarks()
    lesion_images = set(records[records.is_positive | records.has_untargeted].image_id)
    model = fit_zone_model(zone_training_pixels(lesion_images, marks, np.random.default_rng(3407)))
    return model, marks, crop_widths(records, image_root)


def false_alarm_zones(preds: pd.DataFrame, lesions: pd.DataFrame, num_images: int, zoning) -> pd.DataFrame:
    model, marks, widths = zoning
    zoned_lesions = candidate_zones(lesions[["image_id", *BOX_COLUMNS]].assign(row=lesions.index), model, marks, widths).set_index("row").zone
    rows = []
    for budget in DECISION_BUDGETS:
        alarms = candidate_zones(preds[preds[f"false_alarm@{budget}"]], model, marks, widths)
        detected = lesions[f"detected@{budget}"]
        for zone in ZONE_ORDER:
            in_zone = zoned_lesions == zone
            zone_alarms = alarms.zone == zone
            rows.append({
                "budget": budget, "zone": zone, "lesions": int(in_zone.sum()), "lesion_share": in_zone.mean(),
                "sensitivity": detected[in_zone.reindex(lesions.index, fill_value=False)].mean() if in_zone.any() else np.nan,
                "false_alarms": int(zone_alarms.sum()), "false_alarm_share": zone_alarms.mean(),
                "false_alarms_per_image": zone_alarms.sum() / num_images,
                "on_normal_images": int((zone_alarms & ~alarms.image_has_lesion).sum()),
                "false_alarms_per_lesion": zone_alarms.sum() / max(1, in_zone.sum()),
            })
    return pd.DataFrame(rows)


def paired_outcome_transitions(baseline: pd.DataFrame, lever: pd.DataFrame, budget: float) -> pd.DataFrame:
    joined = baseline.set_index("finding_id")[["lesion_type", "zone", "size_tertile"]].assign(
        baseline=lesion_outcome(baseline, budget).to_numpy())
    joined["lever"] = lesion_outcome(lever, budget).set_axis(lever.finding_id).reindex(joined.index)
    return pd.crosstab(joined.baseline, joined.lever, margins=True)


def save_and_print(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with pd.option_context("display.width", 220, "display.max_columns", 40, "display.precision", 3):
        for name, table in tables.items():
            table.to_csv(out_dir / f"{name}.csv")
            print(f"\n== {out_dir.name}: {name} ==\n{table}")


def dissect(name: str, lesions: pd.DataFrame, preds: pd.DataFrame, num_images: int, zoning, adjusted: bool) -> None:
    tables = {
        "sensitivity": sensitivity_summary(lesions),
        "zone_composition": zone_composition(lesions),
        "type_by_zone@1.0": type_by_zone(lesions, 1.0),
        "standardised_zone_sensitivity": pd.concat([standardised_zone_sensitivity(lesions, b) for b in DECISION_BUDGETS]),
        "outcome_by_budget": outcome_by_budget(lesions),
        "outcome_by_budget_zone": outcome_by_budget(lesions, "zone"),
        "outcome_by_budget_type": outcome_by_budget(lesions, "lesion_type"),
        "required_budget_by_zone": required_budget_table(lesions, "zone"),
        "required_budget_by_type": required_budget_table(lesions, "lesion_type"),
        "required_budget_by_size": required_budget_table(lesions, "size_tertile"),
        "false_alarm_zones": false_alarm_zones(preds, lesions, num_images, zoning),
    }
    if adjusted:
        tables["zone_odds_ratios"] = pd.concat([zone_odds_ratios(lesions, b) for b in DECISION_BUDGETS])
    save_and_print(tables, OUTPUT_ROOT / name)
    lesions.to_csv(OUTPUT_ROOT / name / "lesions.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dissect detection misses and false alarms by zone, lesion type, size and budget.")
    parser.add_argument("--baseline", default="/home/deniztemur/Results/PriorKnowledge/retinanet_r50_fpn_v2_four_class_e40_baseline_fold{}")
    parser.add_argument("--lever", default="/home/deniztemur/Results/PriorKnowledge/second_look_b5_s2e5_e40_fold{}")
    parser.add_argument("--lever_name", default="second_look_s2e5")
    parser.add_argument("--baseline_folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--lever_folds", type=int, nargs="+", default=[0])
    args = parser.parse_args()

    cfg = PriorDetectionConfig(class_set="four_class")
    records = load_records(cfg)
    zoning = zone_model(records[records.split == "training"], cfg.image_root)

    baseline_all = match_run(args.baseline, args.baseline_folds)
    dissect(f"baseline_folds{''.join(map(str, args.baseline_folds))}", *baseline_all, zoning, adjusted=True)

    folds = args.lever_folds
    baseline_paired = match_run(args.baseline, folds)
    lever = match_run(args.lever, folds)
    suffix = f"folds{''.join(map(str, folds))}"
    dissect(f"baseline_{suffix}", *baseline_paired, zoning, adjusted=len(folds) == 5)
    dissect(f"{args.lever_name}_{suffix}", *lever, zoning, adjusted=len(folds) == 5)
    transitions = {f"transitions@{b}": paired_outcome_transitions(baseline_paired[0], lever[0], b) for b in DECISION_BUDGETS}
    save_and_print(transitions, OUTPUT_ROOT / f"paired_{args.lever_name}_{suffix}")


if __name__ == "__main__":
    main()
