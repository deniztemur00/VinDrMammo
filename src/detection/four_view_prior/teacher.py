import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

from src.detection.data import load_records
from src.detection.four_view_prior.data import load_nipples
from src.detection.prior_knowledge_detection.config import PriorDetectionConfig
from src.detection.prior_knowledge_detection.folds import assign_folds
from src.detection.zone_analysis import BOX_COLUMNS, build_lesion_table, centre_inside

BASELINE_FOLD_RUN = Path("/home/deniztemur/Results/PriorKnowledge/retinanet_r50_fpn_v2_four_class_e40_baseline_fold{}")
OUTPUT_ROOT = Path("/home/deniztemur/Results/FourViewPrior/teacher")
NUM_FOLDS = 5
SUPPORT_FLOOR = 1e-3
SCORE_EPS = 1e-4


def nipple_distance_mm(frame: pd.DataFrame, nipples: pd.DataFrame) -> np.ndarray:
    n = nipples.reindex(frame.image_id)
    cx = (frame.crp_xmin + frame.crp_xmax).to_numpy() / 2
    cy = (frame.crp_ymin + frame.crp_ymax).to_numpy() / 2
    return np.hypot(cx - n.nipple_x.to_numpy(), cy - n.nipple_y.to_numpy()) * n.spacing_mm.to_numpy()


def true_pair_gaps(nipples: pd.DataFrame, folds: pd.Series) -> pd.DataFrame:
    lesions = build_lesion_table()
    lesions = lesions[lesions.split == "training"].copy()
    lesions["r_mm"] = nipple_distance_mm(lesions, nipples)
    counts = lesions.groupby(["study_id", "laterality", "view"]).size().unstack(fill_value=0)
    one_to_one = counts[(counts.CC == 1) & (counts.MLO == 1)].index
    paired = lesions.set_index(["study_id", "laterality"]).loc[one_to_one].reset_index()
    wide = paired.pivot_table(index=["study_id", "laterality"], columns="view", values="r_mm").dropna()
    return pd.DataFrame({"fold": wide.index.get_level_values("study_id").map(folds).to_numpy(),
                         "gap_mm": (wide.CC - wide.MLO).to_numpy()})


def load_candidates(records: pd.DataFrame, folds: pd.Series, nipples: pd.DataFrame) -> pd.DataFrame:
    meta = records.set_index("image_id")[["study_id", "laterality", "view_position"]]
    parts = []
    for fold in range(NUM_FOLDS):
        preds = pd.read_csv(Path(str(BASELINE_FOLD_RUN).format(fold)) / "metrics" / "val_predictions.csv")
        parts.append(preds.assign(fold=fold))
    candidates = pd.concat(parts, ignore_index=True).join(meta[["laterality", "view_position"]], on="image_id")
    candidates["r_mm"] = nipple_distance_mm(candidates, nipples)
    candidates["is_lesion"] = False
    gt = records[records.is_positive].set_index("image_id").boxes
    for image_id, index in candidates[candidates.image_id.isin(gt.index)].groupby("image_id").groups.items():
        boxes = candidates.loc[index, BOX_COLUMNS].to_numpy(float)
        candidates.loc[index, "is_lesion"] = centre_inside(boxes, gt[image_id]).any(axis=1)
    return candidates


def partner_support(candidates: pd.DataFrame, t_params: tuple) -> np.ndarray:
    """max over the other view's boxes of (partner score x Student-t kernel of the CC-minus-MLO gap), peak = 1."""
    peak = stats.t.pdf(t_params[1], *t_params)
    support = np.zeros(len(candidates))
    groups = candidates.groupby(["study_id", "laterality"]).groups
    for (_, _), index in groups.items():
        breast = candidates.loc[index]
        for view, other in (("CC", "MLO"), ("MLO", "CC")):
            own, partner = breast[breast.view_position == view], breast[breast.view_position == other]
            if not len(own) or not len(partner):
                continue
            sign = 1.0 if view == "CC" else -1.0
            gap = sign * (own.r_mm.to_numpy()[:, None] - partner.r_mm.to_numpy()[None, :])
            kernel = stats.t.pdf(gap, *t_params) / peak
            support[own.index.to_numpy()] = np.nan_to_num(np.max(partner.score.to_numpy()[None, :] * kernel, axis=1))
    return support


def features(candidates: pd.DataFrame) -> np.ndarray:
    logit = np.log(candidates.score.clip(SCORE_EPS, 1 - SCORE_EPS) / (1 - candidates.score.clip(SCORE_EPS, 1 - SCORE_EPS)))
    log_support = np.log(candidates.support + SUPPORT_FLOOR)
    return np.column_stack([logit, log_support, logit * log_support])


def cross_fitted_scores(candidates: pd.DataFrame, gaps: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    rescored = pd.Series(np.nan, index=candidates.index)
    fits = []
    for fold in range(NUM_FOLDS):
        t_params = stats.t.fit(gaps[gaps.fold != fold].gap_mm)
        held_out = candidates.fold == fold
        candidates.loc[:, "support"] = partner_support(candidates, t_params)
        train = candidates[~held_out]
        model = LogisticRegression(C=1.0, max_iter=1000).fit(features(train), train.is_lesion)
        rescored[held_out] = model.predict_proba(features(candidates[held_out]))[:, 1]
        fits.append({"fold": fold, "t_df": t_params[0], "t_loc": t_params[1], "t_scale": t_params[2],
                     **dict(zip(["w_logit", "w_log_support", "w_interaction"], model.coef_[0])), "intercept": model.intercept_[0]})
    return rescored, pd.DataFrame(fits)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-fitted cross-view re-scoring of OOF baseline candidates (teacher check).")
    parser.parse_args()
    cfg = PriorDetectionConfig(class_set="four_class")
    records = load_records(cfg)
    training = records[records.split == "training"]
    folds = assign_folds(training, NUM_FOLDS, cfg.seed)
    nipples = load_nipples()
    candidates = load_candidates(training, folds, nipples)
    rescored, fits = cross_fitted_scores(candidates, true_pair_gaps(nipples, folds))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    fits.to_csv(OUTPUT_ROOT / "cross_fitted_parameters.csv", index=False)
    print(fits.round(3).to_string(index=False))
    for fold in range(NUM_FOLDS):
        out = OUTPUT_ROOT / f"teacher_fold{fold}" / "metrics"
        out.mkdir(parents=True, exist_ok=True)
        fold_candidates = candidates[candidates.fold == fold].assign(score=rescored[candidates.fold == fold])
        fold_candidates[["image_id", "study_id", "label", "score", *BOX_COLUMNS]].to_csv(out / "val_predictions.csv", index=False)
        print(f"fold {fold}: {len(fold_candidates)} candidates re-scored -> {out}")


if __name__ == "__main__":
    main()
