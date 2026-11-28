import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment

from src.detection.four_view_prior.data import load_nipples
from src.detection.prior_knowledge_detection.compare import load_val_predictions
from src.detection.zone_analysis import BOX_COLUMNS, pairwise_iou, threshold_at_fp_rate

CLASSES = ["Mass", "Calcification", "Asymmetry", "Architectural Distortion"]
GAP_EDGES = np.arange(-200.0, 201.0, 2.0)
GAP_SMOOTH_BINS = 2.0
DENSITY_FLOOR = 1e-6
LLR_CLIP = 6.0
MIN_SIZE_MM = 0.5
PROFILE_IOU = 0.3
SCORE_EPS = 1e-4
RULE_B = ["llr_gap", "log_size", "log_size_sq", "aspect_diff", "label_agree", "profile_cosine"]


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), SCORE_EPS, 1 - SCORE_EPS)
    return np.log(p / (1 - p))


def add_geometry(frame: pd.DataFrame) -> pd.DataFrame:
    nipples = load_nipples()
    frame = frame.join(nipples, on="image_id")
    width = (frame.crp_xmax - frame.crp_xmin).clip(lower=1.0)
    height = (frame.crp_ymax - frame.crp_ymin).clip(lower=1.0)
    cx, cy = (frame.crp_xmin + frame.crp_xmax) / 2, (frame.crp_ymin + frame.crp_ymax) / 2
    frame["r_mm"] = np.hypot(cx - frame.nipple_x, cy - frame.nipple_y) * frame.spacing_mm
    frame["size_mm"] = (np.sqrt(width * height) * frame.spacing_mm).clip(lower=MIN_SIZE_MM)
    frame["aspect"] = np.log(width / height)
    return frame


def class_profiles(run_dir: Path, frame: pd.DataFrame) -> np.ndarray:
    raw = load_val_predictions(run_dir)
    profiles = np.zeros((len(frame), len(CLASSES)), np.float32)
    for image_id, index in frame.groupby("image_id").indices.items():
        source = raw.get(image_id)
        if source is None:
            continue
        overlap = pairwise_iou(frame.iloc[index][BOX_COLUMNS].to_numpy(float), source[BOX_COLUMNS].to_numpy(float)) >= PROFILE_IOU
        for column, name in enumerate(CLASSES):
            scores = np.where(overlap & (source.label.to_numpy() == name)[None, :], source.score.to_numpy(float)[None, :], 0.0)
            profiles[index, column] = scores.max(axis=1)
    return profiles / np.maximum(np.linalg.norm(profiles, axis=1, keepdims=True), 1e-6)


def breast_image_pairs(frame: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    if not frame.index.equals(pd.RangeIndex(len(frame))):
        raise ValueError("frame must have a positional RangeIndex")
    pairs = []
    for _, breast in frame.groupby(["study_id", "laterality"]):
        by_view = {view: [g.index.to_numpy() for _, g in group.groupby("image_id")] for view, group in breast.groupby("view_position")}
        pairs.extend(itertools.product(by_view.get("CC", []), by_view.get("MLO", [])))
    return pairs


def fit_gap_model(true_gaps: np.ndarray, background_gaps: np.ndarray) -> dict:
    histogram, _ = np.histogram(background_gaps[np.isfinite(background_gaps)], GAP_EDGES, density=True)
    return {"t": stats.t.fit(true_gaps[np.isfinite(true_gaps)]),
            "background": np.maximum(gaussian_filter1d(histogram, GAP_SMOOTH_BINS), DENSITY_FLOOR)}


def gap_llr(gap: np.ndarray, model: dict) -> np.ndarray:
    bins = np.clip(np.digitize(gap, GAP_EDGES) - 1, 0, len(GAP_EDGES) - 2)
    llr = stats.t.logpdf(gap, *model["t"]) - np.log(model["background"][bins])
    return np.clip(np.nan_to_num(llr, nan=-LLR_CLIP), -LLR_CLIP, LLR_CLIP)


class PairFeatureBuilder:
    def __init__(self, frame: pd.DataFrame, profiles: np.ndarray, embeddings: dict[str, np.ndarray], gap_model: dict) -> None:
        self.r, self.size, self.aspect = frame.r_mm.to_numpy(), frame.size_mm.to_numpy(), frame.aspect.to_numpy()
        self.label = frame.label.astype("category").cat.codes.to_numpy()
        self.profiles, self.embeddings, self.gap_model = profiles, embeddings, gap_model
        self.names = [*RULE_B, *(f"{name}_cosine" for name in embeddings)]

    def __call__(self, cc: np.ndarray, mlo: np.ndarray) -> np.ndarray:
        log_size = np.log(self.size[cc][:, None] / self.size[mlo][None, :])
        features = np.stack([
            gap_llr(self.r[cc][:, None] - self.r[mlo][None, :], self.gap_model), log_size, log_size**2,
            np.abs(self.aspect[cc][:, None] - self.aspect[mlo][None, :]),
            (self.label[cc][:, None] == self.label[mlo][None, :]).astype(float),
            self.profiles[cc] @ self.profiles[mlo].T, *(values[cc] @ values[mlo].T for values in self.embeddings.values()),
        ], axis=2)
        return np.nan_to_num(features, nan=0.0, posinf=LLR_CLIP, neginf=-LLR_CLIP)


def matched_lift(scores: np.ndarray, pairs: list, pair_llr) -> np.ndarray:
    best_llr, partner = np.full(len(scores), -np.inf), np.zeros(len(scores))
    for cc, mlo in pairs:
        llr = np.clip(pair_llr(cc, mlo), -LLR_CLIP, LLR_CLIP)
        utility = np.maximum(llr, 0.0) * scores[cc][:, None] * scores[mlo][None, :]
        rows, cols = linear_sum_assignment(-utility)
        keep = utility[rows, cols] > 0
        rows, cols = rows[keep], cols[keep]
        for own, own_rows, other_p in ((cc, rows, scores[mlo][cols]), (mlo, cols, scores[cc][rows])):
            target = own[own_rows]
            better = llr[rows, cols] * other_p > np.maximum(best_llr[target], 0.0) * partner[target]
            best_llr[target[better]], partner[target[better]] = llr[rows, cols][better], other_p[better]
    return partner * np.maximum(np.where(np.isfinite(best_llr), best_llr, 0.0), 0.0)


def greedy_centre_match(boxes: np.ndarray, scores: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hit_score, hit_index, is_tp = np.full(len(gt), -np.inf), np.full(len(gt), -1), np.zeros(len(boxes), bool)
    if not len(gt) or not len(boxes):
        return hit_score, hit_index, is_tp
    centre = (boxes[:, :2] + boxes[:, 2:]) / 2
    eligible = ((centre[:, None, 0] >= gt[None, :, 0]) & (centre[:, None, 0] <= gt[None, :, 2])
                & (centre[:, None, 1] >= gt[None, :, 1]) & (centre[:, None, 1] <= gt[None, :, 3]))
    ious = pairwise_iou(boxes, gt)
    for det in np.argsort(-scores, kind="stable"):
        free = eligible[det] & ~np.isfinite(hit_score)
        if free.any():
            best = int(np.argmax(np.where(free, ious[det], -1.0)))
            hit_score[best], hit_index[best], is_tp[det] = scores[det], det, True
    return hit_score, hit_index, is_tp


def fold_froc(frame: pd.DataFrame, scores: np.ndarray, gt: pd.DataFrame, lesions: pd.DataFrame, num_images: int,
              budgets: tuple[float, ...]) -> dict:
    boxes = frame[BOX_COLUMNS].to_numpy(float)
    is_tp, hits, hit_index = np.zeros(len(frame), bool), {}, {}
    by_image = frame.groupby("image_id").indices
    for image_id, image_gt in gt.groupby("image_id"):
        index = by_image.get(image_id, np.zeros(0, int))
        score, matched, tp = greedy_centre_match(boxes[index], scores[index], image_gt[BOX_COLUMNS].to_numpy(float))
        is_tp[index] = tp
        hits.update(zip(image_gt.key, score))
        hit_index.update(zip(image_gt.key, np.where(matched >= 0, index[np.maximum(matched, 0)] if len(index) else -1, -1)))
    out = {"is_tp": is_tp, "hit_score": lesions.key.map(hits).fillna(-np.inf).to_numpy(),
           "hit_index": lesions.key.map(hit_index).fillna(-1).astype(int).to_numpy()}
    for budget in budgets:
        threshold = threshold_at_fp_rate(scores, is_tp, num_images, budget)
        out[f"detected@{budget}"] = out["hit_score"] >= threshold
    return out
