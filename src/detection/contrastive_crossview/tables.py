import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision.ops import nms

from src.detection.data import load_records
from src.detection.prior_knowledge_detection.config import PriorDetectionConfig
from src.detection.prior_knowledge_detection.folds import assign_folds
from src.detection.zone_analysis import BOX_COLUMNS, build_lesion_table, centre_inside

from src.detection.contrastive_crossview.config import ContrastiveConfig


def training_records(cfg: ContrastiveConfig) -> pd.DataFrame:
    records = load_records(PriorDetectionConfig(class_set="four_class"))
    training = records[records.split == "training"].copy()
    training["fold"] = training.study_id.map(assign_folds(training, cfg.num_folds, cfg.seed)).astype(int)
    spacing = pd.read_csv(cfg.spacing_csv).set_index("image_id").imager_pixel_spacing_row_mm
    training["mm_per_px"] = spacing.reindex(training.image_id).to_numpy(np.float32)
    if training.mm_per_px.isna().any():
        raise ValueError(f"{int(training.mm_per_px.isna().sum())} training images without pixel spacing")
    return training.reset_index(drop=True)


def lesion_table(training: pd.DataFrame) -> pd.DataFrame:
    lesions = build_lesion_table()
    lesions = lesions[lesions.image_id.isin(set(training.image_id))].copy()
    lesions["fold"] = lesions.image_id.map(training.set_index("image_id").fold)
    counts = lesions.groupby(["study_id", "laterality", "view"]).size().unstack("view", fill_value=0)
    lesions = lesions.join(counts.rename(columns=lambda v: f"n_{v}"), on=["study_id", "laterality"])
    other = np.where(lesions.view == "CC", lesions.n_MLO, lesions.n_CC)
    lesions["pairing"] = np.select(
        [other == 0, (lesions.n_CC == 1) & (lesions.n_MLO == 1)], ["single_view", "one_to_one"], "multiple")
    return lesions.reset_index(drop=True)


def positive_pairs(lesions: pd.DataFrame) -> pd.DataFrame:
    one = lesions[lesions.pairing == "one_to_one"]
    cc = one[one.view == "CC"].set_index(["study_id", "laterality"])
    mlo = one[one.view == "MLO"].set_index(["study_id", "laterality"])
    pairs = cc[["image_id", "finding_id", "lesion_type", "fold", *BOX_COLUMNS]].join(
        mlo[["image_id", "finding_id", "lesion_type", *BOX_COLUMNS]], lsuffix="_cc", rsuffix="_mlo", how="inner")
    pairs = pairs.rename(columns={"fold_cc": "fold"}).reset_index()
    pairs["cc_box"] = list(pairs[[f"{c}_cc" for c in BOX_COLUMNS]].to_numpy(np.float32))
    pairs["mlo_box"] = list(pairs[[f"{c}_mlo" for c in BOX_COLUMNS]].to_numpy(np.float32))
    return pairs[["study_id", "laterality", "fold", "image_id_cc", "image_id_mlo", "finding_id_cc", "finding_id_mlo",
                  "lesion_type_cc", "lesion_type_mlo", "cc_box", "mlo_box"]]


def normal_breasts(training: pd.DataFrame) -> pd.DataFrame:
    flags = training.groupby(["study_id", "laterality"]).agg(
        positive=("is_positive", "any"), untargeted=("has_untargeted", "any"), fold=("fold", "first"))
    first_image = training.drop_duplicates(["study_id", "laterality", "view_position"]).pivot(
        index=["study_id", "laterality"], columns="view_position", values="image_id")
    normals = flags.join(first_image).dropna(subset=["CC", "MLO"])
    normals = normals[~normals.positive & ~normals.untargeted]
    return normals.rename(columns={"CC": "image_id_cc", "MLO": "image_id_mlo"}).reset_index()[
        ["study_id", "laterality", "fold", "image_id_cc", "image_id_mlo"]]


def load_candidates(cfg: ContrastiveConfig, training: pd.DataFrame) -> pd.DataFrame:
    cache = Path(cfg.output_dir) / f"candidates_nms{cfg.agnostic_nms_iou}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    parts = []
    for fold in range(cfg.num_folds):
        preds = pd.read_csv(Path(cfg.candidate_run.format(fold)) / "metrics" / "val_predictions.csv")
        for _, frame in preds.groupby("image_id", sort=False):
            keep = nms(torch.tensor(frame[BOX_COLUMNS].to_numpy(float)), torch.tensor(frame.score.to_numpy(float)), cfg.agnostic_nms_iou)
            parts.append(frame.iloc[keep.numpy()])
    candidates = pd.concat(parts, ignore_index=True)
    gt = training.set_index("image_id").boxes
    on_lesion = np.zeros(len(candidates), bool)
    for image_id, index in candidates.groupby("image_id").indices.items():
        boxes = gt.get(image_id)
        if boxes is not None and len(boxes):
            on_lesion[index] = centre_inside(candidates.iloc[index][BOX_COLUMNS].to_numpy(float), boxes).any(axis=1)
    candidates["on_lesion"] = on_lesion
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(candidates))
    return candidates


def any_finding_boxes(cfg: ContrastiveConfig) -> dict[str, np.ndarray]:
    findings = pd.read_csv(cfg.csv_path)
    findings = findings[findings.finding_categories != "['No Finding']"].dropna(subset=BOX_COLUMNS)
    return {image_id: g[BOX_COLUMNS].to_numpy(np.float32) for image_id, g in findings.groupby("image_id")}


def negative_pools(candidates: pd.DataFrame, findings: dict[str, np.ndarray], pool: int) -> dict[str, np.ndarray]:
    on_finding = np.zeros(len(candidates), bool)
    for image_id, index in candidates.groupby("image_id").indices.items():
        boxes = findings.get(image_id)
        if boxes is not None:
            on_finding[index] = centre_inside(candidates.iloc[index][BOX_COLUMNS].to_numpy(float), boxes).any(axis=1)
    usable = candidates[~candidates.on_lesion & ~on_finding]
    top = usable.sort_values("score", ascending=False).groupby("image_id").head(pool)
    return {image_id: g[BOX_COLUMNS].to_numpy(np.float32) for image_id, g in top.groupby("image_id")}
