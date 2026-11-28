import numpy as np
import pandas as pd

from src.detection.data import _limit, split_records
from src.detection.prior_knowledge_detection.config import PriorDetectionConfig


def assign_folds(training: pd.DataFrame, num_folds: int, seed: int) -> pd.Series:
    study_is_positive = training.groupby("study_id").is_positive.any()
    rng = np.random.default_rng(seed)
    folds = {}
    for _, group in study_is_positive.groupby(study_is_positive):
        study_ids = group.index.to_numpy()
        rng.shuffle(study_ids)
        folds.update(zip(study_ids, np.arange(len(study_ids)) % num_folds))
    return pd.Series(folds, name="fold").rename_axis("study_id")


def prior_splits(records: pd.DataFrame, cfg: PriorDetectionConfig) -> dict[str, pd.DataFrame]:
    if cfg.fold is None:
        splits = split_records(records, cfg)
        return {"train": splits["train"], "val": splits["val"]}
    training = records[records.split == "training"]
    held_out = training.study_id.map(assign_folds(training, cfg.num_folds, cfg.seed)) == cfg.fold
    splits = {"train": training[~held_out], "val": training[held_out]}
    if cfg.limit_images:
        splits = {name: _limit(split, cfg.limit_images, cfg.seed) for name, split in splits.items()}
    return {name: split.reset_index(drop=True) for name, split in splits.items()}
