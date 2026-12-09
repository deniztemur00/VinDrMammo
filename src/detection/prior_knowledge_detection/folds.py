import numpy as np
import pandas as pd

from src.detection.config import DetectionConfig
from src.detection.data import _limit, load_records, split_records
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


def _reference_fold_map(cfg: PriorDetectionConfig) -> pd.Series | None:
    ref_csv = getattr(cfg, "fold_reference_csv", None)
    if not ref_csv:
        return None
    ref_cfg = DetectionConfig(csv_path=ref_csv, class_set="four_class", exclude_untargeted_only=False)
    ref_train = load_records(ref_cfg)
    ref_train = ref_train[ref_train.split == "training"]
    return assign_folds(ref_train, cfg.num_folds, cfg.seed)


def prior_splits(records: pd.DataFrame, cfg: PriorDetectionConfig) -> dict[str, pd.DataFrame]:
    if getattr(cfg, "exclude_untargeted_only", False):
        records = records[~(records.has_untargeted & ~records.is_positive)]
    if cfg.fold is None:
        splits = split_records(records, cfg)
        return {"train": splits["train"], "val": splits["val"]}
    training = records[records.split == "training"]
    ref_folds = _reference_fold_map(cfg)
    val_datasets = getattr(cfg, "val_datasets", None)
    val_ds_list = [d.strip() for d in val_datasets.split(",") if d.strip()] if isinstance(val_datasets, str) else list(val_datasets or [])
    if "dataset" in training.columns and val_ds_list:
        val_pool = training[training.dataset.isin(val_ds_list)]
        extra_train = training[~training.dataset.isin(val_ds_list)]
        fold_map = ref_folds if ref_folds is not None else assign_folds(val_pool, cfg.num_folds, cfg.seed)
        held_out = val_pool.study_id.map(fold_map) == cfg.fold
        splits = {
            "train": pd.concat([val_pool[~held_out], extra_train], ignore_index=True),
            "val": val_pool[held_out],
        }
    else:
        fold_map = ref_folds if ref_folds is not None else assign_folds(training, cfg.num_folds, cfg.seed)
        held_out = training.study_id.map(fold_map) == cfg.fold
        splits = {"train": training[~held_out], "val": training[held_out]}
    if cfg.limit_images:
        splits = {name: _limit(split, cfg.limit_images, cfg.seed) for name, split in splits.items()}
    return {name: split.reset_index(drop=True) for name, split in splits.items()}
