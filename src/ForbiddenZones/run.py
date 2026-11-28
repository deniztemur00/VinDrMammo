"""Entry point: BI-RADS 4-view ConvNeXt training on the full VinDr-Mammo set.

Owns data loading + the train/val split; delegates the loop/validation to
train_multitask.run_training. Density can be added later as a second task
(model gets a density head, run_training a second target) — run.py stays the
single entry point.

Run inside tmux:  python run.py
"""

import logging
import random
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.model_selection import StratifiedGroupKFold

from train_multitask import TrainConfig, run_training

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
logging.getLogger("torch._dynamo").setLevel(logging.ERROR)


def set_seed(seed_value: int = 1337):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"Random seed set to {seed_value}")


def build_split(df: pd.DataFrame, n_splits: int, seed: int):
    """Per-breast split, first fold = 80/20.

    Unit of the model is a breast (study_id + laterality), but the split is
    GROUPED BY study_id so both breasts of a patient land in the same fold (no
    cross-breast leakage). Stratified on the per-row breast BI-RADS.

    Returns (train_df, val_df, birads_map). birads_map is built over the FULL
    df so both splits share consistent label indices (rare-class safety).
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(
        sgkf.split(df, df["breast_birads"], groups=df["study_id"])
    )
    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    birads_map = {
        label: idx for idx, label in enumerate(sorted(df["breast_birads"].unique()))
    }
    return train_df, val_df, birads_map


def main():
    seed = 1337
    set_seed(seed)

    csv_path = "/home/deniztemur/VinDrMammo/metadata/all_dataset_with_cropped_coords.csv"
    df = pd.read_csv(csv_path)
    print(f"Loaded {df['study_id'].nunique()} studies ({len(df)} rows)")

    train_df, val_df, birads_map = build_split(df, n_splits=5, seed=seed)
    print(f"BI-RADS map: {birads_map}")

    cfg = TrainConfig(
        backbone="convnext",   # "convnext" | "vit"
        num_views=2,
        img_size=768,
        dataset_tag="full_dataset",  # -> run folder convnext_768_2view_full_dataset
        epochs=20,
        batch_size=4,
        grad_accum_steps=8,    # effective batch 32
        lr=3e-4,               # up from 1e-4: 28M@768 barely moved; smaller
                               # backbone (nano ~15M) + bigger LR to actually fit
        warmup_epochs=2,
        seed=seed,
    )

    best_f1 = run_training(train_df, val_df, birads_map, cfg)
    print(f"Done. Best val macro-F1 = {best_f1:.4f}")

    import gc
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    main()
