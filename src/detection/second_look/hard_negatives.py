from typing import Iterator

import numpy as np
import pandas as pd

from src.detection.data import BalancedSampler

UNSEEN_QUANTILE = 0.9


class HardNormalSampler(BalancedSampler):
    def __init__(self, records: pd.DataFrame, neg_per_pos: float, seed: int, mined_fraction: float) -> None:
        super().__init__(records, neg_per_pos, seed)
        self.mined_fraction = mined_fraction
        self.hardness = np.full(len(records), np.nan)
        self.last_mined: np.ndarray = np.zeros(0, int)

    def update(self, indices: list[int], scores: np.ndarray) -> None:
        self.hardness[np.asarray(indices)] = scores

    def _weights(self) -> np.ndarray:
        values = self.hardness[self.negatives]
        seen = np.isfinite(values)
        prior = np.quantile(values[seen], UNSEEN_QUANTILE) if seen.any() else 1.0
        return np.where(seen, values, prior) + 1e-6

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        mined_count = round(self.mined_fraction * self.num_negatives)
        weights = self._weights()
        mined = rng.choice(self.negatives, mined_count, replace=False, p=weights / weights.sum())
        rest = rng.choice(np.setdiff1d(self.negatives, mined), self.num_negatives - mined_count, replace=False)
        self.last_mined = mined
        indices = np.concatenate([self.positives, mined, rest])
        rng.shuffle(indices)
        return iter(indices.tolist())

    def statistics(self) -> dict[str, float]:
        values = self.hardness[self.negatives]
        seen = np.isfinite(values)
        mined = self.hardness[self.last_mined]
        return {"normals_seen_fraction": float(seen.mean()),
                "normal_hardness_all": float(np.nanmean(values)) if seen.any() else float("nan"),
                "normal_hardness_mined": float(np.nanmean(mined)) if np.isfinite(mined).any() else float("nan")}

    def state_dict(self) -> dict:
        return {"hardness": self.hardness.copy()}

    def load_state_dict(self, state: dict) -> None:
        self.hardness = state["hardness"].copy()
