from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor

from src.detection.data import BalancedSampler


def load_image_birads(csv_path: str) -> dict[str, str]:
    raw = pd.read_csv(csv_path, usecols=["image_id", "breast_birads"])
    return raw.groupby("image_id")["breast_birads"].first().to_dict()


class BiradsWeightedSampler(BalancedSampler):
    """Balanced pos:neg sampler that upweights BI-RADS-2 benign mimics among clean negatives (training only)."""

    def __init__(
        self,
        records: pd.DataFrame,
        neg_per_pos: float,
        seed: int,
        birads_map: dict[str, str],
        birads2_weight: float = 2.0,
    ) -> None:
        super().__init__(records, neg_per_pos, seed)
        neg_birads = records.iloc[self.negatives].image_id.map(birads_map).fillna("")
        weights = np.where(neg_birads.to_numpy() == "BI-RADS 2", float(birads2_weight), 1.0)
        self.neg_probs = weights / weights.sum()
        self.birads2_neg_count = int((neg_birads == "BI-RADS 2").sum())

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        negatives = rng.choice(self.negatives, self.num_negatives, replace=False, p=self.neg_probs)
        indices = np.concatenate([self.positives, negatives])
        rng.shuffle(indices)
        return iter(indices.tolist())


def compute_mil_loss(
    logits: Tensor,
    targets: list[dict],
    records: pd.DataFrame,
    birads_map: dict[str, str],
    topk: int = 3,
    temp: float = 2.0,
    birads2_weight: float = 2.0,
    denoising_meta_values: dict | None = None,
) -> Tensor:
    """Zero-shift Top-K smooth-max MIL BCE loss over matching (non-denoising) query lesionness logits."""
    if denoising_meta_values is not None and "dn_num_split" in denoising_meta_values:
        _, logits = torch.split(logits, denoising_meta_values["dn_num_split"], dim=1)
    q_score = logits.float().amax(dim=-1)
    k = min(topk, q_score.size(1))
    top_vals = q_score.topk(k, dim=1).values
    w = torch.softmax(temp * top_vals, dim=1)
    img_logit = (w * top_vals).sum(dim=1)

    y_vals, w_vals = [], []
    for target in targets:
        rec = records.iloc[target["index"]]
        if bool(rec.is_positive):
            y_vals.append(1.0)
            w_vals.append(1.0)
        else:
            b = birads_map.get(rec.image_id, "")
            if b == "BI-RADS 2":
                y_vals.append(0.0)
                w_vals.append(float(birads2_weight))
            elif b == "BI-RADS 1":
                y_vals.append(0.0)
                w_vals.append(1.0)
            else:
                # Ambiguous ~is_positive BI-RADS 3-5 (other-view lesion or untargeted finding): mask out
                y_vals.append(0.0)
                w_vals.append(0.0)

    y = torch.tensor(y_vals, dtype=torch.float32, device=logits.device)
    sw = torch.tensor(w_vals, dtype=torch.float32, device=logits.device)
    if float(sw.sum()) <= 0.0:
        return img_logit.sum() * 0.0
    bce = F.binary_cross_entropy_with_logits(img_logit, y, reduction="none")
    return (bce * sw).sum() / sw.sum()
