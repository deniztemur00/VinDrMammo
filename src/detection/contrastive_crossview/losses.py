import torch
import torch.nn.functional as F
from torch import Tensor


def pair_targets(cc_keys: Tensor, mlo_keys: Tensor) -> Tensor:
    return (cc_keys[:, None] == mlo_keys[None, :]) & (cc_keys[:, None] >= 0)


def sigmoid_pair_loss(logits: Tensor, cc_keys: Tensor, mlo_keys: Tensor) -> Tensor:
    signs = pair_targets(cc_keys, mlo_keys).float() * 2 - 1
    return -F.logsigmoid(signs * logits).sum() / logits.shape[0]


@torch.no_grad()
def pair_statistics(logits: Tensor, cc_keys: Tensor, mlo_keys: Tensor) -> dict[str, float]:
    target = pair_targets(cc_keys, mlo_keys)
    probabilities = logits.sigmoid()
    return {
        "positive_probability": probabilities[target].mean().item() if target.any() else float("nan"),
        "negative_probability": probabilities[~target].mean().item(),
        "positives": int(target.sum().item()),
    }
