from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_iou

FROC_FP_RATES = (0.1, 0.25, 0.5, 1.0)
DETECTION_KEYS = ("boxes", "scores", "labels")


@dataclass
class ClassCurves:
    froc_fp_per_image: np.ndarray
    froc_recall: np.ndarray
    froc_thresholds: np.ndarray
    pr_recall: np.ndarray
    pr_precision: np.ndarray
    roc_fpr: np.ndarray
    roc_tpr: np.ndarray
    num_lesions: int

    def score_at_fp_rate(self, rate: float) -> float:
        within = self.froc_fp_per_image <= rate
        return float(self.froc_thresholds[within].min()) if within.any() else 1.0


def compute_metrics(
    predictions: list[dict], ground_truths: list[dict], class_names: list[str], froc_iou: float
) -> dict[str, float]:
    metrics = mean_ap50(predictions, ground_truths, class_names)
    for class_idx, name in enumerate(class_names):
        preds, gts = split_by_class(predictions, ground_truths, class_idx)
        for rate, recall in froc_recalls(preds, gts, froc_iou).items():
            metrics[f"froc@{rate}/{name}"] = recall
        metrics[f"image_auc/{name}"] = image_level_auc(preds, gts)
        metrics[f"hit_score/{name}"] = median_hit_score(preds, gts)
    for rate in FROC_FP_RATES:
        metrics[f"froc@{rate}"] = float(np.mean([metrics[f"froc@{rate}/{n}"] for n in class_names]))
    metrics["froc_mean"] = float(np.mean([metrics[f"froc@{r}"] for r in FROC_FP_RATES]))
    return metrics


def compute_curves(
    predictions: list[dict], ground_truths: list[dict], class_names: list[str], froc_iou: float
) -> dict[str, ClassCurves]:
    curves = {}
    for class_idx, name in enumerate(class_names):
        preds, gts = split_by_class(predictions, ground_truths, class_idx)
        fp_per_image, recall, thresholds = froc_curve(preds, gts, froc_iou)
        pr_recall, pr_precision = precision_recall_curve(preds, gts, iou_threshold=0.5)
        labels, scores = image_level_scores(preds, gts)
        fpr, tpr, _ = roc_curve(labels, scores) if 0 < labels.sum() < len(labels) else (np.zeros(1),) * 3
        curves[name] = ClassCurves(
            fp_per_image, recall, thresholds, pr_recall, pr_precision, fpr, tpr, sum(len(g) for g in gts)
        )
    return curves


def split_by_class(
    predictions: list[dict], ground_truths: list[dict], class_idx: int
) -> tuple[list[dict], list[torch.Tensor]]:
    preds = [{k: p[k][p["labels"] == class_idx] for k in DETECTION_KEYS} for p in predictions]
    gts = [g["boxes"][g["labels"] == class_idx] for g in ground_truths]
    return preds, gts


def mean_ap50(predictions: list[dict], ground_truths: list[dict], class_names: list[str]) -> dict[str, float]:
    metric = MeanAveragePrecision(iou_type="bbox", iou_thresholds=[0.5], class_metrics=True)
    metric.update([{k: p[k] for k in DETECTION_KEYS} for p in predictions], [{"boxes": g["boxes"], "labels": g["labels"]} for g in ground_truths])
    result = metric.compute()
    per_class = dict(zip(result["classes"].tolist(), result["map_per_class"].tolist()))
    metrics = {f"map50/{name}": per_class.get(idx, float("nan")) for idx, name in enumerate(class_names)}
    metrics["map50"] = float(np.nanmean(list(metrics.values())))
    return metrics


def froc_curve(
    predictions: list[dict], gt_boxes: list[torch.Tensor], iou_threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    num_lesions = max(1, sum(len(g) for g in gt_boxes))
    scores, is_tp = _ranked_matches(predictions, gt_boxes, iou_threshold)
    fp_per_image = np.cumsum(~is_tp) / len(gt_boxes)
    recall = np.cumsum(is_tp) / num_lesions
    return fp_per_image, recall, scores


def froc_recalls(
    predictions: list[dict], gt_boxes: list[torch.Tensor], iou_threshold: float
) -> dict[float, float]:
    if sum(len(g) for g in gt_boxes) == 0:
        return {rate: float("nan") for rate in FROC_FP_RATES}
    fp_per_image, recall, _ = froc_curve(predictions, gt_boxes, iou_threshold)
    return {rate: float(recall[fp_per_image <= rate].max(initial=0.0)) for rate in FROC_FP_RATES}


def precision_recall_curve(
    predictions: list[dict], gt_boxes: list[torch.Tensor], iou_threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    num_lesions = max(1, sum(len(g) for g in gt_boxes))
    _, is_tp = _ranked_matches(predictions, gt_boxes, iou_threshold)
    tp_cum = np.cumsum(is_tp)
    precision = tp_cum / np.arange(1, len(is_tp) + 1)
    return tp_cum / num_lesions, np.maximum.accumulate(precision[::-1])[::-1]


def _ranked_matches(
    predictions: list[dict], gt_boxes: list[torch.Tensor], iou_threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    scores, is_tp = _match_detections(predictions, gt_boxes, iou_threshold)
    order = np.argsort(-scores, kind="stable")
    return scores[order], is_tp[order]


def _match_detections(
    predictions: list[dict], gt_boxes: list[torch.Tensor], iou_threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    all_scores, all_tp = [], []
    for pred, gt in zip(predictions, gt_boxes):
        order = pred["scores"].argsort(descending=True)
        boxes, scores = pred["boxes"][order], pred["scores"][order]
        is_tp = np.zeros(len(scores), dtype=bool)
        if len(gt) and len(boxes):
            ious = box_iou(boxes, gt)
            matched = torch.zeros(len(gt), dtype=torch.bool)
            for det_idx in range(len(boxes)):
                candidate_ious = ious[det_idx].masked_fill(matched, -1)
                best = int(candidate_ious.argmax())
                if candidate_ious[best] >= iou_threshold:
                    matched[best] = True
                    is_tp[det_idx] = True
        all_scores.append(scores.numpy())
        all_tp.append(is_tp)
    return np.concatenate(all_scores), np.concatenate(all_tp)


def median_hit_score(predictions: list[dict], gt_boxes: list[torch.Tensor], iou_threshold: float = 0.5) -> float:
    hit_scores = []
    for pred, gt in zip(predictions, gt_boxes):
        if len(gt) and len(pred["boxes"]):
            overlaps = box_iou(gt, pred["boxes"]) >= iou_threshold
            hit_scores += [float(pred["scores"][row].max()) for row in overlaps if row.any()]
    return float(np.median(hit_scores)) if hit_scores else float("nan")


def image_level_scores(predictions: list[dict], gt_boxes: list[torch.Tensor]) -> tuple[np.ndarray, np.ndarray]:
    labels = np.array([len(g) > 0 for g in gt_boxes])
    scores = np.array([float(p["scores"].max()) if len(p["scores"]) else 0.0 for p in predictions])
    return labels, scores


def image_level_auc(predictions: list[dict], gt_boxes: list[torch.Tensor]) -> float:
    labels, scores = image_level_scores(predictions, gt_boxes)
    if labels.all() or not labels.any():
        return float("nan")
    return float(roc_auc_score(labels, scores))
