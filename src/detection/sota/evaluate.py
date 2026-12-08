from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import torch
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import nms

from src.detection.contrastive_crossview.matching import fold_froc
from src.detection.contrastive_crossview.pooled import paired
from src.detection.data import resolve_image_path
from src.detection.sota.config import SotaConfig
from src.detection.sota.data import canonicalize_image_and_boxes, cut_dual_native_crops
from src.detection.sota.model import DualContextStage2, LOGIT_EPS, fuse_predictions
from src.detection.zone_analysis import match_run, threshold_at_fp_rate


@torch.inference_mode()
def score_proposals_with_stage2(
    model: DualContextStage2,
    records: pd.DataFrame,
    proposals: dict[str, dict[str, np.ndarray]],
    spacing: dict[str, float],
    cfg: SotaConfig,
    device: torch.device,
) -> dict[str, dict[str, np.ndarray]]:
    model.eval()
    image_root = Path(cfg.image_root)
    amp_dtype = getattr(torch, cfg.amp_dtype)
    num_classes = len(cfg.class_names)
    chunk = cfg.inference_crop_chunk
    preds_by_img: dict[str, dict[str, np.ndarray]] = {}

    for rec in records.itertuples(index=False):
        prop = proposals[rec.image_id]
        boxes_orig = prop["boxes"].astype(np.float32)
        if len(boxes_orig) == 0:
            preds_by_img[rec.image_id] = {
                **prop,
                "s2_obj": np.zeros((0,), dtype=np.float32),
                "s2_cls": np.zeros((0, num_classes), dtype=np.float32),
            }
            continue
        raw = cv2.imread(str(resolve_image_path(rec, image_root)), cv2.IMREAD_GRAYSCALE)
        img, boxes_can = canonicalize_image_and_boxes(raw, boxes_orig, rec.laterality)
        mm = float(spacing.get(rec.image_id, 0.085))
        c_tight, c_wide = cut_dual_native_crops(img, boxes_can, mm, cfg, device=device)

        zo_parts, zc_parts = [], []
        for t_part, w_part in zip(c_tight.split(chunk), c_wide.split(chunk)):
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                zo, zc = model(t_part, w_part)
            zo_parts.append(zo.float().cpu())
            zc_parts.append(zc.float().cpu())

        preds_by_img[rec.image_id] = {
            **prop,
            "s2_obj": torch.cat(zo_parts, dim=0).numpy(),
            "s2_cls": torch.cat(zc_parts, dim=0).numpy(),
        }
    return preds_by_img


def predictions_to_froc_frame(
    records: pd.DataFrame, preds_by_img: dict[str, dict[str, np.ndarray]], class_names: list[str]
) -> pd.DataFrame:
    rows = []
    for rec in records.itertuples(index=False):
        p = preds_by_img[rec.image_id]
        s = np.clip(p["scores"], LOGIT_EPS, 1.0 - LOGIT_EPS)
        s1_logit = np.log(s / (1.0 - s))
        for k in range(len(p["boxes"])):
            b = p["boxes"][k]
            rows.append((
                rec.image_id, rec.study_id, class_names[int(p["labels"][k])],
                float(p["scores"][k]), float(s1_logit[k]), float(p["s2_obj"][k]),
                float(b[0]), float(b[1]), float(b[2]), float(b[3]),
            ))
    return pd.DataFrame(
        rows,
        columns=["image_id", "study_id", "label", "score", "s1_logit", "s2_obj", "crp_xmin", "crp_ymin", "crp_xmax", "crp_ymax"],
    )


def save_val_predictions_csv(
    records: pd.DataFrame,
    preds_by_img: dict[str, dict[str, np.ndarray]],
    class_names: list[str],
    stage1_weight: float,
    out_csv: Path,
) -> None:
    df = predictions_to_froc_frame(records, preds_by_img, class_names)
    fused_logit = stage1_weight * df["s1_logit"].to_numpy() + (1.0 - stage1_weight) * df["s2_obj"].to_numpy()
    df["score"] = 1.0 / (1.0 + np.exp(-fused_logit))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df[["image_id", "study_id", "label", "score", "crp_xmin", "crp_ymin", "crp_xmax", "crp_ymax"]].to_csv(out_csv, index=False)


def compute_map50(
    records: pd.DataFrame,
    preds_by_img: dict[str, dict[str, np.ndarray]],
    class_names: list[str],
    stage1_weight: float = 0.5,
    cls_mode: str = "logit",
    cls_logit_weight: float = 0.5,
    lesion_only: bool = False,
    agnostic: bool = False,
    max_detections: int = 100,
) -> dict[str, float]:
    preds, gts = [], []
    n_cls = len(class_names)
    for rec in records.itertuples(index=False):
        if lesion_only and not rec.is_positive:
            continue
        gt_b = torch.from_numpy(rec.boxes.astype(np.float32))
        gt_l = torch.zeros(len(gt_b), dtype=torch.int64) if agnostic else torch.from_numpy(rec.labels.astype(np.int64))
        p = preds_by_img[rec.image_id]
        boxes = torch.from_numpy(p["boxes"].astype(np.float32))
        if len(boxes) == 0:
            preds.append({"boxes": torch.zeros((0, 4)), "scores": torch.zeros((0,)), "labels": torch.zeros((0,), dtype=torch.int64)})
            gts.append({"boxes": gt_b, "labels": gt_l})
            continue
        agn_p, cls_p = fuse_predictions(
            torch.from_numpy(p["logits"].astype(np.float32)),
            torch.from_numpy(p["s2_obj"].astype(np.float32)),
            torch.from_numpy(p["s2_cls"].astype(np.float32)),
            stage1_weight=stage1_weight,
            cls_mode=cls_mode,
            cls_logit_weight=cls_logit_weight,
        )
        if agnostic:
            keep = nms(boxes, agn_p, 0.3)
            preds.append({"boxes": boxes[keep], "scores": agn_p[keep], "labels": torch.zeros(len(keep), dtype=torch.int64)})
        else:
            pb, ps, pl = [], [], []
            for c in range(n_cls):
                sc = cls_p[:, c]
                keep = nms(boxes, sc, 0.5)
                pb.append(boxes[keep])
                ps.append(sc[keep])
                pl.append(torch.full((len(keep),), c, dtype=torch.int64))
            pb_a, ps_a, pl_a = torch.cat(pb), torch.cat(ps), torch.cat(pl)
            if len(ps_a) > max_detections:
                top = ps_a.argsort(descending=True)[:max_detections]
                pb_a, ps_a, pl_a = pb_a[top], ps_a[top], pl_a[top]
            preds.append({"boxes": pb_a, "scores": ps_a, "labels": pl_a})
        gts.append({"boxes": gt_b, "labels": gt_l})

    metric = MeanAveragePrecision(iou_type="bbox", iou_thresholds=[0.5], class_metrics=True)
    metric.update(preds, gts)
    res = metric.compute()
    if agnostic:
        return {"agn": float(res["map"])}
    pc = dict(zip(res["classes"].tolist(), res["map_per_class"].tolist()))
    out = {class_names[i]: pc.get(i, float("nan")) for i in range(n_cls)}
    out["mean"] = float(np.nanmean(list(out.values())))
    return out


def compute_birads_fa(
    froc_df: pd.DataFrame,
    scores_col: np.ndarray,
    gt: pd.DataFrame,
    lesions: pd.DataFrame,
    eval_images: list[str],
    birads_map: dict[str, str],
) -> dict[str, float]:
    work = froc_df[["image_id", "crp_xmin", "crp_ymin", "crp_xmax", "crp_ymax"]].copy()
    work["score"] = scores_col
    by_img = dict(tuple(work.groupby("image_id")))
    hits, scores, is_tp = match_run(by_img, gt, eval_images, "centre")
    lesion_hits = hits.reindex(lesions.key).to_numpy()
    img_b = {iid: birads_map.get(iid, "") for iid in eval_images}
    n_b1 = max(1, sum(1 for v in img_b.values() if v == "BI-RADS 1"))
    n_b2 = max(1, sum(1 for v in img_b.values() if v == "BI-RADS 2"))
    box_iids = [iid for iid in eval_images for _ in range(len(by_img[iid])) if iid in by_img]
    box_b = np.array([img_b[iid] for iid in box_iids])

    out: dict[str, float] = {}
    for rate in (0.5, 1.0):
        thr = threshold_at_fp_rate(scores, is_tp, len(eval_images), rate)
        fa = (scores >= thr) & (~is_tp)
        out[f"sens@{rate}"] = float((lesion_hits >= thr).mean())
        out[f"b1_fa@{rate}"] = float((fa & (box_b == "BI-RADS 1")).sum() / n_b1)
        out[f"b2_fa@{rate}"] = float((fa & (box_b == "BI-RADS 2")).sum() / n_b2)
    return out


def evaluate_predictions(
    val_records: pd.DataFrame,
    preds_by_img: dict[str, dict[str, np.ndarray]],
    cfg: SotaConfig,
    gt_froc: pd.DataFrame,
    lesions_froc: pd.DataFrame,
    n_images: int,
    s1_hits_ref: Optional[dict] = None,
) -> dict[str, float]:
    t0 = time.time()
    class_names = cfg.class_names
    df = predictions_to_froc_frame(val_records, preds_by_img, class_names)
    metrics: dict[str, float] = {}

    for w in (0.7, 0.5, 0.3, 0.0):
        fused = w * df["s1_logit"].to_numpy() + (1.0 - w) * df["s2_obj"].to_numpy()
        res = fold_froc(df, fused, gt_froc, lesions_froc, n_images, (0.5, 1.0))
        s05, s10 = float(res["detected@0.5"].mean()), float(res["detected@1.0"].mean())
        metrics[f"froc@0.5_w{w}"] = s05
        metrics[f"froc@1.0_w{w}"] = s10
        extra = ""
        if w == cfg.stage1_fusion_weight and s1_hits_ref is not None:
            d05 = paired(res["detected@0.5"], s1_hits_ref["detected@0.5"], lesions_froc.study_id)
            d10 = paired(res["detected@1.0"], s1_hits_ref["detected@1.0"], lesions_froc.study_id)
            extra = f" | vs S1 d@0.5={d05['diff_pts']:+.2f} p={d05['mcnemar_p']:.3f}, d@1.0={d10['diff_pts']:+.2f} p={d10['mcnemar_p']:.3f}"
        print(f"    FROC (w={w:.1f}): @0.5={s05:.4f} | @1.0={s10:.4f}{extra}", flush=True)

    w = cfg.stage1_fusion_weight
    for mode in ("logit", "blend"):
        m_all = compute_map50(val_records, preds_by_img, class_names, w, mode, cfg.cls_logit_weight, False, False)
        m_les = compute_map50(val_records, preds_by_img, class_names, w, mode, cfg.cls_logit_weight, True, False)
        metrics[f"map50_{mode}_all"] = m_all["mean"]
        metrics[f"map50_{mode}_les"] = m_les["mean"]
        if mode == cfg.cls_fusion_mode:
            a_all = compute_map50(val_records, preds_by_img, class_names, w, mode, cfg.cls_logit_weight, False, True)["agn"]
            a_les = compute_map50(val_records, preds_by_img, class_names, w, mode, cfg.cls_logit_weight, True, True)["agn"]
            metrics["agn_ap50_all"] = a_all
            metrics["agn_ap50_les"] = a_les
            for cn in class_names:
                metrics[f"map50_all_{cn[:4]}"] = m_all[cn]
                metrics[f"map50_les_{cn[:4]}"] = m_les[cn]
        print(
            f"    mAP50 [{mode:5s} w={w:.1f}]: ALL={m_all['mean']:.4f} (M={m_all['Mass']:.3f} C={m_all['Calcification']:.3f} "
            f"A={m_all['Asymmetry']:.3f} D={m_all['Architectural Distortion']:.3f}) || "
            f"LES={m_les['mean']:.4f} (M={m_les['Mass']:.3f} C={m_les['Calcification']:.3f} "
            f"A={m_les['Asymmetry']:.3f} D={m_les['Architectural Distortion']:.3f})",
            flush=True,
        )
    print(f"    Agnostic AP50 (w={w:.1f}): ALL={metrics['agn_ap50_all']:.4f} | LES={metrics['agn_ap50_les']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    return metrics
