from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch.utils.data import DataLoader

from src.detection.clinical_router.config import ClinicalRouterConfig, DENSITY_NAMES
from src.detection.clinical_router.data import (
    ClinicalRouterDataset,
    collate_mt_batch,
    load_clinical_metadata,
    make_global_square_crop,
)
from src.detection.clinical_router.model import DualContextClinicalMT, build_mt_optimizer
from src.detection.contrastive_crossview.matching import fold_froc
from src.detection.data import load_records, resolve_image_path
from src.detection.engine import seed_everything
from src.detection.model import ModelEMA, warmup_cosine
from src.detection.prior_knowledge_detection.config import PriorDetectionConfig
from src.detection.prior_knowledge_detection.folds import prior_splits
from src.detection.prior_knowledge_detection.mil import BiradsWeightedSampler
from src.detection.sota.data import canonicalize_image_and_boxes, compute_gt_side_mm, cut_dual_native_crops
from src.detection.sota.evaluate import compute_map50, predictions_to_froc_frame
from src.detection.sota.model import LOGIT_EPS


def records_to_froc_gt(records: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    gt_rows, les_rows = [], []
    lid = 0
    for r in records.itertuples(index=False):
        if not r.is_positive:
            continue
        boxes = r.boxes
        _, uniq_idx = np.unique(np.round(boxes, 1), axis=0, return_index=True)
        for j in np.sort(uniq_idx):
            b = boxes[j]
            gt_rows.append(
                {
                    "image_id": r.image_id,
                    "study_id": r.study_id,
                    "key": lid,
                    "crp_xmin": float(b[0]),
                    "crp_ymin": float(b[1]),
                    "crp_xmax": float(b[2]),
                    "crp_ymax": float(b[3]),
                }
            )
            les_rows.append({"key": lid, "image_id": r.image_id, "study_id": r.study_id})
            lid += 1
    return pd.DataFrame(gt_rows), pd.DataFrame(les_rows), len(records)


def _conformal_tau(pos_scores: np.ndarray, alpha: float) -> float:
    n = len(pos_scores)
    if n == 0:
        return -np.inf
    k = int(np.floor(alpha * (n + 1)))
    if k <= 0:
        return -np.inf
    return float(np.sort(pos_scores)[min(k - 1, n - 1)])


class ClinicalRouterTrainer:
    def __init__(self, cfg: ClinicalRouterConfig) -> None:
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.amp_dtype = getattr(torch, cfg.amp_dtype)
        self.run_dir = cfg.run_dir
        self.models_dir = self.run_dir / "models"
        self.metrics_dir = self.run_dir / "metrics"
        for d in (self.models_dir, self.metrics_dir):
            d.mkdir(parents=True, exist_ok=True)
        cfg.save(self.run_dir / "config.json")

        prior_cfg = PriorDetectionConfig(
            csv_path=cfg.csv_path,
            image_root=cfg.image_root,
            class_set=cfg.class_set,
            fold=cfg.fold,
            num_folds=cfg.num_folds,
            seed=cfg.seed,
            fold_reference_csv=cfg.fold_reference_csv,
            val_datasets=",".join(cfg.val_datasets),
            exclude_untargeted_only=cfg.exclude_untargeted_only,
        )
        splits = prior_splits(load_records(prior_cfg), prior_cfg)
        self.train_rec = splits["train"].reset_index(drop=True)
        self.val_rec = splits["val"].reset_index(drop=True)
        if "dataset" in self.train_rec.columns:
            self.train_rec = self.train_rec[self.train_rec["dataset"].isin(cfg.train_datasets)].reset_index(drop=True)

        bundle = torch.load(Path(cfg.proposals_cache), map_location="cpu", weights_only=False)
        self.train_props = bundle["train"]
        self.val_props = bundle["val"]
        # Filter to images present in cached proposals (strictly matched)
        self.train_rec = self.train_rec[self.train_rec.image_id.isin(self.train_props)].reset_index(drop=True)
        self.val_rec = self.val_rec[self.val_rec.image_id.isin(self.val_props)].reset_index(drop=True)

        self.spacing = pd.read_csv(cfg.spacing_csv).set_index("image_id").imager_pixel_spacing_row_mm.to_dict()
        self.meta = load_clinical_metadata(cfg.csv_path, cfg.positioning_csv)
        self.gt_side_mm = compute_gt_side_mm(self.train_rec, self.spacing)

        # Target-label & multi-task coverage audit on BOTH train and val
        tr_cnts = np.bincount(np.concatenate(self.train_rec.labels.tolist()), minlength=len(cfg.class_names))
        va_cnts = np.bincount(np.concatenate(self.val_rec.labels.tolist()), minlength=len(cfg.class_names))
        tr_posqc = [self.meta["pos_qc_map"][r.image_id] for r in self.train_rec.itertuples(index=False) if r.view_position == "MLO" and r.image_id in self.meta["pos_qc_map"]]
        va_posqc = [self.meta["pos_qc_map"][r.image_id] for r in self.val_rec.itertuples(index=False) if r.view_position == "MLO" and r.image_id in self.meta["pos_qc_map"]]
        tr_dens = [self.meta["density_map"].get(iid, -1) for iid in self.train_rec.image_id if self.meta["density_map"].get(iid, -1) >= 0]
        va_dens = [self.meta["density_map"].get(iid, -1) for iid in self.val_rec.image_id if self.meta["density_map"].get(iid, -1) >= 0]
        print(
            f"DATA AUDIT Fold {cfg.fold} (class_set={cfg.class_set}, train_ds={cfg.train_datasets}):\n"
            f"  Train: {len(self.train_rec)} imgs ({self.train_rec.is_positive.sum()} pos) | cls={dict(zip(cfg.class_names, tr_cnts.tolist()))} | "
            f"dens={len(tr_dens)} {np.bincount(tr_dens, minlength=4).tolist()} | MLO_PosQC={len(tr_posqc)} (Bad={sum(tr_posqc)})\n"
            f"  Val  : {len(self.val_rec)} imgs ({self.val_rec.is_positive.sum()} pos) | cls={dict(zip(cfg.class_names, va_cnts.tolist()))} | "
            f"dens={len(va_dens)} {np.bincount(va_dens, minlength=4).tolist()} | MLO_PosQC={len(va_posqc)} (Bad={sum(va_posqc)})",
            flush=True,
        )
        self.cls_weights = torch.tensor(
            np.sqrt(tr_cnts.max() / np.maximum(tr_cnts, 1.0)), dtype=torch.float32, device=self.device
        )
        d_cnt = np.maximum(np.bincount(tr_dens, minlength=4), 1)
        self.dens_weights = torch.tensor(
            np.sqrt(d_cnt.max() / d_cnt), dtype=torch.float32, device=self.device
        )
        n_bad = max(sum(tr_posqc), 1)
        n_good = max(len(tr_posqc) - n_bad, 1)
        self.pos_qc_pos_weight = torch.tensor([n_good / n_bad], dtype=torch.float32, device=self.device)

    def _compute_loss(
        self, out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], cls_w: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        cfg = self.cfg
        dev = self.device
        y_obj = batch["y_obj"].to(dev, non_blocking=True)
        y_cls = batch["y_cls"].to(dev, non_blocking=True)
        obj_w = batch["obj_w"].to(dev, non_blocking=True)
        y_b45 = batch["y_b45"].to(dev, non_blocking=True)
        b45_w = batch["b45_w"].to(dev, non_blocking=True)
        y_fb = batch["y_fb"].to(dev, non_blocking=True)
        y_path = batch["y_path"].to(dev, non_blocking=True)
        y_dens = batch["y_density"].to(dev, non_blocking=True)
        y_pqc = batch["y_pos_qc"].to(dev, non_blocking=True)

        valid_o = y_obj >= 0
        s_o = cfg.obj_label_smoothing
        yo_s = y_obj[valid_o] * (1.0 - s_o) + 0.5 * s_o
        l_obj = (F.binary_cross_entropy_with_logits(out["obj"][valid_o].float(), yo_s, reduction="none") * obj_w[valid_o]).sum() / obj_w[valid_o].sum().clamp(min=1.0)

        pm = y_obj == 1.0
        if pm.any():
            s_c = cfg.cls_label_smoothing
            yc_s = y_cls[pm] * (1.0 - s_c) + 0.5 * s_c
            cw = torch.where(y_cls[pm] > 0.5, cls_w[None, :], 1.0)
            l_cls = (F.binary_cross_entropy_with_logits(out["cls"][pm].float(), yc_s, reduction="none") * cw).mean()
        else:
            l_cls = out["obj"].new_tensor(0.0)

        valid_45 = (y_b45 >= 0) & (b45_w > 0)
        if valid_45.any():
            y45_s = y_b45[valid_45] * (1.0 - s_o) + 0.5 * s_o
            l_b45 = (F.binary_cross_entropy_with_logits(out["b45"][valid_45].float(), y45_s, reduction="none") * b45_w[valid_45]).sum() / b45_w[valid_45].sum().clamp(min=1.0)
        else:
            l_b45 = out["obj"].new_tensor(0.0)

        valid_fb = y_fb >= 0
        if valid_fb.any():
            l_fb = F.binary_cross_entropy_with_logits(out["fbirads"].float()[valid_fb], y_fb[valid_fb])
        else:
            l_fb = out["obj"].new_tensor(0.0)

        valid_pa = y_path >= 0
        if cfg.pathology_loss_weight > 0.0 and valid_pa.any():
            l_path = F.binary_cross_entropy_with_logits(out["pathology"].float()[valid_pa], y_path[valid_pa])
        else:
            l_path = out["obj"].new_tensor(0.0)

        valid_d = y_dens >= 0
        if cfg.density_loss_weight > 0.0 and valid_d.any() and "density" in out:
            l_dens = F.cross_entropy(out["density"].float()[valid_d], y_dens[valid_d], weight=self.dens_weights)
        else:
            l_dens = out["obj"].new_tensor(0.0)

        valid_pq = y_pqc >= 0
        if cfg.pos_qc_loss_weight > 0.0 and valid_pq.any() and "pos_qc" in out:
            l_pqc = F.binary_cross_entropy_with_logits(
                out["pos_qc"].float()[valid_pq], y_pqc[valid_pq], pos_weight=self.pos_qc_pos_weight
            )
        else:
            l_pqc = out["obj"].new_tensor(0.0)

        total = (
            l_obj
            + cfg.cls_loss_weight * l_cls
            + cfg.b45_loss_weight * l_b45
            + cfg.fbirads_loss_weight * l_fb
            + cfg.pathology_loss_weight * l_path
            + cfg.density_loss_weight * l_dens
            + cfg.pos_qc_loss_weight * l_pqc
        )
        parts = {
            "loss": float(total.item()),
            "obj": float(l_obj.item()),
            "cls": float(l_cls.item()),
            "b45": float(l_b45.item()),
            "fb": float(l_fb.item()),
            "dens": float(l_dens.item()),
            "pqc": float(l_pqc.item()),
        }
        return total, parts

    def run_overfit_gate(self, num_images: int = 100, epochs: int = 10) -> None:
        cfg = self.cfg
        seed_everything(cfg.seed)
        # Ensure balanced positives, negatives, and labeled MLO PosQC (Good + Bad) in the 100-image gate!
        pos_qc_ids = set(self.meta["pos_qc_map"].keys())
        mlo_bad = self.train_rec[(self.train_rec.view_position == "MLO") & (self.train_rec.image_id.map(lambda i: self.meta["pos_qc_map"].get(i, -1) == 1))]
        mlo_good = self.train_rec[(self.train_rec.view_position == "MLO") & (self.train_rec.image_id.map(lambda i: self.meta["pos_qc_map"].get(i, -1) == 0))]
        sub_bad = mlo_bad.sample(n=min(15, len(mlo_bad)), random_state=cfg.seed)
        sub_good = mlo_good.sample(n=min(15, len(mlo_good)), random_state=cfg.seed)
        picked = set(sub_bad.image_id) | set(sub_good.image_id)
        rem = self.train_rec[~self.train_rec.image_id.isin(picked)]
        n_pos_need = max(0, 50 - int(sub_bad.is_positive.sum() + sub_good.is_positive.sum()))
        sub_pos = rem[rem.is_positive].sample(n=min(n_pos_need, int(rem.is_positive.sum())), random_state=cfg.seed)
        n_neg_need = max(0, num_images - len(sub_bad) - len(sub_good) - len(sub_pos))
        sub_neg = rem[~rem.is_positive].sample(n=n_neg_need, random_state=cfg.seed)
        sub = pd.concat([sub_bad, sub_good, sub_pos, sub_neg], ignore_index=True)

        cnts = np.bincount(np.concatenate(sub.labels.tolist()), minlength=len(cfg.class_names))
        print(
            f"=== MULTI-TASK OVERFIT GATE ({len(sub)} imgs, {epochs} ep) | pos={int(sub.is_positive.sum())} | "
            f"cls={dict(zip(cfg.class_names, cnts.tolist()))} | MLO_PosQC={len(sub_bad)+len(sub_good)} (Bad={len(sub_bad)}) ===",
            flush=True,
        )

        ds = ClinicalRouterDataset(sub, self.train_props, self.spacing, self.meta, self.gt_side_mm, cfg, augment=False)
        loader = DataLoader(ds, batch_size=8, shuffle=True, num_workers=min(6, cfg.num_workers), pin_memory=True, collate_fn=collate_mt_batch)
        ov_cfg = ClinicalRouterConfig(**{**cfg.__dict__, "drop_path_rate": 0.0, "dropout": 0.1})
        model = DualContextClinicalMT.from_config(ov_cfg, pretrained=True).to(self.device)
        opt = build_mt_optimizer(model, lr=2e-4, backbone_lr_mult=0.5, weight_decay=1e-4)
        cls_w = torch.tensor(np.sqrt(cnts.max() / np.maximum(cnts, 1.0)), dtype=torch.float32, device=self.device)

        for ep in range(epochs):
            model.train()
            ds.set_epoch(0)
            tot_loss, nb = 0.0, 0
            for batch in loader:
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.device.type == "cuda"):
                    out = model(
                        batch["tight"].to(self.device, non_blocking=True),
                        batch["wide"].to(self.device, non_blocking=True),
                        batch["global_img"].to(self.device, non_blocking=True),
                    )
                    loss, _ = self._compute_loss(out, batch, cls_w)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss in overfit gate: {loss.item()}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()
                tot_loss += float(loss.item())
                nb += 1

            model.eval()
            buf = {k: [] for k in ("zo", "zc", "z45", "zfb", "zd", "zpq", "yo", "yc", "y45", "yfb", "yd", "ypq")}
            with torch.inference_mode():
                for batch in loader:
                    with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.device.type == "cuda"):
                        out = model(
                            batch["tight"].to(self.device),
                            batch["wide"].to(self.device),
                            batch["global_img"].to(self.device),
                        )
                    buf["zo"].append(out["obj"].float().cpu().numpy())
                    buf["zc"].append(out["cls"].float().cpu().numpy())
                    buf["z45"].append(out["b45"].float().cpu().numpy())
                    buf["zfb"].append(out["fbirads"].float().cpu().numpy())
                    buf["zd"].append(out["density"].float().cpu().numpy())
                    buf["zpq"].append(out["pos_qc"].float().cpu().numpy())
                    buf["yo"].append(batch["y_obj"].numpy())
                    buf["yc"].append(batch["y_cls"].numpy())
                    buf["y45"].append(batch["y_b45"].numpy())
                    buf["yfb"].append(batch["y_fb"].numpy())
                    buf["yd"].append(batch["y_density"].numpy())
                    buf["ypq"].append(batch["y_pos_qc"].numpy())

            b = {k: np.concatenate(v, axis=0) for k, v in buf.items()}
            valid_o, pm = b["yo"] >= 0, b["yo"] == 1.0
            auc_obj = roc_auc_score(b["yo"][valid_o], b["zo"][valid_o])
            aucs_c = [roc_auc_score(b["yc"][pm, c], b["zc"][pm, c]) if 0 < b["yc"][pm, c].sum() < pm.sum() else float("nan") for c in range(len(cfg.class_names))]
            v45 = b["y45"] >= 0
            auc_45 = roc_auc_score(b["y45"][v45], b["z45"][v45])
            vfb0 = b["yfb"][:, 0] >= 0
            auc_fb4a = roc_auc_score(b["yfb"][vfb0, 0], b["zfb"][vfb0, 0]) if len(np.unique(b["yfb"][vfb0, 0])) == 2 else float("nan")
            vd = b["yd"] >= 0
            dens_acc = float((b["zd"][vd].argmax(axis=1) == b["yd"][vd]).mean())
            vpq = b["ypq"] >= 0
            auc_pq = roc_auc_score(b["ypq"][vpq], b["zpq"][vpq]) if len(np.unique(b["ypq"][vpq])) == 2 else float("nan")

            print(
                f"  overfit ep {ep+1:2d}/{epochs}: loss={tot_loss/nb:.4f} | Obj={auc_obj:.4f} | "
                + " ".join(f"{cfg.class_names[c][:4]}={aucs_c[c]:.3f}" for c in range(len(cfg.class_names)))
                + f" | B45={auc_45:.4f} | FB4A={auc_fb4a:.3f} | DensAcc={dens_acc:.3f} | PosQC={auc_pq:.4f}",
                flush=True,
            )

        if auc_obj < 0.98 or auc_45 < 0.97 or dens_acc < 0.90 or auc_pq < 0.95 or any(not math.isnan(a) and a < 0.95 for a in aucs_c):
            raise RuntimeError(
                f"Multi-task overfit gate FAILED: Obj={auc_obj:.4f}, cls={aucs_c}, B45={auc_45:.4f}, DensAcc={dens_acc:.3f}, PosQC={auc_pq:.4f}"
            )
        print(">>> MULTI-TASK OVERFIT GATE PASSED DECISIVELY ON ALL 6 HEADS <<<", flush=True)

    @torch.inference_mode()
    def score_records(
        self, model: DualContextClinicalMT, records: pd.DataFrame, proposals: dict[str, dict[str, np.ndarray]]
    ) -> tuple[dict[str, dict[str, np.ndarray]], pd.DataFrame]:
        model.eval()
        cfg = self.cfg
        image_root = Path(cfg.image_root)
        chunk = cfg.inference_crop_chunk
        preds_by_img: dict[str, dict[str, np.ndarray]] = {}
        img_rows = []

        for rec in records.itertuples(index=False):
            prop = proposals[rec.image_id]
            boxes_orig = prop["boxes"].astype(np.float32)
            raw = cv2.imread(str(resolve_image_path(rec, image_root)), cv2.IMREAD_GRAYSCALE)
            img, boxes_can = canonicalize_image_and_boxes(raw, boxes_orig, rec.laterality)
            mm = float(self.spacing.get(rec.image_id, 0.085))

            g_crop = make_global_square_crop(img, cfg.crop_size)[None].to(self.device)
            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.device.type == "cuda"):
                f_g = model.encode_crops(g_crop)
                h_g = model.global_proj(f_g)
                z_dens = model.head_density(h_g)[0].float().cpu().numpy()
                z_pqc = float(model.head_pos_qc(h_g).squeeze().float().cpu().item())

            c_tight, c_wide = cut_dual_native_crops(img, boxes_can, mm, cfg, device=self.device)
            zo_l, zc_l, z45_l, zfb_l, zpa_l = [], [], [], [], []
            for tp, wp in zip(c_tight.split(chunk), c_wide.split(chunk)):
                with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.device.type == "cuda"):
                    out = model(tp, wp, global_img=None)
                zo_l.append(out["obj"].float().cpu())
                zc_l.append(out["cls"].float().cpu())
                z45_l.append(out["b45"].float().cpu())
                zfb_l.append(out["fbirads"].float().cpu())
                zpa_l.append(out["pathology"].float().cpu())

            zo = torch.cat(zo_l, dim=0).numpy()
            zc = torch.cat(zc_l, dim=0).numpy()
            z45 = torch.cat(z45_l, dim=0).numpy()
            zfb = torch.cat(zfb_l, dim=0).numpy()
            zpa = torch.cat(zpa_l, dim=0).numpy()
            # Slice S1 logits to match class_set (2-class mass_calc -> first 2 cols of 4-class RT-DETRv2!)
            s1_l = prop["logits"][:, : len(cfg.class_names)].astype(np.float32)
            s1_s = np.clip(prop["scores"].astype(np.float32), LOGIT_EPS, 1.0 - LOGIT_EPS)
            s1_agn = np.log(s1_s / (1.0 - s1_s))

            preds_by_img[rec.image_id] = {
                "boxes": boxes_orig,
                "logits": s1_l,
                "scores": prop["scores"].astype(np.float32),
                "labels": s1_l.argmax(axis=1).astype(np.int64) if len(s1_l) else np.zeros((0,), np.int64),
                "s2_obj": zo,
                "s2_cls": zc,
                "s2_b45": z45,
                "s2_fbirads": zfb,
                "s2_path": zpa,
                "dens_logits": z_dens,
                "pos_qc_logit": z_pqc,
            }
            fused_obj = cfg.stage1_fusion_weight * s1_agn + (1.0 - cfg.stage1_fusion_weight) * zo
            fused_b45 = cfg.stage1_fusion_weight * s1_agn + (1.0 - cfg.stage1_fusion_weight) * z45
            # Expected ordinal BI-RADS suspicion: sum of sigmoid(4A+, 4B+, 4C+, 5) weighted by fused objectness
            p_fb = 1.0 / (1.0 + np.exp(-np.clip(zfb, -20, 20)))
            b45_score_comb = 0.5 * fused_b45 + 0.5 * (fused_obj + np.log(np.clip(p_fb[:, 0], 1e-4, 1 - 1e-4) / (1.0 - np.clip(p_fb[:, 0], 1e-4, 1 - 1e-4))))
            img_rows.append(
                {
                    "image_id": rec.image_id,
                    "study_id": rec.study_id,
                    "laterality": rec.laterality,
                    "view_position": rec.view_position,
                    "max_obj": float(fused_obj.max()),
                    "max_b45": float(fused_b45.max()),
                    "max_b45_raw": float(z45.max()),
                    "max_b45_comb": float(b45_score_comb.max()),
                    "pred_density": int(z_dens.argmax()),
                    "pos_qc_logit": z_pqc,
                }
            )
        return preds_by_img, pd.DataFrame(img_rows)

    def evaluate_validation(self, model: DualContextClinicalMT, tag: str) -> tuple[dict[str, float], dict]:
        preds, img_df = self.score_records(model, self.val_rec, self.val_props)
        gt_df, les_df, n_imgs = records_to_froc_gt(self.val_rec)
        df_pred = predictions_to_froc_frame(self.val_rec, preds, self.cfg.class_names)
        fused = self.cfg.stage1_fusion_weight * df_pred["s1_logit"].to_numpy() + (1.0 - self.cfg.stage1_fusion_weight) * df_pred["s2_obj"].to_numpy()
        hits = fold_froc(df_pred, fused, gt_df, les_df, n_imgs, (0.5, 1.0, 2.0))
        f05, f10, f20 = float(hits["detected@0.5"].mean()), float(hits["detected@1.0"].mean()), float(hits["detected@2.0"].mean())
        m_all = compute_map50(self.val_rec, preds, self.cfg.class_names, self.cfg.stage1_fusion_weight, "logit", 0.5, False, False)
        m_les = compute_map50(self.val_rec, preds, self.cfg.class_names, self.cfg.stage1_fusion_weight, "logit", 0.5, True, False)

        # Exam-level BI-RADS 4A-5 and 4B-5 AUROC + Autonomous Rule-Out @ FNR<=2% / 5% (in-fold reference)
        b45_imgs = {
            iid for iid, entries in self.meta["box_meta"].items()
            if any(e[1][0] > 0.5 for e in entries)
        }
        b4bc5_imgs = {
            iid for iid, entries in self.meta["box_meta"].items()
            if any(e[1][1] > 0.5 for e in entries)
        }
        img_df["is_b45"] = img_df["image_id"].isin(b45_imgs)
        img_df["is_b4bc5"] = img_df["image_id"].isin(b4bc5_imgs)
        img_df["true_density"] = img_df["image_id"].map(self.meta["density_map"]).fillna(-1).astype(int)
        img_df["true_pos_qc"] = [
            self.meta["pos_qc_map"].get(r.image_id, -1) if r.view_position == "MLO" else -1
            for r in img_df.itertuples(index=False)
        ]

        st = img_df.groupby("study_id").agg(
            s_obj=("max_obj", "max"),
            s_b45=("max_b45", "max"),
            s_b45_raw=("max_b45_raw", "max"),
            y_b45=("is_b45", "any"),
            y_b4bc5=("is_b4bc5", "any"),
        ).reset_index()

        auc_45_obj = roc_auc_score(st["y_b45"].astype(int), st["s_obj"])
        auc_45_mt = roc_auc_score(st["y_b45"].astype(int), st["s_b45"])
        auc_45_raw = roc_auc_score(st["y_b45"].astype(int), st["s_b45_raw"])
        auc_4bc5_mt = roc_auc_score(st["y_b4bc5"].astype(int), st["s_b45"])
        # Oracle within-val workload @ 2% FNR for tracking convergence
        tau2 = _conformal_tau(st.loc[st["y_b45"], "s_b45"].to_numpy(), 0.02)
        wl2 = float((st["s_b45"] < tau2).mean())

        vd = img_df["true_density"] >= 0
        dens_acc = float((img_df.loc[vd, "pred_density"] == img_df.loc[vd, "true_density"]).mean())
        dens_bacc = float(balanced_accuracy_score(img_df.loc[vd, "true_density"], img_df.loc[vd, "pred_density"]))
        vpq = img_df["true_pos_qc"] >= 0
        pos_qc_auc = float(roc_auc_score(img_df.loc[vpq, "true_pos_qc"], img_df.loc[vpq, "pos_qc_logit"]))

        print(
            f"  [VAL {tag}] FROC @0.5={f05:.4f} @1.0={f10:.4f} @2.0={f20:.4f} | "
            f"mAP50 ALL={m_all['mean']:.4f} LES={m_les['mean']:.4f} | "
            f"ExamB45_AUC: obj={auc_45_obj:.4f} mt_b45={auc_45_mt:.4f} raw_b45={auc_45_raw:.4f} (4BC5={auc_4bc5_mt:.4f}, WL@2%={100*wl2:.1f}%) | "
            f"DensAcc={dens_acc:.3f} (Bal={dens_bacc:.3f}) | PosQC_AUC={pos_qc_auc:.4f}",
            flush=True,
        )
        metrics = {
            "froc_05": f05, "froc_10": f10, "froc_20": f20,
            "map50_all": m_all["mean"], "map50_les": m_les["mean"],
            "exam_b45_auc_obj": auc_45_obj, "exam_b45_auc_mt": auc_45_mt, "exam_b45_auc_raw": auc_45_raw,
            "exam_b4bc5_auc_mt": auc_4bc5_mt, "wl_at_2pct": wl2,
            "dens_acc": dens_acc, "dens_bacc": dens_bacc, "pos_qc_auc": pos_qc_auc,
        }
        return metrics, preds

    def fit(self) -> dict[str, float]:
        cfg = self.cfg
        seed_everything(cfg.seed)
        sampler = BiradsWeightedSampler(self.train_rec, cfg.neg_per_pos, cfg.seed, self.meta["birads_map"], cfg.birads2_sample_weight)
        train_ds = ClinicalRouterDataset(self.train_rec, self.train_props, self.spacing, self.meta, self.gt_side_mm, cfg, augment=True)
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler, num_workers=cfg.num_workers, pin_memory=True, collate_fn=collate_mt_batch)

        model = DualContextClinicalMT.from_config(cfg, pretrained=True).to(self.device)
        ema = ModelEMA(model, decay=cfg.ema_decay, ramp_steps=cfg.ema_ramp_steps)
        optimizer = build_mt_optimizer(model, cfg.lr, cfg.backbone_lr_mult, cfg.weight_decay)
        steps_per_ep = math.ceil(len(train_loader) / cfg.grad_accum_steps)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, warmup_cosine(cfg.epochs * steps_per_ep, max(1, steps_per_ep // 2), 0.01)
        )

        start_epoch = 0
        resume_path = self.models_dir / "resume.pt"
        if cfg.resume and resume_path.exists():
            ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model"])
            ema.module.load_state_dict(ckpt["ema"])
            ema.updates = ckpt["ema_updates"]
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            start_epoch = ckpt["epoch"]
            print(f"Resumed cleanly from epoch {start_epoch}", flush=True)

        hist_path = self.metrics_dir / "history.csv"
        history: list[dict] = pd.read_csv(hist_path).to_dict("records") if (cfg.resume and hist_path.exists()) else []
        last_metrics: dict[str, float] = {}

        for epoch in range(start_epoch, cfg.epochs):
            t0 = time.time()
            model.train()
            train_ds.set_epoch(epoch)
            optimizer.zero_grad(set_to_none=True)
            sums = {k: 0.0 for k in ("loss", "obj", "cls", "b45", "fb", "dens", "pqc")}
            nb = 0
            for step, batch in enumerate(train_loader, start=1):
                with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.device.type == "cuda"):
                    out = model(
                        batch["tight"].to(self.device, non_blocking=True),
                        batch["wide"].to(self.device, non_blocking=True),
                        batch["global_img"].to(self.device, non_blocking=True),
                    )
                    loss, parts = self._compute_loss(out, batch, self.cls_weights)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at ep {epoch+1} step {step}: {parts}")
                (loss / cfg.grad_accum_steps).backward()
                if step % cfg.grad_accum_steps == 0 or step == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    ema.update(model)
                for k, v in parts.items():
                    sums[k] += v
                nb += 1

            avg = {k: v / max(nb, 1) for k, v in sums.items()}
            print(
                f"Epoch {epoch+1:2d}/{cfg.epochs} ({(time.time()-t0)/60:.1f}m) | "
                f"loss={avg['loss']:.4f} obj={avg['obj']:.3f} cls={avg['cls']:.3f} "
                f"b45={avg['b45']:.3f} fb={avg['fb']:.3f} dens={avg['dens']:.3f} pqc={avg['pqc']:.3f}",
                flush=True,
            )

            # Atomic resume checkpoint every epoch
            tmp = self.models_dir / "resume.pt.tmp"
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model": model.state_dict(),
                    "ema": ema.module.state_dict(),
                    "ema_updates": ema.updates,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                tmp,
            )
            tmp.replace(resume_path)

            row = {"epoch": epoch + 1, **{f"train_{k}": v for k, v in avg.items()}}
            if (epoch + 1) % cfg.eval_every == 0 or (epoch + 1) == cfg.epochs:
                last_metrics, val_preds = self.evaluate_validation(ema.module, f"ep{epoch+1}_ema")
                row.update(last_metrics)
                ema.module.save_pretrained(self.models_dir / f"ema_ep{epoch+1}", cfg)
                torch.save(val_preds, self.metrics_dir / f"val_preds_ep{epoch+1}.pt")
                if (epoch + 1) == cfg.epochs:
                    ema.module.save_pretrained(self.models_dir / "last", cfg)
                    torch.save(val_preds, self.metrics_dir / "val_preds_last.pt")
            history.append(row)
            pd.DataFrame(history).to_csv(hist_path, index=False)

        (self.metrics_dir / "val_metrics.json").write_text(json.dumps(last_metrics, indent=2))
        return last_metrics
