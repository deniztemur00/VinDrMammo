from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.detection.contrastive_crossview.matching import fold_froc
from src.detection.data import load_records
from src.detection.engine import seed_everything
from src.detection.model import ModelEMA, warmup_cosine
from src.detection.prior_knowledge_detection.compare import validation_set
from src.detection.prior_knowledge_detection.config import PriorDetectionConfig
from src.detection.prior_knowledge_detection.folds import prior_splits
from src.detection.prior_knowledge_detection.mil import BiradsWeightedSampler, load_image_birads
from src.detection.sota.config import SotaConfig
from src.detection.sota.data import DualContextRoiDataset, collate_rois, compute_gt_side_mm
from src.detection.sota.evaluate import evaluate_predictions, predictions_to_froc_frame, save_val_predictions_csv, score_proposals_with_stage2
from src.detection.sota.model import DualContextStage2, build_stage2_optimizer
from src.detection.sota.proposals import extract_or_load_fold_proposals


class DualContextTrainer:
    def __init__(self, cfg: SotaConfig) -> None:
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
            csv_path=cfg.csv_path, image_root=cfg.image_root, class_set=cfg.class_set,
            fold=cfg.fold, num_folds=cfg.num_folds, seed=cfg.seed,
            fold_reference_csv=cfg.fold_reference_csv,
        )
        splits = prior_splits(load_records(prior_cfg), prior_cfg)
        self.train_rec = splits["train"]
        self.val_rec = splits["val"]
        self.spacing = pd.read_csv(cfg.spacing_csv).set_index("image_id").imager_pixel_spacing_row_mm.to_dict()
        self.birads_map = load_image_birads(cfg.csv_path)
        self.gt_side_mm = compute_gt_side_mm(self.train_rec, self.spacing)

        bundle = extract_or_load_fold_proposals(cfg, self.device)
        self.train_props = bundle["train"]
        self.val_props = bundle["val"]

        tr_cnts = np.bincount(np.concatenate(self.train_rec.labels.tolist()), minlength=len(cfg.class_names))
        va_cnts = np.bincount(np.concatenate(self.val_rec.labels.tolist()), minlength=len(cfg.class_names))
        print(f"Train (fold!={cfg.fold}): {len(self.train_rec)} imgs ({self.train_rec.is_positive.sum()} pos) | {dict(zip(cfg.class_names, tr_cnts.tolist()))}", flush=True)
        print(f"Val   (fold=={cfg.fold}): {len(self.val_rec)} imgs ({self.val_rec.is_positive.sum()} pos) | {dict(zip(cfg.class_names, va_cnts.tolist()))}", flush=True)
        self.cls_weights = torch.tensor(
            np.sqrt(tr_cnts.max() / np.maximum(tr_cnts, 1.0)), dtype=torch.float32, device=self.device
        )

    def _compute_loss(self, zo: torch.Tensor, zc: torch.Tensor, batch: dict[str, torch.Tensor], cls_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        y_obj = batch["y_obj"].to(self.device, non_blocking=True)
        y_cls = batch["y_cls"].to(self.device, non_blocking=True)
        obj_w = batch["obj_w"].to(self.device, non_blocking=True)

        valid = y_obj >= 0
        s_obj = cfg.obj_label_smoothing
        y_obj_s = y_obj[valid] * (1.0 - s_obj) + 0.5 * s_obj
        l_obj = (F.binary_cross_entropy_with_logits(zo[valid].float(), y_obj_s, reduction="none") * obj_w[valid]).sum() / obj_w[valid].sum().clamp(min=1.0)

        pm = y_obj == 1.0
        if pm.any():
            s_cls = cfg.cls_label_smoothing
            y_cls_s = y_cls[pm] * (1.0 - s_cls) + 0.5 * s_cls
            cw = torch.where(y_cls[pm] > 0.5, cls_w[None, :], 1.0)
            l_cls = (F.binary_cross_entropy_with_logits(zc[pm].float(), y_cls_s, reduction="none") * cw).mean()
        else:
            l_cls = zo.new_tensor(0.0)
        return l_obj + cfg.cls_loss_weight * l_cls, l_obj, l_cls

    def run_overfit_gate(self, num_images: int = 100, epochs: int = 8) -> None:
        cfg = self.cfg
        seed_everything(cfg.seed)
        pos = self.train_rec[self.train_rec.is_positive].sample(n=num_images // 2, random_state=cfg.seed)
        neg = self.train_rec[~self.train_rec.is_positive].sample(n=num_images - len(pos), random_state=cfg.seed)
        sub = pd.concat([pos, neg]).reset_index(drop=True)
        cnts = np.bincount(np.concatenate(sub.labels.tolist()), minlength=len(cfg.class_names))
        print(f"=== OVERFIT GATE ({len(sub)} imgs, {epochs} ep) counts={dict(zip(cfg.class_names, cnts.tolist()))} ===", flush=True)

        ds = DualContextRoiDataset(sub, self.train_props, self.spacing, self.birads_map, self.gt_side_mm, cfg, augment=False)
        loader = DataLoader(ds, batch_size=8, shuffle=True, num_workers=min(6, cfg.num_workers), pin_memory=True, collate_fn=collate_rois)
        ov_cfg = SotaConfig(**{**cfg.__dict__, "drop_path_rate": 0.0, "dropout": 0.1})
        model = DualContextStage2.from_config(ov_cfg, pretrained=True).to(self.device)
        opt = build_stage2_optimizer(model, lr=2e-4, backbone_lr_mult=0.5, weight_decay=1e-4)
        cls_w = torch.tensor(np.sqrt(cnts.max() / np.maximum(cnts, 1.0)), dtype=torch.float32, device=self.device)

        for ep in range(epochs):
            model.train()
            ds.set_epoch(0)
            tot_loss, nb = 0.0, 0
            for batch in loader:
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.device.type == "cuda"):
                    zo, zc = model(batch["tight"].to(self.device, non_blocking=True), batch["wide"].to(self.device, non_blocking=True))
                    loss, _, _ = self._compute_loss(zo, zc, batch, cls_w)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss in overfit gate: {loss.item()}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()
                tot_loss += float(loss.item())
                nb += 1

            model.eval()
            all_zo, all_zc, all_yo, all_yc = [], [], [], []
            with torch.inference_mode():
                for batch in loader:
                    with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.device.type == "cuda"):
                        zo, zc = model(batch["tight"].to(self.device), batch["wide"].to(self.device))
                    all_zo.append(zo.float().cpu().numpy())
                    all_zc.append(zc.float().cpu().numpy())
                    all_yo.append(batch["y_obj"].numpy())
                    all_yc.append(batch["y_cls"].numpy())
            zo_a, zc_a = np.concatenate(all_zo), np.concatenate(all_zc)
            yo_a, yc_a = np.concatenate(all_yo), np.concatenate(all_yc)
            valid, pm = yo_a >= 0, yo_a == 1.0
            auc_obj = roc_auc_score(yo_a[valid], zo_a[valid])
            aucs = [roc_auc_score(yc_a[pm, c], zc_a[pm, c]) if 0 < yc_a[pm, c].sum() < pm.sum() else float("nan") for c in range(len(cfg.class_names))]
            print(
                f"  overfit ep {ep+1}/{epochs}: loss={tot_loss/nb:.4f} | ObjAUC={auc_obj:.4f} | "
                + " ".join(f"{cfg.class_names[c][:4]}={aucs[c]:.3f}" for c in range(len(cfg.class_names))),
                flush=True,
            )

        if auc_obj < 0.98 or any(not math.isnan(a) and a < 0.90 for a in aucs):
            raise RuntimeError(f"Overfit gate FAILED: ObjAUC={auc_obj:.4f}, class AUCs={aucs}")
        print(">>> OVERFIT GATE PASSED DECISIVELY <<<", flush=True)

    def fit(self) -> dict[str, float]:
        cfg = self.cfg
        seed_everything(cfg.seed)
        gt_froc, lesions_froc, eval_images = validation_set(cfg.fold)
        lesions_froc = lesions_froc.reset_index(drop=True)
        n_images = len(eval_images)

        # Stage-1 reference hits on the exact validation fold
        s1_dummy = {iid: {**p, "s2_obj": np.zeros(len(p["boxes"]), np.float32)} for iid, p in self.val_props.items()}
        s1_df = predictions_to_froc_frame(self.val_rec, s1_dummy, cfg.class_names)
        s1_hits_ref = fold_froc(s1_df, s1_df["s1_logit"].to_numpy(), gt_froc, lesions_froc, n_images, (0.5, 1.0))

        sampler = BiradsWeightedSampler(self.train_rec, cfg.neg_per_pos, cfg.seed, self.birads_map, cfg.birads2_sample_weight)
        train_ds = DualContextRoiDataset(self.train_rec, self.train_props, self.spacing, self.birads_map, self.gt_side_mm, cfg, augment=True)
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler, num_workers=cfg.num_workers, pin_memory=True, collate_fn=collate_rois)

        model = DualContextStage2.from_config(cfg, pretrained=True).to(self.device)
        ema = ModelEMA(model, decay=cfg.ema_decay, ramp_steps=cfg.ema_ramp_steps)
        optimizer = build_stage2_optimizer(model, cfg.lr, cfg.backbone_lr_mult, cfg.weight_decay)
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

        history_path = self.metrics_dir / "history.csv"
        last_metrics: dict[str, float] = {}
        last_preds = None

        for epoch in range(start_epoch, cfg.epochs):
            t_ep = time.time()
            sampler.set_epoch(epoch)
            train_ds.set_epoch(epoch)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            sum_loss = sum_obj = sum_cls = 0.0
            n_steps = 0

            for step_i, batch in enumerate(train_loader, start=1):
                with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.device.type == "cuda"):
                    zo, zc = model(batch["tight"].to(self.device, non_blocking=True), batch["wide"].to(self.device, non_blocking=True))
                    loss, l_obj, l_cls = self._compute_loss(zo, zc, batch, self.cls_weights)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at epoch {epoch+1} step {step_i}: {loss.item()}")
                (loss / cfg.grad_accum_steps).backward()
                if step_i % cfg.grad_accum_steps == 0 or step_i == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    ema.update(model)
                sum_loss += float(loss.item())
                sum_obj += float(l_obj.item())
                sum_cls += float(l_cls.item())
                n_steps += 1

            row: dict[str, float] = {
                "epoch": epoch + 1,
                "train_min": round((time.time() - t_ep) / 60.0, 2),
                "lr": max(scheduler.get_last_lr()),
                "loss": round(sum_loss / n_steps, 4),
                "loss_obj": round(sum_obj / n_steps, 4),
                "loss_cls": round(sum_cls / n_steps, 4),
            }
            print(f"epoch {epoch+1}/{cfg.epochs}: loss={row['loss']:.4f} (obj={row['loss_obj']:.4f}, cls={row['loss_cls']:.4f}) ({row['train_min']:.1f} min)", flush=True)

            tmp = self.models_dir / "resume.pt.tmp"
            torch.save(
                {
                    "epoch": epoch + 1, "model": model.state_dict(), "ema": ema.module.state_dict(),
                    "ema_updates": ema.updates, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                },
                tmp,
            )
            os.replace(tmp, resume_path)

            if (epoch + 1) % cfg.eval_every == 0 or (epoch + 1) == cfg.epochs:
                last_preds = score_proposals_with_stage2(ema.module, self.val_rec, self.val_props, self.spacing, cfg, self.device)
                last_metrics = evaluate_predictions(self.val_rec, last_preds, cfg, gt_froc, lesions_froc, n_images, s1_hits_ref)
                row.update({k: round(float(v), 5) for k, v in last_metrics.items()})
                ema.module.save_pretrained(self.models_dir / f"ema_ep{epoch+1}", cfg)
                torch.save(last_preds, self.metrics_dir / f"val_preds_ep{epoch+1}.pt")

            frame = pd.DataFrame([row])
            if history_path.exists():
                frame = pd.concat([pd.read_csv(history_path), frame], ignore_index=True)
            frame.to_csv(history_path, index=False)

        ema.module.save_pretrained(self.models_dir / "last", cfg)
        if last_preds is not None:
            torch.save(last_preds, self.metrics_dir / "val_preds_last.pt")
            save_val_predictions_csv(self.val_rec, last_preds, cfg.class_names, cfg.stage1_fusion_weight, self.metrics_dir / "val_predictions.csv")
            (self.metrics_dir / "val_metrics.json").write_text(json.dumps(last_metrics, indent=2))
        return last_metrics

    def evaluate_checkpoint(self, checkpoint_dir: Path) -> dict[str, float]:
        cfg = self.cfg
        gt_froc, lesions_froc, eval_images = validation_set(cfg.fold)
        lesions_froc = lesions_froc.reset_index(drop=True)
        model = DualContextStage2.from_pretrained(checkpoint_dir).to(self.device).eval()
        preds = score_proposals_with_stage2(model, self.val_rec, self.val_props, self.spacing, cfg, self.device)
        s1_dummy = {iid: {**p, "s2_obj": np.zeros(len(p["boxes"]), np.float32)} for iid, p in self.val_props.items()}
        s1_df = predictions_to_froc_frame(self.val_rec, s1_dummy, cfg.class_names)
        s1_hits_ref = fold_froc(s1_df, s1_df["s1_logit"].to_numpy(), gt_froc, lesions_froc, len(eval_images), (0.5, 1.0))
        return evaluate_predictions(self.val_rec, preds, cfg, gt_froc, lesions_froc, len(eval_images), s1_hits_ref)
